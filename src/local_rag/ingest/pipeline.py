"""Incremental ingestion pipeline: safe scan, rename reuse, vector backfill, deferred prune."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from local_rag.config import LocalRagConfig
from local_rag.errors import (
    EmptyDocumentError,
    EncryptedDocumentError,
    ExtractorMissingError,
    OcrRequiredError,
    UnsafeDocumentError,
    ValidationError,
)
from local_rag.ingest.chunker import MarkdownHeadingChunker, SpanChunk
from local_rag.ingest.extractor import (
    DEFERRED_LEGACY_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    extract_document,
)
from local_rag.recall.embedding import EmbeddingClient
from local_rag.security import normalize_posix_path, redact_secrets
from local_rag.storage.sqlite_store import SqliteStore
from local_rag.tokenizer import tokenize_for_index

IGNORED_DIRS: Set[str] = {
    ".git",
    ".svn",
    ".hg",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
}

DEFAULT_SENSITIVE_DIR_PATTERNS: Tuple[str, ...] = (
    "*凭据*",
    "*密钥*",
    "*secret*",
    "*credential*",
    "*private_key*",
    "*keystore*",
)


def _matches_any_pattern(name: str, rel_path: str, patterns: Sequence[str]) -> Optional[str]:
    low_name = name.lower()
    low_rel = rel_path.lower()
    for pat in patterns:
        p = (pat or "").strip().rstrip("/")
        if not p:
            continue
        pl = p.lower()
        if fnmatch.fnmatch(low_name, pl) or fnmatch.fnmatch(low_rel, pl) or fnmatch.fnmatch(low_rel, f"*/{pl}") or fnmatch.fnmatch(low_rel, f"{pl}/*"):
            return p
    return None


def _load_localragignore(root_dir: Path) -> List[str]:
    ignore_file = root_dir / ".localragignore"
    if not ignore_file.is_file():
        return []
    patterns: List[str] = []
    try:
        for line in ignore_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            patterns.append(s)
    except OSError:
        return []
    return patterns


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class _ScannedFile:
    abs_path: str  # POSIX normalized
    rel_path: str  # POSIX normalized (safe to expose)
    source_root: str  # POSIX normalized
    file_name: str
    file_ext: str
    disk_path: Path
    size_bytes: int
    mtime_ns: int


def _scan_target(
    raw_path: str,
    follow_symlinks: bool,
    existing_roots: Set[str],
    exclude_patterns: Optional[Sequence[str]] = None,
    include_extensions: Optional[Sequence[str]] = None,
) -> Tuple[bool, str, List[_ScannedFile], List[Dict[str, str]]]:
    """Safely scan file or directory; returns (is_dir, source_root_posix, files, skipped)."""
    p = Path(raw_path).expanduser()
    if not p.exists() and not p.is_symlink():
        raise ValidationError(f"Path does not exist: {raw_path}")
    if p.is_symlink() and not follow_symlinks:
        return (
            False,
            normalize_posix_path(str(p.parent.resolve())),
            [],
            [{"path": p.name, "reason": "symlink_skipped", "detail": "Symlinks disabled by default."}],
        )
    root_real = Path(os.path.realpath(str(p)))
    if not os.access(str(root_real), os.R_OK):
        raise ValidationError(f"Path is not readable: {raw_path}")

    allowed_exts: Optional[Set[str]] = None
    if include_extensions:
        allowed_exts = {
            (e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower())
            for e in include_extensions
            if e and e.strip()
        }

    skipped: List[Dict[str, str]] = []
    files: List[_ScannedFile] = []

    if root_real.is_file():
        st = os.stat(str(root_real))
        if not stat.S_ISREG(st.st_mode):
            skipped.append({"path": root_real.name, "reason": "failed", "detail": "Not a regular file."})
            return False, normalize_posix_path(str(root_real.parent)), files, skipped
        ext = root_real.suffix.lower()
        if allowed_exts is not None and ext not in allowed_exts:
            return False, normalize_posix_path(str(root_real.parent)), files, skipped
        if ext not in SUPPORTED_EXTENSIONS and ext not in DEFERRED_LEGACY_EXTENSIONS:
            skipped.append({"path": root_real.name, "reason": "extractor_missing", "detail": f"Unsupported extension {ext!r}."})
            return False, normalize_posix_path(str(root_real.parent)), files, skipped
        src_root = normalize_posix_path(str(root_real.parent))
        use_prefix = bool(existing_roots - {src_root})
        rel = f"{root_real.parent.name}/{root_real.name}" if use_prefix else root_real.name
        files.append(
            _ScannedFile(
                abs_path=normalize_posix_path(str(root_real)),
                rel_path=normalize_posix_path(rel),
                source_root=src_root,
                file_name=root_real.name,
                file_ext=ext,
                disk_path=root_real,
                size_bytes=st.st_size,
                mtime_ns=st.st_mtime_ns,
            )
        )
        return False, src_root, files, skipped

    if not root_real.is_dir():
        raise ValidationError(f"Path is neither regular file nor directory: {raw_path}")

    src_root = normalize_posix_path(str(root_real))
    root_real_str = str(root_real)
    # Reject importing a root directory that itself matches sensitive credential directory patterns
    sens_root = _matches_any_pattern(root_real.name, root_real.name, DEFAULT_SENSITIVE_DIR_PATTERNS)
    if sens_root is not None:
        skipped.append(
            {
                "path": root_real.name,
                "reason": "sensitive_dir_skipped",
                "detail": f"Blocked sensitive directory matching {sens_root!r}.",
            }
        )
        return True, src_root, files, skipped

    user_excludes = list(exclude_patterns or []) + _load_localragignore(root_real)
    # Namespace rel_path if another distinct source_root already lives in the same kb
    use_root_prefix = bool(existing_roots - {src_root})
    visited_dirs: Set[Tuple[int, int]] = set()
    root_st = os.stat(root_real_str)
    visited_dirs.add((root_st.st_dev, root_st.st_ino))

    def _walk(dir_path: Path) -> None:
        try:
            entries = sorted(os.scandir(str(dir_path)), key=lambda e: e.name)
        except OSError as exc:
            rel_d = normalize_posix_path(os.path.relpath(str(dir_path), root_real_str))
            skipped.append({"path": rel_d, "reason": "failed", "detail": str(exc)})
            return
        for entry in entries:
            name = entry.name
            if not name or name.startswith(".") or name.startswith("~$"):
                continue
            entry_path = Path(entry.path)
            rel_raw = normalize_posix_path(os.path.relpath(str(entry_path), root_real_str))
            rel_display = f"{root_real.name}/{rel_raw}" if use_root_prefix else rel_raw
            try:
                lst = os.lstat(entry.path)
            except OSError as exc:
                skipped.append({"path": rel_display, "reason": "failed", "detail": str(exc)})
                continue
            is_link = stat.S_ISLNK(lst.st_mode)
            if is_link:
                if not follow_symlinks:
                    skipped.append(
                        {"path": rel_display, "reason": "symlink_skipped", "detail": "Symlink skipped (follow_symlinks=false)."}
                    )
                    continue
                target_real = os.path.realpath(entry.path)
                try:
                    common = os.path.commonpath([root_real_str, target_real])
                except ValueError:
                    common = ""
                if common != root_real_str:
                    skipped.append(
                        {"path": rel_display, "reason": "symlink_skipped", "detail": "Symlink escapes source root."}
                    )
                    continue
                try:
                    st = os.stat(target_real)
                except OSError as exc:
                    skipped.append({"path": rel_display, "reason": "failed", "detail": str(exc)})
                    continue
                resolved_path = Path(target_real)
            else:
                st = lst
                resolved_path = entry_path

            if stat.S_ISDIR(st.st_mode):
                if name in IGNORED_DIRS:
                    continue
                sens_hit = _matches_any_pattern(name, rel_raw, DEFAULT_SENSITIVE_DIR_PATTERNS)
                if sens_hit is not None:
                    skipped.append(
                        {
                            "path": rel_display,
                            "reason": "sensitive_dir_skipped",
                            "detail": f"Auto-skipped sensitive directory matching {sens_hit!r}.",
                        }
                    )
                    continue
                if _matches_any_pattern(name, rel_raw, user_excludes) is not None:
                    continue
                dev_ino = (st.st_dev, st.st_ino)
                if dev_ino in visited_dirs:
                    continue
                visited_dirs.add(dev_ino)
                _walk(resolved_path)
                continue

            if not stat.S_ISREG(st.st_mode):
                skipped.append(
                    {"path": rel_display, "reason": "failed", "detail": "Skipped non-regular file (FIFO/socket/device)."}
                )
                continue

            if _matches_any_pattern(name, rel_raw, user_excludes) is not None:
                continue

            ext = resolved_path.suffix.lower()
            if allowed_exts is not None and ext not in allowed_exts:
                continue
            if ext not in SUPPORTED_EXTENSIONS and ext not in DEFERRED_LEGACY_EXTENSIONS:
                continue
            files.append(
                _ScannedFile(
                    abs_path=normalize_posix_path(os.path.realpath(str(resolved_path))),
                    rel_path=rel_display,
                    source_root=src_root,
                    file_name=name,
                    file_ext=ext,
                    disk_path=resolved_path,
                    size_bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                )
            )

    _walk(root_real)
    files.sort(key=lambda f: f.abs_path)
    return True, src_root, files, skipped


def _compute_embeddings_with_cache(
    store: SqliteStore,
    embedder: EmbeddingClient,
    items: List[Tuple[str, str]],  # (text_sha256, embed_input)
) -> Tuple[Dict[str, Optional[bytes]], Optional[str], Optional[int], List[str]]:
    """Resolve embeddings via local SQLite cache first, calling API only for misses."""
    if not embedder.produces_vectors or not items:
        return {}, None, None, []
    model_key = embedder.model_key
    expected_dim = embedder.expected_dim
    unique_map: Dict[str, str] = {}
    for h, txt in items:
        if h not in unique_map:
            unique_map[h] = txt

    cached = store.get_cached_embeddings(model_key, list(unique_map.keys()), expected_dim=expected_dim)
    result: Dict[str, Optional[bytes]] = {}
    resolved_dim: Optional[int] = expected_dim
    missing_hashes: List[str] = []
    for h in unique_map:
        if h in cached:
            blob, dim = cached[h]
            result[h] = blob
            if resolved_dim is None:
                resolved_dim = dim
        else:
            missing_hashes.append(h)

    warnings: List[str] = []
    if missing_hashes:
        texts = [unique_map[h] for h in missing_hashes]
        blobs, dim = embedder.embed_documents(texts)
        if dim is not None:
            resolved_dim = dim
        to_cache: List[Tuple[str, int, str, bytes]] = []
        for h, blob in zip(missing_hashes, blobs):
            result[h] = blob
            if blob is not None and resolved_dim is not None:
                to_cache.append((model_key, resolved_dim, h, blob))
        if to_cache:
            store.put_cached_embeddings(to_cache)

    return result, model_key, resolved_dim, warnings


def _backfill_doc_embeddings(
    store: SqliteStore,
    embedder: EmbeddingClient,
    doc_id: str,
    target_profiles: List[str],
) -> bool:
    """Backfill missing/mismatched vectors for an existing ready document without re-chunking."""
    if not embedder.produces_vectors:
        return False
    rows = store.get_chunks_needing_embedding(
        doc_id=doc_id,
        profiles=target_profiles,
        model_id=embedder.model_key,
        dim=embedder.expected_dim,
    )
    if not rows:
        return False
    items: List[Tuple[str, str]] = []
    for r in rows:
        spath = r["section_path"] or ""
        raw = r["raw_text"]
        inp = f"【章节路径：{spath}】\n\n{raw}" if spath else raw
        items.append((r["embed_text_sha256"], inp))
    vec_map, model_key, dim, _ = _compute_embeddings_with_cache(store, embedder, items)
    updates: List[Tuple[int, Optional[str], Optional[int], Optional[bytes]]] = []
    for r in rows:
        blob = vec_map.get(r["embed_text_sha256"])
        updates.append((r["chunk_rowid"], model_key if blob is not None else None, dim if blob is not None else None, blob))
    store.update_chunk_embeddings(updates)
    return True


def ingest_source(
    store: SqliteStore,
    embedder: EmbeddingClient,
    config: LocalRagConfig,
    path: str,
    kb_name: str = "default",
    prune_missing: bool = False,
    build_fine: bool = True,
    force_reindex: bool = False,
    follow_symlinks: bool = False,
    exclude_patterns: Optional[Sequence[str]] = None,
    include_extensions: Optional[Sequence[str]] = None,
    operation_id: Optional[str] = None,
    watch: Optional[bool] = None,
    sync_budget_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute full audit-hardened incremental ingestion pipeline."""
    warnings: List[str] = []
    if watch:
        warnings.append("`watch=true` is deferred to v0.1 and ignored in Demo v0.0.1-alpha.")
    if sync_budget_sec is not None:
        warnings.append("`sync_budget_sec` async queue is deferred to v0.1; running synchronously.")

    req_payload = {
        "path": normalize_posix_path(str(Path(path).expanduser())),
        "kb_name": kb_name,
        "prune_missing": bool(prune_missing),
        "build_fine": bool(build_fine),
        "force_reindex": bool(force_reindex),
        "follow_symlinks": bool(follow_symlinks),
        "exclude_patterns": list(exclude_patterns or []),
        "include_extensions": list(include_extensions or []),
    }
    if operation_id:
        replay = store.check_idempotency("kb_add_source", operation_id, kb_name, req_payload)
        if replay is not None:
            replay["idempotent_replay"] = True
            return replay

    existing_roots = store.list_source_roots(kb_name)
    is_dir, src_root, scanned, skipped = _scan_target(
        path,
        follow_symlinks=follow_symlinks,
        existing_roots=existing_roots,
        exclude_patterns=exclude_patterns,
        include_extensions=include_extensions,
    )
    tokenizer_backend = store.get_index_tokenizer_backend()

    struct_chunker = MarkdownHeadingChunker(
        profile_id="struct",
        max_chunk_chars=config.struct_max_chars,
        overlap=config.struct_overlap,
    )
    fine_chunker = MarkdownHeadingChunker(
        profile_id="fine",
        max_chunk_chars=config.fine_max_chars,
        overlap=config.fine_overlap,
    )
    target_profiles = ["struct", "fine"] if build_fine else ["struct"]
    required_statuses = {"ready_dual"} if build_fine else {"ready_primary", "ready_dual"}

    indexed_new = 0
    reindexed_updated = 0
    backfilled_embeddings = 0
    renamed_reused = 0
    unchanged_skipped = 0

    for sf in scanned:
        existing = store.get_document_by_abs_path(kb_name, sf.abs_path)

        # Step 1: Fast-path check for existing ready document with matching stat or SHA-256 (A-01)
        if (
            existing is not None
            and not force_reindex
            and existing["status"] in required_statuses
        ):
            same_stat = (
                existing["size_bytes"] == sf.size_bytes
                and existing["mtime_ns"] == sf.mtime_ns
            )
            file_sha = existing["content_sha256"] if same_stat else _sha256_file(sf.disk_path)
            if same_stat or file_sha == existing["content_sha256"]:
                if not same_stat:
                    store.touch_document_stat(existing["doc_id"], sf.size_bytes, sf.mtime_ns)
                try:
                    did_backfill = _backfill_doc_embeddings(
                        store, embedder, existing["doc_id"], target_profiles
                    )
                except Exception as exc:
                    warnings.append(
                        f"Embedding backfill failed for {sf.rel_path}: {redact_secrets(str(exc), config.embed_api_key)}"
                    )
                    did_backfill = False
                if did_backfill:
                    backfilled_embeddings += 1
                else:
                    unchanged_skipped += 1
                continue
        else:
            file_sha = _sha256_file(sf.disk_path)

        # Step 2: Safe rename reuse (A-02) - only for new path, matching sha256 + ext + ready status + gone old path
        if existing is None and not force_reindex:
            candidates = store.find_rename_candidates(kb_name, file_sha, sf.file_ext, required_statuses)
            chosen = None
            sf_parent = os.path.dirname(sf.abs_path)
            # Prefer same parent dir, then same source_root, then doc_id
            candidates.sort(
                key=lambda r: (
                    0 if os.path.dirname(r["abs_path"]) == sf_parent else 1,
                    0 if r["source_root"] == sf.source_root else 1,
                    r["doc_id"],
                )
            )
            for cand in candidates:
                if not os.path.lexists(cand["abs_path"]):
                    chosen = cand
                    break
            if chosen is not None:
                store.update_document_path_on_rename(
                    doc_id=chosen["doc_id"],
                    abs_path=sf.abs_path,
                    source_root=sf.source_root,
                    rel_path=sf.rel_path,
                    file_name=sf.file_name,
                    file_ext=sf.file_ext,
                    size_bytes=sf.size_bytes,
                    mtime_ns=sf.mtime_ns,
                )
                try:
                    _backfill_doc_embeddings(store, embedder, chosen["doc_id"], target_profiles)
                except Exception as exc:
                    warnings.append(
                        f"Embedding backfill on rename failed for {sf.rel_path}: {redact_secrets(str(exc), config.embed_api_key)}"
                    )
                renamed_reused += 1
                continue

        # Step 3: Extract, chunk, embed, and write in a single atomic transaction
        doc_id = existing["doc_id"] if existing is not None else str(uuid.uuid4())
        try:
            extracted = extract_document(sf.disk_path, ocr_plugin=config.ocr_plugin)
        except EncryptedDocumentError as exc:
            detail = redact_secrets(str(exc), config.embed_api_key)
            store.upsert_failed_document(
                doc_id, kb_name, sf.source_root, sf.abs_path, sf.rel_path, sf.file_name,
                sf.file_ext, sf.size_bytes, sf.mtime_ns, file_sha, "encrypted_skipped", exc.code, detail,
            )
            skipped.append({"path": sf.rel_path, "reason": "encrypted_skipped", "detail": detail})
            continue
        except OcrRequiredError as exc:
            detail = redact_secrets(str(exc), config.embed_api_key)
            store.upsert_failed_document(
                doc_id, kb_name, sf.source_root, sf.abs_path, sf.rel_path, sf.file_name,
                sf.file_ext, sf.size_bytes, sf.mtime_ns, file_sha, "ocr_required", exc.code, detail,
            )
            skipped.append({"path": sf.rel_path, "reason": "ocr_required", "detail": detail})
            continue
        except ExtractorMissingError as exc:
            detail = redact_secrets(str(exc), config.embed_api_key)
            store.upsert_failed_document(
                doc_id, kb_name, sf.source_root, sf.abs_path, sf.rel_path, sf.file_name,
                sf.file_ext, sf.size_bytes, sf.mtime_ns, file_sha, "extractor_missing", exc.code, detail,
            )
            skipped.append({"path": sf.rel_path, "reason": "extractor_missing", "detail": detail})
            continue
        except UnsafeDocumentError as exc:
            detail = redact_secrets(str(exc), config.embed_api_key)
            store.upsert_failed_document(
                doc_id, kb_name, sf.source_root, sf.abs_path, sf.rel_path, sf.file_name,
                sf.file_ext, sf.size_bytes, sf.mtime_ns, file_sha, "unsafe_document", exc.code, detail,
            )
            skipped.append({"path": sf.rel_path, "reason": "unsafe_document", "detail": detail})
            continue
        except EmptyDocumentError as exc:
            detail = redact_secrets(str(exc), config.embed_api_key)
            store.upsert_failed_document(
                doc_id, kb_name, sf.source_root, sf.abs_path, sf.rel_path, sf.file_name,
                sf.file_ext, sf.size_bytes, sf.mtime_ns, file_sha, "failed", exc.code, detail,
            )
            skipped.append({"path": sf.rel_path, "reason": "failed", "detail": detail})
            continue
        except Exception as exc:
            detail = redact_secrets(str(exc), config.embed_api_key)[:500]
            store.upsert_failed_document(
                doc_id, kb_name, sf.source_root, sf.abs_path, sf.rel_path, sf.file_name,
                sf.file_ext, sf.size_bytes, sf.mtime_ns, file_sha, "failed", "EXTRACT_ERROR", detail,
            )
            skipped.append({"path": sf.rel_path, "reason": "failed", "detail": detail})
            continue

        norm_text = extracted.normalized_text
        all_chunks: List[SpanChunk] = struct_chunker.chunk(norm_text, doc_id)
        if build_fine:
            all_chunks.extend(fine_chunker.chunk(norm_text, doc_id))

        if not all_chunks:
            store.upsert_failed_document(
                doc_id, kb_name, sf.source_root, sf.abs_path, sf.rel_path, sf.file_name,
                sf.file_ext, sf.size_bytes, sf.mtime_ns, file_sha, "failed", "EMPTY_CHUNKS", "Chunker emitted 0 chunks.",
            )
            skipped.append({"path": sf.rel_path, "reason": "failed", "detail": "Chunker emitted 0 chunks."})
            continue

        embed_items: List[Tuple[str, str]] = []
        chunk_hashes: List[str] = []
        for ch in all_chunks:
            inp = ch.embed_input()
            eh = _sha256_text(inp)
            chunk_hashes.append(eh)
            embed_items.append((eh, inp))

        vec_map: Dict[str, Optional[bytes]] = {}
        model_key: Optional[str] = None
        dim: Optional[int] = None
        if embedder.produces_vectors:
            try:
                vec_map, model_key, dim, ew = _compute_embeddings_with_cache(store, embedder, embed_items)
                warnings.extend(ew)
            except Exception as exc:
                warnings.append(
                    f"Embedding failed for {sf.rel_path} (stored FTS5-only for safe retry): "
                    f"{redact_secrets(str(exc), config.embed_api_key)}"
                )
                vec_map, model_key, dim = {}, None, None

        chunk_records: List[Dict[str, Any]] = []
        for ch, eh in zip(all_chunks, chunk_hashes):
            blob = vec_map.get(eh)
            # B-01: FTS5 indexes ONLY section_path + raw_text (never repeated continuation table headers)
            fts_source = f"{ch.section_path}\n{ch.raw_text}" if ch.section_path else ch.raw_text
            chunk_records.append(
                {
                    "chunk_uid": ch.chunk_uid,
                    "kb_name": kb_name,
                    "profile_id": ch.profile_id,
                    "doc_id": doc_id,
                    "ord_index": ch.ord_index,
                    "total_count": ch.total_count,
                    "char_start": ch.char_start,
                    "char_end": ch.char_end,
                    "section_path": ch.section_path,
                    "raw_text": ch.raw_text,
                    "display_prefix": ch.display_prefix,
                    "embed_text_sha256": eh,
                    "embedding_model_id": model_key if blob is not None else None,
                    "embedding_dim": dim if blob is not None else None,
                    "embedding_blob": blob,
                    "tokenized_text": tokenize_for_index(fts_source, backend=tokenizer_backend),
                }
            )

        new_status = "ready_dual" if build_fine else "ready_primary"
        store.replace_document_with_chunks(
            doc_record={
                "doc_id": doc_id,
                "kb_name": kb_name,
                "source_root": sf.source_root,
                "abs_path": sf.abs_path,
                "rel_path": sf.rel_path,
                "file_name": sf.file_name,
                "file_ext": sf.file_ext,
                "size_bytes": sf.size_bytes,
                "mtime_ns": sf.mtime_ns,
                "content_sha256": file_sha,
                "norm_char_len": len(norm_text),
                "status": new_status,
            },
            chunk_records=chunk_records,
        )
        if existing is None:
            indexed_new += 1
        else:
            reindexed_updated += 1

    # Step 4: Deferred prune_missing strictly AFTER full scan & rename reuse (A-03)
    pruned_deleted = 0
    if is_dir and prune_missing:
        present_paths = {sf.abs_path for sf in scanned}
        pruned_deleted = store.prune_missing_under_prefix(kb_name, src_root, present_paths)

    counts = store.get_document_status_counts(kb_name)
    ready_dual = counts.get("ready_dual", 0)
    ready_primary = counts.get("ready_primary", 0) + ready_dual

    response: Dict[str, Any] = {
        "kb_name": kb_name,
        "status": "completed",
        "job_id": None,
        "embedding_mode": embedder.mode,
        "embedding_model_id": embedder.model_key if embedder.produces_vectors else None,
        "scanned_files": len(scanned),
        "indexed_new": indexed_new,
        "reindexed_updated": reindexed_updated,
        "backfilled_embeddings": backfilled_embeddings,
        "renamed_reused": renamed_reused,
        "unchanged_skipped": unchanged_skipped,
        "pruned_deleted": pruned_deleted,
        "ready_primary": ready_primary,
        "ready_dual": ready_dual,
        "skipped_details": skipped,
        "warnings": warnings,
    }
    if operation_id:
        store.save_idempotency_receipt("kb_add_source", operation_id, kb_name, req_payload, response)
    return response
