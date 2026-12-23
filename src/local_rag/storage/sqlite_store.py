"""Single-file SQLite WAL storage with FTS5, BLOB exact cosine, strict idempotency & ledger."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from local_rag.errors import IdempotencyConflictError, LocalRagError
from local_rag.recall.embedding import detect_vector_math_backend
from local_rag.security import normalize_posix_path
from local_rag.tokenizer import detect_default_tokenizer_backend

SCHEMA_VERSION = "2.0"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    kb_name TEXT NOT NULL,
    source_root TEXT NOT NULL,
    abs_path TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_ext TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    norm_char_len INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error_code TEXT,
    error_detail TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(kb_name, abs_path)
);
CREATE INDEX IF NOT EXISTS idx_doc_sha ON documents(kb_name, content_sha256);
CREATE INDEX IF NOT EXISTS idx_doc_kb_status ON documents(kb_name, status);
CREATE INDEX IF NOT EXISTS idx_doc_kb_rel ON documents(kb_name, rel_path);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_uid TEXT UNIQUE NOT NULL,
    kb_name TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    ord_index INTEGER NOT NULL,
    total_count INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL CHECK (char_end > char_start),
    section_path TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL,
    display_prefix TEXT NOT NULL DEFAULT '',
    embed_text_sha256 TEXT NOT NULL,
    embedding_model_id TEXT,
    embedding_dim INTEGER,
    embedding_blob BLOB,
    UNIQUE(doc_id, profile_id, ord_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_prof ON chunks(doc_id, profile_id, ord_index);
CREATE INDEX IF NOT EXISTS idx_chunks_kb_prof ON chunks(kb_name, profile_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    tokenized_text,
    kb_name UNINDEXED,
    profile_id UNINDEXED,
    doc_id UNINDEXED,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    text_sha256 TEXT NOT NULL,
    embedding_blob BLOB NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (model_id, dim, text_sha256)
);

CREATE TABLE IF NOT EXISTS comparisons (
    comparison_id TEXT PRIMARY KEY,
    kb_name TEXT NOT NULL,
    bucket_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    query_hash TEXT NOT NULL,
    query_preview TEXT NOT NULL,
    compare_style TEXT NOT NULL,
    slot_a_arm_id TEXT NOT NULL,
    slot_b_arm_id TEXT NOT NULL,
    span_jaccard REAL NOT NULL,
    containment_min REAL NOT NULL,
    status TEXT NOT NULL,
    created_at_epoch REAL NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(comparison_id, kb_name, bucket_id)
);
CREATE INDEX IF NOT EXISTS idx_cmp_session ON comparisons(kb_name, session_id, created_at_epoch);
CREATE INDEX IF NOT EXISTS idx_cmp_kb_status ON comparisons(kb_name, status);

CREATE TABLE IF NOT EXISTS comparison_ref_map (
    ref_id TEXT PRIMARY KEY,
    comparison_id TEXT NOT NULL REFERENCES comparisons(comparison_id),
    doc_id TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    ord_index INTEGER NOT NULL,
    chunk_uid TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ref_cmp ON comparison_ref_map(comparison_id);

CREATE TABLE IF NOT EXISTS preference_events (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id TEXT UNIQUE NOT NULL,
    kb_name TEXT NOT NULL,
    comparison_id TEXT NOT NULL,
    bucket_id TEXT NOT NULL,
    status TEXT NOT NULL,
    raw_choice TEXT NOT NULL,
    slot_a_arm_id TEXT NOT NULL,
    slot_b_arm_id TEXT NOT NULL,
    resolved_winner_arm TEXT,
    resolved_loser_arm TEXT,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (comparison_id, kb_name, bucket_id) REFERENCES comparisons(comparison_id, kb_name, bucket_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pref_one_active
    ON preference_events(comparison_id) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_pref_kb_status
    ON preference_events(kb_name, status, seq_id);

CREATE TABLE IF NOT EXISTS bandit_arms_state (
    kb_name TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    param_value REAL NOT NULL DEFAULT 0.0,
    effective_strength REAL NOT NULL DEFAULT 0.0,
    variance REAL NOT NULL DEFAULT 2.0,
    fisher_info REAL NOT NULL DEFAULT 0.0,
    comparisons_count INTEGER NOT NULL DEFAULT 0,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    ties INTEGER NOT NULL DEFAULT 0,
    both_bad INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (kb_name, scope_id, arm_id)
);

CREATE TABLE IF NOT EXISTS bandit_reset_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    kb_name TEXT NOT NULL,
    bucket_id TEXT,
    reason TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_search_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kb_name TEXT NOT NULL,
    session_id TEXT NOT NULL,
    bucket_id TEXT NOT NULL,
    interactive INTEGER NOT NULL,
    mode_requested TEXT NOT NULL,
    mode_executed TEXT NOT NULL,
    top1_cosine REAL,
    signal_type TEXT NOT NULL,
    created_at_epoch REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_log_session
    ON session_search_log(kb_name, session_id, created_at_epoch);

CREATE TABLE IF NOT EXISTS shadow_implicit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kb_name TEXT NOT NULL,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    meta_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS idempotency_receipts (
    tool_name TEXT NOT NULL,
    operation_id TEXT NOT NULL,
    kb_name TEXT NOT NULL,
    request_sha256 TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tool_name, operation_id)
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _request_fingerprint(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _path_prefix_clause(column: str, prefix: str) -> Tuple[str, List[Any]]:
    """Build case-sensitive, index-friendly POSIX prefix range predicate (A-03)."""
    norm = normalize_posix_path(prefix).strip()
    if not norm or norm == "/":
        return "1=1", []
    p = norm.rstrip("/")
    # ASCII '/' is 0x2F, '0' is 0x30 -> exact prefix boundary without LIKE wildcards or case fold
    return f"({column} = ? OR ({column} >= ? AND {column} < ?))", [p, p + "/", p + "0"]


class SqliteStore:
    """Single-file SQLite WAL store with explicit transaction control and safe permissions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.supports_load_extension = False
        self.vector_backend = detect_vector_math_backend()
        self._conn = self._open_and_init()

    def _open_and_init(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        old_umask: Optional[int] = None
        if os.name == "posix":
            try:
                os.chmod(str(self.db_path.parent), 0o700)
            except OSError:
                pass
            old_umask = os.umask(0o077)
        try:
            # A-06: isolation_level=None prevents implicit BEGIN DEFERRED deadlocks
            conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            # A-06: Set busy_timeout BEFORE journal_mode=WAL
            conn.execute("PRAGMA busy_timeout=5000;")
            for attempt in range(4):
                try:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" in str(exc).lower() and attempt < 3:
                        time.sleep(0.1 * (2 ** attempt))
                        continue
                    raise
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")

            # Probe FTS5 availability (R-08)
            try:
                conn.execute("CREATE VIRTUAL TABLE temp._fts5_probe USING fts5(x);")
                conn.execute("DROP TABLE temp._fts5_probe;")
            except sqlite3.OperationalError as exc:
                conn.close()
                raise LocalRagError(f"SQLite FTS5 extension is not available: {exc}", "FTS5_MISSING") from exc

            # Dynamically detect extension loading capability without assuming uv enables it
            self.supports_load_extension = hasattr(conn, "enable_load_extension")

            # Initialize schema inside explicit transaction
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in _SCHEMA_SQL.split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s + ";")
                conn.execute(
                    "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
                    ("schema_version", SCHEMA_VERSION),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
                    ("tokenizer_backend", detect_default_tokenizer_backend()),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
                    ("created_at", _utc_now()),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                conn.close()
                raise
        finally:
            if old_umask is not None:
                os.umask(old_umask)

        self._enforce_file_permissions()
        return conn

    def _enforce_file_permissions(self) -> None:
        if os.name != "posix":
            return
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(self.db_path) + suffix)
            if p.exists():
                try:
                    os.chmod(str(p), 0o600)
                except OSError:
                    pass

    def close(self) -> None:
        if self._conn is not None:
            self._enforce_file_permissions()
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    @contextlib.contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Explicit BEGIN IMMEDIATE transaction with bounded lock backoff."""
        for attempt in range(4):
            try:
                self._conn.execute("BEGIN IMMEDIATE;")
                break
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() and attempt < 3:
                    time.sleep(0.08 * (2 ** attempt))
                    continue
                raise
        try:
            yield self._conn
            self._conn.execute("COMMIT;")
        except Exception:
            try:
                self._conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        self._enforce_file_permissions()

    # ---------- Schema & Tokenizer Meta ----------

    def get_index_tokenizer_backend(self) -> str:
        row = self._conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'tokenizer_backend'"
        ).fetchone()
        return str(row["value"]) if row else detect_default_tokenizer_backend()

    # ---------- Idempotency (A-04) ----------

    def check_idempotency(
        self, tool_name: str, operation_id: str, kb_name: str, req_payload: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        fp = _request_fingerprint(req_payload)
        row = self._conn.execute(
            "SELECT kb_name, request_sha256, response_json FROM idempotency_receipts "
            "WHERE tool_name = ? AND operation_id = ?",
            (tool_name, operation_id),
        ).fetchone()
        if row is None:
            return None
        if row["kb_name"] != kb_name or row["request_sha256"] != fp:
            raise IdempotencyConflictError(
                f"operation_id {operation_id!r} was already used for {tool_name} with different parameters."
            )
        return json.loads(row["response_json"])

    def save_idempotency_receipt(
        self,
        tool_name: str,
        operation_id: str,
        kb_name: str,
        req_payload: Dict[str, Any],
        response: Dict[str, Any],
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        fp = _request_fingerprint(req_payload)
        payload = json.dumps(response, ensure_ascii=False)
        if conn is not None:
            conn.execute(
                "INSERT INTO idempotency_receipts(tool_name, operation_id, kb_name, request_sha256, response_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (tool_name, operation_id, kb_name, fp, payload, _utc_now()),
            )
            return
        with self.write_transaction() as c:
            c.execute(
                "INSERT OR IGNORE INTO idempotency_receipts(tool_name, operation_id, kb_name, request_sha256, response_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (tool_name, operation_id, kb_name, fp, payload, _utc_now()),
            )

    # ---------- Documents & Chunks ----------

    def list_source_roots(self, kb_name: str) -> Set[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT source_root FROM documents WHERE kb_name = ?", (kb_name,)
        ).fetchall()
        return {str(r["source_root"]) for r in rows}

    def get_document_by_abs_path(self, kb_name: str, abs_path: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE kb_name = ? AND abs_path = ?",
            (kb_name, abs_path),
        ).fetchone()
        return dict(row) if row else None

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def touch_document_stat(self, doc_id: str, size_bytes: int, mtime_ns: int) -> None:
        with self.write_transaction() as c:
            c.execute(
                "UPDATE documents SET size_bytes = ?, mtime_ns = ?, updated_at = ? WHERE doc_id = ?",
                (size_bytes, mtime_ns, _utc_now(), doc_id),
            )

    def find_rename_candidates(
        self, kb_name: str, content_sha256: str, file_ext: str, required_statuses: Set[str]
    ) -> List[Dict[str, Any]]:
        placeholders = ",".join("?" for _ in required_statuses)
        rows = self._conn.execute(
            f"SELECT * FROM documents WHERE kb_name = ? AND content_sha256 = ? "
            f"AND file_ext = ? AND status IN ({placeholders})",
            [kb_name, content_sha256, file_ext, *sorted(required_statuses)],
        ).fetchall()
        return [dict(r) for r in rows]

    def update_document_path_on_rename(
        self,
        doc_id: str,
        abs_path: str,
        source_root: str,
        rel_path: str,
        file_name: str,
        file_ext: str,
        size_bytes: int,
        mtime_ns: int,
    ) -> None:
        with self.write_transaction() as c:
            c.execute(
                "UPDATE documents SET abs_path = ?, source_root = ?, rel_path = ?, file_name = ?, "
                "file_ext = ?, size_bytes = ?, mtime_ns = ?, updated_at = ? WHERE doc_id = ?",
                (abs_path, source_root, rel_path, file_name, file_ext, size_bytes, mtime_ns, _utc_now(), doc_id),
            )

    def _delete_doc_chunks_in_tx(self, conn: sqlite3.Connection, doc_id: str) -> None:
        """Application-layer atomic FTS5 + chunks cleanup (never relies on virtual-table CASCADE)."""
        rowids = [
            int(r["chunk_rowid"])
            for r in conn.execute("SELECT chunk_rowid FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        ]
        for start in range(0, len(rowids), 500):
            batch = rowids[start : start + 500]
            ph = ",".join("?" for _ in batch)
            conn.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({ph})", batch)
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def upsert_failed_document(
        self,
        doc_id: str,
        kb_name: str,
        source_root: str,
        abs_path: str,
        rel_path: str,
        file_name: str,
        file_ext: str,
        size_bytes: int,
        mtime_ns: int,
        content_sha256: str,
        status: str,
        error_code: str,
        error_detail: str,
    ) -> None:
        with self.write_transaction() as c:
            self._delete_doc_chunks_in_tx(c, doc_id)
            c.execute(
                """
                INSERT INTO documents(
                    doc_id, kb_name, source_root, abs_path, rel_path, file_name, file_ext,
                    size_bytes, mtime_ns, content_sha256, norm_char_len, status, error_code, error_detail, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_root=excluded.source_root, abs_path=excluded.abs_path,
                    rel_path=excluded.rel_path, file_name=excluded.file_name, file_ext=excluded.file_ext,
                    size_bytes=excluded.size_bytes, mtime_ns=excluded.mtime_ns,
                    content_sha256=excluded.content_sha256, norm_char_len=0,
                    status=excluded.status, error_code=excluded.error_code,
                    error_detail=excluded.error_detail, updated_at=excluded.updated_at
                """,
                (
                    doc_id, kb_name, source_root, abs_path, rel_path, file_name, file_ext,
                    size_bytes, mtime_ns, content_sha256, status, error_code, error_detail[:500], _utc_now(),
                ),
            )

    def replace_document_with_chunks(
        self, doc_record: Dict[str, Any], chunk_records: List[Dict[str, Any]]
    ) -> None:
        now = _utc_now()
        with self.write_transaction() as c:
            self._delete_doc_chunks_in_tx(c, doc_record["doc_id"])
            c.execute(
                """
                INSERT INTO documents(
                    doc_id, kb_name, source_root, abs_path, rel_path, file_name, file_ext,
                    size_bytes, mtime_ns, content_sha256, norm_char_len, status, error_code, error_detail, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_root=excluded.source_root, abs_path=excluded.abs_path,
                    rel_path=excluded.rel_path, file_name=excluded.file_name, file_ext=excluded.file_ext,
                    size_bytes=excluded.size_bytes, mtime_ns=excluded.mtime_ns,
                    content_sha256=excluded.content_sha256, norm_char_len=excluded.norm_char_len,
                    status=excluded.status, error_code=NULL, error_detail=NULL, updated_at=excluded.updated_at
                """,
                (
                    doc_record["doc_id"],
                    doc_record["kb_name"],
                    doc_record["source_root"],
                    doc_record["abs_path"],
                    doc_record["rel_path"],
                    doc_record["file_name"],
                    doc_record["file_ext"],
                    doc_record["size_bytes"],
                    doc_record["mtime_ns"],
                    doc_record["content_sha256"],
                    doc_record["norm_char_len"],
                    doc_record["status"],
                    now,
                ),
            )
            for ch in chunk_records:
                cur = c.execute(
                    """
                    INSERT INTO chunks(
                        chunk_uid, kb_name, profile_id, doc_id, ord_index, total_count,
                        char_start, char_end, section_path, raw_text, display_prefix,
                        embed_text_sha256, embedding_model_id, embedding_dim, embedding_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch["chunk_uid"],
                        ch["kb_name"],
                        ch["profile_id"],
                        ch["doc_id"],
                        ch["ord_index"],
                        ch["total_count"],
                        ch["char_start"],
                        ch["char_end"],
                        ch["section_path"],
                        ch["raw_text"],
                        ch["display_prefix"],
                        ch["embed_text_sha256"],
                        ch["embedding_model_id"],
                        ch["embedding_dim"],
                        ch["embedding_blob"],
                    ),
                )
                rowid = cur.lastrowid
                c.execute(
                    "INSERT INTO chunks_fts(rowid, tokenized_text, kb_name, profile_id, doc_id) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (rowid, ch["tokenized_text"], ch["kb_name"], ch["profile_id"], ch["doc_id"]),
                )

    def prune_missing_under_prefix(
        self, kb_name: str, dir_prefix: str, present_abs_paths: Set[str]
    ) -> int:
        clause, params = _path_prefix_clause("abs_path", dir_prefix)
        rows = self._conn.execute(
            f"SELECT doc_id, abs_path FROM documents WHERE kb_name = ? AND {clause}",
            [kb_name, *params],
        ).fetchall()
        to_delete = [str(r["doc_id"]) for r in rows if str(r["abs_path"]) not in present_abs_paths]
        if not to_delete:
            return 0
        with self.write_transaction() as c:
            for doc_id in to_delete:
                self._delete_doc_chunks_in_tx(c, doc_id)
                c.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return len(to_delete)

    # ---------- Embedding Cache & Backfill ----------

    def get_cached_embeddings(
        self, model_id: str, text_hashes: Sequence[str], expected_dim: Optional[int] = None
    ) -> Dict[str, Tuple[bytes, int]]:
        if not text_hashes:
            return {}
        out: Dict[str, Tuple[bytes, int]] = {}
        for start in range(0, len(text_hashes), 400):
            batch = list(text_hashes[start : start + 400])
            ph = ",".join("?" for _ in batch)
            if expected_dim is not None:
                rows = self._conn.execute(
                    f"SELECT text_sha256, embedding_blob, dim FROM embedding_cache "
                    f"WHERE model_id = ? AND dim = ? AND text_sha256 IN ({ph})",
                    [model_id, expected_dim, *batch],
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT text_sha256, embedding_blob, dim FROM embedding_cache "
                    f"WHERE model_id = ? AND text_sha256 IN ({ph}) ORDER BY created_at DESC",
                    [model_id, *batch],
                ).fetchall()
            for r in rows:
                h = str(r["text_sha256"])
                if h not in out:
                    out[h] = (bytes(r["embedding_blob"]), int(r["dim"]))
        return out

    def put_cached_embeddings(self, entries: Sequence[Tuple[str, int, str, bytes]]) -> None:
        if not entries:
            return
        now = _utc_now()
        with self.write_transaction() as c:
            c.executemany(
                "INSERT OR REPLACE INTO embedding_cache(model_id, dim, text_sha256, embedding_blob, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                [(m, d, h, b, now) for (m, d, h, b) in entries],
            )

    def get_chunks_needing_embedding(
        self, doc_id: str, profiles: Sequence[str], model_id: str, dim: Optional[int]
    ) -> List[Dict[str, Any]]:
        ph = ",".join("?" for _ in profiles)
        if dim is not None:
            rows = self._conn.execute(
                f"SELECT chunk_rowid, section_path, raw_text, embed_text_sha256 FROM chunks "
                f"WHERE doc_id = ? AND profile_id IN ({ph}) "
                f"AND (embedding_blob IS NULL OR embedding_model_id != ? OR embedding_dim != ?)",
                [doc_id, *profiles, model_id, dim],
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT chunk_rowid, section_path, raw_text, embed_text_sha256 FROM chunks "
                f"WHERE doc_id = ? AND profile_id IN ({ph}) "
                f"AND (embedding_blob IS NULL OR embedding_model_id != ?)",
                [doc_id, *profiles, model_id],
            ).fetchall()
        return [dict(r) for r in rows]

    def update_chunk_embeddings(
        self, updates: Sequence[Tuple[int, Optional[str], Optional[int], Optional[bytes]]]
    ) -> None:
        if not updates:
            return
        with self.write_transaction() as c:
            c.executemany(
                "UPDATE chunks SET embedding_model_id = ?, embedding_dim = ?, embedding_blob = ? "
                "WHERE chunk_rowid = ?",
                [(m, d, b, rid) for (rid, m, d, b) in updates],
            )

    # ---------- Retrieval Queries ----------

    def filter_doc_ids_by_prefix(self, kb_name: str, path_prefix: Optional[str]) -> Optional[List[str]]:
        if not path_prefix or not path_prefix.strip():
            return None
        norm = normalize_posix_path(path_prefix).strip()
        if norm == "/":
            return None
        col = "abs_path" if norm.startswith("/") else "rel_path"
        clause, params = _path_prefix_clause(col, norm)
        rows = self._conn.execute(
            f"SELECT doc_id FROM documents WHERE kb_name = ? AND status IN ('ready_primary','ready_dual') AND {clause}",
            [kb_name, *params],
        ).fetchall()
        return [str(r["doc_id"]) for r in rows]

    def get_vector_coverage(
        self, kb_name: str, profile_id: str, model_id: str, dim: Optional[int], doc_ids: Optional[List[str]] = None
    ) -> Tuple[int, int]:
        """Return (matched_vector_chunks, total_chunks) for A-01 partial coverage guard."""
        if doc_ids is not None and not doc_ids:
            return 0, 0
        where = ["kb_name = ?", "profile_id = ?"]
        params: List[Any] = [kb_name, profile_id]
        if doc_ids is not None:
            ph = ",".join("?" for _ in doc_ids)
            where.append(f"doc_id IN ({ph})")
            params.extend(doc_ids)
        base_where = " AND ".join(where)
        total = int(
            self._conn.execute(f"SELECT COUNT(*) AS c FROM chunks WHERE {base_where}", params).fetchone()["c"]
        )
        if total == 0:
            return 0, 0
        if dim is not None:
            matched = int(
                self._conn.execute(
                    f"SELECT COUNT(*) AS c FROM chunks WHERE {base_where} "
                    f"AND embedding_blob IS NOT NULL AND embedding_model_id = ? AND embedding_dim = ?",
                    [*params, model_id, dim],
                ).fetchone()["c"]
            )
        else:
            matched = int(
                self._conn.execute(
                    f"SELECT COUNT(*) AS c FROM chunks WHERE {base_where} "
                    f"AND embedding_blob IS NOT NULL AND embedding_model_id = ?",
                    [*params, model_id],
                ).fetchone()["c"]
            )
        return matched, total

    def search_fts5(
        self,
        kb_name: str,
        profile_id: str,
        match_expr: str,
        limit: int,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Tuple[int, float]]:
        """Return [(chunk_rowid, raw_bm25_negative_score)] ordered by FTS5 relevance."""
        if not match_expr:
            return []
        if doc_ids is not None and not doc_ids:
            return []
        where = ["chunks_fts MATCH ?", "kb_name = ?", "profile_id = ?"]
        params: List[Any] = [match_expr, kb_name, profile_id]
        if doc_ids is not None:
            ph = ",".join("?" for _ in doc_ids)
            where.append(f"doc_id IN ({ph})")
            params.extend(doc_ids)
        sql = (
            f"SELECT rowid, bm25(chunks_fts) AS score FROM chunks_fts "
            f"WHERE {' AND '.join(where)} ORDER BY score ASC, rowid ASC LIMIT ?"
        )
        params.append(limit)
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(int(r["rowid"]), float(r["score"])) for r in rows]

    def fetch_vector_blobs(
        self,
        kb_name: str,
        profile_id: str,
        model_id: str,
        dim: int,
        doc_ids: Optional[List[str]] = None,
        rowids: Optional[Sequence[int]] = None,
    ) -> List[Tuple[int, bytes]]:
        if doc_ids is not None and not doc_ids:
            return []
        if rowids is not None and not rowids:
            return []
        where = [
            "kb_name = ?",
            "profile_id = ?",
            "embedding_model_id = ?",
            "embedding_dim = ?",
            "embedding_blob IS NOT NULL",
        ]
        params: List[Any] = [kb_name, profile_id, model_id, dim]
        if doc_ids is not None:
            ph = ",".join("?" for _ in doc_ids)
            where.append(f"doc_id IN ({ph})")
            params.extend(doc_ids)
        if rowids is not None:
            ph = ",".join("?" for _ in rowids)
            where.append(f"chunk_rowid IN ({ph})")
            params.extend(rowids)
        rows = self._conn.execute(
            f"SELECT chunk_rowid, embedding_blob FROM chunks WHERE {' AND '.join(where)}",
            params,
        ).fetchall()
        return [(int(r["chunk_rowid"]), bytes(r["embedding_blob"])) for r in rows]

    def fetch_chunks_by_rowids(self, rowids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        if not rowids:
            return {}
        out: Dict[int, Dict[str, Any]] = {}
        for start in range(0, len(rowids), 400):
            batch = list(rowids[start : start + 400])
            ph = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"""
                SELECT c.chunk_rowid, c.chunk_uid, c.kb_name, c.profile_id, c.doc_id,
                       c.ord_index, c.total_count, c.char_start, c.char_end,
                       c.section_path, c.raw_text, c.display_prefix,
                       d.rel_path, d.file_name
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_rowid IN ({ph})
                """,
                batch,
            ).fetchall()
            for r in rows:
                out[int(r["chunk_rowid"])] = dict(r)
        return out

    def fetch_chunk_by_uid(self, chunk_uid: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            """
            SELECT c.chunk_rowid, c.chunk_uid, c.kb_name, c.profile_id, c.doc_id,
                   c.ord_index, c.total_count, c.char_start, c.char_end,
                   c.section_path, c.raw_text, c.display_prefix,
                   d.rel_path, d.file_name
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.chunk_uid = ?
            """,
            (chunk_uid,),
        ).fetchone()
        return dict(row) if row else None

    def fetch_doc_neighbor_chunks(
        self, doc_id: str, profile_id: str, start_ord: int, end_ord: int
    ) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT c.chunk_rowid, c.chunk_uid, c.kb_name, c.profile_id, c.doc_id,
                   c.ord_index, c.total_count, c.char_start, c.char_end,
                   c.section_path, c.raw_text, c.display_prefix,
                   d.rel_path, d.file_name
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.doc_id = ? AND c.profile_id = ? AND c.ord_index BETWEEN ? AND ?
            ORDER BY c.ord_index ASC
            """,
            (doc_id, profile_id, start_ord, end_ord),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------- Comparisons, Ref Maps, Feedback & Bandit ----------

    def record_comparison(
        self,
        comparison_id: str,
        kb_name: str,
        bucket_id: str,
        session_id: str,
        query_hash: str,
        query_preview: str,
        compare_style: str,
        slot_a_arm_id: str,
        slot_b_arm_id: str,
        span_jaccard: float,
        containment_min: float,
        status: str,
        ref_entries: Sequence[Dict[str, Any]],
        now_epoch: Optional[float] = None,
    ) -> None:
        epoch = now_epoch if now_epoch is not None else time.time()
        with self.write_transaction() as c:
            c.execute(
                """
                INSERT INTO comparisons(
                    comparison_id, kb_name, bucket_id, session_id, query_hash, query_preview,
                    compare_style, slot_a_arm_id, slot_b_arm_id, span_jaccard, containment_min,
                    status, created_at_epoch, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comparison_id, kb_name, bucket_id, session_id, query_hash, query_preview[:160],
                    compare_style, slot_a_arm_id, slot_b_arm_id, span_jaccard, containment_min,
                    status, epoch, _utc_now(),
                ),
            )
            if ref_entries:
                c.executemany(
                    "INSERT INTO comparison_ref_map(ref_id, comparison_id, doc_id, profile_id, ord_index, chunk_uid) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (
                            e["ref_id"],
                            comparison_id,
                            e["doc_id"],
                            e["profile_id"],
                            e["ord_index"],
                            e["chunk_uid"],
                        )
                        for e in ref_entries
                    ],
                )

    def resolve_blind_ref(self, ref_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM comparison_ref_map WHERE ref_id = ?", (ref_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_comparison(self, comparison_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM comparisons WHERE comparison_id = ?", (comparison_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_active_preference_events(self, kb_name: str, conn: Optional[sqlite3.Connection] = None) -> List[Dict[str, Any]]:
        c = conn or self._conn
        rows = c.execute(
            "SELECT * FROM preference_events WHERE kb_name = ? AND status = 'active' ORDER BY seq_id ASC",
            (kb_name,),
        ).fetchall()
        return [dict(r) for r in rows]

    def replace_bandit_state_in_tx(
        self, conn: sqlite3.Connection, kb_name: str, rows: Sequence[Dict[str, Any]]
    ) -> None:
        now = _utc_now()
        conn.execute("DELETE FROM bandit_arms_state WHERE kb_name = ?", (kb_name,))
        conn.executemany(
            """
            INSERT INTO bandit_arms_state(
                kb_name, scope_id, arm_id, param_value, effective_strength, variance,
                fisher_info, comparisons_count, wins, losses, ties, both_bad, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    kb_name,
                    r["scope_id"],
                    r["arm_id"],
                    r["param_value"],
                    r["effective_strength"],
                    r["variance"],
                    r["fisher_info"],
                    r["comparisons_count"],
                    r["wins"],
                    r["losses"],
                    r["ties"],
                    r["both_bad"],
                    now,
                )
                for r in rows
            ],
        )

    def get_bandit_state(self, kb_name: str) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM bandit_arms_state WHERE kb_name = ?", (kb_name,)
        ).fetchall()
        return [dict(r) for r in rows]

    def log_search_event(
        self,
        kb_name: str,
        session_id: str,
        bucket_id: str,
        interactive: bool,
        mode_requested: str,
        mode_executed: str,
        top1_cosine: Optional[float],
        signal_type: str,
        now_epoch: Optional[float] = None,
    ) -> None:
        """Non-blocking search audit log (A-06: never blocks kb_search on lock contention)."""
        epoch = now_epoch if now_epoch is not None else time.time()
        try:
            with self.write_transaction() as c:
                c.execute(
                    """
                    INSERT INTO session_search_log(
                        kb_name, session_id, bucket_id, interactive, mode_requested,
                        mode_executed, top1_cosine, signal_type, created_at_epoch
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        kb_name, session_id, bucket_id, 1 if interactive else 0,
                        mode_requested, mode_executed, top1_cosine, signal_type, epoch,
                    ),
                )
        except sqlite3.OperationalError as exc:
            sys.stderr.write(f"[local-rag] warning: session_search_log skipped due to lock: {exc}\n")

    def log_shadow_event(
        self, kb_name: str, session_id: str, event_type: str, target_id: str, meta: Dict[str, Any]
    ) -> None:
        try:
            with self.write_transaction() as c:
                c.execute(
                    "INSERT INTO shadow_implicit_events(kb_name, session_id, event_type, target_id, meta_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (kb_name, session_id, event_type, target_id, json.dumps(meta, ensure_ascii=False), _utc_now()),
                )
        except sqlite3.OperationalError as exc:
            sys.stderr.write(f"[local-rag] warning: shadow_implicit_events skipped: {exc}\n")

    def check_session_cooldown(
        self,
        kb_name: str,
        session_id: str,
        cooldown_seconds: float,
        cooldown_searches: int,
        now_epoch: Optional[float] = None,
    ) -> bool:
        """Return True if auto-compare should be suppressed by session cooldown (D-05)."""
        now = now_epoch if now_epoch is not None else time.time()
        last_cmp = self._conn.execute(
            """
            SELECT comparison_id, status, created_at_epoch FROM comparisons
            WHERE kb_name = ? AND session_id = ? AND status IN ('delivered', 'voted')
            ORDER BY created_at_epoch DESC LIMIT 1
            """,
            (kb_name, session_id),
        ).fetchone()
        if last_cmp is None:
            return False
        elapsed = now - float(last_cmp["created_at_epoch"])
        if elapsed < cooldown_seconds:
            # Suppress if previous delivered comparison is still unvoted within window
            if str(last_cmp["status"]) == "delivered":
                return True
            searches_since = int(
                self._conn.execute(
                    """
                    SELECT COUNT(*) AS c FROM session_search_log
                    WHERE kb_name = ? AND session_id = ? AND interactive = 1
                      AND created_at_epoch > ?
                    """,
                    (kb_name, session_id, float(last_cmp["created_at_epoch"])),
                ).fetchone()["c"]
            )
            if searches_since < cooldown_searches:
                return True
        return False

    # ---------- Status Metrics ----------

    def get_document_status_counts(self, kb_name: str) -> Dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS c FROM documents WHERE kb_name = ? GROUP BY status",
            (kb_name,),
        ).fetchall()
        return {str(r["status"]): int(r["c"]) for r in rows}

    def get_chunk_counts_by_profile(self, kb_name: str) -> Dict[str, int]:
        rows = self._conn.execute(
            "SELECT profile_id, COUNT(*) AS c FROM chunks WHERE kb_name = ? GROUP BY profile_id",
            (kb_name,),
        ).fetchall()
        return {str(r["profile_id"]): int(r["c"]) for r in rows}

    def get_comparison_and_search_metrics(self, kb_name: str) -> Dict[str, Any]:
        cmp_rows = self._conn.execute(
            "SELECT status, COUNT(*) AS c FROM comparisons WHERE kb_name = ? GROUP BY status",
            (kb_name,),
        ).fetchall()
        cmp_counts = {str(r["status"]): int(r["c"]) for r in cmp_rows}
        interactive_searches = int(
            self._conn.execute(
                "SELECT COUNT(*) AS c FROM session_search_log WHERE kb_name = ? AND interactive = 1",
                (kb_name,),
            ).fetchone()["c"]
        )
        active_votes = int(
            self._conn.execute(
                "SELECT COUNT(*) AS c FROM preference_events WHERE kb_name = ? AND status = 'active'",
                (kb_name,),
            ).fetchone()["c"]
        )
        delivered_total = cmp_counts.get("delivered", 0) + cmp_counts.get("voted", 0)
        return {
            "interactive_searches": interactive_searches,
            "delivered_comparisons": delivered_total,
            "voted_comparisons": active_votes,
            "suppressed_counts": {
                "suppressed_high_overlap": cmp_counts.get("suppressed_high_overlap", 0),
                "suppressed_cooldown": cmp_counts.get("suppressed_cooldown", 0),
            },
            "exposure_rate": round(delivered_total / interactive_searches, 4) if interactive_searches > 0 else None,
            "adoption_rate": round(active_votes / delivered_total, 4) if delivered_total > 0 else None,
        }

    def get_recent_cosine_samples(self, kb_name: str, signal_type: str, limit: int = 100) -> List[float]:
        rows = self._conn.execute(
            """
            SELECT top1_cosine FROM session_search_log
            WHERE kb_name = ? AND signal_type = ? AND top1_cosine IS NOT NULL
            ORDER BY id DESC LIMIT ?
            """,
            (kb_name, signal_type, limit),
        ).fetchall()
        return [float(r["top1_cosine"]) for r in rows]
