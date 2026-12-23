"""Tightened truncation/broken-table neighbor completion & decoupled sufficiency gate (B-02)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from local_rag.ingest.chunker import build_display_breadcrumb, format_chunk_display_text
from local_rag.storage.sqlite_store import SqliteStore

_GOOD_END_CHARS = set("。！？.!?」』…》】）):")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)、])\s+")
_FENCE_END_RE = re.compile(r"^\s*(?:`{3,}|~{3,})\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


def _has_unclosed_html_table(text: str) -> bool:
    low = (text or "").lower()
    return low.count("<table") > low.count("</table>")


def _is_md_table_continuation(cur_raw: str, next_raw: Optional[str]) -> bool:
    if not cur_raw or not next_raw:
        return False
    cur_lines = [ln.strip() for ln in cur_raw.splitlines() if ln.strip()]
    nxt_lines = [ln.strip() for ln in next_raw.splitlines() if ln.strip()]
    if not cur_lines or not nxt_lines:
        return False
    if not (cur_lines[-1].startswith("|") and nxt_lines[0].startswith("|")):
        return False
    # If next chunk starts with a brand-new Markdown table (header + `| --- |` separator), do NOT merge!
    if len(nxt_lines) >= 2 and _MD_TABLE_SEP_RE.match(nxt_lines[1]):
        return False
    return True


def is_truncated(cur_raw: str, next_raw: Optional[str] = None) -> Tuple[bool, str]:
    """Return (truncated, reason) with tightened heuristics (B-02) to avoid 100% false triggers."""
    s = (cur_raw or "").rstrip()
    if not s:
        return False, ""
    if _has_unclosed_html_table(s):
        return True, "unclosed_html_table"
    if _is_md_table_continuation(s, next_raw):
        return True, "broken_md_table"

    last_line = s.splitlines()[-1].strip()
    # Exclude complete Markdown tables (when next chunk does NOT continue a pipe row),
    # closed code fences, JSON blocks, and standalone bullet list items.
    if last_line.startswith("|"):
        return False, ""
    if _FENCE_END_RE.match(last_line):
        return False, ""
    if last_line.endswith("}") or last_line.endswith("]"):
        return False, ""
    if _BULLET_LINE_RE.match(last_line) and len(last_line) <= 120:
        return False, ""
    if s[-1] in _GOOD_END_CHARS:
        return False, ""
    return True, "truncated_sentence"


def stitch_raw_chunks(chunks: List[Dict[str, Any]]) -> Tuple[str, int, int]:
    """Join adjacent chunks from the same document trimming exact overlap via char_start/end."""
    ordered = sorted(chunks, key=lambda c: int(c["ord_index"]))
    first = ordered[0]
    buf = str(first["raw_text"])
    span_start = int(first["char_start"])
    span_end = int(first["char_end"])

    for nxt in ordered[1:]:
        n_start = int(nxt["char_start"])
        n_end = int(nxt["char_end"])
        n_raw = str(nxt["raw_text"])
        if n_end <= span_end:
            continue
        overlap = max(0, span_end - n_start)
        if overlap > 0 and overlap < len(n_raw):
            buf += n_raw[overlap:]
        elif overlap == 0:
            buf += "\n" + n_raw
        else:
            # Fallback if char_span metadata was non-monotonic
            buf += "\n" + n_raw
        span_end = max(span_end, n_end)
    return buf, span_start, span_end


def complete_and_dedup_hits(
    store: SqliteStore,
    hits: List[Dict[str, Any]],
    max_expand: int,
) -> List[Dict[str, Any]]:
    """Apply backward `续表` recovery, forward truncation/table completion, and same-arm dedup."""
    completed: List[Dict[str, Any]] = []
    for h in hits:
        doc_id = str(h["doc_id"])
        profile_id = str(h["profile_id"])
        ord_idx = int(h["ord_index"])
        total_cnt = int(h["total_count"])
        raw_text = str(h["raw_text"])
        section_path = str(h["section_path"] or "")
        display_prefix = str(h.get("display_prefix") or "")

        collected: List[Dict[str, Any]] = [h]
        expanded_dirs: List[str] = []

        if max_expand > 0:
            # B-02: "续表" needs the PREVIOUS chunk to recover table headers
            if "续表" in raw_text and ord_idx > 0:
                prevs = store.fetch_doc_neighbor_chunks(doc_id, profile_id, ord_idx - 1, ord_idx - 1)
                if prevs:
                    collected.insert(0, prevs[0])
                    display_prefix = str(prevs[0].get("display_prefix") or "")
                    expanded_dirs.append("prev_continuation_table")

            # Check forward completion (same chapter unless broken table)
            if ord_idx + 1 < total_cnt:
                nxts = store.fetch_doc_neighbor_chunks(doc_id, profile_id, ord_idx + 1, ord_idx + 1)
                nxt = nxts[0] if nxts else None
                nxt_raw = str(nxt["raw_text"]) if nxt else None
                trunc, reason = is_truncated(raw_text, nxt_raw)
                if trunc and nxt is not None:
                    same_chapter = str(nxt.get("section_path") or "") == section_path
                    is_html_table_break = reason == "unclosed_html_table"
                    if same_chapter or is_html_table_break:
                        collected.append(nxt)
                        expanded_dirs.append(f"next_{reason}")

        stitched_raw, exp_start, exp_end = stitch_raw_chunks(collected)
        file_name = str(h["file_name"])
        crumb = build_display_breadcrumb(file_name, section_path)
        display_text = format_chunk_display_text(file_name, section_path, stitched_raw, display_prefix)

        item = dict(h)
        item["char_start"] = exp_start
        item["char_end"] = exp_end
        item["char_span"] = [exp_start, exp_end]
        item["stitched_raw_text"] = stitched_raw
        item["breadcrumb"] = crumb
        item["text"] = display_text
        item["expanded_neighbors"] = len(collected) - 1
        item["expand_reasons"] = expanded_dirs
        completed.append(item)

    # B-02: Deduplicate hits in the same arm when a lower-ranked hit is fully subsumed
    deduped: List[Dict[str, Any]] = []
    for cand in completed:
        c_doc = cand["doc_id"]
        c_s, c_e = int(cand["char_start"]), int(cand["char_end"])
        subsumed = False
        for kept in deduped:
            if kept["doc_id"] == c_doc and int(kept["char_start"]) <= c_s and int(kept["char_end"]) >= c_e:
                subsumed = True
                break
        if not subsumed:
            deduped.append(cand)
    return deduped


def evaluate_sufficiency(
    store: SqliteStore,
    kb_name: str,
    embedding_mode: str,
    hits: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Decoupled sufficiency gate (NEVER reads RRF rank scores)."""
    if not hits:
        return {
            "answerable": False,
            "calibrated": False,
            "signal_type": "none",
            "top1": None,
            "gap": None,
            "reason": "no_hits",
        }

    if embedding_mode == "bm25_only":
        return {
            "answerable": True,
            "calibrated": False,
            "signal_type": "bm25",
            "top1": None,
            "gap": None,
            "reason": "degraded_bm25_uncalibrated",
        }

    if embedding_mode == "local_hash_demo":
        cos_scores = [h["cosine_score"] for h in hits if h.get("cosine_score") is not None]
        top1 = round(float(cos_scores[0]), 4) if cos_scores else None
        gap = round(float(cos_scores[0] - cos_scores[-1]), 4) if len(cos_scores) >= 2 else None
        return {
            "answerable": True,
            "calibrated": False,
            "signal_type": "hash_demo_uncalibrated",
            "top1": top1,
            "gap": gap,
            "reason": "hash_demo_uncalibrated",
        }

    # Real API cosine track: calibrate 15th percentile once >= 20 samples exist
    cos_scores = sorted(
        (float(h["cosine_score"]) for h in hits if h.get("cosine_score") is not None),
        reverse=True,
    )
    if not cos_scores:
        return {
            "answerable": True,
            "calibrated": False,
            "signal_type": "cosine",
            "top1": None,
            "gap": None,
            "reason": "cosine_missing_shadow",
        }
    top1 = cos_scores[0]
    ref_idx = min(4, len(cos_scores) - 1)
    gap = top1 - cos_scores[ref_idx] if len(cos_scores) >= 2 else 0.0

    hist = store.get_recent_cosine_samples(kb_name, "cosine", limit=100)
    if len(hist) < 20:
        return {
            "answerable": True,
            "calibrated": False,
            "signal_type": "cosine",
            "top1": round(top1, 4),
            "gap": round(gap, 4),
            "reason": "shadow_insufficient_calibration_samples",
        }

    ordered_hist = sorted(hist)
    p15 = ordered_hist[max(0, int(len(ordered_hist) * 0.15) - 1)]
    if top1 >= p15:
        return {
            "answerable": True,
            "calibrated": True,
            "signal_type": "cosine",
            "top1": round(top1, 4),
            "gap": round(gap, 4),
            "threshold_p15": round(p15, 4),
            "reason": "top1_above_calibrated_p15",
        }
    return {
        "answerable": False,
        "calibrated": True,
        "signal_type": "cosine",
        "top1": round(top1, 4),
        "gap": round(gap, 4),
        "threshold_p15": round(p15, 4),
        "reason": "top1_below_calibrated_p15",
    }
