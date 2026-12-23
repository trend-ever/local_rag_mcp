"""Cross-granularity Span-Jaccard overlap computation and deduplicated evidence card builder."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

Interval = Tuple[int, int]


def merge_intervals(intervals: List[Interval]) -> List[Interval]:
    cleaned = [(s, e) for (s, e) in intervals if e > s]
    if not cleaned:
        return []
    cleaned.sort(key=lambda pair: (pair[0], pair[1]))
    merged: List[Interval] = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def total_length(intervals: List[Interval]) -> int:
    return sum(e - s for (s, e) in intervals)


def intersection_length(a: List[Interval], b: List[Interval]) -> int:
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def union_length(a: List[Interval], b: List[Interval]) -> int:
    return total_length(merge_intervals(a + b))


def _spans_by_doc(hits: List[Dict[str, Any]]) -> Dict[str, List[Interval]]:
    raw: Dict[str, List[Interval]] = {}
    for h in hits:
        s, e = int(h["char_start"]), int(h["char_end"])
        if e <= s:
            continue
        raw.setdefault(str(h["doc_id"]), []).append((s, e))
    return {d: merge_intervals(ivs) for d, ivs in raw.items()}


def compute_span_overlap(
    hits_a: List[Dict[str, Any]], hits_b: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Compute exact cross-granularity Span-Jaccard and Containment-Min metrics."""
    map_a = _spans_by_doc(hits_a)
    map_b = _spans_by_doc(hits_b)
    all_docs = set(map_a.keys()) | set(map_b.keys())

    inter = 0
    union = 0
    len_a = 0
    len_b = 0
    for d in all_docs:
        ia = map_a.get(d, [])
        ib = map_b.get(d, [])
        len_a += total_length(ia)
        len_b += total_length(ib)
        inter += intersection_length(ia, ib)
        union += union_length(ia, ib)

    jaccard = 1.0 if union == 0 else (inter / union)
    min_len = min(len_a, len_b)
    max_len = max(len_a, len_b)
    containment_min = 0.0 if min_len == 0 else (inter / min_len)
    len_ratio = 1.0 if min_len == 0 else (max_len / min_len)

    docs_a = set(map_a.keys())
    docs_b = set(map_b.keys())
    top3_sec_a = {str(h.get("section_path") or "") for h in hits_a[:3]}
    top3_sec_b = {str(h.get("section_path") or "") for h in hits_b[:3]}
    same_chapters = bool(docs_a) and docs_a == docs_b and top3_sec_a == top3_sec_b

    suppress_auto = (jaccard >= 0.80) or (
        containment_min >= 0.85 and same_chapters and len_ratio < 2.0
    )

    granularity_note: Optional[str] = None
    if same_chapters and containment_min >= 0.70 and len_ratio >= 1.5:
        granularity_note = "两路命中相同文档与章节，主要差异在于上下文截取宽窄（细粒度段落 vs 完整章节块）。"

    return {
        "span_jaccard": round(jaccard, 4),
        "containment_min": round(containment_min, 4),
        "len_ratio": round(len_ratio, 4),
        "suppress_auto": suppress_auto,
        "granularity_note": granularity_note,
        "spans_a": map_a,
        "spans_b": map_b,
    }


def _hit_coverage(hit: Dict[str, Any], other_map: Dict[str, List[Interval]]) -> Tuple[float, int]:
    s, e = int(hit["char_start"]), int(hit["char_end"])
    span_len = e - s
    if span_len <= 0:
        return 1.0, 0
    other_ivs = other_map.get(str(hit["doc_id"]), [])
    inter = intersection_length([(s, e)], other_ivs)
    return inter / span_len, span_len - inter


def _format_blind_item(
    ref_id: str,
    hit: Dict[str, Any],
    excerpt_only: bool = False,
    partial_overlap_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Produce a strictly blinded hit object (C-03: no arm_id, profile prefix, or raw rank_score)."""
    text = str(hit["text"])
    out: Dict[str, Any] = {
        "ref_id": ref_id,
        "file_path": str(hit["rel_path"]),
        "breadcrumb": str(hit["breadcrumb"]),
        "char_span": [int(hit["char_start"]), int(hit["char_end"])],
    }
    if excerpt_only:
        out["excerpt"] = text[:600] + ("…" if len(text) > 600 else "")
    else:
        out["text"] = text
    if partial_overlap_ratio is not None:
        out["partial_overlap_ratio"] = round(partial_overlap_ratio, 3)
    return out


def build_blind_comparison_payload(
    comparison_id: str,
    compare_style: str,
    hits_a: List[Dict[str, Any]],
    hits_b: List[Dict[str, Any]],
    overlap_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], bool]:
    """Build blinded comparison view (`evidence_card` or `dual_answer`).

    Returns (payload_fields, ref_map_entries, both_unique_empty).
    """
    ref_entries: List[Dict[str, Any]] = []
    short_cmp = comparison_id.split("-")[-1]

    def _register(prefix: str, idx: int, hit: Dict[str, Any]) -> str:
        ref_id = f"REF-{short_cmp}-{prefix}{idx}"
        ref_entries.append(
            {
                "ref_id": ref_id,
                "doc_id": str(hit["doc_id"]),
                "profile_id": str(hit["profile_id"]),
                "ord_index": int(hit["ord_index"]),
                "chunk_uid": str(hit["chunk_uid"]),
            }
        )
        return ref_id

    if compare_style == "dual_answer":
        ctx_a = []
        for idx, h in enumerate(hits_a, 1):
            rid = _register("A", idx, h)
            item = _format_blind_item(rid, h, excerpt_only=False)
            item["citation_tag"] = f"[A{idx}]"
            ctx_a.append(item)
        ctx_b = []
        for idx, h in enumerate(hits_b, 1):
            rid = _register("B", idx, h)
            item = _format_blind_item(rid, h, excerpt_only=False)
            item["citation_tag"] = f"[B{idx}]"
            ctx_b.append(item)

        files_a = sorted({str(h["rel_path"]) for h in hits_a})
        files_b = sorted({str(h["rel_path"]) for h in hits_b})
        payload = {
            "candidate_A_context": ctx_a,
            "candidate_B_context": ctx_b,
            "diff_summary": {
                "span_jaccard": overlap_info["span_jaccard"],
                "containment_min": overlap_info["containment_min"],
                "candidate_A_files": files_a,
                "candidate_B_files": files_b,
                "candidate_A_count": len(ctx_a),
                "candidate_B_count": len(ctx_b),
            },
        }
        return payload, ref_entries, False

    # Default: `evidence_card` with C-02 lossless shared_hits + non-empty unique check
    spans_a: Dict[str, List[Interval]] = overlap_info["spans_a"]
    spans_b: Dict[str, List[Interval]] = overlap_info["spans_b"]

    shared_candidates: List[Dict[str, Any]] = []
    unique_a_raw: List[Tuple[Dict[str, Any], Optional[float]]] = []
    unique_b_raw: List[Tuple[Dict[str, Any], Optional[float]]] = []

    for h in hits_a:
        if int(h["char_end"]) <= int(h["char_start"]):
            continue
        cov, uncovered = _hit_coverage(h, spans_b)
        if cov >= 0.80:
            shared_candidates.append(h)
        elif cov < 0.30:
            unique_a_raw.append((h, None))
        elif uncovered >= 80:
            unique_a_raw.append((h, cov))
        else:
            shared_candidates.append(h)

    for h in hits_b:
        if int(h["char_end"]) <= int(h["char_start"]):
            continue
        cov, uncovered = _hit_coverage(h, spans_a)
        if cov >= 0.80:
            shared_candidates.append(h)
        elif cov < 0.30:
            unique_b_raw.append((h, None))
        elif uncovered >= 80:
            unique_b_raw.append((h, cov))
        else:
            shared_candidates.append(h)

    # C-02: Sort longer shared hits first; drop ONLY when >=95% subsumed by an already kept shared hit
    shared_candidates.sort(
        key=lambda h: (int(h["char_end"]) - int(h["char_start"])), reverse=True
    )
    kept_shared: List[Dict[str, Any]] = []
    kept_spans_by_doc: Dict[str, List[Interval]] = {}
    for cand in shared_candidates:
        doc = str(cand["doc_id"])
        s, e = int(cand["char_start"]), int(cand["char_end"])
        slen = e - s
        if slen <= 0:
            continue
        existing = kept_spans_by_doc.get(doc, [])
        inter = intersection_length([(s, e)], existing)
        if inter / slen >= 0.95:
            continue
        kept_shared.append(cand)
        kept_spans_by_doc[doc] = merge_intervals(existing + [(s, e)])

    shared_hits = [
        _format_blind_item(_register("S", i, h), h, excerpt_only=False)
        for i, h in enumerate(kept_shared, 1)
    ]
    cand_a_unique = [
        _format_blind_item(_register("A", i, h), h, excerpt_only=True, partial_overlap_ratio=ov)
        for i, (h, ov) in enumerate(unique_a_raw, 1)
    ]
    cand_b_unique = [
        _format_blind_item(_register("B", i, h), h, excerpt_only=True, partial_overlap_ratio=ov)
        for i, (h, ov) in enumerate(unique_b_raw, 1)
    ]
    both_unique_empty = (len(cand_a_unique) == 0 and len(cand_b_unique) == 0)

    payload = {
        "shared_hits": shared_hits,
        "candidate_A_unique": cand_a_unique,
        "candidate_B_unique": cand_b_unique,
        "fairness_note": (
            f"A 与 B 已共享 {len(shared_hits)} 条核心依据，以下仅展示各自独有补充（条数多不代表更准确）。"
        ),
    }
    return payload, ref_entries, both_unique_empty
