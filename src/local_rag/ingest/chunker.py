"""Heading-aware structural chunker with exact character-span tracking.

Key properties:
1. Zero hardcoded server paths or external vector-DB coupling.
2. Preserves preamble text appearing before the first `#` heading.
3. Ignores `#` comments inside fenced code blocks (``` / ~~~).
4. Decouples `file_name` from stored `section_path` (fixes leading ' > ' and stale names on rename).
5. Auto-selects `markdown_levels` vs `structural_tree` depending on heading depth variety.
6. Tracks exact `[char_start, char_end)` slices: `norm_text[char_start:char_end] == raw_text` ALWAYS.
7. Repeats Markdown table headers on continuation chunks via `display_prefix` (excluded from FTS5),
   with wide-header protection guaranteeing >= 1 data row and `char_end > char_start`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_SENTENCE_BREAK_RE = re.compile(r"[。！？.!?]\s*|\n")


@dataclass
class HeadingSection:
    heading_text: str
    heading_level: int  # 0 for preamble before first heading
    body_start: int
    body_end: int
    body_text: str
    parent_headers: List[str] = field(default_factory=list)

    @property
    def has_body(self) -> bool:
        return bool((self.body_text or "").strip())


@dataclass
class SpanChunk:
    profile_id: str
    doc_id: str
    chunk_uid: str
    ord_index: int
    total_count: int
    char_start: int
    char_end: int
    section_path: str  # Chapter path WITHOUT file_name (decoupled for rename reuse)
    raw_text: str  # Exact slice norm_text[char_start:char_end]
    display_prefix: str = ""  # Repeated table header for display only (NOT indexed in FTS5)

    def embed_input(self) -> str:
        """Stable text fed to Embedding model (filename-independent so rename costs 0 re-embeds)."""
        if self.section_path:
            return f"【章节路径：{self.section_path}】\n\n{self.raw_text}"
        return self.raw_text


def build_display_breadcrumb(file_name: str, section_path: str) -> str:
    """Dynamically combine current document `file_name` and stored `section_path`."""
    fname = (file_name or "").strip()
    spath = (section_path or "").strip()
    if fname and spath:
        return f"{fname} > {spath}"
    return fname or spath


def format_chunk_display_text(
    file_name: str, section_path: str, raw_text: str, display_prefix: str = ""
) -> str:
    """Render display text with dynamic breadcrumb and optional repeated table header."""
    crumb = build_display_breadcrumb(file_name, section_path)
    body = f"{display_prefix}\n{raw_text}" if display_prefix else raw_text
    if crumb:
        return f"【章节路径：{crumb}】\n\n{body}"
    return body


def _get_heading_format_signature(text: str) -> str:
    """Extract normalized format family signature for heading deduplication."""
    cleaned = text.strip()
    normalized = re.sub(r"\d+", "N", cleaned)
    normalized = re.sub(r"[一二三四五六七八九十百千]+", "W", normalized)
    prefix = re.match(r"^[\W\w]{0,10}?\s", normalized)
    return prefix.group().strip() if prefix else normalized[:6]


def _filter_parent_headers_by_format_family(parent_headers: List[str]) -> List[str]:
    """Keep the most recent ancestor heading per numbering format family."""
    candidates = [
        {"text": text, "position": idx}
        for idx, text in enumerate(parent_headers)
        if isinstance(text, str) and text.strip()
    ]
    if not candidates:
        return []
    families: Dict[str, List[Dict[str, object]]] = {}
    for cand in candidates:
        sig = _get_heading_format_signature(str(cand["text"]))
        families.setdefault(sig, []).append(cand)
    filtered = [max(group, key=lambda c: int(c["position"])) for group in families.values()]
    filtered.sort(key=lambda c: int(c["position"]))
    return [str(c["text"]) for c in filtered]


def _resolve_hierarchy_markdown_levels(sections: List[HeadingSection]) -> None:
    stack: List[Tuple[int, str]] = []
    for sec in sections:
        if sec.heading_level == 0:
            sec.parent_headers = []
            continue
        lvl = sec.heading_level
        sec.parent_headers = [title for (l, title) in stack if l < lvl]
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        stack.append((lvl, sec.heading_text))


def _resolve_hierarchy_structural_tree(sections: List[HeadingSection]) -> None:
    """Infer heading tree for flat `#`-only OCR/Markdown outputs."""
    stack: List[str] = []
    prev_has_body: Optional[bool] = None
    for sec in sections:
        if sec.heading_level == 0:
            sec.parent_headers = []
            continue
        if prev_has_body is True and stack:
            stack.pop()
        sec.parent_headers = _filter_parent_headers_by_format_family(list(stack))
        stack.append(sec.heading_text)
        prev_has_body = sec.has_body


def resolve_heading_hierarchy(sections: List[HeadingSection], mode: str = "auto") -> None:
    selected = (mode or "auto").strip().lower()
    if selected == "auto":
        distinct_levels = {s.heading_level for s in sections if s.heading_level > 0}
        selected = "markdown_levels" if len(distinct_levels) >= 2 else "structural_tree"
    if selected == "markdown_levels":
        _resolve_hierarchy_markdown_levels(sections)
    elif selected == "structural_tree":
        _resolve_hierarchy_structural_tree(sections)
    else:
        raise ValueError(f"Unsupported heading_hierarchy_mode: {mode!r}")


def _trim_span(text: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end <= start:
        return None
    return start, end


def parse_heading_sections(norm_text: str) -> List[HeadingSection]:
    """Parse normalized text into sections with exact `[body_start, body_end)` offsets.

    - Preserves preamble before first heading (`heading_level=0`).
    - Ignores `#` inside fenced code blocks (``` or ~~~).
    """
    if not norm_text:
        return []
    lines = norm_text.splitlines(keepends=True)
    sections: List[HeadingSection] = []

    in_fence = False
    fence_char = ""
    fence_len = 0

    cur_title: Optional[str] = None
    cur_level: int = 0
    cur_body_start: int = 0
    cursor = 0

    def flush(end_pos: int) -> None:
        trimmed = _trim_span(norm_text, cur_body_start, end_pos)
        if cur_title is None:
            # Preamble before first heading
            if trimmed is not None:
                s, e = trimmed
                sections.append(
                    HeadingSection(
                        heading_text="",
                        heading_level=0,
                        body_start=s,
                        body_end=e,
                        body_text=norm_text[s:e],
                    )
                )
            return
        if trimmed is not None:
            s, e = trimmed
            body_txt = norm_text[s:e]
        else:
            s, e, body_txt = cur_body_start, cur_body_start, ""
        sections.append(
            HeadingSection(
                heading_text=cur_title,
                heading_level=cur_level,
                body_start=s,
                body_end=e,
                body_text=body_txt,
            )
        )

    for raw_line in lines:
        line_start = cursor
        cursor += len(raw_line)
        stripped = raw_line.strip()

        fm = _FENCE_RE.match(stripped)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and stripped == marker:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue

        if not in_fence:
            hm = _HEADING_RE.match(stripped)
            if hm:
                flush(line_start)
                cur_level = len(hm.group(1))
                cur_title = hm.group(2).strip()
                cur_body_start = cursor
                continue

    flush(len(norm_text))
    return sections


def _split_window_spans(
    norm_text: str, start: int, end: int, max_chars: int, overlap: int
) -> List[Tuple[int, int, str]]:
    """Split a long continuous span into overlapping windows preferring sentence/newline breaks."""
    trimmed = _trim_span(norm_text, start, end)
    if trimmed is None:
        return []
    s0, e0 = trimmed
    if e0 - s0 <= max_chars:
        return [(s0, e0, "")]

    eff_overlap = min(max(0, overlap), max(0, max_chars // 2))
    out: List[Tuple[int, int, str]] = []
    pos = s0
    while pos < e0:
        hard_end = min(e0, pos + max_chars)
        cut = hard_end
        if hard_end < e0:
            # Prefer a natural break in the back half of the window
            search_lo = pos + max(1, max_chars // 2)
            window_tail = norm_text[search_lo:hard_end]
            breaks = list(_SENTENCE_BREAK_RE.finditer(window_tail))
            if breaks:
                cut = search_lo + breaks[-1].end()
        t = _trim_span(norm_text, pos, cut)
        if t is not None:
            if not out or t != (out[-1][0], out[-1][1]):
                out.append((t[0], t[1], ""))
        if hard_end >= e0 or cut >= e0:
            break
        next_pos = max(pos + 1, cut - eff_overlap)
        while next_pos < e0 and norm_text[next_pos].isspace():
            next_pos += 1
        if next_pos <= pos:
            next_pos = pos + max(1, max_chars - eff_overlap)
        pos = next_pos
    return out


def _is_md_table_block(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    return "|" in lines[0] and bool(_MD_TABLE_SEP_RE.match(lines[1]))


def _split_md_table_spans(
    norm_text: str, start: int, end: int, max_chars: int, overlap: int
) -> List[Tuple[int, int, str]]:
    """Split an oversized Markdown pipe table by rows with wide-header protection (B-01)."""
    block = norm_text[start:end]
    lines = block.splitlines(keepends=True)
    if len(lines) < 3:
        return _split_window_spans(norm_text, start, end, max_chars, overlap)

    offsets: List[Tuple[int, int]] = []
    cur = start
    for ln in lines:
        offsets.append((cur, cur + len(ln)))
        cur += len(ln)

    hdr_text = (lines[0].rstrip("\r\n") + "\n" + lines[1].rstrip("\r\n")).strip()
    repeat_hdr = hdr_text if len(hdr_text) <= int(max_chars * 0.4) else ""

    out: List[Tuple[int, int, str]] = []
    data_idx = 2
    n_lines = len(lines)
    is_first = True

    while data_idx < n_lines:
        chunk_start = offsets[0][0] if is_first else offsets[data_idx][0]
        prefix = "" if is_first else repeat_hdr
        budget = max_chars - (len(prefix) + 1 if prefix else 0)
        if budget <= 0:
            prefix = ""
            budget = max_chars

        # Guarantee at least 1 data row per chunk to prevent infinite loop / empty chunk
        end_idx = data_idx
        while end_idx + 1 < n_lines:
            candidate_end = offsets[end_idx + 1][1]
            t_cand = _trim_span(norm_text, chunk_start, candidate_end)
            if t_cand is None or (t_cand[1] - t_cand[0]) <= budget:
                end_idx += 1
            else:
                break

        raw_end = offsets[end_idx][1]
        trimmed = _trim_span(norm_text, chunk_start, raw_end)
        if trimmed is not None:
            cs, ce = trimmed
            if (ce - cs) > max_chars and end_idx == data_idx:
                # Single oversized row (or header+single row): fall back to window split
                sub_spans = _split_window_spans(norm_text, cs, ce, max_chars, overlap)
                for si, (ss, se, _) in enumerate(sub_spans):
                    out.append((ss, se, prefix if (not is_first and si == 0) else ""))
            else:
                out.append((cs, ce, prefix))
        data_idx = end_idx + 1
        is_first = False

    return out


def _split_section_spans(
    norm_text: str, body_start: int, body_end: int, max_chars: int, overlap: int
) -> List[Tuple[int, int, str]]:
    """Split a section body into paragraph-aligned spans keeping exact norm_text slices."""
    trimmed = _trim_span(norm_text, body_start, body_end)
    if trimmed is None:
        return []
    bs, be = trimmed
    if be - bs <= max_chars:
        return [(bs, be, "")]

    # Locate paragraph spans separated by blank lines (\n\n+)
    body = norm_text[bs:be]
    para_spans: List[Tuple[int, int]] = []
    last = 0
    for m in re.finditer(r"\n{2,}", body):
        t = _trim_span(norm_text, bs + last, bs + m.start())
        if t is not None:
            para_spans.append(t)
        last = m.end()
    t_last = _trim_span(norm_text, bs + last, be)
    if t_last is not None:
        para_spans.append(t_last)

    out: List[Tuple[int, int, str]] = []
    group_start: Optional[int] = None
    group_end: Optional[int] = None

    def flush_group() -> None:
        nonlocal group_start, group_end
        if group_start is not None and group_end is not None and group_end > group_start:
            out.append((group_start, group_end, ""))
        group_start = None
        group_end = None

    for ps, pe in para_spans:
        plen = pe - ps
        if group_start is None:
            if plen <= max_chars:
                group_start, group_end = ps, pe
            else:
                p_txt = norm_text[ps:pe]
                if _is_md_table_block(p_txt):
                    out.extend(_split_md_table_spans(norm_text, ps, pe, max_chars, overlap))
                else:
                    out.extend(_split_window_spans(norm_text, ps, pe, max_chars, overlap))
            continue

        if (pe - group_start) <= max_chars:
            group_end = pe
        else:
            flush_group()
            if plen <= max_chars:
                group_start, group_end = ps, pe
            else:
                p_txt = norm_text[ps:pe]
                if _is_md_table_block(p_txt):
                    out.extend(_split_md_table_spans(norm_text, ps, pe, max_chars, overlap))
                else:
                    out.extend(_split_window_spans(norm_text, ps, pe, max_chars, overlap))
    flush_group()
    return out


class MarkdownHeadingChunker:
    """Hardened heading-aware chunker preserving exact source character spans."""

    def __init__(
        self,
        profile_id: str,
        max_chunk_chars: int = 1000,
        overlap: int = 160,
        heading_hierarchy_mode: str = "auto",
    ) -> None:
        if max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        self.profile_id = profile_id
        self.max_chunk_chars = max_chunk_chars
        self.overlap = min(overlap, max_chunk_chars // 2)
        self.heading_hierarchy_mode = heading_hierarchy_mode

    def chunk(self, norm_text: str, doc_id: str) -> List[SpanChunk]:
        if not norm_text or not norm_text.strip():
            return []
        sections = parse_heading_sections(norm_text)
        if sections:
            resolve_heading_hierarchy(sections, mode=self.heading_hierarchy_mode)

        pending: List[Tuple[int, int, str, str]] = []  # (start, end, section_path, display_prefix)
        for sec in sections:
            if not sec.has_body:
                continue
            headers = list(sec.parent_headers)
            if sec.heading_text:
                headers.append(sec.heading_text)
            section_path = " > ".join(h for h in headers if h)
            spans = _split_section_spans(
                norm_text, sec.body_start, sec.body_end, self.max_chunk_chars, self.overlap
            )
            for cs, ce, prefix in spans:
                if ce > cs:
                    pending.append((cs, ce, section_path, prefix))

        # Heading-only document fallback: preserve heading text itself as chunk(s)
        if not pending:
            t = _trim_span(norm_text, 0, len(norm_text))
            if t is None:
                return []
            for cs, ce, prefix in _split_window_spans(
                norm_text, t[0], t[1], self.max_chunk_chars, self.overlap
            ):
                if ce > cs:
                    pending.append((cs, ce, "", prefix))

        total = len(pending)
        chunks: List[SpanChunk] = []
        for idx, (cs, ce, spath, prefix) in enumerate(pending):
            raw = norm_text[cs:ce]
            assert ce > cs and norm_text[cs:ce] == raw
            chunks.append(
                SpanChunk(
                    profile_id=self.profile_id,
                    doc_id=doc_id,
                    chunk_uid=f"{self.profile_id}:{doc_id}-{idx}-{total}",
                    ord_index=idx,
                    total_count=total,
                    char_start=cs,
                    char_end=ce,
                    section_path=spath,
                    raw_text=raw,
                    display_prefix=prefix,
                )
            )
        return chunks
