"""Chinese & technical identifier tokenizer for SQLite FTS5.

Supports optional `rjieba` and zero-dependency pure-Python fallback
(CJK 2-grams + boundary unigrams adjacent to ASCII/digits + C++/C# symbol mapping).
"""

from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

try:
    import rjieba as _rjieba  # type: ignore
except ImportError:  # pragma: no cover
    _rjieba = None

BACKEND_RJIEBA = "rjieba"
BACKEND_PYTHON = "python_cjk_bigram"

_SYMBOL_REWRITES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9_])[Cc]\+\+(?![A-Za-z0-9_])"), " cpp "),
    (re.compile(r"(?<![A-Za-z0-9_])[Cc]#(?![A-Za-z0-9_])"), " csharp "),
    (re.compile(r"(?<![A-Za-z0-9_])\.[Nn][Ee][Tt](?![A-Za-z0-9_])"), " dotnet "),
)

_TOKEN_SPAN_RE = re.compile(
    r"([\u4e00-\u9fff]+)|([A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)"
)
_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_ASCII_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# High-frequency Chinese functional particles split out on query side to reduce cross-word pseudo-bigrams
_QUERY_STOP_CHARS: Set[str] = set("的了是在有和与对为吗呢吧啊嘛呀着过得地之及或等把将被从向给于中上下")
_QUERY_STOP_WORDS: Set[str] = {
    "什么", "哪些", "怎么", "如何", "是否", "可以", "需要", "应该", "请问", "一下", "有关", "关于", "目前", "这个", "那个",
}
_EN_STOP_WORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "and", "or", "with", "by", "as", "at", "from",
}


def detect_default_tokenizer_backend() -> str:
    return BACKEND_RJIEBA if _rjieba is not None else BACKEND_PYTHON


def _rewrite_symbols(text: str) -> str:
    out = text or ""
    for pat, repl in _SYMBOL_REWRITES:
        out = pat.sub(repl, out)
    return out


def _expand_ascii_token(tok: str) -> List[str]:
    low = tok.lower()
    out = [low]
    if any(sep in low for sep in ("-", "_", ".")):
        # Also emit compact alphanumeric form (e.g., "err_502" -> "err502", "err", "502")
        subparts = [p for p in re.split(r"[-_.]+", low) if p]
        for p in subparts:
            if p != low:
                out.append(p)
        joined = "".join(subparts)
        if joined and joined != low and joined not in out:
            out.append(joined)
    return out


def _tokenize_python_index(text: str) -> List[str]:
    """Index-side zero-dependency tokenization: CJK 2-grams + boundary unigrams + ASCII."""
    rewritten = _rewrite_symbols(text)
    matches = list(_TOKEN_SPAN_RE.finditer(rewritten))
    tokens: List[str] = []
    for idx, m in enumerate(matches):
        cjk, asc = m.group(1), m.group(2)
        if asc:
            tokens.extend(_expand_ascii_token(asc))
            continue
        assert cjk is not None
        n = len(cjk)
        if n == 1:
            tokens.append(cjk)
            continue
        # Check adjacency to ASCII/digit token before or after this CJK run (e.g., "A股", "B类", "第3条", "T+1日")
        prev_is_asc = idx > 0 and matches[idx - 1].group(2) is not None and (m.start() - matches[idx - 1].end() <= 1)
        next_is_asc = idx + 1 < len(matches) and matches[idx + 1].group(2) is not None and (matches[idx + 1].start() - m.end() <= 1)
        if prev_is_asc:
            tokens.append(cjk[0])
        for i in range(n - 1):
            tokens.append(cjk[i : i + 2])
        if next_is_asc:
            tokens.append(cjk[-1])
    return tokens


def _tokenize_rjieba(text: str, is_query: bool = False) -> List[str]:
    rewritten = _rewrite_symbols(text)
    if _rjieba is None:
        return _tokenize_python_query(text) if is_query else _tokenize_python_index(text)
    raw = _rjieba.cut_for_search(rewritten)
    out: List[str] = []
    for tok in raw:
        t = tok.strip()
        if not t:
            continue
        if _ASCII_RE.match(t):
            out.extend(_expand_ascii_token(t))
        elif _CJK_RE.match(t):
            if is_query and (t in _QUERY_STOP_WORDS or (len(t) == 1 and t in _QUERY_STOP_CHARS)):
                continue
            out.append(t)
        else:
            # Preserve mixed ASCII+CJK tokens produced by rjieba (e.g. "A股", "B类", "第3条")
            for m in _TOKEN_SPAN_RE.finditer(t):
                cjk, asc = m.group(1), m.group(2)
                if asc:
                    out.extend(_expand_ascii_token(asc))
                elif cjk:
                    if is_query and (cjk in _QUERY_STOP_WORDS or (len(cjk) == 1 and cjk in _QUERY_STOP_CHARS)):
                        continue
                    out.append(cjk)
    return out


def _tokenize_python_query(text: str) -> List[str]:
    """Query-side tokenization: split CJK by stop chars to suppress pseudo-bigrams; prioritize identifiers."""
    rewritten = _rewrite_symbols(text)
    matches = list(_TOKEN_SPAN_RE.finditer(rewritten))
    asc_tokens: List[str] = []
    cjk_tokens: List[str] = []

    for idx, m in enumerate(matches):
        cjk, asc = m.group(1), m.group(2)
        if asc:
            for t in _expand_ascii_token(asc):
                if t not in _EN_STOP_WORDS:
                    asc_tokens.append(t)
            continue
        assert cjk is not None
        prev_is_asc = idx > 0 and matches[idx - 1].group(2) is not None and (m.start() - matches[idx - 1].end() <= 1)
        next_is_asc = idx + 1 < len(matches) and matches[idx + 1].group(2) is not None and (matches[idx + 1].start() - m.end() <= 1)
        if len(cjk) == 1:
            if cjk not in _QUERY_STOP_CHARS or prev_is_asc or next_is_asc:
                cjk_tokens.append(cjk)
            continue
        # Preserve boundary unigram next to ASCII/number (e.g. "A股" -> "股", "第3条" -> "条")
        if prev_is_asc and cjk[0] not in _QUERY_STOP_CHARS:
            cjk_tokens.append(cjk[0])
        # Split on stop chars to reduce noisy cross-word bigrams
        segments = re.split(f"[{''.join(re.escape(c) for c in _QUERY_STOP_CHARS)}]+", cjk)
        emitted_any = False
        for seg in segments:
            if not seg or seg in _QUERY_STOP_WORDS:
                continue
            if len(seg) == 1:
                if prev_is_asc or next_is_asc:
                    cjk_tokens.append(seg)
                    emitted_any = True
            else:
                for i in range(len(seg) - 1):
                    bg = seg[i : i + 2]
                    if bg not in _QUERY_STOP_WORDS:
                        cjk_tokens.append(bg)
                        emitted_any = True
        if not emitted_any:
            for i in range(len(cjk) - 1):
                cjk_tokens.append(cjk[i : i + 2])
        if next_is_asc and cjk[-1] not in _QUERY_STOP_CHARS:
            cjk_tokens.append(cjk[-1])

    # Deduplicate preserving informative priority: ASCII/identifiers first, then CJK (keeping tail terms if long)
    dedup_asc = list(dict.fromkeys(asc_tokens))
    dedup_cjk = list(dict.fromkeys(cjk_tokens))
    combined = dedup_asc + dedup_cjk
    max_terms = 24
    if len(combined) > max_terms:
        keep_asc = dedup_asc[:12]
        rem = max_terms - len(keep_asc)
        # Keep head + tail of CJK terms so trailing core question nouns are not dropped
        head_n = rem // 2
        tail_n = rem - head_n
        keep_cjk = dedup_cjk[:head_n] + dedup_cjk[-tail_n:]
        combined = list(dict.fromkeys(keep_asc + keep_cjk))
    return combined


def tokenize_for_index(text: str, backend: Optional[str] = None) -> str:
    """Return space-separated FTS5-ready token stream for document indexing."""
    chosen = backend or detect_default_tokenizer_backend()
    if chosen == BACKEND_RJIEBA and _rjieba is not None:
        toks = _tokenize_rjieba(text, is_query=False)
    else:
        toks = _tokenize_python_index(text)
    return " ".join(toks)


def tokenize_for_query(query: str, backend: Optional[str] = None) -> List[str]:
    """Return ordered list of query terms for FTS5 MATCH construction."""
    chosen = backend or detect_default_tokenizer_backend()
    if chosen == BACKEND_RJIEBA and _rjieba is not None:
        toks = _tokenize_rjieba(query, is_query=True)
        toks = list(dict.fromkeys(toks))[:24]
    else:
        toks = _tokenize_python_query(query)
    if not toks:
        # Fallback: extract any single alphanumeric/CJK characters
        toks = list(dict.fromkeys(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+", _rewrite_symbols(query).lower())))[:12]
    return toks


def build_fts5_match_expr(terms: List[str]) -> str:
    """Escape every term safely for SQLite FTS5 MATCH (prevents syntax errors on C++, ERR:502, etc.)."""
    safe_terms: List[str] = []
    for t in terms:
        cleaned = (t or "").replace('"', "").strip()
        if not cleaned:
            continue
        safe_terms.append(f'"{cleaned}"')
    return " OR ".join(safe_terms)
