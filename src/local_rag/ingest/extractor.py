"""Safe, permissive-license local document text extractor with heading restoration."""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

from local_rag.errors import (
    EmptyDocumentError,
    EncryptedDocumentError,
    ExtractorMissingError,
    OcrRequiredError,
    UnsafeDocumentError,
)
from local_rag.security import (
    safe_xml_frombytes,
    safe_zip_read,
    sanitized_subprocess_env,
    validate_ooxml_zip,
)

SUPPORTED_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".log",
    ".csv",
    ".tsv",
    ".json",
    ".docx",
    ".pptx",
    ".xlsx",
    ".pdf",
}

DEFERRED_LEGACY_EXTENSIONS = {".doc", ".xls", ".ppt"}

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_MAX_TEXT_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB

# Conservative Chinese official/research document heading patterns
_CN_H1_RE = re.compile(r"^第[一二三四五六七八九十百千0-9]+[篇部章]\s*\S.*$")
_CN_H2_RE = re.compile(r"^(?:[一二三四五六七八九十]+、|第[一二三四五六七八九十百千0-9]+节\s*\S).*$")
_CN_H3_RE = re.compile(r"^(?:\d+\.\d+(?:\.\d+)?\s+\S|（[一二三四五六七八九十]+）\s*\S|\([一二三四五六七八九十]+\)\s*\S).*$")
_SENTENCE_END_CHARS = set("。，；！？,;!?：:")

_PDFKIT_SWIFT_SCRIPT = r"""
import Foundation
import PDFKit

let args = CommandLine.arguments
guard let sepIdx = args.firstIndex(of: "--"), sepIdx + 1 < args.count else {
    let err = ["status": "error", "detail": "missing pdf path argument"]
    if let d = try? JSONSerialization.data(withJSONObject: err) {
        FileHandle.standardOutput.write(d)
    }
    exit(0)
}
let path = args[sepIdx + 1]
let url = URL(fileURLWithPath: path)
guard let doc = PDFDocument(url: url) else {
    let err = ["status": "error", "detail": "cannot open PDF via PDFKit"]
    if let d = try? JSONSerialization.data(withJSONObject: err) {
        FileHandle.standardOutput.write(d)
    }
    exit(0)
}
if doc.isLocked {
    if !doc.unlock(withPassword: "") || doc.isLocked {
        let out = ["status": "encrypted", "detail": "password protected PDF"]
        if let d = try? JSONSerialization.data(withJSONObject: out) {
            FileHandle.standardOutput.write(d)
        }
        exit(0)
    }
}
var pages: [String] = []
for i in 0..<doc.pageCount {
    let txt = doc.page(at: i)?.string ?? ""
    pages.append(txt)
}
var outlines: [[String: Any]] = []
func walkOutline(_ node: PDFOutline, level: Int) {
    if let label = node.label?.trimmingCharacters(in: .whitespacesAndNewlines), !label.isEmpty {
        if let page = node.destination?.page {
            let pageIdx = doc.index(for: page)
            if pageIdx != NSNotFound {
                outlines.append(["page": pageIdx + 1, "level": min(max(level, 1), 4), "title": label])
            }
        }
    }
    for j in 0..<node.numberOfChildren {
        if let child = node.child(at: j) {
            walkOutline(child, level: level + 1)
        }
    }
}
if let root = doc.outlineRoot {
    for j in 0..<root.numberOfChildren {
        if let child = root.child(at: j) {
            walkOutline(child, level: 1)
        }
    }
}
let payload: [String: Any] = [
    "status": "ok",
    "page_count": doc.pageCount,
    "pages": pages,
    "outlines": outlines
]
if let data = try? JSONSerialization.data(withJSONObject: payload) {
    FileHandle.standardOutput.write(data)
}
"""

_MACOS_CLT_OK: Optional[bool] = None


def _has_macos_clt() -> bool:
    """Check `xcode-select -p` without triggering GUI install popup."""
    global _MACOS_CLT_OK
    if _MACOS_CLT_OK is not None:
        return _MACOS_CLT_OK
    if sys.platform != "darwin":
        _MACOS_CLT_OK = False
        return False
    swift_bin = Path("/usr/bin/swift")
    if not swift_bin.exists():
        _MACOS_CLT_OK = False
        return False
    try:
        proc = subprocess.run(
            ["/usr/bin/xcode-select", "-p"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3.0,
            check=False,
            env=sanitized_subprocess_env(),
        )
        _MACOS_CLT_OK = proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        _MACOS_CLT_OK = False
    return _MACOS_CLT_OK


def detect_pdf_backend() -> str:
    """Return active PDF backend name without installing or spawning popups."""
    try:
        import pypdf  # type: ignore  # noqa: F401
        return "pypdf"
    except ImportError:
        pass
    try:
        import pdfplumber  # type: ignore  # noqa: F401
        return "pdfplumber"
    except ImportError:
        pass
    if _has_macos_clt():
        return "macos_pdfkit"
    return "none"


@dataclass
class ExtractedDocument:
    normalized_text: str
    extractor_used: str
    page_count: Optional[int] = None
    warnings: List[str] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Canonical text normalization shared by extractor and chunker."""
    s = (text or "").lstrip("\ufeff").replace("\x00", "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _restore_cn_heading_line(line: str) -> str:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or len(stripped) > 48:
        return line
    if stripped[-1] in _SENTENCE_END_CHARS:
        return line
    if _CN_H1_RE.match(stripped):
        return f"# {stripped}"
    if _CN_H2_RE.match(stripped):
        return f"## {stripped}"
    if _CN_H3_RE.match(stripped):
        return f"### {stripped}"
    return line


def _restore_plain_headings(text: str) -> str:
    lines = text.splitlines()
    return "\n".join(_restore_cn_heading_line(ln) for ln in lines)


def _escape_md_cell(val: str) -> str:
    return (val or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()


def _rows_to_markdown_table(rows: List[List[str]]) -> str:
    cleaned = [[_escape_md_cell(c) for c in row] for row in rows if any((c or "").strip() for c in row)]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep] + body)


def _check_ooxml_encrypted_and_safe(path: Path) -> None:
    """Detect OLE2-wrapped encrypted OOXML before validating zip against bombs/XXE."""
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head == _OLE2_MAGIC:
        raise EncryptedDocumentError("Encrypted OOXML container (OLE2 EncryptedPackage).")
    validate_ooxml_zip(path)
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        if "EncryptionInfo" in names or "EncryptedPackage" in names:
            raise EncryptedDocumentError("OOXML archive contains EncryptionInfo.")
        # Scan XML/rels members for DTD/ENTITY declarations even before openpyxl reads them.
        for name in names:
            low = name.lower()
            if low.endswith(".xml") or low.endswith(".rels"):
                safe_xml_frombytes(safe_zip_read(zf, name))


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _extract_docx(path: Path) -> ExtractedDocument:
    _check_ooxml_encrypted_and_safe(path)
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise UnsafeDocumentError("Invalid .docx: missing word/document.xml")

        # Parse style definitions for Heading1..6 / 标题 1..6 / outlineLvl
        style_levels: Dict[str, int] = {}
        if "word/styles.xml" in zf.namelist():
            styles_root = safe_xml_frombytes(safe_zip_read(zf, "word/styles.xml"))
            for elem in styles_root.iter():
                if _local_tag(elem.tag) != "style":
                    continue
                style_id = ""
                for ak, av in elem.attrib.items():
                    if _local_tag(ak) == "styleId":
                        style_id = av
                        break
                if not style_id:
                    continue
                lvl = _infer_heading_level_from_name(style_id)
                for child in elem:
                    ct = _local_tag(child.tag)
                    if ct == "name":
                        for ak, av in child.attrib.items():
                            if _local_tag(ak) == "val":
                                inferred = _infer_heading_level_from_name(av)
                                if inferred:
                                    lvl = inferred
                    elif ct == "pPr":
                        for pchild in child:
                            if _local_tag(pchild.tag) == "outlineLvl":
                                for ak, av in pchild.attrib.items():
                                    if _local_tag(ak) == "val" and av.isdigit():
                                        ov = int(av)
                                        if 0 <= ov <= 5:
                                            lvl = ov + 1
                if lvl:
                    style_levels[style_id] = lvl

        doc_root = safe_xml_frombytes(safe_zip_read(zf, "word/document.xml"))
        body = None
        for child in doc_root:
            if _local_tag(child.tag) == "body":
                body = child
                break
        if body is None:
            raise EmptyDocumentError("Empty .docx document body.")

        blocks: List[str] = []
        for elem in body:
            tag = _local_tag(elem.tag)
            if tag == "p":
                lvl = None
                texts: List[str] = []
                for pchild in elem:
                    pt = _local_tag(pchild.tag)
                    if pt == "pPr":
                        for pr in pchild:
                            prt = _local_tag(pr.tag)
                            if prt == "pStyle":
                                for ak, av in pr.attrib.items():
                                    if _local_tag(ak) == "val":
                                        lvl = style_levels.get(av) or _infer_heading_level_from_name(av)
                            elif prt == "outlineLvl":
                                for ak, av in pr.attrib.items():
                                    if _local_tag(ak) == "val" and av.isdigit():
                                        ov = int(av)
                                        if 0 <= ov <= 5:
                                            lvl = ov + 1
                    else:
                        for sub in pchild.iter():
                            st = _local_tag(sub.tag)
                            if st == "t" and sub.text:
                                texts.append(sub.text)
                            elif st == "tab":
                                texts.append("\t")
                            elif st in ("br", "cr"):
                                texts.append("\n")
                para = "".join(texts).strip()
                if not para:
                    continue
                if lvl and 1 <= lvl <= 6:
                    blocks.append(f"{'#' * lvl} {para.replace(chr(10), ' ')}")
                else:
                    blocks.append(_restore_cn_heading_line(para))
            elif tag == "tbl":
                rows: List[List[str]] = []
                for tr in elem:
                    if _local_tag(tr.tag) != "tr":
                        continue
                    row_vals: List[str] = []
                    for tc in tr:
                        if _local_tag(tc.tag) != "tc":
                            continue
                        cell_parts = [
                            sub.text
                            for sub in tc.iter()
                            if _local_tag(sub.tag) == "t" and sub.text
                        ]
                        row_vals.append("".join(cell_parts).strip())
                    if row_vals:
                        rows.append(row_vals)
                md_tbl = _rows_to_markdown_table(rows)
                if md_tbl:
                    blocks.append(md_tbl)

    norm = normalize_text("\n\n".join(blocks))
    if not norm:
        raise EmptyDocumentError("No extractable text in .docx.")
    return ExtractedDocument(normalized_text=norm, extractor_used="stdlib_docx")


def _infer_heading_level_from_name(name: str) -> Optional[int]:
    s = (name or "").strip()
    m = re.match(r"^(?:heading|标题)\s*([1-6])$", s, re.IGNORECASE)
    if m:
        return int(m.group(1))
    if s.lower() in ("title", "标题"):
        return 1
    return None


def _extract_pptx(path: Path) -> ExtractedDocument:
    _check_ooxml_encrypted_and_safe(path)
    slide_re = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        slides: List[Tuple[int, str]] = []
        for n in names:
            m = slide_re.match(n)
            if m:
                slides.append((int(m.group(1)), n))
        slides.sort(key=lambda pair: pair[0])
        if not slides:
            raise EmptyDocumentError("No slides found in .pptx.")

        sections: List[str] = []
        for slide_num, slide_name in slides:
            root = safe_xml_frombytes(safe_zip_read(zf, slide_name))
            title_text = ""
            body_blocks: List[str] = []

            for elem in root.iter():
                lt = _local_tag(elem.tag)
                if lt == "sp":
                    is_title = False
                    for sub in elem.iter():
                        if _local_tag(sub.tag) == "ph":
                            ph_type = (sub.attrib.get("type") or "").lower()
                            if ph_type in ("title", "ctrtitle"):
                                is_title = True
                                break
                    paras: List[str] = []
                    for sub in elem.iter():
                        if _local_tag(sub.tag) == "p":
                            p_txt = "".join(
                                t.text for t in sub.iter() if _local_tag(t.tag) == "t" and t.text
                            ).strip()
                            if p_txt:
                                paras.append(p_txt)
                    if not paras:
                        continue
                    if is_title and not title_text:
                        title_text = " ".join(paras)
                    else:
                        body_blocks.extend(paras)
                elif lt == "tbl":
                    rows: List[List[str]] = []
                    for tr in elem:
                        if _local_tag(tr.tag) != "tr":
                            continue
                        row_vals: List[str] = []
                        for tc in tr:
                            if _local_tag(tc.tag) != "tc":
                                continue
                            c_txt = "".join(
                                t.text for t in tc.iter() if _local_tag(t.tag) == "t" and t.text
                            ).strip()
                            row_vals.append(c_txt)
                        if row_vals:
                            rows.append(row_vals)
                    md_tbl = _rows_to_markdown_table(rows)
                    if md_tbl:
                        body_blocks.append(md_tbl)

            if not title_text and body_blocks:
                candidate = body_blocks[0]
                if not candidate.startswith("|") and len(candidate) <= 80:
                    title_text = body_blocks.pop(0)
            heading = f"# Slide {slide_num}: {title_text}" if title_text else f"# Slide {slide_num}"

            # Optional speaker notes (via slide relationships first, fallback to notesSlide{N}.xml)
            note_member = f"ppt/notesSlides/notesSlide{slide_num}.xml"
            if note_member in names:
                note_root = safe_xml_frombytes(safe_zip_read(zf, note_member))
                note_lines: List[str] = []
                for sp in note_root.iter():
                    if _local_tag(sp.tag) != "sp":
                        continue
                    is_body = any(
                        _local_tag(sub.tag) == "ph" and (sub.attrib.get("type") or "").lower() == "body"
                        for sub in sp.iter()
                    )
                    if not is_body:
                        continue
                    for p in sp.iter():
                        if _local_tag(p.tag) == "p":
                            txt = "".join(
                                t.text for t in p.iter() if _local_tag(t.tag) == "t" and t.text
                            ).strip()
                            if txt:
                                note_lines.append(txt)
                if note_lines:
                    body_blocks.append("**演讲者备注**：" + " ".join(note_lines))

            if body_blocks:
                sections.append(heading + "\n\n" + "\n\n".join(body_blocks))
            elif title_text:
                sections.append(heading + "\n\n" + title_text)

    norm = normalize_text("\n\n".join(sections))
    if not norm:
        raise EmptyDocumentError("No extractable text in .pptx.")
    return ExtractedDocument(normalized_text=norm, extractor_used="stdlib_pptx", page_count=len(slides))


def _extract_xlsx_stdlib(path: Path) -> ExtractedDocument:
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = safe_xml_frombytes(safe_zip_read(zf, "xl/sharedStrings.xml"))
            for si in ss_root:
                if _local_tag(si.tag) == "si":
                    shared_strings.append(
                        "".join(t.text for t in si.iter() if _local_tag(t.tag) == "t" and t.text)
                    )
        rel_map: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = safe_xml_frombytes(safe_zip_read(zf, "xl/_rels/workbook.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                target = (rel.attrib.get("Target") or "").lstrip("/")
                if target and not target.startswith("xl/"):
                    target = f"xl/{target}"
                if rid and target:
                    rel_map[rid] = target
        sheets: List[Tuple[str, str]] = []
        if "xl/workbook.xml" in names:
            wb_root = safe_xml_frombytes(safe_zip_read(zf, "xl/workbook.xml"))
            for elem in wb_root.iter():
                if _local_tag(elem.tag) == "sheet":
                    sname = elem.attrib.get("name") or "Sheet"
                    rid = ""
                    for ak, av in elem.attrib.items():
                        if _local_tag(ak) == "id":
                            rid = av
                            break
                    target = rel_map.get(rid, "")
                    if target in names:
                        sheets.append((sname, target))
        if not sheets:
            for idx, n in enumerate(sorted(x for x in names if re.match(r"^xl/worksheets/sheet\d+\.xml$", x)), 1):
                sheets.append((f"Sheet{idx}", n))

        sections: List[str] = []
        for sname, smember in sheets:
            sroot = safe_xml_frombytes(safe_zip_read(zf, smember))
            rows: List[List[str]] = []
            for row_el in sroot.iter():
                if _local_tag(row_el.tag) != "row":
                    continue
                vals: List[str] = []
                for c_el in row_el:
                    if _local_tag(c_el.tag) != "c":
                        continue
                    ctype = c_el.attrib.get("t", "")
                    val_text = ""
                    if ctype == "inlineStr":
                        val_text = "".join(
                            t.text for t in c_el.iter() if _local_tag(t.tag) == "t" and t.text
                        )
                    else:
                        v_el = next((ch for ch in c_el if _local_tag(ch.tag) == "v"), None)
                        if v_el is not None and v_el.text is not None:
                            if ctype == "s" and v_el.text.isdigit():
                                sidx = int(v_el.text)
                                val_text = shared_strings[sidx] if 0 <= sidx < len(shared_strings) else ""
                            else:
                                val_text = v_el.text
                    vals.append(val_text)
                if any(v.strip() for v in vals):
                    rows.append(vals)
            md_tbl = _rows_to_markdown_table(rows)
            if md_tbl:
                sections.append(f"# Sheet: {sname}\n\n{md_tbl}")

    norm = normalize_text("\n\n".join(sections))
    if not norm:
        raise EmptyDocumentError("No extractable cells in .xlsx.")
    return ExtractedDocument(normalized_text=norm, extractor_used="stdlib_xlsx")


def _extract_xlsx(path: Path) -> ExtractedDocument:
    _check_ooxml_encrypted_and_safe(path)
    try:
        import openpyxl  # type: ignore
    except ImportError:
        return _extract_xlsx_stdlib(path)

    warnings: List[str] = []
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    sections: List[str] = []
    try:
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows: List[List[str]] = []
            for row in ws.iter_rows(values_only=True):
                vals = ["" if v is None else str(v) for v in row]
                if any(v.strip() for v in vals):
                    rows.append(vals)
            md_tbl = _rows_to_markdown_table(rows)
            if md_tbl:
                sections.append(f"# Sheet: {sname}\n\n{md_tbl}")
    finally:
        wb.close()

    norm = normalize_text("\n\n".join(sections))
    if not norm:
        raise EmptyDocumentError("No extractable cells in .xlsx.")
    return ExtractedDocument(normalized_text=norm, extractor_used="openpyxl", warnings=warnings)


def _format_pdf_pages(
    pages: List[str], outlines: Optional[List[Tuple[int, int, str]]] = None
) -> str:
    by_page: Dict[int, List[Tuple[int, str]]] = {}
    for pno, lvl, title in outlines or []:
        by_page.setdefault(pno, []).append((lvl, title))

    blocks: List[str] = []
    for idx, page_txt in enumerate(pages, 1):
        cleaned = (page_txt or "").replace("\x00", "").strip()
        hdrs = by_page.get(idx, [])
        prefix_lines = [f"{'#' * min(max(lvl, 1), 4)} {title}" for lvl, title in hdrs]
        if not prefix_lines:
            prefix_lines = [f"## Page {idx}"]
        if cleaned:
            restored = _restore_plain_headings(cleaned)
            blocks.append("\n".join(prefix_lines) + "\n\n" + restored)
    return normalize_text("\n\n".join(blocks))


def _check_pdf_text_density(norm_text: str, page_count: int) -> None:
    # Strip synthetic page headers before counting real characters
    stripped = re.sub(r"^#{1,6}\s+Page\s+\d+\s*$", "", norm_text, flags=re.MULTILINE)
    non_ws = len(re.sub(r"\s+", "", stripped))
    if page_count >= 1 and (non_ws < 20 or (page_count >= 3 and non_ws / page_count < 10)):
        raise OcrRequiredError(
            f"PDF has minimal extractable text layer ({non_ws} chars across {page_count} page(s)); OCR required."
        )


def _extract_pdf_macos_pdfkit(path: Path) -> ExtractedDocument:
    proc = subprocess.run(
        ["/usr/bin/swift", "-", "--", str(path)],
        input=_PDFKIT_SWIFT_SCRIPT.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30.0,
        check=False,
        env=sanitized_subprocess_env(),
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(f"macOS PDFKit helper failed (rc={proc.returncode}): {detail}")
    raw_out = proc.stdout.decode("utf-8", errors="replace").strip()
    if not raw_out:
        raise RuntimeError("macOS PDFKit helper returned empty output.")
    payload = json.loads(raw_out)
    status = payload.get("status")
    if status == "encrypted":
        raise EncryptedDocumentError(payload.get("detail") or "Encrypted PDF.")
    if status != "ok":
        raise RuntimeError(payload.get("detail") or "Failed to extract PDF via PDFKit.")
    pages = [str(p) for p in payload.get("pages") or []]
    page_count = int(payload.get("page_count") or len(pages))
    outlines = [
        (int(o["page"]), int(o["level"]), str(o["title"]))
        for o in (payload.get("outlines") or [])
        if o.get("title")
    ]
    norm = _format_pdf_pages(pages, outlines)
    _check_pdf_text_density(norm, page_count)
    return ExtractedDocument(normalized_text=norm, extractor_used="macos_pdfkit", page_count=page_count)


def _extract_pdf(path: Path) -> ExtractedDocument:
    # 1. Try pypdf (recommended cross-platform BSD-3 backend)
    try:
        import pypdf  # type: ignore
    except ImportError:
        pypdf = None

    if pypdf is not None:
        try:
            reader = pypdf.PdfReader(str(path))
        except Exception as exc:
            msg = str(exc).lower()
            if "crypt" in msg or "password" in msg:
                raise EncryptedDocumentError(f"Encrypted PDF: {exc}") from exc
            raise
        if reader.is_encrypted:
            try:
                res = reader.decrypt("")
            except Exception as exc:
                if "cryptography" in str(exc).lower():
                    raise ExtractorMissingError(
                        "Encrypted/AES PDF requires `pip install 'pypdf[crypto]'` (cryptography)."
                    ) from exc
                raise EncryptedDocumentError("Password-protected PDF.") from exc
            if not res:
                raise EncryptedDocumentError("Password-protected PDF.")
        pages = [(page.extract_text() or "") for page in reader.pages]
        outlines: List[Tuple[int, int, str]] = []
        try:
            def _walk(items, lvl: int) -> None:
                for it in items:
                    if isinstance(it, list):
                        _walk(it, lvl + 1)
                    else:
                        title = str(getattr(it, "title", "") or "").strip()
                        if title:
                            pidx = reader.get_destination_page_number(it)
                            if isinstance(pidx, int) and pidx >= 0:
                                outlines.append((pidx + 1, min(lvl, 4), title))
            if reader.outline:
                _walk(reader.outline, 1)
        except Exception:
            outlines = []
        norm = _format_pdf_pages(pages, outlines)
        _check_pdf_text_density(norm, len(pages))
        return ExtractedDocument(normalized_text=norm, extractor_used="pypdf", page_count=len(pages))

    # 2. Try pdfplumber (MIT)
    try:
        import pdfplumber  # type: ignore
    except ImportError:
        pdfplumber = None

    if pdfplumber is not None:
        try:
            with pdfplumber.open(str(path)) as pdf:
                pages = [(p.extract_text() or "") for p in pdf.pages]
        except Exception as exc:
            if "password" in str(exc).lower() or "encrypt" in str(exc).lower():
                raise EncryptedDocumentError("Password-protected PDF.") from exc
            raise
        norm = _format_pdf_pages(pages)
        _check_pdf_text_density(norm, len(pages))
        return ExtractedDocument(normalized_text=norm, extractor_used="pdfplumber", page_count=len(pages))

    # 3. macOS PDFKit safe fallback (only if Xcode CLT is installed)
    if _has_macos_clt():
        return _extract_pdf_macos_pdfkit(path)

    raise ExtractorMissingError(
        "No PDF extractor available. Install optional docs extras: pip install 'pypdf[crypto]'."
    )


def _extract_csv(path: Path, delimiter: str) -> ExtractedDocument:
    if path.stat().st_size > _MAX_TEXT_FILE_BYTES:
        raise UnsafeDocumentError("CSV/TSV file exceeds 20 MiB limit.")
    raw = _decode_bytes(path.read_bytes())
    reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
    rows = [list(r) for r in reader]
    md = _rows_to_markdown_table(rows)
    norm = normalize_text(md)
    if not norm:
        raise EmptyDocumentError("Empty CSV/TSV file.")
    return ExtractedDocument(normalized_text=norm, extractor_used="stdlib_csv")


def extract_document(path: Path, ocr_plugin: Optional[str] = None) -> ExtractedDocument:
    """Extract normalized Markdown-like text from a supported local file."""
    ext = path.suffix.lower()
    if ext in DEFERRED_LEGACY_EXTENSIONS:
        raise ExtractorMissingError(
            f"Legacy binary format {ext!r} is deferred to v0.1; convert to .{ext[1:]}x or install v0.1."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractorMissingError(f"Unsupported extension: {ext!r}")

    if ext in (".md", ".markdown"):
        if path.stat().st_size > _MAX_TEXT_FILE_BYTES:
            raise UnsafeDocumentError("Markdown file exceeds 20 MiB limit.")
        norm = normalize_text(_decode_bytes(path.read_bytes()))
        if not norm:
            raise EmptyDocumentError("Empty Markdown file.")
        return ExtractedDocument(normalized_text=norm, extractor_used="stdlib_markdown")

    if ext in (".txt", ".log"):
        if path.stat().st_size > _MAX_TEXT_FILE_BYTES:
            raise UnsafeDocumentError("Text file exceeds 20 MiB limit.")
        raw = _decode_bytes(path.read_bytes())
        norm = normalize_text(_restore_plain_headings(raw))
        if not norm:
            raise EmptyDocumentError("Empty text file.")
        return ExtractedDocument(normalized_text=norm, extractor_used="stdlib_text")

    if ext == ".csv":
        return _extract_csv(path, ",")
    if ext == ".tsv":
        return _extract_csv(path, "\t")

    if ext == ".json":
        if path.stat().st_size > _MAX_TEXT_FILE_BYTES:
            raise UnsafeDocumentError("JSON file exceeds 20 MiB limit.")
        raw = _decode_bytes(path.read_bytes()).strip()
        if not raw:
            raise EmptyDocumentError("Empty JSON file.")
        try:
            obj = json.loads(raw)
            pretty = json.dumps(obj, ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            pretty = raw
        return ExtractedDocument(normalized_text=normalize_text(pretty), extractor_used="stdlib_json")

    if ext == ".docx":
        return _extract_docx(path)
    if ext == ".pptx":
        return _extract_pptx(path)
    if ext == ".xlsx":
        return _extract_xlsx(path)
    if ext == ".pdf":
        try:
            return _extract_pdf(path)
        except OcrRequiredError:
            from local_rag.ingest.mineru_plugin import extract_pdf_via_mineru, is_mineru_configured
            if is_mineru_configured(ocr_plugin):
                md_text = extract_pdf_via_mineru(path)
                norm = normalize_text(md_text)
                if not norm:
                    raise OcrRequiredError("MinerU OCR plugin returned empty text.")
                return ExtractedDocument(normalized_text=norm, extractor_used="mineru_ocr_plugin")
            raise

    raise ExtractorMissingError(f"Unsupported extension: {ext!r}")
