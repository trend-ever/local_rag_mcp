"""Comprehensive verification suite covering TC-D01 ~ TC-D10 and all V2.0 red-team regressions."""

from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from local_rag.config import LocalRagConfig  # noqa: E402
from local_rag.errors import (  # noqa: E402
    ComparisonStateError,
    IdempotencyConflictError,
    UnsafeDocumentError,
    ValidationError,
)
from local_rag.ingest.chunker import MarkdownHeadingChunker  # noqa: E402
from local_rag.ingest.extractor import extract_document, normalize_text  # noqa: E402
from local_rag.ingest.mineru_plugin import extract_pdf_via_mineru, is_mineru_configured  # noqa: E402
from local_rag.installer import install_mcp_target, uninstall_mcp_target  # noqa: E402
from local_rag.mcp_server import read_mcp_frame, write_mcp_frame  # noqa: E402
from local_rag.recall.engine import LocalRagEngine  # noqa: E402
from local_rag.recall.span_compare import build_blind_comparison_payload, compute_span_overlap  # noqa: E402
from local_rag.security import redact_secrets, safe_xml_frombytes, validate_embed_base_url  # noqa: E402
from local_rag.tuning.bradley_terry import fit_hierarchical_bt  # noqa: E402


def _make_blank_pdf(path: Path) -> None:
    """Create a valid 1-page blank PDF with no extractable text layer."""
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    path.write_bytes(bytes(buf))


class TestLocalRagDemo(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="local_rag_test_")
        self.tmp_path = Path(self._tmp.name)
        self.db_path = self.tmp_path / "meta.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _engine(self, embed_mode: str = "bm25_only", **overrides) -> LocalRagEngine:
        cfg = LocalRagConfig.from_env(db_path=str(self.db_path), embed_mode=embed_mode)
        if overrides:
            vals = dict(cfg.__dict__)
            vals.update(overrides)
            cfg = LocalRagConfig(**vals)
        return LocalRagEngine(cfg)

    # ------------------------------------------------------------------
    # TC-D01: Security, license compliance, anti-XXE, anti-ZipBomb, symlinks
    # ------------------------------------------------------------------
    def test_tc_d01_security_compliance_and_attack_surface(self) -> None:
        # 1. Apache-2.0 LICENSE & NOTICE exist
        self.assertTrue((ROOT / "LICENSE").exists())
        self.assertTrue((ROOT / "NOTICE").exists())
        self.assertIn("Apache License", (ROOT / "LICENSE").read_text(encoding="utf-8"))

        # 2. Scan repository files for leaked credentials or forbidden AGPL/GPL deps
        secret_re = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|oatk_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,})\b")
        for p in ROOT.rglob("*"):
            if not p.is_file() or p.suffix in (".docx", ".pptx", ".xlsx", ".pdf", ".pyc"):
                continue
            if any(part in ("__pycache__", ".venv", "venv", ".git") for part in p.parts):
                continue
            if p.name == "test_local_rag_demo.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(secret_re.search(txt), f"Sensitive pattern matched in {p}")

        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
        for banned in ("pymupdf", "fitz", "mineru", "antiword", "jieba\""):
            self.assertNotIn(banned, pyproject)

        # 3. Direct Billion Laughs XML rejection (critical on macOS Python 3.9 expat 2.2.8!)
        lol_xml = (
            b'<?xml version="1.0"?>'
            b'<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            b"<root>&lol2;</root>"
        )
        with self.assertRaises(UnsafeDocumentError):
            safe_xml_frombytes(lol_xml)

        # 4. Malicious .docx with Billion Laughs, path traversal .docx, and escaping symlink
        attack_dir = self.tmp_path / "attacks"
        attack_dir.mkdir()
        evil_xml_docx = attack_dir / "billion_laughs.docx"
        with zipfile.ZipFile(evil_xml_docx, "w") as zf:
            zf.writestr("word/document.xml", lol_xml)

        evil_trav_docx = attack_dir / "traversal.docx"
        with zipfile.ZipFile(evil_trav_docx, "w") as zf:
            zf.writestr("../escape.xml", b"<x/>")
            zf.writestr("word/document.xml", b"<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body/></w:document>")

        outside = self.tmp_path / "outside_secret.txt"
        outside.write_text("TOP SECRET OUTSIDE FILE", encoding="utf-8")
        sym = attack_dir / "escape_link.txt"
        os.symlink(str(outside), str(sym))

        good = attack_dir / "safe.md"
        good.write_text("# 安全测试\n\n这是正常文档内容。", encoding="utf-8")

        with self._engine("bm25_only") as eng:
            res = eng.add_source(str(attack_dir), follow_symlinks=False)
            self.assertEqual(res["indexed_new"], 1)
            reasons = {d["path"]: d["reason"] for d in res["skipped_details"]}
            self.assertEqual(reasons.get("billion_laughs.docx"), "unsafe_document")
            self.assertEqual(reasons.get("traversal.docx"), "unsafe_document")
            self.assertEqual(reasons.get("escape_link.txt"), "symlink_skipped")

            # Even with follow_symlinks=True, escaping symlink MUST still be rejected
            res2 = eng.add_source(str(attack_dir), follow_symlinks=True)
            reasons2 = {d["path"]: d["reason"] for d in res2["skipped_details"]}
            self.assertEqual(reasons2.get("escape_link.txt"), "symlink_skipped")

            # Verify POSIX 0600 db permissions
            if os.name == "posix":
                mode = os.stat(str(self.db_path)).st_mode & 0o777
                self.assertEqual(mode, 0o600)

    # ------------------------------------------------------------------
    # TC-D02: Heading chunker fixes + exact char_span + multi-format + wide table
    # ------------------------------------------------------------------
    def test_tc_d02_chunker_fixes_and_multiformat_extract(self) -> None:
        md_text = normalize_text(
            "前导摘要内容：本段位于第一个标题之前，必须被完整保留。\n\n"
            "# 第一章 架构总览\n\n"
            "总览导语说明。\n\n"
            "## 1.1 代码块屏蔽测试\n\n"
            "```python\n"
            "# 这不是 Markdown 一级标题\n"
            "x = 42\n"
            "```\n\n"
            "正文紧跟代码块之后。\n"
        )
        chunker = MarkdownHeadingChunker(profile_id="struct", max_chunk_chars=1000, overlap=160)
        chunks = chunker.chunk(md_text, "doc-1")
        # Preamble preserved
        self.assertTrue(any("前导摘要内容" in c.raw_text for c in chunks))
        # Fenced `#` comment NOT treated as heading
        self.assertFalse(any("这不是 Markdown 一级标题" in c.section_path for c in chunks))
        # markdown_levels preserves parent hierarchy even when H1 has body text
        self.assertTrue(any("第一章 架构总览 > 1.1 代码块屏蔽测试" == c.section_path for c in chunks))
        # Exact slice invariant
        for c in chunks:
            self.assertGreater(c.char_end, c.char_start)
            self.assertEqual(md_text[c.char_start : c.char_end], c.raw_text)

        # Wide Markdown table (> 0.4 * fine_max_chars) MUST NOT infinite-loop or emit zero-len spans
        wide_hdr = "| " + " | ".join(f"超长财务指标列名字段_{i:02d}" for i in range(15)) + " |"
        wide_sep = "| " + " | ".join(["---"] * 15) + " |"
        wide_rows = ["| " + " | ".join(f"数值{r}_{i}" for i in range(15)) + " |" for r in range(12)]
        wide_md = normalize_text("# 宽表\n\n" + "\n".join([wide_hdr, wide_sep] + wide_rows))
        fine_chunker = MarkdownHeadingChunker(profile_id="fine", max_chunk_chars=350, overlap=70)
        wide_chunks = fine_chunker.chunk(wide_md, "doc-wide")
        self.assertGreater(len(wide_chunks), 1)
        for c in wide_chunks:
            self.assertGreater(c.char_end, c.char_start)
            self.assertEqual(wide_md[c.char_start : c.char_end], c.raw_text)

        # Multi-format sample_docs ingest (.md/.txt/.csv/.json/.docx/.pptx/.xlsx/.pdf)
        sample_dir = ROOT / "sample_docs"
        with self._engine("bm25_only") as eng:
            res = eng.add_source(str(sample_dir), build_fine=True)
            self.assertGreaterEqual(res["indexed_new"], 7)
            # Ensure .docx heading breadcrumb, .pptx slide note, and .xlsx table all indexed
            r_docx = eng.search("外管局贸易外汇收支", mode="single")
            self.assertTrue(any("跨境收单补充协议" in h["breadcrumb"] and "第一章 跨境收单例外条款" in h["breadcrumb"] for h in r_docx["hits"]))
            r_pptx = eng.search("15到30次反馈", mode="single")
            self.assertTrue(any("Slide 1" in h["breadcrumb"] for h in r_pptx["hits"]))
            r_xlsx = eng.search("MCC_5015", mode="single")
            self.assertTrue(any("行业限额台账" in h["breadcrumb"] for h in r_xlsx["hits"]))
            # Cross-sheet boundary check: Sheet 1 rows must NOT glue Sheet 2 ("通道SLA") table header
            r_xlsx_tail = eng.search("MCC_5025", mode="single")
            sheet1_hits = [h for h in r_xlsx_tail["hits"] if "行业限额台账" in h["breadcrumb"]]
            self.assertGreaterEqual(len(sheet1_hits), 1)
            self.assertNotIn("银联主通道", sheet1_hits[0]["text"])

    # ------------------------------------------------------------------
    # TC-D03: Abnormal document isolation & readiness denominator includes failed
    # ------------------------------------------------------------------
    def test_tc_d03_abnormal_document_isolation(self) -> None:
        d = self.tmp_path / "abnormal"
        d.mkdir()
        (d / "ok.md").write_text("# 正常文档\n\n正常可检索正文内容超过二十个字符用于验证。", encoding="utf-8")
        (d / "empty.txt").write_text("   \n\n  ", encoding="utf-8")
        # OLE2-wrapped encrypted OOXML
        (d / "encrypted.docx").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
        # Corrupted docx
        (d / "broken.docx").write_bytes(b"not a zip at all")
        # Blank PDF -> ocr_required (when PDF backend exists) or extractor_missing
        _make_blank_pdf(d / "blank_scan.pdf")

        with self._engine("bm25_only") as eng:
            res = eng.add_source(str(d))
            self.assertEqual(res["indexed_new"], 1)
            reasons = {x["path"]: x["reason"] for x in res["skipped_details"]}
            self.assertEqual(reasons["encrypted.docx"], "encrypted_skipped")
            self.assertEqual(reasons["empty.txt"], "failed")
            self.assertEqual(reasons["broken.docx"], "unsafe_document")
            self.assertIn(reasons["blank_scan.pdf"], ("ocr_required", "extractor_missing"))

            st = eng.status()
            # R-07: readiness_ratio includes failed in denominator: 1 ready / (1 ready + 1 failed) = 0.5
            self.assertEqual(st["readiness_ratio"], 0.5)

    # ------------------------------------------------------------------
    # TC-D04: Incremental, rename zero-re-embed & fresh filename, vector backfill, safe prune
    # ------------------------------------------------------------------
    def test_tc_d04_incremental_rename_backfill_and_safe_prune(self) -> None:
        docs = self.tmp_path / "docs"
        docs2 = self.tmp_path / "docs2"
        docs.mkdir()
        docs2.mkdir()
        f_a = docs / "delete_me.md"
        f_b = docs / "old_name_2025.md"
        f_c = docs2 / "sibling_keep.md"
        f_a.write_text("# 待删除章节\n\n特殊独有关键词删除测试文本ALPHA99。", encoding="utf-8")
        f_b.write_text("# 重命名测试\n\n保持内容不变以便验证零重算与新文件名展示BETA88。", encoding="utf-8")
        f_c.write_text("# 兄弟目录保护\n\n绝不能在清理docs时误删docs2里的GAMMA77。", encoding="utf-8")

        # 1. Initial bm25_only ingest
        with self._engine("bm25_only") as eng:
            r1 = eng.add_source(str(docs))
            self.assertEqual(r1["indexed_new"], 2)
            r_sib = eng.add_source(str(docs2))
            self.assertEqual(r_sib["indexed_new"], 1)
            # Repeat unchanged
            r2 = eng.add_source(str(docs))
            self.assertEqual(r2["unchanged_skipped"], 2)
            doc_a_before = eng.store.get_document_by_abs_path("default", str(f_a.resolve()))
            self.assertIsNotNone(doc_a_before)
            orig_doc_a_id = doc_a_before["doc_id"]
            doc_b_before = eng.store.get_document_by_abs_path("default", str(f_b.resolve()))
            self.assertIsNotNone(doc_b_before)
            orig_doc_b_id = doc_b_before["doc_id"]

        # 2. Switch to local_hash_demo -> auto vector backfill (A-01)
        with self._engine("local_hash_demo") as eng:
            # Before backfill, search MUST degrade safely due to partial/zero vector coverage
            pre = eng.search("BETA88", mode="single")
            self.assertIn("partial_vector_coverage", pre["warnings"])
            self.assertEqual(pre["degraded"], "bm25_only")

            bf = eng.add_source(str(docs))
            self.assertEqual(bf["backfilled_embeddings"], 2)
            eng.add_source(str(docs2))

            # 3. Rename f_b -> new_name_2026.md and delete f_a, then re-import with prune_missing=True
            f_b_new = docs / "new_name_2026.md"
            f_b.rename(f_b_new)
            f_a.unlink()

            r3 = eng.add_source(str(docs), prune_missing=True)
            self.assertEqual(r3["renamed_reused"], 1)
            self.assertEqual(r3["pruned_deleted"], 1)

            # Verify doc_id preserved AND displayed breadcrumb shows NEW filename (A-02)
            doc_b_after = eng.store.get_document_by_abs_path("default", str(f_b_new.resolve()))
            self.assertIsNotNone(doc_b_after)
            self.assertEqual(doc_b_after["doc_id"], orig_doc_b_id)
            sr_b = eng.search("BETA88", mode="single")
            self.assertTrue(any("new_name_2026.md" in h["breadcrumb"] for h in sr_b["hits"]))
            self.assertFalse(any("old_name_2025.md" in h["text"] for h in sr_b["hits"]))

            # Verify deleted f_a completely gone from documents, chunks, chunks_fts (0 ghost rows!)
            self.assertIsNone(eng.store.get_document_by_id(orig_doc_a_id))
            c_left = eng.store._conn.execute("SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (orig_doc_a_id,)).fetchone()[0]
            f_left = eng.store._conn.execute("SELECT COUNT(*) FROM chunks_fts WHERE doc_id = ?", (orig_doc_a_id,)).fetchone()[0]
            self.assertEqual(c_left, 0)
            self.assertEqual(f_left, 0)
            # Zero FTS5 ghost hits and zero deleted doc_id in hybrid search
            self.assertEqual(eng.store.search_fts5("default", "struct", '"alpha99"', 10), [])
            sr_a = eng.search("ALPHA99", mode="single")
            self.assertFalse(any(h["doc_id"] == orig_doc_a_id for h in sr_a["hits"]))

            # Verify sibling directory docs2 was NOT accidentally pruned (A-03)
            sr_c = eng.search("GAMMA77", mode="single")
            self.assertTrue(any("sibling_keep.md" in h["file_path"] for h in sr_c["hits"]))

    # ------------------------------------------------------------------
    # TC-D05: Exact path_prefix & special characters (C++, A股, 第3条, [ERR:502])
    # ------------------------------------------------------------------
    def test_tc_d05_path_prefix_and_special_tokens(self) -> None:
        base = self.tmp_path / "pref"
        (base / "fin").mkdir(parents=True)
        (base / "final").mkdir(parents=True)
        (base / "fin" / "a.md").write_text("# 金融\n\nA股市场第3条规定与C++清算核[ERR:502]处理。", encoding="utf-8")
        (base / "final" / "b.md").write_text("# 归档\n\nA股市场第3条规定与C++清算核[ERR:502]处理。", encoding="utf-8")

        with self._engine("bm25_only") as eng:
            eng.add_source(str(base))
            # Prefix "fin" MUST NOT match "final/" (A-03)
            r_fin = eng.search("A股", path_prefix="fin", mode="single")
            self.assertEqual(len(r_fin["hits"]), 1)
            self.assertTrue(r_fin["hits"][0]["file_path"].startswith("fin/"))

            # Special symbols must not raise FTS5 syntax error and must hit
            for q in ("C++", "[ERR:502]", "A股", "第3条", "foo:bar-1.5%"):
                r = eng.search(q, path_prefix="fin", mode="single")
                self.assertEqual(r["mode_executed"], "single")
                if q != "foo:bar-1.5%":
                    self.assertGreaterEqual(len(r["hits"]), 1, f"Expected hit for query {q!r}")

    # ------------------------------------------------------------------
    # TC-D06: 3-track Embedding + Mock HTTP (429 retry, 401 key redaction, redirect block, cache)
    # ------------------------------------------------------------------
    def test_tc_d06_embedding_api_retry_redaction_cache_and_fallback(self) -> None:
        # Validate SSRF / scheme rules first
        with self.assertRaises(ValidationError):
            validate_embed_base_url("http://evil.example.com/v1")
        with self.assertRaises(ValidationError):
            validate_embed_base_url("file:///etc/passwd")
        with self.assertRaises(ValidationError):
            validate_embed_base_url("https://user:pass@api.example.com/v1")

        state = {"calls": 0, "mode": "retry_once"}
        secret_key = "sk-test-supersecret-987654321"

        class _MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                state["calls"] += 1
                if state["mode"] == "retry_once" and state["calls"] == 1:
                    self.send_response(429)
                    self.end_headers()
                    self.wfile.write(b'{"error":"rate limited"}')
                    return
                if state["mode"] == "echo_401":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(f"Incorrect API key provided: {secret_key}".encode("utf-8"))
                    return
                if state["mode"] == "redirect":
                    self.send_response(302)
                    self.send_header("Location", "https://evil.example.com/steal")
                    self.end_headers()
                    return
                inputs = req.get("input", [])
                data = []
                for idx, txt in enumerate(inputs):
                    # Simple deterministic 4-dim semantic mock vector
                    v = [
                        1.0 if "结算" in txt else 0.1,
                        1.0 if "保证金" in txt else 0.1,
                        1.0 if "错误" in txt else 0.1,
                        0.5,
                    ]
                    data.append({"index": idx, "embedding": v})
                resp = json.dumps({"data": data, "usage": {"prompt_tokens": 10, "total_tokens": 10}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp)

        httpd = socketserver.TCPServer(("127.0.0.1", 0), _MockHandler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            d = self.tmp_path / "api_docs"
            d.mkdir()
            (d / "p1.md").write_text("# 结算规范\n\n商户结算账户须为对公基本户。", encoding="utf-8")
            (d / "p2.md").write_text("# 保证金规范\n\n高风险行业基准保证金比例为5%。", encoding="utf-8")

            with self._engine(
                "api",
                embed_api_key=secret_key,
                embed_base_url=f"http://127.0.0.1:{port}/v1",
                embed_model="mock-embed-v1",
            ) as eng:
                # 1. First ingest hits 429 on call 1, retries on call 2 and succeeds
                r1 = eng.add_source(str(d))
                self.assertEqual(r1["indexed_new"], 2)
                self.assertGreaterEqual(state["calls"], 2)

                # 2. Force reindex hits embedding_cache -> 0 additional API calls!
                calls_after_first = state["calls"]
                r2 = eng.add_source(str(d), force_reindex=True)
                self.assertEqual(r2["reindexed_updated"], 2)
                self.assertEqual(state["calls"], calls_after_first)

                # 3. Search uses real API cosine track (not RRF score)
                sr = eng.search("结算账户", mode="single")
                self.assertEqual(sr["embedding_mode"], "api")
                self.assertEqual(sr["sufficiency"]["signal_type"], "cosine")
                self.assertIsNotNone(sr["sufficiency"]["top1"])

                # 4. 401 echoing secret key -> degrades to bm25_only AND redacts secret completely (R-04)
                state["mode"] = "echo_401"
                sr_401 = eng.search("保证金", mode="single")
                self.assertEqual(sr_401["degraded"], "bm25_only")
                serialized = json.dumps(sr_401, ensure_ascii=False)
                self.assertNotIn(secret_key, serialized)
                self.assertIn("[REDACTED]", serialized)

                # 5. Cross-host redirect blocked (R-04)
                state["mode"] = "redirect"
                sr_red = eng.search("保证金", mode="single")
                self.assertEqual(sr_red["degraded"], "bm25_only")
                self.assertTrue(any("redirect" in w.lower() for w in sr_red["warnings"]))
        finally:
            httpd.shutdown()
            httpd.server_close()

    # ------------------------------------------------------------------
    # TC-D07: Span-Jaccard, empty-unique suppression, blind ref_id expand, dual_answer
    # ------------------------------------------------------------------
    def test_tc_d07_span_jaccard_blind_ref_and_compare_styles(self) -> None:
        # Unit check C-02 empty-unique guard: A=[0,75), B=[0,150) -> J=0.5, ratio=2.0 -> both unique empty!
        hit_a = {"doc_id": "d1", "profile_id": "fine", "ord_index": 0, "chunk_uid": "fine:d1-0-1", "char_start": 0, "char_end": 75, "rel_path": "a.md", "breadcrumb": "a.md > s", "section_path": "s", "text": "x" * 75}
        hit_b = {"doc_id": "d1", "profile_id": "struct", "ord_index": 0, "chunk_uid": "struct:d1-0-1", "char_start": 0, "char_end": 150, "rel_path": "a.md", "breadcrumb": "a.md > s", "section_path": "s", "text": "x" * 150}
        ov = compute_span_overlap([hit_a], [hit_b])
        payload, _, both_empty = build_blind_comparison_payload("CMP-20261209-abcd", "evidence_card", [hit_a], [hit_b], ov)
        self.assertTrue(both_empty)
        self.assertEqual(len(payload["shared_hits"]), 1)

        # Integration check on sample_docs
        with self._engine("local_hash_demo") as eng:
            eng.add_source(str(ROOT / "sample_docs"))
            cmp_ec = eng.search(
                "第3条和ERR_502错误码规定",
                mode="compare",
                compare_style="evidence_card",
                _force_arms=("A1_fine_bm25", "A5_struct_wide"),
            )
            dump = json.dumps(cmp_ec, ensure_ascii=False)
            # C-03: No arm_id, profile prefix, or rank_score leaked!
            for forbidden in ("A1_fine_bm25", "A5_struct_wide", "fine:", "struct:", "rank_score"):
                self.assertNotIn(forbidden, dump)

            # Expand using blinded ref_id works seamlessly
            any_items = cmp_ec["shared_hits"] + cmp_ec["candidate_A_unique"] + cmp_ec["candidate_B_unique"]
            self.assertGreater(len(any_items), 0)
            ref_id = any_items[0]["ref_id"]
            self.assertTrue(ref_id.startswith("REF-"))
            exp = eng.expand_context(ref_id, before=1, after=1)
            self.assertGreaterEqual(exp["chunks_included"], 1)

            # Dual answer style returns isolated A/B contexts with [A1]/[B1] tags
            cmp_da = eng.search(
                "对比各支付渠道费率",
                mode="compare",
                compare_style="dual_answer",
                _force_arms=("A1_fine_bm25", "A5_struct_wide"),
            )
            self.assertIn("candidate_A_context", cmp_da)
            self.assertIn("candidate_B_context", cmp_da)
            self.assertEqual(cmp_da["candidate_A_context"][0]["citation_tag"], "[A1]")

    # ------------------------------------------------------------------
    # TC-D08: Silent mode, cooldown, and 50-trial slot randomization balance
    # ------------------------------------------------------------------
    def test_tc_d08_silent_cooldown_and_slot_balance(self) -> None:
        with self._engine("local_hash_demo") as eng:
            eng.add_source(str(ROOT / "sample_docs"))
            # Non-interactive never triggers compare
            r_silent = eng.search("第3条经营年限", mode="auto", interactive=False, session_id="s-silent")
            self.assertEqual(r_silent["mode_executed"], "single")
            self.assertEqual(r_silent["suppressed_reason"], "silent_non_interactive")

            # After one delivered comparison, immediate second auto search in same session hits cooldown
            eng.search("第3条经营年限", mode="compare", session_id="s-cool", _force_arms=("A1_fine_bm25", "A5_struct_wide"))
            r_cool = eng.search("第3条经营年限", mode="auto", interactive=True, session_id="s-cool")
            self.assertEqual(r_cool["mode_executed"], "single")
            self.assertEqual(r_cool["suppressed_reason"], "suppressed_cooldown")

            # 50-trial random slot assignment balance check
            from local_rag.tuning.bradley_terry import select_challenger_and_slots
            bt = fit_hierarchical_bt("default", [], ["A1_fine_bm25", "A3_struct_balanced", "A5_struct_wide"])
            champ_in_a = 0
            for _ in range(50):
                sa, sb, _ = select_challenger_and_slots(bt.bucket_summaries["B_exact"])
                if sa == bt.bucket_summaries["B_exact"].champion:
                    champ_in_a += 1
            self.assertTrue(12 <= champ_in_a <= 38, f"Unbalanced slot A count: {champ_in_a}/50")

    # ------------------------------------------------------------------
    # TC-D09: Batch L2-MAP BT convergence, order invariance, revote, idempotency, reset
    # ------------------------------------------------------------------
    def test_tc_d09_bt_convergence_invariance_idempotency_and_reset(self) -> None:
        # 1. Pure math check: order invariance & cross-bucket non-leak (D-01/D-02/D-03)
        arms = ["A1_fine_bm25", "A3_struct_balanced", "A5_struct_wide"]
        evs = (
            [{"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A3_struct_balanced", "raw_choice": "A"}] * 7
            + [{"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A5_struct_wide", "raw_choice": "A"}] * 7
            + [
                {"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A3_struct_balanced", "raw_choice": "tie"},
                {"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A5_struct_wide", "raw_choice": "both_bad"},
                {"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A3_struct_balanced", "raw_choice": "B"},
                {"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A5_struct_wide", "raw_choice": "B"},
            ]
        )
        m_fwd = fit_hierarchical_bt("kb", evs, arms)
        m_rev = fit_hierarchical_bt("kb", list(reversed(evs)), arms)
        self.assertEqual(
            m_fwd.bucket_summaries["B_exact"].mc_win_probability,
            m_rev.bucket_summaries["B_exact"].mc_win_probability,
        )
        self.assertTrue(m_fwd.bucket_summaries["B_exact"].converged)

        # Cross-bucket leak test: B_exact has 24 wins for A1, B_howto has A3 leading 2:1 -> B_howto MUST NOT converge to A1
        leak_evs = (
            [{"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A3_struct_balanced", "raw_choice": "A"}] * 12
            + [{"bucket_id": "B_exact", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A5_struct_wide", "raw_choice": "A"}] * 12
            + [{"bucket_id": "B_howto", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A3_struct_balanced", "raw_choice": "B"}] * 2
            + [{"bucket_id": "B_howto", "slot_a_arm_id": "A1_fine_bm25", "slot_b_arm_id": "A3_struct_balanced", "raw_choice": "A"}]
        )
        m_leak = fit_hierarchical_bt("kb", leak_evs, arms)
        self.assertFalse(m_leak.bucket_summaries["B_howto"].converged)

        # 2. Full engine integration: 18 votes (covering all active arms >= 2), idempotency, conflict, revote, reset
        with self._engine("bm25_only") as eng:
            eng.add_source(str(ROOT / "sample_docs"))
            cmp_ids: List[str] = []
            opponents = ["A3_struct_balanced", "A5_struct_wide"]
            for i in range(18):
                opp = opponents[i % 2]
                c = eng.search(f"第3条测试#{i}", mode="compare", _force_arms=("A1_fine_bm25", opp))
                cmp_ids.append(c["comparison_id"])
                choice = "tie" if i == 15 else ("both_bad" if i == 16 else "A")
                eng.feedback(action="vote", comparison_id=c["comparison_id"], preferred=choice, operation_id=f"v-{i}")

            # Duplicate operation_id with same params -> idempotent replay
            rep = eng.feedback(action="vote", comparison_id=cmp_ids[0], preferred="A", operation_id="v-0")
            self.assertTrue(rep["idempotent_replay"])

            # Duplicate operation_id with DIFFERENT params -> IDEMPOTENCY_CONFLICT (A-04)
            with self.assertRaises(IdempotencyConflictError):
                eng.feedback(action="vote", comparison_id=cmp_ids[0], preferred="B", operation_id="v-0")

            # Same-choice revote keeps exact strength (D-02)
            st_before = eng.status()["bucket_details"]["B_exact"]
            rv = eng.feedback(action="vote", comparison_id=cmp_ids[0], preferred="A", note="revote same", operation_id="v-revote")
            self.assertTrue(rv["is_revote"])
            st_after = eng.status()["bucket_details"]["B_exact"]
            self.assertEqual(st_before["arms"]["A1_fine_bm25"]["effective_strength"], st_after["arms"]["A1_fine_bm25"]["effective_strength"])
            self.assertEqual(st_after["champion"], "A1_fine_bm25")
            self.assertTrue(st_after["converged"])

            # Reset clears weights, saves snapshot, and forbids reviving pre-reset comparison (A-05)
            rst = eng.feedback(action="reset", kb_name="default", reason="test reset", operation_id="rst-1")
            self.assertEqual(rst["reset_events_count"], 18)
            st_rst = eng.status()["bucket_details"]["B_exact"]
            self.assertEqual(st_rst["arms"]["A1_fine_bm25"]["effective_strength"], 0.0)
            self.assertEqual(st_rst["exploration_rate"], 0.50)

            with self.assertRaises(ComparisonStateError) as ctx:
                eng.feedback(action="vote", comparison_id=cmp_ids[0], preferred="A", operation_id="revive-old")
            self.assertEqual(ctx.exception.code, "COMPARISON_ALREADY_RESET")

    # ------------------------------------------------------------------
    # TC-D10: Subprocess stdio MCP server (NDJSON + Chinese Content-Length + id=0 + 5 tools)
    # ------------------------------------------------------------------
    def test_tc_d10_stdio_mcp_both_framings_and_all_five_tools(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        env["LOCAL_RAG_EMBED_MODE"] = "bm25_only"
        env["LOCAL_RAG_DB"] = str(self.tmp_path / "mcp_ndjson.db")

        for framing, proto_ver in (("ndjson", "2025-03-26"), ("content_length", "2024-11-05")):
            env["LOCAL_RAG_DB"] = str(self.tmp_path / f"mcp_{framing}.db")
            proc = subprocess.Popen(
                [sys.executable, "-m", "local_rag", "serve-mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                def call(msg: Dict[str, Any]) -> Dict[str, Any]:
                    write_mcp_frame(proc.stdin, msg, framing)  # type: ignore[arg-type]
                    resp, det = read_mcp_frame(proc.stdout)  # type: ignore[arg-type]
                    self.assertIsNotNone(resp)
                    self.assertEqual(det, framing)
                    return resp  # type: ignore[return-value]

                # Test id=0 (must NOT be dropped as notification, A-07)
                init_resp = call({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": proto_ver}})
                self.assertEqual(init_resp["id"], 0)
                self.assertEqual(init_resp["result"]["protocolVersion"], proto_ver)

                # Notification (no response expected)
                write_mcp_frame(proc.stdin, {"jsonrpc": "2.0", "method": "notifications/initialized"}, framing)

                tools_resp = call({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
                names = [t["name"] for t in tools_resp["result"]["tools"]]
                self.assertEqual(
                    names,
                    ["kb_add_source", "kb_status", "kb_search", "kb_expand_context", "kb_feedback"],
                )

                # 1. kb_add_source (contains Chinese path test via query later)
                r_add = call({
                    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "kb_add_source", "arguments": {"path": str(ROOT / "sample_docs")}},
                })
                self.assertFalse(r_add["result"]["isError"])
                add_data = json.loads(r_add["result"]["content"][0]["text"])
                self.assertGreaterEqual(add_data["indexed_new"], 7)

                # 2. kb_status
                r_st = call({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "kb_status", "arguments": {}}})
                self.assertFalse(r_st["result"]["isError"])

                # 3. kb_search (multi-byte Chinese payload validates UTF-8 Content-Length byte framing!)
                r_sr = call({
                    "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {"name": "kb_search", "arguments": {"query": "第3条对结算账户与经营年限的要求是什么？", "mode": "compare"}},
                })
                self.assertFalse(r_sr["result"]["isError"])
                sr_data = json.loads(r_sr["result"]["content"][0]["text"])
                self.assertEqual(sr_data["mode_executed"], "compare")
                cmp_id = sr_data["comparison_id"]

                # 4. kb_expand_context via blinded ref_id
                refs = sr_data.get("shared_hits", []) + sr_data.get("candidate_A_unique", []) + sr_data.get("candidate_B_unique", [])
                self.assertGreater(len(refs), 0)
                r_ex = call({
                    "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                    "params": {"name": "kb_expand_context", "arguments": {"chunk_id": refs[0]["ref_id"]}},
                })
                self.assertFalse(r_ex["result"]["isError"])

                # 5. kb_feedback
                r_fb = call({
                    "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                    "params": {"name": "kb_feedback", "arguments": {"action": "vote", "comparison_id": cmp_id, "preferred": "A"}},
                })
                self.assertFalse(r_fb["result"]["isError"])
                fb_data = json.loads(r_fb["result"]["content"][0]["text"])
                self.assertIn("revealed_arms", fb_data)
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait(timeout=10)
                self.assertEqual(proc.returncode, 0)

    # ------------------------------------------------------------------
    # TC-D11: Built-in sensitive directory guard, .localragignore & ext filters
    # ------------------------------------------------------------------
    def test_tc_d11_sensitive_dir_guard_localragignore_and_filters(self) -> None:
        kb_dir = self.tmp_path / "my_kb"
        (kb_dir / "05-受限凭据").mkdir(parents=True)
        (kb_dir / "01-docs").mkdir(parents=True)
        (kb_dir / "历史留档").mkdir(parents=True)
        (kb_dir / "05-受限凭据" / "tokens.md").write_text("# Tokens\n\nSECRET_SHOULD_NEVER_INDEX", encoding="utf-8")
        (kb_dir / "01-docs" / "keep.md").write_text("# 正式文档\n\n这是需要检索的核心内容KEEP123。", encoding="utf-8")
        (kb_dir / "01-docs" / "dump.json").write_text('{"noise": "SKIPJSON456"}', encoding="utf-8")
        (kb_dir / "历史留档" / "old.md").write_text("# 旧档\n\n被localragignore屏蔽的内容OLD789。", encoding="utf-8")
        (kb_dir / ".localragignore").write_text("# ignore archives\n历史留档/\n", encoding="utf-8")

        with self._engine("bm25_only") as eng:
            res = eng.add_source(
                str(kb_dir),
                include_extensions=[".md", ".txt"],
            )
            self.assertEqual(res["indexed_new"], 1)
            reasons = {x["path"]: x["reason"] for x in res["skipped_details"]}
            self.assertEqual(reasons.get("05-受限凭据"), "sensitive_dir_skipped")
            self.assertEqual(len(eng.search("KEEP123", mode="single")["hits"]), 1)
            self.assertEqual(len(eng.search("SECRET_SHOULD_NEVER_INDEX", mode="single")["hits"]), 0)
            self.assertEqual(len(eng.search("SKIPJSON456", mode="single")["hits"]), 0)
            self.assertEqual(len(eng.search("OLD789", mode="single")["hits"]), 0)

    # ------------------------------------------------------------------
    # TC-D12: One-click multi-CLI installer/uninstaller (TOML + JSON + Skill)
    # ------------------------------------------------------------------
    def test_tc_d12_one_click_installer_and_uninstaller(self) -> None:
        # 1. Codex TOML + AGENTS.md skill injection + idempotency + backup + uninstall
        codex_cfg = self.tmp_path / "codex_config.toml"
        codex_cfg.write_text('[mcp_servers.existing]\ncommand = "echo"\n', encoding="utf-8")
        proj_dir = self.tmp_path / "proj"
        proj_dir.mkdir()

        r1 = install_mcp_target(
            "codex",
            data_dir=self.tmp_path / "rag_home",
            project_dir=str(proj_dir),
            with_skill=True,
            config_path_override=str(codex_cfg),
        )
        self.assertEqual(r1["status"], "installed")
        self.assertIsNotNone(r1["backup_path"])
        self.assertTrue(Path(r1["backup_path"]).exists())
        txt1 = codex_cfg.read_text(encoding="utf-8")
        self.assertIn("[mcp_servers.existing]", txt1)
        self.assertEqual(txt1.count("[mcp_servers.local-rag]"), 1)
        agents_md = proj_dir / "AGENTS.md"
        self.assertTrue(agents_md.exists())
        self.assertIn("local-rag", agents_md.read_text(encoding="utf-8"))

        # Re-install must be idempotent (still exactly 1 block)
        install_mcp_target(
            "codex",
            data_dir=self.tmp_path / "rag_home",
            project_dir=str(proj_dir),
            with_skill=True,
            config_path_override=str(codex_cfg),
        )
        self.assertEqual(codex_cfg.read_text(encoding="utf-8").count("[mcp_servers.local-rag]"), 1)

        u1 = uninstall_mcp_target("codex", config_path_override=str(codex_cfg))
        self.assertTrue(u1["removed"])
        txt_after = codex_cfg.read_text(encoding="utf-8")
        self.assertIn("[mcp_servers.existing]", txt_after)
        self.assertNotIn("[mcp_servers.local-rag]", txt_after)

        # 2. JSON host (Antigravity / Claude) key-level merge preserving sibling servers
        ag_cfg = self.tmp_path / "mcp_config.json"
        ag_cfg.write_text(
            json.dumps({"mcpServers": {"existing-mcp": {"command": "node", "args": ["srv.js"]}}}),
            encoding="utf-8",
        )
        r2 = install_mcp_target(
            "antigravity",
            data_dir=self.tmp_path / "rag_home",
            config_path_override=str(ag_cfg),
        )
        self.assertIn("existing-mcp", r2["registered_servers"])
        self.assertIn("local-rag", r2["registered_servers"])
        u2 = uninstall_mcp_target("antigravity", config_path_override=str(ag_cfg))
        self.assertTrue(u2["removed"])
        self.assertEqual(u2["remaining_servers"], ["existing-mcp"])

    # ------------------------------------------------------------------
    # TC-D13: Zero-key offline Chinese semantic ONNX track & 4-arm unlock
    # ------------------------------------------------------------------
    def test_tc_d13_local_onnx_semantic_and_four_arms(self) -> None:
        try:
            import fastembed  # type: ignore  # noqa: F401
        except ImportError:
            self.skipTest("fastembed not installed in zero-dep Python runtime")

        sem_dir = self.tmp_path / "sem_docs"
        sem_dir.mkdir()
        (sem_dir / "bank.md").write_text(
            "# 对公账户面签要求\n\n"
            "申请公司对公基本存款账户时，需携带营业执照正本、法定代表人身份证原件及企业公章前往银行网点面签。",
            encoding="utf-8",
        )
        (sem_dir / "k8s.md").write_text(
            "# 集群运维\n\n生产环境部署 Kubernetes 集群应关闭 swap 并定期备份 etcd 快照。",
            encoding="utf-8",
        )
        (sem_dir / "grocery.md").write_text(
            "# 购物清单\n\n周末去超市采购新鲜水果、牛奶和全麦面包。",
            encoding="utf-8",
        )

        with self._engine("local_onnx") as eng:
            add_res = eng.add_source(str(sem_dir))
            self.assertEqual(add_res["indexed_new"], 3)
            st = eng.status()
            self.assertEqual(st["embedding_mode"], "local_onnx")
            self.assertEqual(st["vector_backend"], "blob_numpy")
            self.assertEqual(st["vector_coverage_ratio"], 1.0)
            self.assertEqual(len(st["active_arms"]), 4)
            self.assertIn("A4_struct_semantic", st["active_arms"])

            # Paraphrased semantic query with minimal lexical overlap
            sr = eng.search("企业开立结算账号需要带哪些证件材料？", mode="single", top_k=3)
            self.assertEqual(sr["embedding_mode"], "local_onnx")
            self.assertEqual(sr["sufficiency"]["signal_type"], "cosine")
            self.assertGreater(len(sr["hits"]), 0)
            self.assertEqual(sr["hits"][0]["file_path"], "bank.md")
            self.assertIsNotNone(sr["hits"][0]["cosine_score"])
            self.assertGreater(sr["hits"][0]["cosine_score"], 0.45)

    # ------------------------------------------------------------------
    # TC-D14: Optional MinerU OCR plugin strict opt-in + mock roundtrip
    # ------------------------------------------------------------------
    def test_tc_d14_optional_mineru_ocr_plugin_opt_in(self) -> None:
        from local_rag.errors import OcrRequiredError

        scan_pdf = self.tmp_path / "scan_report.pdf"
        _make_blank_pdf(scan_pdf)

        # Default (not configured) must NOT call network and must raise OcrRequiredError
        self.assertFalse(is_mineru_configured(None))
        with self.assertRaises(OcrRequiredError):
            extract_document(scan_pdf, ocr_plugin=None)

        # Build an in-memory ZIP result mimicking MinerU full_zip_url
        import io
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("report/full.md", "# 扫描研报正文\n\n归母净利润同比增长 28.5%。\n")
        zip_payload = zbuf.getvalue()

        server_port: List[int] = [0]

        class _MockMinerU(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                port = server_port[0]
                if self.headers.get("Authorization") != "Bearer secret_mineru_tok_xyz":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b"invalid token secret_mineru_tok_xyz")
                    return
                body = json.dumps({
                    "data": {
                        "batch_id": "batch-mock-001",
                        "file_urls": [f"http://127.0.0.1:{port}/upload/scan.pdf"],
                    }
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_PUT(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.end_headers()

            def do_GET(self) -> None:
                port = server_port[0]
                if self.path.startswith("/api/v4/extract-results/batch/"):
                    body = json.dumps({
                        "data": {
                            "extract_result": [{
                                "state": "done",
                                "full_zip_url": f"http://127.0.0.1:{port}/download/result.zip",
                            }]
                        }
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/download/result.zip":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(zip_payload)))
                    self.end_headers()
                    self.wfile.write(zip_payload)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = socketserver.TCPServer(("127.0.0.1", 0), _MockMinerU)
        server_port[0] = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        old_env = {k: os.environ.get(k) for k in ("LOCAL_RAG_OCR_PLUGIN", "MINERU_API_TOKEN", "MINERU_API_BASE")}
        try:
            base = f"http://127.0.0.1:{server_port[0]}/api/v4"
            # Verify error secret redaction with bad token
            with self.assertRaises(OcrRequiredError) as ctx:
                extract_pdf_via_mineru(scan_pdf, api_token="wrong_tok", base_url=base, timeout_sec=5.0)
            self.assertNotIn("wrong_tok", str(ctx.exception))

            # Verify happy path through extract_document opt-in
            os.environ["LOCAL_RAG_OCR_PLUGIN"] = "mineru"
            os.environ["MINERU_API_TOKEN"] = "secret_mineru_tok_xyz"
            os.environ["MINERU_API_BASE"] = base
            doc = extract_document(scan_pdf, ocr_plugin="mineru")
            self.assertEqual(doc.extractor_used, "mineru_ocr_plugin")
            self.assertIn("归母净利润同比增长 28.5%", doc.normalized_text)
        finally:
            srv.shutdown()
            srv.server_close()
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
