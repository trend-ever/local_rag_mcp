"""Optional scanned-PDF cloud OCR plugin (MinerU v4 HTTP API).

Strictly opt-in: NEVER reads hardcoded credentials or internal credential folders.
Activated ONLY when BOTH `LOCAL_RAG_OCR_PLUGIN=mineru` (or `--ocr-plugin mineru`)
AND `MINERU_API_TOKEN` are explicitly provided by the user.
"""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

from local_rag.errors import OcrRequiredError
from local_rag.security import (
    MAX_TOTAL_UNCOMPRESSED_BYTES,
    redact_secrets,
    validate_embed_base_url,
)

DEFAULT_MINERU_BASE_URL = "https://mineru.net/api/v4"


class _NoRedirect(urllib_request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise RuntimeError(f"Unexpected HTTP redirect ({code}) from OCR endpoint.")


def is_mineru_configured(ocr_plugin: Optional[str] = None) -> bool:
    plugin = (ocr_plugin or os.environ.get("LOCAL_RAG_OCR_PLUGIN") or "").strip().lower()
    token = (os.environ.get("MINERU_API_TOKEN") or "").strip()
    return plugin == "mineru" and bool(token)


def extract_pdf_via_mineru(
    path: Path,
    api_token: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_sec: float = 120.0,
) -> str:
    """Upload a single scanned PDF to MinerU v4 batch API and return extracted Markdown."""
    token = (api_token or os.environ.get("MINERU_API_TOKEN") or "").strip()
    if not token:
        raise OcrRequiredError("MINERU_API_TOKEN not set; cannot run optional MinerU OCR plugin.")

    norm_base, _ = validate_embed_base_url(base_url or os.environ.get("MINERU_API_BASE") or DEFAULT_MINERU_BASE_URL)
    opener = urllib_request.build_opener(_NoRedirect())
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    def _json_req(method: str, url: str, body: Optional[dict] = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib_request.Request(url, data=data, headers=headers, method=method)
        try:
            with opener.open(req, timeout=30.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib_error.HTTPError as exc:
            detail = redact_secrets(exc.read(2048).decode("utf-8", errors="ignore"), token)
            raise OcrRequiredError(f"MinerU HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise OcrRequiredError(f"MinerU request failed: {redact_secrets(str(exc), token)}") from exc

    # 1. Request presigned upload URL
    init_resp = _json_req(
        "POST",
        f"{norm_base}/file-urls/batch",
        {
            "enable_formula": True,
            "enable_table": True,
            "language": "ch",
            "files": [{"name": path.name, "is_ocr": True, "data_id": path.stem[:32]}],
        },
    )
    data_obj = init_resp.get("data") or {}
    batch_id = data_obj.get("batch_id")
    file_urls = data_obj.get("file_urls") or []
    if not batch_id or not file_urls:
        raise OcrRequiredError("MinerU failed to issue upload URL.")

    # 2. PUT raw PDF bytes to presigned URL (without Authorization header!)
    upload_url = str(file_urls[0])
    validate_embed_base_url(upload_url)
    put_req = urllib_request.Request(upload_url, data=path.read_bytes(), method="PUT")
    try:
        with urllib_request.urlopen(put_req, timeout=60.0) as resp:
            if resp.status not in (200, 201, 204):
                raise OcrRequiredError(f"MinerU file upload HTTP {resp.status}.")
    except OcrRequiredError:
        raise
    except Exception as exc:
        raise OcrRequiredError(f"MinerU file upload failed: {redact_secrets(str(exc), token)}") from exc

    # 3. Poll batch extraction status
    deadline = time.monotonic() + timeout_sec
    zip_url = ""
    while time.monotonic() < deadline:
        poll = _json_req("GET", f"{norm_base}/extract-results/batch/{batch_id}")
        items = (poll.get("data") or {}).get("extract_result") or []
        if items:
            st = str(items[0].get("state") or "").lower()
            if st == "done":
                zip_url = str(items[0].get("full_zip_url") or "")
                break
            if st == "failed":
                err_msg = redact_secrets(str(items[0].get("err_msg") or "unknown"), token)
                raise OcrRequiredError(f"MinerU OCR failed: {err_msg}")
        time.sleep(2.0)

    if not zip_url:
        raise OcrRequiredError("MinerU OCR timed out waiting for result.")

    validate_embed_base_url(zip_url)
    try:
        with urllib_request.urlopen(zip_url, timeout=60.0) as resp:
            zip_bytes = resp.read(MAX_TOTAL_UNCOMPRESSED_BYTES + 1)
    except Exception as exc:
        raise OcrRequiredError(f"MinerU download failed: {redact_secrets(str(exc), token)}") from exc

    if len(zip_bytes) > MAX_TOTAL_UNCOMPRESSED_BYTES:
        raise OcrRequiredError("MinerU result archive exceeds size limit.")

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        md_members = [n for n in zf.namelist() if n.lower().endswith(".md") and ".." not in n]
        if not md_members:
            raise OcrRequiredError("MinerU result archive contained no Markdown file.")
        md_members.sort(key=lambda n: (0 if n.endswith("full.md") else 1, len(n)))
        return zf.read(md_members[0]).decode("utf-8", errors="replace")
