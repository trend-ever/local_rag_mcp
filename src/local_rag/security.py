"""Security helpers: secret redaction, safe HTTP URL checks, anti-ZipBomb & anti-XXE XML."""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse
from xml.etree import ElementTree as ET
from xml.parsers import expat

from local_rag.errors import UnsafeDocumentError, ValidationError

MAX_ARCHIVE_DISK_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_ARCHIVE_ENTRIES = 5000
MAX_ENTRY_UNCOMPRESSED_BYTES = 20 * 1024 * 1024  # 20 MiB
MAX_TOTAL_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MiB
MAX_COMPRESSION_RATIO = 100.0
COMPRESSION_RATIO_CHECK_THRESHOLD = 1 * 1024 * 1024  # 1 MiB

_SENSITIVE_PATTERNS = [
    re.compile(r"(Bearer\s+)[^\s\"',;]+", re.IGNORECASE),
    re.compile(r"\b(sk-[A-Za-z0-9_-]{8,})\b"),
    re.compile(r"\b(oatk_[A-Za-z0-9_-]{8,})\b"),
    re.compile(r"(://)([^:@/\s]+):([^@/\s]+)(@)"),
]

_ALLOWED_LOCAL_HTTP_HOSTS = {"127.0.0.1", "localhost", "::1"}
_SENSITIVE_ENV_FRAGMENTS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL")


def redact_secrets(text: str, api_key: Optional[str] = None) -> str:
    """Scrub known API keys, Bearer tokens, and URL credentials from text."""
    if not text:
        return ""
    out = str(text)
    if api_key and len(api_key) >= 4:
        out = out.replace(api_key, "[REDACTED]")
    out = _SENSITIVE_PATTERNS[0].sub(r"\1[REDACTED]", out)
    out = _SENSITIVE_PATTERNS[1].sub("[REDACTED_KEY]", out)
    out = _SENSITIVE_PATTERNS[2].sub("[REDACTED_TOKEN]", out)
    out = _SENSITIVE_PATTERNS[3].sub(r"\1[REDACTED]:[REDACTED]\4", out)
    return out


def validate_embed_base_url(base_url: str) -> Tuple[str, str]:
    """Validate Embedding API base URL against SSRF / scheme / credential leaks.

    Returns (normalized_base_url, host_port_key).
    """
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValidationError("Embedding base URL must not be empty.")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValidationError("Embedding base URL missing hostname.")
    if parsed.username or parsed.password:
        raise ValidationError("Embedding base URL must not embed credentials in URL.")
    if scheme == "https":
        pass
    elif scheme == "http":
        if host not in _ALLOWED_LOCAL_HTTP_HOSTS:
            raise ValidationError(
                f"Plain HTTP embedding endpoint is only allowed for localhost/127.0.0.1, got host={host!r}."
            )
    else:
        raise ValidationError(f"Unsupported embedding URL scheme {scheme!r}; expected https.")
    port_part = f":{parsed.port}" if parsed.port else ""
    return cleaned, f"{host}{port_part}"


def sanitized_subprocess_env() -> Dict[str, str]:
    """Return a copy of os.environ with API keys / tokens stripped for helper subprocesses."""
    clean: Dict[str, str] = {}
    for k, v in os.environ.items():
        upper = k.upper()
        if any(frag in upper for frag in _SENSITIVE_ENV_FRAGMENTS):
            continue
        clean[k] = v
    return clean


def _reject_dtd(*_args, **_kwargs) -> None:
    raise UnsafeDocumentError("XML DTD/ENTITY declarations are forbidden (anti-XXE/Billion-Laughs).")


def safe_xml_frombytes(raw: bytes) -> ET.Element:
    """Parse XML bytes after rejecting any DTD/ENTITY declarations via expat.

    Protects macOS Python 3.9 (expat 2.2.8) where Billion Laughs protection is off by default.
    """
    if not raw:
        raise UnsafeDocumentError("Empty XML payload.")
    if len(raw) > MAX_ENTRY_UNCOMPRESSED_BYTES:
        raise UnsafeDocumentError(f"XML payload exceeds limit ({len(raw)} bytes).")
    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _reject_dtd
    parser.EntityDeclHandler = _reject_dtd
    parser.UnparsedEntityDeclHandler = _reject_dtd
    parser.ExternalEntityRefHandler = lambda *_a, **_kw: _reject_dtd()
    try:
        parser.Parse(raw, True)
    except UnsafeDocumentError:
        raise
    except expat.ExpatError as exc:
        raise UnsafeDocumentError(f"Malformed XML: {exc}") from exc
    return ET.fromstring(raw)


def validate_ooxml_zip(path: Path) -> None:
    """Validate an OOXML ZIP archive against Zip Bombs, path traversal, and huge entries."""
    try:
        disk_size = path.stat().st_size
    except OSError as exc:
        raise UnsafeDocumentError(f"Cannot stat archive: {exc}") from exc
    if disk_size > MAX_ARCHIVE_DISK_BYTES:
        raise UnsafeDocumentError(
            f"Archive size {disk_size} exceeds maximum {MAX_ARCHIVE_DISK_BYTES} bytes."
        )
    try:
        zf = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise UnsafeDocumentError(f"Invalid ZIP/OOXML container: {exc}") from exc

    total_read = 0
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_ENTRIES:
            raise UnsafeDocumentError(f"Archive contains too many entries ({len(infos)}).")
        for info in infos:
            name = info.filename
            if "\x00" in name or name.startswith("/") or name.startswith("\\"):
                raise UnsafeDocumentError(f"Illegal absolute/null path in archive: {name!r}")
            parts = name.replace("\\", "/").split("/")
            if ".." in parts:
                raise UnsafeDocumentError(f"Path traversal detected in archive: {name!r}")
            if info.is_dir():
                continue
            # Stream-read with hard cap (do NOT trust forged ZipInfo.file_size header).
            entry_read = 0
            with zf.open(info, "r") as stream:
                while True:
                    buf = stream.read(65536)
                    if not buf:
                        break
                    entry_read += len(buf)
                    total_read += len(buf)
                    if entry_read > MAX_ENTRY_UNCOMPRESSED_BYTES:
                        raise UnsafeDocumentError(
                            f"Archive entry {name!r} exceeds uncompressed size limit."
                        )
                    if total_read > MAX_TOTAL_UNCOMPRESSED_BYTES:
                        raise UnsafeDocumentError("Archive total uncompressed size exceeds limit.")
            if entry_read > COMPRESSION_RATIO_CHECK_THRESHOLD:
                ratio = entry_read / max(1, info.compress_size)
                if ratio > MAX_COMPRESSION_RATIO:
                    raise UnsafeDocumentError(
                        f"Suspicious compression ratio ({ratio:.1f}x) in entry {name!r}."
                    )


def safe_zip_read(zf: zipfile.ZipFile, member: str) -> bytes:
    """Read a single ZIP member with hard uncompressed byte limit."""
    if "\x00" in member or member.startswith("/") or ".." in member.replace("\\", "/").split("/"):
        raise UnsafeDocumentError(f"Illegal zip member path: {member!r}")
    with zf.open(member, "r") as stream:
        data = stream.read(MAX_ENTRY_UNCOMPRESSED_BYTES + 1)
    if len(data) > MAX_ENTRY_UNCOMPRESSED_BYTES:
        raise UnsafeDocumentError(f"Archive member {member!r} exceeds byte limit.")
    return data


def normalize_posix_path(path_str: str) -> str:
    """Normalize OS path string to forward slashes."""
    return (path_str or "").replace("\\", "/")
