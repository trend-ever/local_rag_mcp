"""Zero-dependency binary-framed JSON-RPC 2.0 stdio MCP Server (Python 3.9+).

Supports both NDJSON (MCP 2025-03-26) and Content-Length (LSP/MCP 2024-11-05) framing,
mirrors client framing, preserves id=0/id='', enforces 16 MiB frame cap, and keeps stdout clean.
"""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from local_rag import __version__
from local_rag.config import LocalRagConfig
from local_rag.errors import LocalRagError
from local_rag.recall.engine import LocalRagEngine
from local_rag.security import redact_secrets

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "kb_add_source",
        "description": (
            "Import and incrementally index a local file or directory into the local SQLite knowledge base. "
            "Supports .md/.txt/.csv/.json/.docx/.pptx/.xlsx/.pdf with dual-granularity heading chunking, "
            "safe rename reuse, vector backfill, and explicit skipped_details for encrypted/scanned files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to local file or directory."},
                "kb_name": {"type": "string", "default": "default", "description": "Knowledge base namespace."},
                "prune_missing": {"type": "boolean", "default": False, "description": "When importing a directory, remove previously indexed files under it that no longer exist on disk."},
                "build_fine": {"type": "boolean", "default": True, "description": "Build fine (~350-char) index alongside struct (~1000-char) index."},
                "force_reindex": {"type": "boolean", "default": False, "description": "Force re-extraction and re-chunking even if files appear unchanged."},
                "follow_symlinks": {"type": "boolean", "default": False, "description": "Follow symlinks within the source root (default false for safety)."},
                "exclude_patterns": {"type": "array", "items": {"type": "string"}, "default": [], "description": "Optional glob patterns to exclude directories/files (in addition to .localragignore and built-in sensitive dir guard)."},
                "include_extensions": {"type": ["array", "null"], "items": {"type": "string"}, "default": None, "description": "Optional whitelist of file extensions (e.g. ['.md', '.txt', '.pdf', '.docx'])."},
                "operation_id": {"type": ["string", "null"], "default": None, "description": "Optional idempotency key."},
                "watch": {"type": ["boolean", "null"], "default": None, "description": "Reserved for v0.1 live watching (ignored in Demo)."},
                "sync_budget_sec": {"type": ["number", "null"], "default": None, "description": "Reserved for v0.1 async budget (ignored in Demo)."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kb_status",
        "description": (
            "Inspect local knowledge base index readiness, vector coverage, active runtime backends, "
            "and hierarchical L2-MAP Bradley-Terry strategy tuning state."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kb_name": {"type": "string", "default": "default"},
                "include_arms": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kb_search",
        "description": (
            "Search the local document knowledge base using hybrid BM25 + vector recall. "
            "Use for local research reports, PDFs, Office docs, and policies (use native Grep/Read for source code). "
            "Supports auto exploration, single-arm fast search, and explicit blinded A/B comparison "
            "(evidence_card or dual_answer)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language question or keyword query."},
                "kb_name": {"type": "string", "default": "default"},
                "path_prefix": {"type": ["string", "null"], "default": None, "description": "Optional directory/path prefix filter."},
                "mode": {"type": "string", "enum": ["auto", "single", "compare"], "default": "auto"},
                "compare_style": {"type": "string", "enum": ["evidence_card", "dual_answer"], "default": "evidence_card"},
                "interactive": {"type": "boolean", "default": True, "description": "Set false during automated multi-step coding/testing to mute comparison cards."},
                "top_k": {"type": ["integer", "null"], "default": None},
                "session_id": {"type": "string", "default": "default"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kb_expand_context",
        "description": (
            "Expand neighboring chunks before/after a recalled chunk_id or blinded comparison ref_id "
            "with overlap deduplication."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunk_id": {"type": "string", "description": "Chunk UID or blinded REF-... ID from kb_search."},
                "before": {"type": "integer", "default": 1, "minimum": 0, "maximum": 5},
                "after": {"type": "integer", "default": 2, "minimum": 0, "maximum": 5},
                "kb_name": {"type": "string", "default": "default"},
                "session_id": {"type": "string", "default": "default"},
            },
            "required": ["chunk_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kb_feedback",
        "description": (
            "Submit explicit user preference feedback (A / B / tie / both_bad) for a blinded comparison_id "
            "to update hierarchical L2-MAP Bradley-Terry weights (supports revoting and idempotency), "
            "or reset learned weights (with automatic snapshot backup). ONLY call after explicit user choice."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["vote", "reset"], "default": "vote"},
                "comparison_id": {"type": ["string", "null"], "default": None},
                "preferred": {"type": ["string", "null"], "enum": ["A", "B", "tie", "both_bad", None], "default": None},
                "note": {"type": "string", "default": ""},
                "kb_name": {"type": "string", "default": "default"},
                "bucket_id": {"type": ["string", "null"], "default": None},
                "reason": {"type": "string", "default": ""},
                "operation_id": {"type": ["string", "null"], "default": None},
            },
            "additionalProperties": False,
        },
    },
]


def _read_exact(stream: BinaryIO, n: int) -> Optional[bytes]:
    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        buf = stream.read(remaining)
        if not buf:
            return None
        chunks.append(buf)
        remaining -= len(buf)
    return b"".join(chunks)


def read_mcp_frame(stream: BinaryIO) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Read one JSON-RPC message in either NDJSON or Content-Length framing.

    Returns (parsed_message_or_None_on_EOF, detected_mode_ndjson_or_content_length).
    """
    while True:
        first_line = stream.readline()
        if not first_line:
            return None, None
        stripped = first_line.strip()
        if not stripped:
            continue

        # NDJSON framing
        if stripped.startswith(b"{") or stripped.startswith(b"["):
            if len(stripped) > MAX_FRAME_BYTES:
                raise ValueError(f"JSON-RPC line exceeds {MAX_FRAME_BYTES} byte limit.")
            return json.loads(stripped.decode("utf-8")), "ndjson"

        # Content-Length framing (case-insensitive headers)
        headers: Dict[str, str] = {}
        line = first_line
        while line and line.strip():
            decoded = line.decode("ascii", errors="replace").strip()
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                headers[k.strip().lower()] = v.strip()
            line = stream.readline()
            if not line:
                return None, None

        cl_raw = headers.get("content-length")
        if not cl_raw or not cl_raw.isdigit():
            raise ValueError(f"Missing or invalid Content-Length header: {headers!r}")
        length = int(cl_raw)
        if length <= 0 or length > MAX_FRAME_BYTES:
            raise ValueError(f"Invalid Content-Length={length}; limit is {MAX_FRAME_BYTES} bytes.")
        payload = _read_exact(stream, length)
        if payload is None:
            return None, None
        return json.loads(payload.decode("utf-8")), "content_length"


def write_mcp_frame(stream: BinaryIO, message: Dict[str, Any], framing: str) -> None:
    encoded = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framing == "content_length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


class StdioMcpServer:
    """MCP JSON-RPC 2.0 stdio dispatcher wrapping LocalRagEngine."""

    def __init__(self, engine: LocalRagEngine) -> None:
        self.engine = engine

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        has_id = "id" in msg and msg["id"] is not None
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if not isinstance(method, str):
            if has_id:
                return self._error_resp(req_id, -32600, "Invalid Request: missing method.")
            return None

        # Notifications have no id -> never emit response
        if not has_id:
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or "")
            proto = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[1]
            return self._ok_resp(
                req_id,
                {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "local-rag-demo", "version": __version__},
                },
            )

        if method == "ping":
            return self._ok_resp(req_id, {})

        if method == "tools/list":
            return self._ok_resp(req_id, {"tools": TOOLS_SCHEMA})

        if method == "resources/list":
            return self._ok_resp(req_id, {"resources": []})

        if method == "prompts/list":
            return self._ok_resp(req_id, {"prompts": []})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if not isinstance(tool_name, str):
                return self._error_resp(req_id, -32602, "Invalid params: missing tool name.")
            try:
                result = self._dispatch_tool(tool_name, arguments)
                return self._ok_resp(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                )
            except LocalRagError as exc:
                safe_msg = redact_secrets(str(exc), self.engine.config.embed_api_key)
                err_payload = {"error": {"code": exc.code, "message": safe_msg}}
                return self._ok_resp(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                        "isError": True,
                    },
                )
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), self.engine.config.embed_api_key)
                err_payload = {"error": {"code": "INTERNAL_ERROR", "message": safe_msg}}
                return self._ok_resp(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                        "isError": True,
                    },
                )

        return self._error_resp(req_id, -32601, f"Method not found: {method}")

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "kb_add_source":
            return self.engine.add_source(
                path=str(args["path"]),
                kb_name=str(args.get("kb_name", "default")),
                prune_missing=bool(args.get("prune_missing", False)),
                build_fine=bool(args.get("build_fine", True)),
                force_reindex=bool(args.get("force_reindex", False)),
                follow_symlinks=bool(args.get("follow_symlinks", False)),
                exclude_patterns=args.get("exclude_patterns"),
                include_extensions=args.get("include_extensions"),
                operation_id=args.get("operation_id"),
                watch=args.get("watch"),
                sync_budget_sec=args.get("sync_budget_sec"),
            )
        if name == "kb_status":
            return self.engine.status(
                kb_name=str(args.get("kb_name", "default")),
                include_arms=bool(args.get("include_arms", True)),
            )
        if name == "kb_search":
            return self.engine.search(
                query=str(args["query"]),
                kb_name=str(args.get("kb_name", "default")),
                path_prefix=args.get("path_prefix"),
                mode=str(args.get("mode", "auto")),
                compare_style=str(args.get("compare_style", "evidence_card")),
                interactive=bool(args.get("interactive", True)),
                top_k=args.get("top_k"),
                session_id=str(args.get("session_id", "default")),
            )
        if name == "kb_expand_context":
            return self.engine.expand_context(
                chunk_id=str(args["chunk_id"]),
                before=int(args.get("before", 1)),
                after=int(args.get("after", 2)),
                kb_name=str(args.get("kb_name", "default")),
                session_id=str(args.get("session_id", "default")),
            )
        if name == "kb_feedback":
            return self.engine.feedback(
                action=str(args.get("action", "vote")),
                comparison_id=args.get("comparison_id"),
                preferred=args.get("preferred"),
                note=str(args.get("note", "")),
                kb_name=str(args.get("kb_name", "default")),
                bucket_id=args.get("bucket_id"),
                reason=str(args.get("reason", "")),
                operation_id=args.get("operation_id"),
            )
        raise LocalRagError(f"Unknown tool: {name!r}", "UNKNOWN_TOOL")

    @staticmethod
    def _ok_resp(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error_resp(req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_forever(
        self,
        in_stream: Optional[BinaryIO] = None,
        out_stream: Optional[BinaryIO] = None,
    ) -> None:
        inp = in_stream or sys.stdin.buffer
        out = out_stream or sys.stdout.buffer
        locked_framing: Optional[str] = None
        while True:
            try:
                msg, detected = read_mcp_frame(inp)
            except Exception as exc:
                sys.stderr.write(f"[local-rag-mcp] frame parse error: {exc}\n")
                sys.stderr.flush()
                err = self._error_resp(None, -32700, f"Parse error: {exc}")
                write_mcp_frame(out, err, locked_framing or "ndjson")
                continue
            if msg is None:
                break
            if locked_framing is None and detected is not None:
                locked_framing = detected
            if not isinstance(msg, dict):
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                write_mcp_frame(out, resp, locked_framing or "ndjson")


def run_stdio_server(config: LocalRagConfig) -> int:
    with LocalRagEngine(config) as engine:
        server = StdioMcpServer(engine)
        server.serve_forever()
    return 0
