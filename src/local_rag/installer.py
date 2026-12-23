"""One-click idempotent installer/uninstaller for Codex, Claude Code, Kimi, WorkBuddy, Antigravity.

Always backs up existing config files (*.bak-YYYYMMDD-HHMMSS) before editing and performs
key-level merges so existing MCP servers are never overwritten.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from local_rag.errors import ValidationError

SUPPORTED_TARGETS = ("codex", "claude", "kimi", "workbuddy", "antigravity")

_TOML_START = "# >>> local-rag mcp >>>"
_TOML_END = "# <<< local-rag mcp <<<"
_SKILL_START = "<!-- >>> local-rag skill >>> -->"
_SKILL_END = "<!-- <<< local-rag skill <<< -->"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _best_python_executable() -> str:
    root = _repo_root()
    for candidate in (root / ".venv" / "bin" / "python3", root / ".venv" / "Scripts" / "python.exe"):
        if candidate.exists() and os.access(str(candidate), os.X_OK):
            return str(candidate)
    if sys.executable and Path(sys.executable).exists():
        return sys.executable
    return "/usr/bin/python3" if Path("/usr/bin/python3").exists() else "python3"


def _build_mcp_entry(data_dir: Path, embed_mode: Optional[str] = None) -> Dict[str, Any]:
    src_dir = str((_repo_root() / "src").resolve())
    env: Dict[str, str] = {
        "PYTHONPATH": src_dir,
        "LOCAL_RAG_HOME": str(data_dir.expanduser().resolve()),
    }
    if embed_mode:
        env["LOCAL_RAG_EMBED_MODE"] = embed_mode
    return {
        "command": _best_python_executable(),
        "args": ["-m", "local_rag", "serve-mcp"],
        "env": env,
    }


def _backup_if_exists(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    bak = path.with_name(f"{path.name}.bak-{stamp}")
    shutil.copy2(path, bak)
    return bak


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    orig_mode = (os.stat(str(path)).st_mode & 0o777) if path.exists() else 0o600
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    if os.name == "posix":
        try:
            os.chmod(str(tmp), orig_mode)
        except OSError:
            pass
    os.replace(str(tmp), str(path))


def _resolve_target_config(target: str, project_dir: Optional[str] = None) -> Path:
    home = Path.home()
    if target == "codex":
        return home / ".codex" / "config.toml"
    if target == "antigravity":
        return home / ".gemini" / "config" / "mcp_config.json"
    if target == "claude":
        if project_dir:
            return Path(project_dir).expanduser().resolve() / ".mcp.json"
        return home / ".claude.json"
    if target == "kimi":
        return home / ".kimi" / "mcp.json"
    if target == "workbuddy":
        return home / ".workbuddy" / "mcp.json"
    raise ValidationError(f"Unsupported install target {target!r}; expected one of {SUPPORTED_TARGETS}.")


def _install_json_mcp(cfg_path: Path, entry: Dict[str, Any]) -> Dict[str, Any]:
    bak = _backup_if_exists(cfg_path)
    if cfg_path.exists():
        raw = cfg_path.read_text(encoding="utf-8").strip()
        data = json.loads(raw) if raw else {}
        if not isinstance(data, dict):
            raise ValidationError(f"Config file root must be a JSON object: {cfg_path}")
    else:
        data = {}
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValidationError(f"`mcpServers` in {cfg_path} is not a JSON object.")
    servers["local-rag"] = entry
    _atomic_write_text(cfg_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return {
        "config_path": str(cfg_path),
        "backup_path": str(bak) if bak else None,
        "registered_servers": list(servers.keys()),
    }


def _uninstall_json_mcp(cfg_path: Path) -> Dict[str, Any]:
    if not cfg_path.exists():
        return {"config_path": str(cfg_path), "removed": False, "backup_path": None}
    raw = cfg_path.read_text(encoding="utf-8").strip()
    data = json.loads(raw) if raw else {}
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict) or "local-rag" not in servers:
        return {"config_path": str(cfg_path), "removed": False, "backup_path": None}
    bak = _backup_if_exists(cfg_path)
    del servers["local-rag"]
    _atomic_write_text(cfg_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return {
        "config_path": str(cfg_path),
        "removed": True,
        "backup_path": str(bak) if bak else None,
        "remaining_servers": list(servers.keys()),
    }


def _render_codex_toml_block(entry: Dict[str, Any]) -> str:
    args_toml = ", ".join(json.dumps(a) for a in entry["args"])
    env_lines = "\n".join(f"{k} = {json.dumps(v)}" for k, v in entry["env"].items())
    return (
        f"{_TOML_START}\n"
        f"[mcp_servers.local-rag]\n"
        f"command = {json.dumps(entry['command'])}\n"
        f"args = [{args_toml}]\n\n"
        f"[mcp_servers.local-rag.env]\n"
        f"{env_lines}\n"
        f"{_TOML_END}\n"
    )


def _strip_marked_block(text: str, start_marker: str, end_marker: str) -> str:
    pat = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker) + r"\n?",
        re.DOTALL,
    )
    return pat.sub("", text)


def _install_codex_toml(cfg_path: Path, entry: Dict[str, Any]) -> Dict[str, Any]:
    bak = _backup_if_exists(cfg_path)
    existing = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
    cleaned = _strip_marked_block(existing, _TOML_START, _TOML_END).rstrip()
    block = _render_codex_toml_block(entry)
    new_text = (cleaned + "\n\n" + block) if cleaned else block
    _atomic_write_text(cfg_path, new_text)
    return {
        "config_path": str(cfg_path),
        "backup_path": str(bak) if bak else None,
    }


def _uninstall_codex_toml(cfg_path: Path) -> Dict[str, Any]:
    if not cfg_path.exists():
        return {"config_path": str(cfg_path), "removed": False, "backup_path": None}
    existing = cfg_path.read_text(encoding="utf-8")
    if _TOML_START not in existing:
        return {"config_path": str(cfg_path), "removed": False, "backup_path": None}
    bak = _backup_if_exists(cfg_path)
    cleaned = _strip_marked_block(existing, _TOML_START, _TOML_END).rstrip() + "\n"
    _atomic_write_text(cfg_path, cleaned)
    return {
        "config_path": str(cfg_path),
        "removed": True,
        "backup_path": str(bak) if bak else None,
    }


def _install_skill_file(target: str, project_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    skill_src = _repo_root() / "skill" / "local-rag-skill.md"
    if not skill_src.exists():
        return None
    base = Path(project_dir).expanduser().resolve() if project_dir else Path.home()
    if target == "codex":
        dest = (base / "AGENTS.md") if project_dir else (Path.home() / ".codex" / "AGENTS.md")
    elif target == "claude":
        dest = (base / "CLAUDE.md") if project_dir else (Path.home() / ".claude" / "CLAUDE.md")
    else:
        return None
    bak = _backup_if_exists(dest)
    existing = dest.read_text(encoding="utf-8") if dest.exists() else ""
    cleaned = _strip_marked_block(existing, _SKILL_START, _SKILL_END).rstrip()
    skill_body = skill_src.read_text(encoding="utf-8").strip()
    block = f"{_SKILL_START}\n{skill_body}\n{_SKILL_END}\n"
    new_text = (cleaned + "\n\n" + block) if cleaned else block
    _atomic_write_text(dest, new_text)
    return {"skill_path": str(dest), "backup_path": str(bak) if bak else None}


def install_mcp_target(
    target: str,
    data_dir: Path,
    embed_mode: Optional[str] = None,
    project_dir: Optional[str] = None,
    with_skill: bool = False,
    config_path_override: Optional[str] = None,
) -> Dict[str, Any]:
    t = (target or "").strip().lower()
    if t not in SUPPORTED_TARGETS:
        raise ValidationError(f"Unsupported target {target!r}; expected one of {SUPPORTED_TARGETS}.")
    cfg_path = (
        Path(config_path_override).expanduser().resolve()
        if config_path_override
        else _resolve_target_config(t, project_dir=project_dir)
    )
    entry = _build_mcp_entry(data_dir=data_dir, embed_mode=embed_mode)
    if t == "codex":
        res = _install_codex_toml(cfg_path, entry)
    else:
        res = _install_json_mcp(cfg_path, entry)
    skill_res = _install_skill_file(t, project_dir) if with_skill else None
    return {
        "action": "install",
        "target": t,
        "status": "installed",
        "python_executable": entry["command"],
        "mcp_entry": entry,
        **res,
        "skill": skill_res,
    }


def uninstall_mcp_target(
    target: str,
    project_dir: Optional[str] = None,
    config_path_override: Optional[str] = None,
) -> Dict[str, Any]:
    t = (target or "").strip().lower()
    if t not in SUPPORTED_TARGETS:
        raise ValidationError(f"Unsupported target {target!r}; expected one of {SUPPORTED_TARGETS}.")
    cfg_path = (
        Path(config_path_override).expanduser().resolve()
        if config_path_override
        else _resolve_target_config(t, project_dir=project_dir)
    )
    if t == "codex":
        res = _uninstall_codex_toml(cfg_path)
    else:
        res = _uninstall_json_mcp(cfg_path)
    return {
        "action": "uninstall",
        "target": t,
        **res,
    }
