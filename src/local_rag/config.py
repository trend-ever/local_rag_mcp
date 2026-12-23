"""Runtime configuration resolved from environment variables and explicit overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_KB_NAME = "default"
DEFAULT_STRUCT_MAX_CHARS = 1000
DEFAULT_STRUCT_OVERLAP = 160
DEFAULT_FINE_MAX_CHARS = 350
DEFAULT_FINE_OVERLAP = 70
DEFAULT_COOLDOWN_SECONDS = 600.0
DEFAULT_COOLDOWN_SEARCHES = 5
DEFAULT_HASH_DIM = 256
DEFAULT_LOCAL_ONNX_MODEL = "BAAI/bge-small-zh-v1.5"


def _local_onnx_available() -> bool:
    try:
        import fastembed  # type: ignore  # noqa: F401
        return True
    except ImportError:
        pass
    try:
        import onnxruntime  # type: ignore  # noqa: F401
        import tokenizers  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass(frozen=True)
class LocalRagConfig:
    data_dir: Path
    db_path: Path
    embed_mode: str  # "api" | "local_onnx" | "bm25_only" | "local_hash_demo"
    embed_api_key: Optional[str] = None
    embed_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embed_model: str = "text-embedding-v3"
    local_onnx_model: str = DEFAULT_LOCAL_ONNX_MODEL
    embed_dim: Optional[int] = None
    embed_timeout_sec: float = 30.0
    embed_batch_size: int = 16
    models_dir: Optional[Path] = None
    ocr_plugin: Optional[str] = None
    silent_mode: bool = False
    struct_max_chars: int = DEFAULT_STRUCT_MAX_CHARS
    struct_overlap: int = DEFAULT_STRUCT_OVERLAP
    fine_max_chars: int = DEFAULT_FINE_MAX_CHARS
    fine_overlap: int = DEFAULT_FINE_OVERLAP
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    cooldown_searches: int = DEFAULT_COOLDOWN_SEARCHES

    @classmethod
    def from_env(
        cls,
        db_path: Optional[str] = None,
        data_dir: Optional[str] = None,
        embed_mode: Optional[str] = None,
    ) -> "LocalRagConfig":
        home_raw = data_dir or os.environ.get("LOCAL_RAG_HOME") or str(Path.home() / ".local-rag")
        base_home_dir = Path(home_raw).expanduser().resolve()
        resolved_dir = base_home_dir
        resolved_db = (
            Path(db_path).expanduser().resolve()
            if db_path
            else Path(os.environ.get("LOCAL_RAG_DB", str(resolved_dir / "meta.db"))).expanduser().resolve()
        )
        if db_path:
            resolved_dir = resolved_db.parent
        models_raw = os.environ.get("LOCAL_RAG_MODELS_DIR")
        resolved_models_dir = (
            Path(models_raw).expanduser().resolve()
            if models_raw
            else (base_home_dir / "models")
        )

        api_key = (
            os.environ.get("LOCAL_RAG_EMBED_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or None
        )
        if os.environ.get("LOCAL_RAG_EMBED_BASE_URL"):
            base_url = os.environ["LOCAL_RAG_EMBED_BASE_URL"]
        elif os.environ.get("DASHSCOPE_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        elif os.environ.get("OPENAI_API_KEY") and not os.environ.get("DASHSCOPE_API_KEY"):
            base_url = "https://api.openai.com/v1"
        else:
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

        if os.environ.get("LOCAL_RAG_EMBED_MODEL"):
            model = os.environ["LOCAL_RAG_EMBED_MODEL"]
        elif "openai.com" in base_url:
            model = "text-embedding-3-small"
        else:
            model = "text-embedding-v3"

        dim_raw = os.environ.get("LOCAL_RAG_EMBED_DIM")
        embed_dim = int(dim_raw) if dim_raw and dim_raw.strip().isdigit() else None

        local_model = (os.environ.get("LOCAL_RAG_ONNX_MODEL") or DEFAULT_LOCAL_ONNX_MODEL).strip()
        ocr_plugin = (os.environ.get("LOCAL_RAG_OCR_PLUGIN") or "").strip().lower() or None

        mode_raw = (embed_mode or os.environ.get("LOCAL_RAG_EMBED_MODE") or "").strip().lower()
        if not mode_raw:
            if api_key:
                resolved_mode = "api"
            elif _local_onnx_available():
                resolved_mode = "local_onnx"
            else:
                resolved_mode = "bm25_only"
        elif mode_raw in ("api", "local_onnx", "bm25_only", "local_hash_demo"):
            resolved_mode = mode_raw
        else:
            resolved_mode = "bm25_only"

        silent = os.environ.get("LOCAL_RAG_SILENT", "").strip().lower() in ("1", "true", "yes")
        timeout = float(os.environ.get("LOCAL_RAG_EMBED_TIMEOUT", "30"))
        batch_size = max(1, int(os.environ.get("LOCAL_RAG_EMBED_BATCH_SIZE", "16")))

        return cls(
            data_dir=resolved_dir,
            db_path=resolved_db,
            embed_mode=resolved_mode,
            embed_api_key=api_key,
            embed_base_url=base_url.rstrip("/"),
            embed_model=model,
            local_onnx_model=local_model,
            embed_dim=embed_dim,
            embed_timeout_sec=timeout,
            embed_batch_size=batch_size,
            models_dir=resolved_models_dir,
            ocr_plugin=ocr_plugin,
            silent_mode=silent,
        )
