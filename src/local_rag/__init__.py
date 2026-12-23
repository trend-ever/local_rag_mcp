"""local-rag-demo: Zero-container local RAG MCP plugin with preference self-tuning."""

from __future__ import annotations

import warnings

# Keep CLI/MCP stderr clean on macOS system Python 3.9 (LibreSSL 2.8.3 + urllib3 v2)
warnings.filterwarnings("ignore", message=r".*OpenSSL 1\.1\.1.*")

__version__ = "0.0.1-alpha"
__all__ = ["__version__"]
