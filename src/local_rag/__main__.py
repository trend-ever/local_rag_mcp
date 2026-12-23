"""Module entry point for `python3 -m local_rag`."""

from __future__ import annotations

import sys

from local_rag.cli import main

if __name__ == "__main__":
    sys.exit(main())
