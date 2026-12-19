"""Local assets shared by the standalone debugger and its simulation mount."""

from pathlib import Path

STATIC_ROOT = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8"}
