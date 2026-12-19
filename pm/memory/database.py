"""Connections for synchronous memory work on the shared ghost database.

See ./store.py for the lifecycle of the memory those connections publish.

Memory, vector lookups and compiler traces use one SQLite file. Even loading
the vector extension reserves the writer. Allow the same lock wait as the
compiler before SQLite reports a busy database. SQLite waits on the statement
itself, so a commit never has to replay a message, model call or world action.

The asynchronous model and image writers keep their own cancellable busy
handling and zero-timeout connections. Each caller owns its transaction and
closes its own connection.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3


def open_ghost_database(database: Path | str, *, uri: bool = False) -> sqlite3.Connection:
    """Open one caller-owned connection, preserving file, shared-memory and read-only URIs."""
    return sqlite3.connect(database, uri=uri, timeout=30.0)
