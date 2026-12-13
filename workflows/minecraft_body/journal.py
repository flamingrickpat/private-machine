"""Read the append-only body journal of one specialist session.

The gateway writes a dispatch row before each body call and a result row
after it. A torn final line is an uncertain tail, not corruption.
"""
from __future__ import annotations

import json
from encodings.utf_8 import IncrementalDecoder
from pathlib import Path

from pydantic import JsonValue


def read_actor_journal(path: Path) -> list[dict[str, JsonValue]]:  # pm-lint: allow PM004 -- heterogeneous on-disk MCP messages
    """Read complete receipts. Retain a torn final append as an uncertain tail."""
    if not path.is_file():
        return []
    # A live append can end between bytes of a single UTF-8 character.
    # Keep its complete prefix for the torn-tail check. Invalid bytes still raise.
    decoder = IncrementalDecoder()
    lines = decoder.decode(path.read_bytes(), final=False).splitlines()
    rows: list[dict[str, JsonValue]] = []  # pm-lint: allow PM004 -- original JSONL wire rows
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                marker = json.loads(lines[index + 1])
                if marker != {"event": "torn_tail", "text": line}:
                    raise
            rows.append({"event": "torn_tail", "text": line})
    return rows

