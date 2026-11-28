"""Stable identity of a model request across random sampling seeds and rendered clocks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from pydantic import JsonValue

_ISO_TIME = r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?"
_STORY_TIME = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), \d{2} [A-Za-z]+ \d{4}, \d{2}:\d{2}"
_RECORD_TIME = re.compile(rf"(?m)^(?P<prefix>(?:\[id \d+\] )?)\({_ISO_TIME}\) ")
_SCENE_TIME = re.compile(rf"(?m)^(?P<prefix>(?:\[\d+\] )?){_STORY_TIME} ")
_RANGE_TIME = re.compile(rf"(?m)^From {_STORY_TIME} to {_STORY_TIME}:$")
_TIME_FIELDS = {"timestamp", "timestamp_world_begin", "timestamp_world_end", "executed_at",
                "started_at", "finished_at", "imported_at", "cycle_time", "recorded_at"}
_CONTEXT_FIELDS = {"evidence", "stimuli", "records", "candidates", "public_context", "table_fields"}


def cache_root() -> Path:
    """Return the default shared cache directory."""
    return Path.home() / ".pm/private-machine/cache"


def normalize_timestamps(text: str) -> str:
    """Remove rendered record times, but retain times inside quoted speech.

    Structured context can follow a legend line. Its timestamp fields and
    table columns are metadata. Text and content fields remain verbatim.
    """
    text = _RECORD_TIME.sub(r"\g<prefix>(<timestamp>) ", text)
    text = _SCENE_TIME.sub(r"\g<prefix><timestamp> ", text)
    text = _RANGE_TIME.sub("From <timestamp> to <timestamp>:", text)

    def normalize(value: object) -> object:
        if isinstance(value, dict):
            columns = value.get("table_fields", [])
            result = {key: ("<timestamp>" if key in _TIME_FIELDS and isinstance(item, str)
                            and re.fullmatch(_ISO_TIME, item) else normalize(item))
                      for key, item in value.items()}
            if columns and "table_rows" in value:
                result["table_rows"] = [["<timestamp>" if column in _TIME_FIELDS and isinstance(item, str)
                                         and re.fullmatch(_ISO_TIME, item) else item
                                         for column, item in zip(columns, row, strict=True)]
                                        for row in value["table_rows"]]
            return result
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value

    # Only parse a complete JSON suffix. Ordinary conversation stays text.
    for match in re.finditer(r"(?m)^\{", text):
        try:
            value = json.loads(text[match.start():])
        except ValueError:
            continue
        if not isinstance(value, dict) or not (_CONTEXT_FIELDS & value.keys()):
            return text
        return text[:match.start()] + json.dumps(normalize(value), ensure_ascii=False, separators=(",", ":"))
    return text


def completion_hash(endpoint: str, payload: dict[str, JsonValue]) -> str:
    """Identify a request independently of random seed and rendered timestamps."""
    normalized = {key: value for key, value in payload.items() if key != "seed"}
    normalized["messages"] = []
    for message in payload.get("messages", []):
        content = message.get("content")
        if message.get("role") != "assistant":
            if isinstance(content, str):
                content = normalize_timestamps(content)
            elif isinstance(content, list):
                content = [{**part, "text": normalize_timestamps(part["text"])}
                           if part.get("type") == "text" else part for part in content]
        normalized["messages"].append({**message, "content": content})
    return hashlib.sha256(json.dumps({"endpoint": endpoint, "payload": normalized},
        sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
