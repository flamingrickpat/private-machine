"""Store inline image bytes once and resolve their references when inspecting requests."""
from __future__ import annotations

import base64
from hashlib import sha256
import sqlite3

from pydantic import JsonValue


def store_prompt_images(db: sqlite3.Connection, value: JsonValue) -> JsonValue:
    if isinstance(value, list):
        return [store_prompt_images(db, item) for item in value]
    if isinstance(value, dict):
        return {key: store_prompt_images(db, item) for key, item in value.items()}
    if isinstance(value, str) and value.startswith("data:image/") and ";base64," in value:
        mime, encoded = value[5:].split(";base64,", 1)
        content = base64.b64decode(encoded, validate=True)
        media_id = "img-" + sha256(content).hexdigest()[:16]
        db.execute("insert or ignore into media values (?,?)", (media_id, content))
        return {"pm_image_id": media_id, "media_type": mime}
    return value


def restore_prompt_images(db: sqlite3.Connection, value: JsonValue) -> JsonValue:
    if isinstance(value, list):
        return [restore_prompt_images(db, item) for item in value]
    if isinstance(value, dict):
        if set(value) == {"pm_image_id", "media_type"}:
            content, = db.execute("select content from media where id=?", (value["pm_image_id"],)).fetchone()
            return f"data:{value['media_type']};base64,{base64.b64encode(content).decode('ascii')}"
        return {key: restore_prompt_images(db, item) for key, item in value.items()}
    return value
