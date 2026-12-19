"""Compare a spoken XYZ reading with the server's continuous feet and integer cell."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict


class Point(BaseModel):
    """An integer block cell in the named game dimension."""

    model_config = ConfigDict(extra="forbid")
    x: int
    y: int
    z: int


class WorldPosition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    x: float
    y: float
    z: float


_NUMBER = r"([+-]?\d+(?:\.\d+)?)"
_SEPARATOR = r"(?:\s*,\s*|\s+)"
_COORDINATES = re.compile(
    r"(?<![\w.])(?:x\s*[:=]?\s*)?" + _NUMBER + _SEPARATOR
    + r"(?:(?:y(?:-level)?|elevation)\s*[:=]?\s*)?" + _NUMBER + _SEPARATOR
    + r"(?:z\s*[:=]?\s*)?" + _NUMBER
    + r"(?!\w)", re.IGNORECASE)
_AXIS_VALUE = re.compile(r"\b(?:[xz]\s*[:=]\s*[+-]?\d|\d+(?:\.\d+)?\s+on\s+[xz]\b)", re.IGNORECASE)


def _numeric_text(text: str) -> str:
    """Keep the sign when a speaker writes e.g. 'minus 19.5' or formats a number."""
    plain = text.replace("−", "-").replace("**", "").replace("`", "")
    return re.sub(r"\b(?:negative|minus)[ -]+(?=\d)", "-", plain, flags=re.IGNORECASE)


def mentions_coordinates(text: str) -> bool:
    """Identify a numeric XYZ claim, including labeled or signed components."""
    numeric = _numeric_text(text)
    return _COORDINATES.search(numeric) is not None or _AXIS_VALUE.search(numeric) is not None


def _matches_reading(number: str, actual: float) -> bool:
    """Allow rounding to the precision the speaker actually gave."""
    decimals = len(number.partition(".")[2])
    return abs(float(number) - actual) <= 0.5 * 10 ** -decimals + 1e-9


def coordinates_in_answer(text: str, position: WorldPosition, cell: Point | None = None) -> bool:
    """Match the actual body cell or rounded feet. Negative cell coordinates floor."""
    for match in _COORDINATES.finditer(_numeric_text(text)):
        x, y, z = match.groups()
        if cell is not None and (float(x), float(y), float(z)) == (cell.x, cell.y, cell.z):
            return True
        if _matches_reading(x, position.x) and _matches_reading(y, position.y) and _matches_reading(z, position.z):
            return True
    return False
