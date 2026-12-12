"""Typed boundaries between generation, measurement, anonymous reviewers and the host."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from simulation.studies.contracts import Product


class Record(BaseModel):
    """Never put proposal identity or host-only expectations on a blind packet."""

    model_config = ConfigDict(extra="forbid", frozen=True, ser_json_bytes="base64", val_json_bytes="base64")


class Generated(Record):
    product: Product
    raw: str
    journal: Path
    seconds: float


class Observation(Record):
    endpoint: str
    evidence: str
    measured: bool
    limitation: str = ""

    @classmethod
    def missing(cls, endpoint: str, reason: str) -> Observation:
        return cls(endpoint=endpoint, evidence="", measured=False, limitation=reason)


class Cite(Record):
    source: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class Fact(Record):
    claim: str
    support: Cite


class Investigation(Record):
    established: list[Fact]
    uncertainties: list[str]
    upstream: list[str]
    responsibility: str
    useful: list[str] = Field(min_length=1)


class Mutation(Record):
    """Private key. Never embedded in the anonymous product."""

    aspect: Literal["grounding", "decision", "consequence"]
    original: str = Field(min_length=1)
    replacement: str = Field(min_length=1)
    defect: str = Field(min_length=1)


class Confirmation(Record):
    changed: Literal["harmful", "equivalent", "uncertain"]
    reason: str = Field(min_length=1)
    evidence: Cite


class Control(Record):
    endpoint: Literal["decision", "consequence"] = "decision"
    kind: Literal["harmful", "equivalent"]
    aspect: str
    verified: bool
    reason: str
    missed: bool = False
    false_alarm: bool = False
    unresolved: bool = False


def digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def save(path: Path, value: BaseModel) -> None:
    """Atomic replacement leaves incomplete trials resumable after a stop."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix("." + uuid4().hex + ".tmp")
    temp.write_text(value.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- serialize a typed receipt to disk
    temp.replace(path)
