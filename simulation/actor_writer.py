"""Editable writing guidance for the scenario actor and its frozen public evidence."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from pm.utils.yaml_util import safe_load


DEFAULT_ACTOR_RECIPE = Path(__file__).with_suffix(".yaml")


class ActorWriterRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    instruction: str = Field(min_length=1)
    history_turns: int = Field(ge=0, le=64, description="Maximum optional retrieved public history turns.")

    @classmethod
    def load(cls, path: Path) -> ActorWriterRecipe:
        return cls.model_validate(safe_load(path.read_text(encoding="utf-8-sig")))
