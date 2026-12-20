"""Rewrite only the prose of accepted judgments. IDs keep each draft paired with its own knoxel."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime, PassOutputs, RenderedInput


class Note(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int
    text: str = Field(pattern=r"\S")


class Notes(BaseModel):
    items: list[Note]

    @model_validator(mode="after")
    def check_alignment(self, info: ValidationInfo) -> Self:
        if info.context is None:
            return self
        if not isinstance(info.context, Notes):
            raise TypeError("Note extraction requires the original numbered drafts.")
        expected = [item.id for item in info.context.items]
        if [item.id for item in self.items] != expected:
            raise ValueError(f"Return one item per original, with ids in this order: {expected}.")
        return self


class NotePass(PassOutputs):
    compact: Notes


def compact_notes(runtime: CompilerRuntime, request: RenderedInput, recipe: ResolvedSpec,
                  texts: list[str], ghost_id: str) -> list[str]:
    """Continue the selected prompt with its accepted text fields. Leave control fields out of the rewrite."""
    if not texts:
        return []
    drafts = Notes(items=[Note(id=index, text=text) for index, text in enumerate(texts, start=1)])
    answer = Turn(Role.Assistant, drafts.model_dump_json())  # pm-lint: allow PM007 -- numbered draft fields on the wire
    accepted = request.model_copy(update={"turns": (*request.turns, answer)})  # pm-lint: allow PM005 -- frozen prompt
    settings = GenerationSettings(temperature=0.2, enable_thinking=False, max_tokens=512 + 192 * len(texts))
    result = runtime.complete_rendered(accepted, recipe, NotePass, drafts, settings, ghost_id=ghost_id)
    return [note.text.strip() for note in result.compact.items]
