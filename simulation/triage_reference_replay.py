"""Replay one independent input-importance judgment from an inspector study's frozen review-input event."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from pydantic import BaseModel, TypeAdapter

from pm.context_render.budget import TokenEstimator
from pm.context_render.turns import Role, Turn
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.llm.structured import complete_json
from simulation.ghost_trials import REVIEW_GENERATION, ReviewDecision, ReviewPrompt, TriageReferenceRecipe


class ReferenceMatch(BaseModel):
    category: bool
    body_operation: bool
    workflow: bool


def frozen_reference(ghost: Path, event_id: int) -> ReviewPrompt:
    with closing(sqlite3.connect(ghost.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT b.body FROM compiler_study_events e JOIN compiler_blobs b ON e.detail=b.digest
            WHERE e.id=? AND json_extract(e.event,'$.kind')='review input'""", (event_id,)).fetchone()
    if row is None:
        raise ValueError(f"No blinded review input exists for study event {event_id}.")
    return ReviewPrompt.model_validate_json(row[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ghost", required=True, type=Path)
    parser.add_argument("--event", required=True, type=int, help="Study event ID whose kind is review input")
    parser.add_argument("--input-id", required=True, type=int)
    parser.add_argument("--recipe", type=Path, help="Omit to replay the original captured system instruction")
    parser.add_argument("--expected", type=Path, help="Independent ReviewDecision for category and control checks")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    prompt = frozen_reference(args.ghost, args.event)
    messages = list(prompt.messages_for(args.input_id))
    if args.recipe is not None:
        recipe = TriageReferenceRecipe.load(args.recipe)
        if messages[0].role != Role.System:
            raise ValueError("A reference prompt must open with its own system instruction.")
        messages[0] = Turn(Role.System, recipe.system_prompt())
    expected = ReviewDecision.model_validate_json(args.expected.read_bytes(), context=prompt.options) if args.expected else None
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frozen.json").write_text(prompt.model_dump_json(indent=2), encoding="utf-8")
    (args.output / "messages.json").write_bytes(TypeAdapter(list[Turn]).dump_json(messages, indent=2))
    if args.preview:
        return
    config = load_config(args.config)
    connection = resolve_connection(config)
    if connection.model != prompt.model or (prompt.endpoint is not None and connection.base_url != prompt.endpoint):
        raise ValueError(f"Replay requires captured model {prompt.model} and endpoint {prompt.endpoint}.")
    model = LazyStageModel(connection, ModelActivation(args.output / "calls.sqlite"))
    session = ModelSession(model)
    settings = session.renderer_settings_for(REVIEW_GENERATION)
    size = TokenEstimator(estimate_factor=settings.estimate_factor).estimate(messages)
    if size > min(prompt.input_ceiling, settings.input_ceiling):
        raise ValueError(f"The complete frozen reference needs {size} input tokens.")
    answer = complete_json(session, messages, ReviewDecision, validation_context=prompt.options, settings=REVIEW_GENERATION)
    (args.output / "answer.json").write_text(answer.model_dump_json(indent=2), encoding="utf-8")
    if expected is not None:
        score = ReferenceMatch(category=answer.category == expected.category, body_operation=answer.body_operation == expected.body_operation,
            workflow=answer.workflow_name == expected.workflow_name)
        (args.output / "score.json").write_text(score.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
