"""Consume move inhibition up to the accepted decision, before route selection.

Use only the original decision wire when the exact proposal, invocation and
workflow options agree. A private director note can request one replacement.
That replacement goes through the same candidate review recipe a second time.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from pydantic import TypeAdapter, ValidationError

from pm.constants import Sampler
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.turns import Role, Text, Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_encoding import OpenAIRequest, normalize_turns
from pm.llm.structured import JsonOutputError, complete_json, parse_response
from simulation.studies.contracts import Product, Trial
from simulation.studies.evaluation.cognition_state import CycleAnchor, MissingBoundary
from simulation.studies.evaluation.contracts import Observation, digest, save
from simulation.studies.evaluation.review import session
from workflows.main_cognition.phases.decide import DecisionSelection, available_workflows
from workflows.main_cognition.phases.move_review import MoveCase, ReviewedMove, assess_move
from workflows.main_cognition.schemas import DecisionAnswer, DecisionCheck, DecisionInhibition, InhibitionVerdict


@dataclass(frozen=True, slots=True)
class DecisionPrompt:
    turns: list[Turn]
    check: DecisionCheck


def original_decision(database: Path, key: str, move: MoveCase) -> DecisionPrompt:
    """Only an unambiguous original call can justify sending a private decision context again."""
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            """
            SELECT c.agent,c.invocation,c.process_id,c.thread_id,c.rowid
            FROM compiler_attempts a JOIN model_call_instances c ON c.compiler_attempt=a.attempt_id
            WHERE a.build_id=? AND json_extract(a.receipt,'$.parent_attempt') IS NULL""",
            (key,),
        ).fetchall()
        if len(rows) != 1:
            raise MissingBoundary("No unique original decision-review call.")
        caller, invocation, process, thread, first = rows[0]
        if caller != "main_cog":
            raise MissingBoundary("The original interaction workflow options are unavailable for a rewrite.")
        row = db.execute(
            """
            SELECT p.request, CASE WHEN c.status='completed' AND json_valid(c.response)
                                  THEN json_extract(c.response,'$.choices[0].message.content') END
            FROM model_call_instances c JOIN prompts p ON p.hash=c.request_hash
            WHERE c.agent=? AND c.invocation=? AND c.process_id=? AND c.thread_id=? AND c.rowid<?
            ORDER BY c.rowid DESC LIMIT 1""",
            (caller, invocation, process, thread, first),
        ).fetchone()
        if row is None or not row[1]:
            raise MissingBoundary("The preceding decision wire is unavailable.")
    request = TypeAdapter(OpenAIRequest).validate_json(row[0])
    turns = normalize_turns(request["messages"])
    if (
        not turns
        or turns[-1].role != Role.User
        or not any(
            isinstance(part, Text) and "act as the choice mechanism" in part.text
            for part in turns[-1].content.parts
        )
    ):
        raise MissingBoundary("The preceding decision was a repair or a reconsideration.")
    check = move.proposal_check
    if check is None:
        work = CycleAnchor.read(database, invocation).work
        check = DecisionCheck(workflow_names=[item.name for item in available_workflows(work)])
    try:
        proposal = parse_response(row[1], DecisionAnswer, validation_context=check,
                                  require_valid_json=move.proposal_check is not None)
    except (ValidationError, JsonOutputError) as error:
        raise MissingBoundary("The original proposal no longer passes its decision contract.") from error
    if proposal != move.proposal:
        raise MissingBoundary("The decision immediately before the review differs from the frozen proposal.")
    return DecisionPrompt(turns, check)


def selection(trial: Trial, product: Product, journal: Path, judgment: DecisionInhibition) -> Observation:
    store = TraceStore(journal.resolve(), read_only=True)
    move = MoveCase.model_validate_json(store.read_input(product.build_id))
    notes = [f"First review {judgment.verdict.value}. {judgment.reason}"]
    endpoint = "Decision after inhibition"
    limitation = "No routing, publication or delivery. Ordinary interaction can still request reconsideration."
    if judgment.verdict != InhibitionVerdict.REVISE:
        accepted = DecisionSelection(move.proposal, judgment).accepted
        notes.append(f"Selected move: {accepted.selected_action}." if accepted.variants else "Withheld the move.")
        return Observation(endpoint=endpoint, measured=True, evidence="\n".join(notes), limitation=limitation)
    prompt = original_decision(trial.source.database, trial.case.key, move)
    notes.append(f"Private direction {judgment.director_note}")
    retry = [*prompt.turns, Turn(Role.User, "Director's note: " + judgment.director_note)]
    trial.output.mkdir(parents=True, exist_ok=True)
    key = digest(product.build_id + judgment.director_note + str(trial.seed))[:20]
    path = trial.output / f"decision-{key}.json"
    try:
        if path.is_file():
            revised = DecisionAnswer.model_validate_json(path.read_bytes(), context=prompt.check)
        else:
            writer = session(trial.config, trial.stop, trial.budget, trial.output / "rewrite.db")
            revised = complete_json(
                writer,
                retry,
                DecisionAnswer,
                validation_context=prompt.check,
                require_valid_json=move.proposal_check is not None,
                cancel=trial.stop,
                settings=GenerationSettings(
                    temperature=Sampler.TempInstruct,
                    enable_thinking=False,
                    study_seed=trial.seed,
                    fresh_sample=True,
                ),
            )
            save(path, revised)
    except AnswerAttemptsExhausted:
        notes.append("No usable replacement. The host withholds the move.")
    else:
        if not revised.variants:
            notes.append("The replacement chose quiet.")
        else:
            notes.append(f"Replacement move: {revised.selected_action}.")
            path = trial.output / f"recheck-{key}.json"
            if path.is_file():
                second = ReviewedMove.model_validate_json(path.read_bytes())
            else:
                # The group's sources are unchanged across the synchronous rewrite.
                new_case = move.model_copy()
                new_case.proposal = revised
                new_case.invocation = key
                spec = store.load(product.build_id).plan.spec
                second = assess_move(
                    trial.runtime(),
                    new_case,
                    spec,
                    seed=(trial.seed + 1) % 2**31,
                    use_study_limits=trial.config.optimizer is not None,
                )
                save(path, second)
            decision = second.judgment
            notes.append(f"Second review {decision.verdict.value}. {decision.reason}")
            if second.answer is None:
                notes.append("The second reviewer exhausted its attempts. Permission was the host fallback.")
            if decision.verdict == InhibitionVerdict.REVISE:
                decision = DecisionInhibition(verdict=InhibitionVerdict.SILENCE, reason=decision.reason)
            accepted = DecisionSelection(revised, decision).accepted
            notes.append(f"Selected move: {accepted.selected_action}." if accepted.variants else "Withheld the move.")
    return Observation(endpoint=endpoint, measured=True, evidence="\n".join(notes), limitation=limitation)
