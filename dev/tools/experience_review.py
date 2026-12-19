"""Export blinded public-reply evidence and compare an independent review with the live judge.

The packets contain the original rubric and evidence from the reviewer's request.
The owner keeps the shuffled answer key beside the result and gives reviewers only the
packets. Import checks every case and aspect before applying the measured costs and gates.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from random import SystemRandom
import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.turns import Role
from pm.host.durable_files import atomic_json
from simulation.experience_scoring import Judgment, OutcomeCase, OUTCOME_TASK
from simulation.experience_study import ExperienceResult, StudyIdentity, rank_outcomes


class ReviewMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ReviewRequest(BaseModel):
    messages: list[ReviewMessage]


class AnswerKey(BaseModel):
    result_sha256: str
    recipes_by_case: dict[int, list[str]]  # pm-lint: allow PM004 -- shuffled versions keyed by recorded case number


class RatedReply(Judgment):
    model_config = ConfigDict(extra="forbid")
    letter: str


class RatedCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case: int
    replies: list[RatedReply]


class BlindPacket(BaseModel):
    rubric: str
    context: str
    outcome: str


def compiled_packet(database: Path, build_id: str) -> BlindPacket:
    """Recover the public text actually displayed; keep all build, rubric weight and candidate IDs private."""
    store = TraceStore(database, read_only=True)
    capture = store.load(build_id)
    if capture.plan.contract.prompt_id != OUTCOME_TASK.prompt_id:
        raise ValueError(f"{build_id} is not a public-outcome review.")
    case = OutcomeCase.model_validate_json(store.read_input(build_id))
    rendered = capture.built.rendered
    scene: list[str] = []
    outcome: list[str] = []
    for span in capture.built.spans:
        if span.source not in ("scene", "outcome") or span.source not in span.keys:
            continue
        text = rendered.turns[span.message].content.text[span.start:span.end]
        if span.source == "scene":
            scene.append(text)
        else:
            outcome.append(text.removeprefix("Public outcome\n"))
    if not scene or not outcome:
        raise ValueError(f"{build_id} has no displayed scene or outcome.")
    instructions = [turn.content.text for turn in rendered.turns if turn.role is Role.System]
    instructions.extend(f"{aspect.id}: {aspect.rubric}" for aspect in case.aspects)
    instructions.append("Give a final rating from 0 to 4 and its reason for each aspect.")
    return BlindPacket(rubric="\n\n".join(instructions), context="\n".join(scene), outcome="\n".join(outcome))


def archived_packet(db: sqlite3.Connection, invocation: str) -> BlindPacket:
    """Read the two-turn wire retained by studies predating compiled outcome judgments."""
    row = db.execute("""SELECT p.request FROM model_call_instances c JOIN prompts p ON p.hash=c.request_hash
        WHERE c.agent='input_triage.optimizer.experience_review' AND c.invocation=?
        AND c.status='completed' ORDER BY c.rowid LIMIT 1""", (invocation,)).fetchone()
    if row is None:
        raise ValueError(f"No recorded reviewer request for {invocation}.")
    request = ReviewRequest.model_validate_json(row[0])
    system, evidence = request.messages[:2]
    if system.role != "system" or evidence.role != "user":
        raise ValueError(f"Unexpected reviewer message order in {invocation}.")
    context, boundary, outcome = evidence.content.rpartition("\n\nPublic outcome\n")
    if not boundary:
        raise ValueError(f"Missing public outcome in {invocation}.")
    return BlindPacket(rubric=system.content, context=context, outcome=outcome)


def export_packets(study: Path, packets: Path) -> None:
    raw = (study / "result.json").read_text(encoding="utf-8").encode("utf-8")
    result = ExperienceResult.model_validate_json(raw)
    digest = sha256(raw).hexdigest()
    key_path = study / "blind-key.json"
    if key_path.exists():
        key = AnswerKey.model_validate_json(key_path.read_bytes())
        if key.result_sha256 != digest:
            raise ValueError("The previous answer key belongs to a different study result.")
    else:
        cases: dict[int, list[str]] = {}  # pm-lint: allow PM004 -- indexed by recorded case number
        for outcome in result.outcomes:
            cases.setdefault(outcome.case, []).append(outcome.recipe)
        for recipes in cases.values():
            SystemRandom().shuffle(recipes)
        key = AnswerKey(result_sha256=digest, recipes_by_case=cases)  # pm-lint: allow PM005 -- case-indexed domain map
        atomic_json(key_path, key.model_dump(mode="json"))  # pm-lint: allow PM007 -- persisted private answer key
    packets.mkdir(parents=True, exist_ok=True)
    outcomes = {(item.case, item.recipe): item for item in result.outcomes}
    database = (study / "reviewer.db").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        for case, versions in key.recipes_by_case.items():
            lines = [f"# Case {case}"]
            common_context: str | None = None
            rubric: str | None = None
            for index, recipe in enumerate(versions):
                build_id = outcomes[case, recipe].review.build_id
                if build_id is None:
                    packet = archived_packet(db, f"{recipe}-{case:02}")
                else:
                    packet = compiled_packet(database, build_id)
                if index == 0:
                    rubric = packet.rubric
                    common_context = packet.context
                    lines.extend(["## Rubric", rubric, "## Shared context", common_context])
                elif packet.context != common_context or packet.rubric != rubric:
                    raise ValueError(f"Compared replies received different review contexts in case {case}.")
                lines.extend([f"## Reply {chr(65 + index)}", packet.outcome])
            (packets / f"case-{case:02}.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def import_ratings(study: Path, ratings: Path, reviewer: str, output: Path, ghost: Path | None) -> None:
    raw = (study / "result.json").read_text(encoding="utf-8").encode("utf-8")
    result = ExperienceResult.model_validate_json(raw)
    key = AnswerKey.model_validate_json((study / "blind-key.json").read_bytes())
    if key.result_sha256 != sha256(raw).hexdigest():
        raise ValueError("The blinded review must refer to the same frozen result.")
    if output.resolve() == (study / "result.json").resolve():
        raise ValueError("Choose a separate output file for the independent review.")
    outcomes = {(item.case, item.recipe): item for item in result.outcomes}
    for case, versions in key.recipes_by_case.items():
        rated = RatedCase.model_validate_json((ratings / f"case-{case:02}.json").read_text(encoding="utf-8-sig"))
        expected = [chr(65 + index) for index in range(len(versions))]
        if rated.case != case or sorted(item.letter for item in rated.replies) != expected:
            raise ValueError(f"Case {case} requires one set of ratings for each of {expected}.")
        for item in rated.replies:
            outcome = outcomes[case, versions[expected.index(item.letter)]]
            outcome.review = Judgment(ratings=item.ratings)
            outcome.score = result.profile.score(outcome.review, outcome.public.elapsed_seconds, outcome.tokens)
    ranking = rank_outcomes([row.recipe for row in result.rankings], result.outcomes)
    result.rankings = ranking.rankings
    result.development_winner = ranking.development_winner
    result.reviewer_model = reviewer
    body = result.model_dump_json(indent=2)  # pm-lint: allow PM007 -- exact journal blob
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result.model_dump(mode="json"))  # pm-lint: allow PM007 -- independent review receipt
    if ghost is not None:
        identity = StudyIdentity.model_validate_json((study / "settings.json").read_bytes())
        if not ghost.is_file():
            raise FileNotFoundError(ghost)
        with closing(sqlite3.connect(ghost.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            found = db.execute("""SELECT 1 FROM compiler_study_events WHERE run_id=?
                AND json_extract(event,'$.kind')='public reply evaluation' AND detail=?""",
                               (identity.source_study, key.result_sha256)).fetchone()
            recorded = db.execute("""SELECT 1 FROM compiler_study_events WHERE run_id=?
                AND json_extract(event,'$.kind')='public reply evaluation' AND detail=?""",
                                  (identity.source_study, sha256(body.encode("utf-8")).hexdigest())).fetchone()
        if found is None:
            raise ValueError("This ghost does not contain the original public evaluation.")
        if recorded:
            return
        history = StudyHistory(ghost, identity.source_study)
        title = f"Public replies · {study.name} · {reviewer}"
        history.append(StudyEvent(run_id=identity.source_study, kind="public reply evaluation", title=title), body)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("study", type=Path)
    export.add_argument("packets", type=Path)
    review = commands.add_parser("import")
    review.add_argument("study", type=Path)
    review.add_argument("ratings", type=Path)
    review.add_argument("output", type=Path)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--ghost", type=Path)
    args = cli.parse_args()
    if args.command == "export":
        export_packets(args.study, args.packets)
    else:
        import_ratings(args.study, args.ratings, args.reviewer, args.output, args.ghost)


if __name__ == "__main__":
    main()
