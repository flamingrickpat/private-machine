"""Read the controller's public timeline at the original decision boundary.

A controller bundle is matched by its exact state file. The plan is private.
Only the checker can receive future constraints. Reconstruct the original
writer and checker evidence before allowing a changed draft to be reviewed.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import sqlite3

from pydantic import BaseModel

from pm.context_render.compiler_trace import TraceStore
from simulation import rendering
from simulation.actor_writer import ActorWriterRecipe, DEFAULT_ACTOR_RECIPE
from simulation.actors import ConversationTurn, DeliveryEvidence
from simulation.agents import Agents, StageContext, spoken_turn
from simulation.director_review import ReviewCase, ReviewResult, ReviewTask, StageAnswer
from simulation.plans import Fact, ScenarioPlan, SceneCompletion, Step, future_facts
from simulation.run_files import RunFiles
from simulation.studies.contracts import Trial
from simulation.studies.targets import StudyAgent


class NoControllerEvidence(Exception):
    """The archived controller does not establish a unique decision boundary."""


class TimelineRow(DeliveryEvidence):
    wall_at: datetime


class Participant(BaseModel):
    id: str
    first_record_id: int


class Timeline(BaseModel):
    id: str
    participants: list[Participant]
    timeline: list[TimelineRow]

    def before(self, cutoff: datetime) -> list[DeliveryEvidence]:
        return [row for row in self.timeline if row.wall_at < cutoff]


@dataclass(frozen=True, slots=True)
class Archive:
    state: Timeline
    plan: ScenarioPlan
    database: Path
    ghost: Path

    @classmethod
    def load(cls, trial: Trial) -> Archive:
        ghost = trial.source.database
        state = ghost.with_name("state.json")
        database = ghost.with_name("simulation.db")
        if not state.is_file() or not database.is_file():
            raise NoControllerEvidence("No controller timeline and database beside this archive.")
        # A normal simulation already has a plan. Detached case archives
        # can supply one only with a byte-identical timeline.
        timeline = state.read_bytes()
        plan = RunFiles.existing(ghost.parent).parameters / "plan.json"
        if not plan.is_file():
            copy = trial.source.packets / "state.json"
            if not copy.is_file() or copy.read_bytes() != timeline:
                raise NoControllerEvidence("No timeline matching the detached controller evidence.")
            plan = RunFiles.existing(trial.source.packets).parameters / "plan.json"
        if not plan.is_file():
            raise NoControllerEvidence("No matching controller plan and timeline.")
        return cls(
            Timeline.model_validate_json(timeline),
            ScenarioPlan.model_validate_json(plan.read_bytes()),
            database,
            ghost,
        )

    def scheduled_scene(self, scene: str, case: ReviewCase) -> Step:
        """A missing timeline group can be recovered only from the exact rendered stage."""
        matching = [row for row in self.plan.steps
                    if (not scene or row.id == scene)
                    and f"\nCurrent scene:\n{rendering.scene_text(row)}\nRelevant facts:\n" in case.required]
        if len(matching) != 1:
            raise NoControllerEvidence("No unique matching scheduled scene.")
        return matching[0]


def stage_context(archive: Archive, key: str, scene: str) -> StageContext:
    """Recover the ledger from earlier certificates. Never consume the final fact map."""
    store = TraceStore(archive.database, read_only=True)
    case = ReviewCase.model_validate_json(store.read_input(key))
    step = archive.scheduled_scene(scene, case)
    if step.completion_mode != SceneCompletion.Director or archive.plan.open_ended_minecraft:
        raise NoControllerEvidence("This scene bypasses the director.")
    with closing(store.connect()) as db:
        (cutoff,) = db.execute("SELECT created_utc FROM compiler_builds WHERE build_id=?", (key,)).fetchone()
        earlier = db.execute(
            """SELECT b.build_id FROM compiler_builds b JOIN compiler_build_overviews o USING(build_id)
                            JOIN compiler_inputs i USING(build_id) WHERE b.prompt_id=? AND o.parent_build_id IS NULL
                            AND b.created_utc < ? ORDER BY b.created_utc""",
            (ReviewTask.Stage.value, cutoff),
        ).fetchall()
    facts: list[str] = []
    for (prior,) in earlier:
        capture = store.load(prior)
        if capture.plan.binding.offline_experiment:
            continue
        previous = ReviewCase.model_validate_json(store.read_input(prior))
        grants = previous.shown_to_judge(capture.built)
        attempts = store.chain_attempts(prior)
        if attempts and all(row.status == "rejected" for row in attempts):
            continue
        answers = [row.parsed for row in attempts if row.status == "accepted" and row.parsed]
        if len(answers) != 1:
            raise NoControllerEvidence("An earlier director judgment is unavailable.")
        answer = StageAnswer.model_validate_json(answers[0], context=grants)
        verdict = Agents.stage_verdict(ReviewResult(build_id=prior, samples=len(attempts), answer=answer))
        if verdict.failure:
            raise NoControllerEvidence("An earlier stage reported a failure.")
        facts.extend(key for key in verdict.supported_fact_ids if key not in facts)
    companion = case.required.splitlines()[0].removeprefix("Companion: ")
    context = StageContext(
        run_id=archive.state.id,
        scenario=archive.plan,
        stage=step,
        companion_name=companion,
        conversation=archive.state.before(datetime.fromisoformat(cutoff)),
        delivered_fact_ids=facts,
    )
    if Agents.stage_case(context) != case:
        raise NoControllerEvidence(
            "Ledger, scene, timeline or citation grants do not reproduce the stage capture."
        )
    return context


@dataclass(frozen=True, slots=True)
class HistoricalLine:
    record_id: int
    rendered: str
    text: str
    base_priority: float


@dataclass(frozen=True, slots=True)
class Writer:
    frame: str
    speaker: str
    scene: str
    intent: str
    conversation: list[ConversationTurn]
    history: list[HistoricalLine]
    future: list[Fact]
    original: ReviewCase
    fitted: str

    def evidence(self, draft: str) -> tuple[rendering.PromptEvidence, ...]:
        """Restore draft-independent history retrieval weights, then apply this draft's relevance."""
        focus = "\n".join((self.scene, self.intent, draft))
        public: list[rendering.PromptEvidence] = []
        size = len(self.conversation)
        for index, row in enumerate(self.conversation[:-2]):
            priority = 3 + index / size + rendering.relevance(row.text, focus)
            public.append(
                rendering.PromptEvidence(
                    f"conversation:{index}", rendering.conversation_text(row), priority, index
                )
            )
        for index, item in enumerate(self.history):
            score = item.base_priority + rendering.relevance(item.text, focus)
            public.append(
                rendering.PromptEvidence(
                    f"memory:{item.record_id}", item.rendered, score, size + index, item.record_id
                )
            )
        return tuple(public)

    def review(self, draft: str) -> ReviewCase:
        prompt = rendering.actor_review_evidence(
            self.frame, draft, self.conversation, self.evidence(draft), self.future
        )
        case = ReviewCase.capture(ReviewTask.Actor, draft, prompt, directions=self.original.directions)
        Agents.mark_repetition(case, self.speaker, self.conversation)
        return case

    def verify(self) -> None:
        """Check both views. The writer received at most the recipe's public-history allowance."""
        rebuilt = self.review(self.original.subject)
        if len(rebuilt.optional) != len(self.original.optional):
            raise NoControllerEvidence("The archived reviewer context cannot be recovered.")
        for candidate, old in zip(rebuilt.optional, self.original.optional, strict=True):
            if not math.isclose(candidate.salience, old.salience, abs_tol=1e-12):
                raise NoControllerEvidence("Review relevance changed in the original case.")
            normalized = candidate.model_copy(update={"salience": old.salience})  # pm-lint: allow PM005 -- immutable Candidate after numeric tolerance check
            if normalized != old:
                raise NoControllerEvidence("Review history differs from the original capture.")
        rebuilt.optional = self.original.optional
        if rebuilt != self.original:
            raise NoControllerEvidence("Review draft, latest exchange or repeat check differs.")
        allowance = ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE).history_turns
        choices = self.evidence("")
        ranked = sorted(
            (rendering.RankedPromptEvidence(-e.priority, e.order, e.identity, e) for e in choices if e.record_id)
        )
        selected = {row.identity for row in ranked[:allowance]}
        rows = [e for e in choices if e.identity in selected] + [e for e in choices if not e.record_id]
        latest = "\n".join(rendering.conversation_text(row) for row in self.conversation[-2:])
        prompt = rendering.SimulationPromptInput(
            "simulation actor writer",
            "",
            None,
            self.frame,
            last_exchange="Latest public exchange:\n" + (latest or "(first contact)"),
        )
        if prompt.evidence_text(rows) != self.fitted:
            raise NoControllerEvidence("The writer's original public evidence cannot be reproduced.")


def pair(archive: Archive, agent: StudyAgent, key: str) -> Writer:
    """The original response plus its matching frame links the writer and reviewer."""
    store = TraceStore(archive.database, read_only=True)
    with closing(store.connect()) as db:
        rows = db.execute(
            """
            SELECT c.started_at, json_extract(p.request, '$.messages[1].content'), b.build_id,
                   json_extract(c.response, '$.choices[0].message.content')
              FROM model_call_instances c JOIN prompts p ON p.hash=c.request_hash
              JOIN compiler_builds b ON b.prompt_id='actor_draft_check' AND b.created_utc>c.started_at
              JOIN compiler_inputs i ON i.build_id=b.build_id
              JOIN compiler_blobs v ON v.digest=i.digest
             WHERE c.agent='participant_actor' AND ((?='participant_actor' AND c.id=?)
                OR (?='actor_draft_check' AND b.build_id=?)) AND c.status='completed' AND json_valid(c.response)
               AND NOT EXISTS (SELECT 1 FROM model_call_instances next_writer
                   WHERE next_writer.agent=c.agent AND next_writer.started_at>c.started_at
                     AND next_writer.started_at<b.created_utc AND next_writer.status='completed')
               AND trim(json_extract(c.response,'$.choices[0].message.content'))=json_extract(v.body,'$.subject')
        """,
            (agent.value, key, agent.value, key),
        ).fetchall()
    if len(rows) != 1:
        raise NoControllerEvidence("No unique original writer and checker pair.")
    started, fitted, review_key, content = rows[0]
    case = ReviewCase.model_validate_json(store.read_input(review_key))
    original = spoken_turn(content).content
    frame, separator, _ = case.required.partition("\nDraft to review:\n")
    if not separator or original != case.subject or not fitted or not fitted.startswith(frame + "\n\n"):
        raise NoControllerEvidence("The writer and checker disagree on the scene or draft.")
    if len(archive.state.participants) != 1:
        raise NoControllerEvidence("Multiple recipients require a complete actor packet.")
    participant = archive.state.participants[0]
    conversation = [
        ConversationTurn(speaker=row.speaker, text=row.content, at=row.timestamp.isoformat())
        for row in archive.state.before(datetime.fromisoformat(started))
        if participant.id in (row.target, row.source)
    ]
    speaker = frame.splitlines()[0].removeprefix("Speaker: ")
    scene = frame.partition("\nCurrent scene: ")[2].partition("\nPrivate intent: ")[0]
    intent = frame.partition("\nPrivate intent: ")[2].partition("\nVoice guidance: ")[0]
    if scene == "Between scheduled events, the companion has sent a message.":
        cutoff = datetime.fromisoformat(frame.partition("\nCurrent time: ")[2].splitlines()[0])
        if any(0 < (step.at - cutoff).total_seconds() < 60 for step in archive.plan.steps):
            raise NoControllerEvidence("Reaction time is not precise enough to determine a future constraint.")
        first_future = sum(step.at <= cutoff for step in archive.plan.steps)
    else:
        matches = [
            step
            for step in archive.plan.steps
            if step.instruction == scene
            and step.actor_intent == intent
            and step.speaker == speaker
            and step.target == participant.id
        ]
        if len(matches) != 1:
            raise NoControllerEvidence("No unique scheduled writer context.")
        first_future = archive.plan.steps.index(matches[0]) + 1
    future = future_facts(archive.plan, first_future)
    history: list[HistoricalLine] = []
    focus = "\n".join((scene, intent, original))
    with closing(sqlite3.connect(archive.ghost.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for row in case.optional:
            if not row.key.startswith("memory:"):
                continue
            record_id = row.record_id
            if record_id is None or record_id >= participant.first_record_id:
                raise NoControllerEvidence("The history item does not predate the run.")
            entry = db.execute(
                """SELECT json_extract(payload,'$.data.content') FROM knoxels WHERE id=?
                                AND json_extract(payload,'$.data.interlocus')=1
                                AND json_extract(payload,'$.data.feature_type')='Dialogue'""",
                (record_id,),
            ).fetchone()
            if entry is None or not row.turn.content.text.endswith(": " + entry[0]):
                raise NoControllerEvidence("A public history record differs from the recorded text.")
            base = row.salience - rendering.relevance(entry[0], focus)
            history.append(HistoricalLine(record_id, row.turn.content.text, entry[0], base))
    writer = Writer(frame, speaker, scene, intent, conversation, history, future, case, fitted)
    writer.verify()
    return writer
