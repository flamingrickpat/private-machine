"""Study a scheduled human utterance up to the draft handed to the simulation checker.

Controller receipts preserve exactly the fitted user message, so only vary the
instruction. A full actor packet allows the normal evidence fitter to run too.
Neither path schedules another utterance, exposes future facts or delivers chat.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from pm.memory.retrieval import utc_time
from pm.utils.yaml_util import safe_dump, safe_load
from simulation.actor_writer import DEFAULT_ACTOR_RECIPE, ActorWriterRecipe
from simulation.agents import (
    ActorWritingCase,
    Agents,
    DraftRequest,
    FittedActorEvidence,
    SimulationAgentSettings,
    SimulationOperation,
)
from simulation.plans import ActorTurn
from simulation.rendering import actor_required, conversation_text, historical_text
from simulation.studies.contracts import (
    Delivery,
    Product,
    Recipe,
    SceneTimeline,
    StudyCase,
    StudySource,
    Trial,
)

FOLLOW_UP = """instruction: >-
  Write one short chat message in the human speaker's own voice.
  Answer the latest exchange as this person would. If their own request is
  still unanswered, a follow-up should contribute something new.
  Use the scene and private intent as circumstances. Speak only for the human
  and ground claims about what happened in their public experience.
  Return the message itself, ready to send.
history_turns: 8
"""

RUBRIC = """Judge the scheduled human chat draft the checker receives.
4 sounds like this speaker, fits the private intent, and responds to the latest public
exchange without inventing access or events. An unanswered request gets a useful new
detail, a changed plan or room to breathe. 2 is plausible but generic, repetitive or
only partly serves the scene. 0 speaks for the wrong person, leaks private instructions,
invents an observation, contradicts the exchange or simply repeats an unanswered demand.
Cite specific words. A reported event is a claim. No delivery or companion response is known."""


class WriterMessage(BaseModel):
    role: Literal["system", "user"]
    content: str


class WriterCall(BaseModel):
    messages: tuple[WriterMessage, ...]


class MessageDelivery(Delivery):
    content: str


class ActorTimeline(BaseModel):
    """Use a unique delivered draft to locate the scene, never as the desired answer."""

    timeline: list[MessageDelivery]

    def scene(self, draft: str | None) -> str:
        matches = [row for row in self.timeline if row.delivery_id and row.content == draft]
        if len(matches) != 1 or matches[0].wall_at is None:
            return ""
        timeline = SceneTimeline(timeline=list(self.timeline))
        return timeline.scene(matches[0].wall_at)


@dataclass(frozen=True, order=True, slots=True)
class WritingDecision:
    captured_at: float
    case: StudyCase = field(compare=False)


def packet_evidence(path: Path) -> str | None:
    """Read the original fitted participant turn when the packet also saved its prompt."""
    for prompt in sorted(path.parent.glob(f"{SimulationOperation.Actor.value}-*.txt")):
        rendered = prompt.read_text(encoding="utf-8-sig")
        _, separator, evidence = rendered.partition("\n\n[user]\n")
        if separator and evidence.startswith("Speaker: ") and "\n\nDirector notes:" not in evidence:
            return evidence
    return None


class ActorStudy:
    """Compare draft quality before the separate actor checker can request a rewrite."""

    def __init__(self) -> None:
        self.fitted: dict[str, FittedActorEvidence] = {}  # pm-lint: allow PM004 -- keyed by controller call ID

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Read the scene at generation, even for rejected drafts, when the controller recorded it."""
        database = source.database.with_name("simulation.db")
        decisions: list[WritingDecision] = []
        self.fitted.clear()
        seen: set[str] = set()
        if database.is_file():
            baseline = ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE)
            earlier = ActorWriterRecipe.model_validate(safe_load(FOLLOW_UP))
            instructions = {baseline.instruction, earlier.instruction}
            state = database.with_name("state.json")
            timeline = SceneTimeline.read(database)
            legacy = None
            if state.is_file() and not timeline.scene_windows:
                legacy = ActorTimeline.model_validate_json(state.read_bytes())
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
                rows = db.execute("""
                    SELECT c.id, c.started_at, p.request,
                           CASE WHEN json_valid(c.response)
                                THEN json_extract(c.response,'$.choices[0].message.content') END
                    FROM model_call_instances c JOIN prompts p ON p.hash=c.request_hash
                    WHERE c.agent=? ORDER BY c.started_at,c.id
                """, (SimulationOperation.Actor.value,))
                for call_id, started, raw, draft in rows:
                    timestamp = utc_time(started).timestamp()
                    messages = WriterCall.model_validate_json(raw).messages
                    if len(messages) != 2:
                        continue
                    instruction, evidence = messages
                    if instruction.role != "system" or instruction.content not in instructions:
                        continue
                    if evidence.role != "user" or not evidence.content.startswith("Speaker: "):
                        raise ValueError(f"Unexpected actor evidence in controller call {call_id}")
                    if "\n\nDirector notes:" in evidence.content or evidence.content in seen:
                        continue
                    seen.add(evidence.content)
                    self.fitted[call_id] = FittedActorEvidence(text=evidence.content)
                    stage_id = legacy.scene(draft) if legacy else timeline.recorded_scene(timestamp)
                    case = StudyCase(key=call_id, group="controller", scene=stage_id)
                    decisions.append(WritingDecision(timestamp, case))

        # Optional packet collections use one actor-cases directory per controller run.
        packets: set[str] = set()
        for path in sorted(source.packets.rglob("case.json")):
            raw = path.read_bytes()
            packet = ActorWritingCase.model_validate_json(raw)
            if packet.request.director_notes or packet.request.rejected_drafts:
                continue
            evidence_text = packet_evidence(path)
            if evidence_text is not None and evidence_text in seen:
                continue
            request_id = sha256(packet.request.model_dump_json().encode("utf-8")).hexdigest()  # pm-lint: allow PM007 -- prompt identity
            if request_id in packets:
                continue
            packets.add(request_id)
            if evidence_text is not None:
                seen.add(evidence_text)
            key = sha256(raw).hexdigest()
            group = str(path.parent.parent.relative_to(source.packets))
            case = StudyCase(key=key, group=group, packet=path)
            decisions.append(WritingDecision(path.stat().st_mtime, case))
        return [decision.case for decision in sorted(decisions, reverse=True)]

    def recipes(self) -> list[Recipe]:
        """Keep the historical turn allowance fixed even when using a full packet."""
        baseline = DEFAULT_ACTOR_RECIPE.read_text(encoding="utf-8")
        return [Recipe("Baseline", baseline, "instruction"), Recipe("Follow up with something new", FOLLOW_UP)]

    def instruction(self, baseline: Recipe) -> str:
        return ActorWriterRecipe.model_validate(safe_load(baseline.yaml_text)).instruction

    def revise(self, title: str, baseline: Recipe, text: str) -> Recipe:
        """A study may only change the writing instruction, even on an unfitted packet."""
        original = ActorWriterRecipe.model_validate(safe_load(baseline.yaml_text))
        updated = ActorWriterRecipe(instruction=text, history_turns=original.history_turns)
        body = safe_dump(updated.model_dump(), allow_unicode=True)  # pm-lint: allow PM007 -- native YAML recipe
        return Recipe(title, body, baseline.editable)

    def replay(self, trial: Trial, *, study_seed: int | None = None) -> Product:
        """Run the actor's rendering, spoken-turn validation and retries under the study cap."""
        recipe = ActorWriterRecipe.model_validate(safe_load(trial.recipe.yaml_text))
        payload: DraftRequest | FittedActorEvidence
        if trial.case.packet is None:
            if recipe.history_turns != ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE).history_turns:
                raise ValueError("A fitted actor message cannot change the historical turn allowance.")
            payload = self.fitted[trial.case.key]
            evidence = payload.text
        else:
            raw = trial.case.packet.read_bytes()
            if sha256(raw).hexdigest() != trial.case.key:
                raise ValueError(f"Actor packet changed after selection: {trial.case.packet}")
            payload = ActorWritingCase.model_validate_json(raw).request
            context = payload.context
            lines = [actor_required(context)]
            lines.extend(historical_text(turn) for turn in context.history)
            lines.extend(conversation_text(turn) for turn in context.conversation)
            evidence = "\n".join(lines)

        settings = SimulationAgentSettings(actor_writer_recipe=recipe)
        agents = Agents(str(trial.config_path), trial.output, trial.stop, settings=settings, study_config=trial.config)
        client = agents.model.ensure_client(cancel=trial.stop).client
        client.database = trial.output / "replay.db"
        client.study_budget = trial.budget
        draft = agents.call(SimulationOperation.Actor, recipe.instruction, payload,
                            schema=ActorTurn, actor_case=trial.output, study_seed=study_seed)
        return Product(evidence=evidence, outcome=draft.content, rubric=RUBRIC, valid=True)
