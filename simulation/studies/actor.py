"""Study a scheduled human utterance up to the draft handed to the simulation checker.

Controller receipts preserve exactly the fitted user message, so only vary the
instruction. A full actor packet allows the normal evidence fitter to run too.
Neither path schedules another utterance, exposes future facts or delivers chat.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
import sqlite3
from typing import Literal

from pydantic import BaseModel

from pm.utils.yaml_util import safe_dump, safe_load
from simulation.actor_writer import ActorWriterRecipe, DEFAULT_ACTOR_RECIPE
from simulation.agents import (
    ActorWritingCase, Agents, DraftRequest, FittedActorEvidence, SimulationAgentSettings, SimulationOperation,
)
from simulation.plans import ActorTurn
from simulation.rendering import actor_required, conversation_text, historical_text
from simulation.studies.contracts import Delivery, Product, Recipe, SceneTimeline, StudyCase, StudySource, Trial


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


class ActorStudy:
    """Compare draft quality before the separate actor checker can request a rewrite."""

    def __init__(self) -> None:
        self.fitted: dict[str, FittedActorEvidence] = {}  # pm-lint: allow PM004 -- keyed by controller call ID

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Keep the original fitted draft per prompt and group by delivered scene when known."""
        database = source.database.with_name("simulation.db")
        decisions: list[WritingDecision] = []
        self.fitted.clear()
        if database.is_file():
            baseline = ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE)
            state = database.with_name("state.json")
            timeline = ActorTimeline.model_validate_json(state.read_bytes()) if state.is_file() else None
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
                rows = db.execute("""
                    SELECT c.id, unixepoch(c.started_at, 'subsec'), p.request,
                           CASE WHEN json_valid(c.response)
                                THEN json_extract(c.response,'$.choices[0].message.content') END
                    FROM model_call_instances c JOIN prompts p ON p.hash=c.request_hash
                    WHERE c.agent=? ORDER BY c.started_at,c.id
                """, (SimulationOperation.Actor.value,))
                seen: set[str] = set()
                for call_id, timestamp, raw, draft in rows:
                    messages = WriterCall.model_validate_json(raw).messages
                    if len(messages) != 2:
                        continue
                    instruction, evidence = messages
                    if instruction.role != "system" or instruction.content != baseline.instruction:
                        continue
                    if evidence.role != "user" or not evidence.content.startswith("Speaker: "):
                        raise ValueError(f"Unexpected actor evidence in controller call {call_id}")
                    if "\n\nDirector notes:" in evidence.content or evidence.content in seen:
                        continue
                    seen.add(evidence.content)
                    self.fitted[call_id] = FittedActorEvidence(text=evidence.content)
                    stage_id = timeline.scene(draft) if timeline is not None else ""
                    case = StudyCase(key=call_id, group="controller", scene=stage_id)
                    decisions.append(WritingDecision(timestamp, case))

        # Optional packet collections use one actor-cases directory per controller run.
        packets: set[str] = set()
        for path in sorted(source.packets.rglob("case.json")):
            raw = path.read_bytes()
            packet = ActorWritingCase.model_validate_json(raw)
            if packet.request.director_notes or packet.request.rejected_drafts:
                continue
            key = sha256(raw).hexdigest()
            if key in packets:
                continue
            packets.add(key)
            group = str(path.parent.parent.relative_to(source.packets))
            case = StudyCase(key=key, group=group, packet=path)
            decisions.append(WritingDecision(path.stat().st_mtime, case))
        return [decision.case for decision in sorted(decisions, reverse=True)]

    def recipes(self) -> list[Recipe]:
        """Keep the historical turn allowance fixed even when using a full packet."""
        baseline = DEFAULT_ACTOR_RECIPE.read_text(encoding="utf-8")
        variant = """instruction: >-
  Write only the human's next short chat message in their familiar voice.
  Read the last two speakers first. Respond to what was actually said.
  If your last question is still open, offer a smaller choice or relax a constraint.
  Let the other person tell you what they can see. Talking about their world
  does not put you inside it. Claim only actions or observations grounded
  in this scene. Keep your private motive and writing directions off the page.
history_turns: 8
"""
        return [Recipe("Baseline", baseline, "instruction"), Recipe("Respect the speaker's viewpoint", variant)]

    def instruction(self, baseline: Recipe) -> str:
        return ActorWriterRecipe.model_validate(safe_load(baseline.yaml_text)).instruction

    def revise(self, title: str, baseline: Recipe, text: str) -> Recipe:
        """A study may only change the writing instruction, even on an unfitted packet."""
        original = ActorWriterRecipe.model_validate(safe_load(baseline.yaml_text))
        updated = ActorWriterRecipe(instruction=text, history_turns=original.history_turns)
        body = safe_dump(updated.model_dump(), allow_unicode=True)  # pm-lint: allow PM007 -- native YAML recipe
        return Recipe(title, body, baseline.editable)

    def replay(self, trial: Trial) -> Product:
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
                            schema=ActorTurn, actor_case=trial.output)
        return Product(evidence=evidence, outcome=draft.content, rubric=RUBRIC, valid=True)
