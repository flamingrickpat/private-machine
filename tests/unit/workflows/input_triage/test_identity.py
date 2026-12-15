"""Exercise authored identity choices through real grants and frozen cycle inputs."""
from __future__ import annotations

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from pm import vclock
from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope
from pm.context_render.compiler import (
    ExecutionBinding,
    PromptCompiler,
    PromptInputs,
    ResolvedSpec,
)
from pm.context_render.prompt import RenderSettings
from pm.context_render.window import ShardContextRequest, public_line
from pm.host.application import Application
from pm.llm.generation import GenerationSettings
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.base import RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import (
    EntityClass,
    FeatureType,
    InterlocusType,
    NarrativeTypes,
    SourceKind,
)
from pm.records.memory_records import Entity, Feature, Narrative, new_feature
from workflows.dialogue_story.quality import QUALITY_SPEC
from workflows.input_triage.compiler import TRIAGE_SPEC, TriageTarget
from workflows.input_triage.host import InputTriage
from workflows.input_triage.projection import capture_triage
from workflows.input_triage.schemas import InputTriageRequest
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.percept_conversion import PERCEPT_SPEC
from workflows.main_cognition.phases.intake import group_stimuli
from workflows.main_cognition.phases.move_review import MOVE_SPEC, MoveCase
from workflows.main_cognition.phases.selection_input import (
    EVENT_TRIAGE,
    MEMORY_SELECTION,
    RECIPES,
    CycleDecisionInput,
)
from workflows.main_cognition.phases.structure_binder import SPEC, BinderInput
from workflows.main_cognition.schemas import DecisionAnswer
from workflows.main_cognition.vignette import VIGNETTE_SPEC, VignetteRequest
from workflows.public_speech.utterances import public_utterance


class IdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(companion_name="Rill", user_name="Ari",
            character_card_story="# Character\n\nI collect maps.\n\nI travel."))
        self.companion = self.person("Rill", EntityClass.Self)
        self.ari = self.person("Ari", EntityClass.Human)
        self.lark = self.person("Lark", EntityClass.Agent)
        self.image = self.narrative(self.companion, NarrativeTypes.SelfImage, "I follow rivers.", 0)
        self.narrative(self.companion, NarrativeTypes.SelfImage, "Outdated self-image.")
        self.relationship = self.narrative(self.companion, NarrativeTypes.Relations, "Ari and I play chess.")
        self.profile = self.narrative(self.ari, NarrativeTypes.PsychologicalAnalysis, "Ari likes puzzles.", 7)
        self.narrative(self.ari, NarrativeTypes.PsychologicalAnalysis, "Outdated profile.", 5)
        self.narrative(self.lark, NarrativeTypes.PsychologicalAnalysis, "Lark prefers music.")

    def person(self, name: str, kind: EntityClass) -> Entity:
        record = self.store.store_knoxel(Entity(content=name, aliases=[], entity_class=kind))
        assert isinstance(record, Entity)
        return record

    def narrative(self, entity: Entity, kind: NarrativeTypes, body: str, tick: int | None = None) -> Narrative:
        result = self.store.store_knoxel(Narrative(entity_id=entity.id, narrative_type=kind,
                                                   content=body, last_refined_with_tick=tick))
        assert isinstance(result, Narrative)
        return result

    def message(self, name: str) -> Envelope:
        line = new_feature(self.store, "How was your day?", FeatureType.Dialogue, source=name,
                           source_kind=SourceKind.User, interlocus=InterlocusType.Public)
        return new_envelope("user_input", "data", "user.input", name,
                            {"knoxel_id": line.id})  # pm-lint: allow PM005 -- wire input from the bus

    def capture(self, messages: list[Envelope]) -> InputTriageRequest:
        self.store.accept_import()
        target = MemoryBashTarget(self.store, "read", recovery_only=True)
        with TemporaryDirectory() as folder:
            module = InputTriage("input_triage", Application(BusSystem(), []), None, ghost=self.store,
                working_target=target, runtime_root=Path(folder), tools_factory=None,
                workflow=REPO_ROOT / "workflows/input_triage/input_triage.workflow.md")
            module.invocation_id = "identity"
            module.last_environment = target.open(module.invocation_id)
            return InputTriageRequest.model_validate(module.prepare_input(messages))

    def test_configured_aliases_resolve_in_the_same_grant_as_the_speaker(self) -> None:
        self.store = MemoryStore(PersonaConfig(companion_name="R", user_name="A"))
        me = self.store.store_knoxel(Entity(content="Rill", aliases=["R"], entity_class=EntityClass.Self))
        ari = self.store.store_knoxel(Entity(content="Ari", aliases=["A"], entity_class=EntityClass.Human))
        assert isinstance(me, Entity) and isinstance(ari, Entity)
        image = self.narrative(me, NarrativeTypes.SelfImage, "I teach.")
        relationship = self.narrative(me, NarrativeTypes.Relations, "Ari is a friend.")
        profile = self.narrative(ari, NarrativeTypes.PsychologicalAnalysis, "Ari likes to hike.")
        self.store.accept_import()
        cycle = self.capture([self.message("A")]).cycle
        view = self.store.snapshot()
        source = view.get(cycle.stimuli[0].knoxel_id)
        assert isinstance(source, Feature)
        self.assertEqual(source.entity_id, ari.id)
        audience = ShardContextRequest(companion_name="R", user_name="A", main_tick=None,
                                       as_of_utc=cycle.cycle_time)
        line = public_line(view, source, audience)
        utterance = public_utterance(view, source)
        assert line is not None and utterance is not None
        self.assertEqual(line.partner_id, ari.id)
        self.assertEqual(utterance.speaker, "Ari")
        self.assertEqual(cycle.stimuli[0].entity_id, ari.id)
        self.assertEqual(cycle.self_entity_id, me.id)
        self.assertSetEqual(set(cycle.narrative_ids), {image.id, relationship.id, profile.id})

    def test_shared_alias_does_not_assign_a_speaker_or_grant_a_relationship(self) -> None:
        self.store.store_knoxel(Entity(content="Rowan", aliases=["Ari"], entity_class=EntityClass.Agent))
        self.store.accept_import()
        cycle = self.capture([self.message("Ari")]).cycle
        assert cycle.identity is not None
        self.assertIsNone(cycle.user_entity_id)
        self.assertIsNone(cycle.stimuli[0].entity_id)
        self.assertFalse(cycle.identity.participants)
        self.assertTrue(all(guidance.partner is None for guidance in cycle.situational_guidance))
        self.assertNotIn(self.relationship.id, cycle.narrative_ids)

    def test_latest_visible_identity_is_granted_once_and_survives_replay(self) -> None:
        future = vclock.utcnow() + timedelta(days=1)
        self.store.store_knoxel(Narrative(entity_id=self.ari.id, narrative_type=NarrativeTypes.PsychologicalAnalysis,
            content="Tomorrow's opinion.", last_refined_with_tick=8, timestamp_world_begin=future, timestamp_world_end=future))
        self.store.store_knoxel(Narrative(entity_id=self.ari.id, narrative_type=NarrativeTypes.PsychologicalAnalysis,
            content="Another reality.", last_refined_with_tick=9, scope=RecordScope(reality_id=7)))
        request = self.capture([self.message("Ari")])
        expected = {self.image.id, self.profile.id, self.relationship.id}
        self.assertSetEqual(set(request.cycle.narrative_ids), expected)
        self.assertTrue(expected <= request.cycle.records.keys())
        self.assertTrue(expected <= request.evidence.record_fingerprints.keys())
        self.narrative(self.ari, NarrativeTypes.PsychologicalAnalysis, "Later correction.", 12)
        saved = request.model_dump_json()  # pm-lint: allow PM007 -- replay a recorded workflow input
        request = InputTriageRequest.model_validate_json(saved)
        binding = ExecutionBinding(endpoint_id="local", model_profile="test", bundle_id="local",
            render_settings=RenderSettings(context_window=32768, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        for path in (TRIAGE_SPEC, TRIAGE_SPEC.with_name("chronological.yaml")):
            with self.subTest(path=path):
                spec = ResolvedSpec.load(path)
                snapshot = capture_triage(request, spec.projection)
                plan = PromptCompiler().compile(TriageTarget.for_request(request).contract, spec, binding)
                prompt = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
                frame, = [row for row in prompt.semantic.occurrences if row.identity_source_ids]
                self.assertTrue(frame.required)
                self.assertSetEqual(set(frame.identity_source_ids), expected)
                text = "\n".join(turn.content.text for turn in prompt.rendered.turns)
                for phrase in ("I collect maps.", "I follow rivers.", "Ari likes puzzles.", "Ari and I play chess."):
                    self.assertEqual(text.count(phrase), 1, phrase)
                for phrase in ("Outdated", "Tomorrow's opinion.", "Another reality.", "Lark prefers", "Later correction."):
                    self.assertNotIn(phrase, text)

    def test_role_recipes_pick_the_current_dimension(self) -> None:
        recipes = (
            (TRIAGE_SPEC, NarrativeTypes.SelfImage),
            (QUALITY_SPEC, NarrativeTypes.SelfImage),
            (RECIPES / "event_triage.yaml", NarrativeTypes.EmotionalTriggers),
            (RECIPES / "memory_selection.yaml", NarrativeTypes.GoalsIntentions),
            (SPEC, NarrativeTypes.AttentionFocus),
            (MOVE_SPEC, NarrativeTypes.BehaviorActionSelection),
            (VIGNETTE_SPEC, NarrativeTypes.PsychologicalAnalysis),
            (PERCEPT_SPEC, NarrativeTypes.EmotionalTriggers),
        )
        for kind in {kind for _, kind in recipes}:
            self.narrative(self.companion, kind, "Latest " + kind.value, 3)
        cycle = self.capture([self.message("Ari")]).cycle
        assert cycle.identity is not None
        for path, kind in recipes:
            with self.subTest(recipe=path):
                policy = ResolvedSpec.load(path).identity
                assert policy is not None
                frame = cycle.identity.render(policy)
                self.assertIn("Latest " + kind.value, frame.text)
                self.assertEqual(frame.text.count("Latest "), 1)
                self.assertIn("Ari likes puzzles.", frame.text)
                self.assertIn("Ari and I play chess.", frame.text)
                self.assertTrue(policy.participants.established_identity)

    def test_cycle_projections_keep_their_audience_and_moves_narrow_it(self) -> None:
        cycle = self.capture([self.message("Ari"), self.message("Lark")]).cycle
        work = CycleWork(request=cycle, records=cycle.records)
        work.state.stimulus_groups = group_stimuli(cycle)
        shown = {item.knoxel_id: item.text for item in cycle.stimuli}
        snapshots = [BinderInput.from_cycle(work, []).snapshot(), VignetteRequest.from_cycle(work, []).snapshot()]
        for contract in (EVENT_TRIAGE, MEMORY_SELECTION):
            decision = CycleDecisionInput.from_cycle(work, recall=contract == MEMORY_SELECTION,
                shown_events=shown, history_ids=set())  # pm-lint: allow PM005 -- current stimuli by record ID
            snapshots.append(decision.snapshot(contract, "Choose."))
        for snapshot in snapshots:
            frame, = [row for row in snapshot.candidates if row.identity is not None]
            self.assertTrue(frame.required)
            self.assertEqual(frame.identity, cycle.identity)
        for group in work.state.stimulus_groups:
            case = MoveCase.from_group(work, group, DecisionAnswer(variants=["Ask about the day."]))
            assert case.identity is not None
            person, = case.identity.participants
            self.assertEqual(person.entity_id, int(group.key.ref))
            self.assertEqual(person.relationship is not None, person.entity_id == self.ari.id)
            frame, = [row for row in case.snapshot().candidates if row.identity is not None]
            self.assertEqual(frame.identity, case.identity)
