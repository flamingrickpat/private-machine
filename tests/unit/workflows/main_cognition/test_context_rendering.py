"""Check the rendered grounding of a phase model call."""
import unittest
from datetime import datetime, timedelta

from pm.context_render import Role
from pm.context_render.budget import ContextBudget
from pm.context_render.compiler import (
    ExecutionBinding,
    PromptCompiler,
    PromptInputs,
    ResolvedSpec,
)
from pm.context_render.prompt import RenderSettings
from pm.context_render.story import RecordView as SharedRecordView
from pm.context_render.story import (
    ShardLabels,
    fill_story_names,
    record_view,
    shard_block_text,
    story_line,
)
from pm.context_render.window import ShardContextRequest, capture_shard_context
from pm.llm.generation import GenerationSettings
from pm.memory.evidence import EvidenceItem
from pm.memory.retrieval import candidate
from pm.memory.store import MemoryStore
from pm.records.base import Provenance
from pm.records.cycle_records import ActionDecision
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, SourceKind
from pm.records.memory_records import Entity, Feature
from pm.records.mental_state import FullMentalState
from pm.records.workspace import SELF_SHARD, ShardKey
from workflows.main_cognition import codelet_registry, csm_view, schemas, story_prefix
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.interval_review import IntervalReview
from workflows.main_cognition.phases import (
    appraise,
    decide,
    event_selection,
    goals,
    memory_selection,
    route,
)
from workflows.main_cognition.phases.intake import start
from workflows.main_cognition.phases.model import phase_prompts
from workflows.main_cognition.phases.selection_input import (
    EVENT_TRIAGE,
    MEMORY_SELECTION,
    CycleDecisionInput,
)
from workflows.main_cognition.phases.triage import fit_prompt
from workflows.main_cognition.prompt_config import PhasePrompts
from workflows.main_cognition.schemas import (
    AppraisalAffect,
    RecordView,
    ShardStream,
    Stimulus,
    TriageItem,
)
from workflows.minecraft_body.capabilities import CapabilitySnapshot
from workflows.public_speech.public_context import PublicContext


class PhaseContextRenderingTests(unittest.TestCase):
    def test_goal_prompt_contains_current_affect_and_one_copy_of_the_stimulus(self) -> None:
        accepted_state = FullMentalState()
        accepted_state.state_emotions.shame = 0.18
        public = PublicContext(companion_name="Companion", user_name="User", affect="OLDER AFFECT SNAPSHOT",
            memories=["current utterance"], evidence=[EvidenceItem(knoxel_id=11, text="current utterance")],
            capabilities=CapabilitySnapshot(emotion_state=accepted_state.state_emotions))
        public.revisions[11] = 2
        expected_revisions = public.revisions.copy()
        review = IntervalReview(after_record_id=0, through_record_id=11, first_review=True, moves=[], suspensions=[])
        request = CycleRequest(
            companion_name="Companion", user_name="User", public_context=public, interval_review=review,
            stimuli=[Stimulus(knoxel_id=11, text="current utterance", source="user_input", kind="user.input")])
        affect = AppraisalAffect(felt="Companion feels strong shame.", regulation="reflective")
        utterance = RecordView(record_id=11, kind="Feature", record_class="Feature", source="User",
                               content="current utterance", feature_type="Dialogue")
        work = CycleWork(request=request, affect=affect)
        work.records[utterance.record_id] = utterance
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=1024)
        prefix = story_prefix.StoryPrefix(work, settings=settings)
        turns = goals.build_messages(work, phase_prompts("goals"), prefix)
        self.assertEqual([turn.role for turn in turns], [Role.System, Role.User, Role.Assistant, Role.User])
        body = "\n".join(turn.content.text for turn in turns)
        self.assertNotIn("OLDER AFFECT SNAPSHOT", body)
        self.assertNotIn('"emotion_state"', body)
        self.assertEqual(body.count(affect.felt), 1)
        self.assertIn(affect.felt, turns[1].content.text)
        self.assertIn("Companion is reflective:", turns[-1].content.text)
        self.assertEqual(body.count("current utterance"), 1)
        self.assertEqual(public.revisions, expected_revisions)


class DecisionWindowTests(unittest.TestCase):
    """Compile the phase prompts when recall and the frozen story refer to the same sources."""

    def setUp(self) -> None:
        now = datetime(2026, 6, 8, 22, 7)
        store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        batch = store.begin_batch("conversation", embed=False)
        companion = batch.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self)).id
        jesse = batch.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human)).id
        frank = batch.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Agent)).id
        batch.create(Feature(content="Almost ready.", feature_type=FeatureType.Dialogue, causal=True,
            entity_id=jesse, addressee_entity_id=companion, timestamp_world_begin=now - timedelta(minutes=5)))
        other = batch.create(Feature(content="Almost ready.", feature_type=FeatureType.Dialogue, causal=True,
            entity_id=companion, addressee_entity_id=frank, timestamp_world_begin=now - timedelta(minutes=4)))
        old = batch.create(Feature(content="My old worry.", entity_id=companion, feature_type=FeatureType.InnerMonologue,
            provenance=Provenance(source_kind=SourceKind.Self), timestamp_world_begin=now - timedelta(days=1),
            metadata={"disclosure": {"mode": "withhold"}}))  # pm-lint: allow PM005 -- saved disclosure before loop tracking
        thought = batch.create(Feature(content="New idea. " + "so much detail " * 400 + "Done.",
            feature_type=FeatureType.InnerMonologue, entity_id=companion, timestamp_world_begin=now - timedelta(minutes=2),
            provenance=Provenance(source_kind=SourceKind.Self),
            metadata={"loop": "inquiry", "disclosure": {"mode": "candid", "shareable_summary": "Try clay."}}))  # pm-lint: allow PM005 -- saved sharing decision
        current = batch.create(Feature(content="What about the roof?", feature_type=FeatureType.Dialogue, causal=True,
            entity_id=jesse, addressee_entity_id=companion, timestamp_world_begin=now))
        store.commit(batch)
        view = store.snapshot()
        self.window = capture_shard_context(view, ShardContextRequest(companion_name="Spamuel", user_name="Jesse",
            as_of_utc=now, main_tick=None, excluded_ids=frozenset({current.id}))).fitted(256, 180)
        inputs = CycleRequest(run_id="main", companion_name="Spamuel", user_name="Jesse", self_entity_id=companion,
            user_entity_id=jesse, cycle_time=now, shard_window=self.window,
            interval_review=IntervalReview(after_record_id=0, through_record_id=current.id, first_review=True,
                                           moves=[], suspensions=[]),
            stimuli=[Stimulus(knoxel_id=current.id, text=current.content, source="user_input", entity_id=jesse)],
            streams=[ShardStream(key=SELF_SHARD, record_ids=[thought.id])])
        inputs.entity_names[jesse] = "Jesse"
        inputs.entity_names[frank] = "Frank"
        for key in (*self.window.source_ids, old.id, current.id):
            inputs.records[key] = record_view(view.get(key))
        for line in self.window.dialogue:
            inputs.records[line.record_id].dialogue_partner_id = line.partner_id
        for item in (current, thought, other, old):
            inputs.memory_candidates.append(candidate(view, item.id, view.get(item.id)))
        self.work = start(inputs)
        self.work.affect = AppraisalAffect(felt="A little curious.", regulation="reflective")
        self.settings = RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=0.8)

    def test_both_compilers_keep_one_fitted_view_and_recall_selects_the_original(self) -> None:
        binding = ExecutionBinding(endpoint_id="local", model_profile="test", bundle_id="local",
            render_settings=self.settings, generation=GenerationSettings())
        fitted = fit_prompt(self.work, ContextBudget(context_window=32000), prompts=phase_prompts("triage"),
                            story_prompts=phase_prompts("story"))
        for recall in (False, True):
            contract = MEMORY_SELECTION if recall else EVENT_TRIAGE
            rules = memory_selection.RULES if recall else event_selection.RULES
            spec = ResolvedSpec.load(memory_selection.SPEC if recall else event_selection.SPEC)
            plan = PromptCompiler().compile(contract, spec, binding)
            request = CycleDecisionInput.from_cycle(self.work, recall=recall,
                shown_events=fitted.shown_stimulus_texts(self.work),
                history_ids=None if recall else set(fitted.selection.source_ids))
            replay = CycleDecisionInput.model_validate_json(request.model_dump_json())  # pm-lint: allow PM007 -- replay a saved decision input
            snapshot = replay.snapshot(contract, rules)
            built = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
            wire = built.rendered.raw_text
            self.assertEqual(wire.count("What about the roof?"), 1)
            self.assertIn("Jesse to Spamuel", wire)
            self.assertEqual(wire.count("Almost ready."), 2)
            self.assertIn("Spamuel to Frank: Almost ready.", wire)
            self.assertEqual(wire.count("New idea."), 1)
            self.assertIn("2 min earlier", wire)
            self.assertIn("Try clay.", wire)
            self.assertIn("source characters omitted", wire)
            for key in self.window.source_ids:
                row, = [item for item in snapshot.candidates if item.record_id == key]
                self.assertTrue(row.required)
                self.assertIn(row.key, built.presentation.displayed_keys)
            if recall:
                self.assertEqual(wire.count("My old worry."), 1)
                self.assertIn("would not want to say it out loud", wire)
                grant = memory_selection.RecallGrant.from_display(replay, set(built.presentation.displayed_keys))
                self.assertEqual(grant.memories["M1"], self.work.request.memory_candidates[1])
                self.assertEqual(len(grant.memories), 3)
            else:
                self.assertNotIn("My old worry.", wire)

    def test_missing_or_conflicting_window_sources_fail_before_compilation(self) -> None:
        thought = self.work.request.memory_candidates[1]
        thought.revision += 1
        shown = {event.knoxel_id: event.text for event in self.work.request.stimuli}
        with self.assertRaisesRegex(ValueError, f"conflicting revisions for source {thought.knoxel_id}"):
            CycleDecisionInput.from_cycle(self.work, recall=True, shown_events=shown)  # pm-lint: allow PM005 -- shown stimuli by ID
        del self.work.records[thought.knoxel_id]
        with self.assertRaisesRegex(ValueError, f"main tick None is missing sources .*{thought.knoxel_id}"):
            CycleDecisionInput.from_cycle(self.work, recall=False, shown_events=shown)  # pm-lint: allow PM005 -- shown stimuli by ID

    def test_appraisal_and_decision_link_to_their_new_events_without_copying_the_words(self) -> None:
        work = self.work
        event, = work.request.stimuli
        group, = work.state.stimulus_groups
        work.triage.items = [TriageItem(knoxel_id=event.knoxel_id, category="Moderate", reasoning="A question.")]
        shared = story_prefix.StoryPrefix(work, settings=self.settings)
        appraisal = appraise.build_messages(work, phase_prompts("appraise"), shared)
        directed = story_prefix.StoryPrefix(work, group=group.key, settings=self.settings)
        choice = decide.build_messages(work, phase_prompts("decide"), directed, group)
        for turns in (appraisal, choice):
            self.assertEqual(sum(turn.content.text.count(event.text) for turn in turns), 1)
            self.assertIn(event.text, turns[1].content.text)
        self.assertIn("new event 1 (Jesse to Spamuel)", appraisal[-1].content.text)
        self.assertIn(f"id={event.knoxel_id} category=Moderate", appraisal[-1].content.text)
        self.assertIn("A question.", appraisal[-1].content.text)
        self.assertIn("new event 1 (Jesse)", choice[-1].content.text)
        self.assertEqual(sum(turn.content.text.count(work.affect.felt) for turn in choice), 1)
        self.assertIn(work.affect.felt, choice[1].content.text)
        self.assertIn("Spamuel is reflective:", choice[-1].content.text)
        self.assertIn(event.text, appraise.render_triage(work))
        self.assertIn(event.text, decide.group_stimuli(work, group))

    def test_goals_and_directed_routing_do_not_repeat_or_reveal_selected_evidence(self) -> None:
        work = self.work
        work.selected_memories = work.request.memory_candidates[1:]
        work.context.memories = [item.text for item in work.selected_memories]
        prefix = story_prefix.StoryPrefix(work, settings=self.settings)
        shared = goals.build_messages(work, phase_prompts("goals"), prefix)
        group, = work.state.stimulus_groups
        directed = story_prefix.StoryPrefix(work, group=group.key, settings=self.settings)
        decision = ActionDecision(group=group.key, text="Discuss the next step.", stimulus_ids=group.stimulus_ids)
        routed = route.build_messages(work, phase_prompts("route"), directed, decision)
        for turns in (shared, routed):
            body = "\n".join(turn.content.text for turn in turns)
            self.assertEqual(body.count("What about the roof?"), 1)
            self.assertEqual(body.count("My old worry."), 1)
            self.assertIn("would not want to say it out loud", body)
            self.assertEqual(body.count("New idea."), 1)
            self.assertIn("Try clay.", body)
            self.assertIn("source characters omitted", body)
        self.assertIn("Spamuel to Frank: Almost ready.", shared[1].content.text)
        self.assertNotIn("Frank", "\n".join(turn.content.text for turn in routed))
        self.assertEqual(sum(turn.content.text.count("Almost ready.") for turn in routed), 1)
        self.assertIn(f"id={group.stimulus_ids[0]}", routed[-1].content.text)


class SharedStoryRenderingTests(unittest.TestCase):
    """The workflow renders must be the shared renderer, not a copy of it.

    The memory inspector in ``pm/tools/inspector`` reads a checkpoint with the
    same functions, so it shows the maintainer what the model read. It may not
    import ``workflows``, so these adapters keep the workflow names while the
    layout lives once, in ``pm.context_render.story``.
    """

    def setUp(self) -> None:
        self.prompts: PhasePrompts = phase_prompts("story")
        self.records: dict[int, SharedRecordView] = {  # pm-lint: allow PM004 -- workspace records keyed by knoxel ID
            11: SharedRecordView(record_id=11, kind="Feature", source="Rick", content="hello there"),
            12: SharedRecordView(record_id=12, kind="Feature", source="Companion", content="hi Rick"),
        }

    def test_moved_names_are_the_shared_objects(self) -> None:
        self.assertIs(schemas.RecordView, SharedRecordView)
        self.assertIs(type(self.prompts.shard_labels), ShardLabels)
        self.assertIs(csm_view.story_line, story_line)
        self.assertIs(csm_view.record_view, record_view)

    def test_shard_block_matches_the_shared_layout_exactly(self) -> None:
        key = ShardKey(kind="entity", ref="7")
        for verbatim in (False, True):
            with self.subTest(verbatim_tail=verbatim):
                self.assertEqual(
                    story_prefix.shard_block(self.prompts, key, "Rick", "Companion", self.records, [11], [12],
                                             verbatim_tail=verbatim),
                    shard_block_text(key, "Rick", "Companion", self.records, [11], [12],
                                     template=self.prompts.shard_template, labels=self.prompts.shard_labels,
                                     verbatim_tail=verbatim))

    def test_shard_label_names_like_the_inspector_does(self) -> None:
        request = CycleRequest(user_entity_id=7, user_name="Rick")
        request.entity_names[8] = "Notch"
        self.assertEqual(story_prefix.shard_label(ShardKey(kind="entity", ref="8"), request), "Notch")
        self.assertEqual(story_prefix.shard_label(ShardKey(kind="self"), request), "self")
        self.assertEqual(story_prefix.shard_label(ShardKey(kind="workflow", ref="minecraft"), request), "minecraft")

    def test_prompt_name_filling_is_the_shared_one(self) -> None:
        text = "{companion_name} answers {entity_name} in {place}"
        self.assertEqual(codelet_registry.fill(text, "Companion", "Rick"),
                         fill_story_names(text, "Companion", "Rick"))
