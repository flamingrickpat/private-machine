"""Fit real Story prompts without a model or substitute workflow collaborators."""
from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta

from pm.memory.temporal_context import TemporalHistoryInput, TemporalHistoryItem
from pm.records.base import RecordScope
from pm.records.enums import EntityClass, FeatureType

from pm.context_render.budget import RequiredContextTooLarge, TokenEstimator
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role
from workflows.dialogue_story.context import (
    StoryRenderInput, render_story, render_story_selection, select_story_prompt, with_director_notes,
)
from workflows.dialogue_story.history_rendering import quoted_passages, review_with_recall
from workflows.dialogue_story.schemas import StoryGuidance, StoryRequest
from workflows.minecraft_body.capabilities import ActiveMinecraftWork
from workflows.dialogue_story.steps import build_story_messages, load_prompts, review_conversation
from workflows.public_speech.claim_review import ClaimGrant, capture_claim_request
from workflows.public_speech.public_context import DialogueTurn, EvidenceItem, PublicContext, ToolEvidence
from workflows.public_speech.situational_guidance import EntitySituationEvidence, SituationSource, SituationalGuidance
from workflows.public_speech.speech_review import (
    SpeechReviewRenderInput, build_review_messages, load_prompts as load_review_prompts, render_speech_review,
)
from workflows.public_speech.task_receipts import TaskReceipt


class StoryContextBudgetTests(unittest.TestCase):
    def request(self, evidence: list[EvidenceItem]) -> StoryRequest:
        return StoryRequest(
            companion_name="Spamuel", partner_name="Jesse", character_card_story="Brash and theatrical.",
            current_user_message="I found a cat and I am keeping her.", current_message_id=20,
            prior_dialogue=[DialogueTurn(speaker="Jesse", text="This earlier line must remain.", knoxel_id=19)],
            workspace="The current cat adoption decision.",
            public_context=PublicContext(companion_name="Spamuel", user_name="Jesse", partner_name="Jesse",
                                         shard_story="The accepted shard state.", evidence=evidence),
        )

    def test_current_action_follows_an_older_main_frame(self) -> None:
        story = self.request([])
        story.guidance = StoryGuidance(tick_id=1, through_record_id=19,
            observed_at_utc=datetime(2026, 6, 8, tzinfo=UTC), shard_story="", workspace="",
            feelings="", regulation="reflective", goals=(), selected_action="Name the ground and inventory.", sources=())
        story.current_user_message = "Just the inventory. One word."
        story.selected_action = "Answer the inventory question in one word."
        turns = build_story_messages(story, load_prompts())
        self.assertIn(story.selected_action, turns[-1].content.text)
        self.assertNotIn(story.guidance.selected_action, turns[-1].content.text)

    def test_running_body_evidence_follows_a_speculative_mental_move(self) -> None:
        request = self.request([])
        request.guidance = StoryGuidance(tick_id=1, through_record_id=19,
            observed_at_utc=datetime(2026, 6, 8, tzinfo=UTC), shard_story="", workspace="",
            feelings="", regulation="reflective", goals=(), selected_action="Describe the finished hut.", sources=())
        assert request.public_context is not None
        body = request.public_context.capabilities.minecraft
        body.active_work = (ActiveMinecraftWork(run_id="scout", state="running", instruction="Build a hut."),)
        body.play_observation = "Observed inventory: one sand."
        turns = build_story_messages(request, load_prompts())
        self.assertEqual(turns[-1].role, Role.User)
        self.assertIn("Observed inventory: one sand.", turns[-1].content.text)
        self.assertIn("Player request (running): Build a hut.", turns[-1].content.text)

    def test_pending_action_survives_fitting_as_private_direction_and_review_context(self) -> None:
        story = self.request([])
        story.current_user_message = "Do you ever go out to look at the rain?"
        story.prior_dialogue = [DialogueTurn(speaker="Spamuel", text="I came inside before it rained.", knoxel_id=19)]
        story.selected_action = "Answer while the proposed work awaits a decision."
        story.workflow_deferred = True
        proposal = "Walk outside to answer from the field."
        assert story.public_context is not None
        story.public_context.deferred_action = proposal
        story.input_budget_tokens = 4096
        prompts = load_prompts()
        fitted = select_story_prompt(story, prompts)
        turns = build_story_messages(fitted.request, prompts)
        self.assertEqual(turns[-1].role, Role.User)
        self.assertIn(proposal, turns[-1].content.text)
        self.assertIn("has not been carried out", turns[-1].content.text)
        self.assertFalse(any(proposal in turn.content.text for turn in turns[:-1]))
        context = fitted.request.public_context
        assert context is not None
        review = capture_claim_request("I stepped out. Rain on my face.", context, review_conversation(fitted.request), (), None)
        assert review is not None
        self.assertEqual(review.deferred_action, proposal)
        self.assertFalse(review.selected_action)
        self.assertFalse(any(proposal in fact.text for fact in review.facts))
        draft = review.snapshot().candidates[-1]
        self.assertTrue(draft.required)
        self.assertIn(proposal, draft.turn.content.text)
        self.assertIn("unsupported", draft.turn.content.text)
        with self.assertRaisesRegex(ValueError, "deferred action"):
            review.captured_snapshot("5")

    def test_old_deferred_story_keeps_pending_status_without_inventing_a_specific_action(self) -> None:
        story = self.request([])
        story.workflow_deferred = True
        prompts = load_prompts()
        directive = build_story_messages(story, prompts)[-1].content.text
        self.assertIn("awaiting a decision", directive)
        story.workflow_deferred = False
        ordinary = build_story_messages(story, prompts)
        self.assertNotIn("awaiting a decision", ordinary[-1].content.text)

    def test_every_recipe_keeps_all_speakers_and_only_real_words_in_assistant_turns(self) -> None:
        request = self.request([])
        request.prior_dialogue = [
            DialogueTurn(speaker="Spamuel", text="I only know what I saw.", knoxel_id=10),
            DialogueTurn(speaker="Alex", text="I saw a sign.", knoxel_id=11),
            DialogueTurn(speaker="Jesse", text="It was from a photo.", knoxel_id=12),
            DialogueTurn(speaker="Spamuel", text="Maybe Alex took it.", kind="thought", knoxel_id=13),
        ]
        request.current_user_message = "Who actually took the photo?"
        prompts = load_prompts()
        for guidance in (None, StoryGuidance(tick_id=1, through_record_id=11,
            observed_at_utc=datetime(2026, 6, 8, tzinfo=UTC), shard_story="", workspace="",
            feelings="", regulation="reflective", goals=(), selected_action="Ask about the sign.", sources=())):
            request.guidance = guidance
            turns = build_story_messages(request, prompts)
            assistant = [turn.content.text for turn in turns if turn.role is Role.Assistant]
            self.assertEqual("\n".join(assistant).splitlines(), ['Spamuel says: "I only know what I saw."',
                'Alex says: "I saw a sign."', 'Jesse says: "It was from a photo."', 'Jesse says: "Who actually took the photo?"'])
            self.assertEqual(turns[-1].role, Role.User)
            self.assertNotIn(request.current_user_message, turns[-1].content.text)
            text = "\n".join(turn.content.text for turn in turns)
            self.assertEqual(text.count(request.current_user_message), 1)
            self.assertIn('Alex says: "I saw a sign."', text)
            self.assertIn('Jesse says: "It was from a photo."', text)
            self.assertIn('Spamuel thinks: *Maybe Alex took it.*', text)

        # A saved speaker-turns recipe has no authority to override the writer protocol.
        prompts["dialogue_layout"] = "speaker_turns"
        replay = build_story_messages(request, prompts)
        self.assertIn(request.current_user_message, "\n".join(
            turn.content.text for turn in replay if turn.role is Role.Assistant))

    def test_system_always_identifies_writer_and_director_even_for_archived_recipes(self) -> None:
        request = self.request([])
        request.companion_name = "Rowan"
        prompts = load_prompts()
        for authored in (prompts["system_prompt"], "Write a scene."):
            prompts["system_prompt"] = authored
            system = build_story_messages(request, prompts)[0].content.text
            self.assertIn('A: "..." and B: "..."', system)
            self.assertIn('Only the user, acting as director, supplies contextual information, internal thoughts, and worldbuilding.', system)
            self.assertIn("only Rowan's next spoken line", system)
            self.assertNotIn("Spamuel", system)

    def test_accepted_speaker_can_differ_from_addressed_partner(self) -> None:
        request = self.request([])
        request.current_message_speaker = "Morgan"
        request.current_user_message = "Anyone home?"
        request.current_message_timestamp = "2026-06-08T17:02:00Z"
        request.prior_dialogue.append(DialogueTurn(speaker="Morgan", text="Anyone home?", knoxel_id=20))
        messages = build_story_messages(request, load_prompts())
        speech = "\n".join(turn.content.text for turn in messages if turn.role is Role.Assistant)
        self.assertIn('Morgan says: "Anyone home?"', speech)
        self.assertNotIn('Jesse says: "Anyone home?"', speech)
        self.assertEqual(speech.count('Anyone home?'), 1)
        self.assertEqual(review_conversation(request)[-1].speaker, "Morgan")

    def test_recap_reviewer_can_see_earlier_partner_details_without_private_thoughts(self) -> None:
        story = self.request([])
        story.prior_dialogue = [DialogueTurn(speaker="Jesse", text="I put the note under the mug.", knoxel_id=1)]
        for number in range(2, 15):
            story.prior_dialogue.append(DialogueTurn(speaker="Jesse", text=f"Line {number}", knoxel_id=number))
        story.prior_dialogue.append(DialogueTurn(speaker="Spamuel", text="Could be a letter.", kind="thought"))
        story.prior_dialogue.append(DialogueTurn(speaker="Jesse", text=story.current_user_message, knoxel_id=20))
        displayed = review_conversation(story)
        self.assertEqual(displayed[0], story.prior_dialogue[0])
        self.assertEqual([turn.knoxel_id for turn in displayed], [*range(1, 15), 20])

    def test_recalled_passages_preserve_contiguous_sentences(self) -> None:
        original = "A note. First claim. Second claim.\nI changed my mind. Third claim."
        recalled = "Earlier note. First claim. Second claim. Third claim."
        self.assertEqual(quoted_passages(original, recalled), ["First claim. Second claim.", "Third claim."])
        self.assertEqual(quoted_passages("I never said it was mine.", "it was mine."), [])

    def test_only_visible_exact_partner_quotes_can_reach_claim_review(self) -> None:
        story = self.request([])
        story.current_user_message = "Who wrote the note?"
        moment = datetime(2026, 1, 1, tzinfo=UTC)
        quote = "It wasn't my uncle. My aunt wrote the note."
        speech = TemporalHistoryItem(record_id=1, started_at=moment, ended_at=moment, kind="feature",
            level=0, content=quote + " " + "Another detail. " * 4000, source="Jesse",
            feature_type=FeatureType.Dialogue, public_utterance=True, evidence_role="user_report",
            relevance=0.5, token_cost=11000)
        summary = TemporalHistoryItem(record_id=2, started_at=moment, ended_at=moment, kind="summary",
            level=1, content="We talked about family.", source="history", feature_type=None,
            covered_feature_ids=(1,), relevance=0.5, token_cost=10)
        update = TemporalHistoryItem(record_id=3, started_at=moment, ended_at=moment, kind="feature",
            level=0, content="Entity context: " + quote, source="Jesse", source_ids=(1,),
            feature_type=FeatureType.StateUpdate, public_utterance=False, evidence_role="derived",
            relevance=0.5, token_cost=15)
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=8192)
        story.input_budget_tokens = settings.input_ceiling
        assert story.public_context is not None
        story.public_context.temporal_history = TemporalHistoryInput(items=(speech, summary, update))
        plan = select_story_prompt(story, load_prompts(), settings)
        rendered = render_story_selection(story, plan, settings)
        self.assertIn(3, rendered.visible_source_ids)
        self.assertNotIn(1, rendered.visible_source_ids)
        history = review_conversation(plan.request)
        draft = "Your aunt."
        turns = review_with_recall(plan.request, rendered, history, draft)
        self.assertEqual(turns[-1], history[-1])
        excerpt, = [turn for turn in turns if turn.recalled_excerpt]
        self.assertEqual((excerpt.speaker, excerpt.knoxel_id, excerpt.text), ("Jesse", 1, quote))
        request = capture_claim_request(draft, story.public_context, turns, (), None)
        assert request is not None
        self.assertEqual(request.question_id, 20)
        row, = [entry for entry in request.snapshot().candidates if entry.record_id == 1]
        self.assertEqual((row.source, row.required, row.salience), ("dialogue", False, 1.0))
        self.assertNotIn("Another detail", row.turn.content.text)
        label = "D" + row.key.removeprefix("prior-")
        self.assertFalse(ClaimGrant(request=request, displayed=frozenset()).permits(label))
        self.assertTrue(ClaimGrant(request=request, displayed=frozenset({row.key})).permits(label))
        for version in ("2", "3", "4", "5"):
            archived = request.model_copy(update={"minecraft_task": None, "question_id": None})
            with self.assertRaisesRegex(ValueError, "recalled excerpts"):
                archived.captured_snapshot(version)
        full = DialogueTurn(speaker="Jesse", knoxel_id=1, text=speech.content, timestamp=moment.isoformat())
        fitted = review_with_recall(plan.request, rendered, [full, *history], draft)
        original, = [turn for turn in fitted if turn.knoxel_id == 1]
        self.assertTrue(original.recalled_excerpt)
        self.assertEqual(original.text, full.text)
        self.assertFalse(full.recalled_excerpt)
        self.assertEqual(review_with_recall(plan.request, rendered, history, "Nice weather."), history)
        for excluded in (speech.model_copy(update={"public_utterance": False}),
                         speech.model_copy(update={"source": "Frank"}),
                         speech.model_copy(update={"content": "My aunt only read the note."})):
            story.public_context.temporal_history = TemporalHistoryInput(items=(excluded, summary, update))
            self.assertEqual(review_with_recall(story, rendered, history, draft), history)

    def test_idle_body_reading_follows_old_survival_dialogue(self) -> None:
        story = self.request([])
        story.current_user_message = "Is the spider still attacking you?"
        assert story.public_context is not None
        body = story.public_context.capabilities.minecraft
        body.status = "connected"
        body.observation_summary = "Deaths this body session: 1. Nearby entities in this observation: none."
        prompts = load_prompts()
        guidance = StoryGuidance(tick_id=1, through_record_id=19,
            observed_at_utc=datetime(2026, 6, 8, tzinfo=UTC), shard_story="", workspace="",
            feelings="", regulation="reflective", goals=(), selected_action="Describe the spider.", sources=())
        for current_guidance in (None, guidance):
            story.guidance = current_guidance
            turns = build_story_messages(story, prompts)
            self.assertEqual(turns[-1].role, Role.User)
            self.assertIn(body.observation_summary, turns[-1].content.text)
            self.assertIn("No Minecraft job is active", turns[-1].content.text)
        body.status = "disconnected"
        turns = build_story_messages(story, prompts)
        self.assertNotIn("No Minecraft job is active", turns[-1].content.text)

    def test_post_death_correction_keeps_the_player_question_and_observation(self) -> None:
        story = self.request([])
        story.current_user_message = "Did the spider get you?"
        story.minecraft_death_record_id = 25
        assert story.public_context is not None
        story.public_context.capabilities.minecraft.observation_summary = "Full health, empty inventory."
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=8192)
        original = render_story(StoryRenderInput(story, load_prompts()), settings)
        repaired = with_director_notes(original, ("Full health, empty inventory.",), settings)
        self.assertEqual(repaired.turns[:-1], original.turns[:-1])
        self.assertEqual(repaired.turns[-1].content.text,
                         original.turns[-1].content.text + "\n\nDirector's notes\nFull health, empty inventory.")
        self.assertIn(25, repaired.visible_source_ids)
        self.assertIn(story.current_user_message, "\n".join(t.content.text for t in repaired.turns if t.role is Role.Assistant))

    def test_optional_memory_competes_after_required_story_context(self) -> None:
        required = EvidenceItem(knoxel_id=1, text="A required shard observation.", lane="shard:Jesse")
        strong = EvidenceItem(knoxel_id=2, text="Relevant cat history. " * 30, lane="facts", score=0.9)
        weak = EvidenceItem(knoxel_id=3, text="Unrelated background. " * 2000, lane="facts", score=0.1)
        request = self.request([required, strong, weak])
        request.required_evidence_ids = (1,)
        prompts = load_prompts()
        baseline = self.request([required])
        request.input_budget_tokens = TokenEstimator().estimate(build_story_messages(baseline, prompts)) + 3000
        fitted = select_story_prompt(request, prompts)
        assert request.public_context is not None
        assert fitted.request.public_context is not None
        self.assertEqual([item.knoxel_id for item in fitted.request.public_context.evidence], [1, 2])
        self.assertIn("memory:3", fitted.selection.omitted)
        text = "\n".join(turn.content.text for turn in fitted.selection.turns)
        self.assertIn(request.current_user_message, text)
        self.assertIn("This earlier line must remain.", text)
        self.assertIn("The accepted shard state.", text)
        self.assertNotIn(weak.text, text)
        self.assertLessEqual(fitted.selection.estimated_tokens, request.input_budget_tokens)
        self.assertEqual(len(request.public_context.evidence), 3)

    def test_trimmed_pins_leave_the_review_contract_at_supported_windows(self) -> None:
        large_pin = EvidenceItem(knoxel_id=91, text="older stone observation " * 22000, lane="facts")
        small_pin = EvidenceItem(knoxel_id=92, text="The block Jesse requested was blue.", lane="facts")
        story_request = self.request([large_pin, small_pin])
        story_request.required_evidence_ids = (91, 92)
        prompts = load_prompts()
        for window in (32000, 86000):
            with self.subTest(window=window):
                settings = RenderSettings(context_window=window, input_fraction=0.8, reserved_output_tokens=8192)
                packet = StoryRenderInput(story_request, prompts)
                prompt = render_story(packet, settings)
                self.assertEqual(prompt.required_source_ids, (92,))
                self.assertIn(20, prompt.visible_source_ids)
                self.assertNotIn(91, prompt.visible_source_ids)
                self.assertLessEqual(prompt.estimated_tokens, prompt.input_ceiling)
                self.assertEqual(render_story(packet, settings), prompt)
                self.assertEqual(story_request.required_evidence_ids, (91, 92))

    def test_required_overflow_remains_an_error(self) -> None:
        request = self.request([])
        request.input_budget_tokens = 10
        with self.assertRaises(RequiredContextTooLarge):
            select_story_prompt(request, load_prompts())

    def test_current_utterance_cannot_be_summarized_or_clipped_to_fit(self) -> None:
        request = self.request([])
        request.current_user_message = "An actual spoken sentence. " * 4000
        request.input_budget_tokens = 2500
        with self.assertRaisesRegex(RequiredContextTooLarge, "current input"):
            select_story_prompt(request, load_prompts())

    def test_oversized_pins_compete_with_other_evidence_without_losing_current_facts(self) -> None:
        long_history = EvidenceItem(knoxel_id=1, text="Long unrelated history. " * 7000, lane="facts", score=0.1)
        source = EvidenceItem(knoxel_id=2, text="Jesse reported the cat is called Juniper.", lane="facts", score=0.2)
        related = EvidenceItem(knoxel_id=3, text="The cat's name is Juniper.", source_ids=[2], lane="facts", score=1.0)
        request = self.request([long_history, source, related])
        request.current_user_message = "I found Juniper in the garden and I am keeping her."
        request.input_budget_tokens = 22784
        request.required_evidence_ids = (1, 3)
        request.prior_dialogue.append(DialogueTurn(speaker="Jesse", text="Juniper likes hiding.", knoxel_id=21))
        assert request.public_context is not None
        request.public_context.task_receipt = TaskReceipt(workflow_name="minecraft", state="completed",
            summary="Inventory was checked and contained eight oak logs.", task_verified=True)

        fitted = select_story_prompt(request, load_prompts())

        text = "\n".join(turn.content.text for turn in fitted.selection.turns)
        self.assertIn("story evidence pins relaxed", fitted.selection.included)
        self.assertIn(request.current_user_message, text)
        self.assertIn("Juniper likes hiding.", text)
        self.assertIn("eight oak logs", text)
        self.assertNotIn("Long unrelated history.", text)
        self.assertTrue({2, 3, 20, 21}.issubset(fitted.selection.source_ids))
        self.assertLessEqual(fitted.selection.estimated_tokens, request.input_budget_tokens)
        self.assertEqual(request.required_evidence_ids, (1, 3))

    def test_director_notes_preserve_original_selected_evidence_and_respect_headroom(self) -> None:
        optional = EvidenceItem(knoxel_id=2, text="A private recollection.", lane="facts", score=0.9)
        request = self.request([optional])
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=8192)
        original = render_story(StoryRenderInput(request, load_prompts()), settings)
        fitted = with_director_notes(original, ("The order remains pending.",), settings)
        self.assertEqual(fitted.visible_source_ids, original.visible_source_ids)
        self.assertEqual(fitted.evidence, original.evidence)
        self.assertEqual(fitted.turns[:-1], original.turns[:-1])
        self.assertIn("A private recollection.", fitted.raw_text)
        self.assertLessEqual(fitted.estimated_tokens, settings.transport_input_ceiling)
        with self.assertRaises(RequiredContextTooLarge):
            with_director_notes(original, ("Oversized direction. " * 64000,), settings)

    def test_selected_record_keeps_its_supplied_source(self) -> None:
        source = EvidenceItem(knoxel_id=1, text="Original reported cat event.", lane="facts", score=0.0)
        derived = EvidenceItem(knoxel_id=2, text="Derived cat fact.", source_ids=[1], lane="facts", score=1.0)
        request = self.request([source, derived])
        request.input_budget_tokens = 20000
        fitted = select_story_prompt(request, load_prompts())
        assert fitted.request.public_context is not None
        self.assertEqual([item.knoxel_id for item in fitted.request.public_context.evidence], [1, 2])
        self.assertIn(1, fitted.selection.source_ids)

    def test_review_layout_keeps_the_complete_draft_and_required_context(self) -> None:
        required = EvidenceItem(knoxel_id=1, text="Required observation.", lane="shard:Jesse")
        optional = EvidenceItem(knoxel_id=2, text="Optional history. " * 1000, lane="facts", score=0.1)
        request = self.request([required, optional])
        draft = "I remember that observation."
        review_prompts = load_review_prompts()

        assert request.public_context is not None
        settings = RenderSettings(context_window=32000, input_fraction=0.85, reserved_output_tokens=8192)
        fitted = render_speech_review(SpeechReviewRenderInput(draft, request.public_context, review_prompts), settings)
        self.assertIn(draft, fitted.raw_text)
        self.assertIn(required.text, fitted.raw_text)
        self.assertNotIn(optional.text, fitted.raw_text)
        self.assertLessEqual(fitted.estimated_tokens, settings.input_ceiling)

    def test_review_fits_an_oversize_situation_without_losing_task_evidence(self) -> None:
        moment = datetime(2026, 6, 8, 8, 0)
        request = "Tell me how many oak logs you found."
        context = PublicContext(companion_name="Spamuel", user_name="Jesse", partner_name="Jesse",
                                selected_action="Spamuel chose to report the result.")
        source = SituationSource(record_id=17, revision=1, occurred_at_utc=moment, source="Jesse",
                                 kind="dialogue", text=request, scope=RecordScope())
        context.situational_guidance = SituationalGuidance(
            as_of_utc=moment, companion_name="Spamuel", partner=EntitySituationEvidence(
                entity_id=2, revision=1, name="Jesse", entity_class=EntityClass.Human,
                recent_dialogue=[source], context=[source.model_copy(update={
                    "text": "Oversized advisory partner context. " * 4500,
                })]))
        draft = "There are eight oak logs in my inventory."
        receipt = ToolEvidence(name="inventory", executed=True, result_text="oak_log: 8", source="Minecraft")
        prompts = load_review_prompts()
        settings = RenderSettings(context_window=32000, input_fraction=0.85, reserved_output_tokens=8192)
        full_prompt = build_review_messages(draft, context, prompts, receipts=(receipt,))
        self.assertGreater(TokenEstimator().estimate(full_prompt), settings.input_ceiling)

        fitted = render_speech_review(SpeechReviewRenderInput(draft, context, prompts, receipts=(receipt,)), settings)

        self.assertLessEqual(fitted.estimated_tokens, settings.input_ceiling)
        self.assertIn(draft, fitted.raw_text)
        self.assertIn(f'Jesse said: "{request}"', fitted.raw_text)
        self.assertIn("inventory succeeded: oak_log: 8", fitted.raw_text)
        self.assertIn(context.selected_action, fitted.raw_text)
        self.assertNotIn("Oversized advisory partner context", fitted.raw_text)
        self.assertIsNotNone(context.situational_guidance)

    def test_required_older_dialogue_and_missing_record(self) -> None:
        request = self.request([])
        request.input_budget_tokens = 20000
        request.prior_dialogue[:0] = [DialogueTurn(speaker="Jesse", text="The original promise.", knoxel_id=11),
                                      DialogueTurn(speaker="Spamuel", text="I remember.", knoxel_id=12)]
        request.required_evidence_ids = (11,)
        fitted = select_story_prompt(request, load_prompts())
        self.assertIn(11, fitted.selection.source_ids)
        self.assertIn("The original promise.", "\n".join(turn.content.text for turn in fitted.selection.turns))
        request.required_evidence_ids = (404,)
        with self.assertRaisesRegex(ValueError, "404"):
            select_story_prompt(request, load_prompts())

    def test_fact_survives_competing_lifetime_history(self) -> None:
        fact = EvidenceItem(knoxel_id=1, text="Jesse already named the cat Juniper.", lane="facts", score=1.0)
        request = self.request([fact])
        prompts = load_prompts()
        request.input_budget_tokens = TokenEstimator().estimate(build_story_messages(request, prompts)) + 900
        origin = datetime(2026, 1, 1, tzinfo=UTC)
        history: list[TemporalHistoryItem] = []
        for day in range(12):
            moment = origin + timedelta(days=day)
            history.append(TemporalHistoryItem(record_id=100 + day, started_at=moment, ended_at=moment,
                kind="feature", level=0, content=f"Day {day}: " + "a remembered conversation " * 25,
                source="Jesse", feature_type=FeatureType.Dialogue, relevance=0.5, token_cost=90))
        assert request.public_context is not None
        request.public_context.temporal_history = TemporalHistoryInput(items=tuple(history))
        fitted = select_story_prompt(request, prompts)
        self.assertIn(fact.knoxel_id, fitted.selection.source_ids)
        self.assertIn(fact.text, "\n".join(turn.content.text for turn in fitted.selection.turns))
        assert fitted.history is not None
        self.assertTrue(fitted.history.items)
        self.assertTrue(fitted.history.omitted_feature_ids)
        self.assertLessEqual(fitted.selection.estimated_tokens, request.input_budget_tokens)

    def test_summary_can_cover_a_verbatim_required_event(self) -> None:
        request = self.request([])
        prompts = load_prompts()
        moment = datetime(2026, 1, 1, tzinfo=UTC)
        pinned = TemporalHistoryItem(record_id=51, started_at=moment, ended_at=moment, kind="feature",
            level=0, content="My promise to Jesse.", source="Spamuel", feature_type=FeatureType.Dialogue,
            relevance=1.0, token_cost=20)
        later = pinned.model_copy(update={"record_id": 52, "started_at": moment + timedelta(days=1),
            "ended_at": moment + timedelta(days=1), "content": "A much longer background memory. " * 500})
        summary = TemporalHistoryItem(record_id=53, started_at=moment, ended_at=later.ended_at, kind="summary",
            level=1, content="A promise and its aftermath.", source="history", feature_type=None,
            covered_feature_ids=(51, 52), relevance=0.5, token_cost=30)
        assert request.public_context is not None
        request.public_context.temporal_history = TemporalHistoryInput(items=(pinned, later, summary))
        request.required_evidence_ids = (51,)
        request.input_budget_tokens = TokenEstimator().estimate(build_story_messages(request, prompts)) + 500
        fitted = select_story_prompt(request, prompts)
        assert fitted.history is not None
        self.assertEqual(fitted.history.covered_feature_ids, (51, 52))
        self.assertIn(51, fitted.selection.source_ids)
        self.assertIn(53, fitted.selection.source_ids)
        self.assertNotIn(52, fitted.selection.source_ids)

    def test_complete_hierarchical_cover_can_use_real_headroom_above_the_raw_detail_allowance(self) -> None:
        story_request = self.request([])
        prompts = load_prompts()
        moment = datetime(2026, 1, 1, tzinfo=UTC)
        first = TemporalHistoryItem(record_id=61, started_at=moment, ended_at=moment, kind="feature",
            level=0, content="The first exchange lasted a long time. " * 1500, source="Jesse",
            feature_type=FeatureType.Dialogue, relevance=1, token_cost=1)
        second = TemporalHistoryItem(record_id=62, started_at=moment, ended_at=moment, kind="feature",
            level=0, content="Another very long exchange. " * 2000, source="Spamuel",
            feature_type=FeatureType.Dialogue, relevance=1, token_cost=1)
        summary = TemporalHistoryItem(record_id=63, started_at=moment, ended_at=moment, kind="summary",
            level=1, content="The two discussed their histories. " * 850, source="history",
            feature_type=None, covered_feature_ids=(61, 62), relevance=1, token_cost=1)
        assert story_request.public_context is not None
        story_request.public_context.temporal_history = TemporalHistoryInput(items=(first, second, summary))
        story_request.input_budget_tokens = 14000
        fitted = select_story_prompt(story_request, prompts)
        assert fitted.history is not None and fitted.history_measurement is not None
        self.assertGreater(fitted.history_measurement.minimum_cover_prompt_tokens, 4096)
        self.assertEqual(fitted.history.covered_feature_ids, (61, 62))
        self.assertIn(63, fitted.selection.source_ids)
        self.assertLessEqual(fitted.selection.estimated_tokens, story_request.input_budget_tokens)
