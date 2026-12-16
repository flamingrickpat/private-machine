"""Exercise the next speech consumer without publication or execution of tools.

Minecraft history feeds a reduced Story scene containing only the source
question, character and selected receipts. Claim review uses the writer's
actual frozen turns when a block requests a rewrite. The rewritten draft
receives one source review against the same evidence. These are isolated observations of
the supplied handoff, including when a control changes its raw answer.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.images import preview_image
from pm.context_render.prompt import require_rendered_prompt
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.generation import GenerationSettings
from pm.llm.http_client import EmptyCompletionError
from pm.llm.session import ModelSession
from pm.memory.store import MemoryStore
from pm.records.memory_records import Feature
from simulation.studies.contracts import Product, StudyCase, StudySource, Trial
from simulation.studies.evaluation.contracts import Observation, save
from simulation.studies.targets import StudyAgent
from workflows.dialogue_assistant import steps as assistant
from workflows.dialogue_assistant.rendering import (
    AssistantContinuationInput,
    render_assistant_continuation,
)
from workflows.dialogue_assistant.schemas import AssistantMessage
from workflows.dialogue_story import steps as story
from workflows.dialogue_story.context import (
    StoryRenderInput,
    render_story,
    with_director_notes,
)
from workflows.dialogue_story.quality import StoryGradeRequest
from workflows.dialogue_story.schemas import StoryReport, StoryRequest
from workflows.public_speech.claim_review import (
    CLAIM_SPEC,
    CLAIM_TASK,
    CONFIRMATION_TASK,
    ClaimAnswer,
    ClaimDecision,
    ClaimGrant,
    ClaimReading,
    ClaimRequest,
    capture_claim_request,
    review_claim_request,
)
from workflows.public_speech.minecraft_history import (
    MinecraftHistoryInput,
    MinecraftHistorySelection,
    select_minecraft_history,
)
from workflows.public_speech.public_context import PublicContext
from workflows.public_speech.speech_review import (
    SpeechReview,
    is_blocked,
    publication_review,
)
from workflows.public_speech.speech_text import (
    SpeechOutputError,
    strip_classifier_report,
    strip_narrator_setup,
    validate_public_speech,
)
from workflows.public_speech.utterances import public_utterance


def question_scene(ghost: MemoryStore, key: int, selection: MinecraftHistorySelection | None) -> StoryRequest:
    """Keep the original attributed turn and its clock. Never fetch the latest conversation."""
    view = ghost.snapshot(capture=False)
    record = view.get(key)
    turn = public_utterance(view, record) if isinstance(record, Feature) else None
    if turn is None or turn.speaker == ghost.get_companion_name():
        raise ValueError(f"History question {key} must be an incoming public utterance.")
    if selection is not None and (selection.source_id != key or selection.query != turn.text):
        raise ValueError("Selected history belongs to a different question.")
    context = PublicContext(
        companion_name=ghost.get_companion_name(),
        user_name=ghost.get_user_name(),
        partner_name=turn.speaker,
        character=ghost.get_simple_character_story_block(),
        stimulus_user_ids=[key],
        minecraft_history=selection if selection and selection.records else None,
    )
    return StoryRequest(
        companion_name=context.companion_name,
        partner_name=turn.speaker,
        character_card_story=context.character,
        current_user_message=turn.text,
        current_message_id=key,
        current_message_speaker=turn.speaker,
        current_message_timestamp=turn.timestamp,
        now=record.timestamp_world_begin.isoformat(),
        public_context=context,
    )


def focused_story(source: StudySource, case: StudyCase, folder: Path) -> StudyCase:
    """Prepare a separate StoryStudy packet for a selected development history question."""
    key = int(case.key)
    ghost = MemoryStore.from_checkpoint(source.database)
    selection = select_minecraft_history(ghost.snapshot(capture=False), key)
    if selection is None:
        raise ValueError(f"No historical Minecraft observations matched question {key}.")
    request = question_scene(ghost, key, selection)
    path = folder / f"focused-history-{key}.json"
    save(path, request)
    return StudyCase(
        key=sha256(path.read_bytes()).hexdigest(),
        packet=path,
        group=f"{request.companion_name}/{request.partner_name}",
        scene=case.scene,
    )


def history_selection(trial: Trial, raw: str, journal: Path) -> MinecraftHistorySelection:
    """Allow an altered subset of offered reports, without inventing receipts or changing the question."""
    packet = MinecraftHistoryInput.model_validate_json(journal.with_name("snapshot.json").read_bytes())
    selected = MinecraftHistorySelection.model_validate_json(raw)
    if (
        str(packet.source_id) != trial.case.key
        or selected.source_id != packet.source_id
        or selected.query != packet.query
        or selected.available_records != len(packet.records)
    ):
        raise ValueError("History packet identity or coverage differs from the original question.")
    offered = {record.record_id: record for record in packet.records}
    if len(selected.records) > selected.recipe.records:
        raise ValueError("History selection exceeds the declared recipe.")
    for row in selected.records:
        original = offered.pop(row.record_id, None)
        if original is None or packet.fit_returns(original, selected.recipe) != row:
            raise ValueError(f"Unverified or repeated history receipt {row.record_id}.")
    return selected


def claim_decision(trial: Trial, product: Product, raw: str, journal: Path) -> ClaimDecision:
    """Bind the proposed findings to the E and D labels actually displayed."""
    trace = TraceStore(journal, read_only=True)
    saved = trace.load(product.build_id)
    if saved.plan.contract != CLAIM_TASK:
        raise ValueError("The supplied generation is not a public claim review.")
    request = ClaimRequest.model_validate_json(trace.read_input(product.build_id))
    archive = TraceStore(trial.source.database, read_only=True)
    original = ClaimRequest.model_validate_json(archive.read_input(trial.case.key))
    capture = archive.load(trial.case.key)
    contract = capture.plan.contract
    if (contract.prompt_id != CLAIM_TASK.prompt_id or capture.snapshot != original.captured_snapshot(contract.contract_version)
            or saved.snapshot != request.snapshot()):
        raise ValueError("The archived claim case no longer reproduces the authorized evidence.")
    if request != original and request != original.model_copy(update={"attributed_dialogue": True}):  # pm-lint: allow PM005 -- replay the archived claim with speaker labels
        raise ValueError("Claim request differs from the selected archived draft.")
    labels = frozenset(saved.built.presentation.displayed_keys)
    grant = ClaimGrant(request=request, displayed=labels)
    answer = ClaimAnswer.model_validate_json(raw, context=grant)
    primary = ClaimReading(product.build_id, answer, len(trace.chain_attempts(product.build_id)))
    if not answer.material:
        return ClaimDecision(request, primary)
    # A changed primary cannot invent a second vote. Replay the recorded,
    # independently fitted answer on its own grant, including a repair child.
    key = product.confirmation_build_id
    if not key:
        raise ValueError("Material claim review lacks a recorded confirmation.")
    other = trace.load(key)
    if (other.plan.contract != CONFIRMATION_TASK or other.snapshot != saved.snapshot
            or ClaimRequest.model_validate_json(trace.read_input(key)) != request):
        raise ValueError("Confirmation belongs to a different claim request.")
    attempts = trace.chain_attempts(key)
    accepted = [item.parsed for item in attempts if item.status == "accepted"]
    if len(accepted) != 1 or not accepted[0]:
        raise ValueError("Claim confirmation needs one accepted answer.")
    other_grant = ClaimGrant(request=request, displayed=frozenset(other.built.presentation.displayed_keys))
    confirmation = ClaimReading(key, ClaimAnswer.model_validate_json(accepted[0], context=other_grant), len(attempts))
    return ClaimDecision(request, primary, confirmation)


def validate(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> None:
    if agent == StudyAgent.History:
        history_selection(trial, raw, journal)
    elif agent == StudyAgent.Claim:
        claim_decision(trial, product, raw, journal)
    elif agent == StudyAgent.Story:
        if not raw.strip() or not strip_classifier_report(raw).strip():
            raise ValueError("Story requires a spoken answer.")
        validate_public_speech(raw)
    else:
        raise ValueError(f"Unsupported speech handoff {agent}.")


def session_for(trial: Trial) -> ModelSession:
    """Charge uncompiled speech generation against the same physical POST budget."""
    session = trial.runtime().session
    session.model.ensure_client(cancel=trial.stop).client.study_budget = trial.budget
    return session


def history_draft(trial: Trial, selected: MinecraftHistorySelection) -> Observation:
    scene = question_scene(MemoryStore.from_checkpoint(trial.source.database), selected.source_id, selected)
    save(trial.output / "focused-story.json", scene)
    session = session_for(trial)
    prompts = story.load_prompts()
    rendered = render_story(StoryRenderInput(scene, prompts), session.render_settings())
    if not {record.record_id for record in selected.records}.issubset(rendered.visible_source_ids):
        raise ValueError("A selected history record did not reach the Story renderer.")
    settings = prompts.get("generation", GenerationSettings()).model_copy(
        update={"study_seed": trial.seed, "fresh_sample": True}  # pm-lint: allow PM005 -- pin the generation draw
    )
    result = session.complete(rendered.turns, settings=settings, budget=SampleBudget(1))
    text = story.clean_reply(result, scene.companion_name, scene.partner_name)
    validate_public_speech(text)
    if not text:
        return Observation.missing("Focused Story draft", "The writer produced no speech.")
    return Observation(
        endpoint="Focused Story draft",
        measured=True,
        evidence=f"Receipt IDs supplied: {[r.record_id for r in selected.records]}\nDraft: {text}",
        limitation="Reduced scene with the character, incoming question and selected history. No review or delivery.",
    )


def _story_claim_input(scene: StoryRequest, raw: str, journal: Path) -> ClaimRequest | None:
    """Keep the original writer's fitted evidence even when a control changes its answer."""
    context = scene.public_context or story.review_context(scene)
    report_path = journal.with_name("report.json")
    images = ()
    if report_path.is_file():
        report = StoryReport.model_validate_json(report_path.read_bytes())
        grant = StoryGradeRequest.from_report(scene, report)
        final = report.attempts[-1] if report.attempts else None
        review = final.review if final is not None else None
        if review is not None and review.claim_build_id:
            trace = TraceStore(journal, read_only=True)
            saved = ClaimRequest.model_validate_json(trace.read_input(review.claim_build_id))
            partner_request = scene.current_user_message and scene.current_message_speaker in ("", None, scene.partner_name)
            if (saved.character != scene.companion_name or saved.draft != report.candidate
                    or (partner_request and saved.question_id != scene.current_message_id)):
                raise ValueError("The fitted claim input does not match the final Story answer and question.")
            image_ids = {row.image.provenance.original_image_id or row.image.id for row in saved.images}
            if image_ids != {image.id for image in grant.images}:
                raise ValueError("The fitted claim input differs from the writer's recorded image grant.")
            # Keep original clocks, attributed excerpts, captions and fitted pixels together.
            return saved.model_copy(update={"invocation_id": uuid4().hex, "draft": raw})  # pm-lint: allow PM005 -- isolated draft mutation
        images = tuple(preview_image(image, grant.rendered_image_sizes[image.id]) for image in grant.images)
    # Greetings and older reports may have no claim build. Never reconstruct
    # additional excerpts or pixels from the unselected lifetime catalog.
    return capture_claim_request(raw, context, story.review_conversation(scene), (),
                                 scene.minecraft_death_record_id, images)


def story_review(trial: Trial, raw: str, journal: Path) -> Observation:
    path = trial.case.packet
    if path is None:
        return Observation.missing("Story claim review", "Original Story scene unavailable.")
    body = path.read_bytes()
    if sha256(body).hexdigest() != trial.case.key:
        raise ValueError("Story scene changed since selection.")
    scene = StoryRequest.model_validate_json(body)
    request = _story_claim_input(scene, raw, journal)
    if request is None:
        return Observation(
            endpoint="Story claim review",
            measured=True,
            evidence=f"Greeting accepted.\n{raw}",
            limitation="No publication.",
        )
    decision = review_claim_request(trial.runtime(), request, ResolvedSpec.load(CLAIM_SPEC), seed=trial.seed)
    if not decision.valid:
        return Observation.missing("Story claim review", "No usable claim assessment. The host fails open.")
    review = publication_review(decision)
    return Observation(
        endpoint="Story claim review",
        measured=True,
        evidence=f"Decision: {review.judgment}\nSpeech: {raw}\nDirections: {list(review.director_notes)}",
        limitation="One publication check only. No delivery.",
    )


class WriterPrompt(BaseModel):
    """The provider's fitted text turns, stripped of sampling and transport details."""

    messages: tuple[AssistantMessage, ...]


class WriterScene(BaseModel):
    agent: Literal["dialogue", "speech_recovery"]
    prompt: WriterPrompt
    writer_call: str
    claim_call: str


class SpeechRewrite(BaseModel):
    """Private receipt for the text actually checked and the result of that check."""

    text: str
    gate: SpeechReview
    attempts: int
    valid: bool


def original_writer(trial: Trial, request: ClaimRequest) -> WriterScene | None:
    """Recover the writer and its original scene without transcript or time-neighbor guesses."""
    with closing(sqlite3.connect(trial.source.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            """SELECT m.id,m.agent,m.invocation,m.started_at
            FROM model_call_instances m JOIN compiler_attempts a ON m.compiler_attempt=a.attempt_id
            WHERE a.build_id=? AND m.agent IN ('dialogue','speech_recovery')
            ORDER BY m.started_at""",
            (trial.case.key,),
        ).fetchall()
        if not rows:
            return None
        claim_call, agent, invocation, instant = rows[0]
        if not invocation or any(row[1:3] != (agent, invocation) for row in rows):
            return None
        writers = db.execute(
            """SELECT m.id,p.request,
                json_extract(coalesce(m.response,p.completion),'$.choices[0].message.content')
            FROM model_call_instances m JOIN prompts p ON p.hash=m.request_hash
            WHERE m.agent=? AND m.invocation=? AND m.started_at<? AND m.compiler_attempt IS NULL
                AND m.status='completed' ORDER BY m.started_at""",
            (agent, invocation, instant),
        ).fetchall()
    if not writers:
        return None
    writer_call, prompt, completion = writers[-1]
    if not completion or request.draft not in completion:
        return None
    base = WriterPrompt.model_validate_json(writers[0][1])
    fitted = WriterPrompt.model_validate_json(prompt)
    if not base.messages or base.messages[-1].role != Role.User:
        return None
    if any(m.role == Role.Tool or m.tool_calls for m in base.messages):
        return None
    # A previous veto may already have consumed a retry. The native writer
    # replaces notes on the original scene, never stacks old corrections.
    if fitted != base:
        if agent == "dialogue":
            if (
                not fitted.messages
                or fitted.messages[:-1] != base.messages[:-1]
                or not fitted.messages[-1].content.startswith(base.messages[-1].content + "\n\nDirector's notes\n")
            ):
                return None
        elif fitted.messages[:-1] != base.messages or not fitted.messages[-1].content.startswith(
            "Director's notes:\n"
        ):
            return None
    return WriterScene(agent=agent, prompt=base, writer_call=writer_call, claim_call=claim_call)


def revised_speech(trial: Trial, scene: WriterScene, request: ClaimRequest, notes: tuple[str, ...]) -> str:
    """Run one text-only continuation, retaining the original writer's correction convention."""
    session = session_for(trial)
    settings = session.render_settings()
    messages = scene.prompt.messages
    if scene.agent == "dialogue":
        sampler = story.load_prompts().get("generation", GenerationSettings())
        original = require_rendered_prompt(
            "frozen Story writer", tuple(Turn(m.role, m.content) for m in messages), settings
        )
        prompt = with_director_notes(original, notes, settings)
    else:
        sampler = assistant.load_prompts().get("generation", GenerationSettings())
        continuation = AssistantContinuationInput(
            messages=messages, tools=(), generation=sampler, director_notes=notes
        )
        prompt = render_assistant_continuation(continuation, settings)
    generation = sampler.model_copy(
        update={"study_seed": trial.seed, "fresh_sample": True, "tools": (), "tool_choice": None}  # pm-lint: allow PM005 -- isolated generation cannot expose tools
    )
    raw = session.complete(prompt.turns, settings=generation, budget=SampleBudget(1))
    others = [turn.speaker for turn in request.conversation if turn.speaker != request.character]
    partner = others[-1] if others else ""
    if scene.agent == "dialogue":
        text = story.clean_reply(raw, request.character, partner, other_speakers=others)
    else:
        text = strip_classifier_report(strip_narrator_setup(raw.strip(), partner))
    validate_public_speech(text)
    return text


def claim_effect(trial: Trial, decision: ClaimDecision) -> Observation:
    review = publication_review(decision)
    if not is_blocked(review):
        return Observation(
            endpoint="Speech after at most one claim correction",
            measured=True,
            evidence=f"Retained speech: {decision.request.draft}\nReview: {review.judgment}",
            limitation="No publication or delivery.",
        )
    if not review.director_notes:
        raise ValueError("A blocking claim review needs private direction.")
    scene = original_writer(trial, decision.request)
    if scene is None:
        return Observation.missing("Speech rewrite", "The archived writer scene could not be verified.")
    save(trial.output / "writer.json", scene)
    text = revised_speech(trial, scene, decision.request, review.director_notes)
    if not text:
        return Observation.missing("Speech rewrite", "The writer produced no speech.")
    # Keep the new draft on the receipt set from the blocked turn. Do not fetch
    # newer dialogue or let a proposed judge decide whether its own rewrite passes.
    request = decision.request.model_copy(
        update={"invocation_id": uuid4().hex, "draft": text, "attributed_dialogue": True}  # pm-lint: allow PM005 -- replace only the draft and preserve the evidence
    )
    follow_up = review_claim_request(trial.runtime(), request, ResolvedSpec.load(CLAIM_SPEC), seed=trial.seed)
    gate = publication_review(follow_up)
    receipt = SpeechRewrite(text=text, gate=gate, attempts=follow_up.samples, valid=follow_up.valid)
    save(trial.output / "rewrite.json", receipt)
    if not receipt.valid:
        return Observation.missing("Speech rewrite", "The writer responded but the follow-up review was unusable.")
    return Observation(
        endpoint="Speech after at most one claim correction",
        measured=True,
        evidence=(f"Direction: {list(review.director_notes)}\nRewritten speech: {text}\n"
                  f"Follow-up review: {gate.judgment}\nRemaining concerns: {list(gate.director_notes)}"),
        limitation="One rewrite from the original fitted writer turns and one source review. No tools or delivery.",
    )


def consume(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> Observation:
    """Measure the next consumer from the supplied answer. No workflow can publish a line here."""
    if not product.valid:
        return Observation.missing("Speech handoff", "No valid generation was available.")
    destination = trial.output / "replay.db"
    if destination.exists() and destination.samefile(trial.source.database):
        raise ValueError("Speech replay requires a separate study journal.")
    trial.output.mkdir(parents=True, exist_ok=True)
    try:
        if agent == StudyAgent.History:
            return history_draft(trial, history_selection(trial, raw, journal))
        if agent == StudyAgent.Claim:
            return claim_effect(trial, claim_decision(trial, product, raw, journal))
        if agent == StudyAgent.Story:
            validate(agent, trial, product, raw, journal)
            return story_review(trial, raw, journal)
        raise ValueError(f"Unsupported speech handoff {agent}.")
    except (AnswerAttemptsExhausted, EmptyCompletionError, SpeechOutputError) as error:
        return Observation.missing("Speech handoff", f"No usable consumer answer ({type(error).__name__}).")
