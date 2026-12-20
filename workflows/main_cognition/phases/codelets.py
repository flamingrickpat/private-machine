"""Codelets phase: run the registered codelets in waves and fill the CSM.

Port of the codelet part of ``GhostCodelets.cognitive_cycle`` in
``private-machine-head/pm/ghosts/ghost_codelets.py``. Steps:

1. Build the shared story prefix once
   (:class:`~workflows.main_cognition.story_prefix.StoryPrefix`): the
   story-simulator system prompt, the story (character card, the self shard
   and the group shards with their tails, the feeling, and the new stimuli),
   and an acknowledgement. Calls share the selected story records. The
   renderer applies the image limit across the story and each codelet's view.
2. Freeze the situation and each eligible codelet's random draw for this cycle
   (:class:`~workflows.main_cognition.codelet_registry.CodeletCompetition`).
3. The selector call rates the top candidates. Each rating adds to the
   stored activation (port of ``AgentSelectCodelets``; the old code
   iterated the ratings without ``.items()``). The selector first names the
   patterns of the recent story. It also reads the earlier lines that echo
   the newest line (:func:`echoes`), so a repetition is visible to it.
4. Run waves. Each wave scores the codelets that did not run yet and runs
   the best ones in parallel. Triage sets the total budget. A later wave sees
   the CSM after the earlier waves.
5. Each codelet sees its own view of the CSM (``SituationalModel.snapshot_for``).
   A ``chain`` codelet generates prose and then typed percepts. An
   ``agent`` codelet runs one pm-coder session through the ``codelet_agent``
   tool, then the same percept call. A ``vignette`` reads new partner speech
   and offers a private possibility to the converter only when it has a cue.
   Active variants get one follow-up to compact the recommendation and its checked excerpts.
6. Mini-appraisal: each percept copies the current mental state, sets its
   appraisal axes, and runs ``compute_state_delta``. The percept stores both
   vectors. It does not change the mental state until attention puts it into
   a workspace shard. Then it becomes causal.
7. Each percept and each recommendation enters the CSM under a pending id.
   The records it is about get an endorsement from the codelet.
8. Once all jobs in a wave have integrated, apply that wave's pathway
   boosts. A simultaneous recipient retains the boost for a future run.
9. Keep this wave's new items available for structures. Attention prunes
   the CSM after the workspace has used their activations and shard hints.

Model calls run in worker threads. Embeddings and every change of the CSM or
the codelet state happen in the phase thread, in run order, so results are
repeatable. An exhausted codelet is recorded as rejected. A deliberate quiet conversion
counts as a use without creating a percept or boosting a pathway.
"""
from __future__ import annotations

from pm.context_render.compiler import ResolvedSpec
from workflows.main_cognition.phases.compact import compact_notes

from pm.utils.llm_validation import format_error
from workflows.main_cognition.prompt_values import CodeletViewTemplateValues, CodeletJobTemplateValues, CodeletSelectionTemplateValues

from workflows.main_cognition.runtime import cognition_runtime

from pm.llm.role_model import role_model
from pm.llm.completion import AnswerAttemptsExhausted
import logging

import math
import random
import time
from collections.abc import Sequence

from pm_workflows.python_role import RoleContext
from pydantic import BaseModel, Field

from pm.constants import (
    CODELET_OUTPUT_VARIANTS,
    CODELET_PERCEPT_TEMPERATURE,
    CODELET_PERCEPT_TYPES,
    CODELET_SELECTOR_CANDIDATES,
    CODELET_VIEW_TOKENS,
    CODELET_WAVES,
    CSM_SELECTED_MEMORY_ACTIVATION,
)
from pm.context_render.turns import Role, Turn, format_content
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pm.llm.concurrency import wait_model_futures
from pm.llm.context_window import estimate_tokens
from workflows.main_cognition.response_checks import CheckedCodeletRatings, CodeletRatingCheck
from pm.llm.prompt_encoding import TurnInput
from pm.records.codelet_records import CodeletRegistryState
from pm.records.mental_state import compute_attention_bias
from pm.records.situational_model import SituationalItem, SnapshotEvidence, SnapshotSelectionSettings, affect_term, cosine
from pm.records.workspace import ShardKey

from workflows.inference_settings import CODELET_WORKERS
from workflows.main_cognition.affect import percept_affect
from workflows.main_cognition.codelet_percepts import CodeletPerceptType, sample_percept_types
from workflows.main_cognition.percept_conversion import PerceptEvidence, PerceptRequest, convert_recommendation
from workflows.main_cognition.vignette import VignetteRequest, consider_partner, new_partner_speech_ids
from pm.llm.prompt_compiler import CompilerRuntime, RenderedInput
from workflows.main_cognition.codelet_registry import (
    CodeletCompetition, CodeletDefinition, add_rating, apply_pathway_boost, fill,
    load_definitions, mark_fired, pathway_boosts, wave_sizes,
)
from workflows.main_cognition.csm_view import Embedder, StoredVectors, render_story, story_line, story_tokens
from workflows.main_cognition.cycle_work import CycleWork, provisional_tick
from workflows.main_cognition.prompt_config import PhasePrompts
from workflows.main_cognition.phases.appraise import partner_entity
from workflows.main_cognition.phases.model import PROMPTS_DIR, optional_answer, complete_prose, phase_prompts
from workflows.main_cognition.schemas import (
    AgentCodeletJob, CodeletOutput, CodeletRatings, CodeletRun, CodeletsResult, CodeletVariant,
    RecordView,
)
from workflows.main_cognition.story_prefix import StoryPrefix

#: Percept type name of the record that holds a variant recommendation.
RECOMMENDATION = "Recommendation"
#: The view text when the CSM holds nothing that the codelet can see.
EMPTY_VIEW = "(nothing yet)"


class CodeletJob(BaseModel):
    """One scheduled codelet run, prepared in the phase thread.

    ``percept_types`` holds one sampled list of percept types for each
    variant. ``view_ids`` are the CSM records of the view, and ``view`` is
    their story text with ids.
    """

    codelet: str = ""
    mode: str = ""
    wave: int = 0
    score: float = 0.0
    view_ids: list[int] = Field(default_factory=list[int])
    view: str = ""
    precursor_ids: list[int] = Field(default_factory=list[int])
    percept_types: list[list[CodeletPerceptType]] = Field(default_factory=list[list[CodeletPerceptType]])


class JobResult(BaseModel):
    """The model output of one codelet run, before it changes any state."""

    validation_failure: str = ""
    quiet_variants: int = 0
    unavailable_variants: int = 0
    without_partner_cue: int = 0
    variants: list[CodeletVariant] = Field(default_factory=list[CodeletVariant])
    records: list[RecordView] = Field(default_factory=list[RecordView])
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


def tokens(messages: Sequence[TurnInput]) -> int:
    """Return the estimated token count of one call's messages."""
    return estimate_tokens("", messages)[0]


class CodeletFrame:
    """The prompt frame of one cycle: names, shared prefix, and targets.

    Each call uses the same selected story records. The renderer resolves
    image references across those records and the codelet's own view.
    ``targets`` maps each shard label that the conversion call may name to
    its shard key: ``self`` and one label for each stimulus group.
    """

    def __init__(self, story: StoryPrefix, prompts: PhasePrompts) -> None:
        self.prompts = prompts
        self.companion = story.companion
        self.entity = story.entity
        self.story: StoryPrefix = story
        #: The prefix as plain text, for agent sessions.
        self.story_text = story.story_text
        self.targets: dict[str, ShardKey] = story.targets  # pm-lint: allow PM004 -- shard labels in this cycle

    def fill(self, text: str) -> str:
        """Replace the name placeholders of a definition text."""
        return fill(text, self.companion, self.entity)

    def view_text(self, view: str) -> str:
        """Return the view part of a codelet call."""
        return format_content(self.fill(self.prompts.view_template), CodeletViewTemplateValues(
        view=view)).text.strip()

    def job_text(self, definition: CodeletDefinition) -> str:
        """Return the codelet instruction. It comes last in call 1."""
        return format_content(self.fill(self.prompts.job_template), CodeletJobTemplateValues(
        codelet_name=definition.name,
        description=self.fill(definition.description),
        instructions=self.fill(definition.prompt).strip())).text.strip()

    def ask(self, definition: CodeletDefinition, job: CodeletJob) -> list[Turn]:
        """Return the turns of call 1: the prefix, then the view and the instruction."""
        return self.story.ask_with_shared_evidence(f"{self.view_text(job.view)}\n\n{self.job_text(definition)}")


def execute(context: RoleContext, work: CycleWork, frame: CodeletFrame, definition: CodeletDefinition,
            job: CodeletJob) -> JobResult:
    """Run one codelet and return its variants. Runs in a worker thread.

    The function reads ``work`` but never changes it. ``chain`` writes the
    recommendation with one prose call. ``agent`` runs one pm-coder session
    through the ``codelet_agent`` tool. The session may cite records outside
    the view; they become allowed ``about_ids`` and the result returns their
    views.
    """
    runtime = cognition_runtime(context.runtime)
    try:
        if runtime.profiler is None:
            return evaluate_job(context, work, frame, definition, job)
        from pm.host.cognition_profiler import SpanEvidence, SpanKind
        evidence = SpanEvidence(kind=SpanKind.Codelet, parent=runtime.phase_span_id,
                                knoxel_ids=job.view_ids, wave=job.wave, score=job.score)
        with runtime.profiler.operation(job.codelet, context.task_id, evidence) as span:
            result = evaluate_job(context, work, frame, definition, job)
            span.evidence.retrieved_record_ids = [record.record_id for record in result.records]
            return result
    except AnswerAttemptsExhausted as error:
        logging.getLogger(__name__).warning("Omitting exhausted codelet %s: %s", job.codelet, format_error(error))
        return JobResult(validation_failure=format_error(error))


def evaluate_job(context: RoleContext, work: CycleWork, frame: CodeletFrame, definition: CodeletDefinition,
                 job: CodeletJob) -> JobResult:
    """Evaluate the selected concern and collect its percept variants for integration."""
    started = time.perf_counter()
    result = JobResult()
    runtime = cognition_runtime(context.runtime)
    session = role_model(runtime)
    trace_file = session.model.owner.database or context.kernel_data.parent / "percept-conversion.sqlite"
    embedding = runtime.embedding_service.config if runtime.embedding_service is not None else None
    for types in job.percept_types:
        if not types:
            result.unavailable_variants += 1
            continue
        agent_evidence_ids: list[int] = []
        if job.mode == "agent":
            answer = runtime.codelet_agent.execute(context, AgentCodeletJob(
                codelet=definition.name, story=frame.story_text,
                instruction=frame.job_text(definition),
                retrieval_plan=[frame.fill(item) for item in definition.data_aquisation],
                view=frame.view_text(job.view), view_ids=list(job.view_ids), known_ids=list(work.records)))
            agent_evidence_ids = list(answer.evidence_ids)
            prose = answer.recommendation.strip()
            result.records.extend(answer.records)
            result.calls += 1
        elif job.mode == "vignette":
            vignette_request = VignetteRequest.from_cycle(work, job.view_ids)
            compiler = CompilerRuntime(session, trace_file, embedding=embedding)
            reading = consider_partner(compiler, vignette_request)
            if reading is None:
                result.without_partner_cue += 1
                continue
            result.calls += reading.samples
            result.input_tokens += reading.prompt.budget.estimated_tokens
            result.output_tokens += tokens([Turn(Role.Assistant, reading.answer.model_dump_json(exclude_unset=True))])  # pm-lint: allow PM007 -- estimate serialized answer tokens
            if reading.answer.decision == "quiet":
                result.quiet_variants += 1
                continue
            agent_evidence_ids = list(reading.evidence_ids)
            prose = reading.recommendation
        else:
            asked = frame.ask(definition, job)
            prose = complete_prose(context, asked)
            result.calls += 1
            result.input_tokens += tokens(asked)
            result.output_tokens += tokens([Turn(Role.Assistant, prose)])
        evidence = [PerceptEvidence.from_record(work.records[key]) for key in job.view_ids]
        shown_ids = set(job.view_ids)
        retrieved = {record.record_id: record for record in result.records}
        for key in agent_evidence_ids:
            if key not in shown_ids:
                record = retrieved[key] if key in retrieved else work.records[key]
                evidence.append(PerceptEvidence.from_record(record))
                shown_ids.add(key)
        ghost_id = work.request.ghost_id
        request = PerceptRequest(invocation_id=work.request.run_id,
            identity=work.request.identity,
            ghost_id=ghost_id, tick=provisional_tick(work), companion=frame.companion, mechanism=job.codelet,
            recommendation=prose, kinds=tuple(types), targets=frame.targets, evidence=tuple(evidence),
            agent_evidence_ids=tuple(agent_evidence_ids))
        compiler = CompilerRuntime(session, trace_file, embedding=embedding)
        conversion = convert_recommendation(compiler, request)
        if conversion.variant is None:
            result.quiet_variants += 1
        else:
            variant = conversion.variant
            recipe = ResolvedSpec.load(PROMPTS_DIR / "percepts_compact.yaml")
            selected = RenderedInput(invocation_id=work.request.run_id, phase="codelets", scope=job.codelet,
                                     state_revision=request.tick, turns=conversion.prompt.rendered.turns)
            drafts = [variant.recommendation]
            drafts.extend(item.text for item in variant.percepts)
            notes = compact_notes(compiler, selected, recipe, drafts, ghost_id)
            variant.original_text = variant.recommendation
            variant.recommendation = notes[0]
            for percept, note in zip(variant.percepts, notes[1:], strict=True):
                percept.original_text = percept.text
                percept.text = note
                percept.details["content"] = note
            result.calls += compiler.last_accepted_samples
            receipt = compiler.last_accepted_attempt
            if receipt is None or receipt.response is None:
                raise RuntimeError(f"No compact percept receipt for {job.codelet}.")
            if receipt.usage is not None and receipt.usage.prompt_tokens is not None:
                result.input_tokens += receipt.usage.prompt_tokens
            else:
                result.input_tokens += compiler.store.load(receipt.build_id).built.budget.estimated_tokens
            result.output_tokens += tokens([Turn(Role.Assistant, receipt.response)])
            result.variants.append(variant)
        result.calls += conversion.samples
        result.input_tokens += conversion.prompt.budget.estimated_tokens
        result.output_tokens += tokens([Turn(Role.Assistant, conversion.answer.model_dump_json(exclude_unset=True))])  # pm-lint: allow PM007 -- estimate serialized answer tokens
    result.seconds = round(time.perf_counter() - started, 3)
    return result


def echoes(work: CycleWork, embedder: Embedder) -> list[int]:
    """Return the earlier lines that echo a current stimulus, oldest first.

    For each stimulus of an entity group, the candidates are the lines of
    the same entity in the tail of the group's shard (the recent dialogue).
    A line echoes the stimulus when the cosine similarity of their raw
    embeddings reaches the ghost's calibrated threshold. The selector
    reads these lines. A request or a dodge that comes back for the fourth
    time is a pattern across many turns. A model that reads the newest line
    first easily misses it (A19F step 5 replay: boredom rated 0.1).
    """
    found: list[int] = []
    for group in work.state.stimulus_groups:
        if group.key.kind != "entity":
            continue
        entity = int(group.key.ref)
        lines = [record_id for record_id in work.state.workspace.shard(group.key).tail_ids
                 if work.records[record_id].feature_type == "Dialogue" and entity in work.records[record_id].entity_ids]
        if not lines or not group.stimulus_ids:
            continue
        if embedder.index is None or embedder.index.echo_calibration is None:
            raise RuntimeError("Initialize the ghost's echo calibration before selecting codelets.")
        calibration = embedder.index.echo_calibration
        if calibration.profile != embedder.service.config.compiler_profile().identity():
            raise RuntimeError("The codelet encoder differs from the calibrated memory encoder.")
        embedder.prefetch_records([*lines, *group.stimulus_ids])
        for stimulus_id in group.stimulus_ids:
            found.extend(record_id for record_id in lines
                         if record_id != stimulus_id
                         and cosine(embedder.record(stimulus_id), embedder.record(record_id)) >= calibration.threshold)
    return list(dict.fromkeys(found))


def select(context: RoleContext, work: CycleWork, frame: CodeletFrame, candidates: list[CodeletDefinition],
           echo_ids: list[int]) -> CodeletRatings:
    """Ask the selector to rate the candidates for this moment of the story.

    Port of ``AgentSelectCodelets``. A rating for a name outside the
    candidates is discarded. A candidate without
    a rating gets nothing. ``echo_ids`` are the earlier lines that echo the
    newest line (:func:`echoes`). The prompt lists them with their count.
    """
    names = {item.name for item in candidates}
    listing = "\n".join(f"- {item.name}: {frame.fill(item.description)}" for item in candidates)
    lines = render_story(work.records, echo_ids, with_id=False)
    echo = frame.fill(frame.prompts.echo_template).format(count=len(echo_ids), lines=lines) if echo_ids else ""
    text = format_content(frame.fill(frame.prompts.selector_template), CodeletSelectionTemplateValues(
        candidates=listing,
        echoes=echo)).text.strip()

    return optional_answer(context, frame.story.ask_with_shared_evidence(text), CheckedCodeletRatings,
                           validation_context=CodeletRatingCheck(names=frozenset(names))) or CodeletRatings()


def enter(work: CycleWork, embedder: Embedder | StoredVectors, *, record_id: int, codelet: str, content: str, activation: float,
          valence: float, salience: float, shard: ShardKey) -> None:
    """Add one new percept or recommendation record to the CSM under its pending id."""
    tick = provisional_tick(work)
    work.records[record_id] = RecordView(record_id=record_id, kind="CodeletPercept", record_class="CodeletPercept",
                                         source=codelet, content=content, timestamp=work.request.cycle_time)
    work.state.csm.add_or_boost(SituationalItem(
        record_id=record_id, entered_tick=tick, last_boost_tick=tick, activation=activation,
        valence=valence, salience=salience, shard_hint=shard), codelet, embedder.comparison_vectors(work.state.csm, record_id))


def appraise_variant(work: CycleWork, variant: CodeletVariant) -> float:
    """Apply mini-appraisals before CSM insertion. Return the recommendation's initial activation."""
    bias = compute_attention_bias(work.state.mental_state)
    entity = partner_entity(work)
    for percept in variant.percepts:
        appraisal_state, delta = percept_affect(work.state.mental_state, percept.appraisal_general,
                                               percept.appraisal_social, entity_id=entity)
        percept.appraisal_vec = appraisal_state.to_list()
        percept.delta_vec = delta
        percept.activation = round(affect_term(percept.valence, percept.salience, bias), 4)
    count = len(variant.percepts)
    variant.salience = round(math.fsum(item.salience for item in variant.percepts) / count, 4)
    variant.valence = round(math.fsum(item.valence for item in variant.percepts) / count, 4)
    variant.recommendation_vec = [math.fsum(values) / count for values in zip(*(item.appraisal_vec for item in variant.percepts))]
    variant.recommendation_delta_vec = [math.fsum(values) for values in zip(*(item.delta_vec for item in variant.percepts))]
    return round(affect_term(variant.valence, variant.salience, bias), 4)


def integrate(work: CycleWork, embedder: Embedder | StoredVectors, definition: CodeletDefinition, job: CodeletJob,
              result: JobResult, codelets: CodeletsResult) -> None:
    """Apply one codelet run to the cycle. Runs in the phase thread, in run order.

    For each variant: mini-appraise each percept, enter the percepts and the
    recommendation into the CSM, and endorse the records that the variant is
    about. Mark the codelet as fired. The wave's boosts follow in
    :func:`apply_wave_boosts` after every recipient has consumed its earlier precursors.
    """
    if result.validation_failure:
        codelets.runs.append(CodeletRun(codelet=job.codelet, mode=job.mode, wave=job.wave, score=job.score,
            status="rejected", reason=result.validation_failure, view_ids=job.view_ids, precursor_ids=job.precursor_ids))
        return
    state = work.state
    tick = provisional_tick(work)
    for record in result.records:
        work.records.setdefault(record.record_id, record)
    produced: list[int] = []
    for variant in result.variants:
        activation = appraise_variant(work, variant)
        for percept in variant.percepts:
            percept.record_id = work.allocate_pending_id()
            enter(work, embedder, record_id=percept.record_id, codelet=definition.name, content=percept.text,
                  activation=percept.activation, valence=percept.valence, salience=percept.salience,
                  shard=variant.target_shard)
            produced.append(percept.record_id)
        variant.recommendation_id = work.allocate_pending_id()
        enter(work, embedder, record_id=variant.recommendation_id, codelet=definition.name,
              content=variant.recommendation, activation=activation,
              valence=variant.valence, salience=variant.salience, shard=variant.target_shard)
        produced.append(variant.recommendation_id)
        for record_id in variant.about_ids:
            state.csm.add_or_boost(SituationalItem(record_id=record_id, entered_tick=tick, last_boost_tick=tick,
                                                   activation=CSM_SELECTED_MEMORY_ACTIVATION),
                                   definition.name, embedder.comparison_vectors(state.csm, record_id))
    mark_fired(state.codelets.runtime(definition.name), tick, produced)
    if produced:
        codelets.outputs.append(CodeletOutput(codelet=definition.name, mode=job.mode, wave=job.wave,
                                              variants=result.variants))
        status = "ran"
    elif result.quiet_variants:
        status = "quiet"
    elif result.unavailable_variants or result.without_partner_cue:
        status = "unavailable"
    else:
        raise RuntimeError(f"No recorded conversion decision for {job.codelet}.")
    reason = (f"{len(result.variants)} active, {result.quiet_variants} quiet, "
              f"{result.unavailable_variants} without eligible kinds")
    if result.without_partner_cue:
        reason += f", {result.without_partner_cue} without new partner speech"
    codelets.runs.append(CodeletRun(codelet=definition.name, mode=job.mode, wave=job.wave, reason=reason,
                                    status=status, score=job.score, view_ids=job.view_ids,
                                    precursor_ids=job.precursor_ids, calls=result.calls, seconds=result.seconds))
    codelets.cost.llm_calls += result.calls
    codelets.cost.input_tokens_estimate += result.input_tokens
    codelets.cost.output_tokens_estimate += result.output_tokens
    codelets.cost.seconds = round(codelets.cost.seconds + result.seconds, 3)


def apply_wave_boosts(registry: CodeletRegistryState, codelets: CodeletsResult, wave: int, registered: set[str]) -> None:
    """Deliver boosts once at the end of the wave, before scoring the next one.

    All jobs in the wave read their views before any of them fired. Applying
    a boost earlier would let a simultaneous recipient clear unseen precursors
    in ``mark_fired``. Only runs that produced percepts appear in ``outputs``.
    """
    for output in codelets.outputs:
        if output.wave != wave:
            continue
        source = registry.runtime(output.codelet)
        for boost in pathway_boosts(output.codelet, registered):
            boost.precursor_ids = list(source.last_percept_ids)
            apply_pathway_boost(registry, boost)
            codelets.pathway_boosts.append(boost)


def collect(context: RoleContext, work: CycleWork, prompts: PhasePrompts) -> CodeletsResult:
    """Score, select, and run the codelets of one cycle. Change the CSM and the codelet state."""
    request = work.request
    loaded = load_definitions(request.codelet_definitions or None)
    definitions = loaded.by_name()
    registered = set(definitions)
    has_partner_speech = bool(new_partner_speech_ids(request))
    eligible = [name for name, definition in definitions.items()
                if definition.mode() != "vignette" or has_partner_speech]
    codelets = CodeletsResult(definitions_version=loaded.definitions.version, definitions_digest=loaded.digest,
                              budget=work.triage.codelet_budget)
    if not eligible:
        return codelets
    session = role_model(context.runtime)
    story = StoryPrefix(work, settings=session.render_settings(),
                        capture_settings=session.capture_settings("main-cognition"))
    frame = CodeletFrame(story, prompts)
    embedder = Embedder(context, work.records)
    rng = random.Random(f"{request.run_id}:codelets")
    registry = work.state.codelets
    stimulus_kinds = [item.kind for item in request.stimuli]
    situation = embedder.text(render_story(
        work.records, [*request.recent_dialogue_ids[-4:], *(item.knoxel_id for item in request.stimuli)],
        with_id=False) or "(nothing happens)")
    vectors = embedder.prefetch(definitions[name].signature_text(frame.companion, frame.entity) for name in eligible)
    signatures = {name: vectors[definitions[name].signature_text(frame.companion, frame.entity)] for name in eligible}

    codelets.ranking_seed = f"{request.run_id}:codelet-rank"
    similarities = {name: cosine(signatures[name], situation) for name in eligible}
    competition = CodeletCompetition.prepare(definitions, stimulus_kinds, work.state.mental_state,
                                              similarities, codelets.ranking_seed)  # pm-lint: allow PM005 -- cosine by name
    codelets.scores = competition.rank(registry, eligible, codelets.budget)
    candidates = [definitions[item.codelet] for item in codelets.scores[:CODELET_SELECTOR_CANDIDATES]]
    codelets.echo_ids = echoes(work, embedder)
    answer = select(context, work, frame, candidates, codelets.echo_ids)
    codelets.patterns = answer.patterns
    for candidate in candidates:
        codelets.ratings[candidate.name] = answer.ratings.get(candidate.name, 0.0)
    codelets.cost.llm_calls += 1
    for name, rating in codelets.ratings.items():
        add_rating(registry.runtime(name), rating)

    ran: list[str] = []
    bias = compute_attention_bias(work.state.mental_state)
    for wave, size in enumerate(wave_sizes(codelets.budget, CODELET_WAVES), start=1):
        waiting = [name for name in eligible if name not in ran]
        chosen = competition.rank(registry, waiting, codelets.budget)[:size]
        embedder.prefetch_records(work.state.csm.items)
        jobs: list[CodeletJob] = []
        for item in chosen:
            definition = definitions[item.codelet]
            precursors = list(registry.runtime(item.codelet).precursor_ids)
            snapshot_evidence = SnapshotEvidence(
                vectors={record_id: embedder.record(record_id) for record_id in work.state.csm.items},
                token_costs={record_id: story_tokens(story_line(work.records[record_id], with_id=True))
                             for record_id in work.state.csm.items})
            snapshot_settings = SnapshotSelectionSettings(bias[0], bias[1], CODELET_VIEW_TOKENS, frozenset(precursors))
            view_ids = work.state.csm.snapshot_for(signatures[item.codelet], snapshot_evidence, snapshot_settings, rng)
            jobs.append(CodeletJob(
                codelet=item.codelet, mode=definition.mode(), wave=wave, score=item.score,
                view_ids=view_ids, view=render_story(work.records, view_ids, with_id=True) or EMPTY_VIEW,
                precursor_ids=precursors,
                percept_types=[sample_percept_types(definition.families, CODELET_PERCEPT_TYPES,
                                                    CODELET_PERCEPT_TEMPERATURE, rng)
                               for _ in range(CODELET_OUTPUT_VARIANTS)]))
        session = role_model(context.runtime)
        if session.model.connection.disable_threading:
            results = [execute(context, work, frame, definitions[job.codelet], job) for job in jobs]
        else:
            with ThreadPoolExecutor(max_workers=CODELET_WORKERS) as executor:
                futures = [executor.submit(copy_context().run, execute, context, work, frame, definitions[job.codelet], job) for job in jobs]
                results = wait_model_futures(futures, session.cancel)
        for job, result in zip(jobs, results, strict=True):
            integrate(work, embedder, definitions[job.codelet], job, result, codelets)
            ran.append(job.codelet)
        apply_wave_boosts(registry, codelets, wave, registered)
    return codelets


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    result = collect(context, work, phase_prompts("codelets"))
    work.codelets = result
    percepts = sum(len(variant.percepts) for output in result.outputs for variant in output.variants)
    waves = max((run.wave for run in result.runs), default=0)
    work.receipt("codelets", f"ran {len(result.runs)} of budget {result.budget} codelets in {waves} waves "
                             f"({', '.join(run.codelet for run in result.runs) or 'none'}), {percepts} percepts, "
                             f"{result.cost.llm_calls} model calls")
    return work


__all__ = [
    "CodeletFrame",
    "CodeletJob",
    "EMPTY_VIEW",
    "JobResult",
    "RECOMMENDATION",
    "apply_wave_boosts",
    "collect",
    "echoes",
    "enter",
    "execute",
    "integrate",
    "run",
    "select",
]
