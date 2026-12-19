"""Ground a private theory-of-mind vignette in a new partner utterance.

The cycle already retrieved memories and assembled a mind view. Offer those
rows as optional background, preserving attribution. Only the new speech can
trigger a reading. The model supplies one possibility and a possible response
or stays quiet. The ordinary percept conversion and attention stages decide
what, if anything, subsequently enters the global workspace.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.compiler import BuildSnapshot, BuiltPrompt, Candidate, ResolvedSpec, TaskContract
from pm.context_render.identity import IdentityContext
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.story import RecordView
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.records.media import IMAGE_TAG, RecordImage
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork, provisional_tick
from workflows.main_cognition.percept_conversion import NonEmptyText, PerceptEvidence


VIGNETTE_SPEC = Path(__file__).with_name("vignette.yaml")
VIGNETTE_TASK = TaskContract(prompt_id="tom_vignette", contract_version="1",
    required_sources=("frame", "speech"), optional_sources=("background",), citation_fields=())


def attributed_evidence(record: RecordView) -> PerceptEvidence:
    row = PerceptEvidence.from_record(record)
    kind = record.feature_type or record.category or record.kind
    row.story = f"{kind} | {row.story}"
    return row


def new_partner_speech_ids(request: CycleRequest) -> list[int]:
    """Resolve the current observed utterances before granting a codelet slot."""
    observed = set(request.observed_stimulus_ids)
    result: list[int] = []
    for stimulus in request.stimuli:
        if stimulus.kind != "user.input" or stimulus.knoxel_id not in observed:
            continue
        if stimulus.entity_id is None and stimulus.source != "user_input":
            continue
        if stimulus.entity_id is not None and stimulus.entity_id == request.self_entity_id:
            continue
        result.append(stimulus.knoxel_id)
    return list(dict.fromkeys(result))


class VignetteRequest(BaseModel):
    """The precise evidence available before the private inference."""

    identity: IdentityContext | None = None
    invocation_id: NonEmptyText
    ghost_id: NonEmptyText
    tick: int
    companion: NonEmptyText
    feeling: str
    speech: tuple[PerceptEvidence, ...]
    background: tuple[PerceptEvidence, ...]
    images: tuple[RecordImage, ...] = ()

    @classmethod
    def from_cycle(cls, work: CycleWork, view_ids: list[int]) -> Self:
        request = work.request
        speech = {key: attributed_evidence(work.records[key]) for key in new_partner_speech_ids(request)}
        background: list[PerceptEvidence] = []
        if speech:
            memory_ids = [memory.knoxel_id for memory in work.selected_memories]
            authorized = dict.fromkeys([*request.recent_dialogue_ids, *memory_ids, *view_ids])
            for record_id in authorized:
                if record_id not in speech:
                    background.append(attributed_evidence(work.records[record_id]))
        image_ids = {match.group(1) for row in [*speech.values(), *background] for match in IMAGE_TAG.finditer(row.story)}
        ghost_id = str(request.self_entity_id) if request.self_entity_id is not None else "unidentified"
        return cls(invocation_id=request.run_id, ghost_id=ghost_id, tick=provisional_tick(work),
            companion=request.companion_name, identity=request.identity, feeling=work.affect.felt or work.state_summary,
            speech=tuple(speech.values()), background=tuple(background),
            images=tuple(image for image in request.images if image.id in image_ids))

    def snapshot(self) -> BuildSnapshot:
        frame = (
            f"Private viewpoint: {self.companion}. Current feeling: {self.feeling or '(unrecorded)'}.\n"
            'Return {"decision":"quiet"} if a reading would add nothing to the next move. '
            'Otherwise return {"decision":"active","possibility":"The dare may be an invitation.",'
            '"move":"Taking it literally would keep the game going.","sources":["S1"]}. '
            "Write one short, complete sentence in each field. Describe the interpretation as a possibility "
            "and the companion's response as a choice still open. "
            "Cite the new speech that supports the reading and any background actually used. "
            "When there is only one new line, its citation is automatic."
        )
        candidates = [Candidate(key="frame", source="frame", required=True, identity=self.identity, turn=Turn(Role.User, frame))]
        catalog = ImageCatalog(self.images)
        for source, prefix, rows in (("background", "B", self.background), ("speech", "S", self.speech)):
            for index, row in enumerate(rows, start=1):
                label = f"{prefix}{index}"
                text = f"[{label}] {source} | {row.story}"
                turn = resolve_media([Turn(Role.User, text)], catalog)[0]
                candidates.append(Candidate(key=label, source=source, event_time=row.time,
                    required=source == "speech", turn=turn))
        return BuildSnapshot(invocation_id=self.invocation_id, phase="codelets", state_revision=self.tick,
            scope=f"private mind of {self.companion}", candidates=tuple(candidates),
            query="\n".join(row.story for row in self.speech))


class VignetteChoices(BaseModel):
    speech_ids: dict[str, int]  # pm-lint: allow PM004 -- fitted source labels resolve to durable or provisional IDs
    background_ids: dict[str, int]  # pm-lint: allow PM004 -- fitted source labels resolve to durable or provisional IDs


class VignetteAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["active", "quiet"]
    possibility: NonEmptyText | None = None
    move: NonEmptyText | None = None
    sources: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_reading(self, info: ValidationInfo) -> Self:
        choices = info.context
        if not isinstance(choices, VignetteChoices):
            raise TypeError("VignetteAnswer requires the displayed VignetteChoices.")
        if self.decision == "quiet":
            if self.possibility or self.move or self.sources:
                raise ValueError("A quiet reading has no possibility, move or sources.")
            return self
        if not self.possibility or not self.move:
            raise ValueError("An active reading needs both a possibility and a move.")
        if set(self.sources).difference(choices.speech_ids, choices.background_ids):
            raise ValueError("Cite only source labels displayed for this reading.")
        if len(choices.speech_ids) == 1:
            self.sources = tuple(dict.fromkeys([*choices.speech_ids, *self.sources]))
        elif not choices.speech_ids.keys() & set(self.sources):
            raise ValueError("Cite at least one new S line supporting the reading.")
        return self


@dataclass(frozen=True, slots=True)
class VignetteResult:
    prompt: BuiltPrompt
    answer: VignetteAnswer
    recommendation: str
    evidence_ids: tuple[int, ...]
    samples: int


def consider_partner(runtime: CompilerRuntime, request: VignetteRequest, recipe: ResolvedSpec | None = None,
                     *, seed: int | None = None, max_attempts: int | None = None) -> VignetteResult | None:
    """Return None before inference when this cycle offers no new partner cue."""
    if not request.speech:
        return None
    generation = GenerationSettings(temperature=Sampler.TempInstruct).with_default_effort(
        runtime.session.model.connection.io.reasoning_effort)
    binding = runtime.bind(VIGNETTE_TASK.prompt_id, VignetteAnswer, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(VIGNETTE_TASK, ResolvedSpec.load(VIGNETTE_SPEC), binding, request.ghost_id)
    else:
        plan = runtime.candidate_plan(VIGNETTE_TASK, recipe, binding)
    prompt = runtime.build(plan, request.snapshot())
    runtime.record_input(prompt, request)
    visible = {item.key for item in prompt.decisions if item.included}
    speech_ids = {f"S{i}": row.record_id for i, row in enumerate(request.speech, 1)}
    if not speech_ids.keys() <= visible:
        raise ValueError("The fitted vignette lost a required current partner utterance.")
    background_ids = {f"B{i}": row.record_id for i, row in enumerate(request.background, 1) if f"B{i}" in visible}
    choices = VignetteChoices(speech_ids=speech_ids, background_ids=background_ids)
    answer = runtime.complete(prompt, VignetteAnswer, choices, include_failed_output=True, max_attempts=max_attempts,
        max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
    if answer.possibility is None or answer.move is None:
        return VignetteResult(prompt, answer, "", (), runtime.last_accepted_samples)
    recommendation = (f"{request.companion}'s private reading: {answer.possibility} "
                      f"Possible next move: {answer.move}")
    references = speech_ids | background_ids
    return VignetteResult(prompt, answer, recommendation, tuple(dict.fromkeys(references[label] for label in answer.sources)),
                          runtime.last_accepted_samples)
