"""Typed request, ontology, and report boundary for Story dialogue.

Model output and the fixed situation enter Pydantic once, at the edge. Invalid
input raises immediately; no empty default conceals a missing field. These
models are plain data and perform no I/O.
Runtime ownership is described in [the Story host overview][workflows.dialogue_story.host].
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, NotRequired

from pm.records.media import IMAGE_TAG, RecordImage
from pm.llm.generation import GenerationSettings
from pydantic import BaseModel, ConfigDict, Field, with_config
from pm.context_render.budget import SelectionReceipt
from pm.context_render.identity import IdentityContext
from pm.memory.dependencies import SourceDependency
from pm.memory.reconsolidation.assessment import StoryHistoryObservation
from workflows.public_speech.public_context import DialogueTurn, MemoryLaneTemplate, PublicContext, ShardStoryLine, TimeTemplates
from workflows.public_speech.story_rendering import DialogueTemplates
from workflows.public_speech.speech_review import SpeechReview


@with_config(ConfigDict(extra="forbid"))
class StoryPrompts(TimeTemplates, DialogueTemplates):
    """The existing YAML prompt configuration, validated when it is loaded."""

    system_prompt: str
    context_start: str
    character_title: str
    architecture_title: str
    architecture_text: str
    abilities_title: str
    ontology_title: str
    time_title: str
    shards_title: str
    shards_note: str
    memory_lanes: list[MemoryLaneTemplate]
    memories_note: str
    goals_title: str
    inner_title: str
    inner_feelings: str
    inner_regulation: dict[str, str]
    inner_mind: str
    inner_intent: str
    presentation: dict[str, str]
    tasks_title: str
    context_end: str
    continue_directive: str
    story_instruction: str
    # Archived recipes contain these fields. The host now appends only typed director notes.
    regeneration_title: NotRequired[str]
    reply_prefix: str
    empty_completion_recovery: NotRequired[str]
    rejected_reply_recovery: NotRequired[str]
    generation: NotRequired[GenerationSettings]


class StorySituation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "operator"
    now: str = ""
    current_user_message: str
    workspace: str = ""
    prior_dialogue: list[DialogueTurn] = Field(default_factory=list[DialogueTurn])


class StoryGuidance(BaseModel):
    """Accepted main guidance anchored to the evidence it actually observed.

    Later dialogue follows this frame in the prompt. Rebuilding a fast-path
    prompt must not move the frame past the speech that already used it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tick_id: int
    through_record_id: int = Field(description="Highest allocated record in the main cycle's frozen input view.")
    later_ids: frozenset[int] | None = Field(default=None,
        description="Sources committed after that view and visible at selection. Older captures omit this field.")
    observed_at_utc: datetime
    shard_story: str
    shard_story_ids: tuple[int, ...] = ()
    shard_lines: tuple[ShardStoryLine, ...] = ()
    workspace: str
    feelings: str
    regulation: str
    goals: tuple[str, ...]
    selected_action: str
    sources: tuple[SourceDependency, ...] = Field(description="Exact historical meanings; no current-head authority.")

    def with_workspace_lines(self, lines: tuple[ShardStoryLine, ...]) -> StoryGuidance:
        """Fit only background from this frame, never transplanting a more recent workspace."""
        return StoryGuidance(tick_id=self.tick_id, through_record_id=self.through_record_id, later_ids=self.later_ids,
            observed_at_utc=self.observed_at_utc, workspace=self.workspace,
            shard_story="\n".join(line.text for line in lines), shard_lines=lines,
            shard_story_ids=tuple(line.record_id for line in lines),
            feelings=self.feelings, regulation=self.regulation, goals=self.goals,
            selected_action=self.selected_action, sources=self.sources)


class StoryRequest(BaseModel):
    """The fixed situation plus the selected context for one Story generation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pm.story-request.v1"] = "pm.story-request.v1"
    images: tuple[RecordImage, ...] = Field(default_factory=tuple)
    companion_name: str = Field(min_length=1)
    partner_name: str = Field(min_length=1)
    character_card_story: str
    identity: IdentityContext | None = Field(default=None,
        description="Identity evidence available to the trial grader at this reply's original capture.")
    supported_capabilities: list[str] = Field(default_factory=list)
    unsupported_capabilities: list[str] = Field(default_factory=list)
    capability_notes: list[str] = Field(default_factory=list)
    # ISO UTC time of this generation. The prompt renders it and the gap
    # since the last prior turn in plain words.
    now: str = ""
    prior_dialogue: list[DialogueTurn] = Field(default_factory=list[DialogueTurn])
    current_user_message: str
    current_message_id: int | None = None
    current_message_speaker: str | None = Field(default=None, min_length=1, description="Actual speaker of the newest accepted utterance.")
    current_message_timestamp: str | None = Field(default=None, description="Original world time of the accepted input.")
    opening_reference_ids: tuple[int, ...] = Field(default=(), description="Stable facts and self-narratives in the authorized evidence.")
    # Accepted feelings in words, for example "strong fear and mild guilt".
    feelings: str = ""
    regulation: str = ""
    goals: list[str] = Field(default_factory=list)
    # Plain memory lines. Used only when no public context is supplied.
    memories: list[str] = Field(default_factory=list)
    workspace: str = ""
    selected_action: str = ""
    workflow_deferred: bool = False
    guidance: StoryGuidance | None = Field(default=None,
        description="Historical main context, rendered once before subsequent conversation.")
    minecraft_death_record_id: int | None = Field(default=None, description="World event that recorded a death after the guiding main cycle.")
    public_context: PublicContext | None = None
    input_budget_tokens: int | None = Field(default=None, gt=0, description="Conservative ceiling for the complete rendered prompt, when supplied by the runtime.")
    required_evidence_ids: tuple[int, ...] = Field(default=(), description="Evidence the reviewer must retain because it was supplied to speech generation.")

    @property
    def pending_work(self) -> str:
        """Recover the private proposal without turning its words into a media grant."""
        if self.public_context is not None and self.public_context.deferred_action:
            return IMAGE_TAG.sub("[picture reference]", self.public_context.deferred_action)
        if self.workflow_deferred:
            # Earlier Story captures saved only the split between work and speech.
            return "The proposed work in this exchange"
        return ""


def _unseeded(value: int | None) -> bool:
    return value is None


class StoryReplayRequest(BaseModel):
    """Run one frozen Story request with an explicit trial copy of its prompt settings."""

    model_config = ConfigDict(extra="forbid")
    request: StoryRequest
    prompts: StoryPrompts
    study_seed: int | None = Field(default=None, ge=0, lt=2**31, exclude_if=_unseeded)  # pm-lint: allow PM003 -- preserve existing replay payloads


class OntologyViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    reason: str
    match: str


class OntologyVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    accepted: bool
    violations: list[OntologyViolation] = Field(default_factory=list[OntologyViolation])
    facts_checked: int = 0
    fact_conflicts: list[str] = Field(default_factory=list)


class StoryAttempt(BaseModel):
    """One completion layout, its output error, and its optional speech review."""

    model_config = ConfigDict(extra="forbid")

    raw_completion: str
    candidate: str
    review: SpeechReview | None = None
    avoid: str = ""
    blocked: bool = False
    message_roles: list[str] = Field(default_factory=list)
    rendered_image_ids: tuple[str, ...] = Field(default=(),
        description="Original image IDs in the fitted writer call, in provider order.")
    rendered_image_sizes: dict[str, int] = Field(default_factory=dict[str, int],  # pm-lint: allow PM004 -- original ID to displayed size
        description="Longest displayed edge in pixels per original image ID, including any downsampling.")
    generation_error: str = ""
    history_observation: StoryHistoryObservation | None = Field(default=None,
        description="Temporal coverage measured on this generation attempt, before speech review.")
    context_selection: SelectionReceipt | None = Field(default=None, description="Actual optional memory selection for this completion, including repair turns.")
    review_context_selection: SelectionReceipt | None = Field(default=None, description="Actual optional memory selection for the review layout and complete generated draft.")


class StoryReport(BaseModel):
    """Everything a reviewer needs to audit one generation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pm.story-report.v1"] = "pm.story-report.v1"
    companion_name: str
    message_roles: list[str]
    reply_prefix: str
    raw_completion: str
    candidate: str
    accepted: bool
    ontology: OntologyVerdict
    attempts: list[StoryAttempt] = Field(default_factory=list[StoryAttempt])
    # The accepted draft's review and its reason.
    speech_review: SpeechReview | None = None
    review_reason: str = ""


class StoryQualityScore(BaseModel):
    """One evaluator result over a saved candidate. Reads artifacts only."""

    model_config = ConfigDict(extra="forbid")

    scale: Literal[-1, 0, 1]
    immersive: Literal[-1, 0, 1]
    voice: Literal[-1, 0, 1]
    grounded: Literal[-1, 0, 1]
    reason: str = Field(min_length=1)


class StoryTrialResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trial: int
    run_id: str
    accepted: bool
    candidate: str
    ontology: OntologyVerdict
    report_path: str


__all__ = [
    "DialogueTurn",
    "StoryAttempt",
    "StoryRequest",
    "OntologyViolation",
    "OntologyVerdict",
    "StoryReport",
    "StoryQualityScore",
    "StoryTrialResult",
]
