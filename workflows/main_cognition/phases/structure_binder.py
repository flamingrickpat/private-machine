"""Freeze a fitted CSM view, ask for meaningful groups, and resolve them for attention.

The compiler journal retains the exact request, member labels, recipe, wire
messages and repair attempts. A replay uses the same bind method on that input.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, model_validator

from pm.constants import STRUCTURE_BINDER_MAX
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.identity import IdentityContext
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.story import TimedStoryRecord, render_story, story_line
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from pm.records.codelet_records import StructureRelation
from pm.records.media import RecordImage, image_ids
from pm.records.workspace import SELF_SHARD, ShardKey
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.schemas import BinderDisposition, BinderReceipt, StructureDraft
from workflows.main_cognition.story_prefix import resolve_target, shard_label

SPEC = Path(__file__).with_name("prompts") / "structures.yaml"
CONTRACT = TaskContract(prompt_id="structure_binder", contract_version="1",
    required_sources=("frame", "rules", "stimuli"), optional_sources=("broadcasts", "members"), citation_fields=())
BINDER = CONTRACT.prompt_id
Words = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BinderMember(BaseModel):
    label: str
    record_id: int
    story: str
    activation: float
    valence: float | None
    salience: float | None


class BinderInput(BaseModel):
    identity: IdentityContext | None = None
    invocation: str
    ghost: str
    tick: int
    frame: str
    stimuli: str
    broadcasts: tuple[str, ...]
    members: tuple[BinderMember, ...]
    targets: dict[str, ShardKey]  # pm-lint: allow PM004 -- authorized shard labels map to fragment identities
    images: tuple[RecordImage, ...] = ()

    @classmethod
    def from_cycle(cls, work: CycleWork, view_ids: list[int]) -> Self:
        request = work.request
        targets = {"self": SELF_SHARD}
        for group in work.state.stimulus_groups:
            targets[shard_label(group.key, request)] = group.key
        timed: list[TimedStoryRecord] = []
        for record_id in set(view_ids):
            view = work.records[record_id]
            timed.append(TimedStoryRecord(view.timestamp or datetime.max, record_id, view))
        members: list[BinderMember] = []
        for index, row in enumerate(sorted(timed), start=1):
            item = work.state.csm.items[row.view.record_id]
            members.append(BinderMember(label=f"M{index}", record_id=row.view.record_id,
                story=story_line(row.view, with_id=False), activation=item.activation,
                valence=item.valence, salience=item.salience))
        stimuli = render_story(work.records, [s.knoxel_id for s in request.stimuli], with_id=False)
        frame = f"{request.companion_name}'s private attention."
        if request.identity is None:
            frame += f" Partner: {request.user_name}.\n{request.character_card}"
        if work.affect.felt or work.state_summary:
            frame += "\nCurrent feeling: " + (work.affect.felt or work.state_summary)
        broadcasts = tuple(b.summary for b in work.state.broadcasts if b.summary.strip())
        # Freeze only media cited by this binding task. A later replay has no live cycle to consult.
        texts = (frame, stimuli, *broadcasts, *(member.story for member in members))
        cited = {image_id for text in texts for image_id in image_ids(text)}
        return cls(invocation=request.run_id, ghost=str(request.self_entity_id) if request.self_entity_id else "unidentified",
            tick=work.state.tick_id, frame=frame, identity=request.identity, stimuli=stimuli,
            broadcasts=broadcasts, images=tuple(image for image in request.images if image.id in cited),
            members=tuple(members), targets=targets)  # pm-lint: allow PM005 -- frozen shard-label map

    def snapshot(self) -> BuildSnapshot:
        rules = (f"Choose zero to {STRUCTURE_BINDER_MAX} groups. Only the displayed M labels are eligible. "
                 f"Target shards: {', '.join(self.targets)}. Keep each relationship in its own shard. "
                 'Return only JSON in this shape, substituting your own evidence and target: '
                 '{"structures":[{"members":["M3","M7"],"theme":"short name",'
                 '"reason":"What M3 and M7 each contribute and why it matters now.",'
                 '"target":"self","relations":[{"source":1,"relation":"contradicts","target":2}]}]}. '
                 'Use at least two distinct displayed label strings per group. Put evidence in reason. '
                 'Use one listed target per group. Omit relations unless useful. Each link uses two different '
                 'positions in that group, counted from 1 in members order. Use only the keys shown. '
                 'When no group earns attention, return {"structures":[]}.')
        catalog = ImageCatalog(self.images)

        def render(role: Role, text: str) -> Turn:
            # Each option must be self-contained. Fitting can omit another member with the same image.
            turn, = resolve_media((Turn(role, text),), catalog)
            return turn

        role = Role.User if self.identity is not None else Role.System
        candidates = [
            Candidate(key="identity", source="frame", required=True, identity=self.identity, turn=render(role, self.frame)),
            Candidate(key="rules", source="rules", required=True, turn=Turn(Role.User, rules)),
            Candidate(key="stimulus", source="stimuli", required=True,
                turn=render(Role.User, "Current stimulus (context only):\n" + (self.stimuli or "(none)"))),
        ]
        for number, summary in enumerate(self.broadcasts, start=1):
            candidates.append(Candidate(key=f"broadcast-{number}", source="broadcasts", salience=0.1,
                turn=render(Role.User, f"Earlier private broadcast {number} (context only): {summary}")))
        for member in self.members:
            # The durable or pending ID lives in this frozen BinderInput. The compiler key is the
            # local option identity; a broadcast or a number within its text cannot confer membership.
            candidates.append(Candidate(key=member.label, source="members", salience=member.activation,
                turn=render(Role.User, f"{member.label} | {member.story}")))
        return BuildSnapshot(invocation_id=self.invocation, phase=BINDER, state_revision=self.tick,
            scope=f"ghost:{self.ghost}", query=self.stimuli, candidates=tuple(candidates))


class MemberGrant(BaseModel):
    labels: frozenset[str]


class GroupRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: int = Field(ge=1)
    relation: Words
    target: int = Field(ge=1)


class BindingGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    members: list[str] = Field(min_length=2)
    theme: Words
    reason: Words
    target: Words
    relations: list[GroupRelation] = Field(default_factory=list[GroupRelation])


class BinderAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    structures: list[BindingGroup] = Field(max_length=STRUCTURE_BINDER_MAX)

    @model_validator(mode="after")
    def check_members(self, info: ValidationInfo) -> Self:
        grant = info.context
        if not isinstance(grant, MemberGrant):
            raise TypeError("Binding requires the fitted member grant.")
        for group in self.structures:
            labels = set(group.members)
            if len(labels) != len(group.members) or not labels <= grant.labels:
                raise ValueError(f"Use distinct members from the fitted options: {', '.join(sorted(grant.labels))}.")
            for edge in group.relations:
                if max(edge.source, edge.target) > len(group.members) or edge.source == edge.target:
                    raise ValueError(f"Link different positions in this group, from 1 to {len(group.members)}.")
        return self


class BindingResult(BaseModel):
    receipt: BinderReceipt
    structures: list[StructureDraft] = Field(default_factory=list[StructureDraft])


class StructureBinder:
    def __init__(self, runtime: CompilerRuntime) -> None:
        self.runtime = runtime

    def bind(self, request: BinderInput, *, candidate: ResolvedSpec | None = None,
             seed: int | None = None) -> BindingResult:
        member_ids = tuple(member.record_id for member in request.members)
        if len(set(member_ids)) != len(member_ids):
            raise ValueError("Binder input repeats a record identity.")
        if len(member_ids) < 2:
            return BindingResult(receipt=BinderReceipt(disposition=BinderDisposition.InsufficientMembers,
                displayed_ids=member_ids))

        settings = GenerationSettings(response_format=ResponseFormat(type="json_object"))
        binding = self.runtime.bind(BINDER, BinderAnswer, settings, seed=seed)
        if candidate is None:
            plan = self.runtime.pin(CONTRACT, ResolvedSpec.load(SPEC), binding, request.ghost)
        else:
            plan = self.runtime.candidate_plan(CONTRACT, candidate, binding)
        built = self.runtime.build(plan, request.snapshot())
        self.runtime.record_input(built, request)
        displayed = set(built.presentation.displayed_keys)
        members = {member.label: member for member in request.members if member.label in displayed}
        fitted_ids = tuple(member.record_id for member in members.values())
        if len(fitted_ids) < 2:
            return BindingResult(receipt=BinderReceipt(disposition=BinderDisposition.InsufficientMembers,
                build_id=built.build_id, displayed_ids=fitted_ids))
        grant = MemberGrant(labels=frozenset(members.keys()))
        try:
            answer = self.runtime.complete(built, BinderAnswer, grant, include_failed_output=True,
                max_attempts_before_disable_thinking=self.runtime.session.model.connection.io.max_attempts_before_disable_thinking)
        except AnswerAttemptsExhausted as error:
            logging.getLogger(__name__).warning("Omitting exhausted binder build %s: %s", built.build_id, error)
            return BindingResult(receipt=BinderReceipt(disposition=BinderDisposition.Exhausted,
                build_id=built.build_id, attempt_id=self.runtime.last_attempt_id, displayed_ids=fitted_ids))

        drafts = resolve_bindings(request, answer)
        disposition = BinderDisposition.Bound if drafts else BinderDisposition.NoGroup
        return BindingResult(structures=drafts, receipt=BinderReceipt(disposition=disposition,
            build_id=built.build_id, attempt_id=self.runtime.last_attempt_id, displayed_ids=fitted_ids))


def resolve_bindings(request: BinderInput, answer: BinderAnswer) -> list[StructureDraft]:
    """Translate a validated answer into the chronological drafts presented to attention."""
    members = {member.label: member for member in request.members}
    drafts: list[StructureDraft] = []
    for group in answer.structures:
        chosen = [members[label] for label in group.members]
        links = [StructureRelation(source_id=chosen[edge.source - 1].record_id, relation=edge.relation,
                target_id=chosen[edge.target - 1].record_id) for edge in group.relations]
        chronological_ids = [member.record_id for member in request.members if member.label in group.members]
        affect = [member for member in chosen if member.salience is not None]
        salience = [member.salience for member in affect if member.salience is not None]
        target, _ = resolve_target(group.target, request.targets)
        drafts.append(StructureDraft(builder=BINDER, kind="binding", theme=group.theme, reason=group.reason,
            record_ids=chronological_ids, target_shard=request.targets[target], relations=links,
            salience=round(fmean(salience), 4) if salience else 0.0,
            valence=round(fmean(member.valence or 0.0 for member in affect), 4) if affect else 0.0))
    return drafts
