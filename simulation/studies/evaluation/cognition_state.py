"""Recover one accepted cycle without exposing its later decisions to the replay.

The invocation, never an approximate tick, joins the compiler journal to a
main commit. Only records in that transaction can supply expectation checks,
appraisals, percepts or coalitions. Intake owns the starting workspace.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from typing import Self

import numpy as np
from pydantic import BaseModel, TypeAdapter

from pm.llm.prompt_encoding import OpenAIMessage
from pm.records.codelet_records import AffectMeta, StructureRelation
from pm.records.cycle_state import CycleState
from pm.records.global_workspace import CycleTrace
from pm.records.mental_state import AppraisalGeneral, AppraisalSocial
from pm.records.situational_model import SituationalModel
from pm.records.workspace import ShardKey
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork, provisional_tick
from workflows.main_cognition.phases import intake
from workflows.main_cognition.schemas import ExpectationOutcome

type PendingIds = dict[int, int]  # pm-lint: allow PM004 -- committed knoxel ID to provisional cycle ID


class MissingBoundary(Exception):
    """The archive lacks sufficient evidence for this particular measurement."""


def message_digest(messages: list[OpenAIMessage]) -> str:
    """Compare provider messages without copying the conversation into the study report."""
    wire = json.dumps(messages, sort_keys=True, ensure_ascii=False)  # pm-lint: allow PM007 -- exact provider message digest
    return sha256(wire.encode()).hexdigest()


def recorded_messages(database: Path, invocation: str, marker: str) -> set[str]:
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            """SELECT p.request FROM model_call_instances c JOIN prompts p ON p.hash=c.request_hash
                            WHERE c.invocation=? AND c.status='completed' AND instr(p.request, ?) > 0""",
            (invocation, marker),
        )
        return {message_digest(json.loads(body)["messages"]) for (body,) in rows}


def restore_summary(db: sqlite3.Connection, work: CycleWork) -> None:
    """Restore only single-span summaries with a matching invocation, complete source and unique reply."""
    rows = db.execute(
        """SELECT json_extract(p.request, '$.messages[1].content'),
                          json_extract(c.response, '$.choices[0].message.content')
                     FROM model_call_instances c JOIN prompts p ON p.hash=c.request_hash
                    WHERE c.invocation=? AND c.status='completed' AND json_valid(c.response)
                      AND json_extract(p.request, '$.messages[0].content') LIKE
                          'Read the next passage of source evidence. Update the running summary.%'""",
        (work.request.run_id,),
    ).fetchall()
    for stimulus in work.request.stimuli:
        key = stimulus.knoxel_id
        expected = f"Source: stimulus {key}\nPrevious notes:\n\nNext passage:\n{stimulus.text}"
        matches = [answer.strip() for source, answer in rows if source == expected and answer]
        if len(matches) == 1:
            summary = f"[Summary of stimulus {key}] {matches[0]}"
            work.prompt_summaries[key] = summary
            summarized = work.records[key].model_copy()
            summarized.content = summary
            work.records[key] = summarized


class PerceptMetadata(BaseModel):
    percept_type: str
    recommendation_id: int | None = None
    csm_activation: float | None = None
    target_shard: ShardKey
    about_ids: tuple[int, ...] = ()
    appraisal_general: AppraisalGeneral | None = None
    appraisal_social: AppraisalSocial | None = None


class SavedPercept(BaseModel):
    id: int
    codelet_name: str
    content: str
    metadata: PerceptMetadata
    affect: AffectMeta
    embedding_model: str
    embedding: list[float] | None = None
    mental_state_appraisal_vec: list[float]
    mental_state_delta_vec: list[float]


class StructureMetadata(BaseModel):
    builder: str
    kind: str
    theme: str
    reason: str


class SavedStructure(BaseModel):
    id: int
    target_shard: ShardKey
    primitive_metadata: StructureMetadata
    internal_knoxel_ids: list[int]
    relations: list[StructureRelation]
    affect: AffectMeta


class SavedExperience(BaseModel):
    id: int
    content: str
    group: ShardKey | None = None


@dataclass(slots=True)
class CycleAnchor:
    """An isolated work object, with the original tick retained for verification."""

    work: CycleWork
    committed: CycleState
    percepts: list[SavedPercept]
    structures: list[SavedStructure]
    experiences: list[SavedExperience]
    trace: CycleTrace | None = None
    selected_ids: tuple[int, ...] | None = None

    @classmethod
    def read(cls, database: Path, invocation: str) -> Self:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                """
                SELECT json_extract(causal,'$.manifest.request'), json_extract(causal,'$.created_ids'),
                       cycles.payload
                  FROM commits JOIN cycles ON cycles.tick=json_extract(causal,'$.tick_id')
                 WHERE commits.id=? AND json_extract(causal,'$.main')=1
                   AND json_extract(causal,'$.manifest.kind')='main_cognition'
                   AND json_extract(causal,'$.manifest.invocation_id')=?""",
                (invocation, invocation),
            ).fetchone()
            if row is None:
                raise MissingBoundary("No accepted main cycle with this exact invocation.")
            request = CycleRequest.model_validate_json(row[0])
            state = CycleState.model_validate_json(row[2])
            if request.run_id != invocation:
                raise ValueError("The committed request belongs to a different invocation.")
            work = intake.start(request)
            # Disk-loaded candidates and stimuli may have no inline vector.
            # Only a frozen revision with identical full text authorizes recovery.
            revisions = {row.knoxel_id: row.revision for row in request.memory_candidates}
            revisions.update(request.stimulus_revisions)
            for key, revision in revisions.items():
                view = work.records.get(key)
                if view is None or view.embedding:
                    continue
                stored = db.execute(
                    """SELECT embedding FROM knoxels WHERE id=? AND revision=?
                                    AND json_extract(payload,'$.data.content')=? AND embedding IS NOT NULL""",
                    (key, revision, view.content),
                ).fetchone()
                if stored is not None:
                    view.embedding = np.frombuffer(stored[0], dtype="<f2").tolist()
            restore_summary(db, work)
            work.state.mental_state = state.mental_state.model_copy(deep=True)
            if work.state.claimed_ids() != state.claimed_ids():
                raise MissingBoundary("The committed stimulus groups cannot be reproduced.")
            anchor = cls(work, state, [], [], [])
            trace = db.execute(
                "SELECT json_extract(payload,'$.trace') FROM workspace WHERE tick=?", (state.tick_id,)
            ).fetchone()
            if trace and trace[0]:
                anchor.trace = CycleTrace.model_validate_json(trace[0])
            rows = db.execute(
                """
                SELECT json_extract(k.payload, '$.__type__'), json_extract(k.payload, '$.data'),
                       json_extract(k.payload, '$.data.metadata.last_check_tick'),
                       json_extract(k.payload, '$.data.metadata.last_check'),
                       json_extract(k.payload, '$.data.metadata.affect_summary'),
                       json_extract(k.payload, '$.data.metadata.regulation'),
                       json_extract(k.payload, '$.data.metadata.memory_trace.context_selected_ids'),
                       json_extract(k.payload, '$.data.metadata.operation'),
                       json_extract(k.payload, '$.data.metadata.group'), k.embedding
                  FROM json_each(?) AS created JOIN knoxels k ON k.id=created.value
                 ORDER BY created.key""",
                (row[1],),
            )
            for kind, body, check_tick, check, felt, regulation, selected, operation, group, vector in rows:
                if kind == "ExpectationKnoxel" and check_tick == state.tick_id:
                    work.expectations.append(ExpectationOutcome.model_validate_json(check))
                elif kind == "Feature" and felt is not None:
                    work.affect.felt = felt
                    work.affect.regulation = regulation or ""
                    if selected:
                        anchor.selected_ids = TypeAdapter(tuple[int, ...]).validate_json(selected)
                elif kind == "Feature" and operation == "subjective_experience":
                    experience = SavedExperience.model_validate_json(body)
                    if group:
                        experience.group = ShardKey.model_validate_json(group)
                    anchor.experiences.append(experience)
                elif kind == "CodeletPercept":
                    percept = SavedPercept.model_validate_json(body)
                    if vector:
                        percept.embedding = np.frombuffer(vector, dtype="<f2").tolist()
                    anchor.percepts.append(percept)
                elif kind == "Structure":
                    anchor.structures.append(SavedStructure.model_validate_json(body))
            return anchor

    def original_csm(self, mapping: PendingIds) -> SituationalModel:
        """Undo only the ID and tick substitutions made by the commit."""
        csm = self.committed.csm.model_copy(deep=True)
        csm.rekey(mapping)
        tick = provisional_tick(self.work)
        for item in csm.items.values():
            if item.entered_tick == self.committed.tick_id:
                item.entered_tick = tick
            if item.last_boost_tick == self.committed.tick_id:
                item.last_boost_tick = tick
        return csm

    def restore_pending_ids(self) -> PendingIds:
        """Reverse the host allocation order, with children before their recommendation."""
        from workflows.main_cognition.schemas import RecordView

        work = self.work
        mapping: PendingIds = {}
        for recommendation in self.percepts:
            if recommendation.metadata.recommendation_id is not None:
                continue
            children = [row for row in self.percepts if row.metadata.recommendation_id == recommendation.id]
            if not children:
                raise MissingBoundary("No percept group for a committed recommendation.")
            for row in [*children, recommendation]:
                pending = work.allocate_pending_id()
                mapping[row.id] = pending
                work.records[pending] = RecordView(
                    record_id=pending,
                    kind="CodeletPercept",
                    record_class="CodeletPercept",
                    source=row.codelet_name,
                    content=row.content,
                    timestamp=work.request.cycle_time,
                )
        if mapping.keys() != {percept.id for percept in self.percepts} or len(self.percepts) != len(mapping.keys()):
            raise MissingBoundary("The pending percept identities cannot be reconstructed.")
        work.state.csm = self.original_csm(mapping)  # pm-lint: allow PM005 -- exact committed-to-pending ID map
        self.rekey_structures(mapping)  # pm-lint: allow PM005 -- committed-to-pending record IDs
        return mapping  # pm-lint: allow PM005 -- subsequent structure and experience IDs extend this rekey map

    def rekey_structures(self, mapping: PendingIds) -> None:
        """Restore the provisional member IDs used by the binder and attention."""
        for structure in self.structures:
            structure.internal_knoxel_ids = [mapping.get(key, key) for key in structure.internal_knoxel_ids]
            structure.relations = [
                StructureRelation(source_id=mapping.get(edge.source_id, edge.source_id),
                                  target_id=mapping.get(edge.target_id, edge.target_id),
                                  relation=edge.relation, metadata=edge.metadata)
                for edge in structure.relations
            ]
