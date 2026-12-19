"""Publish task-scoped camera observations without waiting for a terminal report.

A relative file path identifies one occurrence in a run's journal. Two paths
can point at identical pixels. The image digest validates those pixels while
the occurrence gives retries and terminal consolidation the same commit ID.
Only the producer knows the body protocol. Memory retains an ordinary scoped
episode with its source time and one tagged image.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NaiveDatetime

from pm.memory.read_scope import ReadScope
from pm.records.base import Provenance
from pm.records.enums import SourceKind
from pm.records.media import IMAGE_TAG, MediaProvenance, attach_images, image_from_bytes
from pm.records.world_records import BodyEpisodeRecord
from pm.runs.run_receipt import ManagedRunError, ManagedRunReceipt

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore


def observation_commit_id(run_id: str, artifact_path: str) -> str:
    """Use the task-relative path, including any nested actor directory."""
    return f"visual-observation:{run_id}:{artifact_path}"


def published_observation(store: MemoryStore, run_id: str, artifact_path: str, sha256: str) -> int | None:
    """Resolve the accepted occurrence. An overwritten source is an integrity error."""
    identity = observation_commit_id(run_id, artifact_path)
    with store.lock:
        receipt = store.applied_commits.get(identity)
        if receipt is None:
            return None
        record_id, = receipt.added_ids
        record = store.get_knoxel_by_id(record_id)
        if not isinstance(record, BodyEpisodeRecord) or record.metadata.get("sha256") != sha256:
            raise ManagedRunError(f"Image changed for previously published occurrence {identity}.")
        return record_id


class VisualObservation(BaseModel):
    """A producer reconstructs this description from its saved tool receipt."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    run_id: str
    execution_epoch: int = Field(gt=0)
    instruction_revision: int = Field(ge=0)
    body_session: str
    sequence: int = Field(gt=0)
    path: str
    media_type: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    server: str
    tool: str
    frame_id: str
    captured_at: AwareDatetime | None
    received_at: AwareDatetime
    world_time: NaiveDatetime
    direction: str

    def publish(self, store: MemoryStore, run: ManagedRunReceipt, folder: Path) -> int | None:
        """Accept only the active instruction and its original action's scope.

        A redirect during a tool call leaves the prior result in its journal.
        A standalone run without action authority has no grant to live memory.
        """
        if self.run_id != run.run_id or self.execution_epoch != run.execution_epoch:
            raise ManagedRunError("The camera observation belongs to another execution.")
        if (run.state != "running" or run.revision != self.instruction_revision
                or run.applied_revision != self.instruction_revision or run.authority_record_id is None):
            return None
        root = Path(run.artifact_path).resolve(strict=True)
        actor = folder.resolve(strict=True)
        scope = actor.relative_to(root)
        if scope.parts and (len(scope.parts) < 2 or scope.parts[0] not in {"attempts", "children"}):
            raise ManagedRunError("A camera observation must belong to this task or its child.")
        path = actor / self.path
        if (path.parent != actor / "screenshots" or path.resolve(strict=True) != path
                or self.path != path.relative_to(actor).as_posix()):
            raise ManagedRunError("The camera observation must be a local screenshot in the actor folder.")
        relative = path.relative_to(root).as_posix()
        identity = observation_commit_id(run.run_id, relative)
        # Camera reception is independent of the worker's evolving planning
        # context. Only the dispatch authority and its run receipt produced it.
        with ReadScope():
            existing = published_observation(store, run.run_id, relative, self.sha256)
            if existing is not None:
                # Path reuse cannot make an earlier occurrence evidence for a new grant.
                prior = store.get_knoxel_by_id(existing)
                if (prior is None or prior.metadata.get("execution_epoch") != self.execution_epoch
                        or prior.metadata.get("instruction_revision") != self.instruction_revision):
                    return None
                return existing
            source = MediaProvenance(source="tool", server=self.server, tool=self.tool,
                                     run_id=run.run_id, artifact_path=relative,
                                     created_at=(self.captured_at or self.received_at).isoformat())
            image = image_from_bytes(path.read_bytes(), self.media_type, provenance=source)
            if image.sha256 != self.sha256:
                raise ManagedRunError(f"Capture bytes do not match the journal for {relative}.")
            body_id = run.arguments.get("body_id", "body")
            if not isinstance(body_id, str):
                raise ManagedRunError("An observation's body ID must be a string.")
            batch = store.begin_batch(identity, embed=False, thread_name="visual_observation")
            authority = batch.view([run.authority_record_id]).get(run.authority_record_id)
            batch.depend_on([], authority=authority.id,
                            manifest={"kind": "visual_observation", "run_id": run.run_id,  # pm-lint: allow PM005 -- persisted transaction manifest
                                      "artifact_path": relative})
            batch.depend_on_commits([run.causal_commit_id])
            record = BodyEpisodeRecord(
                body_id=body_id, content="", outcome="observed", scope=authority.scope,
                timestamp_world_begin=self.world_time, timestamp_world_end=self.world_time,
                provenance=Provenance(source_kind=SourceKind.Workflow, source_ref=run.run_id),
                metadata={"kind": "visual_observation", "run_id": run.run_id, "body_session": self.body_session,  # pm-lint: allow PM005 -- durable knoxel metadata
                          "instruction_revision": self.instruction_revision, "execution_epoch": self.execution_epoch,
                          "occurrence_id": identity, "sha256": self.sha256},
                evidence={"artifact_path": relative, "sequence": self.sequence, "frame_id": self.frame_id,  # pm-lint: allow PM005 -- episode links to the journal and capture clocks
                          "captured_at": self.captured_at.isoformat() if self.captured_at else None,
                          "received_at": self.received_at.isoformat()},
            )
            tag, = attach_images(record.metadata, [image])
            direction = " ".join(IMAGE_TAG.sub("", self.direction).split())
            record.content = f"Facing {direction} {tag}" if direction else tag
            batch.create(record)
            record_id, = store.commit(batch).added_ids
            return record_id
