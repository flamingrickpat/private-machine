"""
holds - shared knoxel identity, typing, timestamps, and owner storage hooks for memory objects.

archetype: information-holder
owns: RecordKind names including Structure and ModuleOutput, RecordBase identity/timestamp fields, trace tags, type/subtype helpers, and RecordOwner in-memory ownership.
not own: concrete cognitive payload fields, persistence backends, module scheduling, or external side effects.
fails when: pydantic rejects malformed base fields or a subclass name is missing from the RecordKind registry.
domain: every memory object shares a base identity, causal time range, trace tags, and optional owner-backed lookup surface before specialized knoxel models add domain payload.
invariant: RecordBase.type resolves through the public RecordKind registry, and owner-backed access assumes RecordOwner stores knoxels by stable ids.

This module is also the canonical overview of the ``pm.records`` package: every
other record module adds payload fields to ``RecordBase`` and explains only its
own contribution. Reading map: ``enums.py`` holds the subtype vocabularies,
``lineage.py`` the episode links, ``cycle_state.py`` the per-tick container that
references these records, and each remaining module holds one record family.
"""
from __future__ import annotations

from pm import vclock

from datetime import datetime, timezone
import logging
from enum import StrEnum
from typing import Any, Self

from copy import deepcopy

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from pm.records.enums import FrameEnum, RecordSubtypeBase, NoSubtype, SourceKind
from pm.records.lineage import RecordLineage

logger = logging.getLogger(__name__)

#: Persisted record type names, keyed by the current class name.
#: Seeds, checkpoints, and model-visible files store the historical names.
#: A class rename must never change saved data, so new names map back here.
PERSISTED_TYPE_NAMES: dict[str, str] = {
    "ActionSchemaRecord": "ActionSchemaKnoxel",
    "AttentionFrameRecord": "AttentionFrameKnoxel",
    "AttentionRecord": "AttentionKnoxel",
    "BeliefRecord": "BeliefKnoxel",
    "BeliefShiftRecord": "BeliefShiftKnoxel",
    "BodyEpisodeRecord": "BodyEpisodeKnoxel",
    "CauseEffectRecord": "CauseEffectKnoxel",
    "CoversTicksEventsRecord": "CoversTicksEventsKnoxel",
    "DeclarativeFactRecord": "DeclarativeFactKnoxel",
    "ExecutableSkillRecord": "ExecutableSkillKnoxel",
    "MemoryClusterRecord": "MemoryClusterKnoxel",
    "OntologyBindingRecord": "OntologyBindingKnoxel",
    "OntologyTermRecord": "OntologyTermKnoxel",
    "QualeRecord": "QualeKnoxel",
    "ExpectationRecord": "ExpectationKnoxel",
    "RealityRecord": "RealityKnoxel",
    "RecordBase": "KnoxelBase",
    "SemanticRecord": "SemanticRecordKnoxel",
    "SemanticallyClassifiedRecord": "SemanticallyClassifiedKnoxel",
    "WorldObjectRecord": "WorldObjectKnoxel",
    "WorldPlaceRecord": "WorldPlaceKnoxel",
}


def persisted_type_name(cls: type) -> str:
    """Return the name that seeds, checkpoints, and prompts use for ``cls``."""
    return PERSISTED_TYPE_NAMES.get(cls.__name__, cls.__name__)


def get_causal_datetime() -> datetime:
    """Return naive UTC world time from the active process clock."""
    return vclock.utcnow()


def get_real_datetime() -> datetime:
    """Return real wall-clock time as naive UTC, for system bookkeeping.

    Records keep naive UTC everywhere, so local wall time must never reach a
    timestamp field: restart-gap comparisons and the reconsolidation time
    buckets compare these values directly.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)

# Sentinel reality id meaning "the real world" until a bootstrap/converter
# materializes the actual RealityKnoxel and rewrites default scopes.
REAL_REALITY_ID: int = -1


class RecordScope(BaseModel):
    """
    Reality scoping for every knoxel (spec v2 §1.1).

    ``reality_id`` references a RealityRecord id (entity-ref pattern).
    ``frame`` separates in-world facts from facts about the reality, so
    knowledge from one reality/frame cannot poison another
    (minecraft house location vs server ip; orgblorg kills goblin vs
    "rick plays orgblorg every friday").
    """
    model_config = ConfigDict(frozen=True)
    reality_id: int = Field(default=REAL_REALITY_ID, description="RealityKnoxel id; REAL_REALITY_ID sentinel = the real world.")
    frame: FrameEnum = Field(default=FrameEnum.InWorld)

    def __hash__(self) -> int:
        """Use the frozen reality and frame as one lookup key."""
        return hash((self.reality_id, self.frame))


class Provenance(BaseModel):
    """
    Who/what brought this knoxel into the ghost (spec v2 §1.2).
    """
    model_config = ConfigDict(frozen=True)
    source_kind: SourceKind
    source_ref: str | None = Field(default=None, description="e.g. task id, workflow run id, entity id")


class RecordKind(StrEnum):
    Entity = "Entity"
    RealityRecord = "RealityKnoxel"
    Stimulus = "Stimulus"
    Action = "Action"
    ActionSchemaRecord = "ActionSchemaKnoxel"
    Intention = "Intention"
    BeliefRecord = "BeliefKnoxel"
    BeliefShiftRecord = "BeliefShiftKnoxel"
    AttentionRecord = "AttentionKnoxel"
    AttentionFrameRecord = "AttentionFrameKnoxel"
    OntologyTermRecord = "OntologyTermKnoxel"
    OntologyBindingRecord = "OntologyBindingKnoxel"
    QualeRecord = "QualeKnoxel"
    ExpectationRecord = "ExpectationKnoxel"
    CoversTicksEventsRecord = "CoversTicksEventsKnoxel"
    Narrative = "Narrative"
    Feature = "Feature"
    GraphNode = "GraphNode"
    GraphEdge = "GraphEdge"
    ConceptNode = "ConceptNode"
    CodeletPercept = "CodeletPercept"
    MemoryClusterRecord = "MemoryClusterKnoxel"
    DeclarativeFactRecord = "DeclarativeFactKnoxel"
    CauseEffectRecord = "CauseEffectKnoxel"
    VirtualRecord = "VirtualKnoxel"
    Structure = "Structure"
    ModuleOutput = "ModuleOutput"
    ExecutableSkillRecord = "ExecutableSkillKnoxel"
    WorldPlaceRecord = "WorldPlaceKnoxel"
    WorldObjectRecord = "WorldObjectKnoxel"
    BodyEpisodeRecord = "BodyEpisodeKnoxel"
    SemanticRecord = "SemanticRecordKnoxel"


def uses_physical_tick(value: int | None) -> bool:
    """Keep earlier source fingerprints intact for records with just a physical tick."""
    return value is None


class RecordBase(BaseModel):
    _trace_tags: set[str] = PrivateAttr(default_factory=set)
    _owner: RecordOwner | None = PrivateAttr(default=None)
    _committed: bool = PrivateAttr(default=False)

    id: int = -1
    tick_id: int = -1
    basis_tick_id: int | None = Field(default=None, ge=0, exclude_if=uses_physical_tick,  # pm-lint: allow PM003 -- Pydantic serialization preserves original fingerprints
        description="Original main tick if it differs from the physical GWT tick.")
    sub_tick_id: int = Field(default=0, ge=0, description=(
        "Auxiliary turn number on its main basis. Main turns start at zero. "
        "Regular writes retain the current main basis's progress."))
    supersedes_id: int | None = None
    tombstone: bool = False
    content: str
    embedding: list[float] = Field(default_factory=list, repr=False)
    embedding_model: str = ""
    timestamp_creation: datetime = Field(default_factory=get_real_datetime)
    timestamp_world_begin: datetime = Field(default_factory=get_causal_datetime)
    timestamp_world_end: datetime = Field(default_factory=get_causal_datetime)
    last_accessed: datetime = Field(default_factory=get_real_datetime)
    metadata: dict[str, Any] = Field(default_factory=dict)
    lineage: RecordLineage | None = None
    scope: RecordScope = Field(default_factory=RecordScope, description="Reality + frame scoping; default real/in_world.")
    provenance: Provenance | None = Field(default=None, description="Who/what created this knoxel.")

    def __hash__(self) -> int:
        return hash(self.id) + hash(self.timestamp_creation)

    @property
    def type(self) -> RecordKind:
        return RecordKind[self.__class__.__name__]

    @property
    def logical_position(self) -> tuple[int, int]:
        """Sort by main tick first, then by the turn on that specific snapshot."""
        basis = self.tick_id if self.basis_tick_id is None else self.basis_tick_id
        return basis, self.sub_tick_id

    def is_beyond_frontier(self, frontier_tick: int, frontier_subtick: int) -> bool:
        """
        Compare logical positions for retrieval within a frozen read grant.

        A delayed output can share a position with another record or finish
        after the main basis advances. For exact observation order use the
        snapshot's membership and the producer transaction sequence.
        """
        return self.logical_position > (frontier_tick, frontier_subtick)

    def chronological_key(self) -> tuple[datetime, int, int, int]:
        """Break ties at frozen world time using the whole logical position."""
        return self.timestamp_world_begin, *self.logical_position, self.id

    @property
    def subtype(self) -> RecordSubtypeBase:
        return self.get_sub_type()

    def get_sub_type(self) -> RecordSubtypeBase:
        return NoSubtype.NoSubtype

    def get_story_element(self) -> str:
        return f"{persisted_type_name(type(self))}: {self.content}"

    def __str__(self) -> str:
        return f"{persisted_type_name(type(self))}: {self.content}"

    def to_json(self) -> int:
        """Return the record id. Snapshots carry payloads, not this scalar."""
        return self.id

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        """Keep the owner and its lock outside the standard library copy boundary."""
        detached = self.model_copy()
        detached._owner = None
        detached._committed = False
        return super(RecordBase, detached).__deepcopy__(memo)

    def copy_for_edit(self) -> Self:
        """Deep-copy the logical fields and retain the owner for reference lookup."""
        record = deepcopy(self)
        record._owner = self._owner
        return record

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Supply identity defaults and restore the embedding as a float list.

        A checkpoint written by this version carries a ``float32`` array; older
        checkpoints and seeds carry a list. Both become the list that every
        caller already reads, so no other module sees the storage shape.
        """
        super().__setstate__(state)
        self._committed = False
        if "basis_tick_id" not in self.__dict__:  # pm-lint: allow PM006 -- old Pydantic pickle payloads predate the optional field
            self.basis_tick_id = None
        self.__dict__.setdefault("supersedes_id", None)
        self.__dict__.setdefault("tombstone", False)
        self.__dict__.setdefault("embedding_model", "")
        embedding = self.__dict__.get("embedding")
        if embedding is not None and not isinstance(embedding, list):
            self.__dict__["embedding"] = np.asarray(embedding, dtype=np.float32).tolist()

    def __setattr__(self, name: str, value: Any) -> None:
        if not name.startswith("_") and name not in {"embedding", "embedding_model", "last_accessed"}:
            if self._committed:
                raise TypeError("Committed knoxels are immutable. Copy the record and append a successor.")
        previous = self.__dict__.get("content") if name == "content" else None
        super().__setattr__(name, value)
        if name == "content" and previous is not None and previous != value:
            self.embedding = []
        elif name in {"embedding", "embedding_model"} and self._owner is not None:
            self._owner.index_embedding(self, model_only=name == "embedding_model")

    def set_embedding(self, vector: list[float], model: str) -> None:
        super().__setattr__("embedding_model", model)
        self.embedding = vector

    def use_stored_embedding(self, model: str) -> None:
        super().__setattr__("embedding_model", model)
        super().__setattr__("embedding", [])

    def as_payload(self, *, include_embedding: bool = True) -> dict[str, Any]:
        """Render this record at a JSON or tool boundary, including its vector."""
        data = self.model_dump(mode="json", serialize_as_any=True,
                               exclude=None if include_embedding else {"embedding"})
        if self.lineage is None:
            data.pop("lineage", None)
        return {"__type__": persisted_type_name(type(self)), "data": data}

    def touch_last_accessed(self) -> None:
        """Explicitly mark this knoxel as accessed (call from retrieval/tools, never from dumps)."""
        object.__setattr__(self, "last_accessed", get_real_datetime())
        if self._committed and self._owner is not None:
            self._owner.record_access_time(self)

    def was_in_workspace(self) -> bool:
        """Read original participation or a later recorded workspace entry.

        Later entry belongs to the GWT event. It does not change this record.
        A runtime owner captures that event as an input of the current run.
        """
        if getattr(self, "causal", False):
            return True
        lookup = getattr(self._owner, "has_workspace_entry", None)
        return bool(lookup(self.id)) if lookup is not None else False

    def get_emotional_state_at_time(self) -> str:
        """
        Get the mental state vector at the time this knoxel causally came into being.
        Use an algorithmic approach to turn the vector into a descriptive text by
        - computing baseline and comparing to that
        - finding low and high values and explaning them with descriptive language (x felt absolutey abyssmal, x was really down, x felt somewhat bad, x felt neutral, x felt good, x experienced pure bliss)
        - creating a string with 32 - 256 tokens explaining the emotional state in detail
        With this, emotional state can be essentially vector searched like normal text to find memories with queries such as
            "memories where the ai companion felt betrayed and disappointed, after a normal situation. the sudden swithc highlights the emotional intensity"
        :return:
        """
        return ""

    def get_emotional_appraisal(self) -> str:
        return ""

    def get_emotional_delta(self) -> str:
        return ""

    @property
    def trace_tags(self) -> list[str]:
        return sorted(self._trace_tags)

    def add_trace_tag(self, tag: str) -> None:
        t = str(tag or "").strip()
        if not t:
            return
        self._trace_tags.add(t)


class RecordOwner:
    """Own shared records. MemoryStore also indexes their embedding updates."""

    def record_access_time(self, record: RecordBase) -> None:
        """An in-memory owner already holds the updated record."""

    def stored_vector(self, record_id: int) -> list[float]:
        return self.all_knoxels[record_id].embedding

    def index_embedding(self, record: RecordBase, *, model_only: bool = False) -> None:
        """Accept a vector update. Plain record containers have no search index."""

    def get_knoxel_by_id(self, knoxel_id: int) -> RecordBase | None:
        """Resolve an exact reference. MemoryStore also retains historical versions."""
        return self.all_knoxels.get(knoxel_id)

    def __init__(self) -> None:
        self.all_knoxels: dict[int, RecordBase] = {}

    @property
    def sorted_knoxels_raw(self) -> list[RecordBase]:
        """Return the owned knoxels ordered by real creation time."""
        tmp = list(self.all_knoxels.values())
        tmp.sort(key=lambda x: x.timestamp_creation)
        return tmp

    @property
    def sorted_knoxels_causal(self) -> list[RecordBase]:
        """Return the owned knoxels in world-time order, which is story order."""
        tmp = list(self.all_knoxels.values())
        tmp.sort(key=lambda x: x.timestamp_world_begin)
        return tmp

    @property
    def max_knoxel_id(self) -> int:
        """Return the highest record id. An empty owner raises ``ValueError``."""
        return max([k.id for k in self.all_knoxels.values()])
