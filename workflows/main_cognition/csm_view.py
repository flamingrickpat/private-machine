"""Embed, render, and fill the current situational model (CSM) of one cycle.

The CSM holds record ids. The phases render those records as story lines
and embed them through the ``embed_texts`` tool of the run. The host grants
that tool. The story line itself comes from
:mod:`pm.context_render.story`, which the memory inspector shares.
Record views read stored vectors when a phase compares them.
Prompts never show embeddings.

The retrieve phase calls :func:`enter_retrieval`. It adds the current
stimuli, the last dialogue turns, the memory candidates, the narratives, and
the active goals to the CSM with the endorser ``retrieval`` (plan "What
enters the CSM"). Prune keeps the items that the CSM requirements of
``workspace.yaml`` protect (:func:`csm_protected`).
"""
from __future__ import annotations

import asyncio
from pm.llm.role_model import role_embeddings, role_vector_index

from collections.abc import Iterable
from pathlib import Path

from pm.constants import (
    CSM_CANDIDATE_ACTIVATION,
    CSM_DIALOGUE_ACTIVATION,
    CSM_EXPECTATION_ACTIVATION,
    CSM_GOAL_ACTIVATION,
    CSM_NARRATIVE_ACTIVATION,
    CSM_SELECTED_MEMORY_ACTIVATION,
    CSM_STIMULUS_ACTIVATION,
)
# The story rendering lives in pm, so the memory inspector renders with it.
# These names stay importable from here for the phases.
from pm_workflows.python_role import RoleContext

from pm.context_render.story import (
    RecordView, record_tokens, record_view, render_story, story_line, story_tokens,
)
from pm.records.situational_model import SituationalItem, SituationalModel
from pm.records.workspace import WorkspaceRequirementConfig, load_workspace_requirements

from workflows.main_cognition.cycle_work import CycleWork, provisional_tick
from workflows.main_cognition.workspace_selection import MatchContext, protected_ids

#: The endorser name of retrieval entries.
RETRIEVAL = "retrieval"
#: The endorser name of open expectations.
EXPECTATION = "expectation"
#: The content requirements of the shards and the CSM.
WORKSPACE_FILE = Path(__file__).resolve().with_name("workspace.yaml")


class Embedder:
    """Embed record views and texts through the ``embed_texts`` tool.

    One instance serves one phase. Records retain their own vectors.
    Temporary query vectors belong to the caller. ``records`` holds the
    typed record views of the cycle. The embedder reads it at each call, so views that the phase adds
    later are found too. A record id without a view raises KeyError: that is
    a bug in the phase that added the id.

    A view of a memory that was read from the character database carries no vector,
    because the store keeps that vector on disk. This class reads such a vector from
    the store's vector index, in one query per group. Without that read it would
    re-embed the text of every older record it compares, which costs an embedding
    request per record and gives a different vector than the one its neighbours were
    encoded with.
    """

    def __init__(self, context: RoleContext, records: dict[int, RecordView]) -> None:
        self.service = role_embeddings(context.runtime)
        self.cancel = context.runtime.stop_event if context.runtime is not None else None
        self.index = role_vector_index(context.runtime)
        self._records = records

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return asyncio.run(self.embed_texts_async(texts))

    async def embed_texts_async(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float]] = []
        for start in range(0, len(texts), 32):
            results.extend(await self.service.embed_many(texts[start:start + 32], cancel=self.cancel))
        return results

    def prefetch(self, texts: Iterable[str]) -> dict[str, list[float]]:
        """Return vectors for a group of query texts. The caller owns the results."""
        texts = list(dict.fromkeys(texts))
        return dict(zip(texts, self.embed_texts(texts), strict=True)) if texts else {}

    def text(self, text: str) -> list[float]:
        """Return the embedding of ``text``."""
        return self.embed_texts([text])[0]

    def record(self, record_id: int) -> list[float]:
        """Return the vector of one record: its own, then memory's, then a new one."""
        record = self._records[record_id]
        if not record.embedding:
            self.prefetch_records((record_id,))
        return record.embedding

    def comparison_vectors(self, csm: SituationalModel, record_id: int) -> dict[int, list[float]]:
        for existing in csm.items.values():
            if existing.record_id == record_id or record_id in existing.merged_ids:
                return {}
        record_ids = [*csm.items, record_id]
        self.prefetch_records(record_ids)
        return {key: self._records[key].embedding for key in record_ids}

    def prefetch_records(self, record_ids: Iterable[int]) -> None:
        """Fill missing vectors from memory, then embed the rest in one tool call."""
        lacking = [key for key in dict.fromkeys(record_ids) if not self._records[key].embedding]
        if self.index is not None and lacking:
            stored = self.index.vectors(lacking)
            still_lacking: list[int] = []
            for key in lacking:
                vector = stored.get(key)
                if vector:
                    self._records[key].embedding = vector
                else:
                    still_lacking.append(key)
            lacking = still_lacking
        records = [self._records[key] for key in lacking]
        if records:
            for record, vector in zip(records, self.embed_texts([record.content for record in records]), strict=True):
                record.embedding = vector


class StoredVectors:
    """Supply recorded vectors to the same merge operation during isolated replay."""

    def __init__(self, records: dict[int, RecordView], by_content: dict[str, list[float]]) -> None:
        self.records = records
        self.by_content = by_content

    def comparison_vectors(self, csm: SituationalModel, record_id: int) -> dict[int, list[float]]:
        if any(existing.represents({record_id}) for existing in csm.items.values()):
            return {}
        vectors: dict[int, list[float]] = {}
        for key in [*csm.items, record_id]:
            record = self.records.get(key)
            if record is None:
                raise MissingRetrievalVectors([key])
            if not record.embedding and key < 0:
                record.embedding = self.by_content.get(record.content, [])
            if not record.embedding:
                raise MissingRetrievalVectors([key])
            vectors[key] = record.embedding
        return vectors


def workspace_requirements() -> WorkspaceRequirementConfig:
    """Read the content requirements of ``workspace.yaml``. An invalid file raises."""
    return load_workspace_requirements(WORKSPACE_FILE)


def match_context(work: CycleWork) -> MatchContext:
    """Return the cycle facts that the requirement selectors read."""
    return MatchContext(
        self_entity_id=work.request.self_entity_id,
        group_entity_ids=[int(group.key.ref) for group in work.state.stimulus_groups if group.key.kind == "entity"],
        stimulus_ids=[item.knoxel_id for item in work.request.stimuli])


def csm_protected(work: CycleWork) -> set[int]:
    """Return the CSM record ids that the CSM requirements protect from prune.

    At least the current stimuli, the narratives of the self, and the
    narratives of the group entities stay (plan "CSM requirements").
    """
    return protected_ids(work.state.csm, workspace_requirements().csm, work.records, match_context(work))


def enter_retrieval(work: CycleWork, embedder: Embedder | None, expectation_ids: Iterable[int] = ()) -> list[int]:
    """Add the retrieval candidates of this cycle to the CSM. Return the removed ids.

    Entries and their start activation:

    - each current stimulus: ``CSM_STIMULUS_ACTIVATION``, with the shard of
      its stimulus group as hint;
    - each of the last dialogue turns: ``CSM_DIALOGUE_ACTIVATION``;
    - each memory that the retrieve phase selected:
      ``CSM_SELECTED_MEMORY_ACTIVATION``;
    - each other memory candidate: ``CSM_CANDIDATE_ACTIVATION``;
    - each narrative of the self and of the group entities:
      ``CSM_NARRATIVE_ACTIVATION``;
    - each active goal: ``CSM_GOAL_ACTIVATION``;
    - each open expectation of ``expectation_ids``:
      ``CSM_EXPECTATION_ACTIVATION``, with the endorser ``expectation``, so
      attention can see what the companion still waits for.

    An item that the CSM already holds gets a boost instead (see
    ``SituationalModel.add_or_boost``). Then the CSM is pruned. Prune keeps
    the items that the CSM requirements protect (:func:`csm_protected`).
    """
    request = work.request
    csm = work.state.csm
    tick = provisional_tick(work)
    stimulus_ids = [item.knoxel_id for item in request.stimuli]
    selected = set(work.context.candidate_ids)
    entries: list[SituationalItem] = []
    for group in work.state.stimulus_groups:
        entries.extend(SituationalItem(record_id=record_id, entered_tick=tick, last_boost_tick=tick,
                                       activation=CSM_STIMULUS_ACTIVATION, shard_hint=group.key)
                       for record_id in group.stimulus_ids)
    entries.extend(SituationalItem(record_id=record_id, entered_tick=tick, last_boost_tick=tick,
                                   activation=CSM_DIALOGUE_ACTIVATION)
                   for record_id in request.recent_dialogue_ids)
    entries.extend(SituationalItem(record_id=item.knoxel_id, entered_tick=tick, last_boost_tick=tick,
                                   activation=CSM_SELECTED_MEMORY_ACTIVATION if item.knoxel_id in selected
                                   else CSM_CANDIDATE_ACTIVATION)
                   for item in request.memory_candidates if item.knoxel_id not in stimulus_ids)
    entries.extend(SituationalItem(record_id=record_id, entered_tick=tick, last_boost_tick=tick,
                                   activation=CSM_NARRATIVE_ACTIVATION)
                   for record_id in request.narrative_ids)
    entries.extend(SituationalItem(record_id=goal.knoxel_id, entered_tick=tick, last_boost_tick=tick,
                                   activation=CSM_GOAL_ACTIVATION)
                   for goal in request.active_goal_records)
    expected = [SituationalItem(record_id=record_id, entered_tick=tick, last_boost_tick=tick,
                                activation=CSM_EXPECTATION_ACTIVATION) for record_id in expectation_ids]
    keys = [*csm.items, *(entry.record_id for entry in [*entries, *expected])]
    # Historical replay has only the frozen vectors. Never fetch replacements for it.
    if embedder is not None:
        embedder.prefetch_records(keys)
    vectors = {key: work.records[key].embedding for key in keys}
    missing = [key for key, vector in vectors.items() if not vector]
    if missing:
        raise MissingRetrievalVectors(missing)
    for entry in entries:
        csm.add_or_boost(entry, RETRIEVAL, vectors)
    for entry in expected:
        csm.add_or_boost(entry, EXPECTATION, vectors)
    return csm.prune(csm_protected(work))


class MissingRetrievalVectors(ValueError):
    """Records required for content merging had no vector at the retrieval boundary."""

    def __init__(self, record_ids: list[int]) -> None:
        super().__init__(f"Missing retrieval vectors for records {record_ids}.")
        self.record_ids = record_ids


__all__ = ["EXPECTATION", "Embedder", "RETRIEVAL", "WORKSPACE_FILE", "csm_protected", "enter_retrieval", "match_context",
           "record_tokens", "record_view", "render_story", "story_line", "story_tokens", "workspace_requirements"]
