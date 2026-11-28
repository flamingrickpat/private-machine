"""Run real SQLite recovery, scoped memory access, and vector retrieval on generated records."""
from __future__ import annotations

import argparse
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from pm.memory.causal import Transaction
from pm.memory.checkpoint import CommitReceipt, append_commit
from pm.memory.store import MemoryStore
from pm.records.base import RecordBase
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, StimulusType
from pm.records.lineage import RecordLineage
from pm.records.memory_records import Entity, Stimulus


def generate(path: Path, count: int, dimensions: int, seed: int) -> None:
    store = MemoryStore(PersonaConfig(user_name="Load Tester", companion_name="Scale"), checkpoint=path)
    store.save()
    links = Random(seed)
    vectors = np.random.default_rng(seed)
    chunk_size = 2048
    for sequence, first in enumerate(range(1, count + 1, chunk_size), start=1):
        ids = tuple(range(first, min(first + chunk_size, count + 1)))
        embeddings = vectors.standard_normal((len(ids), dimensions), dtype=np.float32)
        records: list[RecordBase] = []
        for index, key in enumerate(ids):
            record: RecordBase
            if key == 1:
                record = Entity(content="Scale", aliases=[], entity_class=EntityClass.Self)
            else:
                parent_id = links.randrange(max(1, key - 512), key)
                record = Stimulus(content=f"Observed sample {links.getrandbits(64):016x}",
                    entity_id=1, source="Scale", stimulus_type=StimulusType.SelfGeneratedThought,
                    lineage=RecordLineage(episode_id="scale", operation="observation", parent_record_ids=[parent_id]))
            record.id = key
            record.tick_id = sequence
            record.embedding_model = "synthetic-scale"
            record.embedding = embeddings[index].tolist()
            records.append(record)
        commit_id = f"scale:{sequence}"
        receipt = CommitReceipt(commit_id=commit_id, added_ids=ids, updated_ids=(), tick_id=sequence)
        transaction = Transaction(commit_id=commit_id, sequence=sequence, created_ids=ids,
                                  recovery_root=True, tick_id=sequence)
        append_commit(path, transaction, receipt, records, dict.fromkeys(ids, 1), None, None,
                      ids[-1], sequence, sequence, set())


def exercise(path: Path, count: int, dimensions: int) -> int:
    started = perf_counter()
    store = MemoryStore.from_checkpoint(path)
    if len(store.all_knoxels) != count or store.current_knoxel_id != count:
        raise AssertionError("Recovery lost accepted records or the allocation position.")
    print(f"Recovery: {perf_counter() - started:.3f}s", flush=True)

    started = perf_counter()
    last = store.get_knoxel_by_id(count)
    if not isinstance(last, Stimulus) or last.lineage is None:
        raise AssertionError("Missing final observation or its lineage.")
    parent_id, = last.lineage.parent_record_ids
    visible = {1, parent_id, last.id}
    environment = store.create_bash_environment(visible_ids=visible).open("scale")
    if set(environment.records) != visible or last.content not in environment.read_text(f"ghost/knoxels/{last.id}.yaml"):
        raise AssertionError("The scoped memory tool did not expose the linked records correctly.")
    print(f"Scoped memory tool: {perf_counter() - started:.3f}s", flush=True)

    started = perf_counter()
    query = store.embedding_index.stored_vector(last.id)
    if len(query) != dimensions:
        raise AssertionError("The stored embedding has the wrong dimensions.")
    hits = store.embedding_index.search(query, store.all_knoxels.keys(), limit=1)
    if not hits or hits[0][1] < 0.999:
        raise AssertionError(f"Vector self-retrieval failed for {last.id}: {hits}")
    hit_id, _score = hits[0]
    if hit_id != last.id:
        # The FP16 search can tie. Verify the returned vector independently.
        found = np.asarray(store.embedding_index.stored_vector(hit_id))
        expected = np.asarray(query)
        cosine = np.dot(found, expected) / (np.linalg.norm(found) * np.linalg.norm(expected))
        if not np.isclose(cosine, 1.0, atol=1e-5):
            raise AssertionError(f"Search returned a different direction at {hit_id}: {cosine}")
    print(f"Full vector search: {perf_counter() - started:.3f}s", flush=True)

    started = perf_counter()
    batch = store.begin_batch("scale:next-input", visible_ids=visible, new_tick=True, embed=False)
    message = batch.create(Stimulus(source="Load Tester", content="Scale test follow-up",
                                    stimulus_type=StimulusType.UserMessage))
    batch.preserve_on_recovery()
    receipt = store.commit(batch)
    if receipt.added_ids != (count + 1,) or message.id != count + 1:
        raise AssertionError("The next input used an unexpected ID.")
    print(f"Next input commit: {perf_counter() - started:.3f}s", flush=True)
    return message.id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=10_000)
    parser.add_argument("--dimensions", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.records < 2 or args.dimensions < 3:
        parser.error("Use at least two records and three vector dimensions.")
    with TemporaryDirectory(prefix="pm-ghost-scale-") as directory:
        path = Path(directory) / "ghost.db"
        started = perf_counter()
        generate(path, args.records, args.dimensions, args.seed)
        print(f"Generated {args.records:,} records, {args.dimensions} dimensions, "
              f"{path.stat().st_size:,} bytes in {perf_counter() - started:.3f}s", flush=True)
        message_id = exercise(path, args.records, args.dimensions)
        started = perf_counter()
        recovered = MemoryStore.from_checkpoint(path)
        persisted = recovered.get_knoxel_by_id(message_id)
        if not isinstance(persisted, Stimulus) or persisted.content != "Scale test follow-up":
            raise AssertionError("The follow-up input did not survive restart.")
        print(f"Restart after commit: {perf_counter() - started:.3f}s", flush=True)


if __name__ == "__main__":
    main()
