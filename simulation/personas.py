"""Discover persona homes and fork trusted checkpoints without changing sources.

A persona home is a folder with ``character.yaml`` and a ``ghost.db``. The
simulation never edits a source home: ``fork_home`` loads the clean causal view
of a checkpoint and writes a separate home, and ``canon_home`` builds the
synthetic Spamuel canon once and caches the conversion by content hash.

The package overview is in ``simulation/__init__.py``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from contextlib import closing

import yaml
from pydantic import BaseModel

from pm.app.character_home import CharacterFile, CharacterHome
from pm.host.durable_files import ProcessLock, atomic_json
from pm.memory.store import MemoryStore
from pm.llm.config import load_config
from pm.memory.embeddings import EmbeddingService
from pm.memory.echo_calibration import POLICY, dataset_digest
from pm.memory.checkpoint import copy_database
from pm.paths import REPO_ROOT
from pm.records.mental_state import PersonalityProfile


DEFAULT_HOMES = Path.home() / ".pm" / "private-machine"
DEFAULT_RUNS = REPO_ROOT / ".runtime" / "simulation"
CANON = REPO_ROOT / "test_data" / "personas" / "spamuel" / "canon.yaml"


class DiscoveredHome(BaseModel):
    """Browser identity and person names read from one character home."""

    id: str
    name: str
    folder: str
    user: str


def homes(root: Path) -> list[DiscoveredHome]:
    """List character homes. Cache, run, and log folders are not personas.

    Each row carries the resolved ``id`` path, the companion ``name``, the
    ``folder`` name, and the ``user`` name. A folder without a checkpoint is
    skipped, because a home without a ghost cannot be forked.
    """
    result: list[DiscoveredHome] = []
    for folder, directories, files in root.walk():
        directories.sort()
        if "character.yaml" not in files:
            continue
        # A home may contain thousands of captures. Its descendants belong to the same character.
        directories.clear()
        home = CharacterHome(folder)
        if home.ghost_db.exists():
            persona = home.load_character()
            result.append(DiscoveredHome(id=str(home.root.resolve()), name=persona.companion_name,
                                         folder=home.root.name, user=persona.user_name))
    return result


def write_home(store: MemoryStore, destination: Path) -> CharacterHome:
    """Create a new home from a complete store. Existing homes raise FileExistsError."""
    destination.mkdir(parents=True, exist_ok=False)
    home = CharacterHome(destination)
    config = store.ghost_config.model_dump(mode="json")
    card = CharacterFile.model_validate({key: config[key] for key in CharacterFile.model_fields})
    home.character_yaml.write_text(yaml.safe_dump(card.model_dump(mode="json"), allow_unicode=True, sort_keys=False), encoding="utf-8")
    traits = PersonalityProfile.init_from_vector(store.ghost_config.personality_profile)
    atomic_json(home.personality_json, traits.model_dump())
    if store.checkpoint is not None and store.checkpoint.exists():
        copy_database(store.checkpoint, home.ghost_db)
    else:
        store.backup(home.ghost_db)
    return home


def canon_home(destination: Path, *, cache_root: Path = DEFAULT_RUNS / "seeds",
               config: str | Path | None = None) -> CharacterHome:
    """Fork a prepared seed. Offline imports can omit the serving configuration."""
    seed = fresh_spamuel_source(cache_root, config=config)
    return write_home(MemoryStore.from_checkpoint(seed.ghost_db), destination)


def fresh_spamuel_source(cache_root: Path, *, config: str | Path | None = None) -> CharacterHome:
    """Prepare once per encoder and corpus, publishing only a complete immutable fork.

    The mutable conversion cache is per encoder. A label change reuses those
    expensive vectors while creating a new calibrated seed for future forks.
    """
    digest = hashlib.sha256(CANON.read_bytes()).hexdigest()
    service = EmbeddingService(load_config(config).embedding) if config is not None else None
    identity = digest
    if service is not None:
        digest += "-" + service.config.compiler_profile().fingerprint()
        identity = hashlib.sha256((digest + dataset_digest() + POLICY).encode()).hexdigest()
    cached = cache_root / f"spamuel-{digest}.db"
    seed = CharacterHome(cache_root / identity)
    if seed.ghost_db.is_file():
        return seed
    with closing(ProcessLock(cache_root / ".canon.lock").acquire(wait=True)):
        if not seed.ghost_db.is_file():
            if not cached.exists():
                MemoryStore.from_yaml(CANON, checkpoint=cached).save()
            store = MemoryStore.from_checkpoint(cached)
            if service is not None:
                store.initialize_embeddings(service)
            with TemporaryDirectory(dir=cache_root) as staging:
                prepared = write_home(store, Path(staging) / "home")
                prepared.root.rename(seed.root)
    return seed


def fork_home(source: Path, destination: Path, *, snapshot: Path | None = None) -> CharacterHome:
    """Fork the clean causal view. Preserve the original home and raw history."""
    home = CharacterHome(source)
    checkpoint = snapshot or home.ghost_db
    store = MemoryStore.from_checkpoint(checkpoint)
    created = write_home(store, destination)
    if home.character_yaml.exists():
        shutil.copyfile(home.character_yaml, created.character_yaml)
    if home.personality_json.exists():
        shutil.copyfile(home.personality_json, created.personality_json)
    exports = home.root / "optimizations"
    if checkpoint.resolve() == home.ghost_db.resolve() and exports.is_dir():
        for recipe in exports.glob("*/*.yaml"):
            target = created.root / "optimizations" / recipe.relative_to(exports)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(recipe, target)
    clock = (home.root / "runtime/clock.json" if checkpoint.resolve() == home.ghost_db.resolve() else
             checkpoint.with_suffix(".json") if checkpoint.parent.name == "snapshots" else None)
    if clock is not None and clock.exists():
        target = created.root / "runtime/clock.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clock, target)
    return created
