"""Store immutable compiler inputs beside the ghost and reconstruct builds offline.

A build records everything needed for selection. Each actual inference has a
separate attempt ID, exact wire body, validation outcome and one row per POST.
Debugging and replay open this database without a model session or memory store.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from itertools import batched, chain
import json
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, RootModel
from pm.context_render.compiler import BuildSnapshot, BuiltPrompt, ContinuationState, Plan, PreparedInputs, PromptCompiler, ResolvedSpec
from pm.llm.chat_protocol import ChatProfile, FittedChatRequest, PreparedChat, prepare_chat
from pm.llm.compiler_exchange import HttpAttempt
from pm.llm.completion import ProviderTokenUsage
from pm.context_render.provenance import RuleReturn, source_revisions


class SavedBuild(BaseModel):
    model_config = ConfigDict(frozen=True)
    plan: Plan
    snapshot: BuildSnapshot
    prepared: PreparedInputs
    built: BuiltPrompt
    continuation: ContinuationState | None = None
    wire: PreparedChat
    request_hash: str


class BuildArtifacts(BaseModel):
    """Content addresses for one build. Repairs and experiments share immutable input blobs."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    storage_version: Literal[2] = 2
    plan: str
    snapshot: str
    prepared: str
    built: str
    wire: str
    continuation: str | None
    parent_build_id: str | None
    request_hash: str


class StoredBuild(RootModel[BuildArtifacts | SavedBuild]):
    """Read both the original whole-build encoding and the split artifact index."""


class AttemptReceipt(BaseModel):
    attempt_id: str
    build_id: str
    parent_attempt: str | None
    request_hash: str
    wire: PreparedChat
    status: str
    started_utc: str
    elapsed_seconds: float | None = None
    provider: str | None = None
    usage: ProviderTokenUsage | None = None
    response: str | None = None
    diagnostic: str | None = None
    parsed: str | None = None


class BuildFailure(BaseModel):
    failure_id: str
    created_utc: str
    plan: Plan
    snapshot: BuildSnapshot
    prepared: PreparedInputs | None
    diagnostic: str


class BuildListing(BaseModel):
    build_id: str
    prompt_id: str
    created_utc: str


class BuildTiming(BaseModel):
    build_id: str
    observation_id: str
    binding_seconds: float | None
    preparation_seconds: float
    selection_seconds: float
    encoding_seconds: float
    storage_seconds: float


class SourceFileReceipt(BaseModel):
    path: str
    local_path: str
    digest: str
    commit_hash: str
    state: str


class RenderObservation(BaseModel):
    build_artifacts: str
    compiler_version: str
    plan_hash: str
    sources: list[SourceFileReceipt]
    returns: list[str]
    tracing_warning: str | None = None


class TraceBlobs:
    """Prepare one build's content addresses before reserving the ghost's SQLite writer."""

    def __init__(self) -> None:
        self.bodies: dict[str, str] = {}  # pm-lint: allow PM004 -- immutable artifact text keyed by SHA-256

    def add(self, body: str) -> str:
        digest = sha256(body.encode("utf-8")).hexdigest()
        self.bodies[digest] = body
        return digest

    def insert(self, db: sqlite3.Connection) -> None:
        # A step per renderer return can give up the GIL hundreds of times while
        # blocking all other writers. Bind two parameters per blob, below SQLite's
        # historical 999-variable limit, without embedding any text in the SQL.
        for batch in batched(self.bodies.items(), 400):
            values = ",".join(["(?,?)"] * len(batch))
            db.execute("INSERT OR IGNORE INTO compiler_blobs VALUES " + values, tuple(chain.from_iterable(batch)))


def record_uses_json(built: BuiltPrompt) -> str:
    """Encode the record index for one set-based SQLite insert, including identity evidence."""
    selected = set(built.presentation.displayed_keys)
    uses = [(item.record_id, item.key, item.key in selected)
            for item in built.semantic.occurrences if item.record_id is not None]
    uses.extend((source_id, item.key, item.key in selected)
                for item in built.semantic.occurrences for source_id in item.identity_source_ids)
    return json.dumps(uses, ensure_ascii=False)  # pm-lint: allow PM007 -- SQL rows for json_each, bound as one parameter


def encode_built(built: BuiltPrompt) -> PreparedChat:
    """Pure transport preparation using only the captured profile and sampler."""
    binding = built.binding
    limits = binding.render_settings
    profile = ChatProfile(endpoint=binding.endpoint_id, model=binding.model_id, provider=binding.provider_id,
                          banned_providers=binding.banned_providers,
                          require_reasoning=binding.require_reasoning, output_tokens=limits.reserved_output_tokens)
    request = FittedChatRequest(built.rendered, built.generation, limits)
    return prepare_chat(request, profile, binding.seed)


def request_identity(model_profile: str, wire: PreparedChat) -> str:
    return sha256((model_profile + "\0" + wire.body).encode("utf-8")).hexdigest()


class TraceStore:
    """One local SQLite journal. Identical artifacts share a content digest."""

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = path.resolve()
        self.read_only = read_only
        self.observed_rules: tuple[RuleReturn, ...] = ()
        self.tracing_warning = ""
        renderer = Path(__file__).parent / "compiler"
        self.source_files: tuple[Path, ...] = (renderer / "plan.py", renderer / "presentation.py",
            renderer / "display_fields.py", renderer / "preparation.py", renderer / "render_map.py",
            renderer.parent / "identity.py", renderer.parent.parent / "memory" / "identity_facts.py")
        if read_only:
            if not self.path.is_file():
                raise FileNotFoundError(self.path)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS compiler_blobs(
                    digest TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS compiler_builds(
                    build_id TEXT PRIMARY KEY, prompt_id TEXT NOT NULL, created_utc TEXT NOT NULL,
                    digest TEXT NOT NULL REFERENCES compiler_blobs(digest));
                CREATE INDEX IF NOT EXISTS compiler_prompt_index ON compiler_builds(prompt_id,created_utc);
                CREATE TABLE IF NOT EXISTS compiler_build_sources(build_id TEXT NOT NULL REFERENCES compiler_builds,
                    path TEXT NOT NULL, digest TEXT NOT NULL REFERENCES compiler_blobs,
                    PRIMARY KEY(build_id,path,digest));
                CREATE TABLE IF NOT EXISTS compiler_source_versions(build_id TEXT NOT NULL,path TEXT NOT NULL,
                    digest TEXT NOT NULL, local_path TEXT NOT NULL, commit_hash TEXT NOT NULL, state TEXT NOT NULL,
                    PRIMARY KEY(build_id,path,digest,commit_hash,state));
                CREATE TABLE IF NOT EXISTS compiler_rule_returns(build_id TEXT NOT NULL, digest TEXT NOT NULL,
                    PRIMARY KEY(build_id,digest));
                CREATE TABLE IF NOT EXISTS compiler_trace_warnings(build_id TEXT NOT NULL, warning TEXT NOT NULL,
                    PRIMARY KEY(build_id,warning));
                CREATE TABLE IF NOT EXISTS compiler_render_observations(id INTEGER PRIMARY KEY,build_id TEXT NOT NULL,
                    created_utc TEXT NOT NULL, digest TEXT NOT NULL REFERENCES compiler_blobs);
                CREATE INDEX IF NOT EXISTS compiler_observation_build ON compiler_render_observations(build_id,id);
                CREATE INDEX IF NOT EXISTS compiler_build_date ON compiler_builds(created_utc DESC,build_id);
                CREATE TABLE IF NOT EXISTS compiler_build_overviews(
                    build_id TEXT PRIMARY KEY, parent_build_id TEXT, invocation TEXT NOT NULL, projection TEXT,
                    input_excerpt TEXT NOT NULL, model TEXT NOT NULL, estimated_tokens INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS compiler_record_uses(
                    record_id INTEGER NOT NULL, build_id TEXT NOT NULL REFERENCES compiler_builds, candidate TEXT NOT NULL,
                    included INTEGER NOT NULL, PRIMARY KEY(record_id,build_id,candidate));
                CREATE TABLE IF NOT EXISTS compiler_inputs(build_id TEXT PRIMARY KEY REFERENCES compiler_builds,
                    digest TEXT NOT NULL REFERENCES compiler_blobs(digest));
                CREATE TABLE IF NOT EXISTS compiler_discovery(model_profile TEXT NOT NULL,
                    digest TEXT NOT NULL REFERENCES compiler_blobs(digest), first_seen_utc TEXT NOT NULL,
                    PRIMARY KEY(model_profile,digest));
                CREATE TABLE IF NOT EXISTS compiler_build_timings(
                    observation_id TEXT PRIMARY KEY,build_id TEXT NOT NULL REFERENCES compiler_builds,
                    receipt TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS compiler_failures(id TEXT PRIMARY KEY,created_utc TEXT NOT NULL,
                    plan TEXT NOT NULL,snapshot TEXT NOT NULL,prepared TEXT,diagnostic TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS compiler_attempts(attempt_id TEXT PRIMARY KEY,
                    build_id TEXT NOT NULL REFERENCES compiler_builds, receipt TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS compiler_attempt_build ON compiler_attempts(build_id);
                CREATE TABLE IF NOT EXISTS compiler_posts(post_id TEXT PRIMARY KEY,
                    attempt_id TEXT NOT NULL REFERENCES compiler_attempts, started_utc TEXT NOT NULL,
                    queue_seconds REAL NOT NULL,elapsed_seconds REAL,status_code INTEGER,cache_status TEXT,
                    diagnostic TEXT,response BLOB);
                CREATE INDEX IF NOT EXISTS compiler_posts_attempt ON compiler_posts(attempt_id);
            """)

    def connect(self) -> sqlite3.Connection:
        if self.read_only:
            return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=30)
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @staticmethod
    def write_blob(db: sqlite3.Connection, body: str) -> str:
        digest = sha256(body.encode("utf-8")).hexdigest()
        db.execute("INSERT OR IGNORE INTO compiler_blobs VALUES(?,?)", (digest, body))
        return digest

    def save(self, build: SavedBuild) -> None:
        """Capture a complete render before one short, atomic write alongside live memory."""
        sources = source_revisions(self.source_files)
        blobs = TraceBlobs()
        continuation_digest = None
        if build.continuation is not None:
            continuation_digest = blobs.add(build.continuation.model_dump_json())  # pm-lint: allow PM007 -- frozen step artifact
        index = BuildArtifacts(
            plan=blobs.add(build.plan.model_dump_json()),  # pm-lint: allow PM007 -- content-addressed plan
            snapshot=blobs.add(build.snapshot.model_dump_json()),  # pm-lint: allow PM007 -- content-addressed source snapshot
            prepared=blobs.add(build.prepared.model_dump_json()),  # pm-lint: allow PM007 -- captured selection features
            built=blobs.add(build.built.model_dump_json()),  # pm-lint: allow PM007 -- framed output and decisions
            wire=blobs.add(build.wire.model_dump_json()),  # pm-lint: allow PM007 -- prepared transport bytes
            continuation=continuation_digest, parent_build_id=build.built.parent_build_id, request_hash=build.request_hash)
        digest = blobs.add(index.model_dump_json())  # pm-lint: allow PM007 -- atomic build artifact index
        observation = RenderObservation(build_artifacts=digest, compiler_version=build.plan.compiler_version,
            plan_hash=build.plan.plan_hash, sources=[], returns=[], tracing_warning=self.tracing_warning)
        for source in sources:
            observation.sources.append(SourceFileReceipt(path=source.path, local_path=source.local_path,
                digest=blobs.add(source.body), commit_hash=source.commit, state=source.state))
        for witness in self.observed_rules:
            observation.returns.append(blobs.add(witness.model_dump_json()))  # pm-lint: allow PM007 -- archive each renderer return
        observation_json = observation.model_dump_json()  # pm-lint: allow PM007 -- immutable render observation
        receipt = blobs.add(observation_json)
        uses = record_uses_json(build.built)
        build_id = build.built.build_id
        with closing(self.connect()) as db, db:
            blobs.insert(db)
            db.execute("INSERT OR IGNORE INTO compiler_builds VALUES(?,?,?,?)",
                       (build_id, build.plan.contract.prompt_id, datetime.now(timezone.utc).isoformat(), digest))
            actual = db.execute("SELECT digest FROM compiler_builds WHERE build_id=?", (build_id,)).fetchone()
            if actual[0] != digest:
                previous = self.restore_build(db, actual[0])
                previous = previous.model_copy(update={"built": previous.built.model_copy(update={"spans": build.built.spans})})  # pm-lint: allow PM005 -- compare a prior immutable build using the newly observed debug coordinates
                if previous != build:
                    raise ValueError(f"Different artifacts share build ID {build_id}.")
                db.execute("UPDATE compiler_builds SET digest=? WHERE build_id=?", (digest, build_id))

            # Use the exact source and rule receipts saved in the observation.
            db.execute("""INSERT OR IGNORE INTO compiler_build_sources
                SELECT ?, json_extract(value,'$.path'), json_extract(value,'$.digest')
                FROM json_each(?, '$.sources')""", (build_id, observation_json))
            db.execute("""INSERT OR IGNORE INTO compiler_source_versions
                SELECT ?, json_extract(value,'$.path'), json_extract(value,'$.digest'),
                       json_extract(value,'$.local_path'), json_extract(value,'$.commit_hash'), json_extract(value,'$.state')
                FROM json_each(?, '$.sources')""", (build_id, observation_json))
            db.execute("INSERT OR IGNORE INTO compiler_build_overviews VALUES(?,?,?,?,?,?,?)", (
                build_id, build.built.parent_build_id, build.snapshot.invocation_id,
                build.plan.spec.projection, build.snapshot.query[:180], build.built.binding.model_id,
                build.built.budget.estimated_tokens))
            db.execute("""INSERT OR IGNORE INTO compiler_rule_returns
                SELECT ?, value FROM json_each(?, '$.returns')""", (build_id, observation_json))
            if observation.tracing_warning:
                db.execute("INSERT OR IGNORE INTO compiler_trace_warnings VALUES(?,?)", (build_id, observation.tracing_warning))
            db.execute("INSERT INTO compiler_render_observations(build_id,created_utc,digest) VALUES(?,?,?)",
                       (build_id, datetime.now(timezone.utc).isoformat(), receipt))
            db.execute("""INSERT OR IGNORE INTO compiler_record_uses
                SELECT json_extract(value,'$[0]'), ?, json_extract(value,'$[1]'), json_extract(value,'$[2]')
                FROM json_each(?)""", (build_id, uses))

    def record_discovery(self, model_profile: str, catalog_json: str) -> None:
        with closing(self.connect()) as db, db:
            digest = self.write_blob(db, catalog_json)
            db.execute("INSERT OR IGNORE INTO compiler_discovery VALUES(?,?,?)",
                       (model_profile, digest, datetime.now(timezone.utc).isoformat()))

    def record_timing(self, observation: BuildTiming) -> None:
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO compiler_build_timings VALUES(?,?,?)",
                       (observation.observation_id, observation.build_id, observation.model_dump_json()))  # pm-lint: allow PM007 -- measured build latency

    def timings(self, build_id: str) -> tuple[BuildTiming, ...]:
        with closing(self.connect()) as db:
            # Journals from before build observation support have inference timings only.
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='compiler_build_timings'").fetchone():
                return ()
            rows = db.execute("SELECT receipt FROM compiler_build_timings WHERE build_id=? ORDER BY rowid", (build_id,))
            return tuple(BuildTiming.model_validate_json(row[0]) for row in rows)

    def record_input(self, build_id: str, request: BaseModel) -> None:
        body = request.model_dump_json()  # pm-lint: allow PM007 -- authorized workflow replay input
        with closing(self.connect()) as db, db:
            digest = self.write_blob(db, body)
            db.execute("INSERT OR IGNORE INTO compiler_inputs VALUES(?,?)", (build_id, digest))
            previous = db.execute("SELECT digest FROM compiler_inputs WHERE build_id=?", (build_id,)).fetchone()
            if previous[0] != digest:
                raise ValueError(f"Workflow inputs disagree for build {build_id}.")

    def read_input(self, build_id: str) -> str:
        body = self.workflow_input(build_id)
        if body is None:
            raise KeyError(f"No original workflow input for build {build_id} in {self.path}.")
        return body

    def workflow_input(self, build_id: str) -> str | None:
        """A generic compiler chain may have a source snapshot without a separate host request."""
        with closing(self.connect()) as db:
            row = db.execute("SELECT digest FROM compiler_inputs WHERE build_id=?", (build_id,)).fetchone()
            if row is not None:
                return self.artifact_body(db, row[0])
            # A repaired or subsequent step shares the workflow input of the
            # root. The older journal stores that link inside the whole build.
            parent = db.execute("""
                SELECT COALESCE(json_extract(body,'$.parent_build_id'),json_extract(body,'$.built.parent_build_id'))
                FROM compiler_builds JOIN compiler_blobs USING(digest) WHERE build_id=?
            """, (build_id,)).fetchone()
            if parent is None:
                raise KeyError(f"No compiler build {build_id} in {self.path}.")
            if parent[0] is None:
                return None
            row = db.execute("SELECT digest FROM compiler_inputs WHERE build_id=?", (parent[0],)).fetchone()
            return self.artifact_body(db, row[0]) if row is not None else None

    def load(self, build_id: str) -> SavedBuild:
        with closing(self.connect()) as db:
            row = db.execute("SELECT digest FROM compiler_builds WHERE build_id=?", (build_id,)).fetchone()
            if row is None:
                raise KeyError(f"No compiler build {build_id} in {self.path}.")
            return self.restore_build(db, row[0])

    def restore_build(self, db: sqlite3.Connection, digest: str) -> SavedBuild:
        """Verify and decode a build using the caller's current SQLite transaction."""
        stored = StoredBuild.model_validate_json(self.artifact_body(db, digest)).root
        if isinstance(stored, SavedBuild):
            return stored
        continuation = None
        if stored.continuation is not None:
            continuation = ContinuationState.model_validate_json(self.artifact_body(db, stored.continuation))
        return SavedBuild(plan=Plan.model_validate_json(self.artifact_body(db, stored.plan)),
            snapshot=BuildSnapshot.model_validate_json(self.artifact_body(db, stored.snapshot)),
            prepared=PreparedInputs.model_validate_json(self.artifact_body(db, stored.prepared)),
            built=BuiltPrompt.model_validate_json(self.artifact_body(db, stored.built)),
            wire=PreparedChat.model_validate_json(self.artifact_body(db, stored.wire)),
            request_hash=stored.request_hash, continuation=continuation)

    def artifact_body(self, db: sqlite3.Connection, digest: str) -> str:
        row = db.execute("SELECT body FROM compiler_blobs WHERE digest=?", (digest,)).fetchone()
        if row is None:
            raise KeyError(f"Missing compiler artifact {digest} in {self.path}.")
        body: str = row[0]
        if sha256(body.encode("utf-8")).hexdigest() != digest:
            raise ValueError(f"Corrupt compiler artifact {digest} in {self.path}.")
        return body

    def builds(self, prompt_id: str | None = None) -> tuple[BuildListing, ...]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT build_id,prompt_id,created_utc FROM compiler_builds "
                "WHERE (? IS NULL OR prompt_id=?) ORDER BY created_utc DESC", (prompt_id, prompt_id)).fetchall()
        return tuple(BuildListing(build_id=row[0], prompt_id=row[1], created_utc=row[2]) for row in rows)

    def record_failure(self, plan: Plan, snapshot: BuildSnapshot, prepared: PreparedInputs | None,
                       diagnostic: str) -> None:
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO compiler_failures VALUES(?,?,?,?,?,?)", (
                uuid4().hex, datetime.now(timezone.utc).isoformat(),
                plan.model_dump_json(), snapshot.model_dump_json(),  # pm-lint: allow PM007 -- failed build evidence
                prepared.model_dump_json() if prepared else None, diagnostic))  # pm-lint: allow PM007 -- failed preparation

    def failures(self, prompt_id: str | None = None) -> tuple[BuildFailure, ...]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT id,created_utc,plan,snapshot,prepared,diagnostic FROM compiler_failures "
                "WHERE (? IS NULL OR json_extract(plan,'$.contract.prompt_id')=?) ORDER BY created_utc DESC",
                (prompt_id, prompt_id)).fetchall()
        recorded: list[BuildFailure] = []
        for identifier, created, plan, snapshot, prepared, diagnostic in rows:
            recorded.append(BuildFailure(failure_id=identifier, created_utc=created, plan=Plan.model_validate_json(plan),
                snapshot=BuildSnapshot.model_validate_json(snapshot),
                prepared=PreparedInputs.model_validate_json(prepared) if prepared is not None else None,
                diagnostic=diagnostic))
        return tuple(recorded)

    def chain_attempts(self, build_id: str) -> tuple[AttemptReceipt, ...]:
        """Include repaired child requests so resource and quality comparisons count every sample."""
        with closing(self.connect()) as db:
            rows = db.execute("""
                -- A declared chain sends only step builds. Its first attempt has
                -- no parent attempt, but its stored continuation names the root.
                WITH RECURSIVE chain(id,receipt) AS (
                    SELECT attempt_id,receipt FROM compiler_attempts WHERE build_id=?
                    UNION
                    SELECT a.attempt_id,a.receipt FROM compiler_attempts a
                    JOIN compiler_builds b ON b.build_id=a.build_id
                    JOIN compiler_blobs artifact ON artifact.digest=b.digest
                    WHERE NOT EXISTS (SELECT 1 FROM compiler_attempts WHERE build_id=?)
                        AND json_extract(a.receipt,'$.parent_attempt') IS NULL
                        AND COALESCE(json_extract(artifact.body,'$.parent_build_id'),
                                     json_extract(artifact.body,'$.continuation.parent_build_id'))=?
                    UNION
                    SELECT a.attempt_id,a.receipt FROM compiler_attempts a
                    JOIN chain ON json_extract(a.receipt,'$.parent_attempt')=chain.id
                )
                SELECT receipt FROM chain ORDER BY json_extract(receipt,'$.started_utc')
            """, (build_id, build_id, build_id)).fetchall()
        return tuple(AttemptReceipt.model_validate_json(row[0]) for row in rows)

    def record_attempt(self, attempt: AttemptReceipt) -> None:
        body = attempt.model_dump_json()  # pm-lint: allow PM007 -- validation attempt receipt
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO compiler_attempts VALUES(?,?,?) ON CONFLICT(attempt_id) "
                       "DO UPDATE SET receipt=excluded.receipt",
                       (attempt.attempt_id, attempt.build_id, body))

    def attempts(self, build_id: str) -> tuple[AttemptReceipt, ...]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT receipt FROM compiler_attempts WHERE build_id=? ORDER BY rowid",
                              (build_id,)).fetchall()
        return tuple(AttemptReceipt.model_validate_json(row[0]) for row in rows)

    def posts(self, attempt_id: str) -> tuple[HttpAttempt, ...]:
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT post_id,attempt_id,started_utc,queue_seconds,elapsed_seconds,"
                "status_code,cache_status,diagnostic FROM compiler_posts WHERE attempt_id=? ORDER BY rowid",
                (attempt_id,)).fetchall()
        return tuple(HttpAttempt.model_validate(dict(row)) for row in rows)  # pm-lint: allow PM005 -- SQLite row decoding


class ReplayService:
    def __init__(self, store: TraceStore) -> None:
        self.store = store

    def render_exact(self, build_id: str) -> BuiltPrompt:
        return self.rebuild_exact(self.store.load(build_id))

    @staticmethod
    def rebuild_exact(saved: SavedBuild) -> BuiltPrompt:
        build_id = saved.built.build_id
        plan = PromptCompiler().compile(saved.plan.contract, saved.plan.spec, saved.plan.binding)
        rebuilt = plan.build(saved.snapshot, saved.prepared, saved.continuation, frozen_prefix=saved.built.semantic.frozen_prefix)
        if not rebuilt.same_model_input(saved.built):
            raise ValueError(f"Replay differs from build {build_id}. Inspect compiler and tokenizer revisions.")
        wire = encode_built(rebuilt)
        if wire != saved.wire or request_identity(plan.binding.model_profile, wire) != saved.request_hash:
            raise ValueError(f"Protocol replay differs from saved request {saved.request_hash}.")
        return rebuilt

    def reselect(self, build_id: str, spec: ResolvedSpec) -> BuiltPrompt:
        saved = self.store.load(build_id)
        if spec.projection != saved.plan.spec.projection:
            raise ValueError("A projection change needs the workflow's frozen request. Use the triage playground.")
        binding = saved.plan.binding.model_copy(update={"offline_experiment": True})  # pm-lint: allow PM005 -- sealed offline selection, never an active deployment
        plan = PromptCompiler().compile(saved.plan.contract, spec, binding)
        return plan.build(saved.snapshot, saved.prepared, frozen_prefix=saved.built.semantic.frozen_prefix)
