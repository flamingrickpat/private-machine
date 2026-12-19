"""Pin prompt bundles for one character/model/base revision and activate reviewed changes.

This database is operator configuration. A feedback entry, experiment or activation
never creates a fictional memory. An invocation keeps the returned binding through
its repairs even if a later invocation selects another generation.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from difflib import unified_diff
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
import sqlite3
import yaml
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from pm.context_render.compiler import ResolvedSpec, SourcePolicy
from pm.context_render.compiler.overlay import SparseOverlay, selection_receipts
from pm.context_render.provenance import source_revisions
from pm.utils.yaml_text import LiteralTextDumper
from pm.context_render.compiler.retrieval import ReviewedRetrieval


class FrozenRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


def fingerprint(record: BaseModel) -> str:
    """Identify a versioned declaration with deterministic Pydantic JSON encoding."""
    body = record.model_dump_json()  # pm-lint: allow PM007 -- immutable deployment artifact
    return sha256(body.encode("utf-8")).hexdigest()


class DeploymentScope(FrozenRecord):
    prompt_id: str
    profile_id: str
    ghost_id: str
    base_hash: str
    contract_hash: str = ""
    response_schema_hash: str = ""


class Bundle(FrozenRecord):
    scope: DeploymentScope
    parent_bundle: str | None
    spec: ResolvedSpec
    provenance: str = Field(min_length=1)
    patch: SparseOverlay | None = None


class DeploymentBinding(FrozenRecord):
    scope: DeploymentScope
    bundle_id: str
    generation: int
    spec: ResolvedSpec


class ReviewedLayout(FrozenRecord):
    """A workflow-owned rendering choice. Only order, projection and headings travel with it."""

    source_file: str
    source_sha256: str
    local_path: str = ""
    source_commit: str = ""
    source_state: str = "not recorded"
    prompt_id: str
    contract_version: str
    projection: str
    layout: tuple[str, ...]
    headings: dict[str, str]  # pm-lint: allow PM004 -- headings keyed by declared prompt section

    @classmethod
    def from_repository(cls, source: Path, repository_root: Path) -> ReviewedLayout:
        recipe = ResolvedSpec.load(source)
        if recipe.projection is None:
            raise ValueError(f"Reviewed layout {source} requires a named workflow projection.")
        revision = source_revisions((source,))[0]
        headings = {section.source: section.label for section in recipe.sources}
        return cls(source_file=source.relative_to(repository_root).as_posix(), source_sha256=sha256(source.read_bytes()).hexdigest(),
                   local_path=revision.local_path, source_commit=revision.commit, source_state=revision.state,
                   prompt_id=recipe.prompt_id, contract_version=recipe.contract_version,
                   projection=recipe.projection, layout=recipe.layout, headings=headings)  # pm-lint: allow PM005 -- declared section name to its reviewed heading

    def apply(self, base: ResolvedSpec) -> ResolvedSpec:
        if (base.prompt_id != self.prompt_id or base.contract_version != self.contract_version
                or sorted(base.layout) != sorted(self.layout)):
            raise ValueError("The reviewed layout must contain the same task contract and sections as the active recipe.")
        policies = {item.source: item for item in base.sources}
        for source, heading in self.headings.items():
            section = policies.get(source, SourcePolicy(source=source))
            policies[source] = section.model_copy(update={"label": heading})  # pm-lint: allow PM005 -- change only the reviewed heading
        return base.model_copy(update={"projection": self.projection, "layout": self.layout,  # pm-lint: allow PM005 -- repository-reviewed rendering change
                                       "sources": tuple(policies.values())})


class GateStatus(StrEnum):
    Eligible = "eligible"
    Rejected = "rejected"
    Inconclusive = "inconclusive"


class ReleaseDecision(FrozenRecord):
    run_id: str
    manifest_hash: str
    case_set_hash: str
    expected_bundle: str
    expected_generation: int
    candidate_bundle: str
    status: GateStatus
    reasons: tuple[str, ...]
    independent_groups: int
    paired_quality_lower: float | None
    mean_input_saving: float | None
    peak_target_posts: int = 0
    candidate_p95_seconds: float | None = None


class FeedbackKind(StrEnum):
    Observation = "observation"
    Selection = "selection"
    Instructions = "instructions"
    Execution = "execution"
    Scheduling = "scheduling"
    Unreviewed = "unreviewed"


class OperatorFeedback(FrozenRecord):
    ghost_id: str = Field(min_length=1)
    build_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    body: str = Field(min_length=1)
    diagnosis: FeedbackKind


class ActivationConflict(RuntimeError):
    """The operator or another process changed the expected generation."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS deployment_bundles (
    bundle_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, manifest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS active_bundles (
    scope_id TEXT PRIMARY KEY, bundle_id TEXT NOT NULL REFERENCES deployment_bundles,
    generation INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_overlays (
    bundle_id TEXT PRIMARY KEY REFERENCES deployment_bundles,
    parent_bundle TEXT NOT NULL REFERENCES deployment_bundles,
    yaml_diff TEXT NOT NULL, provenance TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS activation_events (
    event_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, from_bundle TEXT NOT NULL REFERENCES deployment_bundles,
    to_bundle TEXT NOT NULL REFERENCES deployment_bundles, generation INTEGER NOT NULL, reason TEXT NOT NULL, utc TEXT NOT NULL,
    UNIQUE(scope_id, generation)
);
CREATE TABLE IF NOT EXISTS release_decisions (
    decision_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, case_set_hash TEXT NOT NULL, receipt TEXT NOT NULL,
    UNIQUE(scope_id, case_set_hash)
);
CREATE TABLE IF NOT EXISTS release_cases (
    scope_id TEXT NOT NULL, build_id TEXT NOT NULL, run_id TEXT NOT NULL,
    PRIMARY KEY (scope_id,build_id)
);
CREATE TABLE IF NOT EXISTS selected_candidates (
    bundle_id TEXT NOT NULL REFERENCES deployment_bundles, manifest_hash TEXT NOT NULL,
    selection_run TEXT NOT NULL, PRIMARY KEY(bundle_id,manifest_hash)
);
CREATE TABLE IF NOT EXISTS development_cases (
    scope_id TEXT NOT NULL, evidence_key TEXT NOT NULL, PRIMARY KEY(scope_id,evidence_key)
);
CREATE TABLE IF NOT EXISTS operator_feedback (
    feedback_id TEXT PRIMARY KEY, ghost_id TEXT NOT NULL, build_id TEXT NOT NULL, receipt TEXT NOT NULL, utc TEXT NOT NULL
);
"""


class BundleService:
    def __init__(self, database: Path, *, read_only: bool = False) -> None:
        self.database: Path = database
        self.read_only = read_only
        if read_only:
            return
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as connection:
            connection.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        if self.read_only:
            connection = sqlite3.connect(self.database.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        else:
            connection = sqlite3.connect(self.database, timeout=30)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.row_factory = sqlite3.Row
        return connection

    def save_bundle(self, connection: sqlite3.Connection, bundle: Bundle) -> str:
        bundle_id = fingerprint(bundle)
        body = bundle.model_dump_json()  # pm-lint: allow PM007 -- immutable SQLite artifact
        connection.execute("INSERT OR IGNORE INTO deployment_bundles VALUES (?,?,?)",
                           (bundle_id, fingerprint(bundle.scope), body))
        return bundle_id

    def load_bundle(self, bundle_id: str) -> Bundle:
        with closing(self.connect()) as connection:
            row = connection.execute("SELECT manifest FROM deployment_bundles WHERE bundle_id=?", (bundle_id,)).fetchone()
        if row is None:
            raise KeyError(f"No retained compiler bundle {bundle_id}")
        body = row["manifest"]
        if sha256(body.encode("utf-8")).hexdigest() != bundle_id:
            raise ValueError(f"Corrupt compiler bundle {bundle_id}")
        return Bundle.model_validate_json(body)

    def pin(self, prompt_id: str, profile_id: str, ghost_id: str, base: ResolvedSpec, *,
            contract_hash: str = "", response_schema_hash: str = "") -> DeploymentBinding:
        """Resolve the live pointer. A read-only study sees a prospective source without installing it."""
        if prompt_id != base.prompt_id or not profile_id or not ghost_id:
            raise ValueError("Bundle scope requires the base prompt ID, deployment profile and character.")
        # A newly supported optional field with its historical default has no effect on a deployed plan.
        sparse_spec = base.model_dump_json(exclude_defaults=True)  # pm-lint: allow PM007 -- stable base identity before overlay resolution
        base_hash = sha256(sparse_spec.encode("utf-8")).hexdigest()
        if bool(contract_hash) != bool(response_schema_hash):
            raise ValueError("A deployment signature requires both contract and response schema fingerprints.")
        scope = DeploymentScope(prompt_id=prompt_id, profile_id=profile_id, ghost_id=ghost_id, base_hash=base_hash,
                                contract_hash=contract_hash, response_schema_hash=response_schema_hash)
        key = fingerprint(scope)
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN" if self.read_only else "BEGIN IMMEDIATE")
            if self.read_only and not connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='active_bundles'").fetchone():
                bundle = Bundle(scope=scope, spec=base, parent_bundle=None, provenance="repository")
                return DeploymentBinding(scope=scope, bundle_id=fingerprint(bundle), generation=0, spec=base)
            row = connection.execute("SELECT bundle_id,generation FROM active_bundles WHERE scope_id=?", (key,)).fetchone()
            if row is None:
                # First prototype databases used a full serialization for the base hash. Reuse an equal
                # validated base so a new optional field does not silently reset that character's active overlay.
                archives = connection.execute("SELECT manifest FROM deployment_bundles JOIN active_bundles USING(scope_id) WHERE "
                    "json_extract(manifest,'$.parent_bundle') IS NULL AND json_extract(manifest,'$.scope.prompt_id')=? "
                    "AND json_extract(manifest,'$.scope.profile_id')=? AND json_extract(manifest,'$.scope.ghost_id')=?",
                    (prompt_id, profile_id, ghost_id)).fetchall()
                for archive in archives:
                    prior = Bundle.model_validate_json(archive["manifest"])
                    if (prior.spec == base and prior.scope.contract_hash == contract_hash
                            and prior.scope.response_schema_hash == response_schema_hash):
                        scope = prior.scope
                        key = fingerprint(scope)
                        row = connection.execute("SELECT bundle_id,generation FROM active_bundles WHERE scope_id=?", (key,)).fetchone()
                        if row is None:
                            raise ValueError(f"Retained deployment scope {key} has no active pointer.")
                        break
            if row is None:
                bundle = Bundle(scope=scope, spec=base, parent_bundle=None, provenance="repository")
                if self.read_only:
                    return DeploymentBinding(scope=scope, bundle_id=fingerprint(bundle), generation=0, spec=base)
                identifier = self.save_bundle(connection, bundle)
                connection.execute("INSERT INTO active_bundles VALUES (?,?,0)", (key, identifier))
                return DeploymentBinding(scope=scope, bundle_id=identifier, generation=0, spec=base)
            identifier = row["bundle_id"]
            generation = row["generation"]
        pinned = self.load_bundle(identifier)
        if pinned.scope != scope:
            raise ValueError(f"Active bundle {identifier} belongs to a different deployment scope.")
        return DeploymentBinding(scope=scope, bundle_id=identifier, generation=generation, spec=pinned.spec)

    def other_overlays(self, scope: DeploymentScope) -> tuple[str, ...]:
        """Find personal changes still active under another source, contract or model."""
        with closing(self.connect()) as connection:
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='active_bundles'").fetchone():
                return ()
            rows = connection.execute("""
                SELECT a.bundle_id FROM active_bundles a JOIN deployment_bundles b USING(bundle_id)
                WHERE a.scope_id<>? AND json_extract(b.manifest,'$.scope.prompt_id')=?
                  AND json_extract(b.manifest,'$.scope.ghost_id')=?
                  AND json_extract(b.manifest,'$.parent_bundle') IS NOT NULL
                ORDER BY a.bundle_id""", (fingerprint(scope), scope.prompt_id, scope.ghost_id))
            return tuple(row["bundle_id"] for row in rows)

    def retain_baseline(self, baseline: DeploymentBinding) -> None:
        """A study may stage the first repository bundle for a new scope without activating it."""
        if baseline.generation == 0:
            source = Bundle(scope=baseline.scope, spec=baseline.spec, parent_bundle=None, provenance="repository")
            if fingerprint(source) == baseline.bundle_id:
                with closing(self.connect()) as connection, connection:
                    self.save_bundle(connection, source)
                return
        existing = self.load_bundle(baseline.bundle_id)
        if existing.scope != baseline.scope or existing.spec != baseline.spec:
            raise ValueError("The study baseline does not match the retained bundle.")

    @staticmethod
    def validate_overlay(base: ResolvedSpec, candidate: ResolvedSpec) -> None:
        if candidate == base:
            return  # The exact retained baseline may predate synchronized parameter receipts.
        if (base.prompt_id, base.spec_version, base.contract_version, base.layout) != (
                candidate.prompt_id, candidate.spec_version, candidate.contract_version, candidate.layout):
            raise ValueError("A sparse deployment overlay must preserve contract, prompt identity and layout.")
        if tuple((block.source, block.role) for block in base.instructions) != tuple(
                (block.source, block.role) for block in candidate.instructions):
            raise ValueError("A text overlay may change only the bodies of declared instruction blocks.")
        permitted = base.model_copy(update={"instructions": candidate.instructions, "params": candidate.params,  # pm-lint: allow PM005 -- explicitly enumerated overlay fields
            "sources": candidate.sources, "combine": candidate.combine, "rank_constant": candidate.rank_constant,
            "oracles": candidate.oracles, "declarations": selection_receipts(base, candidate.params)})
        if permitted != candidate or candidate.params.presentation != base.params.presentation:
            raise ValueError("Changes to layouts, expansion, tunable declarations or rendering require a new base spec.")
        if tuple(item.recipe_hash() for item in base.oracles) != tuple(item.recipe_hash() for item in candidate.oracles):
            raise ValueError("An overlay may recalibrate an oracle; new oracle bindings require a new base spec.")
        for source in base.layout:
            empty = SourcePolicy(source=source)
            before = next((item for item in base.sources if item.source == source), empty)
            after = next((item for item in candidate.sources if item.source == source), empty)
            if before.predicate != after.predicate or before.interleave != after.interleave:
                raise ValueError(f"Overlay for {source} changes eligibility or interleaving.")
            if before.field_layout != after.field_layout:
                raise ValueError(f"Overlay for {source} changes source display permissions.")
            if before.brief != after.brief:
                raise ValueError(f"Overlay for {source} changes the approved summary recipe.")
        if any(item.source not in base.layout for item in candidate.sources):
            raise ValueError("Overlay names a source outside the declared layout.")

    def propose_patch(self, parent_id: str, patch: SparseOverlay, provenance: str) -> str:
        """Retain the exact source patch and resolved result as one immutable bundle."""
        base = self.load_bundle(parent_id)
        return self.propose(parent_id, patch.apply(base.spec), provenance, patch=patch)

    def propose_repository(self, parent_id: str, source: ResolvedSpec, provenance: str) -> str:
        """A remeasured source can win against a personal layout or retrieval overlay."""
        parent = self.load_bundle(parent_id)
        with closing(self.connect()) as connection:
            row = connection.execute("""SELECT bundle_id FROM deployment_bundles
                WHERE scope_id=? AND json_extract(manifest,'$.parent_bundle') IS NULL""",
                (fingerprint(parent.scope),)).fetchone()
        if row is None or self.load_bundle(row["bundle_id"]).spec != source:
            raise ValueError("The proposed source is not the repository baseline of this deployment.")
        if source == parent.spec:
            return parent_id
        retained = Bundle(scope=parent.scope, parent_bundle=parent_id, spec=source, provenance=provenance)
        return self._record_proposal(parent, parent_id, retained)

    def propose(self, parent_id: str, candidate: ResolvedSpec, provenance: str, *, patch: SparseOverlay | None = None) -> str:
        parent = self.load_bundle(parent_id)
        self.validate_overlay(parent.spec, candidate)
        if candidate == parent.spec:
            return parent_id
        if patch is not None and patch.apply(parent.spec) != candidate:
            raise ValueError("The supplied patch does not produce the proposed bundle.")
        retained = Bundle(scope=parent.scope, parent_bundle=parent_id, spec=candidate, provenance=provenance, patch=patch)
        return self._record_proposal(parent, parent_id, retained)

    def propose_reviewed_layout(self, parent_id: str, candidate: ResolvedSpec, provenance: str, layout: ReviewedLayout) -> str:
        """Validate sparse edits against the repository-approved rendering of this same parent."""
        parent = self.load_bundle(parent_id)
        self.validate_overlay(layout.apply(parent.spec), candidate)
        if candidate == parent.spec:
            return parent_id
        retained = Bundle(scope=parent.scope, parent_bundle=parent_id, spec=candidate, provenance=provenance)
        return self._record_proposal(parent, parent_id, retained)

    def propose_reviewed_retrieval(self, parent_id: str, candidate: ResolvedSpec, provenance: str,
                                   reviewed: ReviewedRetrieval) -> str:
        """Only the ranked sources and bound oracle in the repository recipe can be introduced."""
        parent = self.load_bundle(parent_id)
        self.validate_overlay(reviewed.apply(parent.spec), candidate)
        if candidate == parent.spec:
            return parent_id
        retained = Bundle(scope=parent.scope, parent_bundle=parent_id, spec=candidate, provenance=provenance)
        return self._record_proposal(parent, parent_id, retained)

    def _record_proposal(self, parent: Bundle, parent_id: str, retained: Bundle) -> str:
        old_yaml = yaml.dump(parent.spec.model_dump(mode="json"), Dumper=LiteralTextDumper, sort_keys=False)  # pm-lint: allow PM007 -- human-readable immutable configuration diff
        new_yaml = yaml.dump(retained.spec.model_dump(mode="json"), Dumper=LiteralTextDumper, sort_keys=False)  # pm-lint: allow PM007 -- human-readable immutable configuration diff
        difference = "".join(unified_diff(old_yaml.splitlines(True), new_yaml.splitlines(True),
                                          fromfile=parent_id, tofile=fingerprint(retained)))
        with closing(self.connect()) as connection, connection:
            identifier = self.save_bundle(connection, retained)
            connection.execute("INSERT OR IGNORE INTO prompt_overlays VALUES (?,?,?,?)",
                               (identifier, parent_id, difference, retained.provenance))
            return identifier

    def reserve_release(self, scope: DeploymentScope, build_ids: list[str], run_id: str) -> None:
        """Seal even interrupted release comparisons against subsequent candidate selection."""
        key = fingerprint(scope)
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            for build_id in build_ids:
                exposed = connection.execute("SELECT 1 FROM development_cases WHERE scope_id=? AND evidence_key=?",
                                             (key,build_id)).fetchone()
                if exposed is not None:
                    raise ValueError(f"{build_id} was already used for development in this scope.")
                used = connection.execute("SELECT run_id FROM release_cases WHERE scope_id=? AND build_id=?",
                                          (key, build_id)).fetchone()
                if used is not None and used["run_id"] != run_id:
                    raise ValueError(f"Release case {build_id} was already consumed by {used['run_id']}.")
                connection.execute("INSERT OR IGNORE INTO release_cases VALUES (?,?,?)", (key, build_id, run_id))

    def expose_development_cases(self, scope: DeploymentScope, evidence_keys: tuple[str, ...]) -> None:
        key = fingerprint(scope)
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            for entry in evidence_keys:
                reserved = connection.execute("SELECT run_id FROM release_cases WHERE scope_id=? AND build_id=?",
                                              (key, entry)).fetchone()
                if reserved:
                    raise ValueError(f"{entry} was sealed for release in {reserved['run_id']} and cannot be used for development.")
                connection.execute("INSERT OR IGNORE INTO development_cases VALUES (?,?)", (key,entry))

    def select_for_release(self, bundle_id: str, manifest_hash: str, run_id: str) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT OR IGNORE INTO selected_candidates VALUES(?,?,?)",
                               (bundle_id,manifest_hash,run_id))

    def require_selection(self, bundle_id: str, manifest_hash: str) -> None:
        with closing(self.connect()) as connection:
            found = connection.execute("SELECT 1 FROM selected_candidates WHERE bundle_id=? AND manifest_hash=?",
                                       (bundle_id,manifest_hash)).fetchone()
        if found is None:
            raise ValueError("Candidate selection must use the same frozen cases, profile, gates and budgets as release.")

    def record_decision(self, decision: ReleaseDecision) -> str:
        """Consume release evidence once. A repeated held-out comparison needs new independent cases."""
        bundle = self.load_bundle(decision.candidate_bundle)
        if bundle.parent_bundle != decision.expected_bundle:
            raise ValueError("Release evidence does not name this candidate's parent.")
        key = fingerprint(decision)
        body = decision.model_dump_json()  # pm-lint: allow PM007 -- immutable release decision
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT INTO release_decisions VALUES (?,?,?,?) ON CONFLICT(decision_id) DO NOTHING",
                               (key, fingerprint(bundle.scope), decision.case_set_hash, body))
        return key

    def promote(self, expected: str, generation: int, target: str, decision_id: str) -> DeploymentBinding:
        with closing(self.connect()) as connection:
            row = connection.execute("SELECT receipt FROM release_decisions WHERE decision_id=?", (decision_id,)).fetchone()
        if row is None:
            raise KeyError(f"No release decision {decision_id}")
        decision = ReleaseDecision.model_validate_json(row["receipt"])
        if (decision.status != GateStatus.Eligible or decision.candidate_bundle != target
                or decision.expected_bundle != expected or decision.expected_generation != generation):
            raise ValueError(f"Release decision {decision_id} does not authorize this activation.")
        return self._activate(expected, generation, target, decision_id, rollback=False)

    def rollback(self, expected: str, generation: int, target: str) -> DeploymentBinding:
        return self._activate(expected, generation, target, "operator rollback", rollback=True)

    def adopt_on_ghost(self, expected: str, generation: int, target: str, run_id: str) -> DeploymentBinding:
        """Record the owner's explicit local adoption separately from held-out release approval."""
        selected = self.load_bundle(target)
        if (selected.parent_bundle != expected or selected.provenance != run_id
                or self.load_bundle(expected).scope != selected.scope):
            raise ValueError(f"Bundle {target} is not a selection of optimization {run_id} against {expected}.")
        return self._activate(expected, generation, target, f"ghost optimization {run_id}", rollback=False,
                              initialize=generation == 0)

    def _activate(self, expected: str, generation: int, target: str, reason: str, *, rollback: bool,
                  initialize: bool = False) -> DeploymentBinding:
        target_bundle = self.load_bundle(target)
        scope_key = fingerprint(target_bundle.scope)
        if expected == target:
            raise ValueError("The target is already the expected active bundle.")
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if initialize:
                # The proposed scope may never have served a request. Initialize only a repository
                # parent here and advance it in this same transaction. An intervening pin wins.
                connection.execute("""INSERT OR IGNORE INTO active_bundles
                    SELECT scope_id,bundle_id,0 FROM deployment_bundles WHERE bundle_id=? AND scope_id=?
                    AND json_extract(manifest,'$.parent_bundle') IS NULL""", (expected, scope_key))
            if rollback:
                historic = connection.execute(
                    "SELECT 1 FROM activation_events WHERE scope_id=? AND from_bundle=?",
                    (scope_key, target)).fetchone()
                if historic is None:
                    raise ValueError(f"Rollback target {target} was never active in this scope.")
            updated = connection.execute(
                "UPDATE active_bundles SET bundle_id=?, generation=generation+1 WHERE scope_id=? AND bundle_id=? AND generation=?",
                (target, scope_key, expected, generation))
            if updated.rowcount != 1:
                raise ActivationConflict(f"Expected bundle {expected} at generation {generation} in scope {scope_key}")
            connection.execute("INSERT INTO activation_events VALUES (?,?,?,?,?,?,?)", (
                uuid4().hex, scope_key, expected, target, generation+1, reason, datetime.now(timezone.utc).isoformat()))
        return DeploymentBinding(scope=target_bundle.scope, bundle_id=target, generation=generation+1, spec=target_bundle.spec)

    def feedback(self, entry: OperatorFeedback) -> str:
        identifier = uuid4().hex
        body = entry.model_dump_json()  # pm-lint: allow PM007 -- scoped operator feedback
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT INTO operator_feedback VALUES (?,?,?,?,?)",
                (identifier, entry.ghost_id, entry.build_id, body, datetime.now(timezone.utc).isoformat()))
        return identifier

    def feedback_for(self, ghost_id: str) -> tuple[OperatorFeedback, ...]:
        with closing(self.connect()) as connection:
            rows = connection.execute("SELECT receipt FROM operator_feedback WHERE ghost_id=? ORDER BY utc",
                                      (ghost_id,)).fetchall()
        return tuple(OperatorFeedback.model_validate_json(row["receipt"]) for row in rows)
