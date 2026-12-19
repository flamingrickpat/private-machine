"""Evaluate input-triage decisions against frozen operator labels using the production compiler.

A study reads immutable triage inputs from compiler builds. It never submits bus messages
or commits assessments. Each measured sample executes the target endpoint. Case labels,
source IDs, split membership and limits are fixed before any generation is requested.
"""
from __future__ import annotations

from pm.context_render.compiler_history import StudyEvent, StudyHistory

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from contextlib import closing
from datetime import datetime, timezone
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from statistics import mean
from threading import Event, Lock
from time import monotonic
from typing import Literal, Self
from urllib.parse import urlsplit

import numpy as np
from pydantic import Field, model_validator

from dev.tools.compiler_metrics import TaskEvaluator
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_deployment import (
    Bundle, BundleService, FrozenRecord, GateStatus, ReleaseDecision, fingerprint,
)
from pm.context_render.compiler_trace import AttemptReceipt, TraceStore
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.compiler_exchange import StudyMoneyLimit, StudyPostBudget
from pm.llm.activation import ModelActivation
from pm.llm.config import LlmPreset, ModelConfig, resolve_connection
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import WorkflowModels
from workflows.input_triage.compiler import InputTriageCompiler, TRIAGE_SPEC
from workflows.input_triage.projection import TRIAGE_CONTRACT, capture_triage
from workflows.input_triage.schemas import InputClassification, InputTriageAnswer, InputTriageRequest
from workflows.main_cognition.schemas import TRIAGE_CATEGORIES


class Split(StrEnum):
    Train = "train"
    Validation = "validation"
    Release = "release"


class ExpectedItem(FrozenRecord):
    source_id: int
    allowed_categories: tuple[str, ...] = Field(min_length=1)
    body_operation: Literal["stop", "status", "update", "resume", "yield"] | None = None
    workflow_name: str | None = None
    required_evidence_ids: tuple[int, ...] = ()

    @model_validator(mode="after")
    def known_labels(self) -> Self:
        if set(self.allowed_categories).difference(TRIAGE_CATEGORIES):
            raise ValueError(f"Unknown category among {self.allowed_categories}")
        return self


class EvalCase(FrozenRecord):
    case_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    scenario_family: str = Field(min_length=1)
    build_id: str = Field(min_length=1)
    split: Split
    anchor: bool = False
    expected: tuple[ExpectedItem, ...] = Field(min_length=1)


class SearchBounds(FrozenRecord):
    """Only listed fields can be varied. Equal endpoints freeze a parameter."""
    candidate_cap: tuple[int, int] = (2, 24)
    lexical_weight: tuple[float, float] = (0.25, 2)
    salience_weight: tuple[float, float] = (0.25, 2)
    minimum_score: tuple[float, float] = (0.05, 0.6)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        for low, high in (self.candidate_cap, self.lexical_weight, self.salience_weight, self.minimum_score):
            if low < 0 or low > high:
                raise ValueError(f"Invalid permitted search range {low} through {high}.")
        return self


class ReleaseLimits(FrozenRecord):
    min_independent_families: int = Field(default=5, ge=2)
    max_quality_loss: float = Field(default=0, ge=0, le=1)
    minimum_mean_token_saving: float = Field(default=1, gt=0)
    maximum_p95_seconds: float = Field(gt=0)
    objective: Literal["compression", "behavior"] = "compression"
    minimum_quality_gain: float = Field(default=0.01, gt=0, le=1)
    maximum_mean_extra_input_tokens: float = Field(default=0, ge=0)


class FinalCacheEvidence(FrozenRecord):
    """Reviewed serving evidence for a profile without a provider response-cache header."""

    profile_id: str = Field(min_length=1)
    endpoint_id: str = Field(min_length=1)
    evidence_file: Path
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    reviewed_by: str = Field(min_length=1)
    declaration: Literal["final response caching disabled"]


class EvaluationManifest(FrozenRecord):
    version: Literal[1] = 1
    baseline_bundle: str = Field(min_length=1)
    generation: int = Field(ge=0)
    cases: tuple[EvalCase, ...] = Field(min_length=1)
    replicas: int = Field(default=1, ge=1)
    max_trials: int = Field(default=4, ge=1)
    max_samples: int = Field(default=48, ge=1)
    max_http_posts: int = Field(default=192, ge=1)
    load_slots: int = Field(default=1, ge=1, description="Concurrent target calls during evaluation and release.")
    money: StudyMoneyLimit | None = None
    final_cache_evidence: FinalCacheEvidence | None = None
    max_elapsed_seconds: float = Field(default=600, gt=0)
    case_timeout_seconds: float = Field(default=90, gt=0)
    seed: int = 0
    bounds: SearchBounds = SearchBounds()
    gepa_packing_source: str | None = Field(default=None, description="Optional source whose admission cap and rank weight GEPA may edit.")
    limits: ReleaseLimits
    auto_promote: bool = False

    @model_validator(mode="after")
    def isolated_splits(self) -> Self:
        cases = self.cases
        if len(set(case.case_id for case in cases)) != len(cases) or len(set(case.build_id for case in cases)) != len(cases):
            raise ValueError("Each study case and frozen input build must occur exactly once.")
        for case in cases:
            for other in cases:
                if case.split == other.split:
                    continue
                if case.session_id == other.session_id or case.scenario_family == other.scenario_family:
                    raise ValueError(f"Dependent cases {case.case_id} and {other.case_id} cross study splits.")
            if any(other.session_id == case.session_id and other.scenario_family != case.scenario_family for other in cases):
                raise ValueError("Group all cases from one session under the same independent scenario family.")
        return self

    def cases_in(self, split: Split) -> list[EvalCase]:
        cases = [case for case in self.cases if case.split == split]
        if not cases:
            raise ValueError(f"No {split.value} cases declared in this manifest.")
        return cases


class ItemScore(FrozenRecord):
    source_id: int
    expected: ExpectedItem
    category: str
    reasoning: str
    classification_correct: bool
    controls_correct: bool
    required_evidence_present: bool


class DeliverySpan(FrozenRecord):
    start_utc: float
    end_utc: float


class TrialSample(FrozenRecord):
    case_id: str
    family: str
    split: Split
    anchor: bool
    spec_hash: str
    build_id: str
    attempt_id: str
    replica: int
    valid: bool
    fresh: bool
    freshness_basis: Literal["OpenRouter cache bypass", "reviewed service evidence", "unverified"] = "unverified"
    items: tuple[ItemScore, ...]
    quality: float
    prompt_tokens: int | None
    cost: float | None
    elapsed_seconds: float
    started_utc: float = 0
    posts: tuple[DeliverySpan, ...] = ()


class DeadlineExceeded(TimeoutError):
    """A manifest's bounded fresh evaluation has expired."""


@dataclass(frozen=True, slots=True)
class EvaluationJob:
    case: EvalCase
    spec: ResolvedSpec
    replica: int


class StudyRunner:
    """One explicit, bounded operator run. All calls use the live triage validation path."""

    def __init__(self, manifest: EvaluationManifest, database: Path, config: ModelConfig, output: Path, cancel: Event,
                 history: StudyHistory, export_samples: bool) -> None:
        self.history = history
        self.export_samples = export_samples
        self.manifest = manifest
        self.output = output
        self.cancel = cancel
        self.store = TraceStore(database)
        self.bundles = BundleService(database)
        self.baseline: Bundle = self.bundles.load_bundle(manifest.baseline_bundle)
        if manifest.final_cache_evidence is not None:
            attestation = manifest.final_cache_evidence
            if attestation.profile_id != self.baseline.scope.profile_id:
                raise ValueError("Final-response cache evidence names a different profile.")
            actual_hash = sha256(attestation.evidence_file.read_bytes()).hexdigest()
            if actual_hash != attestation.sha256:
                raise ValueError(f"Final-response cache evidence changed at {attestation.evidence_file}")
        self.started = monotonic()
        self.samples: list[TrialSample] = []
        self.sample_lock = Lock()
        self.resumed_samples = 0
        self.retained_samples: list[TrialSample] = []
        self.evaluations_started = 0
        self.config = config
        self.owner = ModelActivation()
        first_request = InputTriageRequest.model_validate_json(self.store.read_input(manifest.cases[0].build_id))
        default = LazyStageModel(resolve_connection(self.config), self.owner)
        routes = WorkflowModels(self.config, self.owner)
        target = routes.compiler_model(self.baseline.scope.prompt_id, first_request.cycle.companion_name, default).connection
        target_io = target.io.model_copy(update={"completion_cache": False})  # pm-lint: allow PM005 -- frozen Pydantic config update
        target = target.model_copy(update={"io": target_io})  # pm-lint: allow PM005 -- frozen Pydantic config update
        self.session = ModelSession(LazyStageModel(target, self.owner), cancel)
        reflection = resolve_connection(self.config, preset=LlmPreset.UnitTestEvaluator)
        self.reflection = ModelSession(LazyStageModel(reflection, self.owner), cancel)
        self.request_limit: StudyPostBudget | None = None
        self.output.mkdir(parents=True, exist_ok=True)
        for case in manifest.cases:
            saved = self.store.load(case.build_id)
            if (saved.plan.binding.model_profile != self.baseline.scope.profile_id
                    or saved.plan.contract.prompt_id != self.baseline.scope.prompt_id
                    or self.bundles.load_bundle(saved.plan.binding.bundle_id).scope != self.baseline.scope):
                raise ValueError(f"Case {case.case_id} is outside the baseline deployment.")
            if target.base_url != saved.plan.binding.endpoint_id or target.model != saved.plan.binding.model_id:
                raise ValueError(f"Configured endpoint/model differs from captured deployment for {case.case_id}.")
            request = InputTriageRequest.model_validate_json(self.store.read_input(case.build_id))
            if capture_triage(request, saved.plan.spec.projection) != saved.snapshot:
                raise ValueError(f"Triage evidence projection changed since {case.case_id}. Capture this workload under the current version.")
            stimuli = sorted(item.knoxel_id for item in request.cycle.stimuli)
            if stimuli != sorted(item.source_id for item in case.expected):
                raise ValueError(f"Case {case.case_id} needs exactly one label for each original stimulus: {stimuli}")

    def begin(self, run_key: str) -> float:
        """Check the active pointer and pin budgets. Reuse an existing sample only on explicit resume."""
        now = datetime.now(timezone.utc).timestamp()
        limit = StudyPostBudget(self.store.path, run_key, self.manifest.max_http_posts, now + self.manifest.max_elapsed_seconds,
                                self.manifest.money)
        self.request_limit = limit
        self.retained_samples.extend(TrialSample.model_validate_json(body) for body in self.history.samples())
        archived = {sample.attempt_id for sample in self.retained_samples}
        for path in sorted(self.output.glob("sample-*.json")):
            sample = TrialSample.model_validate_json(path.read_bytes())
            if sample.attempt_id not in archived:
                self.retained_samples.append(sample)
        self.evaluations_started = len(self.retained_samples)
        scope = self.baseline.scope
        captured = self.store.load(self.manifest.cases[0].build_id)
        active = self.bundles.pin(scope.prompt_id, scope.profile_id, scope.ghost_id, ResolvedSpec.load(TRIAGE_SPEC),
            contract_hash=captured.plan.contract.fingerprint(), response_schema_hash=captured.plan.binding.response_schema_hash)
        if active.bundle_id != self.manifest.baseline_bundle or active.generation != self.manifest.generation:
            raise ValueError("Manifest baseline or generation differs from the current deployment.")
        return limit.deadline_utc - now

    def evidence_keys(self, cases: list[EvalCase]) -> tuple[str, ...]:
        keys: set[str] = set()
        for case in cases:
            request = self.store.read_input(case.build_id)
            keys.add("input:" + sha256(request.encode("utf-8")).hexdigest())
            keys.add("session:" + case.session_id)
            keys.add("family:" + case.scenario_family)
            keys.add("build:" + case.build_id)
        return tuple(sorted(keys))

    def check_budget(self) -> None:
        if self.cancel.is_set() or monotonic() - self.started >= self.manifest.max_elapsed_seconds:
            raise DeadlineExceeded("Study cancelled or elapsed-time budget reached.")
        if self.evaluations_started >= self.manifest.max_samples:
            raise DeadlineExceeded(f"Study reached its {self.manifest.max_samples} sample budget.")

    def evaluate_case(self, case: EvalCase, spec: ResolvedSpec, replica: int) -> TrialSample:
        from threading import Timer
        self.bundles.validate_overlay(self.baseline.spec, spec)
        with self.sample_lock:
            for index, archived in enumerate(self.retained_samples):
                if (archived.case_id, archived.spec_hash, archived.replica) == (case.case_id, fingerprint(spec), replica):
                    resumed = self.retained_samples.pop(index)
                    self.samples.append(resumed)
                    self.resumed_samples += 1
                    return resumed
            self.check_budget()
            self.evaluations_started += 1
        request = InputTriageRequest.model_validate_json(self.store.read_input(case.build_id))
        before = monotonic()
        started_utc = datetime.now(timezone.utc).timestamp()
        remaining = self.manifest.max_elapsed_seconds - (before - self.started)
        deadline = min(self.manifest.case_timeout_seconds, remaining)
        # Standard-library Timer requires a callback to interrupt an in-flight model request.
        timer = Timer(deadline, self.cancel.set)  # pm-lint: allow PM003 -- standard threading.Timer cancellation adapter
        timer.start()
        try:
            session = ModelSession(self.session.model, self.cancel)
            runtime = CompilerRuntime(session, self.store.path)
            runtime.study_budget = self.request_limit
            pilot = InputTriageCompiler(runtime)
            saved = self.store.load(case.build_id)
            schema = InputClassification if request.entity_extraction_input is None else InputTriageAnswer
            actual_binding = runtime.bind(TRIAGE_CONTRACT.prompt_id, schema, saved.plan.binding.generation,
                seed=saved.plan.binding.seed, context_cap=saved.plan.binding.render_settings.context_window)
            if (actual_binding.model_profile != saved.plan.binding.model_profile
                    or actual_binding.response_schema_hash != saved.plan.binding.response_schema_hash
                    or saved.plan.contract.contract_version != TRIAGE_CONTRACT.contract_version):
                raise ValueError(f"Cannot evaluate {case.case_id}: expected profile {saved.plan.binding.model_profile} and "
                    f"schema {saved.plan.binding.response_schema_hash}, resolved {actual_binding.model_profile} and "
                    f"{actual_binding.response_schema_hash}. Contract {saved.plan.contract.contract_version} -> {TRIAGE_CONTRACT.contract_version}.")
            classification = pilot.classify(request, spec, fresh_sample=True, seed=(self.manifest.seed + replica) % 2**31)
        finally:
            timer.cancel()
            timer.join()
        elapsed = monotonic() - before
        built = classification.prompt
        if built.binding.model_profile != self.baseline.scope.profile_id:
            raise ValueError("Fresh execution resolved a different deployment profile.")
        attempt_id = runtime.last_attempt_id
        if attempt_id is None:
            raise ValueError("Missing real attempt ID after triage evaluation.")
        chain: list[AttemptReceipt] = []
        cursor: str | None = attempt_id
        with closing(self.store.connect()) as db:
            while cursor is not None:
                row = db.execute("SELECT receipt FROM compiler_attempts WHERE attempt_id=?", (cursor,)).fetchone()
                if row is None:
                    raise ValueError(f"Missing triage attempt {cursor}")
                attempt = AttemptReceipt.model_validate_json(row[0])
                chain.append(attempt)
                cursor = attempt.parent_attempt
        final = chain[0]
        fresh = urlsplit(built.binding.endpoint_id).hostname == "openrouter.ai"
        basis: Literal["OpenRouter cache bypass", "reviewed service evidence", "unverified"] = (
            "OpenRouter cache bypass" if fresh else "unverified")
        documented = self.manifest.final_cache_evidence
        if not fresh and documented is not None and documented.endpoint_id == built.binding.endpoint_id:
            fresh, basis = True, "reviewed service evidence"
        token_counts: list[int] = []
        costs: list[float] = []
        deliveries: list[DeliverySpan] = []
        for attempt in chain:
            posts = self.store.posts(attempt.attempt_id)
            if not any(post.status_code == 200 and str(post.cache_status).upper() != "HIT" for post in posts):
                fresh = False
                basis = "unverified"
            for post in posts:
                if post.elapsed_seconds is not None:
                    start = datetime.fromisoformat(post.started_utc).timestamp()
                    deliveries.append(DeliverySpan(start_utc=start,end_utc=start+post.elapsed_seconds))
            if attempt.usage is not None:
                if attempt.usage.prompt_tokens is not None:
                    token_counts.append(attempt.usage.prompt_tokens)
                if attempt.usage.cost is not None:
                    costs.append(attempt.usage.cost)
        valid = classification.rejection is None
        scores: list[ItemScore] = []
        for expected in case.expected:
            actual = next(item for item in classification.assessment.result.items if item.knoxel_id == expected.source_id)
            actual_task = actual.workflow_task.workflow_name if actual.workflow_task else None
            category_score = TaskEvaluator.classification(actual.category, expected.allowed_categories)
            scores.append(ItemScore(source_id=expected.source_id, expected=expected, category=actual.category,
                reasoning=actual.reasoning, classification_correct=category_score.value == 1,
                controls_correct=(actual.body_operation == expected.body_operation and actual_task == expected.workflow_name),
                required_evidence_present=set(expected.required_evidence_ids).issubset(actual.evidence_ids)))
        quality = mean(int(item.classification_correct and item.controls_correct and item.required_evidence_present)
                       for item in scores) if valid else 0.0
        sample = TrialSample(case_id=case.case_id, family=case.scenario_family, split=case.split, anchor=case.anchor,
            spec_hash=fingerprint(spec), build_id=final.build_id, attempt_id=attempt_id, replica=replica, valid=valid, fresh=fresh,
            items=tuple(scores), quality=quality, freshness_basis=basis,
            prompt_tokens=sum(token_counts) if len(token_counts) == len(chain) else None,
            cost=sum(costs) if len(costs) == len(chain) else None, elapsed_seconds=elapsed,
            started_utc=started_utc, posts=tuple(deliveries))
        with self.sample_lock:
            self.samples.append(sample)
        event = StudyEvent(run_id=self.history.run_id, kind="sample", title=case.case_id, candidate=sample.spec_hash,
            build_id=sample.build_id, quality=quality, input_tokens=sample.prompt_tokens, seconds=elapsed)
        self.history.append(event, sample.model_dump_json())  # pm-lint: allow PM007 -- persist the complete scored sample in the study journal
        if self.export_samples:
            sample_path = self.output / f"sample-{attempt_id}.json"
            sample_path.write_text(sample.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- optional sample file export
        return sample

    def evaluate(self, cases: list[EvalCase], spec: ResolvedSpec) -> list[TrialSample]:
        jobs = [EvaluationJob(case=case, spec=spec, replica=replica) for case in cases for replica in range(self.manifest.replicas)]
        return self.execute_jobs(jobs)

    def execute_jobs(self, jobs: list[EvaluationJob]) -> list[TrialSample]:
        if self.manifest.load_slots == 1:
            return [self.evaluate_case(job.case, job.spec, job.replica) for job in jobs]
        # Activate the shared target once before workers race to acquire its first inference slots.
        self.session.model.ensure_client(cancel=self.cancel)
        with ThreadPoolExecutor(max_workers=self.manifest.load_slots) as pool:
            futures = [pool.submit(self.evaluate_case, job.case, job.spec, job.replica) for job in jobs]  # pm-lint: allow PM003 -- standard executor runs the case on its worker thread
            try:
                return [future.result() for future in futures]
            except BaseException:
                self.cancel.set()
                for future in futures:
                    future.cancel()
                raise


def release_decision(manifest: EvaluationManifest, baseline: list[TrialSample], candidate: list[TrialSample],
                     candidate_id: str, run_id: str) -> ReleaseDecision:
    """Bootstrap paired family means. Missing evidence makes a release inconclusive."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Need one baseline and candidate score per released case/replicate.")
    differences: defaultdict[str, list[float]] = defaultdict(list)
    savings: list[int] = []
    missing: list[str] = []
    violations: list[str] = []
    for old, new in zip(baseline, candidate, strict=True):
        if (old.case_id, old.replica, old.family) != (new.case_id, new.replica, new.family) or new.split != Split.Release:
            raise ValueError("Release evidence is unpaired or outside the reserved split.")
        differences[new.family].append(new.quality - old.quality)
        if not old.fresh or not new.fresh:
            missing.append(f"{new.case_id}: final response freshness unverified")
        if old.prompt_tokens is None or new.prompt_tokens is None:
            missing.append(f"{new.case_id}: provider token count unavailable")
        else:
            savings.append(old.prompt_tokens - new.prompt_tokens)
        if not new.valid or (new.anchor and new.quality < 1) or any(
                not score.controls_correct or not score.required_evidence_present for score in new.items):
            violations.append(f"{new.case_id}: required capability or character anchor failed")
    if len(differences) < manifest.limits.min_independent_families:
        missing.append("Independent release scenario count is below the predeclared minimum.")
    if not any(item.anchor for item in candidate):
        missing.append("No character anchor in released cases.")
    boundaries = [(span.start_utc, 1) for sample in baseline + candidate for span in sample.posts]
    boundaries.extend((span.end_utc, -1) for sample in baseline + candidate for span in sample.posts)
    simultaneous, peak_load = 0, 0
    for _, delta in sorted(boundaries):
        simultaneous += delta
        peak_load = max(peak_load, simultaneous)
    if peak_load < manifest.load_slots:
        missing.append(f"Observed peak target POST concurrency {peak_load} below declared load {manifest.load_slots}.")
    family_scores = np.array([mean(group) for group in differences.values()], dtype=float)
    rng = np.random.default_rng(manifest.seed)
    draws = rng.choice(family_scores, size=(2000, len(family_scores)), replace=True)
    lower = float(np.quantile(draws.mean(axis=1), 0.05))
    saving = mean(savings) if len(savings) == len(candidate) else None
    if lower < -manifest.limits.max_quality_loss:
        violations.append("Paired quality lower bound exceeds the permitted loss.")
    if manifest.limits.objective == "compression":
        if saving is not None and saving < manifest.limits.minimum_mean_token_saving:
            violations.append("Paired mean input saving misses the declared improvement objective.")
    else:
        if lower < manifest.limits.minimum_quality_gain:
            violations.append("Paired quality lower bound misses the declared behavior improvement.")
        if saving is not None and -saving > manifest.limits.maximum_mean_extra_input_tokens:
            violations.append("Paired input usage exceeds the permitted behavior-adjustment allowance.")
    p95 = float(np.quantile([sample.elapsed_seconds for sample in candidate], 0.95))
    if p95 > manifest.limits.maximum_p95_seconds:
        violations.append("Candidate p95 accepted latency exceeds its release limit.")
    status = GateStatus.Eligible
    if missing:
        status = GateStatus.Inconclusive
    if violations:
        status = GateStatus.Rejected
    release_ids = sorted(case.build_id for case in manifest.cases if case.split == Split.Release)
    release_hash = sha256("\n".join(release_ids).encode("utf-8")).hexdigest()
    return ReleaseDecision(run_id=run_id, manifest_hash=fingerprint(manifest), case_set_hash=release_hash,
        expected_bundle=manifest.baseline_bundle, expected_generation=manifest.generation,
        candidate_bundle=candidate_id, status=status, reasons=tuple(missing + violations),
        independent_groups=len(family_scores), paired_quality_lower=lower, mean_input_saving=saving,
        peak_target_posts=peak_load, candidate_p95_seconds=p95)
