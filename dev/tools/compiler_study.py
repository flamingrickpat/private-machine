"""Run an explicit triage study or manage a retained compiler deployment from the command line."""
from __future__ import annotations

import argparse
import asyncio
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory, gettempdir
import sys
from threading import Event, Timer
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from dev.tools.compiler_evaluation import EvaluationJob, EvaluationManifest, Split, StudyRunner, TrialSample, release_decision
from pm.utils.llm_validation import format_error
from pm.context_render.compiler import ResolvedSpec, SourcePolicy
from pm.context_render.compiler_deployment import (
    BundleService, FeedbackKind, FrozenRecord, GateStatus, OperatorFeedback, fingerprint,
)
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.host.durable_files import ProcessLock
from pm.utils.yaml_util import safe_load
from simulation.debug_models import debug_model_config


STUDY_COMMANDS = ("evaluate", "ablate", "optimize", "calibrate", "feedback", "promote", "rollback", "reconcile-charge", "propose-overlay")


class RunIdentity(FrozenRecord):
    manifest_hash: str
    command: str
    split: Split
    method: str
    candidate_hash: str
    source_groups: tuple[str, ...]


class StudyRequest(FrozenRecord):
    command: Literal["evaluate", "ablate", "optimize"]
    db: Path
    case_set: Path
    config: Path
    local_qwen: bool = False
    output: Path | None
    run_id: str | None
    split: Split
    method: Literal["numeric", "gepa", "alternating"] | None
    candidate: Path | None
    candidate_bundle: str | None
    source: tuple[str, ...]


class AblationRow(FrozenRecord):
    case_id: str
    replicate: int
    baseline_attempt: str
    candidate_attempt: str
    quality_delta: float
    input_token_delta: int | None
    elapsed_delta_seconds: float


class StudyReport(FrozenRecord):
    run_id: str
    status: str
    baseline_bundle: str
    candidate_bundle: str
    case_count: int
    samples: int
    resumed_samples: int = 0
    mean_quality: float | None = None
    paired: tuple[AblationRow, ...] = ()
    decision_id: str | None = None
    notes: tuple[str, ...] = ()


def write_record(path: Path, record: BaseModel) -> None:
    body = record.model_dump_json(indent=2)  # pm-lint: allow PM007 -- study receipt file
    temporary = path.with_suffix("." + uuid4().hex + ".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python -m dev.tools.prompt_compiler")
    commands = root.add_subparsers(dest="command", required=True)
    overlay = commands.add_parser("propose-overlay", help="Retain a sparse YAML edit for inspection and evaluation.")
    overlay.add_argument("--db", type=Path, required=True)
    overlay.add_argument("--base-bundle", required=True)
    overlay.add_argument("--patch", type=Path, required=True)
    overlay.add_argument("--reason", required=True)
    for name in ("evaluate", "ablate", "optimize"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--db", "--database", required=True, type=Path)
        cmd.add_argument("--case-set", required=True, type=Path, help="Frozen EvaluationManifest YAML or JSON with reviewed labels.")
        cmd.add_argument("--config", type=Path, default=Path("config.yaml"))
        cmd.add_argument("--local-qwen", action="store_true", help="Run triage and optimizer reflection on local Qwen port 8080 with four slots.")
        cmd.add_argument("--run-id", default=None, help="An existing ID resumes the same manifest and operation.")
        cmd.add_argument("--output", type=Path, help="Also export the study to this directory. The database retains the study.")
        if name == "optimize":
            cmd.add_argument("--method", choices=("numeric", "gepa", "alternating"), required=True)
        else:
            selection = cmd.add_mutually_exclusive_group()
            selection.add_argument("--candidate", type=Path, help="Candidate spec for diagnostic evaluation.")
            selection.add_argument("--candidate-bundle", help="Exact retained candidate previously selected for evaluation.")
            splits = [split.value for split in Split] if name == "evaluate" else ["train", "validation"]
            cmd.add_argument("--split", choices=splits, default="validation")
            if name == "ablate":
                cmd.add_argument("--source", action="append", required=True,
                                 help="Remove this optional group. Repeat to examine a group interaction.")
    feedback = commands.add_parser("feedback")
    feedback.add_argument("--db", "--database", type=Path, required=True)
    feedback.add_argument("--build-id", required=True)
    feedback.add_argument("--body")
    feedback.add_argument("--episode-id")
    feedback.add_argument("--diagnosis", choices=[kind.value for kind in FeedbackKind], default=FeedbackKind.Unreviewed.value)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--db", "--database", type=Path, required=True)
    calibration.add_argument("--case-set", type=Path, required=True, help="CalibrationCases with reviewed admission labels.")
    calibration.add_argument("--base-bundle", required=True)
    calibration.add_argument("--output", type=Path, required=True)
    billing = commands.add_parser("reconcile-charge")
    billing.add_argument("--db", "--database", type=Path, required=True)
    billing.add_argument("--reservation", required=True)
    billing.add_argument("--actual-usd", required=True, type=float)
    billing.add_argument("--provider-receipt", required=True)
    for name in ("promote", "rollback"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--db", "--database", type=Path, required=True)
        cmd.add_argument("--expected-bundle", required=True)
        cmd.add_argument("--expected-generation", required=True, type=int)
        cmd.add_argument("--target-bundle", required=True)
        if name == "promote":
            cmd.add_argument("--decision-id", required=True)
    return root


def without_sources(base: ResolvedSpec, optional: tuple[str, ...], sources: tuple[str, ...]) -> ResolvedSpec:
    unknown = set(sources).difference(optional)
    if unknown:
        raise ValueError(f"Ablation sources must be optional in the active contract. Invalid: {sorted(unknown)}")
    policies = [policy for policy in base.sources if policy.source not in sources]
    for name in sorted(set(sources)):
        initial = next((item for item in base.sources if item.source == name), SourcePolicy(source=name))
        policies.append(initial.model_copy(update={"cap": 0}))  # pm-lint: allow PM005 -- immutable source-cap ablation
    return base.model_copy(update={"sources": tuple(policies)})  # pm-lint: allow PM005 -- frozen ablation plan


def compare_samples(baseline: list[TrialSample], candidate: list[TrialSample]) -> tuple[AblationRow, ...]:
    rows: list[AblationRow] = []
    for old, new in zip(baseline, candidate, strict=True):
        if (old.case_id, old.replica) != (new.case_id, new.replica):
            raise ValueError("Ablation samples do not form a case/replicate pair.")
        tokens = new.prompt_tokens - old.prompt_tokens if old.prompt_tokens is not None and new.prompt_tokens is not None else None
        rows.append(AblationRow(case_id=old.case_id, replicate=old.replica, baseline_attempt=old.attempt_id,
            candidate_attempt=new.attempt_id, quality_delta=new.quality-old.quality,
            input_token_delta=tokens, elapsed_delta_seconds=new.elapsed_seconds-old.elapsed_seconds))
    return tuple(rows)


def run_study(args: StudyRequest) -> StudyReport:
    manifest = EvaluationManifest.model_validate(safe_load(args.case_set.read_text(encoding="utf-8-sig")))
    database: Path = args.db
    run_id: str = args.run_id or uuid4().hex
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("A run ID must be a single filename component.")
    TraceStore(database)
    history = StudyHistory(database, run_id)
    owner_key = sha256((str(database.resolve()).casefold() + "\0" + run_id).encode()).hexdigest()
    with ProcessLock(Path(gettempdir()) / "pm-study-locks" / owner_key), TemporaryDirectory() as scratch:
        output = (args.output or Path(scratch)) / run_id
        output.mkdir(parents=True, exist_ok=True)
        history.restore(output)
        history.append(StudyEvent(run_id=run_id, kind="start", title=args.command), manifest.model_dump_json())  # pm-lint: allow PM007 -- freeze the input manifest at study start
        try:
            report = execute_study(args, manifest, output, run_id, history)
            history.append(StudyEvent(run_id=run_id, kind="result", title=report.status), report.model_dump_json())  # pm-lint: allow PM007 -- persist the completed study report
            return report
        except BaseException as error:
            history.append(StudyEvent(run_id=run_id, kind="interrupted", title=type(error).__name__), format_error(error))
            raise
        finally:
            history.archive(output)


def execute_study(args: StudyRequest, manifest: EvaluationManifest, output: Path, run_id: str, history: StudyHistory) -> StudyReport:
    cancel = Event()
    config = debug_model_config(args.config, local_qwen=args.local_qwen)
    runner = StudyRunner(manifest, args.db, config, output, cancel, history, args.output is not None)
    method = args.method or ""
    split = Split(args.split) if args.command != "optimize" else Split.Train
    sources = tuple(args.source) if args.command == "ablate" else ()
    base = runner.baseline.spec
    candidate = ResolvedSpec.load(args.candidate) if args.command != "optimize" and args.candidate else base
    retained_id = args.candidate_bundle if args.command != "optimize" else None
    if retained_id is not None:
        retained_bundle = runner.bundles.load_bundle(retained_id)
        if retained_bundle.parent_bundle != manifest.baseline_bundle or retained_bundle.scope != runner.baseline.scope:
            raise ValueError("Selected candidate must directly descend from the manifest's baseline in the same scope.")
        candidate = retained_bundle.spec
    if split == Split.Release and retained_id is None:
        raise ValueError("Use --candidate-bundle to compare an already selected immutable candidate on the sealed release cases.")
    identity = RunIdentity(manifest_hash=fingerprint(manifest), command=args.command, split=split, method=method,
        candidate_hash=fingerprint(candidate), source_groups=sources)
    stamp = output / "identity.json"
    if stamp.exists():
        if RunIdentity.model_validate_json(stamp.read_bytes()) != identity:
            raise ValueError(f"Run ID {run_id} already names a different experiment.")
        if (output / "result.json").exists():
            completed = StudyReport.model_validate_json((output / "result.json").read_bytes())
            return completed.model_copy(update={"resumed_samples": completed.samples})  # pm-lint: allow PM005 -- explicitly mark loaded evidence
    else:
        with stamp.open("x", encoding="utf-8") as handle:
            handle.write(identity.model_dump_json())  # pm-lint: allow PM007 -- freeze study identity before sampling
        write_record(output / "manifest.json", manifest)
        history.archive(output)
    cases = manifest.cases_in(split)
    seconds_left = runner.begin(run_id + "-" + fingerprint(identity))
    if seconds_left <= 0:
        raise TimeoutError(f"Study {run_id} has passed its durable deadline.")
    timer = Timer(seconds_left, cancel.set)  # pm-lint: allow PM003 -- standard Timer deadline callback
    timer.start()
    try:
        if split != Split.Release:
            development = list(cases)
            if args.command == "optimize":
                development.extend(manifest.cases_in(Split.Validation))
            runner.bundles.expose_development_cases(runner.baseline.scope, runner.evidence_keys(development))
        if args.command == "optimize":
            # These dependencies belong to the optional compiler-study dependency group.
            from dev.tools.compiler_search import GepaAdapter, OptunaSearch
            if method in ("numeric", "alternating"):
                numeric = OptunaSearch(runner).numeric(candidate)
                history.append(StudyEvent(run_id=run_id, kind="context selection", title="Validation comparison",
                    parent=fingerprint(candidate), candidate=fingerprint(numeric.selected)), numeric.model_dump_json())  # pm-lint: allow PM007 -- archive the numeric selection
                write_record(output / "numeric.json", numeric)
                candidate = numeric.selected
            if method in ("gepa", "alternating"):
                reflected = GepaAdapter(runner, candidate).optimize()
                history.append(StudyEvent(run_id=run_id, kind="reflection selection", title="Validation comparison",
                    parent=fingerprint(candidate), candidate=fingerprint(reflected.selected)), reflected.model_dump_json())  # pm-lint: allow PM007 -- archive the reflection selection
                write_record(output / "gepa.json", reflected)
                candidate = reflected.selected
        elif args.command == "ablate":
            contract = runner.store.load(cases[0].build_id).plan.contract
            candidate = without_sources(candidate, contract.optional_sources, sources)
        retained = retained_id if retained_id is not None and args.command == "evaluate" else runner.bundles.propose(
            manifest.baseline_bundle, candidate, run_id)
        write_record(output / "candidate.json", candidate)
        evaluated: list[TrialSample] = []
        differences: tuple[AblationRow, ...] = ()
        decision_id: str | None = None
        notes: tuple[str, ...] = ()
        status = "completed"
        if args.command != "optimize":
            baseline: list[TrialSample] = []
            paired = args.command == "ablate" or split == Split.Release
            if paired:
                if split == Split.Release and retained == manifest.baseline_bundle:
                    raise ValueError("A release comparison requires an independently selected candidate.")
                if split == Split.Release:
                    runner.bundles.require_selection(retained, fingerprint(manifest))
                    runner.bundles.reserve_release(runner.baseline.scope, list(runner.evidence_keys(cases)), run_id + fingerprint(identity))
                # Alternate execution order to reduce systematic latency and warm-cache bias.
                jobs: list[EvaluationJob] = []
                baseline_indices: set[int] = set()
                for replica in range(manifest.replicas):
                    for case_index, case in enumerate(cases):
                        baseline_job = EvaluationJob(case=case, spec=base, replica=replica)
                        candidate_job = EvaluationJob(case=case, spec=candidate, replica=replica)
                        if (replica + case_index) % 2:
                            baseline_indices.add(len(jobs)+1)
                            jobs.extend((candidate_job, baseline_job))
                        else:
                            baseline_indices.add(len(jobs))
                            jobs.extend((baseline_job, candidate_job))
                outcomes = runner.execute_jobs(jobs)
                baseline = [sample for index,sample in enumerate(outcomes) if index in baseline_indices]
                evaluated = [sample for index,sample in enumerate(outcomes) if index not in baseline_indices]
                differences = compare_samples(baseline, evaluated)
            else:
                evaluated = runner.evaluate(cases, candidate)
            if split == Split.Release:
                decision = release_decision(manifest, baseline, evaluated, retained, run_id)
                decision_id = runner.bundles.record_decision(decision)
                write_record(output / "release.json", decision)
                status, notes = decision.status.value, decision.reasons
                if decision.status == GateStatus.Eligible and manifest.auto_promote:
                    runner.bundles.promote(manifest.baseline_bundle, manifest.generation, retained, decision_id)
        if args.command == "optimize" or (args.command == "evaluate" and split == Split.Validation):
            runner.bundles.select_for_release(retained, fingerprint(manifest), run_id)
        report = StudyReport(run_id=run_id, status=status, samples=len(runner.samples), resumed_samples=runner.resumed_samples, case_count=len(cases),
            baseline_bundle=manifest.baseline_bundle, candidate_bundle=retained, paired=differences,
            mean_quality=mean(sample.quality for sample in evaluated) if evaluated else None,
            decision_id=decision_id, notes=notes)
        write_record(output / "result.json", report)
        return report
    finally:
        timer.cancel()
        timer.join()


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    if args.command == "propose-overlay":
        from pm.context_render.compiler.overlay import SparseOverlay
        patch = SparseOverlay.model_validate(safe_load(args.patch.read_bytes()))
        print(BundleService(args.db).propose_patch(args.base_bundle, patch, args.reason))
        return 0
    if args.command == "reconcile-charge":
        from pm.llm.compiler_exchange import BillingReconciliation, reconcile_charge
        reconcile_charge(args.db.resolve(), BillingReconciliation(reservation=args.reservation,
            actual_usd=args.actual_usd, provider_receipt=args.provider_receipt))
        return 0
    if args.command == "calibrate":
        from dev.tools.compiler_calibration import CalibrationCases, calibrated_spec, fit_calibration
        cases = CalibrationCases.model_validate(safe_load(args.case_set.read_text(encoding="utf-8-sig")))
        artifact = fit_calibration(TraceStore(args.db, read_only=True), cases)
        bundles = BundleService(args.db)
        base = bundles.load_bundle(args.base_bundle)
        if base.scope.profile_id != artifact.model_profile:
            raise ValueError("Calibration profile differs from this bundle's deployment.")
        candidate = calibrated_spec(base.spec, artifact)
        args.output.mkdir(parents=True, exist_ok=True)
        write_record(args.output / "calibration.json", artifact)
        write_record(args.output / "candidate.json", candidate)
        print(bundles.propose(args.base_bundle, candidate, fingerprint(artifact)))
        return 0
    if args.command == "feedback":
        saved = TraceStore(args.db, read_only=True).load(args.build_id)
        bundles = BundleService(args.db)
        ghost_id = bundles.load_bundle(saved.plan.binding.bundle_id).scope.ghost_id
        if args.body is None:
            for note in bundles.feedback_for(ghost_id):
                if note.build_id == args.build_id:
                    print(note.model_dump_json(indent=2))  # pm-lint: allow PM007 -- CLI inspection
            return 0
        if not args.episode_id:
            raise ValueError("Recording feedback requires its --episode-id.")
        feedback = OperatorFeedback(ghost_id=ghost_id, build_id=args.build_id, episode_id=args.episode_id,
                                    body=args.body, diagnosis=FeedbackKind(args.diagnosis))
        print(bundles.feedback(feedback))
        return 0
    if args.command in ("promote", "rollback"):
        bundles = BundleService(args.db)
        if args.command == "promote":
            active = bundles.promote(args.expected_bundle, args.expected_generation, args.target_bundle, args.decision_id)
        else:
            active = bundles.rollback(args.expected_bundle, args.expected_generation, args.target_bundle)
        print(active.model_dump_json(indent=2))  # pm-lint: allow PM007 -- CLI activation receipt
        return 0
    try:
        request = StudyRequest(command=args.command, db=args.db, case_set=args.case_set, config=args.config, local_qwen=args.local_qwen,
            output=args.output, run_id=args.run_id, split=Split.Train if args.command == "optimize" else Split(args.split),
            method=args.method if args.command == "optimize" else None,
            candidate=args.candidate if args.command != "optimize" else None,
            candidate_bundle=args.candidate_bundle if args.command != "optimize" else None,
            source=tuple(args.source) if args.command == "ablate" else ())
        result = run_study(request)
    except (KeyboardInterrupt, asyncio.CancelledError, TimeoutError) as error:
        print(f"Study interrupted: {format_error(error)}", file=sys.stderr)
        return 2
    print(result.model_dump_json(indent=2))  # pm-lint: allow PM007 -- CLI study receipt
    return 0 if result.status in ("completed", "eligible") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
