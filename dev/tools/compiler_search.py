"""Bounded Optuna and GEPA search adapters. Both score the normal input-triage model call.

The GEPA methods are a narrow external boundary. GEPA indexes text components by
name and requires mapping-shaped reflective examples. Traversal into PM always
uses typed specifications, labeled cases and real attempt receipts.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil, floor
from pathlib import Path
from statistics import mean
from typing import TypedDict

from gepa.api import optimize  # pyright: ignore[reportUnknownVariableType] -- pinned GEPA leaves unused strategy parameters partially generic
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.core.data_loader import ListDataLoader
from gepa.core.result import GEPAResult
from gepa.utils.stop_condition import MaxCandidateProposalsStopper
import optuna
from optuna.samplers import TPESampler
from optuna.trial import TrialState
from pydantic import Field, ValidationError

from dev.tools.compiler_evaluation import EvalCase, EvaluationJob, Split, StudyRunner, TrialSample
from pm.utils.llm_validation import format_error
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.context_render.compiler import InstructionBlock, ResolvedSpec, SourcePolicy
from pm.context_render.compiler.overlay import PackingEdits, SparseOverlay
from pm.context_render.compiler_deployment import FeedbackKind, FrozenRecord, fingerprint
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings


class CandidateScore(FrozenRecord):
    spec: ResolvedSpec
    mean_quality: float
    mean_input_tokens: float
    samples: int

    def preferred_to(self, incumbent: CandidateScore) -> bool:
        return (self.mean_quality, -self.mean_input_tokens) > (incumbent.mean_quality, -incumbent.mean_input_tokens)


def score_candidate(spec: ResolvedSpec, samples: list[TrialSample]) -> CandidateScore:
    tokens: list[int] = []
    for sample in samples:
        if not sample.fresh or sample.prompt_tokens is None:
            raise ValueError(f"Trial {sample.attempt_id} lacks fresh provider token evidence.")
        tokens.append(sample.prompt_tokens)
    return CandidateScore(spec=spec, mean_quality=mean(s.quality for s in samples), mean_input_tokens=mean(tokens),
                          samples=len(samples))


class SearchResult(FrozenRecord):
    selected: ResolvedSpec
    considered: tuple[CandidateScore, ...]
    pareto_trials: tuple[int, ...] = ()


class NumericDomain(FrozenRecord):
    lower: float
    upper: float
    step: float | None = None
    logarithmic: bool = False

    @classmethod
    def intersect(cls, spec: ResolvedSpec, name: str, bounds: tuple[float, float]) -> NumericDomain:
        lower, upper = bounds
        step: float | None = None
        logarithmic = False
        for declared in spec.declarations:
            if declared.name != name:
                continue
            if not declared.tune:
                raise ValueError(f"{name} is fixed in the spec.")
            if declared.domain_min is not None:
                lower = max(lower, declared.domain_min)
            if declared.domain_max is not None:
                upper = min(upper, declared.domain_max)
            step, logarithmic = declared.domain_step, declared.log_scale
            if step is not None and declared.domain_min is not None:
                origin = declared.domain_min
                lower = origin + ceil((lower-origin)/step-1e-10)*step
                upper = origin + floor((upper-origin)/step+1e-10)*step
        if lower > upper or (logarithmic and lower <= 0):
            raise ValueError(f"No feasible {name} values in study bounds {bounds}.")
        return cls(lower=lower, upper=upper, step=step, logarithmic=logarithmic)

    def real(self, trial: optuna.Trial, name: str) -> float:
        return trial.suggest_float(name, self.lower, self.upper, step=self.step, log=self.logarithmic)


class OptunaSearch:
    def __init__(self, runner: StudyRunner) -> None:
        self.runner = runner

    def numeric(self, base: ResolvedSpec) -> SearchResult:
        runner = self.runner
        manifest = runner.manifest
        train = manifest.cases_in(Split.Train)
        validation = manifest.cases_in(Split.Validation)
        storage = "sqlite:///" + runner.store.path.resolve().as_posix()
        study = optuna.create_study(study_name=runner.history.run_id + "-" + fingerprint(manifest) + fingerprint(base), storage=storage,
            directions=["maximize", "minimize"], sampler=TPESampler(seed=manifest.seed), load_if_exists=True)
        # The study CLI holds the run's SQLite writer lock. Any RUNNING trial here outlived its owner.
        for previous in study.trials:
            if previous.state == TrialState.RUNNING:
                study.tell(previous.number, state=TrialState.FAIL)
                if previous.params:
                    study.enqueue_trial(previous.params)
        finished = sum(trial.state == TrialState.COMPLETE for trial in study.trials)
        ranges = manifest.bounds
        if not base.tunables:
            raise ValueError(f"No search parameters are declared by bundle {manifest.baseline_bundle}.")
        for _ in range(finished, manifest.max_trials):
            runner.check_budget()
            trial = study.ask()
            try:
                cap = base.params.candidate_cap
                lexical = base.params.lexical_weight
                salience = base.params.salience_weight
                threshold = base.params.minimum_score
                if "candidate_cap" in base.tunables:
                    domain = NumericDomain.intersect(base, "candidate_cap", ranges.candidate_cap)
                    cap = trial.suggest_int("candidate_cap", ceil(domain.lower), floor(domain.upper),
                                            step=int(domain.step) if domain.step is not None else 1, log=domain.logarithmic)
                if "lexical_weight" in base.tunables:
                    lexical = NumericDomain.intersect(base, "lexical_weight", ranges.lexical_weight).real(trial, "lexical_weight")
                if "salience_weight" in base.tunables:
                    salience = NumericDomain.intersect(base, "salience_weight", ranges.salience_weight).real(trial, "salience_weight")
                if "minimum_score" in base.tunables:
                    threshold = NumericDomain.intersect(base, "minimum_score", ranges.minimum_score).real(trial, "minimum_score")
                edits = PackingEdits(candidate_cap=cap, lexical_weight=lexical, salience_weight=salience, minimum_score=threshold)
                spec = SparseOverlay(params=edits).apply(base)
                runner.history.append(StudyEvent(run_id=runner.history.run_id, kind="context proposal",
                    title=f"Trial {trial.number}", candidate=fingerprint(spec), parent=fingerprint(base)), spec.model_dump_json())  # pm-lint: allow PM007 -- persist the proposed recipe for the trial
                score = score_candidate(spec, runner.evaluate(train, spec))
                runner.history.append(StudyEvent(run_id=runner.history.run_id, kind="context score",
                    title=f"Trial {trial.number}", candidate=fingerprint(spec), quality=score.mean_quality,
                    input_tokens=round(score.mean_input_tokens)), score.model_dump_json())  # pm-lint: allow PM007 -- persist the trial score for graph inspection
                trial.set_user_attr("score", score.model_dump_json())  # pm-lint: allow PM007 -- Optuna storage boundary
                study.tell(trial, values=(score.mean_quality, score.mean_input_tokens))
            except BaseException as error:
                runner.history.append(StudyEvent(run_id=runner.history.run_id, kind="failed trial",
                    title=f"Trial {trial.number}"), format_error(error))
                trial.set_user_attr("failure", format_error(error))
                study.tell(trial, state=TrialState.FAIL)
                raise
        baseline = score_candidate(base, runner.evaluate(validation, base))
        selected = baseline
        considered = [baseline]
        for trial_result in study.best_trials:
            candidate = CandidateScore.model_validate_json(trial_result.user_attrs["score"]).spec
            if candidate == base:
                continue
            measured = score_candidate(candidate, runner.evaluate(validation, candidate))
            considered.append(measured)
            if measured.preferred_to(selected):
                selected = measured
        return SearchResult(selected=selected.spec, considered=tuple(considered),
                            pareto_trials=tuple(trial.number for trial in study.best_trials))


class ReflectionExample(TypedDict):
    evidence: str
    observed: str
    feedback: str


class PromptCandidate(FrozenRecord):
    classification: str = Field(min_length=1, max_length=7500)
    packing: str | None = None

    def apply_to(self, spec: ResolvedSpec, packing_source: str | None) -> ResolvedSpec:
        names = [item.source for item in spec.instructions]
        if names.count("classification") != 1:
            raise ValueError("This GEPA binding requires one named classification instruction block.")
        blocks: list[InstructionBlock] = []
        for block in spec.instructions:
            if block.source == "classification":
                blocks.append(InstructionBlock(source=block.source, role=block.role, text=self.classification))
            else:
                blocks.append(block)
        edited = spec.model_copy(update={"instructions": tuple(blocks)})  # pm-lint: allow PM005 -- typed immutable instruction edit
        if self.packing is None and packing_source is None:
            return edited
        if self.packing is None or packing_source is None:
            raise ValueError("A packing component needs its declared optional source and typed value.")
        proposed = SourcePolicy.model_validate_json(self.packing)
        if proposed.source != packing_source:
            raise ValueError("A packing proposal cannot change its authorized source.")
        before = next((item for item in spec.sources if item.source == packing_source), SourcePolicy(source=packing_source))
        if proposed.predicate != before.predicate or proposed.interleave != before.interleave:
            raise ValueError("Packing cannot edit access predicates or the layout skeleton.")
        if proposed == before:
            return edited
        policies = list(spec.sources)
        if before in policies:
            policies[policies.index(before)] = proposed
        else:
            policies.append(proposed)
        return edited.model_copy(update={"sources": tuple(policies)})  # pm-lint: allow PM005 -- typed structural patch


class ReflectionPrompt(FrozenRecord):
    component: str
    system: str
    evidence: str
    model: str
    response: str


class StudyLogger:
    """GEPA's logger boundary stores its progress and checkpoint files for the debugger."""

    def __init__(self, path: Path, history: StudyHistory) -> None:
        self.path = path
        self.history = history

    def log(self, message: str) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
        self.history.append(StudyEvent(run_id=self.history.run_id, kind="optimizer log", title=message[:100]), message)
        self.history.archive(self.path.parent)


class GepaAdapter(GEPAAdapter[EvalCase, TrialSample, TrialSample]):
    """GEPA's dicts and callbacks stay at this library's required boundary."""

    def __init__(self, runner: StudyRunner, base: ResolvedSpec) -> None:
        self.runner = runner
        self.base = base

    def evaluate(self, batch: list[EvalCase], candidate: dict[str, str],  # pm-lint: allow PM004 -- GEPA component names
                 capture_traces: bool = False) -> EvaluationBatch[TrialSample, TrialSample]:
        spec = PromptCandidate.model_validate(candidate).apply_to(self.base, self.runner.manifest.gepa_packing_source)
        jobs = [EvaluationJob(case=case, spec=spec, replica=0) for case in batch]
        outputs = self.runner.execute_jobs(jobs)
        for item in outputs:
            if not item.fresh:
                raise ValueError(f"GEPA trial {item.attempt_id} lacks freshness evidence.")
        return EvaluationBatch(outputs=outputs, scores=[item.quality for item in outputs],
            trajectories=outputs if capture_traces else None)

    def make_reflective_dataset(self, candidate: dict[str, str],  # pm-lint: allow PM004 -- required GEPA component map
                                eval_batch: EvaluationBatch[TrialSample, TrialSample],
                                components_to_update: list[str]) -> Mapping[str, Sequence[ReflectionExample]]:  # pm-lint: allow PM004 -- GEPA dataset boundary
        PromptCandidate.model_validate(candidate)
        examples: list[ReflectionExample] = []
        for sample in eval_batch.outputs:
            case = next(case for case in self.runner.manifest.cases if case.case_id == sample.case_id)
            original = self.runner.store.load(case.build_id)
            evidence = original.snapshot.query
            observed = "\n".join(f"{item.source_id}: {item.category} because {item.reasoning}" for item in sample.items)
            feedback = "\n".join(
                f"Allowed categories {item.expected.allowed_categories}. Controls correct {item.controls_correct}. "
                f"Required sources present {item.required_evidence_present}." for item in sample.items)
            examples.append(ReflectionExample(evidence=evidence, observed=observed, feedback=feedback))
        return {component: examples for component in components_to_update}  # pm-lint: allow PM005 -- required GEPA reflection dataset

    def reflect(self, candidate: dict[str, str],  # pm-lint: allow PM004 -- GEPA component names
                          reflective_dataset: Mapping[str, Sequence[Mapping[str, str]]],  # pm-lint: allow PM004 -- GEPA external reflection data
                          components_to_update: list[str]) -> dict[str, str]:  # pm-lint: allow PM004 -- GEPA expects edited component text
        original = PromptCandidate.model_validate(candidate)
        if components_to_update not in (["classification"], ["packing"]):
            raise ValueError(f"GEPA requested undeclared components {components_to_update}")
        self.runner.check_budget()
        self.runner.evaluations_started += 1
        reports: list[str] = []
        for example in reflective_dataset[components_to_update[0]]:
            reports.append(f"Evidence: {example['evidence']}\nOutput: {example['observed']}\nLabel: {example['feedback']}")
        for note in self.runner.bundles.feedback_for(self.runner.baseline.scope.ghost_id):
            if note.diagnosis not in (FeedbackKind.Selection, FeedbackKind.Instructions):
                continue
            reviewed_build = self.runner.store.load(note.build_id)
            if reviewed_build.plan.binding.bundle_id != self.runner.manifest.baseline_bundle:
                continue
            # Training may consume private feedback only from declared training episodes.
            if not any(case.build_id == note.build_id and case.split == Split.Train for case in self.runner.manifest.cases):
                continue
            reports.append("Private operator comment on this training case: " + note.body)
        instruction = Turn(Role.System, "Revise the classification instructions using these labeled triage decisions. "
            "Preserve the category meanings, current-source authority, and character perspective. "
            "Keep case names, specific events, and example utterances out of the reusable instructions. Return only the revised instructions.")
        current = original.classification
        component = components_to_update[0]
        if component == "packing":
            if original.packing is None:
                raise ValueError("Packing is not editable in this study.")
            current = original.packing
            instruction = Turn(Role.System, "Return one JSON source packing policy. Preserve the source name. "
                "Adjust cap (null or nonnegative integer), weight (nonnegative), or cluster_cap (null or positive integer) "
                "to improve the labeled decisions at lower token cost. Return only valid JSON.")
        evidence = Turn(Role.User, current + "\n\n" + "\n\n".join(reports))
        # This teacher session belongs solely to this study. Its transport counts every retry.
        teacher_transport = self.runner.reflection.model.ensure_client(cancel=self.runner.cancel).client
        teacher_transport.study_budget = self.runner.request_limit
        revised = self.runner.reflection.complete((instruction, evidence),
            settings=GenerationSettings(fresh_sample=True, temperature=0.4, enable_thinking=False))
        parent = original.apply_to(self.base, self.runner.manifest.gepa_packing_source)
        parent_id = fingerprint(parent)
        reflection = ReflectionPrompt(component=component, system=instruction.content.text, evidence=evidence.content.text,
            model=self.runner.reflection.model.connection.model, response=revised)
        self.runner.history.append(StudyEvent(run_id=self.runner.history.run_id, kind="teacher answer",
            title=component, parent=parent_id), reflection.model_dump_json())  # pm-lint: allow PM007 -- exact teacher exchange in the study journal
        draft = revised.strip()
        try:
            if component == "packing":
                merged = PromptCandidate(classification=original.classification, packing=draft)
            else:
                merged = PromptCandidate(classification=draft, packing=original.packing)
            spec = merged.apply_to(self.base, self.runner.manifest.gepa_packing_source)
            self.runner.history.append(StudyEvent(run_id=self.runner.history.run_id, kind="reflection",
                title=component, parent=parent_id, candidate=fingerprint(spec)), spec.model_dump_json())  # pm-lint: allow PM007 -- retain the proposed recipe
        except (ValidationError, ValueError) as error:
            self.runner.history.append(StudyEvent(run_id=self.runner.history.run_id, kind="rejected proposal",
                title=component, parent=parent_id), f"{format_error(error)}\n{draft}")
            StudyLogger(self.runner.output / "infeasible-proposals.log", self.runner.history).log(f"{format_error(error)}\nProposed {component}:\n{draft}")
            draft = current
        return {component: draft}  # pm-lint: allow PM005 -- external GEPA proposal output

    def optimize(self) -> SearchResult:
        instructions = next(block for block in self.base.instructions if block.source == "classification")
        seed = {"classification": instructions.text}
        manifest = self.runner.manifest
        packing_source = manifest.gepa_packing_source
        if packing_source is not None:
            contract = self.runner.store.load(manifest.cases[0].build_id).plan.contract
            if packing_source not in contract.optional_sources:
                raise ValueError(f"{packing_source} is not an optional source in the frozen contract.")
            policy = next((item for item in self.base.sources if item.source == packing_source), SourcePolicy(source=packing_source))
            seed["packing"] = policy.model_dump_json()  # pm-lint: allow PM007 -- GEPA requires text components
        training = ListDataLoader(manifest.cases_in(Split.Train))
        validation = ListDataLoader(manifest.cases_in(Split.Validation))
        result: GEPAResult[TrialSample, int] = optimize(seed_candidate=seed, trainset=training,  # pm-lint: allow PM005 -- external GEPA component map
            valset=validation, adapter=self, logger=StudyLogger(self.runner.output / "reflection.log", self.runner.history),
            custom_candidate_proposer=self.reflect,  # pm-lint: allow PM003 -- GEPA proposal callback API
            stop_callbacks=MaxCandidateProposalsStopper(manifest.max_trials),
            max_metric_calls=min(manifest.max_samples, manifest.max_trials * (len(manifest.cases_in(Split.Validation)) + 2)),
            skip_perfect_score=False, reflection_minibatch_size=1, cache_evaluation=False,
            seed=manifest.seed, run_dir=str(self.runner.output / "gepa"), raise_on_exception=True)
        selected = PromptCandidate.model_validate(result.best_candidate).apply_to(self.base, packing_source)
        return SearchResult(selected=selected, considered=())
