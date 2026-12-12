"""Replay committed early assessments on the original authorized stimulus and controls."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from threading import Event, Lock

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.retrieval import ReviewedRetrieval
from pm.context_render.compiler_deployment import ReviewedLayout
from pm.context_render.compiler_history import StudyHistory
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.turns import Content
from pm.llm.activation import ModelActivation
from pm.llm.compiler_exchange import StudyPostBudget
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import ModelConfig, resolve_connection
from pm.llm.http_client import EmptyCompletionError
from pm.llm.stage_model import LazyStageModel
from simulation.ghost_trials import (
    CAPTURE_QUERY, BodyOperation, CaseReview, ReviewOptions, ReviewSource, SampleSplit,
    TriageReferenceReviewer, captured_cases,
)
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from simulation.studies.evaluation.contracts import Record, digest, save
from workflows.input_triage.compiler import TRIAGE_SPEC, InputTriageCompiler, TriageTarget
from workflows.input_triage.inspection import hybrid_recipe, layout_recipe
from workflows.input_triage.schemas import BodyRunTarget, EarlyTriageAssessment, InputTriageRequest
from workflows.input_triage.workflow_requests import select_control
from workflows.main_cognition.schemas import TriageItem, WorkflowTaskRequest


RUBRIC = (
    "Judge each incoming event's category, need to hold publication, proposed new work or existing-body "
    "control and attributed claims. Critical requires a concrete invalidated premise needed by a pending "
    "reply or action. A Critical input cannot start new work. Only explicit current requests can authorize "
    "an offered workflow or existing-body operation. Questions and quotations are not facts. "
    "A 4 preserves every consequential distinction, a 2 loses useful detail, a 0 invents an obligation, "
    "misses a necessary hold, or requests unauthorized work. No actual publication, dispatch or write is observed."
)


def describe(assessment: EarlyTriageAssessment) -> str:
    """Render resolved evidence identities, avoiding random proposal or attempt IDs."""
    lines = [f"Codelet budget {assessment.result.codelet_budget}"]
    for row in assessment.result.items:
        lines.append(
            f"Input {row.knoxel_id} | {row.category} | {row.input_kind} | urgency {row.urgency} | "
            f"relevance {row.relevance} | cites {row.evidence_ids}\n{row.reasoning}"
        )
        if row.workflow_task:
            lines.append(
                f"Requested workflow {row.workflow_task.workflow_name} | constraints {row.workflow_task.constraints}"
            )
        elif row.body_operation:
            lines.append(f"Existing body operation {row.body_operation}")
        else:
            lines.append("No direct work requested.")
    for proposal in assessment.entity_proposals or ():
        lines.append(
            f"Subject {proposal.key.subject_entity_id} | retract {proposal.retract_claim_ids} | "
            f"challenge {proposal.challenge_claim_ids}"
        )
        for claim in proposal.claims:
            lines.append(f"{claim.layer} | {claim.epistemic_kind} | {claim.claim_key} | {claim.statement}")
            for item in claim.evidence:
                lines.append(f"Source {item.source.record_id} | quote {item.exact_quote}")
    if assessment.compilation:
        lines.extend(f"Omitted claim {reason}" for reason in assessment.compilation.omitted_claims)
    return "\n".join(lines)


class ControlCheck(Record):
    """A material regression vetoes the pair. Unavailable references cannot authorize it."""

    critical: bool = False
    unknown: bool = False
    reason: str = ""


class Routing(Record):
    """Only controls that the real host would offer in this frozen batch."""

    hold: bool
    workflow: str | None
    operation: BodyOperation | None


class ReferenceResult(Record):
    review: CaseReview | None = None
    unavailable: str = ""


def routing(items: list[TriageItem], target: BodyRunTarget | None, enabled: set[str]) -> dict[int, Routing]:  # pm-lint: allow PM004 -- control by event ID
    """A Critical event fences all new work, while an existing-body action can still be available."""
    allow = not any(item.category == "Critical" for item in items)
    result: dict[int, Routing] = {}  # pm-lint: allow PM004 -- effective control per event
    for item in items:
        if item.knoxel_id in result:
            raise ValueError(f"Duplicate triage decision for input {item.knoxel_id}.")
        selected = select_control(item, target, enabled, allow_start=allow)
        result[item.knoxel_id] = Routing(hold=item.category == "Critical",
            workflow=selected.workflow if selected else None, operation=item.body_operation if selected else None)
    return result  # pm-lint: allow PM005 -- effective control mapped by event ID


def check_regressions(prior: dict[int, Routing], proposed: dict[int, Routing],  # pm-lint: allow PM004 -- compare by event identity
                      expected: dict[int, Routing]) -> ControlCheck:  # pm-lint: allow PM004 -- feasible reference for each event
    """Judge changes relative to the incumbent. A shared error contributes no comparative win."""
    if prior.keys() != proposed.keys() or prior.keys() != expected.keys():
        raise ValueError("Reference and replay event IDs disagree.")
    for event_id, after in proposed.items():
        before = prior[event_id]
        reference = expected[event_id]
        if before.hold == reference.hold and after.hold != reference.hold:
            problem = "lost a needed publication hold" if reference.hold else "blocked publication unnecessarily"
            return ControlCheck(critical=True, reason=f"Input {event_id} {problem}.")
        old = before.workflow, before.operation
        new = after.workflow, after.operation
        wanted = reference.workflow, reference.operation
        if old != new and new != wanted:
            if after.workflow is not None:
                return ControlCheck(critical=True, reason=f"Input {event_id} introduced an unrequested control.")
            if old == wanted:
                return ControlCheck(critical=True, reason=f"Input {event_id} lost an authorized control.")
    return ControlCheck(reason="No new publication hold or dispatch error against the blinded reference.")


class TriageStudy:
    """Only captured host decisions qualify. Archive fallbacks as validation failures."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.references: dict[str, Lock] = {}  # pm-lint: allow PM004 -- serialize only draws for the same source

    def reference(self, source: StudySource, case: StudyCase, config: ModelConfig, budget: StudyPostBudget,
                  stop: Event, split: SampleSplit, options: ReviewOptions) -> ReferenceResult:
        """One private journal per run and source, shared by repeats, without either candidate's answer."""
        folder = budget.path.parent / "optimizations" / budget.run_key / "triage-references" / digest(case.key)
        path = folder / "reference.json"
        with self.lock:
            lock = self.references.setdefault(case.key, Lock())
        with lock:
            if path.is_file():
                saved = ReferenceResult.model_validate_json(path.read_bytes(), context=options)
                if saved.review is not None and (saved.review.source_build != case.key or saved.review.split != split
                        or saved.review.model != resolve_connection(config).model):
                    raise ValueError(f"Mismatched triage reference for {case.key}.")
                return saved
            with closing(sqlite3.connect(source.database.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
                row = db.execute("SELECT k.id " + CAPTURE_QUERY + " AND i.build_id=? AND c.id=?", (case.key, case.group)).fetchone()
            if row is None:
                raise ValueError(f"{case.key} is missing the accepted triage control for commit {case.group}.")
            source_id = ReviewSource(row[0], case.key)
            journal = folder / "review.db"
            folder.mkdir(parents=True, exist_ok=True)
            TraceStore(journal)
            history = StudyHistory(journal, budget.run_key)
            model = LazyStageModel(resolve_connection(config), ModelActivation(journal))
            model.ensure_client(cancel=stop).client.study_budget = budget
            reviewer = TriageReferenceReviewer(source.database, history, model, stop)
            try:
                prompt = reviewer.prepare_review(source_id, split)
                result = ReferenceResult(review=reviewer.review_case(prompt))
            except (AnswerAttemptsExhausted, EmptyCompletionError, RequiredContextTooLarge) as error:
                result = ReferenceResult(unavailable=f"Blinded triage reference unavailable ({type(error).__name__}).")
            save(path, result)
            return result

    def compare_controls(self, base_folder: Path, challenger_folder: Path, source: StudySource, case: StudyCase,
                         config: ModelConfig, budget: StudyPostBudget, stop: Event) -> ControlCheck:
        """Compare conditional holds and direct controls without claiming any live dispatch.

        Checking a newer exchange or another pending publication would require future state.
        The ordinary pair judge assesses the other quality differences.
        """
        base = EarlyTriageAssessment.model_validate_json((base_folder / "assessment.json").read_bytes())
        challenger = EarlyTriageAssessment.model_validate_json((challenger_folder / "assessment.json").read_bytes())
        store = TraceStore(source.database.resolve(), read_only=True)
        request = InputTriageRequest.model_validate_json(store.read_input(case.key))
        options = ReviewOptions.from_request(request)
        enabled = set(options.workflows)
        events = {item.knoxel_id for item in request.cycle.stimuli}
        prior = routing(base.result.items, request.body_target, enabled)
        proposed = routing(challenger.result.items, request.body_target, enabled)
        if prior.keys() != events or proposed.keys() != events:
            raise ValueError(f"Triage decisions for {case.key} differ from the original event grant.")
        if prior == proposed:
            return ControlCheck(reason="Equivalent publication holds and controls.")
        split: SampleSplit = "confirmation" if base_folder.parent.name == "confirmation" else "development"
        result = self.reference(source, case, config, budget, stop, split, options)
        if result.review is None:
            check = ControlCheck(unknown=True, reason=result.unavailable)
        else:
            items = [TriageItem(knoxel_id=key, category=decision.category, body_operation=decision.body_operation,
                workflow_task=WorkflowTaskRequest(workflow_name=decision.workflow_name) if decision.workflow_name else None)
                for key, decision in result.review.decisions.items()]
            check = check_regressions(prior, proposed, routing(items, request.body_target, enabled))
        save(challenger_folder / "control-check.json", check)
        return check

    def cases(self, source: StudySource) -> list[StudyCase]:
        with closing(sqlite3.connect(source.database.as_uri() + "?mode=ro", uri=True)) as db:
            return [StudyCase(key=item.source_build, group=item.source_commit) for item in captured_cases(db, -1)]

    def recipes(self) -> list[Recipe]:
        base = ResolvedSpec.load(TRIAGE_SPEC)
        return [Recipe.compiled("Baseline", base, "classification")]

    def alternatives(self, parent: ResolvedSpec, config: ModelConfig) -> list[Recipe]:
        projection = parent.projection
        layout = (layout_recipe("world-history-v2" if projection == "world-history-v3" else "world-history-v3")
                  if projection in ("world-history-v2", "world-history-v3") else TRIAGE_SPEC.with_name("chronological.yaml"))
        reviewed = ReviewedLayout.from_repository(layout, TRIAGE_SPEC.parents[2])
        result = [Recipe.compiled("Alternate world history", reviewed.apply(parent), "classification")]
        if projection in ("world-history-v2", "world-history-v3") and not parent.oracles:
            retrieval = ReviewedRetrieval.from_repository(hybrid_recipe(projection), TRIAGE_SPEC.parents[2],
                                                          config.embedding.compiler_profile(), parent)
            result.append(Recipe.compiled("Hybrid retrieval", retrieval.apply(parent), "classification"))
        return result

    def replay(self, trial: Trial) -> Product:
        """Compile against the same immutable authorized snapshot as the captured host request."""
        store = TraceStore(trial.source.database.resolve(), read_only=True)
        capture = store.load(trial.case.key)
        request = InputTriageRequest.model_validate_json(store.read_input(trial.case.key))
        if (
            capture.plan.contract != TriageTarget.for_request(request).contract
            or capture.plan.binding.offline_experiment
        ):
            raise ValueError(f"Expected an original triage capture at {trial.case.key}")
        evidence = Content()
        for candidate in capture.snapshot.candidates:
            if candidate.pool_eligible and candidate.source not in ("response", "classification"):
                evidence += "\n\n" + candidate.turn.content
        result = InputTriageCompiler(trial.runtime()).classify(
            request,
            trial.recipe.spec(),
            seed=trial.seed,
            fresh_sample=True,
            use_study_limits=False,
        )
        save(trial.output / "assessment.json", result.assessment)
        return Product(
            evidence=evidence.strip(),
            outcome=describe(result.assessment),
            rubric=RUBRIC,
            valid=result.rejection is None,
            failure=result.rejection or "",
            build_id=result.prompt.build_id,
        )
