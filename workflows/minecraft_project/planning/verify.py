"""Verifier role: mechanical condition evaluation plus a model review of one finished leaf."""
from __future__ import annotations
from workflows.minecraft_project.schemas import ProjectPhaseResult

import json
from datetime import datetime, timezone

from pm.utils import yaml_util
from pm_workflows.python_role import RoleContext
from pm.runs.review import PASSING_REVIEWS, review_passes, review_policy

from workflows.minecraft_project.schemas import Condition, Node, VerificationReview
from workflows.minecraft_project.tree_store import TreeStore
from workflows.minecraft_project.acceptance import evaluate, observe_conditions
from workflows.minecraft_project.planning.run_context import boundary, identity, project_intent, request, scoped_reads
from workflows.minecraft_project.planning.context_selection import select_recorded_reads
from workflows.minecraft_project.planning.decisions import reason
from workflows.minecraft_project.planning.context_contracts import VerificationContext, ReviewPolicy, RecordedRead, DecisionRole
from workflows.minecraft_project.planning.context_sources import decision_identity, decision_intent


def verify_node(context: RoleContext, store: TreeStore, node: Node, actor_attempt: str) -> ProjectPhaseResult:
    """Require original actor provenance and fresh independent world reads."""
    verifier_id = f"verifier-{len(store.state['decisions']) + 1:04d}-{node.id}"
    ident = identity(context, store, node=node, actor_attempt=actor_attempt, verifier_attempt=verifier_id)
    reads = observe_conditions(context, node.criteria)
    checks = evaluate(node.criteria, reads, certificates=store.state["acceptances"])
    relative = f"verification/{verifier_id}.json"
    # Persist original reads before inference so an interruption retains evidence.
    store.write(relative, {"schema": "pm.minecraft-leaf-verification.v1", "identity": ident,
                           "verified": False, "reads": reads, "checks": checks, "review": {"status": "pending"}})
    policy = ReviewPolicy.model_validate(review_policy(request(context).review_mode))
    input = VerificationContext(identity=decision_identity(context, store, node=node, actor_attempt=actor_attempt, verifier_attempt=verifier_id),
        project_intent=decision_intent(context, store), review_policy=policy, specification=node,
        reads=select_recorded_reads(tuple(RecordedRead.model_validate(row) for row in reads)), checks=checks, original_receipt=relative)
    review_result = reason(context, store, DecisionRole.Verifier, VerificationReview, input)
    complete_ids = {row.id for row in node.criteria}
    reported_ids = list(review_result.criterion_ids)
    failed_criteria = tuple(criterion for criterion in node.criteria if not checks[criterion.id])
    current_instruction: bool | None = None
    if not failed_criteria and review_passes(review_result.status, request(context).review_mode):
        current_instruction = boundary(context, store)
    verified = current_instruction is True
    files = []
    if node.kind == "leaf":
        attempt = next(row for row in store.state["attempts"] if row["id"] == actor_attempt)
        actor = yaml_util.safe_load((store.root / attempt["report"]).read_text(encoding="utf-8"))
        journal = [json.loads(line) for line in (store.root / attempt["journal"]).read_text(encoding="utf-8").splitlines()]
        dispatches = {row["seq"]: row for row in journal if row["event"] == "dispatch"}
        results = [row for row in journal if row["event"] == "result"]
        verified = (verified and actor["outcome"]["status"] == "complete" and bool(results)
                    and actor["task_reference"] == {**store.state["selection"], "actor_attempt": actor_attempt}
                    and all(row["seq"] in dispatches and dispatches[row["seq"]]["tool"] == row["tool"]
                            and dispatches[row["seq"]]["arguments"] == row["arguments"] for row in results)
                    and len({row["seq"] for row in results}) == len(results)
                    and len(dispatches) == len(results))
        files = [attempt["report"], attempt["journal"]]
    # Coverage comes from original reads and backend checks. The model's ID
    # list is diagnostic; it must not make a valid result fail bookkeeping.
    review_result.criterion_ids = sorted(complete_ids) if verified else reported_ids
    recorded_review = review_result.model_dump(mode="json")
    if verified:
        recorded_review["status"] = "accepted"
    store.write(relative, {"schema": "pm.minecraft-leaf-verification.v1", "identity": ident,
        "verified": verified, "reads": reads, "checks": checks, "review": recorded_review,
        "review_judgment": review_result.status, "review_mode": request(context).review_mode,
        "reported_criterion_ids": reported_ids, "criterion_coverage_source": "backend_checks",
        "outcome": "completion_evidence" if verified else "unmet_completion_conditions"})
    if verified:
        store.accept(node.id, relative, files)
        from workflows.minecraft.runtime import require_minecraft_runtime
        boundary_owner = require_minecraft_runtime(context.runtime).managed_boundary
        if boundary_owner is not None:
            observed_at = datetime.fromtimestamp(min(row["time"] for row in reads), timezone.utc) if reads else None
            boundary_owner.milestone(verifier_id, review_result.summary, relative, observed_at)
        return ProjectPhaseResult(status="accepted", summary=review_result.summary)
    status = "replan" if review_result.status in PASSING_REVIEWS else review_result.status
    summary = verification_failure(failed_criteria, current_instruction, review_result)
    return ProjectPhaseResult(status=status, summary=summary)


def verification_failure(failed_criteria: tuple[Condition, ...], current_instruction: bool | None,
                         review: VerificationReview) -> str:
    """Tell the planner which objective gate prevented acceptance when a reviewer endorsed the result."""
    if failed_criteria:
        missing = ", ".join(f"{criterion.id} ({criterion.description})" for criterion in failed_criteria)
        return "Independent observations have not established " + missing + "."
    if current_instruction is False:
        return "The project instruction changed during verification."
    if review.status in PASSING_REVIEWS:
        return "The required approval or actor completion provenance is still outstanding."
    return review.summary


def verify(context: RoleContext, store: TreeStore) -> ProjectPhaseResult:
    """Verify the exact completion candidate before releasing dependencies."""
    selected = store.state["selection"]
    node = next(node for node in store.load().nodes if node.id == selected["leaf_id"])
    return verify_node(context, store, node, selected["actor_attempt"])

