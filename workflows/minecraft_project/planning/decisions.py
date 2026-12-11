from __future__ import annotations

from dataclasses import replace
import hashlib
from pm_workflows.python_role import RoleContext
from pydantic import ValidationError, TypeAdapter, JsonValue
from pm.utils.llm_validation import format_error
from pm.constants import Sampler
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.role_model import role_model
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.generation import GenerationSettings, ResponseFormat, ResponseSchema
from pm.llm.structured import parse_response, JsonOutputError
from workflows.minecraft_project.schemas import EvidenceDecision
from workflows.minecraft_project.planning.graded_review import ProjectReviewer, ProjectReviewRequest
from workflows.minecraft_project.tree_store import TreeStore, digest
from workflows.minecraft_project.evidence_selection import catalog, read_source
from workflows.minecraft_project.planning.run_context import RESOURCES, request
from workflows.minecraft_project.planning.context_contracts import (
    DecisionContext, ReviewContext, VerificationContext, DecisionRole, ArchiveReference, SourceBinding, SourceRead, EvidenceCatalog,
    SourceCatalogArchive, SourceReadBatch, DecisionInputReceipt, RejectedDecision, RawDecision)
from workflows.minecraft_project.planning.rendering import ProjectDecisionRenderInput, render_project_decision


def decision_schema(contract: type[EvidenceDecision]) -> dict[str, JsonValue]:
    schema = contract.model_json_schema()
    node = schema.get("$defs", {}).get("Node")
    if node is not None:
        node["required"] = [key for key in node["properties"] if key != "revision"]
    return TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(schema)


def reason[T: EvidenceDecision](context: RoleContext, store: TreeStore, role: DecisionRole,
                               contract: type[T], payload: DecisionContext, budget: SampleBudget | None = None) -> T:
    runtime = context.runtime
    if runtime is None:
        raise RuntimeError("Project reasoning requires its workflow runtime.")
    budget = budget if budget is not None else SampleBudget(role_model(runtime).validation_attempts)
    selected = payload.model_copy(deep=True)
    archive = f"planning/context/{len(store.decisions) + 1:04d}-full-input.json"
    store.write(archive, payload)
    sources = catalog(context, store)
    archive_path = store.path_for(archive)
    sources["decision_context"] = SourceBinding(path=str(archive_path.resolve()),
        sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest())
    relative = f"planning/context/{len(store.decisions) + 1:04d}-catalog.json"
    source_catalog = SourceCatalogArchive(sources=sources)
    store.write(relative, source_catalog)
    index = store.path_for(relative)
    sources["evidence_index"] = SourceBinding(path=str(index.resolve()), sha256=hashlib.sha256(index.read_bytes()).hexdigest())
    groups: dict[str, int] = {}
    for name in sources:
        group = name.split('/')[0]
        groups[group] = groups.get(group, 0) + 1
    selected.evidence_catalog = EvidenceCatalog(index_source="evidence_index", source_groups=groups,
        named_sources=tuple(name for name in sources if '/' not in name))
    selected.evidence_catalog_receipt = ArchiveReference(original_receipt=relative, original_digest=digest(source_catalog))
    seen: set[str] = set()
    while True:
        result = reason_once(context, store, role, contract, selected, budget, tuple(sources))
        if not result.evidence_requests:
            return result
        if budget.exhausted:
            raise AnswerAttemptsExhausted(result.model_dump_json(), "The decision requested more evidence on its last attempt.")  # pm-lint: allow PM007 -- retain the actual response in the failure receipt
        reads: list[SourceRead] = []
        for query in result.evidence_requests:
            key = digest(query)
            if key in seen:
                continue  # The earlier read remains in retrieved_evidence.
            seen.add(key)
            reads.append(read_source(sources, query))
        relative = store.decisions[-1]["path"] + "/retrieved.json"
        store.write(relative, SourceReadBatch(reads=tuple(reads)))
        selected.retrieved_evidence = (*selected.retrieved_evidence, *reads)
        runtime.check_cancelled()


def reason_once[T: EvidenceDecision](context: RoleContext, store: TreeStore, role: DecisionRole,
                                    contract: type[T], payload: DecisionContext, budget: SampleBudget, source_names: tuple[str, ...]) -> T:
    runtime = context.runtime
    if runtime is None:
        raise RuntimeError("Project reasoning requires its workflow runtime.")
    runtime.check_cancelled()
    name = f"decisions/{len(store.decisions) + 1:04d}-{role.value}"
    store.write(name + "/unscoped-context.json", payload)
    selected = payload.model_copy(deep=True)
    selected.context_archive = ArchiveReference(original_receipt=name + "/unscoped-context.json",
        original_digest=digest(payload), catalog_source="decision_context")
    session = role_model(runtime)
    if isinstance(selected, (ReviewContext, VerificationContext)):
        project = request(context)
        character = project.persona_context.companion_name or project.body_id
        source = ProjectReviewRequest.capture(selected, character, source_names)
        database = session.model.owner.database or store.root / "project-review.sqlite"
        reviewer = ProjectReviewer(CompilerRuntime(session, database))
        built = reviewer.prepare(source)
        store.write(name + "/request.json", source)
        store.write(name + "/input.json", DecisionInputReceipt(identity=selected.identity, context=selected,
            input_tokens=built.rendered.estimated_tokens, input_ceiling=built.rendered.input_ceiling))
        store.decisions.append({"role": role.value, "path": name,
            "identity": selected.identity.model_dump(mode="json"), "build_id": built.build_id})
        store.save()
        remaining = budget.limit - budget.used
        if remaining <= 0:
            raise AnswerAttemptsExhausted("", "No samples remain for this project review.")
        try:
            assessment = reviewer.assess(source, built, remaining)
        except AnswerAttemptsExhausted:
            budget.used += remaining
            raise
        budget.used += reviewer.compiler.last_accepted_samples
        runtime.check_cancelled()
        result = assessment.route(source)
        if not isinstance(result, contract):
            raise TypeError(f"Expected {contract.__name__} for {role.value}, received {type(result).__name__}.")
        store.write(name + "/assessment.json", assessment)
        store.write(name + "/output.json", result)
        return result
    schema = decision_schema(contract)
    system = ((RESOURCES / f"{role.value}.md").read_text(encoding="utf-8")
        + "\nUse evidence_requests to inspect an original catalog source and numbered lines or query. "
        "Read evidence_index for exact source names. Retrieval requests do not commit a plan or acceptance. "
        "After retrieval, return your final decision with evidence_requests empty. "
        "The response_format defines the output schema.")
    generation = GenerationSettings(enable_thinking=False, temperature=Sampler.TempInstruct,
        response_format=ResponseFormat(type="json_schema", json_schema=ResponseSchema(
            name=contract.__name__, strict=True, schema_body=schema)))
    settings = session.renderer_settings_for(generation)
    input = ProjectDecisionRenderInput("Minecraft " + role.value, system, (), context=selected)
    prompt = render_project_decision(input, settings)
    store.write(name + "/input.json", DecisionInputReceipt(identity=selected.identity,
        context=selected, input_tokens=prompt.estimated_tokens, input_ceiling=prompt.input_ceiling))
    store.decisions.append({"role": role.value, "path": name, "identity": selected.identity.model_dump(mode="json")})
    store.save()
    attempt = 0
    while True:
        text = session.complete(prompt.turns, settings=generation.for_request(fresh_sample=budget.used > 0), budget=budget)
        store.write(name + "/raw.json", RawDecision(text=text))
        runtime.check_cancelled()
        try:
            result = parse_response(text, contract)
            break
        except (JsonOutputError, ValidationError) as error:
            attempt += 1
            diagnostic = format_error(error)
            store.write(name + f"/rejection-{attempt:02d}.json", RejectedDecision(text=text, error=diagnostic))
            if budget.exhausted:
                raise AnswerAttemptsExhausted(text, f"{role.value} exhausted its response validation budget.") from error
            input = replace(input, rejected_answer=text, problem=diagnostic)
            prompt = render_project_decision(input, settings)
    store.write(name + "/output.json", result)
    return result
