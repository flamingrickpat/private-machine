"""Private thought role.

Entry point: ``run(context)``. Performs the chosen operation over the frozen
private candidates and writes the compact thought alongside its original draft. The message
builder is pure and tested without a kernel, model, or MemoryStore.
"""
from __future__ import annotations

from pm.utils.llm_validation import format_error
from pm.llm.generation import GenerationSettings
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.turns import Role, Turn
from pm.llm.prompt_compiler import CompilerRuntime, PassOutputs, RenderedInput

from pathlib import Path
from typing import Annotated, Literal, Self
import json
from dataclasses import dataclass
from workflows.inner_thought.rendering import inspection as render_inspection

from pm.constants import Sampler
from pm.context_render.correction import CorrectionHistory
from pm_workflows.python_role import RoleContext

from workflows.inner_thought.operations import validate_operation
from workflows.inner_thought.pipeline import InquiryCorrectionRejected, ModelProposalError
from workflows.inner_thought.schemas import PrivateRoleResult
from workflows.inner_thought.schemas import InnerRequest, ThoughtResult, TriggerChoice
from pm.runs.role_io import load_yaml, read_request, write_report
from pm.llm.role_model import role_model
from pm.llm.structured import parse_response, JsonOutputError
from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError, ValidationInfo, model_validator
from pm.context_render.prompt import RenderSettings, RenderedPrompt
from workflows.inner_thought.prompt_selection import (
    InquiryCitations, PrivatePromptInput, PrivateEvidenceBlock, private_frame, private_source_blocks,
    select_private_evidence,
)
from workflows.inner_thought.request_views import OperationSuggestion

WORKFLOW_DIR = Path(__file__).resolve().parent


class ThoughtPrompts(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    system_prompt: str
    user_template: str


def load_prompts(path: Path | None = None) -> ThoughtPrompts:
    return load_yaml(path or WORKFLOW_DIR / "prompts.yaml", ThoughtPrompts)


class ThoughtEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stage_kind: Literal["linear_thought"] = "linear_thought"
    request: InnerRequest
    trigger: TriggerChoice = Field(default_factory=TriggerChoice)
    operation: OperationSuggestion | None = None


@dataclass(frozen=True, slots=True)
class ThoughtRenderInput:
    request: ThoughtEnvelope
    prompts: ThoughtPrompts
    correction: str = ""


def render_thought(request: ThoughtEnvelope, prompts: ThoughtPrompts, settings: RenderSettings,
                   correction: str = "") -> RenderedPrompt:
    trigger = request.trigger
    operation = validate_operation(request.operation.name if request.operation is not None else trigger.operation or "none")
    system = prompts.system_prompt.format(companion_name=request.request.companion_name,
        operation_name=operation.name, operation_group=operation.group, operation_mode=operation.mode,
        operation_focus=operation.temporal_focus, operation_description=operation.description)
    required = private_frame(request.request, settings) + "\nTrigger reason: " + trigger.reason
    required += "\nAvailable next operations:\n" + "\n".join(item.name for item in request.request.operations)
    blocks = list(private_source_blocks(request.request, required_ids=frozenset(trigger.candidate_ids)))
    if request.request.inspection is not None:
        blocks.append(PrivateEvidenceBlock("Implementation inspection", render_inspection(request.request.inspection), 12))
    return select_private_evidence(PrivatePromptInput("private thought", system, required, tuple(blocks), correction), settings)


def render_graph_thought(request: GraphThoughtRequest, settings: RenderSettings,
                         correction: str = "") -> RenderedPrompt:
    from workflows.inner_thought.graph_execution import graph_thought_instruction
    system = graph_thought_instruction(request)
    state = request.state
    origin = request.origin
    required = (private_frame(request.request, settings) + f"\n\nQuestion: {origin.question}\nOrigin: {origin.text}\n"
        f"Episode {state.episode_id}; sequence {state.sequence}; status {state.status}; stalled steps {state.stalled_steps}; "
        f"pending generated nodes {state.pending_generation_ids}; frontier {state.frontier_ids}.\n"
        f"Observer {request.grant.observer_entity_id}; reality {request.grant.scope.reality_id}; frame {request.grant.scope.frame}.\n"
        "Output schema:\n" + json.dumps(InquiryStep.model_json_schema()))
    pinned = set(origin.evidence_ids)
    blocks = list(private_source_blocks(request.request, required_ids=frozenset(pinned)))
    required_nodes = set(state.frontier_ids) | set(state.pending_generation_ids)
    if state.node_ids:
        required_nodes.add(state.node_ids[-1])
    for node in reversed(request.nodes):
        blocks.append(PrivateEvidenceBlock(f"Accepted graph node {node.record_id}",
            f"Operation {node.operation}; reality {node.reality}; parents {node.parent_record_ids}; "
            f"sources {node.source_event_ids}\n{node.text}", 20, (node.record_id,), node.record_id in required_nodes))
    for node in reversed(request.earlier_artifacts):
        blocks.append(PrivateEvidenceBlock(f"Earlier private artifact {node.record_id}; not corroboration",
            f"Operation {node.operation}; reality {node.reality}; sources {node.source_event_ids}\n{node.text}",
            3, (node.record_id,)))
    if request.recall is not None:
        for match in request.recall.matches:
            blocks.append(PrivateEvidenceBlock(f"Recalled evidence {match.knoxel_id}", match.text,
                10 + match.score, (match.knoxel_id,)))
    if request.reflection_evidence is not None:
        reflection = request.reflection_evidence
        blocks.append(PrivateEvidenceBlock("Selected reflection evidence", reflection.summary, 9))
        # Reflection records arrive in ascending ID order. Keep the current
        # action and recent dialogue ahead of older supporting history when
        # only part of the reflection fits. Never infer authority from a title.
        originals = set(request.original_source_ids)
        for source in reversed(reflection.sources):
            title = ("Reflection record" if source.record_id in originals
                     else "Supporting record (evidence_ids only, never inspected_source_ids)")
            blocks.append(PrivateEvidenceBlock(title, source.text, 9, (source.record_id,),
                                               source.record_id in pinned))
    if request.inspection_evidence is not None:
        blocks.append(PrivateEvidenceBlock("Implementation inspection", request.inspection_evidence, 9))
    citations = InquiryCitations(granted=frozenset(source.record_id for source in request.grant.sources),
        original=frozenset(request.original_source_ids), nodes=frozenset(state.node_ids))
    return select_private_evidence(PrivatePromptInput("private inquiry operation", system, required,
        tuple(blocks), correction, frame_id=request.request.main_frame.frame_id, inquiry=citations), settings)


from workflows.inner_thought.graph_execution import GraphThoughtRequest, validate_graph_step
from workflows.inner_thought.schemas import InquiryStep, InquiryReport, ThoughtReport


class CompactInquiry(BaseModel):
    """Only free text may change. The validated operation still owns the entire graph decision."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    thought: str = Field(min_length=1)
    alternatives: tuple[Annotated[str, Field(min_length=1)], ...] = Field(max_length=3)

    @model_validator(mode="after")
    def check_alignment(self, info: ValidationInfo) -> Self:
        draft = info.context
        if isinstance(draft, InquiryStep) and len(draft.alternatives) != len(self.alternatives):
            raise ValueError(f"Return exactly {len(draft.alternatives)} alternatives in their original order.")
        return self


class InquiryPasses(PassOutputs):
    compact: CompactInquiry


@dataclass(frozen=True, slots=True)
class GraphRenderInput:
    request: GraphThoughtRequest
    correction: str = ""


class ThoughtStageRequest(RootModel[Annotated[GraphThoughtRequest | ThoughtEnvelope, Field(discriminator="stage_kind")]]):
    pass


def inquiry_correction(kernel_data: Path, repairs: CorrectionHistory, raw: str, problem: ValueError) -> str:
    diagnostic = format_error(problem)
    correction = repairs.record_rejection("private inquiry", diagnostic)
    receipt = kernel_data / f"inquiry-rejected-{repairs.rejected_answers:03}.txt"
    receipt.write_text(raw + "\n" + str(problem), encoding="utf-8")
    if repairs.rejected_answers >= 2:
        raise InquiryCorrectionRejected(f"Private inquiry correction rejected. See {receipt}.", correction) from problem
    return correction


def run(context: RoleContext) -> PrivateRoleResult:
    assert context.runtime is not None
    request = read_request(context.runtime.environment, ThoughtStageRequest).root
    session = role_model(context.runtime)
    runtime = CompilerRuntime(session, session.model.owner.database or context.kernel_data / "private.sqlite")
    limits = session.render_settings()
    settings = limits.model_copy(update={"correction_tokens": limits.correction_tokens + 2048})  # pm-lint: allow PM005 -- reserve for second pass
    correction = ""
    attempt = 0
    if isinstance(request, GraphThoughtRequest):
        parsed_graph = request
        correction = parsed_graph.previous_rejection
        repairs = CorrectionHistory()
        while True:
            rendered = render_graph_thought(parsed_graph, settings, correction)
            generation = GenerationSettings(temperature=Sampler.TempReasoning, fresh_sample=bool(correction))
            raw = session.complete(rendered.turns, settings=generation)
            try:
                graph_result = validate_graph_step(parsed_graph, parse_response(raw, InquiryStep),
                                                   displayed=frozenset(rendered.visible_source_ids))
            except (ModelProposalError, ValidationError, JsonOutputError) as error:
                correction = inquiry_correction(context.kernel_data, repairs, raw, error)
                continue
            break
        accepted = RenderedInput(invocation_id=context.run_id, phase="private_inquiry",
            scope=parsed_graph.state.episode_id, state_revision=parsed_graph.state.sequence,
            turns=(*rendered.turns, Turn(Role.Assistant, raw)))
        recipe = ResolvedSpec.load(WORKFLOW_DIR / "inquiry_passes.yaml")
        answers = runtime.complete_rendered(accepted, recipe, InquiryPasses, graph_result,
            GenerationSettings(temperature=0.2, enable_thinking=False, max_tokens=1024),
            ghost_id=str(parsed_graph.grant.observer_entity_id))
        alternatives = tuple(
            branch.model_copy(update={"text": text})  # pm-lint: allow PM005 -- validated text only
            for branch, text in zip(graph_result.alternatives, answers.compact.alternatives, strict=True))
        step = graph_result.model_copy(update={  # pm-lint: allow PM005 -- preserve the accepted operation and its evidence
            "thought": answers.compact.thought, "alternatives": alternatives})
        inquiry = InquiryReport(step=step, original_text=graph_result.thought,
            original_alternatives=tuple(branch.text for branch in graph_result.alternatives))
        write_report(context.runtime.environment, inquiry)
        return {"status": "done", "summary": graph_result.reason}
    parsed = request
    prompts = load_prompts()
    while True:
        rendered = render_thought(parsed, prompts, settings, correction)
        raw = session.complete(rendered.turns, settings=GenerationSettings(temperature=Sampler.TempReasoning))
        try:
            result = parse_response(raw, ThoughtResult)
            known = {item.record_id for item in rendered.evidence if item.included}
            if set(result.evidence_ids) - known:
                raise ValueError("Thought citations must name evidence selected for this prompt.")
        except (ValidationError, JsonOutputError, ValueError) as error:
            attempt += 1
            correction = format_error(error)
            context.runtime.environment.write_text(f"scratch/thought-rejected-{attempt:03}.txt", raw + "\n" + correction)
            continue
        break
    accepted_thought = RenderedInput(invocation_id=context.run_id, phase="private_thought",
        scope=parsed.request.run_id, turns=rendered.turns)
    recipe = ResolvedSpec.load(WORKFLOW_DIR / "thought_passes.yaml")
    compact = runtime.compact(accepted_thought, recipe, raw, ghost_id=parsed.request.companion_name)
    report = ThoughtReport(thought=result.model_copy(update={"thought": compact}),  # pm-lint: allow PM005 -- only replace the thought
                           original_text=result.thought)
    write_report(context.runtime.environment, report)
    return {"status": "done", "summary": f"performed thought with reality {result.reality}"}
