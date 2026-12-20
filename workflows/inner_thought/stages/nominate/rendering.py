"""Propose private questions without allocating attention or executing thought.

See :mod:`workflows.inner_thought.host` for the private subsystem boundary.
The host supplies frozen evidence. This child generates at most three typed
proposals, including a valid empty batch. Its output grants no GWT, action,
evidence, or public-speech authority. The host retains the stage receipt.
"""
from __future__ import annotations

from pm.utils.llm_validation import format_error
from pm.llm.generation import GenerationSettings
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.turns import Role, Turn
from pm.llm.prompt_compiler import CompilerRuntime, PassOutputs, RenderedInput
from typing import Annotated, Self

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, model_validator
from pm.constants import Sampler
from pm_workflows.python_role import RoleContext

from workflows.inner_thought.operations import OPERATIONS
from workflows.inner_thought.pipeline import citable_ids
from workflows.inner_thought.schemas import PrivateRoleResult
from workflows.inner_thought.schemas import InnerRequest, NominationBatch, NominationReport
from pm.runs.role_io import load_yaml, read_request, write_report
from pm.llm.role_model import role_model
from pm.llm.structured import parse_response, JsonOutputError
from pm.context_render.prompt import RenderSettings, RenderedPrompt
from workflows.inner_thought.prompt_selection import PrivatePromptInput, private_frame, private_source_blocks, select_private_evidence

WORKFLOW_DIR = Path(__file__).resolve().parent


class CompactNominations(BaseModel):
    """Exactly one compact thought for each admitted nomination."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    nominations: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def check_alignment(self, info: ValidationInfo) -> Self:
        draft = info.context
        if isinstance(draft, NominationBatch) and len(draft.nominations) != len(self.nominations):
            raise ValueError(f"Return exactly {len(draft.nominations)} nominations in their original order.")
        return self


class NominationPasses(PassOutputs):
    compact: CompactNominations


class NominationPrompts(BaseModel):
    """Required texts of the nomination child prompt file."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    system_prompt: str
    user_template: str


def load_prompts(path: Path | None = None) -> NominationPrompts:
    """Read required prompt texts without replacing a missing configuration."""
    return load_yaml(path or WORKFLOW_DIR / "prompts.yaml", NominationPrompts)


@dataclass(frozen=True, slots=True)
class NominationRenderInput:
    request: InnerRequest
    prompts: NominationPrompts
    correction: str = ""


def render_nomination(request: InnerRequest, prompts: NominationPrompts, settings: RenderSettings,
                      correction: str = "") -> RenderedPrompt:
    operations = "\n".join(f"{operation.name}: {operation.description}" for operation in OPERATIONS.values())
    required = prompts.user_template.format(request=private_frame(request, settings), operations=operations,
        schema=json.dumps(NominationBatch.model_json_schema(), ensure_ascii=False))
    return select_private_evidence(PrivatePromptInput("private nomination",
        prompts.system_prompt.format(companion_name=request.companion_name), required,
        private_source_blocks(request), correction), settings)


def validate_nominations(request: InnerRequest, result: NominationBatch) -> NominationBatch:
    """Keep proposal citations inside supplied evidence and delivered operations."""
    known = citable_ids(request)
    for nomination in result.nominations:
        if nomination.suggested_operation not in OPERATIONS:
            raise ValueError(f"A nomination suggests an undelivered operation: {nomination.suggested_operation}")
        invalid = set(nomination.evidence_ids) - known
        if invalid:
            raise ValueError(f"A nomination cites evidence outside the frozen request: {sorted(invalid)}")
    return result


def run(context: RoleContext) -> PrivateRoleResult:
    """Generate a bounded batch; the caller separately accepts attention."""
    assert context.runtime is not None
    request = read_request(context.runtime.environment, InnerRequest)
    session = role_model(context.runtime)
    runtime = CompilerRuntime(session, session.model.owner.database or context.kernel_data / "private.sqlite")
    limits = session.render_settings()
    settings = limits.model_copy(update={"correction_tokens": limits.correction_tokens + 2048})  # pm-lint: allow PM005 -- reserve for second pass
    prompts = load_prompts()
    correction = ""
    attempt = 0
    while True:
        rendered = render_nomination(request, prompts, settings, correction)
        raw = session.complete(rendered.turns, settings=GenerationSettings(temperature=Sampler.TempInstruct,
            enable_thinking=False, fresh_sample=bool(correction)))
        try:
            result = parse_response(raw, NominationBatch)
            known = {item.record_id for item in rendered.evidence if item.included}
            if request.main_frame.frame_id is not None:
                known.add(request.main_frame.frame_id)
            validate_nominations(request, result)
            for nomination in result.nominations:
                if set(nomination.evidence_ids) - known:
                    raise ValueError("A nomination cites evidence not selected for this prompt.")
        except (ValidationError, JsonOutputError, ValueError) as error:
            attempt += 1
            correction = format_error(error)
            context.runtime.environment.write_text(f"scratch/nomination-rejected-{attempt:03}.txt", raw + "\n" + correction)
            continue
        break
    original_texts = tuple(item.text for item in result.nominations)
    if result.nominations:
        accepted = RenderedInput(invocation_id=context.run_id, phase="private_nomination",
            scope=request.run_id, turns=(*rendered.turns, Turn(Role.Assistant, raw)))
        recipe = ResolvedSpec.load(WORKFLOW_DIR / "nomination_passes.yaml")
        answers = runtime.complete_rendered(accepted, recipe, NominationPasses, result,
            GenerationSettings(temperature=0.2, enable_thinking=False, max_tokens=1024),
            ghost_id=request.companion_name)
        nominations = tuple(
            proposal.model_copy(update={"text": text})  # pm-lint: allow PM005 -- preserve admission criteria
            for proposal, text in zip(result.nominations, answers.compact.nominations, strict=True))
        result = NominationBatch(nominations=nominations, reason=result.reason)
    write_report(context.runtime.environment, NominationReport(batch=result, original_texts=original_texts))
    return {"status": "done", "summary": f"proposed {len(result.nominations)} private questions: {result.reason}"}
