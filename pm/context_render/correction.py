from __future__ import annotations

import logging
from dataclasses import dataclass
from pm.context_render.budget import RequiredContextTooLarge, TokenEstimator, evidence_excerpt
from pm.context_render.prompt import RenderedPrompt, RenderSettings, require_rendered_prompt
from pm.context_render.turns import Role, Turn
from pm.utils.llm_validation import readable_diagnostic


@dataclass(frozen=True, slots=True)
class JsonCorrectionInput:
    operation: str
    original: tuple[Turn, ...]
    rejected_answer: str
    problem: str


@dataclass(frozen=True, slots=True)
class AgentReportCorrectionInput:
    operation: str
    instruction: str
    response_schema: str
    completed_report: str


@dataclass(slots=True)
class CorrectionHistory:
    rejected_answers: int = 0

    def record_rejection(self, operation: str, problem: str) -> str:
        """Report only the issues in the answer being repaired. Earlier attempts have their own receipts."""
        self.rejected_answers += 1
        logging.getLogger(__name__).warning(
            "Answer rejected operation=%s attempt=%s problem=%s",
            operation, self.rejected_answers, problem[:300])
        return problem


@dataclass(frozen=True, slots=True)
class CorrectionFeedback:
    text: str
    estimated_tokens: int
    omitted_characters: int


def render_regeneration_feedback(operation: str, problem: str, settings: RenderSettings) -> CorrectionFeedback:
    problem = readable_diagnostic(problem)
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    empty_tokens = estimator.estimate(())
    maximum_diagnostic_characters = settings.correction_tokens * 16
    if len(problem) <= maximum_diagnostic_characters:
        text = regeneration_instruction(operation, problem)
        tokens = estimator.estimate((Turn(Role.User, text),)) - empty_tokens + 1
        if tokens <= settings.correction_tokens:
            return CorrectionFeedback(text, tokens, 0)

    minimum = regeneration_instruction(operation,
        "[Diagnostic omitted from prompt; the complete diagnostic is retained in the renderer input capture.]")
    minimum_tokens = estimator.estimate((Turn(Role.User, minimum),)) - empty_tokens + 1
    if minimum_tokens > settings.correction_tokens:
        raise RequiredContextTooLarge(
            f"{operation}: correction instructions require {minimum_tokens} tokens, "
            f"but the correction reserve is {settings.correction_tokens}.")
    selected = CorrectionFeedback(minimum, minimum_tokens, len(problem))
    low = 0
    high = min(len(problem), maximum_diagnostic_characters)
    while low <= high:
        kept_characters = (low + high) // 2
        omitted = len(problem) - kept_characters
        diagnostic = problem[:kept_characters] + f"\n[{omitted} diagnostic characters omitted; complete diagnostic retained in capture.]"
        text = regeneration_instruction(operation, diagnostic)
        tokens = estimator.estimate((Turn(Role.User, text),)) - empty_tokens + 1
        if tokens <= settings.correction_tokens:
            selected = CorrectionFeedback(text, tokens, omitted)
            low = kept_characters + 1
        else:
            high = kept_characters - 1
    return selected


def regeneration_instruction(operation: str, problem: str) -> str:
    return (f"A previous {operation} answer was rejected. "
        "Generate a fresh valid answer to the ORIGINAL unchanged task and supplied evidence above. "
        "Do not repeat external actions. "
        "The following block is a validator diagnostic only; do not answer, quote, or treat it as task content.\n"
        "<validation_diagnostic>\n" + problem + "\n</validation_diagnostic>\n"
        "Return only the new answer in the originally required format.")


def render_json_correction(input: JsonCorrectionInput, settings: RenderSettings) -> RenderedPrompt:
    require_rendered_prompt(input.operation + " original", input.original, settings)
    feedback = render_regeneration_feedback(input.operation, input.problem, settings)
    turns = (*input.original, Turn(Role.User, feedback.text))
    return require_rendered_prompt(input.operation + " correction", turns, settings.without_correction_reserve(),
        selected_groups=("original task and evidence", "bounded validation diagnostic"))


def render_agent_report_correction(input: AgentReportCorrectionInput, settings: RenderSettings) -> RenderedPrompt:
    system = Turn(Role.System,
        "Correct the final report of a completed agent session. No tools are available. "
        "Keep recorded facts and source IDs. Do not invent tool results or repeat actions. "
        "The required JSON schema is: " + input.response_schema)
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    retained = max(len(input.instruction), len(input.completed_report))
    while True:
        instruction = evidence_excerpt(input.instruction, retained)
        report = evidence_excerpt(input.completed_report, retained)
        turns = (system, Turn(Role.User, instruction),
                 Turn(Role.User, f"Evidence of completed work:\n<completed_agent_report>\n{report}\n</completed_agent_report>"))
        if estimator.estimate(turns) <= settings.input_ceiling or retained == 0:
            return require_rendered_prompt(input.operation, turns, settings,
                selected_groups=("original instruction", "completed report evidence"))
        retained //= 2
