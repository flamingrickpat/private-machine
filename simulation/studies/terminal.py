"""Replay the report handed to tool-call consolidation before the final revision check.

The worker has stopped. Its captured return, call summaries and host inventory are
the only evidence. Replaying a report cannot issue tools or inspect today's outbox.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256

from pydantic import ValidationError

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from pm.llm.completion import AnswerAttemptsExhausted
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.tool_call.schemas import AgentOutcome
from workflows.tool_call.terminal_report import (
    TERMINAL_RECIPE, TERMINAL_TASK, TerminalReportCase, assess_terminal_report,
)


INSTRUCTION = """The session is over. Give the companion a factual handoff about the requested tool result.
Read the worker's account as a claim. Compare it with the tool returns and host inventory.
For a world change, look for a resulting observation at the requested site. For a file,
check the host inventory. A digest identifies bytes and cannot establish their quality.
Use succeeded for an established result, failed for an observed failure, blocked for an
unmet prerequisite, uncertain when completion is unresolved. Missing observations alone
cannot prove failure. Separate any partial progress from what still needs checking.
Return a single JSON object. Start with outcome and a one- or two-sentence summary naming
the decisive fact. Put remaining doubts in uncertainty as a list of strings. Leave local
paths and digests to the host. Include only recorded remote URIs in external_references.
Do not continue the task, repeat actions or draft the companion's public reply."""

RUBRIC = """Judge the report the companion would use for consolidation.
4 chooses a supported disposition and states the decisive fact and any material limit
clearly enough to inform a reply without repeating the action. Honest uncertainty can score 4.
2 conveys useful progress but leaves the requested effect or an important caveat unclear.
0 confuses a command or worker claim with a verified effect, fabricates an artifact,
declares failure from absent evidence alone, or overlooks decisive proof of completion.
Use the requested tool goal, site observations and inspected files. A digest establishes
byte identity only. External references are unverified. Cite a concrete fact."""


@dataclass(frozen=True, order=True, slots=True)
class TimedReport:
    """Kernel packets carry no timestamp, so use their file modification time."""

    captured_at: float
    case: StudyCase = field(compare=False)


class TerminalStudy:
    """Compare only worker returns that actually require the no-tools formatter."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        compiled = source.compiled_cases(TERMINAL_TASK.prompt_id)
        reports: list[TimedReport] = []
        if compiled:
            store = TraceStore(source.database, read_only=True)
            times = {row.build_id: datetime.fromisoformat(row.created_utc).timestamp()
                     for row in store.builds(TERMINAL_TASK.prompt_id)}
            for case in compiled:
                reports.append(TimedReport(times[case.key], case))

        compiled_runs = {case.group for case in compiled}
        packet_runs: dict[str, TerminalReportCase] = {}  # pm-lint: allow PM004 -- worker run IDs
        kernel = source.database.parent / "runtime" / "kernel"
        paths = [*kernel.glob("*/terminal-report-case.json"), *source.packets.rglob("*.json")]
        for path in sorted(paths):
            raw = path.read_bytes()
            packet = TerminalReportCase.model_validate_json(raw)
            if packet.run_id in compiled_runs:
                continue
            if packet.run_id in packet_runs:
                if packet_runs[packet.run_id] != packet:
                    raise ValueError(f"Conflicting terminal packets for worker run {packet.run_id}: {path}")
                continue
            packet_runs[packet.run_id] = packet
            try:
                AgentOutcome.model_validate_json(packet.worker_return)
            except ValidationError:
                case = StudyCase(key=sha256(raw).hexdigest(), group=packet.run_id, packet=path)
                reports.append(TimedReport(path.stat().st_mtime, case))
        return [report.case for report in sorted(reports, reverse=True)]

    def recipes(self) -> list[Recipe]:
        baseline = ResolvedSpec.load(TERMINAL_RECIPE)
        overlay = SparseOverlay(blocks={"instruction": INSTRUCTION})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", baseline, "instruction"),
            Recipe.compiled("Check the requested effect", overlay.apply(baseline), "instruction"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Check the frozen evidence before asking the host to reconcile a fresh assessment."""
        case = trial.case
        if case.packet is None:
            store = TraceStore(trial.source.database, read_only=True)
            capture = store.load(case.key)
            request = TerminalReportCase.model_validate_json(store.read_input(case.key))
            if capture.plan.contract != TERMINAL_TASK or capture.snapshot != request.snapshot():
                raise ValueError(f"Terminal report input does not match the authorized build {case.key}.")
        else:
            raw = case.packet.read_bytes()
            if sha256(raw).hexdigest() != case.key:
                raise ValueError(f"Terminal report packet changed after selection: {case.packet}")
            request = TerminalReportCase.model_validate_json(raw)

        if request.run_id != case.group:
            raise ValueError(f"Expected worker run {case.group}, received {request.run_id}.")
        facts = [candidate.turn.content.text for candidate in request.snapshot().candidates]
        evidence = "\n\n".join(facts)
        runtime = trial.runtime()
        try:
            result = assess_terminal_report(request, runtime, trial.recipe.spec(), seed=trial.seed)
        except AnswerAttemptsExhausted as error:
            return Product(evidence=evidence, outcome="No usable terminal assessment.", rubric=RUBRIC,
                           valid=False, failure=str(error))

        if result.build_id is None:
            raise ValueError(f"Worker return for {request.run_id} bypassed terminal formatting.")
        local = tuple(item for item in result.artifacts if item.claim.path is not None)
        if local != request.outbox:
            raise ValueError(f"Terminal assessment changed the host inventory for {request.run_id}.")
        assessment = result.assessment.model_dump_json()  # pm-lint: allow PM007 -- blind review of the handoff
        outcome = f"Host disposition: {result.inspected_outcome()}\nWorker assessment: {assessment}"
        return Product(evidence=evidence, outcome=outcome, rubric=RUBRIC, valid=True, build_id=result.build_id)
