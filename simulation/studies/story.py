"""Replay Story kernel packets for the ghost optimizer without publishing speech.

The kernel's story-request.json carries the private scene and speaker identities.
A stored provider prompt alone cannot recover that input. Use a matching ghost
and preserve the original conversation folders under optimization-inputs/dialogue_story.
"""
from __future__ import annotations

import asyncio
from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from pm.llm.activation import ModelActivation
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import resolve_connection
from pm.llm.prompt_log import invocation_scope
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.memory.store import MemoryStore
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Feature
from pm.runs.role_runtime import PMWorkflowRuntime
from pm.runs.workflow_runner import WorkflowRequest, WorkflowRunner, WorkflowStatus
from pm.utils.yaml_util import safe_dump, safe_load
from simulation.dialogue_replay import check_captured_input, reviewer_history
from simulation.experience_scoring import ExperienceProfile
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.dialogue_story.schemas import StoryPrompts, StoryReplayRequest, StoryReport, StoryRequest
from workflows.dialogue_story.standalone import MANIFEST, WORKFLOW_DIR, make_environment
from workflows.dialogue_story.steps import load_prompts, review_context
from workflows.public_speech.public_context import PromptNames, ability_lines, task_lines, time_lines


DIRECTION = """Answer the newest point in the conversation, including any correction.
Let a familiar joke return only if it does something new. Leave room for a reply.
Earlier speech establishes who said what. For a claim about work, check dated
observations. A later setback can follow an earlier success. If the record
leaves the outcome open, let {companion_name} say what they actually know.
"""


def capture_time(path: Path) -> int:
    """Sort captures by their original file timestamp."""
    return path.stat().st_mtime_ns


class StoryStudy:
    """Compare spoken lines accepted by the same Story generation and review path."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Keep the conversation between a pair in this ghost on one side of the split."""
        cases: list[StudyCase] = []
        seen: set[str] = set()
        kernel = source.database.parent / "runtime" / "kernel"
        paths = list(kernel.glob("*/story-request.json"))
        paths.extend(source.packets.rglob("*.json"))
        for path in sorted(paths, key=capture_time, reverse=True):  # pm-lint: allow PM003 -- standard file timestamp sort key
            raw = path.read_bytes()
            request = StoryRequest.model_validate_json(raw)
            digest = sha256(raw).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            group = f"{request.companion_name}/{request.partner_name}"
            cases.append(StudyCase(key=digest, group=group, packet=path))
        return cases  # pm-lint: allow PM003 -- typed dialogue cases

    def recipes(self) -> list[Recipe]:
        """Change only the last private direction, preserving the transcript and sampler."""
        baseline = (WORKFLOW_DIR / "prompts.yaml").read_text(encoding="utf-8")
        variant = load_prompts()
        variant["continue_directive"] = DIRECTION + variant["continue_directive"]
        wire = TypeAdapter(StoryPrompts).dump_python(variant, mode="json", exclude_unset=True)
        candidate = safe_dump(wire, sort_keys=False, allow_unicode=True)
        return [Recipe("Baseline", baseline, "continue_directive"), Recipe("Fresh response with dated facts", candidate)]

    def instruction(self, baseline: Recipe) -> str:
        prompts = TypeAdapter(StoryPrompts).validate_python(safe_load(baseline.yaml_text))
        return prompts["continue_directive"]

    def revise(self, title: str, baseline: Recipe, text: str) -> Recipe:
        """Keep the original private directive and speaker protocol as fixed final instructions."""
        prompts = TypeAdapter(StoryPrompts).validate_python(safe_load(baseline.yaml_text))
        if text == prompts["continue_directive"]:
            return baseline
        # Model prose is literal. Only the source directive owns format placeholders.
        literal = text.replace("{", "{{").replace("}", "}}")
        prompts["continue_directive"] = literal + "\n" + prompts["continue_directive"]
        wire = TypeAdapter(StoryPrompts).dump_python(prompts, mode="json", exclude_unset=True)
        return Recipe(title, safe_dump(wire, sort_keys=False, allow_unicode=True), baseline.editable)

    def replay(self, trial: Trial, *, study_seed: int | None = None) -> Product:
        """Run the kernel with the study cancellation signal and charge every physical POST."""
        path = trial.case.packet
        if path is None:
            raise ValueError("Story replay requires a captured StoryRequest.")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != trial.case.key:
            raise ValueError(f"Story packet changed after selection: {path}")
        request = StoryRequest.model_validate_json(raw)
        ghost = MemoryStore.from_checkpoint(trial.source.database)
        if request.companion_name != ghost.get_companion_name():
            raise ValueError(f"Story companion differs from the ghost for {path}")
        # plan_story_request records a standalone situation as a noncausal
        # scenario input. Never pass it off as an actual delivered utterance.
        incoming = ghost.get_knoxel_by_id(request.current_message_id) if request.current_message_id is not None else None
        if incoming is None and request.current_message_id is not None:
            archive = MemoryStore.from_checkpoint(trial.source.database, raw=True)
            incoming = archive.get_knoxel_by_id(request.current_message_id)
        if (isinstance(incoming, Feature) and not incoming.causal
                and incoming.provenance is not None and incoming.provenance.source_kind == SourceKind.User
                and incoming.provenance.source_ref is not None
                and incoming.provenance.source_ref.startswith("story-situation:")):
            if (incoming.feature_type != FeatureType.Dialogue or incoming.interlocus != InterlocusType.Public
                    or incoming.override_source != request.current_message_speaker
                    or incoming.content != request.current_user_message):
                raise ValueError(f"Standalone Story situation differs from the ghost for {path}")
        else:
            check_captured_input(ghost, request)
        # Match dialogue_replay's public-turn review. Lifetime memories are not world receipts.
        context = request.public_context or review_context(request)
        evidence = [
            f"Character: {request.companion_name}\n{request.character_card_story}",
            reviewer_history(request),
            f"Latest speech from {request.current_message_speaker or request.partner_name}: {request.current_user_message}",
            f"Private direction: {request.selected_action}",
        ]
        names = PromptNames(request.companion_name, request.partner_name)
        evidence.extend(time_lines(request.now, request.prior_dialogue, load_prompts(), names))
        evidence.extend(context.capabilities.minecraft.progress_lines())
        evidence.extend(ability_lines(context))
        evidence.extend(task_lines(context))
        profile = ExperienceProfile.load(WORKFLOW_DIR / "optimization.yaml")
        rubric = "\n".join(f"{aspect.id}: {aspect.rubric}" for aspect in profile.aspects)
        prompts = TypeAdapter(StoryPrompts).validate_python(safe_load(trial.recipe.yaml_text))
        payload = StoryReplayRequest(request=request, prompts=prompts, study_seed=study_seed)
        job = WorkflowRequest("replay", payload.model_dump(mode="json"))  # pm-lint: allow PM007 -- kernel inbox
        stage = LazyStageModel(resolve_connection(trial.config), ModelActivation(trial.output / "replay.db"))
        stage.ensure_client(cancel=trial.stop).client.study_budget = trial.budget
        runtime = PMWorkflowRuntime(
            environment=make_environment(ghost), stop_event=trial.stop, tools={},  # pm-lint: allow PM005 -- empty kernel tool bindings
            model_session=ModelSession(stage, trial.stop), propagate_python_errors=True,
        )
        runner = WorkflowRunner(MANIFEST, trial.output, namespace="dialogue_story")
        with invocation_scope("dialogue_story.optimizer.generation", trial.case.key):
            try:
                result = runner.invoke(job, runtime)
            except AnswerAttemptsExhausted as error:
                return Product(evidence="\n".join(evidence), outcome="No accepted speech.", rubric=rubric,
                               valid=False, failure=str(error))
        if result.status == WorkflowStatus.Cancelled:
            raise asyncio.CancelledError
        if result.status != WorkflowStatus.Completed:
            raise RuntimeError(f"Story kernel failed for {path}: {result.kernel_summary}")
        report = StoryReport.model_validate(result.report)
        (trial.output / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- full Story attempts
        return Product(evidence="\n".join(evidence), rubric=rubric, valid=report.accepted,
                       outcome=report.candidate if report.accepted else "No accepted speech.",
                       failure="" if report.accepted else report.review_reason)
