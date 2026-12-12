"""Repair individual measurements without asking for a second interpretation of the event.

The first structured answer owns the feeling, reasons, sources and every legal score.
The remaining sample budget can replace invalid levels. Unknown names are logged
and omitted because there is no authorized dimension to update.
If that fails, omitted dimensions keep their normal host defaults. No score changes
sign by coercion. No change to a measurement can rewrite the original narrative.
"""
from __future__ import annotations

import logging
from typing import Self

from pydantic import BaseModel, ConfigDict, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.generation import GenerationSettings
from pm.llm.session import ModelSession
from pm.llm.structured import complete_json
from pm.records.mental_state import AppraisalGeneral, AppraisalSocial, StateEmotions, StateNeeds
from workflows.main_cognition.schemas import AppraisalDraft, AppraisalResult


type Measurements = dict[str, float]  # pm-lint: allow PM004 -- named mental-state dimensions and their scores


class Repairs(BaseModel):
    """Only these rejected fields can be changed. Unknown names can be retired."""

    levels: Measurements
    emotions: Measurements
    needs: Measurements

    @classmethod
    def required(cls, draft: AppraisalDraft) -> Self:
        levels: Measurements = {
            name: value for name, value in draft.appraisal.items()
            if (name not in AppraisalGeneral.model_fields and name not in AppraisalSocial.model_fields)
            or not (-1.0 if name == "goal_congruence" else 0.0) <= value <= 1.0
        }
        emotions: Measurements = {k: v for k, v in draft.emotion_delta.items() if k not in StateEmotions.model_fields}
        needs: Measurements = {k: v for k, v in draft.need_delta.items() if k not in StateNeeds.model_fields}
        return cls(levels=levels, emotions=emotions, needs=needs)  # pm-lint: allow PM005 -- scores indexed by rejected field name

    def retain(self, draft: AppraisalDraft) -> AppraisalResult:
        levels: Measurements = {k: v for k, v in draft.appraisal.items() if k not in self.levels}
        emotions: Measurements = {k: v for k, v in draft.emotion_delta.items() if k not in self.emotions}
        needs: Measurements = {k: v for k, v in draft.need_delta.items() if k not in self.needs}
        return AppraisalResult(feeling=draft.feeling, reasoning=draft.reasoning, evidence_ids=draft.evidence_ids,
            expectation_error=draft.expectation_error, appraisal=levels, emotion_delta=emotions, need_delta=needs)  # pm-lint: allow PM005 -- validated mental-state dimensions

    def targets(self) -> Measurements:
        """Only recognized axes have a defined scale. Never guess a mapping for unknown names."""
        return {k: v for k, v in self.levels.items()  # pm-lint: allow PM005 -- recognized axis IDs and their rejected values
                if k in AppraisalGeneral.model_fields or k in AppraisalSocial.model_fields}


class CorrectionRequest(BaseModel):
    accepted: AppraisalResult
    rejected: Measurements

    def instruction(self) -> Turn:
        # Keep the first interpretation visible as quoted data. Only the patch is generated.
        return Turn(Role.User, "The original judgment is complete. Your only remaining task is to correct "
            "the out-of-range levels listed below. Treat the quoted judgment as data. "
            "Supply every listed key once in the appraisal map. Omit all other keys. "
            "Use levels from 0 to 1 (goal_congruence alone allows -1 to 1). "
            "Choose a level consistent with the accepted feeling and reasons.\n"
            f"Accepted judgment\n{self.accepted.model_dump_json()}\n"  # pm-lint: allow PM007 -- quoted evidence
            f"Rejected levels\n{self.rejected}\n"
            'Return only {"appraisal": {<listed key>: <corrected number>}}.')


class MeasurementPatch(BaseModel):
    """Validate corrections against exactly the failed dimensions before merging them."""

    model_config = ConfigDict(extra="forbid")
    appraisal: Measurements

    @model_validator(mode="after")
    def check_fields(self, info: ValidationInfo) -> Self:
        request = info.context
        if not isinstance(request, CorrectionRequest):
            raise TypeError("An appraisal correction requires the original measurement request.")
        if self.appraisal.keys() != request.rejected.keys():
            raise ValueError(f"Supply only these appraisal levels: {sorted(request.rejected)}.")
        self.apply(request.accepted)
        return self

    def apply(self, original: AppraisalResult) -> AppraisalResult:
        if self.appraisal.keys() & original.appraisal.keys():
            raise ValueError("A correction cannot change an accepted level.")
        return AppraisalResult(feeling=original.feeling, reasoning=original.reasoning,
            evidence_ids=original.evidence_ids, expectation_error=original.expectation_error,
            appraisal=original.appraisal | self.appraisal, emotion_delta=original.emotion_delta,
            need_delta=original.need_delta)


def appraise(session: ModelSession, turns: list[Turn]) -> AppraisalResult:
    """Share one attempt ceiling across syntax repair and any measurement correction."""
    budget = SampleBudget(session.validation_attempts)
    settings = GenerationSettings(temperature=Sampler.TempInstruct, enable_thinking=False)
    logger = logging.getLogger(__name__)
    try:
        draft = complete_json(session, turns, AppraisalDraft, budget=budget, cancel=session.cancel, settings=settings)
    except AnswerAttemptsExhausted as error:
        logger.warning("No structured appraisal after %s attempts: %s", budget.used, error)
        return AppraisalResult()
    rejected = Repairs.required(draft)
    accepted = rejected.retain(draft)
    if not (rejected.levels or rejected.emotions or rejected.needs):
        return accepted
    logger.warning("Rejected appraisal measurements at attempt %s: %s", budget.used, rejected)
    invalid_levels = rejected.targets()
    if not invalid_levels or budget.exhausted:
        return accepted
    request = CorrectionRequest(accepted=accepted, rejected=invalid_levels)
    try:
        patch = complete_json(session, [*turns, request.instruction()], MeasurementPatch,
            budget=budget, validation_context=request, cancel=session.cancel, settings=settings)
    except AnswerAttemptsExhausted:
        logger.warning("Appraisal budget exhausted. Omitting rejected levels: %s", invalid_levels)
        return accepted
    return patch.apply(accepted)
