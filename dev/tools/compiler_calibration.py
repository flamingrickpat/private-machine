"""Fit an oracle's admission threshold from reviewed examples and score independent sessions.

The retained artifact records every label, raw score, recipe and split. Applying its threshold
creates a normal unelected spec. A classification calibration score alone cannot promote it.
"""
from __future__ import annotations

from contextlib import closing
from statistics import mean
from typing import Literal, Self

from pydantic import Field, model_validator

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_deployment import FrozenRecord, fingerprint
from pm.context_render.compiler_trace import TraceStore


class AdmissionLabel(FrozenRecord):
    build_id: str = Field(min_length=1)
    key: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    split: Literal["train", "validation"]
    useful: bool
    reviewed_by: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    origin: Literal["operator", "teacher_reviewed"] = "operator"
    inclusion_attempt: str | None = None
    exclusion_attempt: str | None = None


class CalibrationCases(FrozenRecord):
    recipe_hash: str = Field(min_length=1)
    labels: tuple[AdmissionLabel, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if len({(label.build_id, label.key) for label in self.labels}) != len(self.labels):
            raise ValueError("A candidate has more than one reviewed label in this calibration.")
        train = {label.session_id for label in self.labels if label.split == "train"}
        validation = {label.session_id for label in self.labels if label.split == "validation"}
        if not train or not validation or train.intersection(validation):
            raise ValueError("Calibration requires disjoint train and validation sessions.")
        for label in self.labels:
            if label.origin == "teacher_reviewed" and (
                    not label.inclusion_attempt or not label.exclusion_attempt or label.inclusion_attempt == label.exclusion_attempt):
                raise ValueError(f"Teacher proposal for {label.key} requires paired downstream inclusion/exclusion evidence.")
        return self


class ReviewedScore(FrozenRecord):
    label: AdmissionLabel
    raw_score: float


class CalibrationArtifact(FrozenRecord):
    version: Literal[1] = 1
    model_profile: str
    recipe_hash: str
    label_semantics: Literal["useful to this decision"] = "useful to this decision"
    reviewed: tuple[ReviewedScore, ...]
    threshold: float
    training_balanced_accuracy: float
    held_out_balanced_accuracy: float


def balanced_accuracy(examples: list[ReviewedScore], threshold: float) -> float:
    useful = [example.raw_score >= threshold for example in examples if example.label.useful]
    other = [example.raw_score < threshold for example in examples if not example.label.useful]
    if not useful or not other:
        raise ValueError("Balanced admission accuracy requires both useful and unhelpful reviewed candidates in each split.")
    return (mean(useful) + mean(other)) / 2


def fit_calibration(store: TraceStore, cases: CalibrationCases) -> CalibrationArtifact:
    import math
    reviewed: list[ReviewedScore] = []
    profiles: set[str] = set()
    for label in cases.labels:
        saved = store.load(label.build_id)
        profiles.add(saved.plan.binding.model_profile)
        optional = [item for item in saved.snapshot.candidates if item.key == label.key and not item.required]
        if len(optional) != 1:
            raise ValueError(f"Calibration requires an authorized optional item for {label.key}.")
        values = [value for artifact in saved.prepared.oracle_artifacts if artifact.recipe_hash == cases.recipe_hash
                  for value in artifact.values if value.key == label.key]
        if len(values) != 1 or values[0].status != "scored" or values[0].score is None:
            raise ValueError(f"Missing recorded oracle score for {label.key} under recipe {cases.recipe_hash}.")
        if label.origin == "teacher_reviewed":
            for attempt_id, included in ((label.inclusion_attempt, True), (label.exclusion_attempt, False)):
                with closing(store.connect()) as db:
                    row = db.execute("SELECT build_id FROM compiler_attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
                if row is None:
                    raise ValueError(f"Unknown downstream attempt {attempt_id}")
                downstream = store.load(row[0])
                attempts = store.attempts(row[0])
                if not any(attempt.attempt_id == attempt_id and attempt.status == "accepted" for attempt in attempts):
                    raise ValueError(f"Attempt {attempt_id} did not yield an accepted downstream decision.")
                if downstream.snapshot != saved.snapshot or (label.key in downstream.built.presentation.displayed_keys) != included:
                    raise ValueError(f"Attempt {attempt_id} differs from its declared exposure or frozen evidence.")
        reviewed.append(ReviewedScore(label=label, raw_score=values[0].score))
    if len(profiles) != 1:
        raise ValueError("Oracle calibration cannot combine incompatible target profiles.")
    training = [item for item in reviewed if item.label.split == "train"]
    validation = [item for item in reviewed if item.label.split == "validation"]
    scores = sorted({item.raw_score for item in training})
    candidates = [*scores, math.nextafter(scores[-1], math.inf)]
    best = max((balanced_accuracy(training, value), value) for value in candidates)
    return CalibrationArtifact(model_profile=profiles.pop(), recipe_hash=cases.recipe_hash, reviewed=tuple(reviewed),
        threshold=best[1], training_balanced_accuracy=best[0], held_out_balanced_accuracy=balanced_accuracy(validation, best[1]))


def calibrated_spec(base: ResolvedSpec, artifact: CalibrationArtifact) -> ResolvedSpec:
    matches = [oracle for oracle in base.oracles if oracle.recipe_hash() == artifact.recipe_hash]
    if len(matches) != 1:
        raise ValueError("Configured plan must contain exactly one oracle with this preparation recipe.")
    revised = matches[0].model_copy(update={"admission_threshold": artifact.threshold,  # pm-lint: allow PM005 -- frozen calibrated selection
                                             "calibration_revision": fingerprint(artifact)})
    oracles = tuple(revised if item == matches[0] else item for item in base.oracles)
    return base.model_copy(update={"oracles": oracles})  # pm-lint: allow PM005 -- typed immutable oracle policy
