"""Recover the CSM seen by structures and verify what persisted after attention.

The host persisted the exact order, text and appraisal axes of every active
variant. Its storage index has reduced-precision vectors. A replay may use
them only when the complete original post-prune CSM reproduces exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

from pm.records.situational_model import SituationalModel
from simulation.studies.contracts import Trial
from workflows.main_cognition.codelet_registry import LoadedDefinitions, add_rating, load_definitions
from workflows.main_cognition.csm_view import StoredVectors, csm_protected, enter_retrieval
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.expectations import csm_expectation_ids
from workflows.main_cognition.phases.codelets import CodeletJob, JobResult, apply_wave_boosts, integrate
from workflows.main_cognition.schemas import CodeletVariant, VariantPercept

from .cognition_state import CycleAnchor, MissingBoundary, PendingIds, SavedPercept
from .cognition_vectors import ExcerptVectors, fill_vectors


def archived_variant(rows: list[SavedPercept], pending: PendingIds) -> CodeletVariant:
    """Recover a previous conversion using only its transaction and earlier pending identities."""
    head = rows[0]
    if head.metadata.recommendation_id is not None or len(rows) < 2:
        raise MissingBoundary("Missing an original recommendation or its children.")
    cues: list[VariantPercept] = []
    for row in rows[1:]:
        meta = row.metadata
        if (
            meta.recommendation_id != head.id
            or meta.appraisal_general is None
            or meta.appraisal_social is None
            or meta.target_shard != head.metadata.target_shard
        ):
            raise MissingBoundary("Cannot recover exactly one variant for this codelet.")
        cues.append(
            VariantPercept(
                percept_type=meta.percept_type,
                text=row.content,
                salience=row.affect.incentive_salience,
                valence=row.affect.affective_valence,
                appraisal_general=meta.appraisal_general,
                appraisal_social=meta.appraisal_social,
            )
        )
    return CodeletVariant(
        recommendation=head.content,
        target_shard=head.metadata.target_shard,
        about_ids=[pending.get(key, key) for key in head.metadata.about_ids],
        percepts=cues,
    )


def verify_csm(anchor: CycleAnchor, pending: PendingIds, actual: SituationalModel) -> None:
    expected = anchor.original_csm(pending)
    if actual != expected or list(actual.items) != list(expected.items):
        raise MissingBoundary("The original CSM after integration and pruning did not reproduce.")


def report(work: CycleWork, variant: CodeletVariant | None) -> str:
    lines = [
        ("Original post-prune CSM verified. Candidate measured immediately after its codelet, "
         "before structures, workspace selection or pruning.")
    ]
    if variant is None:
        lines.append("The codelet fired quietly. It created no records and added no endorsements.")
        return "\n".join(lines)
    entries = [(cue.record_id, cue.percept_type) for cue in variant.percepts]
    entries.append((variant.recommendation_id, "Recommendation"))
    entries.extend((key, f"Endorsement of {key}") for key in variant.about_ids)
    for key, name in entries:
        item = next((row for row in work.state.csm.items.values() if row.represents({key})), None)
        if item is None:
            raise MissingBoundary(f"{name} is missing immediately after codelet integration.")
        status = "present" if key == item.record_id else f"merged into {item.record_id}"
        lines.append(f"{name} {status}, activation {item.activation:.4f}, {len(item.endorsers)} endorsers.")
    return "\n".join(lines)


@dataclass(slots=True)
class RebuiltSequence:
    """Verified provisional IDs and the optional point for replacing one conversion."""

    pending: PendingIds
    registry: LoadedDefinitions
    vectors: ExcerptVectors
    before: CycleWork | None
    target: CodeletJob | None
    target_ends_wave: bool


def replay_sequence(
    anchor: CycleAnchor,
    mechanism: str | None = None,
    original: CodeletVariant | None = None,
) -> RebuiltSequence:
    """Leave the full CSM on the isolated work object and check a pruned copy against the commit."""
    trace = anchor.trace
    if trace is None or anchor.selected_ids is None:
        raise MissingBoundary("Missing original codelet schedule or retrieval choices.")
    work = anchor.work
    if work.request.focus_proposals or work.request.active_focus is not None:
        raise MissingBoundary("A focus could have altered the committed CSM.")
    registry = load_definitions(work.request.codelet_definitions or None)
    if trace.definitions_digest != registry.digest:
        raise MissingBoundary("The codelet definitions changed since capture.")
    definitions = registry.by_name()
    registered = set(definitions)
    names = [run.codelet for run in trace.codelet_runs]
    if len(names) != len(set(names)) or (mechanism is not None and mechanism not in names):
        raise MissingBoundary("Ambiguous codelet order.")
    if {row.id for row in anchor.percepts} != set(trace.percept_ids):
        raise MissingBoundary("Missing original percept records.")
    if len({row.embedding_model for row in anchor.percepts}) > 1:
        raise MissingBoundary("The stored comparison vectors use different models.")
    vectors: ExcerptVectors = {}
    for saved in anchor.percepts:
        if saved.embedding is None:
            raise MissingBoundary("Missing a stored comparison vector.")
        if vectors.setdefault(saved.content, saved.embedding) != saved.embedding:
            raise MissingBoundary("Ambiguous stored comparison vector.")
    work.context.candidate_ids = list(anchor.selected_ids)
    enter_retrieval(work, None, csm_expectation_ids(work))
    for name, rating in trace.codelet_ratings.items():
        add_rating(work.state.codelets.runtime(name), rating)
    before: CycleWork | None = None
    target: CodeletJob | None = None
    target_ends_wave = False
    pending: PendingIds = {}
    stored = StoredVectors(work.records, vectors)  # pm-lint: allow PM005 -- CSM comparison vectors keyed by exact excerpt
    for position, run in enumerate(trace.codelet_runs, start=1):
        ends_wave = position == len(trace.codelet_runs) or trace.codelet_runs[position].wave != run.wave
        job = CodeletJob(codelet=run.codelet, mode=run.mode, wave=run.wave, score=run.score)
        records = [row for row in anchor.percepts if row.codelet_name == run.codelet]
        variant = archived_variant(records, pending) if records else None  # pm-lint: allow PM005 -- prior pending IDs for endorsements
        if job.codelet == mechanism:
            before = work.model_copy(deep=True)
            target = job
            target_ends_wave = ends_wave
            variant = original
        if run.status == "quiet" and variant is None:
            result = JobResult(quiet_variants=1)
        elif run.status == "ran" and variant is not None:
            result = JobResult(variants=[variant])
        else:
            raise MissingBoundary("An unobserved, rejected or ambiguous conversion breaks the original sequence.")
        integrate(work, stored, definitions[job.codelet], job, result, work.codelets)
        if ends_wave:
            apply_wave_boosts(work.state.codelets, work.codelets, run.wave, registered)
        if variant is not None:
            pending[records[0].id] = variant.recommendation_id
            for row, cue in zip(records[1:], variant.percepts, strict=True):
                pending[row.id] = cue.record_id
    carryover = work.state.csm.model_copy(deep=True)
    carryover.prune(csm_protected(work))
    verify_csm(anchor, pending, carryover)  # pm-lint: allow PM005 -- complete provisional ID map for parity
    return RebuiltSequence(
        pending=pending,  # pm-lint: allow PM005 -- committed-to-pending record IDs
        registry=registry,
        vectors=vectors,  # pm-lint: allow PM005 -- exact excerpts index the original comparison vectors
        before=before,
        target=target,
        target_ends_wave=target_ends_wave,
    )


def integrate_candidate(
    trial: Trial,
    anchor: CycleAnchor,
    mechanism: str,
    original: CodeletVariant | None,
    proposed: CodeletVariant | None,
) -> str:
    """Replace one conversion at its original position, before structure and attention choices."""
    sequence = replay_sequence(anchor, mechanism, original)
    before = sequence.before
    target = sequence.target
    if before is None or target is None:
        raise MissingBoundary("Missing codelet at this conversion.")
    vectors = sequence.vectors
    definitions = sequence.registry.by_name()
    if proposed is not None:
        texts = [proposed.recommendation, *(cue.text for cue in proposed.percepts)]
        if any(text not in vectors for text in texts):
            profile = trial.config.embedding
            if not anchor.percepts or any(row.embedding_model != profile.model
                    or row.embedding is None or len(row.embedding) != profile.dimensions for row in anchor.percepts):
                raise MissingBoundary("No matching original embedding model and dimensions for a fresh excerpt.")
            fill_vectors(trial, texts, vectors)  # pm-lint: allow PM005 -- extend this trial's exact-text vector index
    replacement = JobResult(variants=[proposed]) if proposed is not None else JobResult(quiet_variants=1)
    integrate(
        before,
        StoredVectors(before.records, vectors),  # pm-lint: allow PM005 -- use the same verified index as the original run
        definitions[mechanism],
        target,
        replacement,
        before.codelets,
    )
    if sequence.target_ends_wave:
        apply_wave_boosts(before.state.codelets, before.codelets, target.wave, set(definitions))
    return report(before, proposed)
