"""Select memories for this cycle and activate the original records in the CSM."""
from __future__ import annotations

from pm_workflows.python_role import RoleContext

from workflows.main_cognition.csm_view import Embedder, enter_retrieval
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.expectations import csm_expectation_ids
from workflows.main_cognition.phases.memory_selection import select_memories
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, MEMORY_SELECTION, cycle_compiler


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    """Select memories and bind them to their original candidate records."""
    request = CycleDecisionInput.from_cycle(work, recall=True, shown_events={ev.knoxel_id: ev.text for ev in work.request.stimuli})
    selection = select_memories(cycle_compiler(context, MEMORY_SELECTION.prompt_id), request)
    work.receipt("recall-selection", f"{selection.disposition}, {len(selection.displayed_ids)} eligible memories, build {selection.build_id}")
    result = selection.result
    # The snapshot, not the model, supplies the text of a selected memory.
    by_id = {item.knoxel_id: item for item in work.request.memory_candidates}
    selected = [by_id[key] for key in result.candidate_ids]
    work.context = result
    work.selected_memories = selected
    removed = enter_retrieval(work, Embedder(context, work.records), csm_expectation_ids(work))
    result.fitted_ids = selection.displayed_ids
    result.retained_ids = tuple(key for key in by_id if any(
        item.represents({key}) for item in work.state.csm.items.values()))
    result.pruned_ids = tuple(key for key in removed if key in by_id)
    work.receipt("retrieve", f"selected {len(result.candidate_ids)} memories and "
                             f"{len(result.active_goals)} goals; CSM holds {len(work.state.csm.items)} items, "
                             f"pruned {len(removed)}")
    return work


__all__ = ["run"]
