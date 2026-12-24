"""Read the evidence behind one or more cognition cycles from a single profiler snapshot.

The state owns the CSM, stimulus groups and decisions. The GWT turn records
shard deltas and codelet runs. Records provide persistent identity and
successors. The profiler owns operation identity. The projection preserves
these distinctions, including where a call association is only inferred.
"""
from __future__ import annotations

from dataclasses import dataclass

from pm.constants import (
    CODELET_OUTPUT_VARIANTS,
    CSM_CAPACITY,
    DECISION_VARIANTS,
    STRUCTURE_BINDER_MAX,
)
from pm.records.cycle_state import CycleState
from pm.records.global_workspace import GwtTurnRecord
from pm.tools.inspector.activity import GhostActivity
from pm.tools.inspector.flow_calls import FlowCalls
from pm.tools.inspector.flow_graph import CycleFlow, FlowGraph, shard_name
from pm.tools.inspector.flow_records import FlowRecords


@dataclass(slots=True)
class MainCycle:
    """Projected state for one tick. Group eligibility is distinct from an accepted choice."""

    graph: FlowGraph
    records: FlowRecords
    state: CycleState
    turn: GwtTurnRecord

    def situation(self) -> None:
        graph, state, trace = self.graph, self.state, self.turn.trace
        tick = self.turn.tick_id
        csm = graph.workspace(tick, "csm", "Workspace", "Current situational model",
                              f"{len(state.csm.items)} entries · {len(state.structure_ids)} structures",
                              details=[f"Current pm.constants.CSM_CAPACITY = {CSM_CAPACITY}",
                                       "End-of-cycle snapshot. Individual codelet inputs can differ."])
        for item in state.csm.items.values():
            if item.record_id <= 0:
                graph.nodes[csm].details.append(f"Unresolved pending item {item.record_id}")
                continue
            key = graph.record(item.record_id)
            graph.link(key, csm, "activation",
                       f"CSM · activation {item.activation:.3f} · entered #{item.entered_tick} · boosted #{item.last_boost_tick} · "
                       f"endorsers {', '.join(item.endorsers) or 'none'}", "member")
            for merged in item.merged_ids:
                if merged > 0:
                    graph.link(graph.record(merged), key, "merged", "csm.items.merged_ids", "reference")
        runs = [r for r in trace.codelet_runs if r.status == "ran"]
        schedule = graph.workspace(tick, "codelets", "Codelets", "Codelet competition",
                                   f"{len(runs)} ran · budget {trace.codelet_budget} · {trace.llm_calls} calls\n"
                                   f"{trace.selector_patterns}",
                                   details=[f"Current pm.constants.CODELET_OUTPUT_VARIANTS = {CODELET_OUTPUT_VARIANTS}",
                                            f"Estimated tokens · {trace.input_tokens_estimate} in · {trace.output_tokens_estimate} out"])
        for run in trace.codelet_runs:
            graph.nodes[schedule].details.append(f"Wave {run.wave} · {run.codelet} · {run.score:.3f} · "
                                                  f"{run.status} · {run.calls} calls · {run.reason}")
        for boost in trace.pathway_boosts:
            graph.nodes[schedule].details.append(f"{boost.pathway} · {boost.source} → {boost.target} · {boost.strength:g}")
        for name, rating in trace.codelet_ratings.items():
            graph.nodes[schedule].details.append(f"{name} · rating {rating:g}")
        for record_id in trace.echo_ids:
            graph.link(graph.record(record_id), schedule, "echo", "trace.echo_ids", "input")
        for record_id in trace.percept_ids:
            graph.record(record_id, featured=record_id in trace.causal_percept_ids)
        for record_id in state.structure_ids:
            graph.link(graph.record(record_id), csm, "active structure", "cycles.structure_ids", "member")

    def attention(self) -> None:
        graph, tick = self.graph, self.turn.tick_id
        for change in self.turn.shard_changes:
            name = shard_name(change.key)
            shard = self.state.workspace.shard(change.key)
            ratings = graph.workspace(tick, f"attention:{name}", "Attention", f"Attention · {name}", "",
                                      details=[(f"Current pm.constants.STRUCTURE_BINDER_MAX = {STRUCTURE_BINDER_MAX} "
                                               "per model binder call. Topical coalitions are separate.")])
            workspace = graph.workspace(tick, f"gwt:{name}", "Workspace", f"GWT · {name}",
                                        f"{len(change.entered)} entered · {len(change.kept_ids)} kept · "
                                        f"{len(change.left)} left · {len(change.tail_ids)} in tail\n"
                                        f"{shard.content_tokens()} tokens before tail")
            rated, winners = 0, 0
            for record_id in self.state.structure_ids:
                row = self.records.saved.get(record_id)
                if row is None:
                    continue
                for score in row.body.metadata.attention:
                    if score.shard != change.key:
                        continue
                    rated += 1
                    winners += int(score.won)
                    outcome = "won" if score.won else "rated"
                    graph.link(graph.record(record_id), ratings, outcome,
                               f"metadata.attention · score {score.score:.3f} · {score.reasoning}", "input")
            graph.nodes[ratings].content = f"{winners} winning structures · {rated} rated"
            graph.link(ratings, workspace, "shard selection", "Structure ratings and GWT change share the shard",
                       "reference", inferred=True)
            arrivals: dict[int, list[int]] = {}  # pm-lint: allow PM004 -- members admitted by structure ID
            for item in change.entered:
                graph.link(graph.record(item.record_id), workspace, "entered",
                           f"shard_changes.entered · {item.tokens} tokens · {item.reason}", "member")
                if item.structure_id:
                    arrivals.setdefault(item.structure_id, []).append(item.record_id)
            for structure, ids in arrivals.items():
                graph.link(graph.record(structure), workspace, "admitted",
                           f"shard_changes.entered.structure_id · {ids}", "member")
            for left in change.left:
                graph.link(graph.record(left.record_id), workspace, "left", f"shard_changes.left · {left.reason}", "reference")
            for record_id in change.kept_ids:
                graph.link(graph.record(record_id), workspace, "kept", "shard_changes.kept_ids", "member")
            for record_id in change.tail_ids:
                graph.link(graph.record(record_id), workspace, "tail", "shard_changes.tail_ids", "member")

    def decisions(self) -> None:
        tick, graph, state = self.turn.tick_id, self.graph, self.state
        stored = self.records.saved.get(self.turn.decision_id) if self.turn.decision_id else None
        variants = sum(len(decision.variants) for decision in state.decisions)
        selection = graph.workspace(tick, "decide", "Action selection", "Main action selection",
                                    f"Decisions {len(state.decisions)} · variants {variants} · "
                                    f"groups {len(state.stimulus_groups)}\n"
                                    f"Current maximum DECISION_VARIANTS = {DECISION_VARIANTS}",
                                    details=["Recorded variants are retained alternatives. They do not count retries.",
                                             ("Current checkout · StimulusGroup.option_count by triage category · "
                                             "workflows/main_cognition/phases/decide.py")])
        if self.turn.decision_id:
            graph.link(selection, graph.record(self.turn.decision_id, featured=True), "decision record",
                       "GWT turn.decision_id · also stored when the decisions list is empty", "output")
        for group in state.stimulus_groups:
            name = shard_name(group.key)
            intake = graph.workspace(tick, f"group:{name}", "Intake", f"Stimulus group · {name}",
                                     f"{group.category or 'Unrated'} · {len(group.stimulus_ids)} inputs")
            for record_id in group.stimulus_ids:
                graph.link(graph.record(record_id, featured=True), intake, "claimed", "stimulus_groups.stimulus_ids", "input")
                owner = ""
                if stored and record_id in stored.body.metadata.interaction_source_ids:
                    owner = "interaction"
                elif stored and record_id in stored.body.metadata.workflow_request_source_ids:
                    owner = "workflow request"
                if owner:
                    graph.nodes[intake].content += f"\n#{record_id} reserved for {owner}"
                    graph.nodes[selection].details.append(f"#{record_id} reserved for {owner} in decision metadata")
                elif group.insignificant:
                    graph.nodes[intake].content += f"\n#{record_id} insignificant"
        for decision in state.decisions:
            name = shard_name(decision.group)
            graph.nodes[selection].details.append(f"{name} · {decision.intent or decision.text}")
            if decision.selection_reason:
                graph.nodes[selection].details.append(f"Selected {decision.selected} · {decision.selection_reason}")
            for record_id in decision.stimulus_ids:
                graph.link(graph.record(record_id), selection, f"selected · {name}", "decisions.stimulus_ids", "input")
            for ordinal, plan in enumerate(decision.plans, 1):
                details = [f"Plan {ordinal} · {plan.situation}", plan.action, f"Intended effect · {plan.intended_effect}"]
                if plan.why_now:
                    details.append(f"Why now · {plan.why_now}")
                if plan.objection:
                    details.append(f"Objection · {plan.objection}")
                if plan.speech_purpose:
                    details.append(f"Speech · {plan.speech_purpose}")
                if plan.self_expression:
                    details.append("Personal sources · " + ", ".join(plan.self_expression))
                if plan.parallel_activity:
                    details.append(f"Independent activity · {plan.parallel_activity}")
                graph.nodes[selection].details.append("\n".join(details))
                for record_id in plan.evidence_ids:
                    graph.link(graph.record(record_id), selection, f"plan {ordinal} evidence",
                               "decisions.plans.evidence_ids", "input")
        for dispatch in state.dispatches:
            graph.nodes[selection].details.append(f"Dispatch · {dispatch.action_type} · {dispatch.workflow}")
            if dispatch.action_id:
                graph.link(selection, graph.record(dispatch.action_id), "dispatched", "dispatches.action_id", "output")

    def retrieval(self) -> None:
        graph, tick = self.graph, self.turn.tick_id
        for row in self.records.saved.values():
            read = row.body.metadata.memory_trace
            if row.body.tick_id != tick or row.card.group != "Appraisal" or read is None:
                continue
            search = graph.workspace(tick, "retrieval", "Memory", "Memory retrieval",
                                     f"{len(read.selected_ids)} retrieved · {len(read.fitted_ids)} fitted · "
                                     f"{len(read.context_selected_ids)} in context\n{read.query}",
                                     details=[f"Retrieval method · {read.effective_method} · {len(read.pruned_ids)} pruned"])
            graph.link(search, row.card.id, "trace", "Appraisal metadata.memory_trace", "reference")
            for record_id in read.selected_ids:
                label = "retrieved"
                if record_id in read.context_selected_ids:
                    label = "context"
                elif record_id in read.pruned_ids:
                    label = "pruned"
                elif record_id in read.fitted_ids:
                    label = "fitted"
                graph.link(graph.record(record_id), search, label, "metadata.memory_trace.selected_ids and fitting lists", "member")


def cycle_flow(activity: GhostActivity, cycles: tuple[int, ...], span_id: str = "") -> CycleFlow:
    """Project selected cycles and related triage, with no timeline-overlap assumption."""
    with activity.profile_snapshot() as snapshot:
        if span_id and span_id not in snapshot.index.entries:
            raise KeyError(f"No recorded profiler span {span_id}.")
        if not cycles and not span_id and snapshot.cycles:
            latest = next((cycle for cycle in reversed(snapshot.cycles) if cycle.slot == "main"), snapshot.cycles[-1])
            cycles = (latest.tick,)
        if span_id:
            owner = snapshot.index.entries[span_id].span.tick
            if owner is not None and owner not in cycles:
                cycles = (*cycles, owner)
        graph = FlowGraph(tuple(sorted(set(cycles))))
        records = FlowRecords()
        if graph.cycles:
            records.read(snapshot.db, graph)
        for tick in graph.cycles:
            saved = snapshot.db.execute("SELECT payload FROM cycles WHERE tick=?", (tick,)).fetchone()
            broadcast = snapshot.db.execute("SELECT payload FROM workspace WHERE tick=?", (tick,)).fetchone()
            if not broadcast:
                graph.notes.append(f"#{tick} has no saved workspace turn.")
                if saved:
                    graph.workspace(tick, "state", "Workspace", "Cycle state", "State saved without a GWT turn.")
                continue
            turn = GwtTurnRecord.model_validate_json(broadcast[0])
            for record_id in turn.knoxel_ids:
                graph.record(record_id)
            if turn.experience_id:
                graph.record(turn.experience_id, featured=True)
            if turn.slot_id == "main" and saved:
                cycle = MainCycle(graph, records, CycleState.model_validate_json(saved[0]), turn)
                cycle.situation()
                cycle.attention()
                cycle.retrieval()
                cycle.decisions()
                records.heads(graph, tick)
            else:
                summary = graph.workspace(tick, "broadcast", "Thought" if turn.slot_id == "inner" else "Workspace",
                                          f"{turn.slot_id} broadcast", turn.summary)
                for record_id in turn.knoxel_ids:
                    graph.link(graph.record(record_id, featured=True), summary, "broadcast", "GWT turn.knoxel_ids", "member")
                if not saved:
                    graph.notes.append(f"#{tick} has no saved cycle state.")
        calls = FlowCalls(graph, snapshot, records)
        calls.project(span_id)
        records.lifecycle(snapshot.db, graph)
        records.linked(snapshot.db, graph)
        calls.match_text()
        return graph.finish()
