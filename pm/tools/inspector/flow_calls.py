"""Join the profiler to selected cycles and annotate exact or inferred operation inputs.

A call belongs to a cycle only by profiler provenance. An earlier triage
classification can explain a selected stimulus across ticks. An unassigned
call can also be requested directly. Time overlap never assigns ownership.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pm.constants import DECISION_VARIANTS
from pm.tools.inspector.activity import ProfileSnapshot, has_table
from pm.tools.inspector.flow_graph import FlowGraph, FlowNode
from pm.tools.inspector.flow_records import FlowRecords
from pm.tools.inspector.profile_calls import ChatPreview
from pm.tools.inspector.profile_spans import MeasuredSpan, SpanEntry


def operation_group(span: MeasuredSpan) -> str:
    """Group related operations without using their display text as an identifier."""
    match span.operation_key:
        case "input_triage" | "cycle_event_triage":
            return "Triage"
        case "memory_query" | "cycle_memory_selection":
            return "Memory"
        case "expectation_review" | "expectations":
            return "Expectations"
        case "appraisal" | "appraisal_compact" | "needs_appraisal":
            return "Appraisal"
        case "codelet_selection" | "codelet" | "codelet_percept_conversion" | "tom_vignette" | "percepts_compact":
            return "Codelets"
        case "structure_binder":
            return "Structures"
        case "attention":
            return "Attention"
        case "subjective_experience":
            return "Experience"
        case "intentions" | "intentions_compact":
            return "Intentions"
        case "action_selection" | "action_selection_compact" | "social_move_inhibition":
            return "Action selection"
        case "action_routing":
            return "Routing"
        case _:
            pass
    if span.kind == "codelet":
        return "Codelets"
    if span.agent == "input_triage":
        return "Triage"
    if span.agent == "dialogue":
        return "Dialogue"
    if span.agent == "inner_thought":
        return "Thought"
    return "Execution"


@dataclass(slots=True)
class FlowCalls:
    """A view of relevant operations, including earlier classifiers for claimed inputs."""

    graph: FlowGraph
    snapshot: ProfileSnapshot
    records: FlowRecords
    selected: list[MeasuredSpan] = field(default_factory=list[MeasuredSpan])

    def project(self, focus: str) -> None:
        graph, index = self.graph, self.snapshot.index
        related: set[str] = set()
        if focus and index.entries[focus].span.invocation:
            related.add(index.entries[focus].span.invocation)
        for span in index.timeline:
            if span.kind == "triage" and span.invocation and graph.featured_records.intersection(index.entries[span.id].inputs):
                related.add(span.invocation)
        self.selected = [s for s in index.timeline if s.tick in graph.cycles or s.id == focus or s.invocation in related]
        pending = 0
        for span in self.selected:
            entry = index.entries[span.id]
            pending += self.operation(entry)
            if span.id == focus:
                graph.nodes[span.id].featured = True
        if pending:
            graph.notes.append(f"{pending} pending references lack committed IDs. See their operation details.")
        for span in self.selected:
            if span.parent_id and span.parent_id in graph.nodes:
                graph.link(span.parent_id, span.id, "contains", span.parent_basis, "execution",
                           inferred=not span.parent_basis.startswith("Recorded"))
            self.stage_links(span)
        self.compiler_inputs()

    def operation(self, entry: SpanEntry) -> int:
        """Read measured input/output identities. Negative temporary IDs are invocation-local."""
        graph, span, evidence = self.graph, entry.span, entry.evidence
        details = [span.source, span.tick_basis or "No assigned tick"]
        if span.operation_basis:
            details.append(span.operation_basis)
        if span.constraint:
            details.append(f"Captured instruction · {span.constraint}")
        if span.input_preview:
            details.append(f"{span.input_basis} · {span.input_preview}")
        if span.output_preview:
            details.append(f"Answer excerpt · {span.output_preview}")
        if span.validation:
            details.append(f"Compiler validation · {span.validation}")
        inputs = set(entry.inputs)
        outputs = set(entry.outputs)
        retrieved: set[int] = set()
        if evidence:
            inputs.update(evidence.knoxel_ids)
            outputs.update(evidence.outputs)
            retrieved.update(evidence.retrieved_record_ids)
            if evidence.wave is not None:
                details.append(f"Wave {evidence.wave} · activation {evidence.score}")
        if span.kind == "workflow" and not inputs and not outputs and span.invocation:
            rows = self.snapshot.db.execute("""SELECT value FROM commits, json_each(receipt, '$.added_ids')
                                               WHERE commits.id=?""", (span.invocation,))
            outputs.update(row[0] for row in rows)
        pending = sorted(value for value in inputs | outputs | retrieved if value <= 0)
        if pending:
            details.append("Temporary IDs · " + ", ".join(map(str, pending)))
        counts = f"Inputs {len(inputs)} · outputs {len(outputs)} · retrieved {len(retrieved)}"
        content = span.output_preview or span.input_preview or counts
        if span.operation_key == "action_selection":
            content = f"Current maximum DECISION_VARIANTS = {DECISION_VARIANTS}\n{content}"
        elif span.constraint:
            content = f"{span.constraint}\n{content}"
        elif span.kind == "triage":
            sources = ", ".join(f"#{i}" for i in sorted(inputs))
            assessments = ", ".join(f"#{i}" for i in sorted(outputs))
            content = f"Input {sources} → assessment {assessments}" if outputs else span.label
        elif span.kind == "codelet" and evidence:
            content = f"Wave {evidence.wave} · {len(inputs)} input references"
        featured = span.kind in ("codelet", "triage") or span.operation_key in ("action_selection", "story")
        graph.add(FlowNode(id=span.id, role="operation", tick=span.tick or 0, kind=span.kind, subtype=span.agent,
                           label=span.label, content=content, details=details, group=operation_group(span),
                           timestamp=span.started, span_id=span.id, agent=span.agent, build=span.build,
                           call=span.call, status=span.validation or span.outcome, thread=span.lane, featured=featured))
        for record_id in sorted(inputs):
            if record_id > 0:
                graph.link(graph.record(record_id, featured=span.kind == "triage"), span.id, "input",
                           "Profiler input receipt", "input")
        for record_id in sorted(outputs):
            if record_id > 0:
                graph.link(span.id, graph.record(record_id, featured=span.kind == "triage"), "output",
                           "Profiler output or invocation commit", "output")
        for record_id in sorted(retrieved):
            if record_id > 0:
                graph.link(graph.record(record_id), span.id, "retrieved", "Profiler retrieved_record_ids", "input")
        return len(pending)

    def stage_links(self, span: MeasuredSpan) -> None:
        """The saved state identifies the stage. Match the attempt only where provenance permits."""
        graph = self.graph
        prefix = f"w:{span.tick}:"
        if span.kind == "model" and span.parent_id and span.parent_id.startswith("attempt:"):
            parent = self.snapshot.index.entries[span.parent_id]
            for record_id in parent.inputs:
                graph.link(graph.record(record_id), span.id, "input", "Recorded triage attempt sources", "input")
            for record_id in parent.outputs:
                graph.link(span.id, graph.record(record_id), "assessment", "Committed triage attempt ID", "output")
                graph.nodes[span.id].details.append(
                    f"Committed assessment #{record_id}. Prompt-local labels can differ from checkpoint IDs.")
        if span.kind == "codelet":
            if prefix + "codelets" in graph.nodes:
                graph.link(prefix + "codelets", span.id, "scheduled", "Codelet span and cycle trace", "execution")
            percepts = 0
            for row in self.records.saved.values():
                if row.body.tick_id == span.tick and row.body.codelet_name == span.operation:
                    graph.link(span.id, row.card.id, "percept", "Same tick and codelet_name", "output", inferred=True)
                    percepts += 1
            graph.nodes[span.id].content += f" · {percepts} matching percepts"
        if span.agent != "main_cog":
            return
        target = ""
        match span.operation_key:
            case "action_selection" | "action_selection_compact":
                target = "decide"
            case "memory_query" | "cycle_memory_selection":
                target = "retrieval"
            case "codelet_selection":
                target = "codelets"
            case "intentions" | "intentions_compact":
                target = "Intentions"
            case _:
                pass
        if target and prefix + target in graph.nodes:
            graph.link(span.id, prefix + target, "stage", "Same main cycle and operation. Acceptance is separate.",
                       "reference", inferred=True)

    def compiler_inputs(self) -> None:
        """Use inclusion receipts. A candidate deliberately omitted is not an input."""
        db, graph = self.snapshot.db, self.graph
        if not has_table(db, "compiler_record_uses"):
            return
        builds: dict[str, list[str]] = {}  # pm-lint: allow PM004 -- IDs of spans sharing a compiled build
        for span in self.selected:
            if span.build and span.kind == "model":
                builds.setdefault(span.build, []).append(span.id)
        if not builds:
            return
        placeholders = ",".join("?" for _ in builds)
        rows = db.execute(f"""SELECT build_id, record_id, included FROM compiler_record_uses
                              WHERE build_id IN ({placeholders}) ORDER BY build_id, record_id""", tuple(builds.keys()))
        for build, record_id, included in rows:
            if record_id <= 0:
                continue
            for key in builds[build]:
                if included:
                    graph.link(graph.record(record_id), key, "compiled", "compiler_record_uses.included", "input")
                else:
                    graph.link(graph.record(record_id), key, "omitted", "compiler_record_uses.included = 0", "reference")

    def match_text(self) -> None:
        """Expose full-text matches as hints, never as proof of production or causal influence."""
        db, graph = self.snapshot.db, self.graph
        calls = [s for s in self.selected if s.call and s.source == "model_call_instances"]
        if not calls or not has_table(db, "prompts"):
            return
        # The operation can see a rendered passage before durable IDs are assigned.
        # Compare whole bodies, ignoring only whitespace. Suppress short/common fragments.
        candidates = [node for node in graph.nodes.values() if node.role == "record" and len(node.content) >= 32]
        for span in calls:
            row = db.execute("""SELECT p.request, CASE WHEN json_valid(m.response)
                                       THEN m.response ->> '$.choices[0].message.content' END
                                FROM model_call_instances m JOIN prompts p ON p.hash=m.request_hash
                                WHERE m.id=?""", (span.call,)).fetchone()
            if row is None:
                continue
            chat = ChatPreview.model_validate_json(row[0])
            request = " ".join(" ".join(message.text().split()) for message in chat.messages)
            answer = " ".join((row[1] or "").split())
            for node in candidates:
                if node.tick != span.tick and node.record_id not in graph.featured_records:
                    continue
                text = " ".join(node.content.split())
                if len(text) < 32:
                    continue
                if node.tick == span.tick and text in answer:
                    graph.link(span.id, node.id, "answer match", "Whole knoxel text in provider answer. "
                               "Copying and shared text can produce multiple matches.", "output", inferred=True)
                elif node.tick == span.tick and node.record_id is not None:
                    saved = self.records.saved.get(node.record_id)
                    if saved and saved.body.metadata.original_text:
                        original = " ".join(saved.body.metadata.original_text.split())
                        if len(original) >= 32 and original in answer:
                            graph.link(span.id, node.id, "original match",
                                       "Whole metadata.original_text in provider answer before compaction.",
                                       "output", inferred=True)
                if text in request and (node.id, span.id, "compiled") not in graph.seen:
                    graph.link(node.id, span.id, "prompt match", "Whole knoxel text in request after whitespace "
                               "normalization. Several revisions can share a passage. This does not establish "
                               "which ID the model saw.", "input", inferred=True)
