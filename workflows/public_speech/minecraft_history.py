"""Select dated Minecraft returns for a player's retrospective question.

Committed Minecraft call reports and independent task checks enter the
evidence pool. Each worker account labels an attempt separately from the
server facts it retained. Selection covers both outcomes of a requested
operation and retains receipts in world-time order for decision and speech.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from math import log
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from pm.context_render.budget import evidence_excerpt
from pm.memory.retrieval import distinctive_terms
from pm.memory.snapshot import Snapshot
from pm.records.base import RecordBase, RecordScope
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.runs.role_io import load_yaml
from workflows.public_speech.task_receipts import TaskReceipt, read_optional_task_receipt
from workflows.tool_call.schemas import ToolCallSeen

RECIPE = Path(__file__).with_name("minecraft_history.yaml")


class Effect(StrEnum):
    Build = "build"
    Movement = "movement"
    Waypoint = "waypoint"
    Combat = "combat"
    Inventory = "inventory"
    Observation = "observation"
    Sleep = "sleep"


def tool_effect(tool: str) -> Effect:
    name = tool.removeprefix("minecraft_")
    if name.startswith("sleep"):
        return Effect.Sleep
    if name.startswith(("build", "place", "break")):
        return Effect.Build
    if name.startswith(("walk", "go_to", "navigate", "follow", "jump", "fine_control")):
        return Effect.Movement
    if name == "add_waypoint":
        return Effect.Waypoint
    if name.startswith(("attack", "fight")):
        return Effect.Combat
    if name.startswith(("mine", "collect", "craft", "equip", "drop", "eat", "use_item", "harvest")):
        return Effect.Inventory
    return Effect.Observation


class HistoricalReturn(BaseModel):
    call_id: str
    tool: str
    facts: str


class MinecraftHistoryRecord(BaseModel):
    record_id: int
    run_id: str
    observed_at: datetime
    summary: str
    worker_outcome: str = ""
    returns: tuple[HistoricalReturn, ...]
    verification: str = ""
    omitted_returns: int = 0

    def render(self) -> str:
        details = [(f"[Record {self.record_id}, world time {self.observed_at.isoformat(' ')} UTC, "
                    f"earlier run {self.run_id}] These results apply to this job only.")]
        if self.summary:
            details.append("Worker account (attributed): " + self.summary)
        if self.verification:
            details.append("Independent task check: " + self.verification)
        for result in self.returns:
            facts = result.facts or "(call recorded; return details unavailable)"
            details.append(f"Server log {result.tool} [{result.call_id}]: {facts}")
        if self.omitted_returns:
            details.append(f"({self.omitted_returns} additional returns omitted)")
        return "\n".join(details)


class MinecraftHistoryRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    records: int = Field(ge=1, le=12)
    returns_per_record: int = Field(ge=1, le=12)
    coverage_weight: float = Field(ge=0, le=20)
    text_weight: float = Field(ge=0, le=5)


class MinecraftHistorySelection(BaseModel):
    source_id: int
    query: str
    records: tuple[MinecraftHistoryRecord, ...]
    available_records: int
    recipe: MinecraftHistoryRecipe

    def lines(self) -> list[str]:
        if not self.records:
            return []
        omitted = self.available_records - len(self.records)
        evidence = [f"Minecraft history as recorded then ({omitted} other matching-period reports outside this selection). "
                    "Report effects in the past tense. A later location does not disprove an earlier visit. "
                    "Attribute worker-only detail as recollection. Matching objects, causes of death, and present "
                    "conditions each need their own observation. These reports are partial."]
        evidence.extend(record.render() for record in self.records)
        return evidence


# Named, narrow readers for two persisted producers. Older reporters may
# carry fields no longer consumed by the selector.
class ReportEvidence(BaseModel):
    run_id: str
    summary: str
    tool_calls: tuple[ToolCallSeen, ...]
    outcome: str


class OutcomeMetadata(BaseModel):
    tool_call_report: ReportEvidence | None = None


class ReplyPayload(BaseModel):
    task_receipt: TaskReceipt | None = None

    @field_validator("task_receipt", mode="before")
    @classmethod
    def parse_terminal_receipt(cls, value: JsonValue | TaskReceipt) -> TaskReceipt | None:
        return read_optional_task_receipt(value)


class ReplyMetadata(BaseModel):
    dispatch_payload: ReplyPayload


def historical_report(record: RecordBase) -> MinecraftHistoryRecord | None:
    if isinstance(record, Feature):
        if (record.feature_type != FeatureType.WorldEvent or record.override_source != "memory_consolidation"
                or "tool_call_report" not in record.metadata):
            return None
        report = OutcomeMetadata.model_validate(record.metadata).tool_call_report
        if report is None:
            return None
        returns = [HistoricalReturn(call_id=call.call_id, tool=call.tool, facts=call.returned_facts)
                   for call in report.tool_calls if call.server == "minecraft"
                   and (call.returned_facts.strip() or tool_effect(call.tool) != Effect.Observation)]
        if not returns:
            return None
        return MinecraftHistoryRecord(record_id=record.id, run_id=report.run_id, observed_at=record.timestamp_world_end,
            summary=report.summary, worker_outcome=report.outcome, returns=tuple(returns))

    if not isinstance(record, ActionSchemaRecord) or not str(record.metadata.get("action_id", "")).startswith("task-reply:"):
        return None
    if "dispatch_payload" not in record.metadata:
        return None
    receipt = ReplyMetadata.model_validate(record.metadata).dispatch_payload.task_receipt
    if receipt is None or receipt.workflow_name not in {"minecraft", "minecraft_project"}:
        return None
    server_returns: list[HistoricalReturn] = []
    for line in receipt.evidence:
        # recent_body_effects owns this persisted line protocol. Ignore worker prose.
        match = re.fullmatch(r"Server return (.+?) #(\d+) (minecraft_\w+): (.+)", line, re.DOTALL)
        if match:
            server_returns.append(HistoricalReturn(call_id=f"{match[1]} #{match[2]}", tool=match[3], facts=match[4]))
    verification = receipt.minecraft_verification
    if verification is None and not server_returns:
        return None
    check = "" if verification is None else f"verified={verification.verified}, scope={verification.scope}. {verification.reason}"
    return MinecraftHistoryRecord(record_id=record.id, run_id=receipt.run_id, observed_at=record.timestamp_world_end,
        summary=receipt.summary, verification=check, returns=tuple(server_returns))


class HistoryQuestion(BaseModel):
    terms: frozenset[str]
    effects: frozenset[Effect]
    broad: bool
    latest_attempt: bool = False
    compare_current: bool = False
    period_start: datetime | None
    period_end: datetime

    @classmethod
    def read(cls, text: str, as_of: datetime) -> HistoryQuestion | None:
        words = set(re.findall(r"[\w-]+", text.casefold()))
        # A question about a block being placed now needs the current job's receipts.
        # Only bring in previous jobs when the question also asks about the past.
        built = words & {"built", "placed", "constructed"}
        moved = words & {"walked", "moved", "went", "reached", "traveled", "travelled", "visited"}
        marked = words & {"marked", "waypoint", "waypoints"}
        fought = words & {"attacked", "killed", "died", "respawned", "fought"}
        handled = words & {"carried", "mined", "harvested", "picked", "pocketed", "dropped", "crafted", "collected"}
        retrospective = words & {"did", "was", "were", "got", "reports", "remember", "recap", "ledger", "since",
            "yesterday", "earlier", "ever", "changed", "last", "latest", "past", "previous", "today", "recently",
            "said", "claimed", "reported", "saved", "happened"}
        sleeping = bool(words & {"sleep", "slept", "bed"} and words & {"you", "minecraft"})
        update = "minecraft" in words and bool(words & {"going", "progress", "update", "doing"})
        if not (retrospective or built or moved or marked or fought or handled or update or "slept" in words):
            return None
        effects: set[Effect] = set()
        if sleeping:
            effects.add(Effect.Sleep)
        if built or words & {"build", "place", "shed", "windbreak", "block", "blocks"}:
            effects.add(Effect.Build)
        if moved or words & {"walk", "walking", "visit"}:
            effects.add(Effect.Movement)
        if marked or words & {"marker", "markers", "mark"}:
            effects.add(Effect.Waypoint)
        if fought or words & {"attack", "kill", "die", "death"}:
            effects.add(Effect.Combat)
        if handled or words & {"inventory", "pocket"}:
            effects.add(Effect.Inventory)
        broad = bool(words & {"minecraft", "world", "ledger", "trip", "expedition", "blocks"})
        if not broad and not effects and not words.intersection({"husk", "cobblestone", "respawn", "sand", "bush", "stick"}):
            return None
        if broad and not effects:
            effects.update((Effect.Build, Effect.Movement, Effect.Combat, Effect.Inventory, Effect.Waypoint))
        day_start = as_of.replace(hour=0, minute=0, second=0, microsecond=0)
        start = None
        end = as_of
        if "yesterday" in words:
            start = day_start - timedelta(days=1)
            if "since" not in words:
                end = day_start - timedelta(microseconds=1)
        elif "today" in words:
            start = day_start
        else:
            window = re.search(r"\b(?:past|last) (\d{1,3}) (hours?|days?)\b", text.casefold())
            if window:
                hours = int(window[1]) * (24 if window[2].startswith("day") else 1)
                start = as_of - timedelta(hours=hours)
        terms: frozenset[str] = frozenset(distinctive_terms(text)) - {"world", "actually", "what", "still", "report", "built", "moved",
            "died", "ever", "minecraft", "changed", "things", "idea", "describing", "happened", "ledger", "last", "latest",
            "most", "recent", "attempt", "build", "place", "yesterday", "today", "past", "days", "hours", "tried",
            "marker", "markers", "mark", "marked", "leave", "waypoints", "walked", "visited", "visit",
            "earlier", "previous", "recently"}
        if sleeping and effects == {Effect.Sleep}:
            terms = frozenset()
        latest = (update and not retrospective) or bool(re.search(
            r"\b(?:latest|last|most recent) (?:attempt|build|run|try)\b", text.casefold()))
        compare_current = (not broad and start is None and "ever" not in words
                           and bool(words & {"now", "currently", "still"}))
        return cls(terms=terms, effects=frozenset(effects), broad=broad, latest_attempt=latest,
            compare_current=compare_current, period_start=start, period_end=end)


@dataclass(order=True, frozen=True, slots=True)
class RankedHistory:
    score: float
    observed_at: datetime
    record_id: int
    record: MinecraftHistoryRecord = field(compare=False)
    facets: frozenset[tuple[Effect, str]] = field(compare=False)


@dataclass(order=True, frozen=True, slots=True)
class RankedReturn:
    score: float
    index: int
    facet: tuple[Effect, str] = field(compare=False)
    matches: frozenset[str] = field(compare=False)


def selection_facet(call: HistoricalReturn, worker_outcome: str) -> tuple[Effect, str]:
    # An unrecorded return has only the worker's account of the whole job.
    if call.facts.startswith("ok=True"):
        status = "server yes"
    elif call.facts.startswith("ok=False"):
        status = "server no"
    elif call.facts:
        status = "observed"
    else:
        status = "worker " + worker_outcome
    return tool_effect(call.tool), status


class MinecraftHistoryInput(BaseModel):
    source_id: int
    scope: RecordScope
    query: str
    question: HistoryQuestion
    records: tuple[MinecraftHistoryRecord, ...]

    @classmethod
    def capture(cls, view: Snapshot, source_id: int) -> MinecraftHistoryInput | None:
        source = view.get(source_id)
        if (not isinstance(source, Feature) or source.feature_type != FeatureType.Dialogue
                or source.interlocus != InterlocusType.Public or source.provenance is None
                or source.provenance.source_kind not in {SourceKind.Agent, SourceKind.User}):
            return None
        question = HistoryQuestion.read(source.content, source.timestamp_world_begin)
        if question is None:
            return None
        # The input commit is the causal frontier. Reading a finished ghost for replay cannot
        # introduce a later observation, even if its simulation timestamp was backdated.
        candidates: list[MinecraftHistoryRecord] = []
        for record in view.all_knoxels.values():
            if (record.scope != source.scope or record.timestamp_world_end > question.period_end
                    or view.commit_order(record.id) >= view.commit_order(source_id)):
                continue
            if question.period_start is not None and record.timestamp_world_end < question.period_start:
                continue
            candidate = historical_report(record)
            if candidate is not None:
                candidates.append(candidate)
        return cls(source_id=source_id, scope=source.scope, query=source.content,
            question=question, records=tuple(candidates))

    def select(self, recipe: MinecraftHistoryRecipe) -> MinecraftHistorySelection:
        frequencies: Counter[str] = Counter()
        seen_terms: dict[int, set[str]] = {}  # pm-lint: allow PM004 -- matched question terms keyed by memory record ID
        for record in self.records:
            text = record.summary + " " + record.verification + " " + " ".join(
                call.tool + " " + call.facts for call in record.returns)
            terms = self.question.terms.intersection(distinctive_terms(text))
            seen_terms[record.record_id] = set(terms)
            frequencies.update(terms)
        ranked: list[RankedHistory] = []
        for record in self.records:
            fitted = self.fit_returns(record, recipe)
            facets = {selection_facet(call, record.worker_outcome) for call in fitted.returns
                      if tool_effect(call.tool) in self.question.effects}
            terms = seen_terms[record.record_id]
            lexical = sum(log(1 + len(self.records) / frequencies[word]) for word in sorted(terms))
            if not self.question.broad and self.question.terms and not terms:
                continue
            if self.question.latest_attempt and self.question.effects and not facets:
                continue
            if not facets and not terms and not (self.question.broad and record.verification):
                continue
            ranked.append(RankedHistory(lexical * recipe.text_weight, record.observed_at, record.record_id,
                                        fitted, frozenset(facets)))
        remaining = list(ranked)
        if self.question.latest_attempt and remaining:
            latest = max(row.observed_at for row in remaining)
            remaining = [row for row in remaining if row.observed_at == latest]
        covered: set[tuple[Effect, str]] = set()
        selected: list[RankedHistory] = []
        while remaining and len(selected) < recipe.records:
            choices = [RankedHistory(row.score + recipe.coverage_weight * len(row.facets - covered), row.observed_at,
                                     row.record_id, row.record, row.facets) for row in remaining]
            best = max(choices)
            remaining = [row for row in remaining if row.record_id != best.record_id and row.record.run_id != best.record.run_id]
            covered.update(best.facets)
            selected.append(RankedHistory(0, best.observed_at, best.record_id, best.record, best.facets))
            if self.question.compare_current and self.question.effects <= {effect for effect, _ in covered}:
                # When reconciling a current report, older tasks sharing only the
                # same nouns are tempting but misleading evidence of new progress.
                matched = seen_terms[best.record_id]
                remaining = [row for row in remaining if row.observed_at >= best.observed_at
                             or not seen_terms[row.record_id] < matched]
        records = tuple(row.record for row in sorted(selected))
        return MinecraftHistorySelection(source_id=self.source_id, query=self.query, recipe=recipe,
            records=records, available_records=len(self.records))

    def fit_returns(self, record: MinecraftHistoryRecord, recipe: MinecraftHistoryRecipe) -> MinecraftHistoryRecord:
        returns: list[RankedReturn] = []
        for index, call in enumerate(record.returns):
            effect = tool_effect(call.tool)
            score = 5 * int(effect in self.question.effects)
            matches = self.question.terms.intersection(distinctive_terms(call.facts))
            score += len(matches)
            if call.tool == "minecraft_inspect_block" and Effect.Build in self.question.effects:
                score += 4
            if "body_busy" in call.facts:
                score -= 4
            if call.tool == "minecraft_observe" and "inventory " in call.facts:
                score += 1
            returns.append(RankedReturn(score, index, selection_facet(call, record.worker_outcome), matches))
        # Cover success and failure for each requested operation first. A second
        # relevant result (e.g. the outward trip before the return home) is more
        # informative than an unrelated operation from the same job.
        ordered = sorted(returns, reverse=True)
        retained: set[int] = set()
        covered: set[tuple[Effect, str]] = set()
        for row in ordered:
            if self.question.effects and row.facet[0] not in self.question.effects:
                continue
            if row.facet in covered:
                continue
            covered.add(row.facet)
            retained.add(row.index)
            if len(retained) == recipe.returns_per_record:
                break
        # Repeated mentions of one object (e.g. every inventory delta) should
        # not crowd out newer steps in the sequence after that object is covered.
        covered_terms: set[str] = set()
        for row in ordered:
            if row.index in retained:
                covered_terms.update(row.matches)
        while len(retained) < min(recipe.returns_per_record, len(ordered)):
            choices = [RankedReturn(row.score - len(row.matches & covered_terms), row.index,
                                    row.facet, row.matches) for row in ordered if row.index not in retained]
            best = max(choices)
            retained.add(best.index)
            covered_terms.update(best.matches)
        calls = tuple(HistoricalReturn(call_id=call.call_id, tool=call.tool, facts=evidence_excerpt(call.facts, 230))
                      for index, call in enumerate(record.returns) if index in retained)
        return MinecraftHistoryRecord(record_id=record.record_id, observed_at=record.observed_at, run_id=record.run_id,
            summary=evidence_excerpt(record.summary, 300), worker_outcome=record.worker_outcome,
            verification=evidence_excerpt(record.verification, 400),
            returns=calls, omitted_returns=len(record.returns) - len(calls))


def select_minecraft_history(view: Snapshot, source_id: int,
                             permitted_runs: frozenset[str] | None = None) -> MinecraftHistorySelection | None:
    captured = MinecraftHistoryInput.capture(view, source_id)
    if captured is None or not captured.records:
        return None
    if permitted_runs is not None:
        rows = tuple(row for row in captured.records if row.run_id in permitted_runs)
        if not rows:
            return None
        captured.records = rows
    selected = captured.select(load_yaml(RECIPE, MinecraftHistoryRecipe))
    return selected if selected.records else None
