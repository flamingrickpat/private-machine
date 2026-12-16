"""Freeze and render the self workspace and selected partner or workflow shards."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from pm.context_render.budget import TokenEstimator, evidence_excerpt
from pm.context_render.images import rendered_image_ids, resolve_media, ImageCatalog
from pm.context_render.prompt import EvidenceDecision, RenderSettings, RenderedPrompt, require_rendered_prompt
from pm.context_render.turns import Content, Role, TemplateValues, Turn, format_content
from pm.records.media import RecordImage, image_ids
from pm.context_render.story import RecordView, ShardLabels, shard_block_text, shard_name, story_shards
from pm.context_render.window import ShardContextWindow
from pm.records.workspace import GlobalWorkspace, ShardKey


@dataclass(frozen=True, slots=True)
class ShardRenderInput:
    key: ShardKey
    name: str
    item_ids: tuple[int, ...]
    tail_ids: tuple[int, ...]
    activation: dict[int, float]  # pm-lint: allow PM004 -- keyed by entity or knoxel identity
    entity_context_ids: frozenset[int]


def select_shards(workspace: GlobalWorkspace, keys: list[ShardKey], *, hidden_tail: set[int],
                  user_id: int, user_name: str, entity_names: dict[int, str]) -> tuple[ShardRenderInput, ...]:  # pm-lint: allow PM004 -- keyed by entity or knoxel identity
    selected: list[ShardRenderInput] = []
    for shard in story_shards(workspace, keys):
        name = shard_name(shard.key, user_entity_id=user_id, user_name=user_name, entity_names=entity_names)
        weights = {item.record_id: item.activation_at_entry for item in shard.items}
        selected.append(ShardRenderInput(shard.key, name, tuple(shard.item_ids()),
            tuple(key for key in shard.tail_ids if key not in hidden_tail),
            weights,  # pm-lint: allow PM005 -- activation indexed by knoxel ID
            frozenset(item.record_id for item in shard.items if item.required_by == "entity_context")))
    return tuple(selected)


def render_shards(shards: tuple[ShardRenderInput, ...], records: dict[int, RecordView],  # pm-lint: allow PM004 -- keyed by entity or knoxel identity
                  selected: frozenset[int], companion: str, template: str, labels: ShardLabels,
                  *, shown_elsewhere: frozenset[int] = frozenset()) -> str:
    """Render only fitted evidence, retaining its source IDs, shard order and chronology."""
    displayed: dict[int, RecordView] = {}  # pm-lint: allow PM004 -- keyed by entity or knoxel identity
    for record_id in selected:
        source = records[record_id].model_copy()
        source.display_content = f"[source {record_id}] " + source.prompt_content()
        displayed[record_id] = source
    blocks: list[str] = []
    emitted: set[int] = set()
    tail_ids = {key for shard in shards for key in shard.tail_ids}
    for shard in shards:
        items = [key for key in shard.item_ids if key in selected and key not in emitted and key not in tail_ids]
        tails = [key for key in shard.tail_ids if key in selected and key not in emitted]
        emitted.update(items)
        emitted.update(tails)
        elsewhere = not shown_elsewhere.isdisjoint(shard.tail_ids)
        fitted_labels = labels
        if shard.tail_ids and not tails and not elsewhere:
            fitted_labels = labels.model_copy(update={"empty_tail": "(recent records omitted for space)"})  # pm-lint: allow PM005 -- label replacement
        blocks.append(shard_block_text(shard.key, shard.name, companion, displayed, items, tails,  # pm-lint: allow PM005 -- source views indexed by knoxel ID
                                      template=template, labels=fitted_labels, verbatim_tail=elsewhere and not tails))
    return "\n\n".join(blocks)


@dataclass(frozen=True, slots=True)
class ShardTemplateValues:
    character_card: Content | str
    shards: Content | str
    feeling: Content | str
    situational_guidance: Content | str
    new: Content | str

    def field_value(self, name: str) -> Content | str | int | float:
        match name:
            case "character_card":
                return self.character_card
            case "shards":
                return self.shards
            case "feeling":
                return self.feeling
            case "situational_guidance":
                return self.situational_guidance
            case "new":
                return self.new
            case _:
                raise KeyError(f"Unknown ShardTemplateValues field: {name}")


@dataclass(frozen=True, slots=True)
class GuidanceLine:
    """Keep the standalone wording unless this trial shows the same evidence in its receipt."""

    text: str
    receipt_id: int | None = None
    receipt_line: str = ""


@dataclass(frozen=True, slots=True)
class ShardPromptInput:
    operation: str
    companion_name: str
    system: str
    story_template: str
    acknowledgement: str
    shard_template: str
    shard_labels: ShardLabels
    character: str
    feeling: str
    guidance: str | tuple[GuidanceLine, ...]
    new_events: str
    new_ids: frozenset[int]
    records: dict[int, RecordView]  # pm-lint: allow PM004 -- keyed by entity or knoxel identity
    shards: tuple[ShardRenderInput, ...]
    instruction: str = ""
    optional_ceiling: int = 0
    images: tuple[RecordImage, ...] = ()
    window: ShardContextWindow | None = None
    camera_lines: tuple[str, ...] = ()

    def guidance_text(self, displayed: frozenset[int]) -> str:
        """Check the fitted receipt, since a candidate can be omitted or excerpted."""
        if isinstance(self.guidance, str):
            return self.guidance
        lines: list[str] = []
        for line in self.guidance:
            if line.receipt_id is not None and line.receipt_id in displayed:
                receipt = self.records[line.receipt_id]
                if line.receipt_line in receipt.prompt_content():
                    continue
            lines.append(line.text)
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class InstructionEvidence:
    """Only the named evidence slots can shrink. Instructions and output schemas stay literal."""

    values: TemplateValues
    evidence_fields: frozenset[str]
    retained_characters: int

    def field_value(self, name: str) -> Content | str | int | float:
        value = self.values.field_value(name)
        if name in self.evidence_fields and isinstance(value, str):
            return evidence_excerpt(value, self.retained_characters)
        return value


def fit_shard_instruction(template: str, values: TemplateValues, evidence_fields: frozenset[str],
                          images: tuple[RecordImage, ...], settings: RenderSettings) -> str:
    """Reserve room for the workspace when an action template repeats large source records."""
    instruction = format_content(template, values).text
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    retained = len(instruction)
    catalog = ImageCatalog(images)
    while retained:
        turns = resolve_media((Turn(Role.User, instruction),), catalog)
        if estimator.estimate(turns) <= settings.input_ceiling // 2:
            break
        retained //= 2
        instruction = format_content(template, InstructionEvidence(values, evidence_fields, retained)).text
    return instruction


@dataclass(frozen=True, slots=True, order=True)
class RankedStoryRecord:
    negative_priority: float
    record_id: int
    priority: float = field(compare=False)


def shard_prompt_turns(input: ShardPromptInput, selected: frozenset[int]) -> tuple[Turn, ...]:
    separate: frozenset[int] = frozenset(input.window.source_ids) if input.window is not None else frozenset()
    displayed = selected - separate - input.new_ids
    shards = render_shards(input.shards, input.records, displayed, input.companion_name,
                           input.shard_template, input.shard_labels, shown_elsewhere=separate | input.new_ids)
    if input.window is not None and separate:
        shards += "\n\n" + input.window.render()
    story = format_content(input.story_template, ShardTemplateValues(
        character_card=input.character,
        shards=shards,
        feeling=input.feeling,
        situational_guidance=input.guidance_text(displayed),
        new=input.new_events)).text.strip()
    # Keep dated pictures outside the excerpts that shrink when fitting the frame.
    if input.camera_lines:
        story += "\n" + "\n".join(input.camera_lines)
    turns = (Turn(Role.System, input.system), Turn(Role.User, story), Turn(Role.Assistant, input.acknowledgement))
    if input.instruction:
        turns = (*turns, Turn(Role.User, input.instruction))
    resolved = resolve_media(turns, ImageCatalog(input.images))
    if input.camera_lines:
        required = {key for line in input.camera_lines for key in image_ids(line)}
        if not required.issubset(rendered_image_ids(resolved)):
            raise ValueError("A required camera preview is missing from the shard prompt.")
    return resolved


def fit_story_frame(input: ShardPromptInput, settings: RenderSettings) -> ShardPromptInput:
    """Fit the frame before admitting shard records. Keep phase instructions intact."""
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    guidance = input.guidance_text(frozenset())
    retained = max(len(input.character), len(input.feeling), len(guidance), len(input.new_events))
    frame = input
    # Keep the newest speech and thought with their labels. Reduce the recent
    # windows before cutting current events, and never split a disclosure tag.
    recent = input.window
    if recent is not None:
        dialogue = recent.dialogue_tokens
        thoughts = recent.thought_tokens
        while max(dialogue, thoughts) > 256 and estimator.estimate(shard_prompt_turns(frame, frozenset())) > settings.input_ceiling:
            dialogue = min(dialogue, max(256, dialogue // 2))
            thoughts = min(thoughts, max(256, thoughts // 2))
            frame = replace(input, window=recent.fitted(dialogue, thoughts))
    while retained and estimator.estimate(shard_prompt_turns(frame, frozenset())) > settings.input_ceiling:
        retained //= 2
        if isinstance(input.guidance, str):
            fitted_guidance = evidence_excerpt(input.guidance, retained)
        else:
            # Keep each statement with its speaker, scope and citations.
            rows = list(input.guidance)
            remaining = len(guidance)
            while rows and remaining > retained:
                remaining -= len(rows.pop().text) + 1
            fitted_guidance = tuple(rows)
        frame = replace(frame, character=evidence_excerpt(input.character, retained),
                        feeling=evidence_excerpt(input.feeling, retained),
                        guidance=fitted_guidance,
                        new_events=evidence_excerpt(input.new_events, retained))
    return frame


def render_shard_prompt(input: ShardPromptInput, settings: RenderSettings) -> RenderedPrompt:
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    original_ids: set[int] = set(input.window.source_ids) if input.window is not None else set()
    input = fit_story_frame(input, settings)
    recent_ids: set[int] = set(input.window.source_ids) if input.window is not None else set()
    already_present = input.new_ids | recent_ids
    required: set[int] = set()
    priority: dict[int, float] = {}  # pm-lint: allow PM004 -- keyed by entity or knoxel identity
    for shard in input.shards:
        if shard.key.kind == "entity":
            required.update(shard.tail_ids[-2:])
        for position, record_id in enumerate(shard.tail_ids):
            if record_id in already_present:
                continue
            weight = (5 if shard.key.kind == "entity" else 3) + (position + 1) / max(1, len(shard.tail_ids))
            priority[record_id] = max(priority.get(record_id, 0), weight)
        for record_id in shard.item_ids:
            if record_id in already_present:
                continue
            weight = 2 + shard.activation[record_id]
            if record_id in shard.entity_context_ids:
                weight += 2
            priority[record_id] = max(priority.get(record_id, 0), weight)
    required.difference_update(already_present)
    selected: frozenset[int] = frozenset(required)
    limits = shard_prompt_turns(input, selected)
    excerpted: set[int] = set()
    if required and estimator.estimate(limits) > settings.input_ceiling:
        # Preserve both speakers' recent words when whole pinned records would displace the exchange.
        originals = input.records
        retained = max(len(originals[key].prompt_content()) for key in required)
        while retained > 1 and estimator.estimate(limits) > settings.input_ceiling:
            retained = max(1, retained // 2)
            records = originals.copy()
            for key in required:
                if len(originals[key].prompt_content()) > retained:
                    excerpted.add(key)
                    record = originals[key].model_copy()
                    record.display_content = evidence_excerpt(record.prompt_content(), retained)
                    records[key] = record
            input = replace(input, records=records)
            limits = shard_prompt_turns(input, selected)
    # Live entity tails must still represent the most recent exchange even
    # when the shared window shrinks. Legacy captures allowed pin relaxation.
    relax_pins = input.window is None and bool(required) and estimator.estimate(limits) > settings.input_ceiling
    if relax_pins:
        selected = selected.difference(required)
        limits = shard_prompt_turns(input, selected)
    require_rendered_prompt(input.operation, limits, settings)
    ranked = sorted(RankedStoryRecord(-score, record_id, score) for record_id, score in priority.items())
    if relax_pins:
        ranked = [item for item in ranked if item.record_id in required] + [
            item for item in ranked if item.record_id not in required]
    decisions = [EvidenceDecision(record_id, priority.get(record_id, 0), True,
                                  "latest partner dialogue excerpt" if record_id in excerpted else "latest partner dialogue")
                 for record_id in sorted(selected)]
    for record_id in sorted(original_ids - priority.keys()):
        included = record_id in recent_ids
        decisions.append(EvidenceDecision(record_id, 7, included,
            "recent shard context" if included else "recent context shortened to fit the model"))
    full: set[ShardKey] = set()
    for ranked_record in ranked:
        record_id = ranked_record.record_id
        if record_id in selected:
            continue
        conversations = {shard.key for shard in input.shards
                         if shard.key.kind == "entity" and record_id in shard.tail_ids}
        if conversations.intersection(full):
            decisions.append(EvidenceDecision(record_id, ranked_record.priority, False, "older than dialogue cutoff"))
            continue
        trial = selected | {record_id}
        limit = min(settings.input_ceiling, input.optional_ceiling or settings.input_ceiling)
        included = estimator.estimate(shard_prompt_turns(input, trial)) <= limit
        if included:
            selected = trial
        else:
            full.update(conversations)
        decisions.append(EvidenceDecision(record_id, ranked_record.priority, included,
                                          "workspace salience" if included else "workspace budget"))
    groups = ("workspace evidence pins relaxed",) if relax_pins or excerpted else ()
    rendered = require_rendered_prompt(input.operation, shard_prompt_turns(input, selected), settings,
                                      tuple(decisions), selected_groups=groups)
    return replace(rendered, required_source_ids=tuple(sorted(((required & selected) - excerpted) | recent_ids)))
