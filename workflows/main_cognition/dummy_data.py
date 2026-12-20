"""Inputs for debugging cognition without running a participant or writing to its home."""

from contextlib import closing
from pathlib import Path
import sqlite3

from pydantic import BaseModel, JsonValue, TypeAdapter

from pm.llm.prompt_encoding import OpenAIMessage, normalize_turns
from pm.llm.prompt_images import restore_prompt_images
from workflows.main_cognition.phases.experience import EXPERIENCE_TASK, ExperienceInput
from pm import dummy_data
from pm.records.cycle_records import StimulusGroup
from pm.records.enums import FeatureType
from pm.records.global_workspace import ShardChange
from pm.records.workspace import SELF_SHARD, ShardKey, WorkspaceItem
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.schemas import Stimulus


def work() -> CycleWork:
    message = dummy_data.feature(6, "Jesse", FeatureType.Dialogue, "message")
    request = CycleRequest(
        run_id="debug-experience", companion_name="Spamuel", user_name="Jesse",
        self_entity_id=1, user_entity_id=2, character_card="Spamuel is Jesse's companion.",
        stimuli=[Stimulus(knoxel_id=message.record_id, source="user_input", text=message.content, entity_id=2)],
    )
    request.records[3] = dummy_data.feature(3, "Spamuel", FeatureType.Thought, "thought")
    request.records[4] = dummy_data.feature(4, "Spamuel", FeatureType.SubjectiveExperience, "feeling")
    request.records[5] = dummy_data.feature(5, "Spamuel", FeatureType.InnerMonologue, "memory")
    request.records[message.record_id] = message
    cycle = CycleWork(request=request, records=request.records)
    cycle.state.mental_state.state_emotions.joy = 0.6
    partner = ShardKey(kind="entity", ref="2")
    cycle.state.stimulus_groups = [StimulusGroup(key=partner, stimulus_ids=[message.record_id])]
    cycle.state.workspace.ensure_shard(partner).tail_ids = [5]
    entered = [WorkspaceItem(record_id=3), WorkspaceItem(record_id=4)]
    cycle.state.workspace.self_shard.items = entered
    cycle.attention.changes = [ShardChange(key=SELF_SHARD, entered=entered)]
    return cycle


class RecordedStory(BaseModel):
    """Provider messages in a pre-compiler Spamuel experience capture."""

    messages: list[OpenAIMessage]


def latest_experience(ghost: Path) -> ExperienceInput:
    """Replay the latest selected input, restoring images for pre-compiler Spamuel runs."""
    database = ghost / "ghost.db" if ghost.is_dir() else ghost
    for captured in dummy_data.recorded_inputs(database, EXPERIENCE_TASK.prompt_id):
        request = ExperienceInput.model_validate_json(captured)
        if request.group == SELF_SHARD:
            return request

    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        # The whole-moment call precedes the group calls in each accepted cycle.
        row = db.execute("""
            SELECT m.invocation, json_extract(c.receipt, '$.tick_id'), p.request
            FROM model_call_instances m
            JOIN prompts p ON p.hash = m.request_hash
            JOIN commits c ON c.id = m.invocation
            WHERE m.agent = 'main_cog' AND m.status IN ('completed','cached')
              AND (json_extract(p.request, '$.messages[#-1].content') LIKE 'What just entered %awareness in this moment:%'
                OR json_extract(p.request, '$.messages[#-2].content') LIKE 'What just entered %awareness in this moment:%')
            ORDER BY json_extract(c.receipt, '$.tick_id') DESC, m.rowid LIMIT 1
        """).fetchone()
        if row is None:
            raise ValueError(f"No captured subjective experience in {database}")
        invocation, tick, raw = row
        owner = db.execute("""
            SELECT id FROM knoxels WHERE json_extract(payload,'$.__type__') = 'Entity'
            AND json_extract(payload,'$.data.content') = 'Spamuel'
        """).fetchone()
        if owner is None:
            raise ValueError(f"Expected an unpacked Spamuel ghost in {database}")
        decoder: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
        document = decoder.validate_json(raw)
        story = RecordedStory.model_validate(restore_prompt_images(db, document))
    return ExperienceInput(invocation_id=invocation, ghost_id=str(owner[0]), tick=tick,
                           group=SELF_SHARD, turns=tuple(normalize_turns(story.messages)))
