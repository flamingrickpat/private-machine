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
