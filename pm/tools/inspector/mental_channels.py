"""Describe every numeric FullMentalState channel and read its *recorded* cycle value.

The Pydantic JSON schema is the source of labels, vector positions and bounds.
Read the persisted JSON with its original field presence. Constructing a fresh
FullMentalState would fill defaults for groups missing from historical cycles.
"""

from functools import cache

from pydantic import BaseModel, Field, RootModel

from pm.records.mental_state import FullMentalState, VectorModelRelationshipEntityID


class MentalChannel(BaseModel, frozen=True):
    group: str
    axis: str
    label: str
    description: str
    position: int
    minimum: float
    maximum: float


class AxisSchema(BaseModel):
    title: str
    description: str = ""
    vector_position: int
    minimum: float | None = None
    maximum: float | None = None


class GroupSchema(BaseModel):
    properties: dict[str, AxisSchema]  # pm-lint: allow PM004 -- axis names in Pydantic's JSON schema


class GroupReference(BaseModel):
    ref: str | None = Field(default=None, alias="$ref")


class StateProperty(GroupReference):
    any_of: list[GroupReference] = Field(default_factory=list[GroupReference], alias="anyOf")

    def definition(self) -> str:
        # A nullable group is stored as an anyOf containing the reference and null.
        refs = [item.ref for item in (self, *self.any_of) if item.ref is not None]
        if len(refs) != 1 or not refs[0].startswith("#/$defs/"):
            raise ValueError(f"Expected one FullMentalState group definition, received {refs}.")
        return refs[0].removeprefix("#/$defs/")


class StateSchema(BaseModel):
    definitions: dict[str, GroupSchema] = Field(alias="$defs")  # pm-lint: allow PM004 -- definition names in Pydantic's JSON schema
    properties: dict[str, StateProperty]  # pm-lint: allow PM004 -- declared FullMentalState group IDs


@cache
def mental_channels() -> tuple[MentalChannel, ...]:
    """Keep the same ordered catalog across requests for one loaded runtime schema."""
    schema = StateSchema.model_validate(FullMentalState.model_json_schema())
    channels: list[MentalChannel] = []
    for group_id, reference in schema.properties.items():
        group = schema.definitions[reference.definition()]
        for axis_id, axis in group.properties.items():
            if axis.vector_position == VectorModelRelationshipEntityID:
                continue  # This is the referent of a measurement, never a measured value.
            if axis.minimum is None or axis.maximum is None:
                raise ValueError(f"Missing declared bounds for {group_id}.{axis_id}.")
            channels.append(MentalChannel(group=group_id, axis=axis_id, label=axis.title,
                description=axis.description, position=axis.vector_position, minimum=axis.minimum, maximum=axis.maximum))
    return tuple(channels)


class RecordedState(RootModel[dict[str, dict[str, float | int | None] | None]]):  # pm-lint: allow PM004 -- persisted group IDs and axis names
    def values(self, channels: tuple[MentalChannel, ...]) -> list[float | None]:
        readings: list[float | None] = []
        for channel in channels:
            group = self.root.get(channel.group)
            readings.append(group.get(channel.axis) if group is not None else None)
        return readings

    def relationship_entity(self) -> int | None:
        relationship = self.root.get("state_relationship")
        entity_id = relationship.get("entity_id") if relationship else None
        if entity_id is None or entity_id == 0:
            return None
        if int(entity_id) != entity_id:
            raise ValueError(f"Relationship entity ID in the cycle must be integral, received {entity_id}.")
        return int(entity_id)
