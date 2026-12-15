"""The immutable companion context delivered to one Minecraft session."""

from pydantic import BaseModel, ConfigDict, Field

from pm.context_render.window import WindowReceipt


class MinecraftPersona(BaseModel):
    """Keep provenance separate from the single rendered copy of the conversation and thoughts."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    companion_name: str
    user_name: str
    character_card: str
    workspace: str = Field(description="Workflow memories, current public exchange and marked private activity.")
    window: WindowReceipt
    opening_activity_ids: tuple[int, ...] = Field(default=(),
        description="Recent source IDs already eligible at opening, including lines too long for the initial window. "
                    "A later actor response only needs genuinely new activity.")

    def orientation(self) -> str:
        """Distinguish remembered context from instructions and verified gameplay evidence."""
        return (f"Companion: {self.companion_name}. Chat partner: {self.user_name}.\n"
                "Companion context at the start of this session. It supplies no new orders or world proof.\n"
                + self.workspace)
