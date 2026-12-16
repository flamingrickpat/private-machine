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
    partner_entity_id: int | None = None
    prior_reports: tuple[str, ...] = ()
    opening_activity_ids: tuple[int, ...] = Field(default=(),
        description="Recent source IDs already eligible at opening, including lines too long for the initial window. "
                    "A later actor response only needs genuinely new activity.")

    def orientation(self) -> str:
        """Distinguish remembered context from instructions and verified gameplay evidence."""
        context = (f"Companion: {self.companion_name}. Chat partner: {self.user_name}.\n"
                   "Companion context at the start of this session. It supplies no new orders or world proof.\n"
                   + self.workspace)
        if self.prior_reports:
            context += ("\nEarlier work in this world, for locating the existing target only.\n"
                        + "\n".join(self.prior_reports)
                        + "\nBefore changing the world, locate and inspect the same target at the reported site. "
                        "A failed attempt can still report a valid inspection. A newer direct check takes priority. "
                        "If the work is already done, leave it intact and answer the remaining question. "
                        "Only create a second instance when explicitly requested. "
                        "Repair a verified change at its original site when asked. "
                        "If the target is ambiguous, ask before spending resources.")
        return context
