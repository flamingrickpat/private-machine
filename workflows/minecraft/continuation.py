"""Refresh private companion context at the local actor's MCP response boundary.

The host runs a sustained pm-coder session. It supplies the original persona
once and keeps tool responses in the conversation. Show each later activity
at most once. Neither the upstream Minecraft transport nor the journal sees
these additions. Standalone assistant gateways use their own frozen grant.
"""

from __future__ import annotations

import asyncio
from threading import Lock

from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from mcp.types import CallToolRequestParams, TextContent

from pm import vclock
from pm.context_render.recent_experience import RecentExperience, recent_experience
from pm.memory.store import MemoryStore
from workflows.minecraft.persona import MinecraftPersona


class ActorUpdates(Middleware):
    """Own the persona grant and already displayed IDs for one local body worker."""

    def __init__(self, store: MemoryStore | None, opening: MinecraftPersona) -> None:
        if store is None:
            raise RuntimeError(
                "A Minecraft actor requires its companion's memory store."
            )
        self.store = store
        self._lock = Lock()
        self.begin_session(opening)

    def begin_session(self, opening: MinecraftPersona) -> None:
        """A replacement pm-coder session receives its own newly captured persona."""
        with self._lock:
            self.opening = opening.window
            self.covered = set(
                opening.window.dialogue_ids
                + opening.window.thought_ids
                + opening.opening_activity_ids
            )

    def next_update(self) -> RecentExperience:
        """Take one snapshot per continuation, preserving the original audience and scope."""
        with self._lock:
            with self.store.lock:
                view = self.store.snapshot(capture=False)
                now = vclock.utcnow()
            request = self.opening.request.model_copy(
                update={  # pm-lint: allow PM005 -- refresh only the world clock
                    "as_of_utc": now,
                }
            )
            update = recent_experience(view, request, excluded_ids=self.covered)
            self.covered.update(update.record_ids)
            return update

    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        """Use FastMCP's response hook after the actual call and all journaling.

        pm-coder's MCP client prefers structured content over text siblings.
        For a new update send the original result, including any pixels, and
        a distinct private text block on the local actor's content channel.
        """
        result = await call_next(context)
        if result.is_error:
            return result
        update = await asyncio.to_thread(
            self.next_update  # pm-lint: allow PM003 -- keep SQLite reads off FastMCP's event loop
        )
        if not update.text:
            return result
        addition = TextContent(type="text", text=update.text)
        return ToolResult(content=[*result.content, addition], meta=result.meta)
