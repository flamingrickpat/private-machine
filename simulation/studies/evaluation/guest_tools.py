"""Read evidence and traverse typed links without reopening the character store."""

from __future__ import annotations

from fastmcp import FastMCP

from pm.memory.bash_view import MemoryBashEnvironment
from pm.memory.references import referenced_ids
from pm.memory.store_tools import MemoryTools
from pm.records.graph_records import GraphEdge


class GuestReads(MemoryTools):
    """Expose only the frozen records that also back the guest's virtual files."""

    def ghost_get(self, knoxel_id: int) -> str:
        """Read a record in the historical view."""
        if knoxel_id not in self.environment.records:
            return f"Source {knoxel_id} is unavailable in this historical view."
        return super().ghost_get(knoxel_id)

    def ghost_gwt(self, tick_id: int) -> str:
        """Read a global workspace broadcast in the historical view."""
        if tick_id not in self.environment.turns:
            return f"Workspace tick {tick_id} is unavailable in this historical view."
        return super().ghost_gwt(tick_id)

    def ghost_sources(self, knoxel_id: int, offset: int = 0) -> str:
        """Trace visible typed references, eight excerpts per page. Fetch full records with ghost_get."""
        records = self.environment.records
        if knoxel_id not in records:
            return self.ghost_get(knoxel_id)
        if offset < 0:
            return "Use a nonnegative offset."
        seen = {knoxel_id}
        pending = [knoxel_id]
        while pending:
            record = records[pending.pop()]
            for key in referenced_ids(record):
                if key in records and key not in seen:
                    seen.add(key)
                    pending.append(key)
        ids = sorted(seen - {knoxel_id})
        page = [
            f"Source {key} ({records[key].type.value}): {records[key].content[:240]}"
            for key in ids[offset : offset + 8]
        ]
        if offset + 8 < len(ids):
            page.append(f"More sources: ghost_ghost_sources({knoxel_id}, offset={offset + 8}).")
        return "\n".join(page) or "No visible sources at this offset."

    def ghost_neighbors(self, knoxel_id: int, direction: str = "both", offset: int = 0) -> str:
        """Read visible graph edges in either direction (incoming, outgoing, both), eight per page."""
        records = self.environment.records
        if knoxel_id not in records:
            return self.ghost_get(knoxel_id)
        if offset < 0 or direction not in ("incoming", "outgoing", "both"):
            return "Use a nonnegative offset and a direction of incoming, outgoing or both."
        edges: list[GraphEdge] = []
        for edge in records.values():
            if not isinstance(edge, GraphEdge) or edge.source_id not in records or edge.target_id not in records:
                continue
            if (direction != "incoming" and edge.source_id == knoxel_id) or (
                direction != "outgoing" and edge.target_id == knoxel_id
            ):
                edges.append(edge)
        page = [
            f"Source {e.id}: {e.source_id} --{e.label}--> {e.target_id}\n{e.fact_text}"
            for e in edges[offset : offset + 8]
        ]
        if offset + 8 < len(edges):
            page.append(
                f"More relations: ghost_ghost_neighbors({knoxel_id}, direction='{direction}', offset={offset + 8})."
            )
        return "\n".join(page) or "No visible relations at this offset."


def build_guest_mcp(environment: MemoryBashEnvironment) -> FastMCP:
    """Register only reads. Do not mount a live memory session or any write tool."""
    tools = GuestReads(environment)
    server = FastMCP("ghost")
    server.tool(tools.ghost_get)
    server.tool(tools.ghost_search)
    server.tool(tools.ghost_gwt)
    server.tool(tools.ghost_sources)
    server.tool(tools.ghost_neighbors)
    return server
