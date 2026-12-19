"""Expand only along authorized captured edges within the frozen source population."""
from __future__ import annotations

from collections import deque

from pm.context_render.compiler.contracts import BuildSnapshot, ExpansionDirection, ExpansionPath, GraphExpansion


def expand_neighbors(snapshot: BuildSnapshot, spec: GraphExpansion, authorized_keys: frozenset[str]) -> tuple[ExpansionPath, ...]:
    seeds = [c.key for c in snapshot.candidates if c.source in spec.seed_sources and c.key in authorized_keys]
    eligible = {c.key for c in snapshot.candidates if c.source == spec.target_source and c.key in authorized_keys}
    paths: list[ExpansionPath] = []
    seen_targets: set[str] = set()
    for seed in sorted(seeds):
        reached = {seed}
        pending = deque([ExpansionPath(target_key=seed, seed_key=seed, edges=())])
        seed_count = 0
        while pending and seed_count < spec.per_anchor_cap and len(paths) < spec.total_cap:
            path = pending.popleft()
            if len(path.edges) == spec.hops:
                continue
            for edge in snapshot.edges:
                if edge.kind not in spec.edge_kinds:
                    continue
                origin, destination = edge.head, edge.tail
                if spec.direction is ExpansionDirection.Incoming:
                    origin, destination = edge.tail, edge.head
                if origin != path.target_key or destination not in eligible or destination in reached:
                    continue
                reached.add(destination)
                step = ExpansionPath(target_key=destination, seed_key=seed, edges=path.edges + (edge,))
                pending.append(step)
                if destination in seen_targets:
                    continue
                seen_targets.add(destination)
                paths.append(step)
                seed_count += 1
                if seed_count == spec.per_anchor_cap or len(paths) == spec.total_cap:
                    break
    return tuple(paths)
