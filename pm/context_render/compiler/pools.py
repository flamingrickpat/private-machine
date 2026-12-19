"""Resolve declared source pools over the authorized native capture.

Parent references read an eligible population before its ranking or packing.
An item can belong to multiple union members. The first visible layout lane
owns its display and the complete membership list survives in the trace.
"""
from __future__ import annotations

from pm.context_render.compiler.contracts import BuildSnapshot, Candidate, PoolRecipe, ResolvedSpec, TaskContract
from pm.context_render.compiler.eligibility import matches, validate_predicate


def order_pools(recipes: tuple[PoolRecipe,...], contract: TaskContract) -> tuple[PoolRecipe,...]:
    pending = list(recipes)
    ordered: list[PoolRecipe] = []
    available: set[str] = set()
    names = {recipe.name for recipe in recipes}
    if len(names) != len(recipes) or names.intersection(contract.required_sources):
        raise ValueError("Pool names must be distinct from each other and from required sources.")
    native = set(contract.optional_sources)
    for recipe in recipes:
        if bool(recipe.parents) == bool(recipe.origins) or set(recipe.origins) - native or set(recipe.parents) - names:
            raise ValueError(f"{recipe.name}: invalid, unresolved or unauthorized source-pool binding.")
        if recipe.predicate is not None:
            validate_predicate(recipe.predicate)
    while pending:
        progress = False
        for recipe in tuple(pending):
            if set(recipe.parents) <= available:
                ordered.append(recipe)
                pending.remove(recipe)
                available.add(recipe.name)
                progress = True
        if not progress:
            raise ValueError(f"Cyclic source pools: {[p.name for p in pending]}.")
    return tuple(ordered)


def project_pools(spec: ResolvedSpec, snapshot: BuildSnapshot) -> BuildSnapshot:
    conditional = [frame for frame in spec.frames if frame.when is not None]
    if not spec.pools and not conditional:
        return snapshot
    flags = {flag.name:flag.value for flag in snapshot.conditions}
    disabled: set[str] = set()
    for frame in conditional:
        assert frame.when is not None
        if not flags[frame.when]:
            disabled.update(seg.value for seg in frame.segments if seg.kind=="source")
    projected: list[Candidate] = []
    records = {r.identity.key.record_id:r for r in snapshot.records}
    for candidate in snapshot.candidates:
        origins = set(candidate.membership)
        origins.add(candidate.source)
        memberships: set[str] = set()
        for recipe in spec.pools:
            if not (origins.intersection(recipe.origins) or memberships.intersection(recipe.parents)):
                continue
            envelope = records.get(candidate.record_id) if candidate.record_id is not None else None
            if recipe.predicate is None or matches(recipe.predicate,candidate,snapshot.event_anchor,envelope):
                memberships.add(recipe.name)
        if not spec.pools:
            memberships.add(candidate.source)
        owner = next((name for name in spec.layout if name in memberships and name not in disabled), None)
        if candidate.required and candidate.source in spec.layout:
            owner = candidate.source
        if candidate.required and (owner is None or owner in disabled):
            raise ValueError(f"{candidate.key}: a source expression cannot hide required evidence.")
        projected.append(candidate.model_copy(update={"source":owner or candidate.source, "pool_eligible":owner is not None,  # pm-lint: allow PM005 -- immutable source-lane projection
            "membership":tuple(sorted(memberships.union(origins)))}))
    return snapshot.model_copy(update={"candidates":tuple(projected)})  # pm-lint: allow PM005 -- virtual pool memberships over the captured universe
