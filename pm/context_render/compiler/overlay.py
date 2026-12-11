"""Apply a sparse operator edit to the selectable parts of a resolved prompt.

The bundle owner checks the result against the repository's tunable declarations.
Source keys in a removal path name a declaration. They never address a list by
position, which would let an older patch silently modify a different source.
"""
from __future__ import annotations

from decimal import Decimal

from pydantic import Field
from pm.context_render.compiler.contracts import CompilerRecord, ParameterReceipt, ResolvedSpec, SelectionParameters, SourcePolicy


def selection_receipts(base: ResolvedSpec, selection: SelectionParameters) -> tuple[ParameterReceipt, ...]:
    """Resolve the declared global packing controls for a sparse edit, in original YAML order."""
    settings = {
        "candidate_cap": (base.params.candidate_cap, selection.candidate_cap),
        "minimum_score": (base.params.minimum_score, selection.minimum_score),
        "lexical_weight": (base.params.lexical_weight, selection.lexical_weight),
        "salience_weight": (base.params.salience_weight, selection.salience_weight),
    }
    for name, (original, edited) in settings.items():
        if edited != original and name not in base.tunables:
            raise ValueError(f"{name} is fixed by the base prompt.")

    receipts: list[ParameterReceipt] = []
    for declaration in base.declarations:
        name = declaration.name
        if name not in base.tunables:
            receipts.append(declaration)
            continue
        _, value = settings[name]
        if not declaration.tune or value is None:
            raise ValueError(f"{name} cannot be set to {value} by an overlay.")
        lower = declaration.domain_min
        upper = declaration.domain_max
        if (lower is not None and value < lower) or (upper is not None and value > upper):
            raise ValueError(f"{name}={value} exceeds its spec domain [{lower}, {upper}].")
        if lower is not None and declaration.domain_step is not None:
            distance = Decimal(str(value)) - Decimal(str(lower))
            if distance % Decimal(str(declaration.domain_step)):
                raise ValueError(f"{name}={value} is outside the declared parameter grid.")
        receipts.append(declaration.model_copy(update={"resolved": value}))  # pm-lint: allow PM005 -- preserve the authored declaration and its bounds
    return tuple(receipts)


class PackingEdits(CompilerRecord):
    candidate_cap: int | None = Field(default=None, ge=0)
    lexical_weight: float | None = Field(default=None, ge=0)
    salience_weight: float | None = Field(default=None, ge=0)
    minimum_score: float | None = None


class SourceEdits(CompilerRecord):
    cap: int | None = Field(default=None, ge=0)
    weight: float | None = Field(default=None, ge=0)
    cluster_cap: int | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, ge=0)


class SparseOverlay(CompilerRecord):
    """Only these paths may appear in an operator's YAML overlay."""

    params: PackingEdits = PackingEdits()
    sources: dict[str, SourceEdits] = Field(default_factory=dict[str, SourceEdits])  # pm-lint: allow PM004 -- updates by declared source name
    blocks: dict[str, str] = Field(default_factory=dict[str, str])  # pm-lint: allow PM004 -- replacement literal by existing block name
    remove_paths: tuple[str, ...] = ()

    def apply(self, base: ResolvedSpec) -> ResolvedSpec:
        params = base.params
        limits = self.params.model_dump(exclude_none=True)  # pm-lint: allow PM007 -- only assigned, schema-checked overlay fields
        params = params.model_copy(update=limits)
        policies = {policy.source: policy for policy in base.sources}
        for source, edit in self.sources.items():
            if source not in base.layout:
                raise ValueError(f"No source {source!r} exists in this layout.")
            updates = edit.model_dump(exclude_none=True)  # pm-lint: allow PM007 -- only assigned, schema-checked source fields
            policy = policies.get(source, SourcePolicy(source=source))
            policies[source] = policy.model_copy(update=updates)
        for path in self.remove_paths:
            if path == "/params/minimum_score":
                if params.minimum_score is None or self.params.minimum_score is not None:
                    raise ValueError(f"Missing or simultaneously assigned optional value {path}.")
                params = params.model_copy(update={"minimum_score": None})  # pm-lint: allow PM005 -- reset the optional threshold
                continue
            match path.split("/"):
                case ["", "sources", source, ("cap" | "cluster_cap" | "max_tokens") as limit] if source in policies:
                    policy = policies[source]
                    edit = self.sources.get(source)
                    if edit is not None and limit in edit.model_dump(exclude_none=True):  # pm-lint: allow PM007 -- compare against assigned patch fields
                        raise ValueError(f"Cannot set and remove {path} in one patch.")
                    value = {"cap": policy.cap, "cluster_cap": policy.cluster_cap, "max_tokens": policy.max_tokens}[limit]
                    if value is None:
                        raise ValueError(f"Missing optional value {path}.")
                    policies[source] = policy.model_copy(update={limit: None})  # pm-lint: allow PM005 -- reset the checked optional limit
                case _:
                    raise ValueError(f"Unknown or protected removal path {path!r}.")
        known_blocks = {block.source for block in base.instructions}
        if set(self.blocks) - known_blocks or any(not text.strip() for text in self.blocks.values()):
            raise ValueError("An overlay requires nonempty text and existing instruction blocks.")
        blocks = tuple(block.model_copy(update={"text": self.blocks[block.source]})  # pm-lint: allow PM005 -- replace only the approved literal
                       if block.source in self.blocks else block for block in base.instructions)
        return base.model_copy(update={"params": params, "sources": tuple(policies.values()),  # pm-lint: allow PM005 -- resolved edits to the immutable spec
                                       "instructions": blocks, "declarations": selection_receipts(base, params)})
