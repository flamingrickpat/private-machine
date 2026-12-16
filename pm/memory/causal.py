"""Immutable transaction history and the accepted recovery projection.

Main cognition admits input transactions. Explicit recovery roots retain durable
input and control receipts without admitting speculative dependencies. An approved
action can add results only when its inputs belong to accepted history.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue


def public_acknowledgement_id(reply_id: int) -> str:
    """Return the stable commit ID of delivery for a public reply."""
    return f"public-ack:{reply_id}"


@dataclass(frozen=True, slots=True)
class PublishedReply:
    """Link the utterance to the receipt that it reached public delivery."""

    reply_id: int
    publication_commit_id: str
    acknowledgement_commit_id: str


class SubTick(BaseModel):
    """One accepted auxiliary turn on the main workspace it actually read.

    An inner GWT turn still needs a unique physical tick. Its main basis
    and turn number here survive subsequent projections and checkpointing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    basis_tick: int = Field(ge=0, description="Frozen main guidance tick, or zero before the first main turn.")
    number: int = Field(ge=1, description="Accepted auxiliary turn number shared by all loops on this basis.")


class Transaction(BaseModel):
    """Keep exact input IDs and atomic effects of one durable commit.

    Dependencies name transactions, not structural record links. A main commit
    admits its dependency closure. Other commits need an accepted authority.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    commit_id: str
    sequence: int
    thread_name: str = "main_cognition"
    input_ids: tuple[int, ...] = ()
    dependencies: tuple[str, ...] = ()
    created_ids: tuple[int, ...] = ()
    superseded_ids: tuple[int, ...] = ()
    tombstone_ids: tuple[int, ...] = ()
    lifecycle: dict[int, dict] = Field(default_factory=dict)
    runs: dict[str, dict] = Field(default_factory=dict)
    consolidations: dict[str, dict] = Field(default_factory=dict)
    tick_id: int
    subtick: SubTick | None = Field(default=None, description="Auxiliary turn, including its derived output commits.")
    main: bool = False
    recovery_root: bool = Field(default=False, description="Retain an append-only input or control receipt independently of a main cycle.")
    authority: str | None = None
    authority_record_id: int | None = None
    baseline_authority: bool = False
    manifest: dict[  # pm-lint: allow PM004 -- checkpoint metadata by workflow-defined field name
        str, object  # pm-lint: allow PM002 -- each workflow owns its wire values, including native ID maps before serialization
    ] = Field(default_factory=dict[str, object])

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore Pydantic's pickle payload and absent legacy admission fields.

        The opaque mapping is the external Pydantic serialization contract.
        Old transactions remain ordinary branches without a recovery marker.
        """
        fields = state["__dict__"]
        fields.setdefault("thread_name", "main_cognition")
        fields.setdefault("authority_record_id", None)
        fields.setdefault("baseline_authority", False)
        fields.setdefault("recovery_root", False)
        fields.setdefault("subtick", None)
        super().__setstate__(state)


@dataclass(slots=True)
class SubTickIndex:
    """Track visible auxiliary turns without scanning the journal on every write.

    The store rebuilds this index when installing a projection. An accepted
    step and its derived output can occur in different physical GWT ticks.
    """

    by_basis: dict[int, int] = field(default_factory=dict[int, int])  # pm-lint: allow PM004 -- highest turn per main basis tick
    current_basis: int | None = None
    by_source: dict[int, SubTick] = field(default_factory=dict[int, SubTick])  # pm-lint: allow PM004 -- auxiliary turn by knoxel ID

    def observe(self, transaction: Transaction) -> None:
        """Advance only when a whole transaction becomes visible."""
        if transaction.main:
            self.current_basis = max(self.current_basis or 0, transaction.tick_id)
        step = transaction.subtick
        if step is None:
            return
        self.by_basis[step.basis_tick] = max(step.number, self.by_basis.get(step.basis_tick, 0))
        for source_id in transaction.created_ids:
            self.by_source[source_id] = step


@dataclass(slots=True)
class LedgerMembership:
    """Historical records, current heads, cycle IDs and lifecycle overlays for one branch selection."""

    record_ids: tuple[int, ...]
    head_ids: set[int]
    ticks: set[int]
    lifecycle: dict[int, dict[str, JsonValue]]  # pm-lint: allow PM004 -- record metadata changes indexed by ID and field
    lifecycle_sequences: dict[int, int]  # pm-lint: allow PM004 -- latest applied lifecycle sequence by record ID


class CausalHistory(BaseModel):
    """Retain the import baseline and all later transaction branches.

    Legacy checkpoints become explicit baselines. Their missing past versions
    cannot be recovered. Sequence numbers never establish acceptance alone.
    """

    model_config = ConfigDict(extra="forbid")
    baseline_ids: tuple[int, ...] = ()
    baseline_ticks: tuple[int, ...] = ()
    baseline_runs: dict[str, dict] = Field(default_factory=dict)
    baseline_consolidations: dict[str, dict] = Field(default_factory=dict)
    baseline_commit_ids: tuple[str, ...] = ()
    transactions: dict[str, Transaction] = Field(default_factory=dict)

    def __setstate__(self, state):
        """Keep trusted earlier causal checkpoints readable after this addition."""
        super().__setstate__(state)
        self.__dict__.setdefault("baseline_commit_ids", ())

    def published_replies(self) -> list[PublishedReply]:
        """Read delivery evidence from the same receipts used by existing checkpoints."""
        replies: list[PublishedReply] = []
        for receipt in self.transactions.values():
            reply_id = receipt.authority_record_id
            if reply_id is None or receipt.authority is None:
                continue
            logical_id = receipt.manifest.get("logical_commit_id", receipt.commit_id)
            if logical_id != public_acknowledgement_id(reply_id):
                continue
            publication = self.transactions[receipt.authority]
            if publication.manifest.get("kind") != "public_reply":
                continue
            if reply_id not in publication.created_ids or receipt.lifecycle[reply_id]["publication_status"] != "published":
                raise ValueError(f"Invalid public delivery receipt {receipt.commit_id!r} for record {reply_id}.")
            replies.append(PublishedReply(reply_id, publication.commit_id, receipt.commit_id))
        return replies

    def accepted(self) -> set[str]:
        """Compute accepted transactions or raise for a broken causal graph.

        The graph uses commit order. Reject forward links and missing inputs
        instead of treating incomplete evidence as accepted history.
        """
        baseline_ids = set(self.baseline_ids)
        accepted: set[str] = set()
        sequences = [item.sequence for item in self.transactions.values()]
        if len(set(sequences)) != len(sequences) or any(value < 1 for value in sequences):
            raise ValueError("Transaction sequences must be positive and unique.")
        for transaction in self.transactions.values():
            if transaction.recovery_root and (
                transaction.main or transaction.superseded_ids or transaction.tombstone_ids
                or transaction.lifecycle or transaction.runs or transaction.consolidations
                or transaction.manifest.get("gwt")
            ):
                raise ValueError("A recovery root must only append input or control records.")
            if transaction.baseline_authority and transaction.authority_record_id not in baseline_ids:
                raise ValueError("A baseline action authority must identify an imported record.")
            for dependency in (*transaction.dependencies, *([transaction.authority] if transaction.authority else [])):
                parent = self.transactions.get(dependency)
                if parent is None or parent.sequence >= transaction.sequence:
                    raise ValueError(f"Invalid causal dependency {dependency!r} in {transaction.commit_id!r}.")

        publications = self.published_replies()
        published_by_ack = {item.acknowledgement_commit_id: item.publication_commit_id
                            for item in publications}
        deliveries = {publication: self.transactions[ack] for ack, publication in published_by_ack.items()}
        restarts = [item.sequence for item in self.transactions.values()
                    if item.manifest.get("operation") == "discard_on_restart"]
        expanded: set[str] = set()

        def admit(commit_id: str) -> None:
            pending = [commit_id]
            while pending:
                key = pending.pop()
                if key in expanded:
                    continue
                expanded.add(key)
                transaction = self.transactions[key]
                accepted.add(key)
                if key in published_by_ack:
                    accepted.add(published_by_ack[key])
                    continue
                # Older journals can cite the publisher directly when reading
                # a retained observation after restart. Follow its delivery on
                # that edge only. A pre-restart read can still admit the draft.
                for parent in (*transaction.dependencies, *([transaction.authority] if transaction.authority else [])):
                    delivery = deliveries.get(parent)
                    if delivery is not None and any(delivery.sequence < restart < transaction.sequence
                                                    for restart in restarts):
                        pending.append(delivery.commit_id)
                    else:
                        pending.append(parent)

        for transaction in self.transactions.values():
            if transaction.main:
                admit(transaction.commit_id)
        # Completed background work is its own authority. Reconsolidation and chat import
        # commit outside a workspace slot, so they can never be ``main``; the commit that
        # records their finished consolidation receipt names the commits it finished as
        # dependencies, so admitting it admits that run and no partial one. A run that
        # stopped before its receipt keeps its work unaccepted, as unconfirmed work must.
        for transaction in self.transactions.values():
            if transaction.consolidations:
                admit(transaction.commit_id)
        # Public delivery proves the utterance happened. It does not admit
        # the unfinished private work that the original draft could see.
        delivered_selection_inputs: set[str] = set()
        for publication in publications:
            accepted.add(publication.acknowledgement_commit_id)
            accepted.add(publication.publication_commit_id)
            authority = self.transactions[publication.publication_commit_id].authority
            if authority is not None:
                choice = self.transactions[authority]
                if choice.recovery_root and choice.manifest.get("kind") == "interaction":
                    delivered_selection_inputs.update(choice.dependencies)
        # Main admission can release an older result. The ordered pass then
        # releases its descendants without recursion or a fixed depth limit.
        provisional_inputs: set[str] = set()
        for transaction in sorted(self.transactions.values(), key=lambda item: item.sequence):
            parents = set(transaction.dependencies)
            if transaction.authority is not None:
                parents.add(transaction.authority)
            missing = parents - accepted
            # Acknowledgment persists the answered user input. A crash before
            # the next main turn can still leave its triage provisional. Keep
            # the decision's classification only once every parent is already
            # durable. Never pull in unanswered inboxes or the draft's reads.
            if (not missing and transaction.commit_id in delivered_selection_inputs
                    and transaction.manifest.get("kind") == "input_triage"):
                accepted.add(transaction.commit_id)
            if transaction.commit_id not in accepted:
                unanswered = (not transaction.recovery_root and
                              transaction.manifest.get("kind") in {"stimulus_delivery", "input_triage"})
                if unanswered or missing and missing.issubset(provisional_inputs):
                    # A live worker can read a pending input before it is admitted
                    # to durable history. Its descendants share that boundary.
                    provisional_inputs.add(transaction.commit_id)
            if transaction.recovery_root:
                if missing:
                    if missing.issubset(provisional_inputs):
                        continue
                    raise ValueError(f"Recovery root {transaction.commit_id!r} depends on unaccepted transactions: {sorted(missing)}")
                accepted.add(transaction.commit_id)
            if (transaction.commit_id not in accepted and (transaction.authority in accepted or transaction.baseline_authority)
                    and set(transaction.dependencies).issubset(accepted)):
                accepted.add(transaction.commit_id)
        return accepted

    def record_membership(self, accepted: set[str]) -> LedgerMembership:
        """Apply selected transactions in journal order, including supersessions and tombstones."""
        self.producers()
        public_commits = {item.publication_commit_id for item in self.published_replies()}
        ids: dict[int, None] = dict.fromkeys(self.baseline_ids)  # pm-lint: allow PM004 -- record IDs in insertion order
        heads = set(ids)
        ticks = set(self.baseline_ticks)
        lifecycle: dict[int, dict[str, JsonValue]] = {}  # pm-lint: allow PM004 -- retained metadata changes indexed by record ID and field
        lifecycle_sequences: dict[int, int] = {}  # pm-lint: allow PM004 -- latest applied lifecycle sequence by record ID
        for transaction in self.transactions.values():
            if transaction.commit_id not in accepted:
                continue
            is_published = transaction.commit_id in public_commits
            if not is_published and any(key not in ids for key in transaction.input_ids):
                raise ValueError(f"Missing causal input in {transaction.commit_id!r}.")
            for record_id in transaction.created_ids:
                ids[record_id] = None
            heads.difference_update(transaction.superseded_ids)
            heads.update(transaction.created_ids)
            heads.difference_update(transaction.tombstone_ids)
            for key, fields in transaction.lifecycle.items():
                if is_published and key not in ids:
                    continue
                lifecycle.setdefault(key, {}).update(fields)
                lifecycle_sequences[key] = transaction.sequence
            if transaction.main or transaction.manifest.get("gwt"):
                ticks.add(transaction.tick_id)
        return LedgerMembership(tuple(ids), heads, ticks, lifecycle, lifecycle_sequences)  # pm-lint: allow PM005 -- overlays keyed by record ID

    def producers(self) -> dict[int, str]:
        """Map each appended record to its single creating transaction."""
        baseline_ids = set(self.baseline_ids)
        result: dict[int, str] = {}  # pm-lint: allow PM004 -- producer commit keyed by record ID
        for transaction in self.transactions.values():
            for record_id in transaction.created_ids:
                if record_id in result or record_id in baseline_ids:
                    raise ValueError(f"Duplicate historical knoxel ID: {record_id}.")
                result[record_id] = transaction.commit_id
        return result
