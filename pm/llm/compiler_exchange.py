"""Durable per-POST evidence for an explicitly compiled inference.

Each retry gets its own row. An interrupted writer leaves an unfinished POST
visible so inspection can distinguish an uncertain delivery from a rejection.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from time import monotonic
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from pm.llm.concurrency import admission_request


class StudyMoneyLimit(BaseModel):
    """Operator's billing ceiling and maximum provider charge for one authorized POST."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    maximum_usd: float = Field(gt=0)
    quoted_maximum_usd_per_post: float = Field(gt=0)


class BilledUsage(BaseModel):
    cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class BilledResponse(BaseModel):
    usage: BilledUsage | None = None


class BillingReconciliation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    reservation: str = Field(min_length=1)
    actual_usd: float = Field(ge=0)
    provider_receipt: str = Field(min_length=1)


def reconcile_charge(path: Path, receipt: BillingReconciliation) -> None:
    """Resolve an unknown delivery only with an operator-supplied provider billing receipt."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS compiler_billing_reconciliation("
                   "reservation TEXT PRIMARY KEY,provider_receipt TEXT NOT NULL,utc TEXT NOT NULL)")
        updated = db.execute("UPDATE compiler_study_charges SET status='settled',reported_usd=? "
            "WHERE reservation=? AND status='unknown'", (receipt.actual_usd,receipt.reservation))
        if updated.rowcount != 1:
            raise ValueError(f"No unresolved charge {receipt.reservation}")
        db.execute("INSERT INTO compiler_billing_reconciliation VALUES(?,?,?)",
                   (receipt.reservation, receipt.provider_receipt, datetime.now(timezone.utc).isoformat()))


class HttpAttempt(BaseModel):
    model_config = ConfigDict(frozen=True)
    post_id: str
    attempt_id: str
    started_utc: str
    queue_seconds: float
    elapsed_seconds: float | None
    status_code: int | None
    cache_status: str | None
    diagnostic: str | None


def initialize_study_accounts(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS compiler_study_budgets(run_key TEXT PRIMARY KEY,"
               "max_posts INTEGER NOT NULL,used INTEGER NOT NULL,deadline_utc REAL NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS compiler_study_posts(reservation TEXT PRIMARY KEY,"
               "run_key TEXT NOT NULL,route TEXT NOT NULL,attempt_id TEXT,utc REAL NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS compiler_study_charges(reservation TEXT PRIMARY KEY,"
               "run_key TEXT NOT NULL, reserved_usd REAL NOT NULL, reported_usd REAL, status TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS compiler_billing_reconciliation("
               "reservation TEXT PRIMARY KEY,provider_receipt TEXT NOT NULL,utc TEXT NOT NULL)")


class StudyPostBudget:
    """Reserve each physical study POST transactionally, including transport retries.

    The deadline is wall-clock UTC so restarting the CLI cannot refill a study.
    A cancelled or uncertain delivery retains its reservation.
    """

    def __init__(self, path: Path, run_key: str, max_posts: int, deadline_utc: float,
                 money: StudyMoneyLimit | None = None) -> None:
        self.path = path
        self.run_key = run_key
        self.money = money
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            initialize_study_accounts(db)
            # The CLI owns this run's exclusive writer lock. Pending rows on entry outlived their process.
            db.execute("UPDATE compiler_study_charges SET status='unknown' WHERE run_key=? AND status='pending'", (run_key,))
            db.execute("INSERT OR IGNORE INTO compiler_study_budgets VALUES(?,?,0,?)", (run_key,max_posts,deadline_utc))
            row = db.execute("SELECT max_posts,deadline_utc FROM compiler_study_budgets WHERE run_key=?", (run_key,)).fetchone()
            if row[0] != max_posts:
                raise ValueError(f"Cannot change the POST limit of study {run_key}.")
            self.deadline_utc: float = row[1]

    def reserve(self, route: str, attempt_id: str | None) -> str:
        identifier = uuid4().hex
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self.money is not None:
                # Unknown or unfinished billing cannot be counted as free on retry or resume.
                prior = db.execute("SELECT status,reported_usd,reserved_usd FROM compiler_study_charges WHERE run_key=?",
                                   (self.run_key,)).fetchall()
                for status, reported, reserved in prior:
                    if status == "unknown" or (reported is not None and reported > reserved):
                        raise TimeoutError(f"Study {self.run_key} requires reconciliation of an unknown or above-quote charge.")
                total = sum(row[2] if row[0] == "pending" else row[1] for row in prior)
                ceiling = self.money.quoted_maximum_usd_per_post
                if total + ceiling > self.money.maximum_usd:
                    raise TimeoutError(f"Allocating another {ceiling} USD would exceed study budget {self.money.maximum_usd} USD.")
                db.execute("INSERT INTO compiler_study_charges VALUES(?,?,?,NULL,'pending')", (identifier,self.run_key,ceiling))
            # Acquiring this write transaction can wait for another writer past the run deadline.
            instant = datetime.now(timezone.utc).timestamp()
            updated = db.execute("UPDATE compiler_study_budgets SET used=used+1 "
                "WHERE run_key=? AND used < max_posts AND deadline_utc > ?", (self.run_key,instant))
            if updated.rowcount != 1:
                raise TimeoutError(f"Study {self.run_key} reached its HTTP request limit or wall-clock deadline.")
            db.execute("INSERT INTO compiler_study_posts VALUES(?,?,?,?,?)", (identifier,self.run_key,route,attempt_id,instant))
        return identifier

    def settle(self, reservation: str, response: bytes) -> None:
        if self.money is None:
            # Cost reporting needs no spending cap. Some local or streaming providers omit usage.
            try:
                reply = BilledResponse.model_validate_json(response)
            except ValueError:
                return
            price = reply.usage.cost if reply.usage is not None else None
            if price is not None:
                with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                    db.execute("INSERT INTO compiler_study_charges VALUES(?,?,0,?,'settled')",
                               (reservation, self.run_key, price))
            return
        reply = BilledResponse.model_validate_json(response)
        reported = reply.usage.cost if reply.usage is not None else None
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("UPDATE compiler_study_charges SET reported_usd=?,status=? WHERE reservation=?",
                (reported,"unknown" if reported is None else "settled",reservation))
        if reported is None or reported > self.money.quoted_maximum_usd_per_post:
            raise RuntimeError(f"Billing for reservation {reservation} requires reconciliation: {reported} USD.")

    def uncertain(self, reservation: str) -> None:
        if self.money is not None:
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("UPDATE compiler_study_charges SET status='unknown' WHERE reservation=?", (reservation,))


class HttpExchange:
    """Transport-owned HTTP receipts within one schema-validation attempt."""

    def __init__(self, path: Path, attempt_id: str, body: str, budget: StudyPostBudget | None, *,
                 invocation_id: str, character_id: str | None, deadline_monotonic: float | None) -> None:
        self.path = path
        self.attempt_id = attempt_id
        self.body = body
        self.budget = budget
        self.admission = admission_request(invocation_id, character_id, attempt_id, deadline_monotonic, optimization=budget is not None)
        self.reservation: str | None = None
        self.queued_at = monotonic()
        self.post_id: str | None = None
        self.started: float | None = None

    def begin_post(self) -> None:
        if self.budget is not None:
            self.reservation = self.budget.reserve("chat/completions", self.attempt_id)
        self.post_id = uuid4().hex
        self.started = monotonic()
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("INSERT INTO compiler_posts(post_id,attempt_id,started_utc,queue_seconds) VALUES(?,?,?,?)",
                       (self.post_id, self.attempt_id, datetime.now(timezone.utc).isoformat(),
                        self.started - self.queued_at))

    def finish_post(self, status_code: int | None, cache_status: str | None, diagnostic: str | None,
                    response: bytes | None) -> None:
        if self.post_id is None or self.started is None:
            raise RuntimeError("The HTTP transport has no open POST receipt.")
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("UPDATE compiler_posts SET elapsed_seconds=?,status_code=?,cache_status=?,"
                       "diagnostic=?,response=? WHERE post_id=?",
                       (monotonic() - self.started, status_code, cache_status, diagnostic, response, self.post_id))
        self.queued_at = monotonic()
        self.started = None
        if self.budget is not None and self.reservation is not None:
            if response is None:
                self.budget.uncertain(self.reservation)
            else:
                self.budget.settle(self.reservation, response)
