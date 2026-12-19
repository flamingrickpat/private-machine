"""Store the operator's prompt reviews in ghost metadata, outside the cognition journal.

Each question is committed before inference and each reply afterwards. A per-thread
process lock serializes turns across debugger processes without locking ghost writes
during a model call. The SQL transcript is the portable record of the conversation.
"""
from __future__ import annotations

import asyncio
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from pm.utils.llm_validation import format_error
from pm.host.durable_files import BodyBusy, ProcessLock
from pm.llm.cache import cache_root
from pm.llm.config import Connection
from simulation.reality_chat import RealityChat, ReviewExchange
from simulation.reality_evidence import RealityEvidence, RealityTarget


class ReviewId(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID


class ReviewQuestion(ReviewId):
    question: str = Field(min_length=1, max_length=16000)
    request_id: UUID = Field(default_factory=uuid4)


class ReviewAnswer(BaseModel):
    answer: str


class ReviewMessage(BaseModel):
    model: str
    started_utc: str
    finished_utc: str | None
    question: str
    answer: str | None
    status: Literal["pending", "completed", "failed", "cancelled", "interrupted"]
    diagnostic: str | None


class ReviewThread(ReviewId):
    target: RealityTarget
    model: str
    overview: str
    turns: list[ReviewMessage] = Field(default_factory=list[ReviewMessage])


class ReviewSummary(ReviewId):
    target: RealityTarget
    model: str
    created_utc: str
    updated_utc: str
    title: str
    turn_count: int


class ReviewHistory(BaseModel):
    reviews: list[ReviewSummary]


class GhostReviews:
    def __init__(self, database: Path) -> None:
        self.database = database
        self.transcripts = cache_root().parent / "debugger-reviews"
        self.active: dict[UUID, RealityChat] = {}  # pm-lint: allow PM004 -- in-flight turn by its durable review ID
        self.lock = Lock()

    def connect(self, *, write: bool = False) -> sqlite3.Connection:
        if write:
            return sqlite3.connect(self.database.as_uri() + "?mode=rw", uri=True, timeout=30)
        return sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=30)

    def start(self, evidence: RealityEvidence, connection: Connection) -> ReviewThread:
        conversation = ReviewThread(session_id=uuid4(), target=evidence.target, overview=evidence.overview(), model=connection.model)
        now = datetime.now(timezone.utc).isoformat()
        with closing(self.connect(write=True)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS inspector_reviews (
                    session_id TEXT PRIMARY KEY, target_kind TEXT NOT NULL, target_key TEXT NOT NULL,
                    model TEXT NOT NULL, overview TEXT NOT NULL, created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS inspector_reviews_target ON inspector_reviews(target_kind,target_key,updated_utc);
                CREATE TABLE IF NOT EXISTS inspector_review_turns (
                    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES inspector_reviews(session_id),
                    request_id TEXT NOT NULL, model TEXT NOT NULL, question TEXT NOT NULL, answer TEXT, status TEXT NOT NULL,
                    diagnostic TEXT, started_utc TEXT NOT NULL, finished_utc TEXT, UNIQUE(session_id, request_id));
            """)
            db.execute("INSERT INTO inspector_reviews VALUES(?,?,?,?,?,?,?)", (conversation.session_id.hex,
                conversation.target.kind, conversation.target.key, conversation.model, conversation.overview, now, now))
        return conversation

    def history(self, target: RealityTarget | None = None) -> ReviewHistory:
        """List conversations for one evidence target, or all conversations with questions in the ghost."""
        with closing(self.connect()) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inspector_reviews'").fetchone():
                return ReviewHistory(reviews=[])
            select = """SELECT r.session_id,r.model,r.created_utc,r.updated_utc,
                (SELECT substr(question,1,100) FROM inspector_review_turns WHERE session_id=r.session_id ORDER BY id LIMIT 1),
                (SELECT count(*) FROM inspector_review_turns WHERE session_id=r.session_id),
                r.target_kind,r.target_key FROM inspector_reviews r """
            if target is None:
                rows = db.execute(select + "WHERE EXISTS (SELECT 1 FROM inspector_review_turns WHERE session_id=r.session_id) ORDER BY updated_utc DESC")
            else:
                rows = db.execute(select + "WHERE target_kind=? AND target_key=? ORDER BY updated_utc DESC", (target.kind, target.key))
            return ReviewHistory(reviews=[ReviewSummary(session_id=row[0], model=row[1], created_utc=row[2], updated_utc=row[3],
                title=row[4] or "New review", turn_count=row[5], target=RealityTarget(kind=row[6], key=row[7])) for row in rows])

    def thread(self, session_id: UUID) -> ReviewThread:
        with closing(self.connect()) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inspector_reviews'").fetchone():
                raise KeyError("Unknown review in this ghost.")
            row = db.execute("SELECT target_kind,target_key,model,overview FROM inspector_reviews WHERE session_id=?",
                             (session_id.hex,)).fetchone()
            if row is None:
                raise KeyError("Unknown review in this ghost.")
            turns = db.execute("""SELECT model,question,answer,status,diagnostic,started_utc,finished_utc FROM inspector_review_turns
                                  WHERE session_id=? ORDER BY id""", (session_id.hex,))
            conversation = ReviewThread(session_id=session_id, target=RealityTarget(kind=row[0], key=row[1]), model=row[2], overview=row[3],
                turns=[ReviewMessage(model=r[0], question=r[1], answer=r[2], status=r[3], diagnostic=r[4], started_utc=r[5], finished_utc=r[6]) for r in turns])

        if any(turn.status == "pending" for turn in conversation.turns):
            # A debugger crash leaves a pending SQL row. The OS releases its lock,
            # so a read-only inspector can show an interrupted turn immediately.
            lease = ProcessLock(self.transcripts / "locks" / (session_id.hex + ".lock"))
            try:
                lease.acquire()
            except BodyBusy:
                return conversation
            try:
                with closing(self.connect()) as db:
                    statuses = db.execute("SELECT status,answer,diagnostic,finished_utc FROM inspector_review_turns WHERE session_id=? ORDER BY id",
                                          (session_id.hex,)).fetchall()
                for turn, state in zip(conversation.turns, statuses):
                    if turn.status == "pending":
                        turn.status, turn.answer, turn.diagnostic, turn.finished_utc = state
                        if turn.status == "pending":
                            turn.status = "interrupted"
                            turn.diagnostic = "The debugger exited before recording an answer."
            finally:
                lease.close()
        return conversation

    def ask(self, request: ReviewQuestion, evidence: RealityEvidence, connection: Connection) -> ReviewAnswer:
        """Charge one question per delivery key. A restart can resume from committed replies."""
        question = request.question.strip()
        if not question:
            raise ValueError("Enter a question about this evidence.")
        serialized = ProcessLock(self.transcripts / "locks" / (request.session_id.hex + ".lock"))
        with serialized:
            thread = self.thread(request.session_id)
            if thread.target != evidence.target:
                raise ValueError("This question addresses a different review target.")
            now = datetime.now(timezone.utc).isoformat()
            with closing(self.connect(write=True)) as db, db:
                db.execute("""UPDATE inspector_review_turns SET status='interrupted',diagnostic='The previous debugger exited during this turn.',
                              finished_utc=? WHERE session_id=? AND status='pending'""", (now,request.session_id.hex))
                prior = db.execute("SELECT question,status,answer FROM inspector_review_turns WHERE session_id=? AND request_id=?",
                                   (request.session_id.hex, request.request_id.hex)).fetchone()
                if prior:
                    if prior[0] != question:
                        raise ValueError("This request ID already belongs to a different question.")
                    if prior[1] == "completed":
                        return ReviewAnswer(answer=prior[2])
                    raise ValueError(f"The earlier delivery of this question is {prior[1]}. Send a new question to retry.")
                inserted = db.execute("""INSERT INTO inspector_review_turns (session_id,request_id,model,question,status,started_utc)
                    VALUES(?,?,?,?,'pending',?)""", (request.session_id.hex, request.request_id.hex, connection.model, question, now))
                turn_id = inserted.lastrowid
                if turn_id is None:
                    raise RuntimeError("The review question was inserted without a row ID.")
                db.execute("UPDATE inspector_reviews SET updated_utc=? WHERE session_id=?", (now, request.session_id.hex))
            prior_turns = tuple(ReviewExchange(question=t.question, answer=t.answer) for t in thread.turns
                                if t.status == "completed" and t.answer is not None)
            try:
                chat = RealityChat(evidence, connection, self.transcripts, request.session_id, prior_turns)
                with self.lock:
                    self.active[request.session_id] = chat
                answer = chat.ask(question)
            except (Exception, asyncio.CancelledError) as error:
                status = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
                self.finish(request.session_id, turn_id, status, None, format_error(error))
                raise
            finally:
                with self.lock:
                    self.active.pop(request.session_id, None)
            self.finish(request.session_id, turn_id, "completed", answer, None)
            return ReviewAnswer(answer=answer)

    def finish(self, session_id: UUID, turn_id: int, status: Literal["completed", "failed", "cancelled"], answer: str | None, diagnostic: str | None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self.connect(write=True)) as db, db:
            db.execute("UPDATE inspector_review_turns SET status=?,answer=?,diagnostic=?,finished_utc=? WHERE id=?",
                       (status, answer, diagnostic, now, turn_id))
            db.execute("UPDATE inspector_reviews SET updated_utc=? WHERE session_id=?", (now, session_id.hex))

    def close(self, session_id: UUID) -> None:
        with self.lock:
            chat = self.active.get(session_id)
            if chat is not None:
                chat.cancel()
