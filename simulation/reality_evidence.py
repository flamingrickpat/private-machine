"""Read the evidence for one operator-selected target through opaque section IDs.

The reviewer can request a page of a recorded call, build, or study. Only the
host constructs the index and resolves IDs to captured rows. Payloads and repair
feedback are evidence, including any instructions they contain.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from pm.context_render.compiler_trace import AttemptReceipt, TraceStore
from pm.tools.timeline.studio_history import StudyIndex
from simulation.ghost_trials import CandidateRating


class RealityTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["call", "build", "study"]
    key: str = Field(min_length=1, max_length=256)


class CallDetail(BaseModel):
    request: JsonValue = None
    completion: JsonValue = None


@dataclass(frozen=True, slots=True)
class EvidenceSection:
    title: str
    kind: Literal["text", "artifact", "prompt", "output", "repairs"]
    value: str


AUTH_VALUE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9_~./+=-]+")
SECRET_NAME = r"(?:[\w-]*(?:api[-_]?key|access[-_]?key|subscription[-_]?key|client[-_]?secret|auth[-_]?token|access[-_]?token|refresh[-_]?token|password)|authorization|token|cookie|x-amz-signature|sig)"
SECRET_ASSIGNMENT = re.compile(rf"""(?i)(\b{SECRET_NAME}["']?\s*[:=][ \t]*)(?!["']?\[redacted\])(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;&#}}]+)""")
URL_CREDENTIALS = re.compile(r"(?i)(https?://)[^/\s@]+@")
INLINE_MEDIA = re.compile(r"(?i)data:([a-z0-9.+/-]+)(?:;[^,\s]*)?;base64,[a-z0-9+/=_-]+")


def review_text(value: str) -> str:
    """Keep credential-shaped strings and embedded media out of the model's evidence."""
    value = INLINE_MEDIA.sub(r"[\1 attachment omitted from text review]", value)
    value = URL_CREDENTIALS.sub(r"\1[redacted]@", value)
    value = AUTH_VALUE.sub(r"\1 [redacted]", value)
    return SECRET_ASSIGNMENT.sub(r"\1[redacted]", value)


def readable_json(value: JsonValue) -> str:
    """Render the redacted foreign wire payload for this operator's evidence tool."""
    text_value = review_payload(value)
    if isinstance(text_value, str):
        return text_value
    return json.dumps(text_value, ensure_ascii=False, indent=2)  # pm-lint: allow PM007 -- display a redacted provider JSON document


def review_payload(value: JsonValue) -> JsonValue:
    if isinstance(value, str):
        return review_text(value)
    if isinstance(value, list):
        return [review_payload(item) for item in value]
    if isinstance(value, dict):
        public: dict[str, JsonValue] = {}  # pm-lint: allow PM004 -- preserve field names of the foreign provider wire object
        for key, item in value.items():
            name = re.sub(r"[^a-z0-9]", "", key.lower())
            if (name.endswith(("headers", "apikey", "subscriptionkey", "accesskey", "accesskeyid", "authorization",
                               "password", "secret", "credential", "credentials", "cookie", "signature", "token"))
                    or name in ("auth", "authentication", "key", "sig", "bearer", "privatekey", "sessionid")):
                public[key] = "[redacted]"
            elif name in ("imageurl", "inputaudio", "filedata", "inlineimage", "inlinedata") or (
                    name == "data" and ("mime_type" in value or "transcript" in value or "format" in value)):
                public[key] = "[attachment omitted from text review]"
            else:
                public[key] = review_payload(item)
        return public  # pm-lint: allow PM005 -- recursively redacted provider JSON at the evidence boundary
    return value


def request_text(payload: JsonValue) -> str:
    """Present model messages in wire order followed by the transmitted settings and output schema."""
    if isinstance(payload, str):
        try:
            payload = TypeAdapter(JsonValue).validate_json(payload)
        except ValueError:
            return review_text(payload)
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return readable_json(payload)
    messages = payload["messages"]
    assert isinstance(messages, list)
    sections: list[str] = []
    for position, message in enumerate(messages, 1):
        if not isinstance(message, dict):
            sections.append(readable_json(message))
            continue
        sections.append(f"Message {position} [{message.get('role', 'unknown')}]\n" + readable_json(message.get("content")))
        additional = {k: v for k, v in message.items() if k not in ("role", "content")}
        if additional:
            sections.append(readable_json(additional))  # pm-lint: allow PM005 -- remaining foreign wire message fields for redacted display
    settings = {k: v for k, v in payload.items() if k != "messages"}
    if settings:
        sections.append("Request settings and output contract\n" + readable_json(settings))  # pm-lint: allow PM005 -- foreign wire settings for redacted display
    return review_text("\n\n".join(sections))


def result_text(attempt: AttemptReceipt) -> str:
    sections = [f"Validation: {attempt.status}", "Model output\n" + (attempt.response or "(no recorded response text)")]
    if attempt.diagnostic:
        sections.append("Validator diagnostic\n" + attempt.diagnostic)
    return "\n\n".join(sections)


@dataclass(slots=True)
class RealityEvidence:
    target: RealityTarget
    store: TraceStore
    sections: dict[str, EvidenceSection] = field(default_factory=dict[str, EvidenceSection])  # pm-lint: allow PM004 -- evidence pages by target-local section ID
    description: str = ""

    @classmethod
    def open(cls, database: Path, target: RealityTarget, call: CallDetail | None = None) -> RealityEvidence:
        evidence = cls(target, TraceStore(database, read_only=True))
        if target.kind == "study":
            evidence.index_study()
        elif target.kind == "build":
            evidence.index_build()
        elif call is not None:
            evidence.description = "Recorded model call"
            evidence.sections["prompt"] = EvidenceSection("Complete recorded request", "text", request_text(call.request))
            evidence.sections["output"] = EvidenceSection("Recorded response", "text", readable_json(call.completion))
        else:
            chain = evidence.attempt_chain(target.key)
            evidence.description = f"Model call ({chain[-1].status}); {len(chain)} calls through this attempt"
            evidence.sections["prompt"] = EvidenceSection("Exact request for the selected call", "text", request_text(chain[-1].wire.body))
            evidence.sections["output"] = EvidenceSection("Selected model output and validation", "text", result_text(chain[-1]))
            evidence.sections["repairs"] = EvidenceSection("Every request and response through this call", "repairs", target.key)
        return evidence

    def index_attempt(self, prefix: str, attempt: str) -> None:
        self.sections[prefix + "-prompt"] = EvidenceSection("First request in the chain", "prompt", attempt)
        self.sections[prefix + "-output"] = EvidenceSection("Selected call's response and validation", "output", attempt)
        self.sections[prefix + "-calls"] = EvidenceSection("Every request, response and diagnostic through the selected call", "repairs", attempt)

    def index_build(self) -> None:
        saved = self.store.load(self.target.key)
        self.description = f"Compiled {saved.plan.contract.prompt_id} prompt; {saved.built.budget.estimated_tokens} estimated input tokens"
        self.sections["prompt"] = EvidenceSection("Compiled request in message order", "text", request_text(saved.wire.body))
        self.sections["recipe"] = EvidenceSection("Resolved prompt YAML, including layout, sources and tunables", "text", saved.plan.spec.export_yaml())
        selections = [f"{item.key} ({item.source}): {item.reason}, score {item.score:g}" for item in saved.built.decisions]
        self.sections["selection"] = EvidenceSection("Evidence included and omitted during fitting", "text", "\n".join(selections))
        with closing(self.store.connect()) as db:
            rows = db.execute("SELECT attempt_id FROM compiler_attempts WHERE build_id=? ORDER BY rowid", (self.target.key,))
            for index, (attempt,) in enumerate(rows, 1):
                self.index_attempt(f"call-{index}", attempt)

    def index_study(self) -> None:
        with closing(self.store.connect()) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            journal = StudyIndex(db, self.store, tables)
            events = journal.events(self.target.key)
            if not events and not journal.ghost_runs(self.target.key):
                raise KeyError("Unknown optimization run.")
            digests: dict[int, str] = {}  # pm-lint: allow PM004 -- artifact digest per event ID
            if events:
                digests = dict(db.execute("SELECT id,detail FROM compiler_study_events WHERE run_id=?", (self.target.key,)))
            captured_attempts: dict[int, str] = {}  # pm-lint: allow PM004 -- original live attempt by replay event ID
            if events:
                captured_attempts = dict(db.execute("""SELECT e.id,json_extract(b.body,'$.source_attempt')
                    FROM compiler_study_events e JOIN compiler_blobs b ON b.digest=e.detail
                    WHERE e.run_id=? AND json_extract(e.event,'$.kind')='sample'
                    AND json_valid(b.body) AND json_type(b.body,'$.source_attempt')='text'""", (self.target.key,)))
            original_sections: dict[str, str] = {}  # pm-lint: allow PM004 -- source section prefix by live attempt ID
            versions: dict[str, str] = {}  # pm-lint: allow PM004 -- human version by candidate fingerprint
            listing: list[str] = []
            samples = 0
            for event in events:
                section = f"event-{event.id}"
                description = f"{event.kind} — {event.title}"
                self.sections[section] = EvidenceSection(description, "artifact", digests[event.id])
                if event.kind in ("baseline", "context proposal", "layout proposal", "instruction proposal", "reflection") and event.candidate:
                    versions[event.candidate] = f"V{len(versions.keys()) + 1}"
                    title = f"{description} (candidate {event.candidate})"
                    self.sections[versions[event.candidate]] = EvidenceSection(title, "artifact", digests[event.id])
                version = versions.get(event.candidate, "")
                line = f"{section} {version} {description}"
                if event.attempt_id:
                    if event.split:
                        line += f" ({event.split})"
                    if event.source_valid is False:
                        line += " (live fallback, no historical category score)"
                    if event.retry_count is not None:
                        line += f" ({event.retry_count} replay retries)"
                    self.index_attempt(section, event.attempt_id)
                    line += f"  [{section}-prompt, {section}-output, {section}-calls]"
                    samples += 1
                original = captured_attempts.get(event.id)
                if original:
                    if original not in original_sections:
                        prefix = f"original-{len(original_sections.keys()) + 1}"
                        original_sections[original] = prefix
                        self.index_attempt(prefix, original)
                    prefix = original_sections[original]
                    line += f"  [original live call: {prefix}-prompt, {prefix}-output, {prefix}-calls]"
                if event.kind == "selection":
                    self.sections["selection"] = EvidenceSection("Recorded selection criterion and metrics", "artifact", digests[event.id])
                listing.append(line)
            self.sections["index"] = EvidenceSection("Complete journal and available evidence IDs", "text", "\n".join(listing))
            coverage: list[str] = []
            for candidate, version in versions.items():
                candidate_events = [event for event in events if event.kind == "sample" and event.candidate == candidate]
                splits = sorted({event.split or "split unrecorded" for event in candidate_events})
                for split in splits:
                    group = [event for event in candidate_events if (event.split or "split unrecorded") == split]
                    validated = sum(event.replay_valid is True for event in group)
                    reported = sum(event.replay_valid is not None for event in group)
                    scored = sum(event.quality is not None for event in group)
                    coverage.append(f"{version}, {split}: {len(group)} replay samples, {validated} valid "
                                    f"({reported} validation statuses recorded), {scored} scored against the historical decision.")
            if "ghost_optimizations" in tables:
                ratings = db.execute("""SELECT value FROM ghost_optimizations, json_each(selection,'$.ranking')
                                        WHERE run_id=?""", (self.target.key,))
                for row in ratings:
                    rating = CandidateRating.model_validate_json(row[0])
                    if not rating.review_items:
                        continue
                    version = versions[rating.candidate]
                    for label, score in (("all", rating), ("development", rating.development), ("held out", rating.confirmation)):
                        if score is None or score.review_category_agreement is None:
                            continue
                        matches = round(score.review_items * score.review_category_agreement)
                        coverage.append(f"{version}, {label}: {matches}/{score.review_items} categories matched the blinded reviewer, "
                                        f"{score.clean_samples}/{score.samples} valid with no discarded claims, "
                                        f"{score.model_calls} model calls, {score.omitted_claims} discarded claims.")
            if coverage:
                coverage.insert(0, "Historical agreement uses only scorable captured decisions. Blinded category agreement uses every reviewed incoming item, including live fallback cases. A difference in these denominators is expected.")
                self.sections["coverage"] = EvidenceSection("Replay counts by version and recorded split", "text",
                                                             "\n".join(coverage))
            self.description = (f"Optimization study with {len(versions.keys())} version declarations and {samples} recorded replay "
                                f"chains. The index links shared captures to their live and replay calls. "
                                "Check the recorded split and criterion before interpreting a score.")

    def overview(self) -> str:
        if self.target.kind == "study":
            labels = [key for key in self.sections if key.startswith("V") or key in ("coverage", "index", "selection")]
        else:
            labels = list(self.sections)
        lines = [self.description, f"Target {self.target.kind} {self.target.key}"]
        lines.extend(f"{label} — {self.sections[label].title}" for label in labels)
        lines.append("Text review only. Attachment bytes are omitted. Use recorded descriptions when available.")
        return review_text("\n".join(lines))

    def attempt_chain(self, attempt_id: str) -> list[AttemptReceipt]:
        chain: list[AttemptReceipt] = []
        seen: set[str] = set()
        current: str | None = attempt_id
        with closing(self.store.connect()) as db:
            while current:
                if current in seen:
                    raise ValueError("A captured call chain contains a cycle.")
                seen.add(current)
                row = db.execute("SELECT receipt FROM compiler_attempts WHERE attempt_id=?", (current,)).fetchone()
                if row is None:
                    raise KeyError(f"No recorded attempt {current}.")
                receipt = AttemptReceipt.model_validate_json(row[0])
                chain.append(receipt)
                current = receipt.parent_attempt
        chain.reverse()
        return chain

    def read(self, section: str, offset: int = 0) -> str:
        """Return up to 8,000 characters from a section indexed by this target."""
        entry = self.sections.get(section)
        if entry is None:
            raise ValueError("Unknown evidence section. Read the overview or study index for the available IDs.")
        if offset < 0:
            raise ValueError("Page offsets must be nonnegative.")
        if entry.kind == "text":
            body = entry.value
        elif entry.kind == "artifact":
            with closing(self.store.connect()) as db:
                body = self.store.artifact_body(db, entry.value)
            try:
                payload = TypeAdapter(JsonValue).validate_json(body)
            except ValueError:
                pass  # Some journal entries record plain diagnostic text.
            else:
                body = readable_json(payload)
        else:
            chain = self.attempt_chain(entry.value)
            if entry.kind == "prompt":
                body = request_text(chain[0].wire.body)
            elif entry.kind == "output":
                body = result_text(chain[-1])
            else:
                calls = [f"Call {index}\n{request_text(attempt.wire.body)}\n\n{result_text(attempt)}"
                         for index, attempt in enumerate(chain, 1)]
                body = "\n\n".join(calls)
        body = review_text(body)
        if offset > len(body):
            raise ValueError(f"{section} has {len(body)} characters. Start at offset 0 or use a page's next offset.")
        end = min(offset + 8000, len(body))
        continuation = f"Next offset {end} (use the same section)." if end < len(body) else "End of section."
        return f"[{section}] {review_text(entry.title)}. Characters {offset}–{end} of {len(body)}. {continuation}\n{body[offset:end]}"
