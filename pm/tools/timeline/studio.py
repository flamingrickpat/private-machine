"""Read one ghost's captured prompt, selection, optimizer and memory evidence on demand."""

from __future__ import annotations

from contextlib import closing
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
from shutil import which
from operator import attrgetter
import re
import sqlite3
import subprocess

from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from pm.context_render.compiler.presentation import display_text
from pm.context_render.compiler import BuildSnapshot, Plan, PreparedInputs
from pm.context_render.compiler_trace import AttemptReceipt, BuildFailure, RenderObservation, SavedBuild, TraceStore
from pm.context_render.provenance import REPOSITORY, RuleReturn, current_source

from pm.tools.timeline.studio_views import (
    CandidateView, InspectedRecord, ModelAttempt, ReplayCall, PromptDiff, RecordUse,
    LiteralInspection, ObservedRule, OriginalText, PromptDocument, PromptMessage, ShownEvidence, SourceFile, SourceHit, SourcePreview, StudioStatus, Version,
)
from pm.tools.timeline.studio_history import RecipeComparison, StudyIndex
from pm.tools.timeline.projection_source import ProjectionComparison, ProjectionInspector

JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


class StudioQuery(BaseModel):
    op: str = "status"
    run: str = ""
    participant: str = ""
    build: str = ""
    key: str = ""
    file: str = ""
    study: str = ""
    before: str = ""
    after: str = ""
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=40, ge=1, le=200)
    record: int = 0
    message: int = Field(default=0, ge=0)
    position: int = Field(default=0, ge=0)
    observation: int = Field(default=0, ge=0)

    @classmethod
    def from_query(cls, parameters: dict[str, list[str]]) -> StudioQuery:  # pm-lint: allow PM004 -- urllib.parse query string parameters
        fields = {name: values[0] for name, values in parameters.items()}
        return cls.model_validate(fields)  # pm-lint: allow PM005 -- validate the HTTP query at ingress


class PromptInspector:
    def __init__(self, path: Path) -> None:
        self.store = TraceStore(path, read_only=True)

    def read(self, query: StudioQuery) -> JsonValue:
        """Only open large artifacts when the operator selects their build or record."""
        with closing(self.store.connect()) as db:
            db.row_factory = sqlite3.Row
            if query.op in ("study_index", "lineage", "candidate_recipe", "recipe_comparison"):
                db.execute("BEGIN")  # The job row, journal schema and first event may commit while the UI opens.
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if query.op in ("projection_source", "projection_compare"):
                inspector = ProjectionInspector(db, self.store, tables)
                source = inspector.inspect_build(query.build, query.observation)
                if query.op == "projection_source":
                    return source.model_dump(mode="json")  # pm-lint: allow PM007 -- archived renderer source for the browser
                before = inspector.inspect_build(query.key)
                return ProjectionComparison.compare(before, source).model_dump(mode="json")  # pm-lint: allow PM007 -- source comparison HTTP response
            if query.op in ("study_index", "lineage", "candidate_recipe", "recipe_comparison"):
                studies = StudyIndex(db, self.store, tables)
                if query.op == "study_index":
                    return [run.model_dump(mode="json") for run in studies.summaries()]  # pm-lint: allow PM007 -- study catalogue HTTP response
                if query.op == "lineage":
                    return [event.model_dump(mode="json") for event in studies.events(query.study)]  # pm-lint: allow PM007 -- recorded lineage HTTP response
                if query.op == "recipe_comparison":
                    before = studies.recipe(query.study, query.before)
                    after = studies.recipe(query.study, query.after)
                    if before is None or after is None:
                        return None
                    return RecipeComparison.compare(before, after).model_dump(mode="json")  # pm-lint: allow PM007 -- line diff HTTP response
                recipe = studies.recipe(query.study, query.key)
                return recipe.model_dump(mode="json") if recipe else None  # pm-lint: allow PM007 -- return the archived recipe for an operator-selected node
            observation: RenderObservation | None = None
            observed_build: SavedBuild | None = None
            observation_id = 0
            if query.op in ("build", "origin", "source", "commit") and "compiler_render_observations" in tables:
                # The same model input can be built more than once, including after a source edit.
                clause = "AND id=?" if query.observation else ""
                keys = (query.build, query.observation) if query.observation else (query.build,)
                receipt = db.execute(f"""SELECT id,digest FROM compiler_render_observations
                    WHERE build_id=? {clause} ORDER BY id DESC LIMIT 1""", keys).fetchone()
                if receipt:
                    observation_id = receipt[0]
                    observation = RenderObservation.model_validate_json(self.store.artifact_body(db, receipt[1]))
                    if query.op in ("build", "origin"):
                        observed_build = self.store.restore_build(db, observation.build_artifacts)
                elif query.observation:
                    raise KeyError(f"No observation {query.observation} for build {query.build}.")
            page = (query.limit, query.offset)
            if query.op == "status":
                status = StudioStatus(database=self.store.path.name, bytes=self.store.path.stat().st_size,
                    compiler="compiler_builds" in tables, memory="knoxels" in tables, playground=False)
                return status.model_dump(mode="json")  # pm-lint: allow PM007 -- debugger HTTP response
            if query.op == "event":
                row = db.execute("""SELECT detail FROM compiler_study_events WHERE run_id=? AND id=?""",
                                 (query.study, query.record)).fetchone()
                if row is None:
                    raise KeyError("Study event is absent.")
                return self.store.artifact_body(db, row[0])
            if query.op == "replay_calls":
                calls: list[ReplayCall] = []
                attempt_id: str | None = query.key
                seen: set[str] = set()
                while attempt_id is not None:
                    if attempt_id in seen:
                        raise ValueError(f"Cycle in replay history at attempt {attempt_id}.")
                    seen.add(attempt_id)
                    row = db.execute("SELECT receipt FROM compiler_attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
                    if row is None:
                        raise KeyError(f"No recorded replay attempt {attempt_id}.")
                    attempt = AttemptReceipt.model_validate_json(row[0])
                    calls.append(ReplayCall(request_body=attempt.wire.body, response=attempt.response,
                        status=attempt.status, diagnostic=attempt.diagnostic))
                    attempt_id = attempt.parent_attempt
                calls.reverse()
                return [call.model_dump(mode="json") for call in calls]  # pm-lint: allow PM007 -- replay comparison HTTP response
            if query.op == "case_build":
                row = db.execute("""SELECT json_extract(c.value,'$.build_id') FROM compiler_study_events e
                    JOIN compiler_blobs b ON e.detail=b.digest JOIN json_each(b.body,'$.cases') c
                    WHERE e.run_id=? AND json_extract(e.event,'$.kind')='start'
                    AND json_extract(c.value,'$.case_id')=? ORDER BY e.id LIMIT 1""", (query.study, query.key)).fetchone()
                return row[0] if row else None
            if query.op == "record":
                row = db.execute("SELECT payload FROM knoxels WHERE id=?", (query.record,)).fetchone()
                if row is None:
                    raise KeyError(f"No current knoxel {query.record}.")
                uses = []
                if "compiler_record_uses" in tables:
                    uses = [RecordUse(build_id=use[0], candidate=use[1], included=bool(use[2])) for use in db.execute("""SELECT build_id,candidate,included FROM compiler_record_uses
                        WHERE record_id=? ORDER BY rowid DESC LIMIT ? OFFSET ?""", (query.record, *page))]
                record_view = InspectedRecord(record=JSON.validate_json(row[0]), uses=uses)
                return record_view.model_dump(mode="json")  # pm-lint: allow PM007 -- knoxel inspector HTTP response
            if query.op in ("source", "commit"):
                row = db.execute("""SELECT digest,path FROM compiler_build_sources
                    WHERE build_id=? AND digest=? AND (?='' OR path=?)""", (query.build, query.key, query.file, query.file)).fetchone()
                if row is None:
                    raise KeyError("Source revision is absent.")
                archived = self.store.artifact_body(db, row[0])
                current = current_source(row[1])
                versions: list[Version] = []
                if observation:
                    versions = [Version(local_path=file.local_path, commit_hash=file.commit_hash, state=file.state)
                                for file in observation.sources if file.path == row[1] and file.digest == query.key]
                elif "compiler_source_versions" in tables:
                    versions = [Version(local_path=version[0], commit_hash=version[1], state=version[2]) for version in db.execute("""SELECT local_path,commit_hash,state
                        FROM compiler_source_versions WHERE build_id=? AND digest=? AND path=? ORDER BY rowid""",
                        (query.build, query.key, row[1]))]
                if query.op == "commit":
                    if not versions or not re.fullmatch(r"[a-f0-9]{40,64}", versions[-1].commit_hash):
                        raise ValueError("No commit was recorded for this file. Select the current checkout.")
                    revision = versions[-1].commit_hash + ":" + row[1]
                    try:
                        result = subprocess.run(["git", "show", revision], cwd=REPOSITORY, capture_output=True, check=False)
                    except FileNotFoundError as error:
                        raise ValueError("Git unavailable. Select the current checkout.") from error
                    if result.returncode:
                        raise ValueError("This commit or file is unavailable in this checkout. Select the current checkout.")
                    return result.stdout.decode("utf-8-sig")
                return SourcePreview(path=row[1], local_path=str(REPOSITORY / row[1]), digest=row[0], archived=archived,  # pm-lint: allow PM007 -- captured and current source text for the repository inspector
                    current=current, changed=archived != current, versions=versions).model_dump(mode="json")
            if query.op == "search":
                if not query.key.strip() or len(query.key) > 250:
                    raise ValueError("Enter 1 to 250 characters of source text.")
                matches: list[SourceHit] = []
                if which("rg") is None:
                    for root in ("pm", "workflows"):
                        for file in (REPOSITORY / root).rglob("*.py"):
                            relative = file.relative_to(REPOSITORY).as_posix()
                            body = current_source(relative)
                            if body is None:
                                continue
                            for number, line in enumerate(body.splitlines(), 1):
                                if query.key in line:
                                    matches.append(SourceHit(path=relative, line=number, code=line[:500]))
                                    if len(matches) == 50:
                                        return [match.model_dump(mode="json") for match in matches]  # pm-lint: allow PM007 -- bounded source search HTTP response
                    return [match.model_dump(mode="json") for match in matches]  # pm-lint: allow PM007 -- source search HTTP response
                # Only search repository Python source. Stop reading once the visible page is full.
                with subprocess.Popen(["rg", "--no-heading", "--line-number", "--fixed-strings", "--color", "never",
                                       "-g", "*.py", "-e", query.key, "pm", "workflows"], cwd=REPOSITORY,
                                      stdout=subprocess.PIPE, encoding="utf-8", errors="replace") as search:
                    assert search.stdout is not None
                    for line in search.stdout:
                        path, number, snippet = line.rstrip().split(":", 2)
                        matches.append(SourceHit(path=Path(path).as_posix(), line=int(number), code=snippet[:500]))
                        if len(matches) >= 50:
                            search.terminate()
                            break
                return [match.model_dump(mode="json") for match in matches]  # pm-lint: allow PM007 -- source search HTTP response
            if query.op == "current":
                preview = SourcePreview(path=query.key, local_path=str(REPOSITORY / query.key), current=current_source(query.key),
                                        versions=[], changed=False)
                return preview.model_dump(mode="json")  # pm-lint: allow PM007 -- source preview HTTP response
            if query.op == "agent_failures":
                if "compiler_failures" not in tables:
                    return []
                rows = db.execute("""SELECT id,created_utc,diagnostic FROM compiler_failures
                    WHERE json_extract(plan,'$.contract.prompt_id')=? ORDER BY created_utc DESC""", (query.key,))
                return [dict(row) for row in rows]
            if query.op == "failure":
                row = db.execute("SELECT plan,snapshot,prepared,diagnostic,created_utc FROM compiler_failures WHERE id=?", (query.key,)).fetchone()
                if row is None:
                    raise KeyError("No matching failed build.")
                failure = BuildFailure(failure_id=query.key, created_utc=row[4], diagnostic=row[3], plan=Plan.model_validate_json(row[0]),
                    snapshot=BuildSnapshot.model_validate_json(row[1]), prepared=PreparedInputs.model_validate_json(row[2]) if row[2] else None)
                return failure.model_dump(mode="json")  # pm-lint: allow PM007 -- retained failure displayed over HTTP
            if query.op == "delivery":
                row = db.execute("SELECT response FROM compiler_posts WHERE post_id=?", (query.key,)).fetchone()
                if row is None:
                    raise KeyError("No matching HTTP delivery.")
                return row[0].decode("utf-8", errors="backslashreplace") if row[0] is not None else None
            if query.op == "observations":
                if "compiler_render_observations" not in tables:
                    return []
                rows = db.execute("""SELECT id,created_utc,body FROM compiler_render_observations
                    JOIN compiler_blobs USING(digest) WHERE build_id=? ORDER BY id DESC LIMIT ? OFFSET ?""",
                    (query.build, *page))
                return [{"id": row[0], "utc": row[1], "receipt": JSON.validate_json(row[2])} for row in rows]

        saved = observed_build or self.store.load(query.build)
        built = saved.built
        if query.op == "shown_evidence":
            decisions = {item.key: item for item in built.decisions if item.included}
            message_texts = [display_text(turn.content) for turn in built.rendered.turns]
            fragments: dict[str, list[str]] = {}  # pm-lint: allow PM004 -- exact rendered spans indexed by occurrence key
            for span in built.spans:
                fragment = message_texts[span.message][span.start:span.end]
                for key in span.keys:
                    fragments.setdefault(key, []).append(fragment)
            shown: list[ShownEvidence] = []
            for item in built.semantic.occurrences:
                decision = decisions.get(item.key)
                if decision is None:
                    continue
                parts = fragments.get(item.key)
                digest = None
                if parts:
                    # Preserve span boundaries so moving characters between two spans remains detectable.
                    framed = "".join(f"{len(part)}:{part}" for part in parts)
                    digest = sha256(framed.encode()).hexdigest()
                excerpt = (" ".join(parts) if parts else display_text(item.turn.content)).strip()[:200]
                shown.append(ShownEvidence(key=item.key, source=item.source, record_id=item.record_id,
                    excerpt=excerpt, detail=decision.detail.value if decision.detail else None, rendered_digest=digest))
            return [entry.model_dump(mode="json") for entry in shown]  # pm-lint: allow PM007 -- retained evidence for a pair of selected builds
        if query.op == "compare":
            before = self.store.load(query.key)
            left = [f"[{turn.role.value}]\n{display_text(turn.content)}\n" for turn in before.built.rendered.turns]
            right = [f"[{turn.role.value}]\n{display_text(turn.content)}\n" for turn in built.rendered.turns]
            lines = unified_diff("\n".join(left).splitlines(), "\n".join(right).splitlines(),
                                 fromfile=query.key[:10], tofile=query.build[:10], lineterm="")
            same_input = before.snapshot.query == saved.snapshot.query and before.snapshot.invocation_id == saved.snapshot.invocation_id
            return PromptDiff(same_input=same_input, lines=list(lines)).model_dump(mode="json")  # pm-lint: allow PM007 -- prompt comparison HTTP response
        if query.op == "origin":
            if query.message >= len(built.rendered.turns):
                raise ValueError(f"No message {query.message} in build {query.build}.")
            message = display_text(built.rendered.turns[query.message].content)
            if not message.startswith(query.key, query.position) or not query.key:
                raise ValueError("The selected literal differs from the archived message at this offset.")
            spans = [s for s in built.spans if s.message == query.message and s.start <= query.position < s.end]
            witnesses: list[ObservedRule] = []
            warnings = []
            with closing(self.store.connect()) as db:
                if observation and observation.tracing_warning is not None:
                    warnings = [observation.tracing_warning] if observation.tracing_warning else []
                elif "compiler_trace_warnings" in tables:
                    warnings = [r[0] for r in db.execute("SELECT warning FROM compiler_trace_warnings WHERE build_id=?", (query.build,))]
                if "compiler_rule_returns" in tables:
                    observed_returns = set(observation.returns) if observation else None
                    rows = db.execute("""SELECT body,digest FROM compiler_rule_returns JOIN compiler_blobs USING(digest)
                        WHERE build_id=? AND instr(json_extract(body,'$.text'),?)>0""", (query.build, query.key))
                    for row in rows:
                        if observed_returns is not None and row[1] not in observed_returns:
                            continue
                        witness = RuleReturn.model_validate_json(row[0])
                        start = message.find(witness.text)
                        while start >= 0:
                            if start <= query.position and query.position + len(query.key) <= start + len(witness.text):
                                witnesses.append(ObservedRule(site=witness.site, category=witness.category,
                                    caller=witness.caller, digest=witness.source_digest, length=len(witness.text)))
                                break
                            start = message.find(witness.text, start + 1)
            candidates = {key for span in spans for key in span.keys}
            ids = {c.record_id for c in built.semantic.occurrences if c.key in candidates}
            records = [OriginalText(id=row.identity.key.record_id, contains=query.key in row.content)
                       for row in saved.snapshot.records if row.identity.key.record_id in ids]
            witnesses.sort(key=attrgetter("length"))
            return LiteralInspection(spans=spans, witnesses=witnesses, records=records, warnings=warnings).model_dump(mode="json")  # pm-lint: allow PM007 -- selected literal and code witnesses for the prompt inspector
        if query.op == "build":
            with closing(self.store.connect()) as db:
                sources: list[SourceFile] = []
                if observation:
                    sources = [SourceFile(path=file.path, digest=file.digest) for file in observation.sources]
                elif "compiler_build_sources" in tables:
                    sources = [SourceFile(path=row[0], digest=row[1]) for row in db.execute(
                        "SELECT path,digest FROM compiler_build_sources WHERE build_id=? ORDER BY path", (query.build,))]
            with closing(self.store.connect()) as db:
                related_runs = StudyIndex(db, self.store, tables).related_runs(built.build_id, built.binding.bundle_id)
            messages = [PromptMessage(role=turn.role.value, text=display_text(turn.content), notes=turn.content.notes)
                        for turn in built.rendered.turns]
            document = PromptDocument(id=built.build_id, observation=observation_id, parent=built.parent_build_id, invocation=saved.snapshot.invocation_id,
                prompt=saved.plan.contract.prompt_id, version=saved.plan.compiler_version, model=built.binding.model_id,
                scope=saved.snapshot.scope, input=saved.snapshot.query, projection=saved.plan.spec.projection, budget=built.budget,
                spans=built.spans, messages=messages, decisions=built.decisions, aliases=built.aliases,
                sources=sources, hash=saved.request_hash, timings=self.store.timings(query.build), studies=related_runs)
            return document.model_dump(mode="json")  # pm-lint: allow PM007 -- prompt document HTTP response
        if query.op == "candidate":
            candidate = next((item for item in built.semantic.occurrences if item.key == query.key), None)
            if candidate is None:
                raise KeyError(f"Unknown candidate {query.key}.")
            record = next((item for item in saved.snapshot.records if item.identity.key.record_id == candidate.record_id), None)
            feature = next((item for item in saved.prepared.features if item.key == candidate.key), None)
            view = CandidateView(key=candidate.key, source=candidate.source, text=display_text(candidate.turn.content),
                    record_id=candidate.record_id, revision=candidate.revision, time=candidate.event_time.isoformat() if candidate.event_time else None,
                    required=candidate.required, citation_fields=candidate.cite_fields, record=record, features=feature)
            return view.model_dump(mode="json")  # pm-lint: allow PM007 -- candidate inspector HTTP response
        if query.op == "spec":
            return saved.plan.spec.model_dump(mode="json", exclude_defaults=True) | {"spec_version": 2}  # pm-lint: allow PM007 -- export the resolved recipe to the editor
        if query.op == "wire":
            return JSON.validate_json(saved.wire.body)
        if query.op == "wire_raw":
            return saved.wire.body
        if query.op == "attempts":
            attempts = [ModelAttempt(id=item.attempt_id, build=item.build_id, status=item.status, diagnostic=item.diagnostic,
                response=item.response, usage=item.usage, seconds=item.elapsed_seconds, posts=self.store.posts(item.attempt_id))
                for item in self.store.chain_attempts(query.build)]
            return [attempt.model_dump(mode="json") for attempt in attempts]  # pm-lint: allow PM007 -- model delivery inspector HTTP response
        raise ValueError(f"Unknown prompt inspector operation {query.op!r}.")
