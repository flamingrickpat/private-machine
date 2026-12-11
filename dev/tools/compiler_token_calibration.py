"""Compare frozen compiler input estimates with usage from actual HTTP responses.

Run `python -m dev.tools.prompt_compiler calibrate-tokens --db TRACE.sqlite`.
Use --manifest with session_id, split and database for each independently
identified workload session. Paths in the manifest are relative to its file.
No inference, fitting-policy change or deployment write occurs.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from pm.utils.llm_validation import format_error
from pm.context_render.budget import TokenEstimator
from pm.context_render.compiler_trace import SavedBuild, TraceStore
from pm.context_render.turns import Content, Media, Role, Text, Turn, VideoFrames
from pm.llm.generation import GenerationSettings
from pm.llm.protocol_context import protocol_token_allowance


class ReportRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class TraceSession(ReportRecord):
    session_id: str = Field(min_length=1)
    split: Literal["reference", "validation"]
    database: Path
    build_ids: tuple[str, ...] = ()


class CalibrationManifest(ReportRecord):
    sessions: tuple[TraceSession, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_sessions(self) -> Self:
        if len({s.session_id for s in self.sessions}) != len(self.sessions):
            raise ValueError("Assign one entry to each independently collected session.")
        return self


class UsageDetails(BaseModel):
    cached_tokens: int | None = None


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tokens_details: UsageDetails | None = None


class Choice(BaseModel):
    finish_reason: str | None = None


class ProviderReply(BaseModel):
    model: str | None = None
    provider: str | None = None
    usage: Usage | None = None
    choices: tuple[Choice, ...] = ()


class ProtocolIdentity(BaseModel):
    """Only fields that change input tokenization participate in overlap detection."""

    messages: tuple[dict[str, JsonValue], ...]  # pm-lint: allow PM004 -- immutable foreign provider message
    tools: tuple[dict[str, JsonValue], ...] = ()  # pm-lint: allow PM004 -- immutable foreign tool definitions
    response_format: dict[str, JsonValue] | None = None  # pm-lint: allow PM004 -- foreign schema protocol
    chat_template_kwargs: dict[str, JsonValue] | None = None  # pm-lint: allow PM004 -- foreign template options


class Contributions(ReportRecord):
    """Sequential marginal estimates. Tool result IDs are part of required role framing."""

    framing: int
    text: int
    tool_messages: int
    provider_state: int
    media: int
    tool_definitions: int
    response_protocol: int
    template_options: int


def contributions(saved: SavedBuild) -> Contributions:
    prompt = saved.built
    limits = prompt.binding.render_settings
    archived_version = prompt.binding.counter_version
    if not archived_version or archived_version != version("tiktoken"):
        raise ValueError(f"tiktoken revision mismatch: trace {archived_version!r}, installed {version('tiktoken')}.")
    estimator = TokenEstimator(estimate_factor=limits.estimate_factor)
    turns = prompt.rendered.turns
    frames: list[Turn] = []
    texts: list[Turn] = []
    tools: list[Turn] = []
    states: list[Turn] = []
    for turn in turns:
        frame = Turn(turn.role, tool_call_id=turn.tool_call_id)
        frames.append(frame)
        plain = Content(tuple(part for part in turn.content.parts if isinstance(part, Text)), notes=turn.content.notes)
        texts.append(frame if turn.role is Role.Tool else Turn(turn.role, plain))
        tools.append(Turn(turn.role, plain, turn.tool_calls, turn.tool_call_id, turn.name))
        states.append(Turn(turn.role, plain, turn.tool_calls, turn.tool_call_id, turn.name, turn.provider_state))
    framing = estimator.estimate(frames)
    text = estimator.estimate(texts)
    tool = estimator.estimate(tools)
    state = estimator.estimate(states)
    full = estimator.estimate(turns)
    sampler = prompt.generation
    tools_only = GenerationSettings(tools=sampler.tools)
    schema_and_tools = GenerationSettings(tools=sampler.tools, response_format=sampler.response_format)
    tool_protocol = protocol_token_allowance(tools_only, estimator)
    schema_protocol = protocol_token_allowance(schema_and_tools, estimator)
    protocol = protocol_token_allowance(sampler, estimator)
    if full != prompt.budget.estimated_tokens or protocol != prompt.budget.protocol_tokens:
        raise ValueError("Current counter cannot reproduce archived message and protocol totals.")
    return Contributions(framing=framing, text=text-framing, tool_messages=tool-text, provider_state=state-tool,
        media=full-state, tool_definitions=tool_protocol, response_protocol=schema_protocol-tool_protocol,
        template_options=protocol-schema_protocol)


class TokenCase(ReportRecord):
    session_id: str
    split: Literal["reference", "validation"]
    invocation_id: str
    build_id: str
    attempt_id: str
    post_id: str
    profile: str
    counter: str
    model: str
    provider: str | None
    input_hash: str
    flags: tuple[str, ...]
    step: str | None
    status_code: int | None
    finish_reasons: tuple[str, ...]
    cache_header: str | None
    cached_tokens: int | None
    input_ceiling: int
    reserved_output: int
    estimated_input: int
    actual_input: int | None
    actual_output: int | None
    input_over_ceiling: bool | None
    percentage_error: float | None
    contributions: Contributions | None
    unsupported: tuple[str, ...]


class SessionCases(ReportRecord):
    session_id: str
    unposted_builds: int
    attempts_without_posts: int
    rows: tuple[TokenCase, ...]


def read_session(session: TraceSession, directory: Path) -> SessionCases:
    store = TraceStore(directory / session.database, read_only=True)
    builds = session.build_ids or tuple(row.build_id for row in store.builds())
    rows: list[TokenCase] = []
    unposted = 0
    without_posts = 0
    with closing(store.connect()) as db:
        for build_id in builds:
            saved = store.load(build_id)
            prompt = saved.built
            budget = prompt.budget
            problems: list[str] = []
            components: Contributions | None = None
            try:
                components = contributions(saved)
            except (TypeError, ValueError) as error:
                problems.append(format_error(error))
            protocol = ProtocolIdentity.model_validate_json(saved.wire.body)
            canonical = json.dumps(protocol.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))  # pm-lint: allow PM007 -- hash canonical prepared input for split-overlap checks
            input_hash = sha256(canonical.encode()).hexdigest()
            estimated = budget.estimated_tokens + budget.protocol_tokens
            ceiling = budget.input_ceiling + budget.protocol_tokens
            step = saved.continuation.step_name if saved.continuation is not None else None
            flags = [prompt.presentation.style.value]
            flags.append("native_schema" if protocol.response_format else "text_response")
            if prompt.generation.tools:
                flags.append("tool_definition")
            for turn in prompt.rendered.turns:
                if turn.tool_calls or turn.role is Role.Tool:
                    flags.append("tool_turn")
                if turn.provider_state is not None:
                    flags.append("provider_state")
                for part in turn.content.parts:
                    if isinstance(part, Media):
                        flags.append(part.kind.value)
                    elif isinstance(part, VideoFrames):
                        flags.append("video_frames")
            if step:
                flags.append("step")
            attempts = store.attempts(build_id)
            if not attempts:
                unposted += 1
            for attempt in attempts:
                if attempt.wire != saved.wire or attempt.request_hash != saved.request_hash:
                    raise ValueError(f"Attempt {attempt.attempt_id} differs from its stored wire.")
                posts = store.posts(attempt.attempt_id)
                if not posts:
                    without_posts += 1
                for post in posts:
                    response_row = db.execute("SELECT response FROM compiler_posts WHERE post_id=?", (post.post_id,)).fetchone()
                    reply = ProviderReply()
                    notes = list(problems)
                    if response_row[0] is not None and post.status_code is not None and 200 <= post.status_code < 300:
                        try:
                            reply = ProviderReply.model_validate_json(response_row[0])
                        except ValueError as error:
                            notes.append(f"Unrecognized provider usage: {format_error(error)}")
                    usage = reply.usage or Usage()
                    actual = usage.prompt_tokens
                    if actual is None or actual <= 0:
                        notes.append("Physical POST has no positive provider-reported input usage.")
                    details = usage.prompt_tokens_details
                    cached = details.cached_tokens if details else None
                    post_flags = list(dict.fromkeys(flags))
                    if cached is None:
                        post_flags.append("cache_unknown")
                    else:
                        post_flags.append("cache_hit" if cached > 0 else "cache_miss")
                    if saved.continuation is not None and attempt.parent_attempt is not None:
                        parent = db.execute("SELECT json_extract(receipt,'$.status') FROM compiler_attempts WHERE attempt_id=?",
                                            (attempt.parent_attempt,)).fetchone()
                        if parent is not None and parent[0] == "rejected":
                            post_flags.append("repair")
                    finishes = tuple(choice.finish_reason for choice in reply.choices if choice.finish_reason)
                    if "length" in finishes:
                        post_flags.append("output_clipped")
                    error_pct = 100 * (estimated-actual) / actual if actual is not None and actual > 0 else None
                    rows.append(TokenCase(session_id=session.session_id, split=session.split, invocation_id=saved.snapshot.invocation_id,
                        build_id=build_id, attempt_id=attempt.attempt_id, post_id=post.post_id, profile=prompt.binding.model_profile,
                        counter=budget.counter, model=reply.model or prompt.binding.model_id, provider=reply.provider or attempt.provider,
                        input_hash=input_hash, flags=tuple(post_flags), step=step, status_code=post.status_code, finish_reasons=finishes,
                        cache_header=post.cache_status, cached_tokens=cached, input_ceiling=ceiling, reserved_output=budget.reserved_output_tokens,
                        estimated_input=estimated, actual_input=actual, actual_output=usage.completion_tokens,
                        input_over_ceiling=actual > ceiling if actual is not None else None, percentage_error=error_pct,
                        contributions=components, unsupported=tuple(notes)))
    return SessionCases(session_id=session.session_id, unposted_builds=unposted, attempts_without_posts=without_posts, rows=tuple(rows))


class ErrorDistribution(ReportRecord):
    count: int
    sessions: tuple[str, ...]
    mean_absolute_pct: float
    median_absolute_pct: float
    p95_absolute_pct: float
    maximum_absolute_pct: float
    worst_underestimate_pct: float
    underestimated_count: int
    output_clipped_count: int
    over_input_ceiling_count: int


def distribution(rows: list[TokenCase], multiplier: float = 1) -> ErrorDistribution | None:
    errors: list[float] = []
    sessions: set[str] = set()
    for row in rows:
        if row.actual_input is not None and row.actual_input > 0:
            errors.append(100 * (row.estimated_input * multiplier - row.actual_input) / row.actual_input)
            sessions.add(row.session_id)
    if not errors:
        return None
    absolute = sorted(abs(error) for error in errors)
    return ErrorDistribution(count=len(errors), sessions=tuple(sorted(sessions)), mean_absolute_pct=mean(absolute),
        median_absolute_pct=median(absolute), p95_absolute_pct=absolute[math.ceil(0.95 * len(errors)) - 1],
        maximum_absolute_pct=max(absolute), worst_underestimate_pct=max(0, -min(errors)),
        underestimated_count=sum(error < 0 for error in errors), output_clipped_count=sum("output_clipped" in row.flags for row in rows),
        over_input_ceiling_count=sum(row.input_over_ceiling is True for row in rows))


COVERAGE = ("compact", "markdown", "xml", "text_response", "native_schema", "tool_definition", "tool_turn",
            "provider_state", "image", "audio", "video", "video_frames", "file", "step", "repair", "cache_hit", "cache_miss")


class Stratum(ReportRecord):
    flag: str
    reference: ErrorDistribution | None
    validation: ErrorDistribution | None


class ProfileReport(ReportRecord):
    profile: str
    models: tuple[str, ...]
    providers: tuple[str, ...]
    counters: tuple[str, ...]
    reference: ErrorDistribution | None
    validation: ErrorDistribution | None
    reference_median_multiplier: float | None
    calibrated_validation: ErrorDistribution | None
    strata: tuple[Stratum, ...]
    missing_validation_coverage: tuple[str, ...]
    bound_diagnostics: tuple[str, ...]


class CalibrationReport(ReportRecord):
    version: Literal[1] = 1
    profiles: tuple[ProfileReport, ...]
    sessions: tuple[SessionCases, ...]
    claimed_ape_pct: float | None
    notes: tuple[str, ...]


def held_out_bound(rows: list[TokenCase], multiplier: float | None, bound: float) -> list[str]:
    """Test a predeclared calibrated bound for 95% of independent sessions at 95% confidence."""
    diagnostics: list[str] = []
    if multiplier is None:
        return ["No reference multiplier could be estimated."]
    maxima: dict[str, float] = {}  # pm-lint: allow PM004 -- worst held-out error by independent session
    for row in rows:
        if row.actual_input is None or row.actual_input <= 0 or row.unsupported:
            diagnostics.append(f"Post {row.post_id} lacks matching usage or complete counter coverage.")
            continue
        error = 100 * abs(row.estimated_input * multiplier - row.actual_input) / row.actual_input
        maxima[row.session_id] = max(error, maxima.get(row.session_id, 0.0))
    count = len(maxima.values())
    failed = sum(error > bound for error in maxima.values())
    # Exact one-sided binomial test at the boundary of the claimed 5% exceedance rate.
    # Using log probabilities avoids underflow of the first term for large samples.
    tail_probability = math.fsum(math.exp(math.lgamma(count+1) - math.lgamma(k+1) - math.lgamma(count-k+1)
                                     + k * math.log(.05) + (count-k) * math.log(.95)) for k in range(failed+1))
    if tail_probability > 0.05:
        diagnostics.append(f"{failed}/{count} independent validation sessions exceeded {bound:g}% APE; "
                           f"one-sided binomial p={tail_probability:.5g}. Even zero exceedances require 59 sessions.")
    return diagnostics


def report(manifest: CalibrationManifest, directory: Path, bound: float | None) -> CalibrationReport:
    if bound is not None and (not math.isfinite(bound) or bound < 0):
        raise ValueError("The claimed percentage bound must be finite and nonnegative.")
    sessions = tuple(read_session(session, directory) for session in manifest.sessions)
    by_profile: dict[str, list[TokenCase]] = {}  # pm-lint: allow PM004 -- against one frozen serving profile
    owners: dict[str, str] = {}  # pm-lint: allow PM004 -- session identified by captured invocation or prepared input
    for session in sessions:
        for row in session.rows:
            for key in ("invocation:" + row.invocation_id, "input:" + row.input_hash, "post:" + row.post_id):
                prior = owners.setdefault(key, row.session_id)
                if prior != row.session_id:
                    raise ValueError(f"Sessions {prior!r} and {row.session_id!r} share {key}. They are not independent.")
            by_profile.setdefault(row.profile, []).append(row)
    reports: list[ProfileReport] = []
    for profile, rows in sorted(by_profile.items()):
        references = [row for row in rows if row.split == "reference"]
        validation = [row for row in rows if row.split == "validation"]
        ratios = [row.actual_input / row.estimated_input for row in references if row.actual_input and not row.unsupported]
        multiplier = median(ratios) if ratios else None
        strata: list[Stratum] = []
        missing: list[str] = []
        diagnostics: list[str] = []
        for flag in COVERAGE:
            train = distribution([row for row in references if flag in row.flags])
            held_out = distribution([row for row in validation if flag in row.flags])
            if train is not None or held_out is not None:
                strata.append(Stratum(flag=flag, reference=train, validation=held_out))
            if held_out is None:
                missing.append(flag)
                if bound is not None and train is not None:
                    diagnostics.append(f"No independent validation example of {flag}.")
        if bound is not None:
            diagnostics.extend(held_out_bound(validation, multiplier, bound))
            for session in sessions:
                if not session.rows or session.attempts_without_posts:
                    diagnostics.append(f"{session.session_id} lacks physical POST coverage.")
        reports.append(ProfileReport(profile=profile, models=tuple(sorted({row.model for row in rows})),
            providers=tuple(sorted({row.provider or "unknown" for row in rows})), counters=tuple(sorted({row.counter for row in rows})),
            reference=distribution(references), validation=distribution(validation), reference_median_multiplier=multiplier,
            calibrated_validation=distribution(validation, multiplier) if multiplier is not None else None,
            strata=tuple(strata), missing_validation_coverage=tuple(missing), bound_diagnostics=tuple(diagnostics)))
    return CalibrationReport(profiles=tuple(reports), sessions=sessions, claimed_ape_pct=bound, notes=(
        "APE uses full reported prompt tokens, including cached input. The estimator includes message and protocol allowances.",
        "Component estimates are sequential marginals, in recorded order. Provider-specific component usage and silent input truncation are unknown.",
        "p95 is the nearest-rank empirical percentile. A reported length finish is output clipping. Small samples establish no upper bound.",
        "The reference median of actual/estimated fits a diagnostic multiplier. Validation keeps this multiplier frozen.",
        "A bound applies only to the scoped request population and independent sessions declared by the operator. Production budgets are unchanged."))


class Options(ReportRecord):
    db: Path | None
    manifest: Path | None
    output: Path | None
    verify_bound: float | None


def summary(report: CalibrationReport) -> str:
    lines: list[str] = []
    for group in report.profiles:
        lines.append(f"Profile {group.profile} ({', '.join(group.models)}; providers {', '.join(group.providers)})")
        for name, values in (("Reference", group.reference), ("Validation", group.validation),
                             ("Validation with reference multiplier", group.calibrated_validation)):
            if values is None:
                lines.append(f"{name}: no measured coverage.")
            else:
                lines.append(f"{name}: {values.count} POSTs from {', '.join(values.sessions)}. "
                    f"Absolute error mean {values.mean_absolute_pct:.2f}%, median {values.median_absolute_pct:.2f}%, "
                    f"p95 {values.p95_absolute_pct:.2f}%, max {values.maximum_absolute_pct:.2f}%. "
                    f"Worst underestimate {values.worst_underestimate_pct:.2f}%. "
                    f"{values.output_clipped_count} output length finishes, {values.over_input_ceiling_count} inputs over ceiling.")
        lines.append(f"Reference median multiplier: {group.reference_median_multiplier}")
        lines.append(f"Missing validation coverage: {', '.join(group.missing_validation_coverage) or 'none'}")
        if report.claimed_ape_pct is not None:
            lines.extend(group.bound_diagnostics or (f"Held-out sessions support the scoped {report.claimed_ape_pct:g}% bound.",))
    for session in report.sessions:
        lines.append(f"{session.session_id}: {len(session.rows)} physical POSTs, {session.unposted_builds} unposted builds, "
                     f"{session.attempts_without_posts} attempts without a POST.")
        for row in session.rows:
            lines.append(f"  {row.build_id[:12]} {row.post_id[:12]} estimate {row.estimated_input}, actual {row.actual_input}, "
                         f"cached {row.cached_tokens}, step {row.step}, {', '.join(row.flags)}")
            parts = row.contributions
            if parts is not None:
                lines.append(f"    framing {parts.framing}, text {parts.text}, tool messages {parts.tool_messages}, "
                    f"provider state {parts.provider_state}, media {parts.media}, tool definitions {parts.tool_definitions}, "
                    f"response protocol {parts.response_protocol}, template options {parts.template_options} tokens")
            lines.extend("  Unsupported: " + issue for issue in row.unsupported)
    lines.extend(report.notes)
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", type=Path, help="Single reference trace for descriptive measurements")
    source.add_argument("--manifest", type=Path, help='JSON: {"sessions":[{"session_id":"...","split":"reference|validation","database":"..."}]}')
    parser.add_argument("--output", type=Path, help="Write all per-POST contributions, strata and flags as JSON")
    parser.add_argument("--verify-bound", type=float, help="Require a calibrated held-out 95%% session bound at 95%% confidence, in APE percent")
    options = Options.model_validate(parser.parse_args(argv), from_attributes=True)
    if options.manifest is not None:
        manifest = CalibrationManifest.model_validate_json(options.manifest.read_bytes())
        directory = options.manifest.resolve().parent
    else:
        assert options.db is not None
        database = options.db.resolve()
        directory = database.parent
        manifest = CalibrationManifest(sessions=(TraceSession(session_id=str(database), split="reference", database=database),))
    result = report(manifest, directory, options.verify_bound)
    print(summary(result))
    if options.output is not None:
        options.output.write_text(result.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- persisted diagnostic report
    if options.verify_bound is not None and (not result.profiles or any(group.bound_diagnostics for group in result.profiles)):
        return 2
    return 0
