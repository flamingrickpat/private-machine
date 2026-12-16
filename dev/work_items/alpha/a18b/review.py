"""Review immutable packets through fresh, stateless model calls.

The model sees one system instruction and one JSON data turn. It receives no
scenario direction, earlier rating, private history or other review. Invalid
output remains on disk and raises; a valid low score is never regenerated.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from functools import cache
from pathlib import Path
from threading import Event

import yaml
from pydantic import JsonValue, ValidationError

from dev.work_items.alpha.a18b.constants import MAX_TEST_INPUT_TOKENS, REVIEW_CRITERIA_PER_CALL, REVIEW_REASONING_TOKENS
from dev.work_items.alpha.a18b.policy import CitationError, Closed, JessePacket, Judgment, Review, ReviewPacket, validate_review
from dev.work_items.alpha.shared.evidence import save_json
from dev.work_items.alpha.a18b.review_assessment import EDITOR, GROUNDING, ReviewObservations, review_schema, review_snapshot
from pm.context_render.compiler import ResolvedSpec
from pm.llm.completion import AnswerAttemptsExhausted, ProviderTokenUsage
from pm.llm.generation import GenerationSettings, ResponseFormat, ResponseSchema
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.context_render.turns import Role, Turn
from pm.llm.context_window import estimate_tokens
from pm.llm.reasoning import ReasoningOptions

HERE = Path(__file__).resolve().parent


class CitationRepair(Closed):
    """Copy one source span, or return null when the source cannot support it."""

    quote: str | None


class ReviewProtocolError(ValueError):
    """A reviewer supplied no valid judgment. The case needs human inspection."""


class PanelPrompts(Closed):
    editor: str
    grounding: str
    panel_assessment: str
    jesse: str
    citation_repair: str


@cache
def prompts() -> PanelPrompts:
    """Read versioned instructions. No role receives the whole prompt file."""
    return PanelPrompts.model_validate(yaml.safe_load((HERE / "prompts.yaml").read_text(encoding="utf-8")))


def review_turns(packet: ReviewPacket) -> list[Turn]:
    """Serialize the closed packet as data, without transcript role promotion."""
    instructions = prompts()
    role = instructions.editor if packet.audience == "editor" else instructions.grounding
    return [Turn(Role.System, role.rstrip() + "\n\n" + instructions.panel_assessment), Turn(Role.User, packet.model_dump_json())]


def input_budget(model_name: str, turns: list[Turn], *, schema: dict[str, JsonValue] | None = None) -> tuple[int, str]:
    """Bound a test-agent input, including its response schema when supplied.

    The schema is an extra estimation turn only. It never becomes a model
    message. Over-budget input raises before inference, without truncation.
    """
    measured = [*turns, Turn(Role.User, json.dumps(schema))] if schema is not None else turns
    tokens, measurement = estimate_tokens(model_name, measured)
    if tokens > MAX_TEST_INPUT_TOKENS:
        raise ValueError(f"The test-agent input exceeds its {MAX_TEST_INPUT_TOKENS} estimated-token allowance. Nothing was truncated.")
    return tokens, measurement


def validate_provider_budget(usage: ProviderTokenUsage) -> None:
    """Reject a result when reported input exceeds the shared test allowance."""
    reported = usage.prompt_tokens
    if reported is not None and reported > MAX_TEST_INPUT_TOKENS:
        raise ValueError("The provider reported test input above the context allowance. This result cannot establish acceptance.")


def review_parts(packet: ReviewPacket) -> tuple[ReviewPacket, ...]:
    """Partition criteria without dropping, duplicating, or summarizing evidence."""
    return tuple(packet.model_copy(update={"criteria": packet.criteria[index:index + REVIEW_CRITERIA_PER_CALL]})
                 for index in range(0, len(packet.criteria), REVIEW_CRITERIA_PER_CALL))


def evaluate_panel(model: LazyStageModel, packet: ReviewPacket, out: Path, *, cancel: Event | None = None) -> Review:
    """Review small criterion groups in fresh contexts, then join exact judgments.

    Calls share only the original admissible evidence. No call receives an
    earlier judgment or summary. A missing group leaves the panel incomplete.
    """
    parts = review_parts(packet)
    if len(parts) == 1:
        return evaluate(model, packet, out, cancel=cancel)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "panel-plan.json", {"max_input_tokens": MAX_TEST_INPUT_TOKENS,
        "criteria_per_call": REVIEW_CRITERIA_PER_CALL,
        "groups": [[item.id for item in part.criteria] for part in parts]})
    reviews = []
    for index, part in enumerate(parts, start=1):
        target = out / f"part-{index:02}"
        try:
            reviews.append(evaluate(model, part, target, cancel=cancel))
        except ReviewProtocolError as error:
            # Invalid model output cannot erase the other independent calls.
            # This host disposition earns no credit and is not a model verdict.
            save_json(target / "human-review.json", {"kind": "reviewer protocol failure", "error": str(error)})
            reviews.append(Review(judgments=tuple(Judgment(criterion_id=item.id, verdict="uncertain",
                reason=f"Reviewer output was invalid. Human review required: {error}") for item in part.criteria),
                summary="Reviewer protocol failure. Human review is required."))
    result = Review(judgments=tuple(item for review in reviews for item in review.judgments),
                    summary="\n".join(f"Group {index}: {review.summary}" for index, review in enumerate(reviews, start=1)))
    validate_review(result, packet)
    save_json(out / "review.json", result.model_dump(mode="json"))
    return result


def exact_quote_span(source: str, attempted: str) -> str | None:
    """Return a unique exact span with the same words, or reject the repair.

    Punctuation, whitespace, case and apostrophe typography can differ.
    Every word and its order must match. The returned span preserves original
    source case. Ambiguous matches return None.
    The result always comes from the original source, never a paraphrase.
    """
    if attempted and attempted in source:
        return attempted
    pattern = r"\w+(?:['â€™]\w+)*"
    original = list(re.finditer(pattern, source))
    wanted = [match.group().replace("â€™", "'").casefold() for match in re.finditer(pattern, attempted)]
    if not wanted:
        return None
    tokens = [match.group().replace("â€™", "'").casefold() for match in original]
    matches = [index for index in range(len(tokens) - len(wanted) + 1)
               if tokens[index:index + len(wanted)] == wanted]
    if len(matches) != 1:
        return None
    start = matches[0]
    return source[original[start].start():original[start + len(wanted) - 1].end()]


def evaluate(model: LazyStageModel, packet: ReviewPacket, out: Path, *, cancel: Event | None = None,
             recipe: ResolvedSpec | None = None, seed: int | None = None) -> Review:
    """Review frozen evidence and retain unresolved citations for human inspection.

    Syntax repair never rerolls a valid judgment. Citation repair sees one source
    without its verdict. An unsupported citation earns uncertainty, not a pass.
    Cancellation and ordinary Python or provider errors propagate unchanged.
    """
    out.mkdir(parents=True, exist_ok=False)
    encoded = packet.model_dump_json().encode("utf-8")
    (out / "packet.json").write_bytes(encoded)
    packet_hash = hashlib.sha256(encoded).hexdigest()
    snapshot = review_snapshot(packet, review_turns(packet)[0].content.text, packet_hash)
    contract = EDITOR if packet.audience == "editor" else GROUNDING
    schema = review_schema(packet)
    response_format = ResponseFormat(type="json_schema", json_schema=ResponseSchema(name="a18b_observations", schema_body=schema))
    session = ModelSession(model, cancel)
    runtime = CompilerRuntime(session, out / "compiler.sqlite")
    settings = GenerationSettings(temperature=0.2, reasoning=ReasoningOptions(max_tokens=REVIEW_REASONING_TOKENS),
                                  response_format=response_format)
    binding = runtime.bind(contract.prompt_id, ReviewObservations, settings, seed=seed)
    if recipe is None:
        baseline = ResolvedSpec.load(HERE / f"{packet.audience}.yaml")
        plan = runtime.pin(contract, baseline, binding, packet.audience)
    else:
        plan = runtime.candidate_plan(contract, recipe, binding)
    built = runtime.build(plan, snapshot)
    runtime.record_input(built, packet)
    turns = list(built.rendered.turns)
    # This boundary excludes reviewer feedback and hidden fields even for candidate recipes.
    if len(turns) != 2 or turns[0].role != Role.System or turns[1] != Turn(Role.User, encoded.decode("utf-8")):
        raise ValueError("A blinded review requires the entire frozen packet once as its sole user turn.")
    tokens, measurement = input_budget(model.connection.model, turns, schema=schema)
    save_json(out / "request.json", {"messages": [{"role": row.role.value, "content": row.content.text} for row in turns],
        "packet_sha256": packet_hash, "estimated_input_tokens": tokens, "measurement": measurement,
        "model": model.connection.model, "prompt_version": "a18b.review.v9", "build_id": built.build_id,
        "max_input_tokens": MAX_TEST_INPUT_TOKENS, "estimate_includes_response_schema": True,
        "system_prompt_sha256": hashlib.sha256(turns[0].content.text.encode("utf-8")).hexdigest()})
    try:
        observations = runtime.complete(built, ReviewObservations, packet, max_attempts=3, include_failed_output=True,
            max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
    except AnswerAttemptsExhausted as error:
        raise ReviewProtocolError(f"Invalid panel answer for build {built.build_id}: {error}") from error
    attempts = runtime.store.chain_attempts(built.build_id)
    for attempt in attempts:
        if attempt.usage is not None:
            validate_provider_budget(attempt.usage)
    save_json(out / "observations.json", observations.model_dump(mode="json"))
    review = observations.scored_review()
    try:
        validate_review(review, packet)
    except CitationError:
        texts = {item.id: item.text for item in (*packet.conversation, *packet.facts)}
        bad = [(judgment_index, citation_index, citation) for judgment_index, judgment in enumerate(review.judgments)
               for citation_index, citation in enumerate(judgment.citations) if citation.quote not in texts[citation.source_id]]
        data = review.model_dump(mode="json")
        unresolved = set()
        normalization = []
        for index, (judgment_index, citation_index, citation) in enumerate(bad):
            source = texts[citation.source_id]
            span = exact_quote_span(source, citation.quote)
            if span is not None:
                normalization.append({"index": index, "quote": span})
            else:
                repair_input = {"source": source, "attempted_quote": citation.quote}
                repair_turns = [Turn(Role.System, prompts().citation_repair),
                                Turn(Role.User, json.dumps(repair_input, ensure_ascii=False))]
                repair_root = out / f"citation-repair-{index:02}"
                save_json(repair_root / "input.json", repair_input)
                try:
                    repair = repair_citation(model, repair_turns, repair_root, cancel=cancel)
                    span = exact_quote_span(source, repair.quote or "")
                except ReviewProtocolError:
                    span = None
            if span is None:
                unresolved.add(judgment_index)
            else:
                data["judgments"][judgment_index]["citations"][citation_index]["quote"] = span
        save_json(out / "citation-normalization.json", {"policy": "unique word span; restore original source typography and case",
            "spans": normalization})
        if unresolved:
            save_json(out / "human-review.json", {"kind": "unverifiable reviewer citation",
                "original_judgments": [review.judgments[index].model_dump(mode="json") for index in sorted(unresolved)]})
            for index in unresolved:
                judgment = data["judgments"][index]
                judgment["verdict"] = "uncertain"
                judgment["reason"] = "A reviewer citation could not be verified. Human review required. " + judgment["reason"]
                judgment["citations"] = [item for item in judgment["citations"] if item["quote"] in texts[item["source_id"]]]
        review = Review.model_validate(data)
        validate_review(review, packet)
    except ValueError as error:
        raise ReviewProtocolError(str(error)) from error
    save_json(out / "review.json", review.model_dump(mode="json"))
    return review


def repair_citation(model: LazyStageModel, turns: list[Turn], out: Path, *, cancel: Event | None) -> CitationRepair:
    """Repair malformed reviewer JSON up to three times, without score-based retries.

    Each attempt retains its exact request and output. Repairs keep the original
    evidence and the latest rejected answer. Provider and logic errors propagate.
    """
    schema = CitationRepair.model_json_schema()
    current = turns
    for attempt in range(1, 4):
        target = out if attempt == 1 else out / f"format-repair-{attempt:02}"
        tokens, measurement = input_budget(model.connection.model, current, schema=schema)
        save_json(target / "wire-request.json", {"messages": [{"role": row.role.value, "content": row.content.text} for row in current],
            "schema": schema, "estimated_input_tokens": tokens, "measurement": measurement})
        started = time.monotonic()
        settings = GenerationSettings(temperature=0, reasoning=ReasoningOptions(enabled=False),
            response_format=ResponseFormat(type="json_schema", json_schema=ResponseSchema(name="a18b_citationrepair", schema_body=schema)))
        completion = model.complete_result(current, settings=settings, cancel=cancel)
        save_json(target / "raw.json", {"text": completion.text, "usage": completion.usage.model_dump(exclude_none=True), "model": completion.model,
            "elapsed_seconds": round(time.monotonic() - started, 3)})
        validate_provider_budget(completion.usage)
        try:
            return CitationRepair.model_validate_json(completion.text)
        except ValidationError as error:
            save_json(target / "format-error.json", {"error": str(error)})
            current = [*turns, Turn(Role.Assistant, completion.text), Turn(Role.User,
                f"The output failed format validation: {error}\n"
                "Correct the JSON format only. Preserve the original judgment and evidence. "
                "Return the required object without Markdown fences.")]
    raise ReviewProtocolError("The reviewer returned malformed JSON after three attempts.")


def compose(model: LazyStageModel, packet: JessePacket, *, cancel: Event | None = None) -> str:
    """Generate one human message from public speech and one current beat."""
    turns = [Turn(Role.System, prompts().jesse), Turn(Role.User, packet.model_dump_json())]
    input_budget(model.connection.model, turns)
    completion = model.complete_result(turns, settings=GenerationSettings(temperature=0.85, reasoning=ReasoningOptions(enabled=False)), cancel=cancel)
    validate_provider_budget(completion.usage)
    text = completion.text.strip()
    if not text:
        raise ValueError("Jesse returned no public message.")
    return text
