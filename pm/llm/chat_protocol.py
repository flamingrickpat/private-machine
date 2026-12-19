"""Freeze the final chat request before transport. Offline replay uses the same encoder."""

from __future__ import annotations

from dataclasses import dataclass
import json
from operator import not_
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field
from pm.llm.config import ProviderSelection
from pm.context_render.prompt import RenderedPrompt, RenderSettings
from pm.llm.generation import GenerationSettings
from pm.llm.multimodal import encode_messages
from pm.llm.reasoning import ReasoningOptions


@dataclass(frozen=True, slots=True)
class FittedChatRequest:
    prompt: RenderedPrompt
    generation: GenerationSettings
    limits: RenderSettings
    expected_load_epoch: int | None = None


class ChatProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    endpoint: str
    model: str
    provider: str | None
    banned_providers: tuple[str, ...] = Field(default=(), exclude_if=not_)
    require_reasoning: bool
    output_tokens: int


class PreparedChat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    body: str
    reasoning_excluded: bool


def prepare_chat(request: FittedChatRequest, profile: ChatProfile, seed: int, *, canonical: bool = True) -> PreparedChat:
    """Encode the measured turns and resolved sampler for this profile, including routing."""
    prompt = request.prompt
    settings = request.generation
    limits = request.limits
    messages = prompt.turns
    maximum = settings.output_allowance(profile.output_tokens)
    reasoning = settings.reasoning
    tokens = settings.reasoning_tokens or settings.reasoning_budget_tokens
    if settings.reasoning_tokens is not None and settings.reasoning_budget_tokens is not None:
        raise ValueError("Specify one reasoning token allowance.")
    if reasoning is not None and (tokens is not None or settings.reasoning_effort is not None):
        raise ValueError("Use reasoning options or legacy aliases, not both.")
    if reasoning is None:
        thinking = settings.enable_thinking
        if thinking is None and settings.chat_template_kwargs is not None:
            thinking = settings.chat_template_kwargs.enable_thinking
        reasoning = ReasoningOptions(enabled=thinking, max_tokens=tokens, effort=settings.reasoning_effort)
    budget = settings.reasoning_budget
    if budget is not None:
        if settings.reasoning is not None or tokens is not None or settings.reasoning_effort is not None:
            raise ValueError("Choose a reasoning budget or explicit reasoning controls.")
        reasoning = budget.generation(context_window=limits.context_window, input_tokens=prompt.estimated_tokens,
                                      max_output_tokens=maximum)
    if profile.require_reasoning:
        reasoning = ReasoningOptions(enabled=True, max_tokens=reasoning.max_tokens,
            effort=None if reasoning.effort == "none" else reasoning.effort, exclude=reasoning.exclude)
    encoded = encode_messages(messages)
    outbound = settings.model_dump(  # pm-lint: allow PM007 -- chat protocol fields at the wire boundary
        mode="json", by_alias=True, exclude_none=True,
        exclude={"reasoning_budget", "reasoning", "enable_thinking", "reasoning_tokens", "reasoning_budget_tokens",
                 "reasoning_effort", "chat_template_kwargs"})
    if not settings.tools:
        outbound.pop("tools")
    if settings.max_tokens is None and settings.max_completion_tokens is None:
        outbound["max_tokens"] = maximum
    controls = reasoning.model_dump(exclude_none=True)  # pm-lint: allow PM007 -- reasoning wire options
    host = (urlsplit(profile.endpoint).hostname or "").lower()
    if host == "openrouter.ai":
        if controls:
            outbound["reasoning"] = controls
    else:
        template = settings.chat_template_kwargs.model_dump(exclude_none=True) if settings.chat_template_kwargs is not None else {}  # pm-lint: allow PM007 -- template wire options
        if reasoning.enabled is not None:
            template["enable_thinking"] = reasoning.enabled
        elif reasoning.max_tokens is not None:
            template["enable_thinking"] = True
        if reasoning.effort is not None:
            outbound["reasoning_effort"] = reasoning.effort
            template["enable_thinking"] = reasoning.effort != "none"
        if template:
            outbound["chat_template_kwargs"] = template
        if reasoning.max_tokens is not None:
            outbound["reasoning_budget_tokens"] = reasoning.max_tokens
        if reasoning.exclude is not None:
            outbound["reasoning"] = {"exclude": reasoning.exclude}
    outbound["model"] = profile.model
    outbound.update(encoded)
    outbound["stream"] = False
    routing = ProviderSelection.for_endpoint(profile.endpoint, profile.provider, profile.banned_providers)
    if routing is not None:
        routing.apply(outbound)
    outbound["seed"] = seed
    body = json.dumps(outbound, ensure_ascii=False, sort_keys=canonical, separators=(",", ":"), allow_nan=False)  # pm-lint: allow PM007 -- exact UTF-8 chat wire encoding
    return PreparedChat(body=body, reasoning_excluded=bool(reasoning.exclude))
