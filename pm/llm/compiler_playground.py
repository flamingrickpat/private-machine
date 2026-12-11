"""Recompile a captured invocation with an explicit recipe. Preview uses the captured model profile and opens no network session."""

from pydantic import BaseModel, ConfigDict

from pm.context_render.compiler import BuildSnapshot, BuiltPrompt, ResolvedSpec
from pm.context_render.compiler.preparation import PromptInputs
from pm.context_render.compiler_trace import SavedBuild, TraceStore, encode_built, request_identity
from pm.context_render.prompt import RenderSettings
from pm.llm.generation import GenerationSettings
from pm.llm.protocol_context import reserve_protocol
from pm.llm.prompt_compiler import CompilerRuntime


class PromptRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: ResolvedSpec
    generation: GenerationSettings
    seed: int


def preview_prompt(store: TraceStore, source: SavedBuild, recipe: PromptRecipe, snapshot: BuildSnapshot) -> BuiltPrompt:
    """Refit the source view and retain the exact hypothetical request on the playground database."""
    limits = source.plan.binding.render_settings
    base_limits = RenderSettings(context_window=limits.context_window, input_fraction=limits.input_fraction,
        reserved_output_tokens=recipe.generation.output_allowance(limits.reserved_output_tokens),
        correction_tokens=limits.correction_tokens, estimate_factor=limits.estimate_factor)
    binding = source.plan.binding.model_copy(update={"generation": recipe.generation, "seed": recipe.seed,  # pm-lint: allow PM005 -- change the frozen binding for the isolated preview
        "render_settings": reserve_protocol(base_limits, recipe.generation)})  # pm-lint: allow PM005 -- frozen preview binding
    plan = CompilerRuntime.candidate_plan(source.plan.contract, recipe.spec, binding)
    if recipe.spec.oracles or any(policy.brief for policy in recipe.spec.sources):
        prepared = source.prepared
    else:
        prepared = PromptInputs().capture(plan, snapshot)
    built = plan.build(snapshot, prepared)
    wire = encode_built(built)
    store.save(SavedBuild(plan=plan, snapshot=snapshot, built=built, prepared=prepared, wire=wire,
                          request_hash=request_identity(binding.model_profile, wire)))
    return built
