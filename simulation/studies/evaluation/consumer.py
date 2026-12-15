"""Direct dispatch to the production consumer for a single frozen, non-publishing trial."""

from pm.context_render.budget import RequiredContextTooLarge
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.http_client import EmptyCompletionError
from simulation.studies.contracts import Trial
from simulation.studies.targets import StudyAgent as Agent

from .cognition_state import MissingBoundary
from .contracts import Generated, Observation, save


def validate(agent: Agent, trial: Trial, sample: Generated, raw: str) -> None:
    """Reject synthetic controls outside the original fitted grant before measuring semantic sensitivity."""
    product, journal = sample.product, sample.journal
    if not raw.strip():
        raise ValueError("Empty product")
    match agent:
        case Agent.Needs:
            from . import needs

            needs.validate(trial, product, raw, journal)
        case Agent.Percept | Agent.Memory | Agent.Binder:
            from . import cognition

            cognition.validate(agent, journal, product.build_id, raw)
        case Agent.History | Agent.Claim | Agent.Story:
            from . import speech

            speech.validate(agent, trial, product, raw, journal)
        case Agent.Event | Agent.Move | Agent.Triage:
            from . import control

            control.validate(agent, trial, product, raw, journal)
        case Agent.Actor | Agent.Stage | Agent.Draft:
            from . import controller

            controller.validate(agent, trial, product, raw, journal)
        case Agent.Terminal | Agent.Handoff | Agent.Vignette:
            from . import focused

            focused.validate(agent, trial, product, raw, journal)


def observe(agent: Agent, trial: Trial, generated: Generated) -> Observation:
    """Never infer success from a parse. An absent observation is not a negative result."""
    product, raw, journal = generated.product, generated.raw, generated.journal
    if not product.valid or not raw:
        return Observation.missing(agent.value, "No validated model answer to replay.")
    trial.output.mkdir(exist_ok=True, parents=True)
    file = trial.output / "effect.json"
    if file.exists():
        return Observation.model_validate_json(file.read_bytes())
    try:
        match agent:
            case Agent.Needs:
                from . import needs

                effect = needs.consume(trial, product, raw, journal)
            case Agent.Percept | Agent.Memory | Agent.Binder:
                from . import cognition

                effect = cognition.consume(agent, trial, product, raw, journal)
            case Agent.History | Agent.Claim | Agent.Story:
                from . import speech

                effect = speech.consume(agent, trial, product, raw, journal)
            case Agent.Event | Agent.Move | Agent.Triage:
                from . import control

                effect = control.consume(agent, trial, product, raw, journal)
            case Agent.Actor | Agent.Stage | Agent.Draft:
                from . import controller

                effect = controller.consume(agent, trial, product, raw, journal)
            case Agent.Terminal | Agent.Handoff | Agent.Vignette:
                from . import focused

                effect = focused.consume(agent, trial, product, raw, journal)
    except (AnswerAttemptsExhausted, EmptyCompletionError, RequiredContextTooLarge, MissingBoundary) as error:
        effect = Observation.missing(agent.value, f"Downstream validation exhausted ({type(error).__name__})")
    save(file, effect)
    return effect
