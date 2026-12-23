"""Executable Delta design sketch. Run this file directly. Python 3.13, standard library only.

Break on CognitiveCycle.decide on a shard thread and Delta.commit on the main thread.
Change Experiment below to replay a seed or favor particular routes.
Inspect delta.memory after the run. A knoxel ID is round.shard.local_index.
The only content here is identities, links, random ratings and routing tokens.
No PM imports, model calls, storage, clock delays or external actions.

Full route
    stimulus -> triage -> appraisal, recall, codelets -> structures
    -> attention coalitions -> shard broadcast -> intention review
    -> scheme recruitment -> behavior streams -> forecasts -> action selection
    -> speech or motor plan -> receipt -> fresh stimulus on the next pass

obsidian://open?vault=obsidian&file=Delta%2F00%20Orientation%2FThe%20cognitive%20cycle%20at%20a%20glance
file:///N:/research/obsidian/Delta/00%20Orientation/The%20cognitive%20cycle%20at%20a%20glance.md
file:///N:/research/obsidian/Delta/00%20Orientation/Vocabulary.md
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from enum import StrEnum, auto
from random import Random
from threading import current_thread


class Shard(StrEnum):
    SELF = auto()
    ENTITY = auto()
    WORKFLOW = auto()


class Depth(StrEnum):
    ALARM = auto()
    CONTINUATION = auto()
    FOCUSED = auto()
    FULL = auto()
    DELIBERATIVE = auto()


@dataclass(frozen=True)
class Experiment:
    seed: int = 42
    rounds: int = 10
    codelets: int = 3
    # First pass is full. For example, try (Depth.CONTINUATION,) after that.
    # Alarms are scheduled separately because they interrupt all three shards.
    depths: tuple[Depth, ...] = (
        Depth.CONTINUATION, Depth.CONTINUATION, Depth.FOCUSED, Depth.FULL, Depth.DELIBERATIVE,
    )
    alarm_probability: float = 0.1


class Kind(StrEnum):
    STIMULUS = auto()
    PERCEPT = auto()
    CODELET = auto()
    EXPERIENCE = auto()
    SITUATION = auto()
    INTENTION = auto()
    THOUGHT = auto()
    RECEIPT = auto()


@dataclass(frozen=True)
class Knoxel:
    id: str
    type: Kind
    subtype: str
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmotionalState:
    need_pressure: float = 0.0
    valence: float = 0.0
    arousal: float = 0.0


# file:///N:/research/obsidian/Delta/40%20Research/LIDA%20from%20perception%20to%20broadcast.md
@dataclass(frozen=True)
class CurrentSituationalModel:
    percept: Knoxel
    recalled: tuple[Knoxel, ...]
    affect: EmotionalState
    interpretations: tuple[Knoxel, ...]


@dataclass(frozen=True)
class Structure:
    knoxels: tuple[Knoxel, ...]
    relation: str


@dataclass(frozen=True)
class Coalition:
    structure: Structure
    advocates: tuple[Knoxel, ...]
    salience: float
    valence: float


@dataclass(frozen=True)
class Broadcast:
    shard: Shard
    winner: Coalition
    experience: Knoxel


# file:///N:/research/obsidian/Delta/10%20Architecture/Reality%20over%20time.md
@dataclass(frozen=True)
class Intention:
    aim: Knoxel
    desired_situation: Knoxel
    urgency: float


class Action(StrEnum):
    SPEAK = auto()
    MOVE = auto()
    BUILD = auto()
    USE_TOOL = auto()
    OBSERVE = auto()
    PROTECT = auto()
    VERIFY = auto()


@dataclass(frozen=True)
class Scheme:
    context: Shard
    action: Action
    expected_change: str


@dataclass(frozen=True)
class Behavior:
    scheme: Scheme
    target: Knoxel
    evidence: tuple[Knoxel, ...]


@dataclass(frozen=True)
class Forecast:
    origin: Knoxel
    via: Behavior
    possible: Knoxel
    plausibility: float
    desirability: float


class Outcome(StrEnum):
    CONFIRMED = auto()
    CONTRADICTED = auto()
    UNKNOWN = auto()


@dataclass(frozen=True)
class Expectation:
    forecast: Forecast


@dataclass(frozen=True)
class Observation:
    stimulus: Knoxel
    receipt: Knoxel
    expectation: Expectation
    outcome: Outcome


# file:///N:/research/obsidian/Delta/10%20Architecture/Behavior%20streams.md
class Step(StrEnum):
    START = auto()
    ADVANCE = auto()
    REPAIR = auto()


@dataclass(frozen=True)
class Branch:
    after: Step
    when: Outcome
    resume_at: Step


@dataclass(frozen=True)
class BehaviorStream:
    """A plan stays intact. The shard's pending dispatch records its position."""

    intention: Intention
    behaviors: dict[Step, Behavior]
    branches: tuple[Branch, ...]


@dataclass(frozen=True)
class Candidate:
    stream: BehaviorStream
    step: Step
    forecast: Forecast


@dataclass(frozen=True)
class Inquiry:
    question: Knoxel
    options: tuple[Candidate, ...]


@dataclass(frozen=True)
class WorkspaceShard:
    key: Shard
    stimulus: Knoxel
    affect: EmotionalState = EmotionalState()
    broadcast: Broadcast | None = None
    intention: Intention | None = None
    pending: Dispatch | None = None
    inquiry: Inquiry | None = None


@dataclass(frozen=True)
class Decision:
    depth: Depth
    shard: WorkspaceShard
    candidates: tuple[Candidate, ...]
    selected: Candidate | None
    observation: Observation | None
    worker: str


@dataclass(frozen=True)
class ReplyPlan:
    recipient: Shard
    intent: Knoxel
    disclosure: tuple[Knoxel, ...]
    tone: EmotionalState


@dataclass(frozen=True)
class MotorPlan:
    action: Action
    target: Knoxel


@dataclass(frozen=True)
class Dispatch:
    selected: Candidate
    plan: ReplyPlan | MotorPlan
    expectation: Expectation
    receipt: Knoxel


# file:///N:/research/obsidian/Delta/10%20Architecture/Schemes%20and%20skills.md
@dataclass
class ProceduralMemory:
    skills: list[Scheme] = field(default_factory=list[Scheme])

    def recruit(self, context: Shard, rng: Random) -> tuple[Scheme, ...]:
        practiced = [skill for skill in self.skills if skill.context == context]
        familiar = Scheme(context, Action.OBSERVE, "percept")
        if practiced:
            familiar = rng.choice(practiced)
        match context:
            case Shard.ENTITY:
                action = Action.SPEAK
            case Shard.SELF:
                action = rng.choice((Action.MOVE, Action.BUILD))
            case Shard.WORKFLOW:
                action = Action.USE_TOOL
        invented = Scheme(context, action, "effect")
        return familiar, invented

    def learn(self, observation: Observation) -> None:
        skill = observation.expectation.forecast.via.scheme
        if observation.outcome == Outcome.CONFIRMED and skill not in self.skills:
            self.skills.append(skill)


@dataclass
class SubjectiveWorldGraph:
    """Each forecast is an edge. Revisiting a prediction adds evidence separately."""

    alternatives: list[Forecast] = field(default_factory=list[Forecast])
    observations: list[Observation] = field(default_factory=list[Observation])

    # file:///N:/research/obsidian/Delta/40%20Research/PolyCog%20projection.md
    def project(self, shard: Shard) -> tuple[Knoxel, ...]:
        """A possible adapter boundary. Only hypothetical nodes come back here."""
        for edge in reversed(self.alternatives):
            if edge.via.scheme.context == shard:
                return (edge.possible,)
        return ()


@dataclass
class SharedMemory:
    """Workers read one common view. Only Delta publishes changes between rounds."""

    shards: dict[Shard, WorkspaceShard]
    world: SubjectiveWorldGraph = field(default_factory=SubjectiveWorldGraph)
    procedures: ProceduralMemory = field(default_factory=ProceduralMemory)
    records: dict[str, Knoxel] = field(default_factory=dict[str, Knoxel])
    broadcast_history: list[Broadcast] = field(default_factory=list[Broadcast])
    decisions: list[Decision] = field(default_factory=list[Decision])
    dispatches: list[Dispatch] = field(default_factory=list[Dispatch])


# file:///N:/research/obsidian/Delta/10%20Architecture/Adaptive%20cycles.md
@dataclass
class CognitiveCycle:
    """One pass on a worker. All intermediate objects stay visible in the debugger."""

    tick: int
    shard: WorkspaceShard
    memory: SharedMemory
    experiment: Experiment
    rng: Random
    records: list[Knoxel] = field(default_factory=list[Knoxel])

    def knoxel(self, kind: Kind, subtype: str, sources: Sequence[Knoxel] = ()) -> Knoxel:
        identity = f"{self.tick}.{self.shard.key}.{len(self.records)}"
        record = Knoxel(identity, kind, subtype, tuple(source.id for source in sources))
        self.records.append(record)
        return record

    def triage(self, alarm: bool, observation: Observation | None) -> Depth:
        if alarm:
            return Depth.ALARM
        if self.shard.inquiry:
            return Depth.FOCUSED
        if self.shard.intention is None:
            return Depth.FULL
        depth = self.rng.choice(self.experiment.depths)
        if depth == Depth.CONTINUATION and (observation is None or observation.outcome == Outcome.UNKNOWN):
            return Depth.FOCUSED
        return depth

    def decide(self, alarm: bool) -> Decision:
        """Every route to execution passes through action selection."""
        state = self.shard
        if state.inquiry and not alarm:
            finding = self.private_thought(state.inquiry)
            state = replace(state, inquiry=None, stimulus=finding)
        stimulus = self.knoxel(Kind.STIMULUS, "alarm") if alarm else state.stimulus
        observation = None if alarm else self.check_expectation()
        depth = self.triage(alarm, observation)
        percept = self.knoxel(Kind.PERCEPT, "current", (stimulus,))
        continuation = self.next_behavior(observation, percept)
        if depth == Depth.CONTINUATION and continuation is None:
            depth = Depth.FOCUSED

        if depth == Depth.ALARM:
            intent = self.review_intention(percept, None)
            protection = Scheme(state.key, Action.PROTECT, "safety")
            options = (self.instantiate(protection, intent, percept),)
        elif self.shard.inquiry:
            # Reconsider the options with the finding. Thought cannot commit an action.
            options = tuple(self.simulate(old.stream, old.step, percept) for old in self.shard.inquiry.options)
        elif depth == Depth.CONTINUATION:
            assert continuation is not None
            options = (continuation,)
        else:
            if depth in (Depth.FULL, Depth.DELIBERATIVE):
                situation = self.understand(percept)
                structures = self.build_structures(situation)
                coalitions = self.attention_codelets(structures, situation.affect)
                broadcast = self.global_broadcast(coalitions)
                intent = self.review_intention(broadcast.experience, state.intention)
                state = replace(state, broadcast=broadcast, affect=situation.affect, intention=intent)
            else:
                assert state.intention is not None
                intent = state.intention

            schemes = self.memory.procedures.recruit(state.key, self.rng)
            options = tuple(self.instantiate(scheme, intent, percept) for scheme in schemes)
            if continuation and continuation.stream.intention == intent:
                options += (continuation,)

        if depth == Depth.DELIBERATIVE:
            question = self.knoxel(Kind.THOUGHT, "question", (percept,))
            state = replace(state, inquiry=Inquiry(question, options), pending=None)
            selected = None
        else:
            selected = self.select_action(options)
        return Decision(depth, state, options, selected, observation, current_thread().name)

    # file:///N:/research/obsidian/Delta/00%20Orientation/PM%20from%20triage%20to%20attention.md
    def understand(self, percept: Knoxel) -> CurrentSituationalModel:
        emotion = self.appraise(percept, self.shard.affect)
        recall = [turn.experience for turn in self.memory.broadcast_history[-3:]]
        if self.memory.world.observations:
            recall.append(self.memory.world.observations[-1].stimulus)
        possibilities = self.memory.world.project(self.shard.key)
        interpretations = self.run_codelets(percept, recall, possibilities)
        return CurrentSituationalModel(percept, tuple(recall), emotion, interpretations)

    # file:///N:/research/obsidian/Delta/10%20Architecture/Motivation%20and%20habit.md
    def appraise(self, percept: Knoxel, previous: EmotionalState) -> EmotionalState:
        return EmotionalState(
            need_pressure=self.rng.random(), valence=self.rng.uniform(-1, 1), arousal=self.rng.random()
        )

    def run_codelets(
        self, percept: Knoxel, recalled: Sequence[Knoxel], possibilities: Sequence[Knoxel]
    ) -> tuple[Knoxel, ...]:
        inputs = (percept, *recalled, *possibilities)
        return tuple(self.knoxel(Kind.CODELET, "interpretation", inputs) for _ in range(self.experiment.codelets))

    def build_structures(self, situation: CurrentSituationalModel) -> tuple[Structure, ...]:
        return tuple(Structure((situation.percept, idea), "interprets") for idea in situation.interpretations)

    def attention_codelets(self, structures: Sequence[Structure], affect: EmotionalState) -> list[Coalition]:
        coalitions: list[Coalition] = []
        for structure in structures:
            advocate = self.knoxel(Kind.CODELET, "attention", structure.knoxels)
            coalitions.append(Coalition(structure, (advocate,), self.rng.random(), affect.valence))
        return coalitions

    def global_broadcast(self, coalitions: list[Coalition]) -> Broadcast:
        winner = self.rng.choice(coalitions)
        experience = self.knoxel(Kind.EXPERIENCE, "subjective", winner.structure.knoxels)
        return Broadcast(self.shard.key, winner, experience)

    def review_intention(self, source: Knoxel, previous: Intention | None) -> Intention:
        if previous and self.rng.choice((True, False)):
            return previous
        desired = self.knoxel(Kind.SITUATION, "desired", (source,))
        sources = (desired, previous.aim) if previous else (desired,)
        aim = self.knoxel(Kind.INTENTION, "approach", sources)
        return Intention(aim, desired, self.rng.random())

    # file:///N:/research/obsidian/Delta/10%20Architecture/Choosing%20an%20action.md
    def instantiate(self, scheme: Scheme, intent: Intention, percept: Knoxel) -> Candidate:
        target = intent.desired_situation
        observe = Scheme(scheme.context, Action.OBSERVE, "percept")
        if scheme.action == Action.MOVE:
            successor = Scheme(scheme.context, Action.BUILD, "construction")
        else:
            successor = Scheme(scheme.context, Action.VERIFY, "completion")
        steps = {
            Step.START: Behavior(scheme, target, (percept,)),
            Step.ADVANCE: Behavior(successor, target, (percept,)),
            Step.REPAIR: Behavior(observe, target, (percept,)),
        }
        branches = (
            Branch(Step.START, Outcome.CONFIRMED, Step.ADVANCE),
            Branch(Step.START, Outcome.CONTRADICTED, Step.REPAIR),
            Branch(Step.REPAIR, Outcome.CONFIRMED, Step.ADVANCE),
        )
        stream = BehaviorStream(intent, steps, branches)
        return self.simulate(stream, Step.START, percept)

    def simulate(self, stream: BehaviorStream, step: Step, percept: Knoxel) -> Candidate:
        behavior = replace(stream.behaviors[step], evidence=(percept,))
        possible = self.knoxel(Kind.SITUATION, "imagined", (percept, behavior.target))
        forecast = Forecast(percept, behavior, possible, self.rng.random(), self.rng.random())
        return Candidate(stream, step, forecast)

    def check_expectation(self) -> Observation | None:
        pending = self.shard.pending
        if pending is None:
            return None
        return Observation(self.shard.stimulus, pending.receipt, pending.expectation, self.rng.choice(tuple(Outcome)))

    def next_behavior(self, observation: Observation | None, percept: Knoxel) -> Candidate | None:
        pending = self.shard.pending
        if pending is None or observation is None:
            return None
        previous = pending.selected
        if previous.stream.intention != self.shard.intention:
            return None
        for branch in previous.stream.branches:
            if branch.after == previous.step and branch.when == observation.outcome:
                return self.simulate(previous.stream, branch.resume_at, percept)
        return None

    # file:///N:/research/obsidian/Delta/10%20Architecture/Interruptible%20thought.md
    def private_thought(self, inquiry: Inquiry) -> Knoxel:
        alternative = self.rng.choice(inquiry.options)
        argument = self.knoxel(Kind.THOUGHT, "argument", (inquiry.question, alternative.forecast.possible))
        return self.knoxel(Kind.THOUGHT, "finding", (argument,))

    # file:///N:/research/obsidian/Delta/40%20Research/LIDA%20from%20a%20scheme%20to%20a%20movement.md
    def select_action(self, candidates: tuple[Candidate, ...]) -> Candidate:
        return self.rng.choice(candidates)

    # file:///N:/research/obsidian/Delta/10%20Architecture/Voice%20and%20disclosure.md
    def route(self, selected: Candidate, affect: EmotionalState) -> ReplyPlan | MotorPlan:
        behavior = selected.forecast.via
        if behavior.scheme.action == Action.SPEAK:
            # Only the public choice and selected evidence cross the speech boundary.
            intent = self.knoxel(Kind.INTENTION, "communicate", (behavior.target,))
            return ReplyPlan(behavior.scheme.context, intent, behavior.evidence, affect)
        return MotorPlan(behavior.scheme.action, behavior.target)

    # file:///N:/research/obsidian/Delta/00%20Orientation/PM%20from%20a%20decision%20to%20an%20effect.md
    def execute(self, plan: ReplyPlan | MotorPlan) -> Knoxel:
        match plan:
            case ReplyPlan():
                return self.knoxel(Kind.RECEIPT, "speech", (plan.intent, *plan.disclosure))
            case MotorPlan(action=Action.USE_TOOL):
                return self.knoxel(Kind.RECEIPT, "tool", (plan.target,))
            case MotorPlan():
                return self.knoxel(Kind.RECEIPT, "body", (plan.target,))


class Delta:
    def __init__(self, experiment: Experiment) -> None:
        self.experiment = experiment
        self.scheduler = Random(experiment.seed)
        self.memory = SharedMemory(shards={})
        for key in Shard:
            stimulus = Knoxel(f"0.{key}", Kind.STIMULUS, "input")
            self.memory.records[stimulus.id] = stimulus
            self.memory.shards[key] = WorkspaceShard(key, stimulus)

    def run(self) -> None:
        """One persistent thread per shard. ExitStack joins them on return or error."""
        print("   worker      previous      depth         step and action -> receipt")
        with ExitStack() as lifetime:
            workers: dict[Shard, ThreadPoolExecutor] = {}
            for key in Shard:
                worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=key.value)
                workers[key] = lifetime.enter_context(worker)
            for tick in range(1, self.experiment.rounds + 1):
                self.round(tick, workers)

    def round(self, tick: int, workers: dict[Shard, ThreadPoolExecutor]) -> None:
        """A clocked experiment. An alarm gets a round alone, suspending ordinary work."""
        alarm = self.scheduler.random() < self.experiment.alarm_probability
        active = list(Shard)
        if alarm:
            active = [self.scheduler.choice(active)]

        cycles: list[CognitiveCycle] = []
        for key in active:
            rng = Random(self.scheduler.getrandbits(64))
            cycles.append(CognitiveCycle(tick, self.memory.shards[key], self.memory, self.experiment, rng))

        # The executor requires a callable at this one thread boundary. Wait for ALL
        # readers before publishing any result. Worker exceptions propagate here.
        futures = [workers[cycle.shard.key].submit(cycle.decide, alarm) for cycle in cycles]
        decisions = [future.result() for future in futures]
        for cycle, decision in zip(cycles, decisions, strict=True):
            self.commit(cycle, decision)

    def commit(self, cycle: CognitiveCycle, decision: Decision) -> None:
        memory = self.memory
        state = decision.shard
        memory.decisions.append(decision)
        if state.broadcast is not None and state.broadcast is not cycle.shard.broadcast:
            memory.broadcast_history.append(state.broadcast)
        memory.world.alternatives.extend(option.forecast for option in decision.candidates)
        observation = decision.observation
        if observation:
            memory.world.observations.append(observation)
            memory.procedures.learn(observation)

        selected = decision.selected
        if selected is None:
            result = "park choice -> private thought"
        else:
            plan = cycle.route(selected, state.affect)
            expectation = Expectation(selected.forecast)
            receipt = cycle.execute(plan)
            dispatch = Dispatch(selected, plan, expectation, receipt)
            memory.dispatches.append(dispatch)
            # An alarm leaves the interrupted stream and inquiry in place.
            if decision.depth != Depth.ALARM:
                stimulus = cycle.knoxel(Kind.STIMULUS, "feedback", (receipt,))
                state = replace(state, pending=dispatch, stimulus=stimulus)
            result = f"{selected.step} {selected.forecast.via.scheme.action} -> {receipt.id}"
            if cycle.shard.inquiry and decision.depth != Depth.ALARM:
                result = "finding -> " + result

        for record in cycle.records:
            memory.records[record.id] = record
        memory.shards[state.key] = state
        outcome = observation.outcome if observation else "-"
        print(f"{cycle.tick:02} {decision.worker:11} {outcome:13} {decision.depth:13} {result}")


if __name__ == "__main__":
    delta = Delta(Experiment())
    delta.run()
