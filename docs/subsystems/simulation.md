# Simulations

A simulation lets you compare the same situation across models or code changes.
Each companion runs the normal PM runtime in a separate process. It owns its
memory, clock, logs, and optional Minecraft body.

```mermaid
flowchart LR
    A["Scenario plan and scene goals"] --> B["Simulated user"]
    B --> C["Companion public API"]
    C --> D["Companion replies and receipts"]
    D --> B
    D --> E["Debugger and final report"]
```

The run engine advances the scenario and routes speech. Participant processes
use the virtual clock while Minecraft runs on wall time. A coordinated
checkpoint records the participants and the controller at a shared boundary.
Frozen source files and model configuration hashes identify each attempt.

**Pause** lets participants finish queued work before taking the checkpoint.
**Stop** tells every participant to close intake, clear its in-memory queues and
interrupt active work, including any Minecraft command. Workers release their
resources before the controller saves the final clock and memory together.
Stopping can still take time while an external request returns or memory is saved.
The [run engine][simulation.engine.RunEngine] can resume either checkpoint.
Accepted inputs and task receipts remain in memory. When a fresh attempt opens
that history, PM cancels unfinished work, including parked tasks. It does not
replay the interruption itself as a new event.

The user actor writes one spoken message from the scene, its speaker’s public
history and the latest exchange. The controller wraps the text and reviews its
voice, identity and grounding before assigning a delivery ID. Reply timing is a
separate decision and can leave the conversation quiet. Each attempted draft has
a frozen `actor-cases/<id>/case.json`, its writing recipe, the fitted calls and
the reviewer’s result. Compare recipes against that case without delivering
anything with `python -m simulation.actor_replay --help`. To select a recipe for
a run, set `plan.director.actor_writer_recipe` in its exact scenario template.

The short capture preset forks the synthetic Spamuel canon and schedules five
Jesse messages on each of two story days. The memory debugger opens the
selected participant home. Input triage writes its captured prompts there, and
optimization reads those captures from the same ghost database. A continuation
forks the current database, including the adopted recipe. The child’s origin
receipt identifies the parent run, participant and source checkpoint.
[Capture and inspect a run](../workflows/simulation-workspace.md)

## Run a scenario

- [Jesse and Spamuel](../workflows/simulation-jesse-spamuel.md)
- [Jesse and two Spamuels](../workflows/simulation-jesse-two-spamuels.md)
- [Two Spamuels in Minecraft](../workflows/simulation-two-spamuels-minecraft.md)
- [Jesse and Spamuel in Minecraft](../workflows/simulation-jesse-spamuel-minecraft.md)

### Jesse and Spamuel across shutdowns

Scenario 5 follows Jesse and Spamuel through a PC shutdown and the next
morning. Jesse sends public chat messages. On memory-sleep nights, she leaves
the PC on and gives the live worker time to prepare memory. She also leaves it
on when she finds memory work active at bedtime. The virtual clock advances at
the normal simulation pace while PM stays online.

On a shutdown night, Jesse turns in after a reply or one PM decision cycle for
her goodbye. Her wait ends after ten wall-clock minutes if that cycle is still
pending. The harness requests a graceful shutdown and waits for the process to
exit. The virtual clock moves to morning while PM is offline. PM records the
clean stop and reports the elapsed offline time on startup.

```powershell
.\simulation\simulation_5_jesse_spamuel_overnight.ps1 -RunId overnight-01
```

The launcher uses Windows Task Scheduler. It first runs one evening and
morning, then starts the three-night run after the gate passes. Use
`-SmokeOnly` for the single-night gate. Use `-Interactive` to run under an
existing Windows login if Windows denies registration for a separate logon.
The run uses the synthetic Spamuel canon and a 6× online clock.
The selected model configuration controls the chat models, context limits, and embedding route.
Each PM persona gets the configured chat request limit, as it would with a human user.
With two companions configured for one slot each, both can think at once. Each waits for
its own in-flight request before starting another. The harness generates user messages,
directs scenes, and evaluates replies outside those slots.

Open `.runtime/simulation/overnight/overnight-01/` for the current stage and
its chat. Each verified night captures the exit code, shutdown checkpoint,
lifecycle records, and morning memory evidence.
[Scenario controller][simulation.overnight.OvernightRun]

The run observer keeps a diagnosis beside the run logs when a stage stalls.
A scenario can also give it a goal and evidence to judge. The harness checks
the agent's supporting quote against the candidate evidence. PM's own receipts
establish the process exit, checkpoint integrity, and memory retention.
[Run observer][simulation.observer.RunObserver]

## A controller that stops advancing

The participant checks the duration of a single control request independently of the launcher and the game.
After ten minutes the [stall monitor][simulation.control_stall.ControlStall] writes thread locations beside the
attempt's failure receipt. It takes another sample after a minute. A long model call alone can never cause
automatic termination.

If the same control waits on memory, a publisher waits on embedding and a caption worker waits for the store
in both samples, the participant records the lock cycle and exits. This releases the held HTTP request so the
controller can mark the attempt failed. Other waits leave diagnostic evidence for inspection. The monitor
never starts a second owner. A supervising launcher or operator can resume a failed attempt through the
normal run lock after checking the cause.

## Participant archives

To replay a decision, the optimizer needs the participant's evidence, the controller's clock and the exact request seen by the model. The [run engine][simulation.engine.RunEngine] opens a scene interval before generation, so even a rejected draft can belong to a scene. A checkpoint closes the interval. Scene completion is recorded separately so that an interrupted stage cannot become fresh confirmation by accident.

At attempt capture, the [study archive][simulation.study_archive.StudyArchive] groups the evidence under `RUN/attempts/N/evidence/PARTICIPANT/`. Keep the whole directory together.

| Evidence | Purpose |
| --- | --- |
| `ghost.db`, character files | Participant memory, original calls and compiled recipes |
| `simulation.db`, `state.json`, `plan.json` | Controller decisions, branch history and scene boundaries |
| `runtime/kernel/`, `optimization-inputs/` | Captured Story, terminal report and participant requests when those roles ran |
| `study-profiles/`, `study-archive.json` | Serving settings, writer choices, model and recipe identities, packet counts |

Pass this directory to [research mode](timeline.md#comparing-source-recipes) with `--home`. Supply a separate private configuration for live calls. The archived model profile omits credentials. The archive still contains private conversation, memory and trace data. Keep it local and protect it like the original participant home.

## Inspect results

- [Trace a reply in the debugger](../workflows/inspect-spamuel.md)
- [Simulation workspace](../workflows/simulation-workspace.md)
- [Execution timeline](timeline.md)
- [Run engine][simulation.engine.RunEngine]
- [Participant process][simulation.participant.Participant]
