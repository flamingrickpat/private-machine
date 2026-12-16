# Inspect a simulation

Start the workspace from the PM checkout. The home names the container for character homes and simulation runs.

```powershell
.\.venv\Scripts\python.exe start_simulator.py --home .runtime --config config.yaml
```

Open [the simulation workspace](http://127.0.0.1:8095/). The default config is `config.yaml` in the current directory. With no model config, the workspace opens read-only.

## Capture ten Jesse messages

1. Select **New simulation**. Under **Start with fresh Spamuel**, describe what Jesse should bring up.
2. Select **Start 10-turn simulation**. The workspace creates an independent Spamuel home from the synthetic character canon. The first startup may need to compute embeddings for the entire canon.
3. Follow **Conversation**. Jesse sends five messages on the first story day and five on the next. PM processes each delivery through its ordinary companion runtime. **Script** shows the scene instructions. **Analysis** shows the configured reviewers’ ratings.
4. When the run finishes, choose the character home and select **Optimize input triage**. The progress display counts completed evaluations. Use **Inspect optimization** to compare candidates. If a candidate wins, select **Use selected recipe** to adopt it for this ghost.
5. To try it on new input, select **Continue from this ghost**. Enter a new situation. The child simulation receives a SQLite backup of the selected current ghost, including its adopted recipe and captured optimizer history.

**Memory debugger** opens the same ghost inspector as `start_memory_debugger.py`. Choose a participant when a run contains several companions. You can open the selected ghost in a separate tab and keep the conversation visible.

The workspace model config applies to new simulations and optimizer runs. A resumed simulation uses its saved model config. Each adopted recipe belongs to its captured model profile.

## Read an unfinished scene

An ordinary scene fact can be established by any eligible delivery in that scene. Set a fact's own time only for a timed event. In that case, earlier conversation remains context and cannot establish the event. A review that cannot supply valid citations earns no credit.

After the minimum turns, a follow-up that adds no evidence can end a stalled scene. Check `incomplete_scenes` in the run's `state.json` for the turn count, missing facts and reason. Later scenes may still run. If the schedule ends with missed scenes, its status is `incomplete`. A run stopped by the operator can also contain missed scenes. Read those alongside the timeline before judging companion quality. A scene score only tells you what the director established.

## Find the files

For `--home .runtime`, each simulation lives in `.runtime/simulation/runs/<run-id>/`.

| Location inside the run | Contents |
| --- | --- |
| `participants/<id>/` | Character home, current ghost database and local optimization exports |
| `parameters/` | Scenario plan, template and rating settings. The ten-turn preset also freezes its private model config here. |
| `metadata/` | Public actor grounding. The ten-turn preset records its source checkpoint and parent simulation in `origin.json`. |
| `attempts/<n>/` | Source revision, model configuration hash, captured evidence and attempt report |
| `state.json` | Controller state, public deliveries and scenario progress |

Use the participant folder as the `--home` for `start_memory_debugger.py`, `start_optimizer.py` or `start_pm.py`. See [the simulation subsystem](../subsystems/simulation.md).
