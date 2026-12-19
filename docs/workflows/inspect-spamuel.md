# Inspect Spamuel's memory

Use your [chat home](jesse-quickstart.md) or a participant in a
[simulation](simulation-workspace.md). The synthetic canon supplies starting
history. Prompt logs, model responses and timings come from the run you recorded.

## Pick the character home

In PowerShell, start in the PM checkout. For a terminal chat use the same
directory you passed to `start_pm.py`.

```powershell
$character = '.runtime/characters/jesse-spamuel'
```

For a single-companion simulation you can use the participant folder instead.
With several participants, check which directory holds the character you want.

```powershell
Get-ChildItem .runtime/simulation/runs -Directory
$run = Read-Host 'Run folder name'
$character = ".runtime/simulation/runs/$run/participants/primary"
```

Keep the directory intact. Moving `ghost.db` alone can leave the profiler
without the prompts, attempts and logs that explain a decision.

## Open the debugger

```powershell
if (-not (Test-Path "$character/ghost.db")) { throw 'Choose the folder containing ghost.db.' }
.\.venv\Scripts\python.exe start_memory_debugger.py --home $character --host 127.0.0.1
```

Open [the debugger](http://127.0.0.1:8771/) or use the printed address.
When `config.yaml` exists, the debugger can call the configured models for
replay and optimization. For read-only inspection, pass `--config` with a
path to an absent file and confirm the terminal prints `READ ONLY`.
Stop the debugger with Ctrl+C.

## Trace one exchange

1. Check **Overview** for the home, record count, cycles and prompt activity.
2. In **Chat**, find a recent message from Jesse. Open it and follow a directed relation
   to the record that used her words. Press Escape to return to the message.
3. In **Records**, look up that record number. Compare its source, world time
   and links with the conversation. Expand the graph or zoom in to read a label.
4. In **Agents**, open the input triage call for that exchange. Check which
   evidence was selected and which was omitted. Compare the compiled prompt
   with the model's actual answer and any repair calls.
5. In **Profiler**, compare the timing of the reply, main cognition and any
   background task. The earlier decision could only use information available
   when PM built its prompt.

If you only have older conversation history, run a new exchange with
`inference_io.prompt_log: true` and `profile_cognition: true` to collect a trace.
For side-by-side runs, open each participant from its simulation or run the
second debugger on a different `--port`.

[Debugger views and optimization](../subsystems/timeline.md) ·
[Compare simulation results](../subsystems/baseline-campaign.md)
