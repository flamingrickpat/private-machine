# Two Spamuels in Minecraft

Spamuel 1 and Spamuel Alpha are the two players on the server. Jesse (she/her)
texts them from her phone while she’s away from her PC. She has no avatar,
inventory or view of either screen. Each message goes to the
[player named in the scene][simulation.engine.RunEngine.minecraft_recipient]. Jesse learns
what each companion saw or built from their chat messages.

Use PowerShell in the `private-machine` folder. First [install the Minecraft
mods and MCP](simulation-minecraft-server.md). Those steps create
`config_simulation.yaml` and connect the launcher to your Fabric installation.

## Configure your models

```powershell
if (-not (Test-Path config.yaml)) { Copy-Item config.example.yaml config.yaml }
notepad config.yaml
```

Set the chat and embedding endpoints in `config.yaml`. See [model configuration](../models.md).
In `config_simulation.yaml`, set `base_checkpoint: null` to give both companions
separate homes from the same [synthetic Spamuel canon][simulation.simulation_launcher.prepare_seed].
Preflight stops if a configured checkpoint path points to a missing file.

The default plan covers six scenes over three story days. For ongoing play,
set `open_ended_minecraft: true` in the same file. The [launcher][simulation.simulation_launcher.open_ended_minecraft_plan]
keeps one opening request per player. Jesse’s scheduled check-ins then alternate
between players every 30 minutes of story time. She can reply to either
companion between check-ins.

## Start the simulation

```powershell
& ./simulation/simulation_3_two_spamuels_minecraft.ps1 -RunId first -Preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
& ./simulation/simulation_3_two_spamuels_minecraft.ps1 -RunId first -CheckServices
if ($LASTEXITCODE -ne 0) { throw 'Minecraft service check failed.' }
& ./simulation/simulation_3_two_spamuels_minecraft.ps1 -RunId first
```

If preflight reports a Java or browser path, [set the path](simulation-minecraft-server.md#fix-a-preflight-error-about-java-or-the-browser).
Use `first-two-spamuels-minecraft` for the instance folder name.
The last command starts one new world and connects both players to it.
Keep the terminal open. Use a new run ID for a fresh run.
Find transcripts and traces under `.runtime/simulation/runs/first-two-spamuels-minecraft/`.
Open the [simulation workspace](simulation-workspace.md) to inspect them.
