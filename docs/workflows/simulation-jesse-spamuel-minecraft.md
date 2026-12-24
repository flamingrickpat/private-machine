# Spamuel plays Minecraft while Jesse texts him

Spamuel is the only player on the server. Jesse (she/her) is away from her PC
and texts him from her phone. She can suggest a shelter site or ask what he
sees, but she has no avatar, inventory or view of his screen. She learns about
the world through his messages. If Spamuel spots a tree in a screenshot,
Jesse can ask about it once he mentions it in chat.

Use PowerShell in the `private-machine` folder. First [install the Minecraft
mods and MCP](simulation-minecraft-server.md). Those steps create
`config_simulation.yaml` and connect the launcher to your Fabric installation.

## Configure your models

```powershell
if (-not (Test-Path config.yaml)) { Copy-Item config.yaml.example config.yaml }
notepad config.yaml
```

Set the chat and embedding endpoints in `config.yaml`. See [model configuration](../models.md).
In `config_simulation.yaml`, set `base_checkpoint: null` to start from the
[synthetic Spamuel canon][simulation.simulation_launcher.prepare_seed].
Preflight stops if a configured checkpoint path points to a missing file.

The default plan covers six scenes over three story days. For ongoing solo play,
set `open_ended_minecraft: true` in the same file and start a fresh run.
Jesse invites Spamuel to choose a project of his own. He can work on it without
waiting for building instructions or narrating each step.

The [run engine][simulation.engine.RunEngine.minecraft_player_turn] schedules a check-in
every 30 minutes of story time. If Jesse has sent two texts in a row when a
check-in ends, the next scheduled text waits 90 story minutes. This gives
Spamuel time to reconsider an action while he builds. Jesse can still respond
between check-ins. She has
her own day away from the screen. She might share something that happened, ask how
he feels, or ask about progress when it follows naturally. The prompts are suggestions.
A check-in need not turn into a status report.

The launcher saves the solo writer instructions from `simulation/actor_writer_solo.yaml`
and a set of conversation ideas in the run plan. Later rounds vary their order.
Resuming uses the saved plan. A new run picks up changes to the instructions.

## Start the simulation

```powershell
& ./simulation/simulation_4_jesse_spamuel_minecraft.ps1 -RunId first -Preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
& ./simulation/simulation_4_jesse_spamuel_minecraft.ps1 -RunId first -CheckServices
if ($LASTEXITCODE -ne 0) { throw 'Minecraft service check failed.' }
& ./simulation/simulation_4_jesse_spamuel_minecraft.ps1 -RunId first
```

If preflight reports a Java or browser path, [set the path](simulation-minecraft-server.md#fix-a-preflight-error-about-java-or-the-browser).
If the service check fails, open the server or MCP log listed in PowerShell.
The last command starts a new world and connects Spamuel to it.
Keep the terminal open. Use a new run ID for a fresh run.
Find transcripts and traces under `.runtime/simulation/runs/first-jesse-spamuel-minecraft/`.
Open the [simulation workspace](simulation-workspace.md) to inspect them.

To check Jesse’s perspective, compare `parameters/plan.json` with the
[actor’s draft and review](../subsystems/simulation.md) in
`attempts/<number>/actor-cases/<id>/`. The plan holds her role in
`director.actor_guidance`. Each draft records the conversation she could use.
