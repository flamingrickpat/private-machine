# Jesse and two Spamuels

See how each companion follows a group conversation from its own point of view.

Run these commands in PowerShell from the PM checkout. Install Git and uv first.

## Install and copy the configuration

```powershell
uv sync --locked
if (-not (Test-Path config.yaml)) { Copy-Item config.yaml.example config.yaml }
if (-not (Test-Path config_simulation.yaml)) { Copy-Item config_simulation.yaml.example config_simulation.yaml }
```

Set the chat and embedding endpoints in `config.yaml`. See [model configuration](../models.md).
For the two local endpoints, use the [author’s settings](../author-setup.md).
Leave `base_checkpoint: null` to start from the synthetic Spamuel canon.

## Run

```powershell
& ./simulation/simulation_2_jesse_two_spamuels.ps1 -RunId first -Preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
& ./simulation/simulation_2_jesse_two_spamuels.ps1 -RunId first
```

Keep the terminal open. Use a new run ID for a fresh run.
Find transcripts and traces under `.runtime/simulation/runs/first-jesse-two-spamuels/`.
Open the [simulation workspace](simulation-workspace.md) to inspect them.
