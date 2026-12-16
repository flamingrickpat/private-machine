# Chat with Spamuel as Jesse

You play Jesse. Spamuel starts with a shared history of 11,202 synthetic records.
For text chat you need Git, uv and the [two model endpoints](../models.md).
Minecraft is optional. [The author's settings](../author-setup.md) include the
Windows launchers and sampler values.

## Prepare the models

In PowerShell, open the PM checkout and run these commands.

```powershell
uv sync --locked
if (-not (Test-Path config.yaml)) { Copy-Item config.yaml.example config.yaml }
```

Edit `config.yaml` if your URLs or model names differ. Start the servers,
then check that the encoder distinguishes unrelated sentences from paraphrases.

```powershell
.\.venv\Scripts\python.exe dev/tools/embedding_probe.py --config config.yaml --images
```

Continue after `PASS`. If the check fails, inspect the reported model, pooling,
dimensions and vector normalization before you let PM embed a history.

## Make your own copy

```powershell
$character = '.runtime/characters/jesse-spamuel'
if (-not (Test-Path $character)) {
    .\.venv\Scripts\python.exe -c "from pathlib import Path; from simulation.personas import canon_home; canon_home(Path('$character'), config=Path('config.yaml'))"
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare Spamuel.' }
}
```

On first use [the seed builder][simulation.personas.fresh_spamuel_source]
embeds the canon, calibrates retrieval and caches the result under
`.runtime/simulation/seeds`. Give it time to finish. A fresh character gets
its own `ghost.db`, `character.yaml` and `personality.json`. To try a different
starting setup, choose a new character directory.

## Talk and come back later

```powershell
.\.venv\Scripts\python.exe start_pm.py --home .runtime/characters/jesse-spamuel --config config.yaml
```

Ask Spamuel what he remembers about a shared joke. Correct a detail, change the
subject, then come back to it. Press Ctrl+C once and wait for shutdown. Run
the same command to continue from this home.

[Inspect the exchange](inspect-spamuel.md) or
[create your own character](example-characters.md).
