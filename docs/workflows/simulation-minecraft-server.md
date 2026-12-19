# Install Minecraft mods and MCP for a simulation

PM starts Fabric and the Minecraft MCP when you launch a Minecraft scenario.
Each launch gets its own world, game port, and player. The launcher connects
Spamuel to the MCP automatically.

Both Minecraft scenarios start new worlds on Java seed
`8860404904505513277`, selected from [SeedMapView's 1.19 village seeds](https://seedmapview.com/best-seeds/1-19-village-seeds/).
The spawn area is beside village houses, hay bales, oak trees and water.
The launcher sets a one-block spawn radius around `(-5, 68, 9)` before
the first player joins. A wider radius can start a player in the treetops.
To try a different seed, edit the corresponding world in
`test_data/simulation/baseline-v1/minecraft.json`. Remove its `spawn`
field for the normal Minecraft start or choose coordinates for that seed.
Saved worlds retain their own spawn.

## Put the mods in your Fabric server folder

Start with your installed Fabric 1.19.4 server and Java 17 or newer. Keep
`fabric-server-launch.jar`, `server.jar`, `fabric-server-launcher.properties`,
and `libraries` in the server folder. Use the mod JARs for Minecraft 1.19.4.
Use [Fabric API 0.87.2](https://github.com/FabricMC/fabric-api/releases/tag/0.87.2%2B1.19.4)
and [Agentic Babymode 0.7.0](https://github.com/flamingrickpat/pm-agentic-babymode/tree/132196b6e769ffa59ab62298b53bd7f624f2537b).
The Agentic Babymode link opens the source and its build instructions.

Open PowerShell in the `private-machine` folder. Paste the commands and enter
the three paths when PowerShell asks for them. Use a Fabric folder with one
version of each mod.

```powershell
$fabric = (Resolve-Path -LiteralPath (Read-Host 'Path to the installed Fabric server folder')).Path
$fabricApi = (Resolve-Path -LiteralPath (Read-Host 'Path to the Fabric API JAR')).Path
$babymode = (Resolve-Path -LiteralPath (Read-Host 'Path to the Agentic Babymode JAR')).Path
$mods = Join-Path $fabric 'mods'
New-Item -ItemType Directory -Force $mods | Out-Null
foreach ($jar in $fabricApi, $babymode) {
    $installed = Join-Path $mods (Split-Path $jar -Leaf)
    if ($jar -ne $installed) { Copy-Item -LiteralPath $jar -Destination $mods -ErrorAction Stop }
}
notepad (Join-Path $fabric 'eula.txt')
```

If you accept the Minecraft EULA, save the line `eula=true` in `eula.txt`.

## Install PM and the MCP

Install [Node.js 20 or newer](https://nodejs.org/en/download). Paste the next block
in the same PowerShell window. It installs PM and builds the Minecraft MCP in a
sibling folder.

```powershell
uv sync --locked
if ($LASTEXITCODE -ne 0) { throw 'PM dependency installation failed.' }
if (-not (Test-Path -LiteralPath '../pm-minecraft')) {
    git clone https://github.com/flamingrickpat/pm-minecraft.git ../pm-minecraft
    if ($LASTEXITCODE -ne 0) { throw 'Minecraft MCP clone failed.' }
}
& ../pm-minecraft/setup.ps1
```

The [Minecraft MCP project](https://github.com/flamingrickpat/pm-minecraft#setup)
explains its standalone setup. For a simulation, the PM launcher starts it for you.

## Link the Fabric folder to PM

Paste this block in the same PowerShell window. If the configuration already
exists, update `server_installation` in Notepad. Keep `mcp_checkout: ../pm-minecraft`
if you installed the MCP with the preceding block.

```powershell
if (-not (Test-Path -LiteralPath config_simulation.yaml)) {
    $fabricYamlPath = $fabric.Replace('\', '/').Replace("'", "''")
    $example = Get-Content -LiteralPath config_simulation.yaml.example -Raw
    $example.Replace('../minecraft-server-real', "'$fabricYamlPath'") |
        Set-Content -LiteralPath config_simulation.yaml -Encoding UTF8
}
notepad config_simulation.yaml
```

Choose [Jesse and Spamuel](simulation-jesse-spamuel-minecraft.md) or
[two Spamuels](simulation-two-spamuels-minecraft.md). Each guide runs a preflight
and a service check before it starts the simulation.

## Check healing and difficulty

New simulation instances start in Survival mode on **Peaceful** difficulty.
Preflight copies `simulation/setup/server.properties.example` only when the
instance has no `server.properties`. Existing instances keep their settings.
For a run with hostile mobs, set `difficulty=normal` in the instance's
`server.properties` before launch.

On Normal difficulty the simulation uses vanilla hunger and natural health regeneration. An injured
player needs at least 18 food points out of 20 to heal. Healing consumes
saturation and food, so a badly hurt player may need to eat again. Babymode
sleepiness and nutrition are disabled. The simulation sets mining speed to
100×, mob movement to 1/15 speed and disables skeleton bows.

Preflight seeds `agentic_babymode.json` in the instance folder from
`simulation/setup/agentic_babymode.json.example`. Each start copies the
instance settings into the world. The installed Fabric server's own config
doesn't control these rules. For an older instance, set
`player.naturalRegeneration` to `true` and both `sleepiness.enabled` and
`nutrition.enabled` to `false` in the instance file before resuming.

Check `minecraft_info.server_rules` or run `/babymode help` in game. Look
for `natural regen on`, `Sleepiness is disabled` and `Nutrition is disabled`.
The launcher copies mod JARs when it first creates the world server.
After a mod upgrade, use a fresh run ID and check the version and hashes
in `world/services.json` under the instance folder.

## Fix a preflight error about Java or the browser

Preflight makes two configuration files in the instance folder that it prints.
For the Jesse and Spamuel guide's `first` run, open them with these commands.

```powershell
$instance = '.runtime/simulation/instances/first-jesse-spamuel-minecraft'
notepad "$instance/config_minecraft_server.yaml"
notepad "$instance/config_pm_minecraft.yaml"
```

In `config_minecraft_server.yaml`, replace the value of `java` with the full
path to your `java.exe`. In `config_pm_minecraft.yaml`, replace the value of
`browser` with the full path to your Chromium browser. Use forward slashes in
both paths. Keep the other settings and rerun preflight with the same run ID.
