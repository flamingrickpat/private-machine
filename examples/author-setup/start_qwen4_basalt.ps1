[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8080,
    [ValidateRange(1, 1048576)]
    [int]$ContextSize = 131072,
    [ValidateRange(1, 64)]
    [int]$Slots = 4,
    [string]$ListenAddress = '127.0.0.1',
    [string]$ModelAlias = 'qwen',
    [ValidateSet('int8', 'fp16', 'k8v5', 'nvfp4')]
    [string]$Kv = 'int8',
    [ValidateRange(256, 32768)]
    [int]$VramReserveMiB = 1536,
    [string]$Prefill = '4096',
    [ValidateSet('dflash2', 'mtp')]
    [string]$Drafter = 'dflash2',
    [ValidateSet('off', 'dynamic')]
    [string]$Vision = 'dynamic',
    [ValidateSet('none', 'low', 'high')]
    [string]$ReasoningEffort = 'low',
    [ValidateRange(0.0, 2.0)]
    [double]$Temperature = 0.7,
    [ValidateRange(0.0001, 1.0)]
    [double]$TopP = 0.95,
    [ValidateRange(0, 248320)]
    [int]$TopK = 20
)

$ErrorActionPreference = 'Stop'
$source = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $source 'basalt-qwen4\basalt-v0.7.2-windows-x64\bin\basalt.exe'
$python = Join-Path $source 'basalt\.venv\Scripts\python.exe'
$model = Join-Path $PSScriptRoot 'Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt'
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4'

foreach ($file in @($exe, $python, $model)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Required file not found: $file"
    }
}

$env:PATH = "$cuda\bin\x64;$cuda\bin;$env:PATH"
$culture = [System.Globalization.CultureInfo]::InvariantCulture

# Keep the PLE table in RAM and give each slot its own GPU-backed KV capacity.
$serverArgs = @(
    'serve', $model,
    '--python', $python,
    '--alias', $ModelAlias,
    '--host', $ListenAddress,
    '--port', "$Port",
    '--gpu', '0',
    '--max-context', "$ContextSize",
    '--max-running', "$Slots",
    '--fit-max-tokens',
    '--kv', $Kv,
    '--vram-reserve-mib', "$VramReserveMiB",
    '--ple-io', 'ram',
    '--prefill', $Prefill,
    '--expert-cache', '10240',
    '--drafter', $Drafter,
    '--vision', $Vision,
    '--reasoning-effort', $ReasoningEffort,
    '--temperature', $Temperature.ToString($culture),
    '--conversation-cache-mib', '16384',
    '--conversation-cache-slots', '16',
    '--conversation-cache-min-tokens', '16384',
    '--conversation-cache-eviction', 'value',
    '--top-p', $TopP.ToString($culture),
    '--top-k', "$TopK",
    '--min-p', '0',
    '--repetition-penalty', '1'
)
if ($Slots -gt 1) {
    $serverArgs += '--no-kv-pool'
}

Write-Host "Starting $ModelAlias on the RTX 5090 with $Slots slot(s), $ContextSize tokens per slot, and $Kv KV."
Write-Host "UI and API: http://127.0.0.1:$Port"
& $exe @serverArgs
exit $LASTEXITCODE
