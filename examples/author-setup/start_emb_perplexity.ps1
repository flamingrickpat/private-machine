[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8081,
    [ValidateRange(0, 15)]
    [int]$Gpu = 1,
    [string]$BindAddress = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$envDir = Join-Path $env:LOCALAPPDATA "pplx-embed-v2-cuda"
$python = Join-Path $envDir "Scripts/python.exe"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    uv venv --python 3.14 $envDir
    if ($LASTEXITCODE -ne 0) { throw "Could not create the CUDA Python environment." }
}

uv pip install --python $python --index "https://download.pytorch.org/whl/cu130" `
    "torch==2.13.0+cu130" "torchvision==0.28.0+cu130" "transformers==5.15.0" `
    "triton-windows==3.9.0.post30" "fla-core==0.6.1" "einops==0.8.2" numpy pillow safetensors tqdm
if ($LASTEXITCODE -ne 0) { throw "Could not install the CUDA embedding dependencies." }

$gpuUuid = nvidia-smi --id=$Gpu --query-gpu=uuid --format=csv,noheader
if ($LASTEXITCODE -ne 0 -or $gpuUuid -notmatch '^GPU-[0-9a-f-]+$') {
    throw "Could not identify NVIDIA GPU $Gpu."
}

$previousVisibility = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_VISIBLE_DEVICES = $gpuUuid
    $PSNativeCommandUseErrorActionPreference = $false
    while ($true) {
        & $python -B -u (Join-Path $PSScriptRoot "perplexity_embeddings.py") $BindAddress $Port 0
        $exitCode = $LASTEXITCODE
        if ($exitCode -in @(130, -1073741510, 3221225786)) { break }
        Write-Host "Embedding server exited with code $exitCode. Restarting in 5 seconds. Press Ctrl+C to stop."
        Start-Sleep -Seconds 5
    }
} finally {
    $env:CUDA_VISIBLE_DEVICES = $previousVisibility
}
