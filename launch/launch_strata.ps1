# =============================================================================
# Stage 1 - Strata serving Qwen4-35B-A3B (Jev tree scorer) on ONE GPU.
#
# Every path comes from an environment variable so this file carries no host
# specific path. Set these before running:
#   STRATA_EXE          strata.exe (the build that supports your pack)
#   STRATA_SERVER_DIR   directory containing serve/server.py
#   STRATA_PYTHON       python.exe used by the server front end
#   STRATA_RUN_CONFIG   run.json describing the pack, tokenizer, port, flags
#   CUDA_VISIBLE_DEVICES  must be "0" or "1" - exactly one card
#
# The script refuses to start a second copy on the same port and refuses to run
# while a trainer process owns the GPUs.
# =============================================================================
[CmdletBinding()]
param(
    [int]$Port = 8082,
    [string]$Config = $env:STRATA_RUN_CONFIG,
    [string]$Strata = $env:STRATA_EXE,
    [string]$ServerDir = $env:STRATA_SERVER_DIR,
    [string]$Python = $env:STRATA_PYTHON,
    [string]$Gpu = $(if ($env:CUDA_VISIBLE_DEVICES) { $env:CUDA_VISIBLE_DEVICES } else { "1" }),
    [switch]$Check
)

$ErrorActionPreference = "Stop"

foreach ($pair in @(
    @{ Name = "STRATA_EXE"; Value = $Strata },
    @{ Name = "STRATA_SERVER_DIR"; Value = $ServerDir },
    @{ Name = "STRATA_PYTHON"; Value = $Python },
    @{ Name = "STRATA_RUN_CONFIG"; Value = $Config }
)) {
    if (-not $pair.Value) { Write-Error "$($pair.Name) is not set"; exit 1 }
    if (-not (Test-Path -LiteralPath $pair.Value)) { Write-Error "missing: $($pair.Value)"; exit 1 }
}

if ($Gpu -notin @("0", "1")) {
    Write-Error "CUDA_VISIBLE_DEVICES must be exactly '0' or '1' (got '$Gpu')"
    exit 1
}
if (-not (Test-Path -LiteralPath $Config)) { Write-Error "missing run config: $Config"; exit 1 }

if (Get-Process -Name "train" -ErrorAction SilentlyContinue) {
    Write-Error "train.exe is running and owns the GPUs. Refusing to start."
    exit 1
}

$listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listening) {
    Write-Error "port $Port is already in use (pid $($listening[0].OwningProcess))."
    exit 1
}

$env:CUDA_VISIBLE_DEVICES = $Gpu
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"

Write-Host "GPU$Gpu -> port $Port"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
}

if ($Check) {
    Write-Host "preflight only (-Check): not starting."
    exit 0
}

Push-Location $ServerDir
try {
    & $Python "serve/server.py" --engine strata --config $Config --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}

# Endpoint: http://127.0.0.1:$Port/v1/chat/completions
# Health:   http://127.0.0.1:$Port/health
