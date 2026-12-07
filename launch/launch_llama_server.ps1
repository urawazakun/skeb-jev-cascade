# =============================================================================
# llama-server template (OpenAI-compatible /v1, single GPU).
#
# Kept as a template because not every build can load every pack: check
# `llama-server --help` and the model's pre-tokenizer support before relying on
# it. Paths come from environment variables; nothing host-specific is stored.
#
#   LLAMA_EXE     llama-server executable
#   LLAMA_MODEL   local .gguf path
#   LLAMA_MMPROJ  optional multimodal projector path (Vision)
#   CUDA_VISIBLE_DEVICES  must be "0" or "1"
# =============================================================================
[CmdletBinding()]
param(
    [int]$Port = 8081,
    [string]$Exe = $env:LLAMA_EXE,
    [string]$Model = $env:LLAMA_MODEL,
    [string]$Mmproj = $env:LLAMA_MMPROJ,
    [string]$Gpu = $(if ($env:CUDA_VISIBLE_DEVICES) { $env:CUDA_VISIBLE_DEVICES } else { "1" }),
    [int]$Ctx = 32768,
    [int]$Parallel = 1,
    [switch]$Check
)

$ErrorActionPreference = "Stop"

if (-not $Exe) { Write-Error "LLAMA_EXE is not set"; exit 1 }
if (-not $Model) { Write-Error "LLAMA_MODEL is not set"; exit 1 }
if (-not (Test-Path -LiteralPath $Exe)) { Write-Error "missing: $Exe"; exit 1 }
if (-not (Test-Path -LiteralPath $Model)) { Write-Error "missing: $Model"; exit 1 }
if ($Gpu -notin @("0", "1")) {
    Write-Error "CUDA_VISIBLE_DEVICES must be exactly '0' or '1' (got '$Gpu')"
    exit 1
}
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
$llamaArgs = @(
    "-m", $Model,
    "--host", "127.0.0.1", "--port", "$Port",
    "-c", "$Ctx",
    "--parallel", "$Parallel",
    "--n-gpu-layers", "999",
    "--flash-attn",
    "--jinja",
    "--metrics"
)
if ($Mmproj) { $llamaArgs += @("--mmproj", $Mmproj) }

Write-Host "GPU$Gpu -> port $Port : $Model"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
}
if ($Check) { Write-Host "preflight only (-Check): not starting."; exit 0 }

& $Exe @llamaArgs
