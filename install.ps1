<#
.SYNOPSIS
  One-step, zero-admin installer for LeanLLM on Windows (PowerShell 5.1+).

.DESCRIPTION
  Finds Python 3.10+, installs pipx into your user profile if missing, installs
  LeanLLM (with [gpu] automatically when nvidia-smi is detected), adds pipx's
  bin folder to your user PATH, and prints the exact commands to start.

.EXAMPLE
  irm https://raw.githubusercontent.com/sumitsaini03/LeanLLM/master/install.ps1 | iex

.EXAMPLE
  .\install.ps1 -Ref v0.1.1 -NoGpu
#>
param(
    [string]$Ref = "v0.1.1",
    [switch]$Gpu,
    [switch]$NoGpu,
    [switch]$Local,
    [switch]$Force,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Resolve-Python {
    foreach ($candidate in @(
        @{ Exe = "py"; Args = @("-3") },
        @{ Exe = "python"; Args = @() },
        @{ Exe = "python3"; Args = @() }
    )) {
        if (-not (Get-Command $candidate.Exe -ErrorAction SilentlyContinue)) {
            continue
        }
        $checkArgs = @($candidate.Args) + @("-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}'); sys.exit(0 if sys.version_info >= (3, 10) else 1)")
        $ver = & $candidate.Exe @checkArgs 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver) {
            return @{ Exe = $candidate.Exe; Args = $candidate.Args; Version = ($ver | Select-Object -First 1).Trim() }
        }
    }
    return $null
}

$py = Resolve-Python
if (-not $py) {
    Write-Error "Python 3.10+ is required. Install it from https://www.python.org/downloads/ (check 'Add Python to PATH') and re-run."
    exit 1
}
Write-Host "[LeanLLM] Using $($py.Exe) ($($py.Version))"

$useGpu = $false
if ($Gpu -and $NoGpu) {
    Write-Error "Specify at most one of -Gpu or -NoGpu."
    exit 1
} elseif ($Gpu) {
    $useGpu = $true
} elseif (-not $NoGpu -and (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)) {
    $useGpu = $true
}

$pkgSource = if ($Local) {
    $repoDir = $PSScriptRoot
    if (-not $repoDir) { $repoDir = (Get-Location).Path }
    if ($useGpu) { "${repoDir}[gpu]" } else { $repoDir }
} else {
    $gitUrl = "git+https://github.com/sumitsaini03/LeanLLM.git@$Ref"
    if ($useGpu) { "leanllm[gpu] @ $gitUrl" } else { $gitUrl }
}

if (-not (Get-Command "git" -ErrorAction SilentlyContinue) -and -not $Local) {
    Write-Error "Git is required to install from GitHub. Install Git for Windows (https://git-scm.com/download/win) and re-run."
    exit 1
}

$pipxCmd = Get-Command "pipx" -ErrorAction SilentlyContinue
$pipxExe = if ($pipxCmd) { $pipxCmd.Source } else { $null }
$pipxInvokeArgs = @()

if (-not $pipxExe) {
    Write-Host "[LeanLLM] pipx not found; installing pipx for current user..."
    if (-not $DryRun) {
        $pipArgs = @($py.Args) + @("-m", "pip", "install", "--user", "pipx")
        & $py.Exe @pipArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $pipxExe = $py.Exe
    $pipxInvokeArgs = @($py.Args) + @("-m", "pipx")
}

$installArgs = @($pipxInvokeArgs) + @("install")
if ($Force) { $installArgs += "--force" }
$installArgs += $pkgSource

Write-Host "[LeanLLM] Installing: $pkgSource (gpu=$useGpu)"
if ($DryRun) {
    Write-Host "[DRY-RUN] $pipxExe $($installArgs -join ' ')"
    Write-Host "[DRY-RUN] $pipxExe $(@($pipxInvokeArgs + 'ensurepath') -join ' ')"
    exit 0
}

& $pipxExe @installArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$ensureArgs = @($pipxInvokeArgs) + @("ensurepath")
& $pipxExe @ensureArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$localBin = Join-Path $env:USERPROFILE ".local\bin\leanllm.exe"
$leanllmExe = if (Get-Command "leanllm" -ErrorAction SilentlyContinue) { "leanllm" } elseif (Test-Path $localBin) { $localBin } else { "leanllm" }

Write-Host ""
Write-Host "[LeanLLM] Installation complete!"
if ((Get-Command $leanllmExe -ErrorAction SilentlyContinue) -or (Test-Path $leanllmExe)) {
    & $leanllmExe --version
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host ""
Write-Host "Open a NEW PowerShell window so PATH updates apply, then pick your setup:"
Write-Host "  1) Check your machine:   leanllm doctor"
Write-Host "  2) Attach to Ollama:     leanllm attach --backend ollama --url http://127.0.0.1:11434"
Write-Host "  3) Attach to llama.cpp:  leanllm attach --backend llamacpp --url http://127.0.0.1:8080"
Write-Host "  4) Attach to OpenAI/vLLM: leanllm attach --backend openai --url https://your-endpoint/v1"
Write-Host "  5) Managed llama-server: leanllm init  (one-time), then  leanllm run"
Write-Host ""
Write-Host "Dashboard URL: http://127.0.0.1:8787/"
