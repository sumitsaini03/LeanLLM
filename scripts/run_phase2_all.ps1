<#
.SYNOPSIS
    Runs all Phase 2 single-variable alternating A/B tuning experiments (3 pairs each)
    on llama-server using winner carry-forward across T1 -> T2 -> T3 -> T4.

.DESCRIPTION
    Executes T1 (-cram 512 vs 0), T2 (--no-reasoning-preserve vs preserve),
    T3 (--reasoning-budget 256 vs 1024 with code_max_tokens = budget + 1024),
    and T4 (top-k 0 vs top-k 20), saving raw JSON results to -LogDir (or $env:LEANLLM_LOG_DIR).
#>
param(
    [int]$Pairs = 3,
    [string]$PythonExe = "",
    [string]$LogDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
}
if (-not (Test-Path $PythonExe)) {
    Write-Error "Python executable not found: $PythonExe. Pass -PythonExe or create .venv."
    exit 1
}
if ([string]::IsNullOrWhiteSpace($LogDir)) {
    $LogDir = $env:LEANLLM_LOG_DIR
}
if ([string]::IsNullOrWhiteSpace($LogDir)) {
    Write-Error "Log directory not set. Pass -LogDir or set LEANLLM_LOG_DIR."
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "=== Phase 2 T1: -cram 512 vs -cram 0 ($Pairs alternating pairs) ===" -ForegroundColor Cyan
    & $PythonExe scripts/run_phase2_tuning.py --exp t1_cram --pairs $Pairs --log-dir $LogDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== Phase 2 T2: --no-reasoning-preserve vs preserve ($Pairs alternating pairs) ===" -ForegroundColor Cyan
    & $PythonExe scripts/run_phase2_tuning.py --exp t2_preserve --pairs $Pairs --log-dir $LogDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== Phase 2 T3: --reasoning-budget 256 vs 1024 ($Pairs alternating pairs) ===" -ForegroundColor Cyan
    & $PythonExe scripts/run_phase2_tuning.py --exp t3_budget --pairs $Pairs --log-dir $LogDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== Phase 2 T4: sampling top-k 0 vs top-k 20 ($Pairs alternating pairs) ===" -ForegroundColor Cyan
    & $PythonExe scripts/run_phase2_tuning.py --exp t4_sampling --pairs $Pairs --log-dir $LogDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`nAll Phase 2 experiments finished. Results saved in $LogDir\phase2_*.json" -ForegroundColor Green
}
finally {
    Pop-Location
}
