<#
.SYNOPSIS
    Master turnkey runner for LeanLLM v0.1.0 live hardware tuning & release gates (G1-G8).
    Run in a normal PowerShell window inside the LeanLLM repo (so Win32 PDH RAPL
    and page-fault counters are active).
#>
param(
    [int]$TuningPairs = 3,
    [int]$PilotSoakSeconds = 600,
    [int]$FullSoakSeconds = 7200,
    [string]$PythonExe = "",
    [string]$LogDir = "",
    [string]$G5RunJson = "",
    [string]$G5DirectBaseline = "",
    [switch]$SkipTuning,
    [switch]$SkipFullSoak,
    [switch]$SkipG5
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
    Write-Host "=== [1/8] Gate G1: Full pytest suite ===" -ForegroundColor Cyan
    & $PythonExe -m pytest server/tests/ scripts/tests/ leanllm/tests/ -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if (-not $SkipTuning) {
        Write-Host "`n=== [2/8] Phase 2: Single-variable alternating A/B tuning (T1-T4) ===" -ForegroundColor Cyan
        & (Join-Path $PSScriptRoot "run_phase2_all.ps1") -Pairs $TuningPairs -PythonExe $PythonExe -LogDir $LogDir
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "`n=== [3/8] Freeze winning v0.1.0 config -> configs/frozen_v010.json ===" -ForegroundColor Cyan
    & $PythonExe scripts/freeze_config.py --log-dir $LogDir --out "configs/frozen_v010.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $frozen = Get-Content "configs/frozen_v010.json" | ConvertFrom-Json
    $cfgHash = $frozen.config_hash
    Write-Host "Frozen config_hash: $cfgHash" -ForegroundColor Green

    Write-Host "`n=== [4/8] Live Gates G2 (llama.cpp), G3 (decode <=5%), G4 (auth 401/403) ===" -ForegroundColor Cyan
    & $PythonExe scripts/verify_live_gates.py --frozen-config "configs/frozen_v010.json" --log-dir $LogDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== [5/8] Live Gate G2 (Ollama attach) & Live Gate G6 (>32K overflow) ===" -ForegroundColor Cyan
    & $PythonExe scripts/run_gate_checks.py --gate g2_ollama --out (Join-Path $LogDir "gate_g2_ollama_evidence.json")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $PythonExe scripts/run_gate_checks.py --gate g6_overflow --out (Join-Path $LogDir "gate_g6_overflow_evidence.json")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if (-not $SkipG5) {
        Write-Host "`n=== [6/8] Gate G5: 60-turn long session evaluation ===" -ForegroundColor Cyan
        if ([string]::IsNullOrWhiteSpace($G5RunJson) -or [string]::IsNullOrWhiteSpace($G5DirectBaseline)) {
            Write-Error "Gate G5 requires -G5RunJson and -G5DirectBaseline (or pass -SkipG5 explicitly)."
            exit 2
        }
        & $PythonExe scripts/evaluate_g5_d2.py $G5RunJson --direct-baseline $G5DirectBaseline --expected-config-hash $cfgHash --out (Join-Path $LogDir "gate_g5_evidence.json")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "`n=== [7/8] Gate G7 Pilot Soak ($PilotSoakSeconds s) ===" -ForegroundColor Cyan
    $pilotSummary = Join-Path $LogDir "soak_pilot_summary.json"
    & $PythonExe scripts/run_soak_2h.py --duration-s $PilotSoakSeconds --log-dir $LogDir --mode pilot --summary-out $pilotSummary
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if (-not $SkipFullSoak) {
        Write-Host "`n=== [8/8] Gate G7 Full 2-Hour Soak ($FullSoakSeconds s) ===" -ForegroundColor Cyan
        & $PythonExe scripts/run_soak_2h.py --duration-s $FullSoakSeconds --log-dir $LogDir --mode soak --pilot-summary $pilotSummary
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "`n=== Gates G1-G7 complete. Next: Gate G8 (fresh install outside repo): ===" -ForegroundColor Green
    Write-Host "  pipx install git+<REPO_URL>@v0.1.0-rc1"
    Write-Host "  leanllm doctor --json"
}
finally {
    Pop-Location
}
