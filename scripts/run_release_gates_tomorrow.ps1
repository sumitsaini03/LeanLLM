<#
.SYNOPSIS
    Master turnkey runner for LeanLLM v0.1.0 live hardware tuning & release gates (G1-G8).
    Run in a normal PowerShell window inside D:\leanllm-logs\LeanLLM (so Win32 PDH RAPL
    and page-fault counters are active).
#>
param(
    [int]$TuningPairs = 3,
    [int]$PilotSoakSeconds = 600,
    [int]$FullSoakSeconds = 7200,
    [switch]$SkipTuning,
    [switch]$SkipFullSoak,
    [string]$PythonExe = "C:\Users\sumit saini\Desktop\LEAN-LLM -6GB\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location "D:\leanllm-logs\LeanLLM"

Write-Host "=== [1/7] Gate G1: Full pytest suite ===" -ForegroundColor Cyan
& $PythonExe -m pytest server/tests/ scripts/tests/ -q

if (-not $SkipTuning) {
    Write-Host "`n=== [2/7] Phase 2: Single-variable alternating A/B tuning (T1-T4) ===" -ForegroundColor Cyan
    .\scripts\run_phase2_all.ps1 -Pairs $TuningPairs -PythonExe $PythonExe
}

Write-Host "`n=== [3/7] Freeze winning v0.1.0 config -> configs/frozen_v010.json ===" -ForegroundColor Cyan
& $PythonExe scripts/freeze_config.py
$frozen = Get-Content "configs/frozen_v010.json" | ConvertFrom-Json
$cfgHash = $frozen.config_hash
Write-Host "Frozen config_hash: $cfgHash" -ForegroundColor Green

Write-Host "`n=== [4/7] Live Gates G2 (llama.cpp), G3 (decode <=5%), G4 (auth 401) ===" -ForegroundColor Cyan
& $PythonExe scripts/verify_live_gates.py

Write-Host "`n=== [5/7] Live Gate G2 (Ollama attach; UNTESTED if daemon stopped) & G6 (>32K) ===" -ForegroundColor Cyan
& $PythonExe scripts/run_gate_checks.py --gate g2_ollama
& $PythonExe scripts/run_gate_checks.py --gate g6_overflow --fake-backend --config-hash $cfgHash

Write-Host "`n=== [6/7] Pilot Soak ($PilotSoakSeconds s) ===" -ForegroundColor Cyan
& $PythonExe scripts/run_soak_2h.py --duration-s $PilotSoakSeconds

if (-not $SkipFullSoak) {
    Write-Host "`n=== [7/7] Gate G7: Full 2-Hour Soak ($FullSoakSeconds s) ===" -ForegroundColor Cyan
    & $PythonExe scripts/run_soak_2h.py --duration-s $FullSoakSeconds
}

Write-Host "`n=== Done! Next: push & tag v0.1.0, then test Gate G8 in a fresh venv: ===" -ForegroundColor Green
Write-Host "  pipx install git+<YOUR_REPO_URL>@v0.1.0"
Write-Host "  leanllm doctor --json"
