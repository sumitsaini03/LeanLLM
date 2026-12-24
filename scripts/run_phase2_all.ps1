<#
.SYNOPSIS
    Runs all Phase 2 single-variable alternating A/B tuning experiments (3 pairs each)
    on llama-server b13604 in D:\leanllm-logs\LeanLLM.

.DESCRIPTION
    Executes T1 (-cram 512 vs 0), T2 (--no-reasoning-preserve vs preserve),
    T3 (--reasoning-budget 256 vs 1024), and T4 (top-k 0 vs top-k 20 model-card preset),
    saving raw JSON results to D:\leanllm-logs\phase2_<exp>.json.
    Edit the winning parameters between stages if an earlier test wins.
#>
param(
    [int]$Pairs = 3,
    [string]$PythonExe = "C:\Users\sumit saini\Desktop\LEAN-LLM -6GB\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
Set-Location "D:\leanllm-logs\LeanLLM"

Write-Host "=== Phase 2 T1: -cram 512 vs -cram 0 ($Pairs alternating pairs) ===" -ForegroundColor Cyan
& $PythonExe scripts/run_phase2_tuning.py --exp t1_cram --pairs $Pairs

Write-Host "`n=== Phase 2 T2: --no-reasoning-preserve vs preserve ($Pairs alternating pairs) ===" -ForegroundColor Cyan
& $PythonExe scripts/run_phase2_tuning.py --exp t2_preserve --pairs $Pairs

Write-Host "`n=== Phase 2 T3: --reasoning-budget 256 vs 1024 ($Pairs alternating pairs) ===" -ForegroundColor Cyan
& $PythonExe scripts/run_phase2_tuning.py --exp t3_budget --pairs $Pairs

Write-Host "`n=== Phase 2 T4: sampling top-k 0 vs top-k 20 ($Pairs alternating pairs) ===" -ForegroundColor Cyan
& $PythonExe scripts/run_phase2_tuning.py --exp t4_sampling --pairs $Pairs

Write-Host "`nAll Phase 2 experiments finished. Results saved in D:\leanllm-logs\phase2_*.json" -ForegroundColor Green
