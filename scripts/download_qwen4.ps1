# Resumable download script for AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF (AD-IQ4_XS)
# Stores strictly on D:\ so C:\ stays free. Safe to re-run; curl -C - resumes partial shards.
param(
  [string]$OutDir = "D:\models\qwen4-uncensored"
)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$base = "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main"
$files = @(
  "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
  "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf",
  "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"
)

foreach ($f in $files) {
  $dest = Join-Path $OutDir $f
  Write-Host "Downloading / resuming $f -> $dest"
  curl.exe -L -C - --retry 10 --retry-delay 5 -o $dest "$base/$f"
  if ($LASTEXITCODE -ne 0) {
    throw "Download failed for $f (exit $LASTEXITCODE). Re-run this script to resume."
  }
}

Write-Host "All Qwen4-35B-A3B AD-IQ4_XS files verified on $OutDir"
Get-ChildItem $OutDir -Filter "*.gguf" | Select-Object Name, @{N='GiB';E={[math]::Round($_.Length/1GB,2)}}

# Optional: Strata's Qwen4-35B-A3B engine (strata-q4-lite, NOT strata-glimmer!)
# Driver 621.40 supports CUDA 13 (536 MiB vs 855 MiB CUDA 12):
#   curl.exe -L -C - -o "D:\downloads\strata-q4-lite-0.1.89-win-cuda13.tar.gz" "https://github.com/Niko1221/Strata/releases/download/v0.2.37/strata-q4-lite-0.1.89-windows-x86_64-cuda-cuda13.tar.gz"
#   New-Item -ItemType Directory -Force -Path "D:\engines\strata\q4-lite" | Out-Null
#   tar.exe -xzf "D:\downloads\strata-q4-lite-0.1.89-win-cuda13.tar.gz" -C "D:\engines\strata\q4-lite"
