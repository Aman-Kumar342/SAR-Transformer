# First-time GitHub push for SAR-Transformer
# Prerequisites: Git for Windows installed, GitHub auth (browser or PAT).
# From repo root:
#   powershell -ExecutionPolicy Bypass -File .\scripts\git_first_push.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
  Write-Error "Git is not installed or not on PATH. Install from https://git-scm.com/download/win then re-run."
}

if (-not (Test-Path README.md)) {
  "# SAR-Transformer" | Out-File -FilePath README.md -Encoding utf8
}

if (-not (Test-Path .git)) {
  git init
}

git add README.md
git commit -m "first commit"
if ($LASTEXITCODE -ne 0) {
  Write-Host "Commit skipped (nothing new to commit or already committed)."
}

git branch -M main

$remote = "https://github.com/Aman-Kumar342/SAR-Transformer.git"
if (git remote 2>$null | Select-String -Pattern '^origin$' -Quiet) {
  git remote set-url origin $remote
} else {
  git remote add origin $remote
}

git push -u origin main
