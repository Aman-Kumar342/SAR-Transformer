# Push entire project to https://github.com/Aman-Kumar342/SAR-Transformer
# Run: powershell -ExecutionPolicy Bypass -File .\scripts\push_all_to_github.ps1
# Requires: Git for Windows, GitHub auth (HTTPS PAT or Git Credential Manager).

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$git = @(
  "${env:ProgramFiles}\Git\cmd\git.exe",
  "${env:ProgramFiles(x86)}\Git\cmd\git.exe",
  "${env:LocalAppData}\Programs\Git\cmd\git.exe"
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if (-not $git) {
  $cmd = Get-Command git -ErrorAction SilentlyContinue
  if ($cmd) { $git = $cmd.Source }
}

if (-not $git) {
  Write-Error "Git not found. Install Git for Windows and re-run, or run the git commands manually from the repo root."
}

function Invoke-Git {
  param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Args)
  & $git @Args
  if ($LASTEXITCODE -ne 0) { throw "git $($Args -join ' ') failed with exit $LASTEXITCODE" }
}

if (-not (Test-Path (Join-Path $RepoRoot ".git"))) {
  Invoke-Git "init"
}

Invoke-Git "add", "-A"

$porcelain = & $git -C $RepoRoot "status" "--porcelain" 2>&1
if (-not $porcelain) {
  Write-Host "Nothing to commit (working tree clean)."
} else {
  Invoke-Git "commit", "-m", "Add SAR-Transformer project: IEEE Access manuscript, thesis sources, assets"
}

Invoke-Git "branch", "-M", "main"

$origin = "https://github.com/Aman-Kumar342/SAR-Transformer.git"
$remotes = & $git -C $RepoRoot "remote" 2>&1
if ($remotes -match '(?m)^origin\s*$') {
  Invoke-Git "remote", "set-url", "origin", $origin
} else {
  Invoke-Git "remote", "add", "origin", $origin
}

Write-Host "Pushing to origin/main ..."
Invoke-Git "push", "-u", "origin", "main"
Write-Host "Done."
