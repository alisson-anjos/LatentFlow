# LatentFlow — Windows PowerShell Launcher
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Port = if ($env:PORT) { $env:PORT } else { "8000" }

Write-Host "Starting LatentFlow Studio on http://localhost:$Port ..." -ForegroundColor Green
if (-not (Test-Path "$RepoRoot\frontend\dist\index.html") -or -not (Test-Path "$RepoRoot\backend\.venv\Scripts\uvicorn.exe")) {
    throw "Run .\scripts\install.ps1 from the repository root first."
}
Push-Location "$RepoRoot\backend"
try {
    & .venv\Scripts\uvicorn.exe latentflow.main:app --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) { throw "Uvicorn exited with code $LASTEXITCODE" }
} finally { Pop-Location }
