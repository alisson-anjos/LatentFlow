# LatentFlow — Windows PowerShell Launcher
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Port = if ($env:PORT) { $env:PORT } else { "8000" }

Write-Host "Starting LatentFlow Studio on http://localhost:$Port ..." -ForegroundColor Green
Push-Location "$RepoRoot\backend"
& .venv\Scripts\uvicorn.exe latentflow.main:app --host 0.0.0.0 --port $Port
Pop-Location
