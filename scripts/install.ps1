# LatentFlow — One-Command Windows PowerShell Installer (CUDA 12.8 + Node 22)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "==> [1/4] Checking uv..." -ForegroundColor Cyan
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "==> [2/4] Setting up Python 3.12 backend & PyTorch CUDA 12.8..." -ForegroundColor Cyan
Push-Location "$RepoRoot\backend"
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe safetensors hf-xet
Pop-Location

Write-Host "==> [3/4] Building React frontend..." -ForegroundColor Cyan
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js 20+ (npm) is required. Install from https://nodejs.org/ and re-run."
}
Push-Location "$RepoRoot\frontend"
npm ci
npm run build
Pop-Location

Write-Host "==> [4/4] Done! Run .\scripts\start.ps1 to launch LatentFlow on http://localhost:8000" -ForegroundColor Green
