# LatentFlow — One-Command Windows PowerShell Installer (CUDA 12.8 + Node 22)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "==> [1/4] Checking uv..." -ForegroundColor Cyan
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
if ($LASTEXITCODE -ne 0) { throw "Installation failed with exit code $LASTEXITCODE" }
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "==> [2/4] Setting up Python 3.12 backend & PyTorch CUDA 12.8..." -ForegroundColor Cyan
Push-Location "$RepoRoot\backend"
try {
uv venv --python 3.12 --allow-existing .venv
if ($LASTEXITCODE -ne 0) { throw "Installation failed with exit code $LASTEXITCODE" }
# exact, tested versions (requirements*.lock; scripts/lock_deps.sh regenerates them)
uv pip install --python .venv\Scripts\python.exe -r requirements.lock
if ($LASTEXITCODE -ne 0) { throw "Installation failed with exit code $LASTEXITCODE" }
uv pip install --python .venv\Scripts\python.exe -r requirements-gpu.lock --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
if ($LASTEXITCODE -ne 0) { throw "Installation failed with exit code $LASTEXITCODE" }
uv pip install --python .venv\Scripts\python.exe --no-deps -e .
if ($LASTEXITCODE -ne 0) { throw "Installation failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }

Write-Host "==> [3/4] Building React frontend..." -ForegroundColor Cyan
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js 22 (npm) is required. Install from https://nodejs.org/ and re-run."
}
Push-Location "$RepoRoot\frontend"
try {
npm ci
if ($LASTEXITCODE -ne 0) { throw "Installation failed with exit code $LASTEXITCODE" }
npm run build
if ($LASTEXITCODE -ne 0) { throw "Installation failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -or -not (Get-Command ffprobe -ErrorAction SilentlyContinue)) {
    Write-Warning "Install FFmpeg and add its bin directory to PATH for video workflows and tests."
}
Write-Host "==> [4/4] Done! Run .\scripts\start.ps1 to launch LatentFlow on http://localhost:8000" -ForegroundColor Green
