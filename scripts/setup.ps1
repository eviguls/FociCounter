# FociCounter setup for Windows. Safe to run again: it only adds what is missing.
# Usage (Claude runs this for you):
#   powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 -PluginRoot <plugin folder> -DataDir <data folder>
param(
    [Parameter(Mandatory = $true)][string]$PluginRoot,
    [Parameter(Mandatory = $true)][string]$DataDir
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

Write-Host "== FociCounter setup (Windows) =="
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

# 1. uv: one small program that downloads Python and all packages into a private folder.
#    No administrator rights, nothing installed system-wide.
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Host "[1/3] Installing uv (Python package manager, ~30 MB)..."
    $env:UV_NO_MODIFY_PATH = "1"
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    $uv = Get-Command uv -ErrorAction Stop
} else {
    Write-Host "[1/3] uv already installed: $($uv.Source)"
}

# 2. Python 3.11 + the exact package versions in uv.lock, into <DataDir>\venv.
Write-Host "[2/3] Installing Python 3.11 and FociCounter's packages (first time ~2 GB, 5-15 min)..."
$env:UV_PROJECT_ENVIRONMENT = Join-Path $DataDir "venv"
& $uv.Source sync --project $PluginRoot --frozen --no-dev --no-editable --python 3.11
if ($LASTEXITCODE -ne 0) { throw "uv sync failed (exit $LASTEXITCODE)" }

# 3. Check everything works and pre-download the Cellpose and Spotiflow models.
Write-Host "[3/3] Checking the installation and downloading the AI models..."
$fc = Join-Path $DataDir "venv\Scripts\focicounter.exe"
& $fc doctor --models --workdir $DataDir
if ($LASTEXITCODE -ne 0) { throw "focicounter doctor reported a problem (see above)" }
Write-Host "SETUP COMPLETE. FociCounter command: $fc"
