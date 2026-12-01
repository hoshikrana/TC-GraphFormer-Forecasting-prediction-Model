<#
.SYNOPSIS
    Sets up a local CPU-only Python virtual environment for the TC-GraphFormer Portable Demo.
.DESCRIPTION
    Creates .\.venv inside this portable-demo folder and installs the minimal CPU-only
    PyTorch and FastAPI packages needed to run live model inference on the 25 bundled
    input-only fixtures. All paths are resolved relative to $PSScriptRoot.

    If setup is skipped or fails (for example, offline without wheels), Start-Demo.ps1
    still runs cleanly in Replay-Only Mode with all 17 historical storms, 1,815 archived
    forecasts, and 88 calibrated sensor images.
#>
[CmdletBinding()]
param(
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$DemoRoot = $PSScriptRoot
$VenvDir = Join-Path $DemoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$ReqFile = Join-Path $DemoRoot "requirements-cpu.txt"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " TC-GraphFormer Portable Demo - Environment Setup (CPU)" -ForegroundColor Cyan
Write-Host " Demo Root: $DemoRoot" -ForegroundColor DarkGray
Write-Host "============================================================" -ForegroundColor Cyan

function Resolve-BasePython {
    param([string]$Requested)
    if ($Requested -and (Test-Path $Requested)) {
        return @{ Exe = $Requested; Args = @() }
    }
    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($ver in @("-3.12", "-3.11", "-3.10", "-3.9", "-3")) {
            try {
                $out = & py $ver -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $out) {
                    return @{ Exe = "py"; Args = @($ver) }
                }
            } catch {}
        }
    }
    $pythonCmd = Get-Command "python" -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        return @{ Exe = $pythonCmd.Source; Args = @() }
    }
    return $null
}

$pyInfo = Resolve-BasePython -Requested $PythonExe
if (-not $pyInfo) {
    Write-Host ""
    Write-Host "[ERROR] Python 3.9-3.12 was not found on PATH." -ForegroundColor Red
    Write-Host "Install Python 3.11 or 3.12 from https://www.python.org/downloads/windows/" -ForegroundColor Yellow
    Write-Host "Note: You can still inspect the full static website in Replay-Only Mode if Python is installed later." -ForegroundColor Yellow
    exit 1
}

Write-Host "[1/4] Detected Python: $($pyInfo.Exe) $($pyInfo.Args -join ' ')"
& $pyInfo.Exe @($pyInfo.Args + @("--version"))

if (-not (Test-Path $VenvPython)) {
    Write-Host "[2/4] Creating isolated virtual environment at .\.venv ..."
    & $pyInfo.Exe @($pyInfo.Args + @("-m", "venv", $VenvDir))
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Failed to create virtual environment." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "[2/4] Reusing existing virtual environment at .\.venv"
}

Write-Host "[3/4] Installing minimal CPU-only inference dependencies..."
& $VenvPython -m pip install --upgrade pip --quiet
& $VenvPython -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r $ReqFile
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[WARNING] Dependency installation failed (check internet access or Python version 3.9-3.12)." -ForegroundColor Yellow
    Write-Host "You can still launch Start-Demo.ps1 in Replay-Only Mode (all 17 storms & 1,815 archived forecasts work)." -ForegroundColor Yellow
    exit 1
}

Write-Host "[4/4] Running self-check (PyTorch CPU + safetensors SHA-256 verification)..."
$SelfCheckScript = Join-Path $DemoRoot "backend\self_check.py"
& $VenvPython $SelfCheckScript
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Self-check failed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[SUCCESS] Setup complete. Run .\Start-Demo.ps1 to launch the demo." -ForegroundColor Green
