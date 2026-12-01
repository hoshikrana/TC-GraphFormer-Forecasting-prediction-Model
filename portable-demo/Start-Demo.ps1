<#
.SYNOPSIS
    Starts the TC-GraphFormer Portable Demonstration (static web app + optional CPU inference API).
.DESCRIPTION
    Resolves all paths strictly relative to $PSScriptRoot.
    - Serves the static web app at http://127.0.0.1:<SitePort>/ (default 3000).
    - Starts the local FastAPI PyTorch inference server at http://127.0.0.1:<ApiPort>/ (default 8000)
      when .\.venv is present and -ReplayOnly is not specified.
    - If .\.venv is not installed, automatically launches in Replay-Only Mode so all 17 historical
      storms, 1,815 archived forecasts, and 88 calibrated sensor PNGs remain immediately usable.
#>
[CmdletBinding()]
param(
    [int]$SitePort = 3000,
    [int]$ApiPort = 8000,
    [switch]$ReplayOnly,
    [switch]$NoBrowser,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$DemoRoot = $PSScriptRoot
$VenvPython = Join-Path $DemoRoot ".venv\Scripts\python.exe"
$StaticScript = Join-Path $DemoRoot "backend\static_server.py"
$ApiScript = Join-Path $DemoRoot "backend\app_fastapi.py"
$SiteDir = Join-Path $DemoRoot "site"
$PidFile = Join-Path $DemoRoot ".demo_pids.json"
$LogDir = Join-Path $DemoRoot ".logs"

if (-not (Test-Path $SiteDir)) {
    Write-Host "[ERROR] Static website directory missing: $SiteDir" -ForegroundColor Red
    exit 1
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Pick Python executable for the zero-dependency static server
function Resolve-AnyPython {
    param([string]$Requested, [string]$VenvPy)
    if ($Requested -and (Test-Path $Requested)) { return @{ Exe = $Requested; PrefixArgs = @() } }
    if (Test-Path $VenvPy) { return @{ Exe = $VenvPy; PrefixArgs = @() } }
    $pyCmd = Get-Command "python" -ErrorAction SilentlyContinue
    if ($pyCmd) { return @{ Exe = $pyCmd.Source; PrefixArgs = @() } }
    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($pyLauncher) { return @{ Exe = $pyLauncher.Source; PrefixArgs = @("-3") } }
    return $null
}

$staticPy = Resolve-AnyPython -Requested $PythonExe -VenvPy $VenvPython
if (-not $staticPy) {
    Write-Host "[ERROR] Python 3 is required to serve the local static site." -ForegroundColor Red
    Write-Host "Install Python 3 from https://www.python.org/downloads/windows/ and retry." -ForegroundColor Yellow
    exit 1
}

# Stop any prior instance cleanly
if (Test-Path $PidFile) {
    & (Join-Path $DemoRoot "Stop-Demo.ps1") | Out-Null
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " TC-GraphFormer Portable Windows Demonstration" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$startedPids = @{}

# 1. Start Static Web Server
$siteArgs = @($staticPy.PrefixArgs + @($StaticScript, "--host", "127.0.0.1", "--port", "$SitePort", "--dir", $SiteDir))
$siteProc = Start-Process -FilePath $staticPy.Exe -ArgumentList $siteArgs `
    -WorkingDirectory $DemoRoot `
    -RedirectStandardOutput (Join-Path $LogDir "site.out.log") `
    -RedirectStandardError (Join-Path $LogDir "site.err.log") `
    -WindowStyle Hidden -PassThru
$startedPids["site_pid"] = $siteProc.Id
$startedPids["site_url"] = "http://127.0.0.1:$SitePort/"

# 2. Start Local CPU PyTorch Backend (if available and not ReplayOnly)
$mode = "replay_only"
$apiPythonToUse = $null
if (-not $ReplayOnly) {
    if (Test-Path $VenvPython) {
        $apiPythonToUse = $VenvPython
    } elseif ($PythonExe -and (Test-Path $PythonExe)) {
        # Optional explicit Python override (e.g., existing conda/venv with torch+fastapi)
        $apiPythonToUse = $PythonExe
    }
}

if ($apiPythonToUse) {
    Write-Host "[INFO] Starting local CPU PyTorch inference API on http://127.0.0.1:$ApiPort ..."
    $apiProc = Start-Process -FilePath $apiPythonToUse `
        -ArgumentList @($ApiScript, "--host", "127.0.0.1", "--port", "$ApiPort") `
        -WorkingDirectory $DemoRoot `
        -RedirectStandardOutput (Join-Path $LogDir "api.out.log") `
        -RedirectStandardError (Join-Path $LogDir "api.err.log") `
        -WindowStyle Hidden -PassThru
    $startedPids["api_pid"] = $apiProc.Id
    $startedPids["api_url"] = "http://127.0.0.1:$ApiPort/"

    # Wait up to 45s for /health
    $apiReady = $false
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        if ($apiProc.HasExited) { break }
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/health" -TimeoutSec 2
            if ($resp.status -eq "healthy") {
                $apiReady = $true
                break
            }
        } catch {}
    }

    if ($apiReady) {
        $mode = "full_live_compute"
        Write-Host "[OK] Live CPU PyTorch Inference API is healthy (S24_Ep10, 25 compute fixtures)." -ForegroundColor Green
    } else {
        Write-Host "[WARNING] Local PyTorch inference backend did not become healthy. Continuing in Replay-Only Mode." -ForegroundColor Yellow
        if (-not $apiProc.HasExited) {
            Stop-Process -Id $apiProc.Id -Force -ErrorAction SilentlyContinue
        }
        $startedPids.Remove("api_pid")
        $startedPids.Remove("api_url")
    }
} else {
    Write-Host "[INFO] Starting in Replay-Only Mode (17 storms, 1,815 archived forecasts, 88 sensor PNGs)." -ForegroundColor Yellow
    Write-Host "       To enable live CPU PyTorch compute on the 25 fixtures, run .\Setup-Demo.ps1 once." -ForegroundColor DarkGray
}

# Wait briefly for static server
$siteReady = $false
for ($i = 0; $i -lt 15; $i++) {
    Start-Sleep -Milliseconds 300
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$SitePort/" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) {
            $siteReady = $true
            break
        }
    } catch {}
}

if (-not $siteReady) {
    Write-Host "[ERROR] Static website server failed to start on port $SitePort." -ForegroundColor Red
    exit 1
}

$startedPids["mode"] = $mode
$startedPids["started_utc"] = (Get-Date).ToUniversalTime().ToString("o")
$startedPids | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Write-Host ""
Write-Host "[READY] TC-GraphFormer Demo URL: http://127.0.0.1:$SitePort/" -ForegroundColor Green
Write-Host "        Mode: $mode" -ForegroundColor Gray
Write-Host "        Note: Internet access is required for OpenFreeMap basemap vector tiles." -ForegroundColor DarkGray
Write-Host "        Run .\Stop-Demo.ps1 to stop all background demo processes." -ForegroundColor DarkGray

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$SitePort/"
}
