<#
.SYNOPSIS
    Stops all background processes started by Start-Demo.ps1.
#>
[CmdletBinding()]
param()

$DemoRoot = $PSScriptRoot
$PidFile = Join-Path $DemoRoot ".demo_pids.json"

if (-not (Test-Path $PidFile)) {
    Write-Host "[INFO] No running TC-GraphFormer demo PID file found." -ForegroundColor Gray
    exit 0
}

$data = Get-Content -Path $PidFile -Raw | ConvertFrom-Json
foreach ($key in @("api_pid", "site_pid")) {
    $pidVal = $data.$key
    if ($pidVal) {
        $proc = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
            Write-Host "[STOPPED] $key (PID $pidVal)" -ForegroundColor Yellow
        }
    }
}

Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "[OK] TC-GraphFormer portable demo stopped cleanly." -ForegroundColor Green
