#!/usr/bin/env python3
r"""
TC-GraphFormer Portable Windows Demonstration Packager (Phase 4E — Part E).

Builds a self-contained `portable-demo/` folder that can be copied to another
Windows laptop and launched via PowerShell without referencing any paths on
the authoring machine.

Included:
  - site/             Static Next.js export (web/out/) with 17 storms, 1,815
                      archived forecasts, and 88 calibrated sensor PNGs.
  - backend/          Standalone inference server (src/models only, pure-math
                      geodetic helper, FastAPI server, stdlib static server).
  - model/            Frozen S24_Ep10 Safetensors weights (11.73 MB) + config,
                      metadata, and MODEL_CARD.md with strict SHA-256 check.
  - fixtures/         25 strictly input-only .npz fixtures (no ground-truth
                      or canonical_* target keys).
  - Setup-Demo.ps1    Creates local .\.venv relative to $PSScriptRoot and
                      installs minimal CPU PyTorch + FastAPI dependencies.
  - Start-Demo.ps1    Launches static web server (port 3000) + local FastAPI
                      (port 8000), falling back cleanly to Replay-Only Mode if
                      the Python ML backend is not set up.
  - Stop-Demo.ps1     Cleanly terminates started processes via .demo_pids.json.
  - README.md         Windows quickstart, prerequisites, and map-tile notice.
  - manifest.json     SHA-256 inventory and exclusion verification.

Excluded strictly:
  - 100 GB TC-PRIMED NetCDF archive / processed_dataset/
  - Training scripts, training checkpoints (.pt), virtual environments
  - .git directory, secrets, .env files, hardcoded host paths
"""

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


ROOT_DIR = Path.cwd().resolve()
OUT_DIR = ROOT_DIR / "portable-demo"
WEB_OUT_DIR = ROOT_DIR / "web" / "out"
SRC_MODELS_DIR = ROOT_DIR / "src" / "models"
INF_DIR = ROOT_DIR / "services" / "inference"

EXPECTED_SAFETENSORS_SHA256 = (
    "c80323a760d521a85d325d37d487e86ac3308556f7128982601aaf52b5eadde7"
)

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\Hoshik_capstone", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Enjula", re.IGNORECASE),
    re.compile(r"C:\\Users\\Koj Sambyo", re.IGNORECASE),
    re.compile(r"C:\\ProgramData\\miniconda3", re.IGNORECASE),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def build_backend(backend_dir: Path) -> None:
    if backend_dir.exists():
        shutil.rmtree(backend_dir)
    backend_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy minimal src/models/ (no training or baseline scripts)
    target_src = backend_dir / "src"
    (target_src / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
    write_text(target_src / "__init__.py", "# TC-GraphFormer Portable Inference Package\n")
    shutil.copytree(
        SRC_MODELS_DIR,
        target_src / "models",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "baselines.py"),
    )

    # Pure-math geodetic helper (zero NetCDF/dataset dependencies)
    write_text(target_src / "data" / "__init__.py", "")
    write_text(
        target_src / "data" / "dataset.py",
        '"""Minimal geodetic helper for portable TC-GraphFormer serving."""\n'
        "import math\n"
        "from typing import Tuple\n\n\n"
        "def displacement_to_geodetic(\n"
        "    lat0: float, lon0: float, dx_km: float, dy_km: float\n"
        ") -> Tuple[float, float]:\n"
        "    R_earth = 6371.0\n"
        "    d_lat_deg = (dy_km / R_earth) * (180.0 / math.pi)\n"
        "    lat1 = lat0 + d_lat_deg\n"
        "    cos_lat = max(1e-4, math.cos(math.radians(lat0)))\n"
        "    d_lon_deg = (dx_km / (R_earth * cos_lat)) * (180.0 / math.pi)\n"
        "    lon1 = (lon0 + d_lon_deg + 360.0) % 360.0\n"
        "    return float(lat1), float(lon1)\n",
    )

    # 2. Portable inference_core.py resolving paths strictly relative to __file__
    core_src = (INF_DIR / "core.py").read_text(encoding="utf-8")
    portable_core = (
        core_src.replace(
            "REPO_ROOT = Path(__file__).resolve().parents[2]",
            "BACKEND_DIR = Path(__file__).resolve().parent\n"
            "DEMO_ROOT = BACKEND_DIR.parent\n"
            "REPO_ROOT = BACKEND_DIR",
        )
        .replace(
            'DEFAULT_CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "tcprimed_100gb_exp_s24" / "best_checkpoint.pt"',
            'DEFAULT_CHECKPOINT_PATH = DEMO_ROOT / "model" / "model.safetensors"',
        )
        .replace(
            'FIXTURES_DIR = REPO_ROOT / "services" / "inference" / "fixtures"',
            'FIXTURES_DIR = DEMO_ROOT / "fixtures"',
        )
    )
    write_text(backend_dir / "inference_core.py", portable_core)

    # 3. Portable FastAPI server matching the frontend contract
    app_fastapi = '''"""Portable FastAPI Inference Adapter for TC-GraphFormer Demo."""

import sys
from pathlib import Path
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

BACKEND_DIR = Path(__file__).resolve().parent
DEMO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from inference_core import InferenceService

app = FastAPI(
    title="TC-GraphFormer Portable Inference Service",
    description="Local CPU scientific evaluation server for TC-GraphFormer (S24_Ep10).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = InferenceService(
    checkpoint_path=DEMO_ROOT / "model" / "model.safetensors",
    fixtures_dir=DEMO_ROOT / "fixtures",
    device="cpu",
    strict_sha=True,
)


class PredictRequest(BaseModel):
    sample_id: str = Field(..., description="Allowlisted observation sample ID")
    model_id: str = Field("S24_Ep10", description="Model identifier")


@app.get("/health")
def health():
    if service is None or not service.is_ready:
        return {"status": "initializing", "service": "tc-graphformer-portable", "ready": False}
    return {
        "status": "healthy",
        "service": "tc-graphformer-portable",
        "model_id": service.model_id,
        "version": service.model_version,
        "ready": service.is_ready,
        "device": str(service.device),
        "supported_samples_count": len(service.allowlisted_samples),
    }


@app.get("/readiness")
def readiness():
    if service is None or not service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is still initializing or checksum verification failed.",
        )
    return {"ready": True, "model_id": service.model_id, "checksum_verified": True}


@app.get("/models")
def get_models():
    return {
        "models": [
            {
                "model_id": service.model_id,
                "name": "TC-GraphFormer S24 (Seed 42 Epoch 10)",
                "sha256": service.checkpoint_sha256,
                "parameters": 2977797,
            }
        ]
    }


@app.get("/supported-samples")
def get_supported_samples():
    return {
        "count": len(service.allowlisted_samples),
        "samples": service.list_supported_samples(),
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if service is None or not service.is_ready:
        raise HTTPException(status_code=503, detail="Inference service not ready")
    if req.model_id != service.model_id:
        raise HTTPException(
            status_code=400,
            detail=f"Requested model '{req.model_id}' is not available. Available: '{service.model_id}'",
        )
    if ".." in req.sample_id or "/" in req.sample_id or "\\\\" in req.sample_id:
        raise HTTPException(status_code=400, detail="Invalid sample_id format.")
    try:
        return service.predict(req.sample_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run portable TC-GraphFormer FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
'''
    write_text(backend_dir / "app_fastapi.py", app_fastapi)

    # 4. Zero-dependency Python stdlib static HTTP server (works even in Replay-Only mode!)
    static_server = '''"""Zero-dependency static site server for TC-GraphFormer Portable Demo."""

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class CleanStaticHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".pdf": "application/pdf",
        ".woff2": "font/woff2",
    }

    def log_message(self, format, *args):
        # Quiet clean logging
        pass


def main():
    parser = argparse.ArgumentParser(description="Serve TC-GraphFormer static site.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--dir", default=None)
    args = parser.parse_args()

    site_dir = Path(args.dir) if args.dir else Path(__file__).resolve().parent.parent / "site"
    if not site_dir.exists():
        raise SystemExit(f"Static site directory not found: {site_dir}")

    handler = functools.partial(CleanStaticHandler, directory=str(site_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[SITE] Serving {site_dir} at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
'''
    write_text(backend_dir / "static_server.py", static_server)

    # 5. Standalone self-check script invoked by Setup-Demo.ps1
    self_check = '''"""Verifies CPU PyTorch, Safetensors SHA-256, and 25 fixtures."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
DEMO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from inference_core import InferenceService


def main() -> None:
    svc = InferenceService(
        checkpoint_path=DEMO_ROOT / "model" / "model.safetensors",
        fixtures_dir=DEMO_ROOT / "fixtures",
        device="cpu",
        strict_sha=True,
    )
    print(
        f"SELF-CHECK OK: model={svc.model_id}, "
        f"fixtures={len(svc.allowlisted_samples)}, "
        f"sha256={svc.checkpoint_sha256[:12]}"
    )


if __name__ == "__main__":
    main()
'''
    write_text(backend_dir / "self_check.py", self_check)


def build_model_and_fixtures(model_dir: Path, fixtures_dir: Path) -> None:
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    for filename in ["model.safetensors", "config.json", "metadata.json", "MODEL_CARD.md"]:
        src = INF_DIR / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing required model artifact: {src}")
        shutil.copy2(src, model_dir / filename)

    actual_sha = sha256_file(model_dir / "model.safetensors")
    if actual_sha != EXPECTED_SAFETENSORS_SHA256:
        raise RuntimeError(
            f"model.safetensors SHA-256 mismatch! Expected {EXPECTED_SAFETENSORS_SHA256}, got {actual_sha}"
        )

    if fixtures_dir.exists():
        shutil.rmtree(fixtures_dir)
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    manifest_src = INF_DIR / "fixtures" / "fixtures_manifest.json"
    manifest_data = json.loads(manifest_src.read_text(encoding="utf-8"))
    write_text(
        fixtures_dir / "fixtures_manifest.json",
        json.dumps(manifest_data, indent=2) + "\n",
    )

    for item in manifest_data.get("samples", []):
        fn = item["fixture_file"]
        src_npz = INF_DIR / "fixtures" / fn
        dst_npz = fixtures_dir / fn
        with np.load(src_npz) as data:
            # Strictly input-only tensors (strip any canonical_* reference keys)
            input_only = {k: data[k] for k in data.files if not k.startswith("canonical_")}
        np.savez_compressed(dst_npz, **input_only)


def build_site(site_dir: Path) -> None:
    if not WEB_OUT_DIR.exists():
        raise FileNotFoundError(
            f"Static website build not found at {WEB_OUT_DIR}. Run `npm run build` in web/ first."
        )
    if site_dir.exists():
        shutil.rmtree(site_dir)
    shutil.copytree(WEB_OUT_DIR, site_dir)


def write_portable_scripts_and_docs(out_dir: Path) -> None:
    # Minimal pinned CPU-only Python requirements
    requirements_cpu = """# TC-GraphFormer Portable Demo — Minimal CPU-Only Inference Dependencies
# Installed with --extra-index-url https://download.pytorch.org/whl/cpu
torch==2.5.1+cpu
safetensors==0.4.5
numpy==1.26.4
fastapi==0.115.6
uvicorn==0.34.0
pydantic==2.10.4
"""
    write_text(out_dir / "requirements-cpu.txt", requirements_cpu)

    # Setup-Demo.ps1 (100% relative to $PSScriptRoot)
    setup_ps1 = r"""<#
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
"""
    write_text(out_dir / "Setup-Demo.ps1", setup_ps1)

    # Start-Demo.ps1 (100% relative to $PSScriptRoot, supports Replay-Only fallback)
    start_ps1 = r"""<#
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
"""
    write_text(out_dir / "Start-Demo.ps1", start_ps1)

    # Stop-Demo.ps1
    stop_ps1 = r"""<#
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
"""
    write_text(out_dir / "Stop-Demo.ps1", stop_ps1)

    # Portable README.md
    readme_md = r"""# TC-GraphFormer — Portable Windows Demonstration

This self-contained folder runs the **TC-GraphFormer** historical tropical cyclone visualization workbench and optional local CPU PyTorch inference service on Windows without requiring the 100 GB TC-PRIMED archive, training checkpoints, or Node.js.

## What Is Included

- `site/` — Pre-built static Next.js application covering all 6 routes, **17 historical validation storms**, **1,815 archived forecast records**, and **88 calibrated physical sensor PNGs**.
- `model/` — Frozen primary validation checkpoint `S24_Ep10` in Safetensors format (`model.safetensors`, 11.73 MB, SHA-256 verified at startup) plus configuration and model card.
- `fixtures/` — **25 strictly input-only `.npz` tensor fixtures** spanning all 17 storms (no future ground-truth targets bundled).
- `backend/` — Standalone inference engine (`src/models/` + FastAPI server + zero-dependency Python static file server).
- `Setup-Demo.ps1`, `Start-Demo.ps1`, `Stop-Demo.ps1` — Path-independent PowerShell scripts resolving strictly relative to `$PSScriptRoot`.

## Prerequisites (Target Windows Laptop)

- **Windows 10 / 11** with PowerShell 5.1+
- **Python 3.9 – 3.12** on `PATH` (or via Windows `py` launcher)
- **Internet connection** for:
  1. Initial one-time `Setup-Demo.ps1` wheel download (CPU-only PyTorch + FastAPI, ~250 MB)
  2. External **OpenFreeMap** vector basemap tiles (`https://tiles.openfreemap.org/styles/dark`) rendered inside MapLibre GL

> **Offline / Replay-Only Note:** All 17 storm tracks, 1,815 archived forecasts, 88 calibrated sensor PNGs, research tables, and local PyTorch forward passes run **100% locally**. Without internet access, interactive map trajectories and markers still render, but background vector map tiles from OpenFreeMap will not load.

## Quickstart

Open PowerShell inside this folder:

```powershell
# Option A: Full Demo (Website + Live Local CPU PyTorch Compute on 25 fixtures)
powershell -ExecutionPolicy Bypass -File .\Setup-Demo.ps1
powershell -ExecutionPolicy Bypass -File .\Start-Demo.ps1

# Option B: Immediate Replay-Only Mode (zero pip installs required)
powershell -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -ReplayOnly
```

Open `http://127.0.0.1:3000/` in Microsoft Edge or Chrome (launched automatically unless `-NoBrowser` is passed).

To stop all local servers cleanly:

```powershell
powershell -ExecutionPolicy Bypass -File .\Stop-Demo.ps1
```

## Scientific Evaluation Notice

This demonstration is strictly a **retrospective historical research tool** evaluated on archived NOAA TC-PRIMED satellite overpasses. It is **not** an operational weather warning system. For active cyclones, consult NOAA NHC, JTWC, or JMA.
"""
    write_text(out_dir / "README.md", readme_md)


def verify_zero_hardcoded_paths(out_dir: Path) -> None:
    text_exts = {".ps1", ".py", ".md", ".txt", ".json"}
    violations = []
    for p in out_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in text_exts:
            continue
        if p.name == "manifest.json":
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(content):
                violations.append((str(p.relative_to(out_dir)), pat.pattern))
    if violations:
        raise RuntimeError(f"Hardcoded authoring-machine path found in portable bundle: {violations}")


def write_manifest(out_dir: Path) -> dict:
    files_meta = []
    total_bytes = 0
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel == "manifest.json" or rel.startswith(".venv/") or rel.startswith(".logs/"):
            continue
        size = p.stat().st_size
        total_bytes += size
        files_meta.append(
            {
                "path": rel,
                "size_bytes": size,
                "sha256": sha256_file(p),
            }
        )

    manifest = {
        "schema_version": "1.0.0",
        "package_name": "TC-GraphFormer Portable Windows Demonstration",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": "S24_Ep10",
        "model_safetensors_sha256": EXPECTED_SAFETENSORS_SHA256,
        "supported_storms": 17,
        "archived_forecasts": 1815,
        "compute_fixtures": 25,
        "total_files": len(files_meta),
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "excluded_artifacts": [
            "processed_dataset/ (100 GB TC-PRIMED archive)",
            "checkpoints/*.pt (training checkpoints)",
            "virtual environments (.venv / conda)",
            ".git repository metadata",
            "secrets / .env credentials",
        ],
        "hardcoded_host_paths_verified_zero": True,
        "files": files_meta,
    }
    write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    print("=" * 64)
    print("BUILDING TC-GRAPHFORMER PORTABLE WINDOWS DEMO")
    print("=" * 64)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Copying static production site (web/out -> portable-demo/site)...")
    build_site(OUT_DIR / "site")

    print("[2/5] Copying standalone inference backend (src/models + FastAPI + static server)...")
    build_backend(OUT_DIR / "backend")

    print("[3/5] Copying verified S24_Ep10 Safetensors model + 25 input-only fixtures...")
    build_model_and_fixtures(OUT_DIR / "model", OUT_DIR / "fixtures")

    print("[4/5] Writing PowerShell setup/start/stop scripts & README.md...")
    write_portable_scripts_and_docs(OUT_DIR)

    print("[5/5] Verifying zero hardcoded machine paths & generating manifest.json...")
    verify_zero_hardcoded_paths(OUT_DIR)
    manifest = write_manifest(OUT_DIR)

    print(
        f"\n[DONE] Portable demo built at portable-demo/ "
        f"({manifest['total_files']} files, {manifest['total_size_mb']} MB)."
    )


if __name__ == "__main__":
    main()
