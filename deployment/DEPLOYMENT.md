# TC-GraphFormer Deployment & Local Operation Guide

This document defines the exact local startup, Cloudflare Pages static hosting, Hugging Face Spaces inference serving, and Portable Windows Demo workflows for **TC-GraphFormer**.

> **Non-Operational Scientific Notice:** This platform is a retrospective research evaluation showcase built on archived NOAA TC-PRIMED satellite overpasses. It is **not** an operational weather warning service.

---

## 1. Canonical Serving Model Artifact & Provenance

Only **one** canonical copy of the serving weights is tracked in Git:

| Artifact | Path | Size | Full SHA-256 |
| :--- | :--- | :---: | :--- |
| Serving Weights (Tracked) | `services/inference/model.safetensors` | 11.73 MB | `c80323a760d521a85d325d37d487e86ac3308556f7128982601aaf52b5eadde7` |
| Source Training Checkpoint (Local / Untracked) | `checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt` | 34.41 MB | `352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836` |

- **Checkpoint Identity:** `S24_Ep10` (TC-GraphFormer Seed 42, Epoch 10, `2,977,797` unique trainable parameters).
- **Single-Model vs. Research Ensemble:** Interactive Forecast Studio replays and live CPU PyTorch runs serve the single `S24_Ep10` checkpoint for low-latency CPU inference (`p50 ~47 ms`). Headline paper tables report the frozen **3-Seed Ensemble** (Seed 42 Ep10 + Seed 43 Ep6 + Seed 44 Ep12).
- **Input-Only Serving Fixtures:** 25 validation fixtures covering all 17 VAL storms live in `deployment/huggingface/fixtures/` (strictly input-only tensors; zero `canonical_*` or ground-truth keys) and `services/inference/fixtures/` (includes `canonical_*` reference arrays strictly for offline numerical parity unit tests).

---

## 2. Local Development & Verification

### A. Static Website (Next.js 16)

```bash
cd web
npm ci
npm run build      # Generates static export in web/out/
npm run dev        # Or run local dev server at http://localhost:3000
```

The static website does **not** require the 100 GB NOAA TC-PRIMED archive. All 17 historical storms, 1,815 saved forecast JSONs, and 88 calibrated physical sensor PNGs are bundled under `web/public/data/v1/`.

### B. Real PyTorch Inference Backend (FastAPI, CPU)

```bash
pip install -r services/inference/requirements.txt
uvicorn services.inference.app_fastapi:app --host 127.0.0.1 --port 8000
```

Verify health and run a live forward pass:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sample_id": "SMP_AL122008_AMSRE_AQUA_20080930165433", "model_id": "S24_Ep10"}'
```

### C. Docker Inference Container (CPU)

```bash
docker build -f services/inference/Dockerfile -t tc-graphformer-inference:latest .
docker run -p 8000:8000 tc-graphformer-inference:latest
```

---

## 3. Cloudflare Pages Build Configuration (Future Static Deployment)

Connect this GitHub repository to **Cloudflare Pages** with the following exact settings:

| Setting | Value |
| :--- | :--- |
| **Framework preset** | `Next.js (Static HTML Export)` (or `None`) |
| **Root directory** | `web` |
| **Build command** | `npm ci && npm run build` |
| **Build output directory** | `out` |
| **Node.js version** | `22` (`NODE_VERSION=22`; minimum `>=20.9.0`) |
| **Static-only env var** | `NEXT_PUBLIC_INFERENCE_MODE=disabled` *(or `gradio` once HF Space is live)* |
| **HF Space env var (optional)** | `NEXT_PUBLIC_HF_SPACE=<hf-username>/tc-graphformer-inference` |
| **HF API name (optional)** | `NEXT_PUBLIC_HF_API_NAME=/predict_sample` |
| **Timeout (optional)** | `NEXT_PUBLIC_INFERENCE_TIMEOUT_MS=60000` |

- `web/next.config.mjs` already sets `output: "export"`, `trailingSlash: true`, and `images: { unoptimized: true }`.
- Every individual asset in `web/out/` is `< 1.8 MB` (well below Cloudflare Pages' 25 MB per-file limit).
- **Zero secrets** are required in Cloudflare Pages environment variables.

---

## 4. Hugging Face Space Deployment Package (Future Compute Deployment)

The self-contained Gradio Space source lives in `deployment/huggingface/` (`app.py`, `inference_core.py`, `src/models/`, `fixtures/`, `config.json`, `metadata.json`, `MODEL_CARD.md`, `requirements.txt`, `README.md`).

Because only one canonical copy of `model.safetensors` is tracked in Git (`services/inference/model.safetensors`), run the packager once before uploading `deployment/huggingface/` to a Hugging Face Space:

```bash
python scripts/prepare_huggingface_deployment.py
```

This stages the verified `model.safetensors` (`11.73 MB`, strict SHA-256 verified at startup) and 25 strictly input-only `.npz` fixtures into `deployment/huggingface/`. Upload that folder to a public Gradio SDK Space (CPU Basic Free Tier or ZeroGPU) and expose the Space ID via `NEXT_PUBLIC_HF_SPACE`.

---

## 5. Portable Windows Demonstration Bundle

To assemble a standalone `portable-demo/` folder that runs on another Windows laptop without Node.js, Git, or the 100 GB archive:

```powershell
cd web; npm ci; npm run build; cd ..
python scripts/build_portable_demo.py
```

Copy the resulting `portable-demo/` folder to the target Windows machine and run:

```powershell
# Optional one-time CPU PyTorch environment setup (or skip for Replay-Only Mode)
powershell -ExecutionPolicy Bypass -File .\Setup-Demo.ps1

# Launch local site (port 3000) + local PyTorch API (port 8000, or Replay-Only fallback)
powershell -ExecutionPolicy Bypass -File .\Start-Demo.ps1

# Stop all local servers cleanly
powershell -ExecutionPolicy Bypass -File .\Stop-Demo.ps1
```

See `portable-demo/README.md` for full details and the OpenFreeMap basemap internet notice.

