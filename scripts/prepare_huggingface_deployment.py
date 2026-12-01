#!/usr/bin/env python3
"""
TC-GraphFormer Hugging Face Space Packager & Local Verifier (Phase 3E / 4F).
Creates a clean, minimal, self-contained deployment bundle ready for
Hugging Face Spaces (CPU Free Tier or ZeroGPU).
- Isolates inference architecture (src/models only; zero training scripts).
- Strips any canonical reference predictions from public Space fixtures (input-only).
- Pins cryptographic SHA-256 verification on model.safetensors.
- Exposes both Gradio UI and official @gradio/client endpoint (/predict_sample).
"""

import os
import sys
import shutil
import json
from pathlib import Path
import numpy as np

ROOT_DIR = Path(os.getcwd()).resolve()
DEPLOY_DIR = ROOT_DIR / "deployment" / "huggingface"
SRC_MODELS_DIR = ROOT_DIR / "src" / "models"
INF_DIR = ROOT_DIR / "services" / "inference"


def prepare_deployment():
    print("=" * 65)
    print("PREPARING HUGGING FACE SPACE DEPLOYMENT PACKAGE")
    print("=" * 65)

    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy ONLY src/models/ (no training, evaluation, or infrastructure scripts)
    target_src = DEPLOY_DIR / "src"
    if target_src.exists():
        shutil.rmtree(target_src)
    (target_src / "models").parent.mkdir(parents=True, exist_ok=True)
    (target_src / "__init__.py").write_text("# TC-GraphFormer Inference Package\n", encoding="utf-8")
    shutil.copytree(
        SRC_MODELS_DIR,
        target_src / "models",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "baselines.py"),
    )

    # Minimal pure-math geodetic module (no NetCDF or training imports)
    (target_src / "data").mkdir(parents=True, exist_ok=True)
    (target_src / "data" / "__init__.py").write_text("", encoding="utf-8")
    (target_src / "data" / "dataset.py").write_text(
        '"""Minimal geodetic utility for TC-GraphFormer inference serving."""\n'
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
        encoding="utf-8",
    )
    print("  ✓ Copied minimal inference-only src/models + geodetic utility")

    # 2. Copy ONLY the 25 manifest-listed fixtures, stripping canonical_* reference keys
    target_fixtures = DEPLOY_DIR / "fixtures"
    if target_fixtures.exists():
        shutil.rmtree(target_fixtures)
    target_fixtures.mkdir(parents=True, exist_ok=True)

    manifest_src = INF_DIR / "fixtures" / "fixtures_manifest.json"
    manifest_data = json.loads(manifest_src.read_text(encoding="utf-8"))
    (target_fixtures / "fixtures_manifest.json").write_text(
        json.dumps(manifest_data, indent=2), encoding="utf-8"
    )

    exported_count = 0
    for item in manifest_data.get("samples", []):
        fn = item["fixture_file"]
        src_npz = INF_DIR / "fixtures" / fn
        dst_npz = target_fixtures / fn
        with np.load(src_npz) as data:
            # Keep strictly input-only tensors and sample identifiers (no reference outputs or ground truth)
            input_only = {
                k: data[k] for k in data.files if not k.startswith("canonical_")
            }
        np.savez_compressed(dst_npz, **input_only)
        exported_count += 1
    print(f"  ✓ Exported {exported_count} strictly input-only validation fixtures")

    # 3. Copy model safetensors, config, metadata, MODEL_CARD
    for filename in ["model.safetensors", "config.json", "metadata.json", "MODEL_CARD.md"]:
        src_file = INF_DIR / filename
        if not src_file.exists():
            raise FileNotFoundError(f"Missing required artifact: {src_file}")
        shutil.copy2(src_file, DEPLOY_DIR / filename)
        print(f"  ✓ Copied {filename} ({src_file.stat().st_size / 1024:.1f} KB)")

    # 4. Write deployment requirements.txt (avoid overly strict version pins)
    reqs_content = """# TC-GraphFormer Hugging Face Space Requirements
torch>=2.1.0
safetensors>=0.4.0
numpy>=1.24.0
gradio>=4.40.0
"""
    (DEPLOY_DIR / "requirements.txt").write_text(reqs_content, encoding="utf-8")
    print("  ✓ Written deployment/huggingface/requirements.txt")

    # 5. Write deployment README.md with HF Space YAML Frontmatter
    readme_content = """---
title: TC-GraphFormer Research Forecast Inference
emoji: 🌀
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: cc-by-4.0
---

# TC-GraphFormer: Multi-Modal Retrospective Cyclone Forecasting

This Hugging Face Space serves the verified primary validation checkpoint (`S24_Ep10`, Seed 42 Epoch 10; **2,977,797** unique trainable parameters) for **TC-GraphFormer** using Safetensors weights (`model.safetensors`, 11.73 MB).

It provides both an interactive Gradio interface and a programmatic `@gradio/client` endpoint (`/predict_sample`) for running real PyTorch forward passes on **25 prepared input-only validation fixtures** spanning all 17 TC-PRIMED validation storms.

## Scientific Evaluation Protocol
- **Model Weights:** `S24_Ep10` (`best_checkpoint.pt` SHA-256 `352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836`; `model.safetensors` SHA-256 `c80323a760d521a85d325d37d487e86ac3308556f7128982601aaf52b5eadde7`).
- **Held-Out Benchmark Integrity:** `FINAL_TEST` was evaluated once after model selection was frozen. No additional `FINAL_TEST` evaluation was performed during website development.
- **Input-Only Fixtures:** No future observed best-track targets or ground-truth evaluation metrics are bundled in or exposed by the prediction endpoint.

## Programmatic API Usage (`@gradio/client`)

```python
from gradio_client import Client

client = Client("<your-hf-username>/<your-space-name>")
result = client.predict(
    sample_id="SMP_AL122008_AMSRE_AQUA_20080930165433",
    model_id="S24_Ep10",
    api_name="/predict_sample",
)
print(result)
```

## Non-Operational Scientific Notice
This service is strictly a retrospective research demonstration evaluated on archived satellite overpasses. It is **not** an operational weather warning service. Consult official meteorological centers (NOAA NHC, CPHC, JTWC, JMA, IMD) for active storm advisories.
"""
    (DEPLOY_DIR / "README.md").write_text(readme_content, encoding="utf-8")
    print("  ✓ Written deployment/huggingface/README.md")

    # 6. Create adapted inference_core.py with strict Safetensors SHA-256 verification
    core_src = (INF_DIR / "core.py").read_text(encoding="utf-8")
    adapted_core = (
        core_src.replace(
            'DEFAULT_CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "tcprimed_100gb_exp_s24" / "best_checkpoint.pt"',
            'DEFAULT_CHECKPOINT_PATH = REPO_ROOT / "model.safetensors"',
        )
        .replace(
            'FIXTURES_DIR = REPO_ROOT / "services" / "inference" / "fixtures"',
            'FIXTURES_DIR = REPO_ROOT / "fixtures"',
        )
        .replace(
            "REPO_ROOT = Path(__file__).resolve().parents[2]",
            "REPO_ROOT = Path(__file__).resolve().parent",
        )
    )
    (DEPLOY_DIR / "inference_core.py").write_text(adapted_core, encoding="utf-8")
    print("  ✓ Created deployment/huggingface/inference_core.py (strict SHA-256 enabled)")

    # 7. Create standalone app.py with ZeroGPU compatibility, concurrency limits, and /predict_sample API
    app_py_content = '''"""TC-GraphFormer Hugging Face Space Application (Gradio UI + @gradio/client API)."""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import torch
import gradio as gr
from inference_core import InferenceService

try:
    import spaces
    HAS_ZEROGPU = bool(os.environ.get("SPACES_ZERO_GPU"))
except ImportError:
    spaces = None
    HAS_ZEROGPU = False

# Initialize on CPU at startup (required for ZeroGPU; fast on CPU Free Tier too)
engine = InferenceService(
    checkpoint_path=BASE_DIR / "model.safetensors",
    fixtures_dir=BASE_DIR / "fixtures",
    device="cpu",
    strict_sha=True,
)

sample_list = engine.list_supported_samples()
sample_choices = [
    f"{s['sample_id']} ({s['storm_id']}, T={s['history_length']}, Radar={s['has_radar']})"
    for s in sample_list
]
sample_id_map = {
    f"{s['sample_id']} ({s['storm_id']}, T={s['history_length']}, Radar={s['has_radar']})": s["sample_id"]
    for s in sample_list
}


def _run_forward_pass(sample_id: str, model_id: str = "S24_Ep10") -> Dict[str, Any]:
    if model_id != "S24_Ep10":
        raise gr.Error(f"Unsupported model_id '{model_id}'. Only 'S24_Ep10' is served.")
    if not sample_id or len(sample_id) > 128:
        raise gr.Error("Invalid sample_id format.")
    if HAS_ZEROGPU and torch.cuda.is_available():
        engine.device = torch.device("cuda")
        engine.model.to(engine.device)
    try:
        return engine.predict(sample_id.strip())
    except KeyError:
        raise gr.Error(
            f"Sample '{sample_id}' is not in the 25 supported validation compute fixtures."
        )
    except ValueError as exc:
        raise gr.Error(str(exc))


if HAS_ZEROGPU and spaces is not None:
    _compute_sample = spaces.GPU(duration=30)(_run_forward_pass)
else:
    _compute_sample = _run_forward_pass


def _ui_predict(selection: str) -> Tuple[str, Dict[str, Any]]:
    if not selection:
        return "Select a verified validation overpass fixture.", {}
    sid = sample_id_map.get(selection, selection.split(" ")[0])
    res = _compute_sample(sid, "S24_Ep10")
    summary = (
        f"### Computed Forecast — {res['storm_id']}\\n"
        f"**Sample:** `{res['sample_id']}` | **Checkpoint:** `{res['model_metadata']['model_id']}` "
        f"(SHA-256 `{res['model_metadata']['checkpoint_sha256'][:12]}...`)\\n\\n"
        f"| Diagnostic Variable | Computed Output |\\n"
        f"|---|---|\\n"
        f"| **Current Wind Estimate (Vmax)** | **{res['current_estimates']['wind_kt']} kt** |\\n"
        f"| **Current Pressure Diagnosis (Pmin)** | **{res['current_estimates']['pressure_hpa']} hPa** |\\n"
        f"| **WMO Developmental Stage** | **{res['current_estimates']['stage_name']}** ({res['current_estimates']['stage_label']}) |\\n"
        f"| **24h Rapid Intensification Score** | **{res['forecast']['ri_probability_next_24h'] * 100:.1f}%** *(uncalibrated model output)* |\\n"
        f"| **Forward Pass Time** | {res['model_metadata']['execution_time_ms']} ms (`{res['model_metadata']['device']}`) |\\n"
    )
    return summary, res


def api_predict_sample(sample_id: str, model_id: str = "S24_Ep10") -> Dict[str, Any]:
    """Programmatic API endpoint for @gradio/client (/predict_sample)."""
    return _compute_sample(sample_id, model_id)


with gr.Blocks(title="TC-GraphFormer Research Forecast Inference") as demo:
    gr.Markdown(
        "# 🌀 TC-GraphFormer Research Forecast Inference\\n"
        "### Retrospective Multi-Modal Neural Network Verification (`S24_Ep10`, 2,977,797 params)\\n"
        "Run real PyTorch forward passes on 25 prepared input-only validation fixtures from the 100 GB TC-PRIMED archive."
    )
    with gr.Row():
        with gr.Column(scale=1):
            dropdown = gr.Dropdown(
                choices=sample_choices,
                value=sample_choices[0] if sample_choices else None,
                label="Verified TC-PRIMED Validation Fixture (25 supported)",
            )
            btn = gr.Button("Compute Forecast (PyTorch Forward Pass)", variant="primary")
        with gr.Column(scale=2):
            out_md = gr.Markdown()
            out_json = gr.JSON(label="Structured Prediction Response")

    btn.click(
        fn=_ui_predict,
        inputs=[dropdown],
        outputs=[out_md, out_json],
        concurrency_limit=2,
        api_name="ui_predict",
    )

    # Hidden programmatic interface exposing clean /predict_sample endpoint for @gradio/client
    with gr.Accordion("Programmatic API (/predict_sample)", open=False):
        api_sid = gr.Textbox(
            label="sample_id",
            value=sample_list[0]["sample_id"] if sample_list else "",
        )
        api_mid = gr.Textbox(label="model_id", value="S24_Ep10")
        api_btn = gr.Button("Invoke /predict_sample")
        api_out = gr.JSON(label="API Response")
        api_btn.click(
            fn=api_predict_sample,
            inputs=[api_sid, api_mid],
            outputs=[api_out],
            concurrency_limit=2,
            api_name="predict_sample",
        )

    gr.Markdown(
        "---\\n"
        "**Non-Operational Scientific Notice:** Retrospective academic research demonstration only. "
        "Not an operational weather warning system. FINAL_TEST was evaluated once after model selection was frozen; "
        "no additional FINAL_TEST evaluation was performed during website development."
    )

if __name__ == "__main__":
    demo.queue(max_size=16).launch(server_name="0.0.0.0", server_port=7860)
'''
    (DEPLOY_DIR / "app.py").write_text(app_py_content, encoding="utf-8")
    print("  ✓ Written deployment/huggingface/app.py")

    # 8. Verify deployment package end-to-end
    print("\nVerifying standalone deployment package execution...")
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    from deployment.huggingface.inference_core import InferenceService as HFService

    hf_service = HFService(
        checkpoint_path=DEPLOY_DIR / "model.safetensors",
        fixtures_dir=DEPLOY_DIR / "fixtures",
        strict_sha=True,
    )
    test_sample = "SMP_AL122008_AMSRE_AQUA_20080930165433"
    res = hf_service.predict(test_sample)
    assert res["current_estimates"]["wind_kt"] > 0, "Prediction failed!"
    assert len(hf_service.list_supported_samples()) == 25, "Expected 25 supported samples!"
    print(f"  ✓ Strict SHA-256 verified: {hf_service.checkpoint_sha256[:16]}...")
    print(f"  ✓ Sample {test_sample}: Vmax={res['current_estimates']['wind_kt']} kt, Pmin={res['current_estimates']['pressure_hpa']} hPa ({res['model_metadata']['execution_time_ms']} ms)")
    print("Hugging Face Space package is clean, isolated, and verified!\n")


if __name__ == "__main__":
    prepare_deployment()
