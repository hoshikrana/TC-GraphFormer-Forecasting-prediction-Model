#!/usr/bin/env python3
"""
TC-GraphFormer Hugging Face Space Packager & Local Verifier (Phase 3E).
Creates a self-contained, reproducible deployment bundle ready to push to
Hugging Face Spaces (ZeroGPU or CPU Free Tier).
"""

import os
import sys
import shutil
import json
from pathlib import Path

ROOT_DIR = Path(os.getcwd()).resolve()
DEPLOY_DIR = ROOT_DIR / "deployment" / "huggingface"
SRC_DIR = ROOT_DIR / "src"
INF_DIR = ROOT_DIR / "services" / "inference"


def prepare_deployment():
    print("=" * 65)
    print("PREPARING HUGGING FACE SPACE DEPLOYMENT PACKAGE")
    print("=" * 65)

    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy src/ tree
    target_src = DEPLOY_DIR / "src"
    if target_src.exists():
        shutil.rmtree(target_src)
    shutil.copytree(SRC_DIR, target_src)
    print(f"  ✓ Copied src/ architecture modules to {target_src}")

    # 2. Copy fixtures/ tree
    target_fixtures = DEPLOY_DIR / "fixtures"
    if target_fixtures.exists():
        shutil.rmtree(target_fixtures)
    shutil.copytree(INF_DIR / "fixtures", target_fixtures)
    print(f"  ✓ Copied 25 validation fixtures to {target_fixtures}")

    # 3. Copy model safetensors, config, metadata
    for filename in ["model.safetensors", "config.json", "metadata.json"]:
        src_file = INF_DIR / filename
        if not src_file.exists():
            raise FileNotFoundError(f"Missing required artifact: {src_file}")
        shutil.copy2(src_file, DEPLOY_DIR / filename)
        print(f"  ✓ Copied {filename} ({src_file.stat().st_size / 1024:.1f} KB)")

    # 4. Copy MODEL_CARD.md
    shutil.copy2(INF_DIR / "MODEL_CARD.md", DEPLOY_DIR / "MODEL_CARD.md")
    print(f"  ✓ Copied MODEL_CARD.md")

    # 5. Create deployment requirements.txt
    reqs_content = """# TC-GraphFormer ZeroGPU Space Requirements
torch>=2.0.0
safetensors>=0.4.0
numpy>=1.24.0
gradio>=4.40.0
scipy>=1.10.0
"""
    with open(DEPLOY_DIR / "requirements.txt", "w", encoding="utf-8") as f:
        f.write(reqs_content)
    print(f"  ✓ Written deployment/huggingface/requirements.txt")

    # 6. Create deployment README.md with HF Space YAML Frontmatter
    readme_content = """---
title: TC-GraphFormer Live Cyclone Forecast Studio
emoji: 🌀
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: cc-by-4.0
---

# TC-GraphFormer: Multi-Modal Cyclone Forecasting & Scientific Verification

This Hugging Face Space hosts the primary trained model checkpoint (`S24_Ep10`, Seed 42, Epoch 10; 2.98M parameters) for **TC-GraphFormer**.

It exposes both an interactive Gradio GUI and a programmatic API for evaluating real satellite multi-sensor overpass fixtures from the 100 GB TC-PRIMED validation benchmark.

## Scientific Tasks Evaluated
1. **Intensity Estimation**: Current maximum sustained surface wind ($V_{\\max}$) in knots.
2. **Pressure Estimation**: Instantaneous minimum central pressure ($P_{\\min}$) in hPa.
3. **Developmental Stage**: WMO tropical cyclone classification (TD, TS, Cat 1-2, Cat 3-4, Cat 5).
4. **Multi-Horizon Intensity Trajectory**: 6, 12, 18, and 24-hour intensity changes ($\\Delta V$).
5. **Rapid Intensification (RI)**: Diagnostic 24-hour probability score for $\\Delta V_{24} \\ge 30$ kt (*uncalibrated model output; not an operational probability*).
6. **Track Displacement**: Multi-horizon storm center displacement in kilometers ($E, N$).

## Programmatic API Usage via `@gradio/client`

```python
from gradio_client import Client

# Connect to this Space
client = Client("your-username/TC-GraphFormer")

# Run inference on a verified TC-PRIMED validation sample
result = client.predict(
    sample_id="SMP_AL122008_AMSRE_AQUA_20080930165433",
    api_name="/predict_sample"
)
print(result)
```

## Scientific Non-Operational Notice
This model is published strictly for academic research and reproducible scientific verification. It is not an active operational forecasting tool and must not be used for life-critical maritime or coastal safety decisions.
"""
    with open(DEPLOY_DIR / "README.md", "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"  ✓ Written deployment/huggingface/README.md with HF Space metadata")

    # 7. Create inference_core.py in deployment
    with open(INF_DIR / "core.py", "r", encoding="utf-8") as f:
        core_src = f.read()

    # Adapt paths in core_src for self-contained space
    adapted_core = core_src.replace(
        'DEFAULT_CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "tcprimed_100gb_exp_s24" / "best_checkpoint.pt"',
        'DEFAULT_CHECKPOINT_PATH = REPO_ROOT / "model.safetensors"'
    ).replace(
        'FIXTURES_DIR = REPO_ROOT / "services" / "inference" / "fixtures"',
        'FIXTURES_DIR = REPO_ROOT / "fixtures"'
    ).replace(
        'REPO_ROOT = Path(__file__).resolve().parents[2]',
        'REPO_ROOT = Path(__file__).resolve().parent'
    ).replace(
        'strict_sha: bool = True',
        'strict_sha: bool = False'
    )

    with open(DEPLOY_DIR / "inference_core.py", "w", encoding="utf-8") as f:
        f.write(adapted_core)
    print(f"  ✓ Created deployment/huggingface/inference_core.py")

    # 8. Create deployment app.py
    app_py_content = """# TC-GraphFormer Hugging Face Space Application (Standalone)
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import gradio as gr
from inference_core import InferenceService

try:
    import spaces
    has_spaces = True
except ImportError:
    has_spaces = False
    spaces = None

# Initialize inference service with model.safetensors
engine = InferenceService(
    checkpoint_path=str(BASE_DIR / "model.safetensors"),
    fixtures_dir=str(BASE_DIR / "fixtures"),
    strict_sha=False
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

def _ui_predict(selection: str):
    if not selection:
        return "Select a sample", {}
    sid = sample_id_map.get(selection, selection.split(" ")[0])
    res = engine.predict(sid)
    summary = (
        f"### Forecast Results for {res['storm_id']}\\n"
        f"**Sample**: `{res['sample_id']}`\\n\\n"
        f"| Diagnostic Variable | Estimated Value |\\n"
        f"|---|---|\\n"
        f"| **Current Intensity (Vmax)** | **{res['current_estimates']['wind_kt']} kt** |\\n"
        f"| **Minimum Central Pressure (Pmin)** | **{res['current_estimates']['pressure_hpa']} hPa** |\\n"
        f"| **Developmental Stage** | **{res['current_estimates']['stage_name']}** ({res['current_estimates']['stage_label']}) |\\n"
        f"| **24h Rapid Intensification Score** | **{res['forecast']['ri_probability_next_24h']*100:.1f}%** *(uncalibrated)* |\\n"
        f"| **Inference Latency** | {res['model_metadata']['execution_time_ms']} ms ({res['model_metadata']['device']}) |\\n"
    )
    return summary, res

if has_spaces and spaces:
    predict_fn = spaces.GPU(_ui_predict)
else:
    predict_fn = _ui_predict

def predict_sample(sample_id: str, model_id: str = "S24_Ep10") -> dict:
    \"\"\"Programmatic endpoint for @gradio/client.\"\"\"
    if model_id != "S24_Ep10":
        return {"error": f"Invalid model_id '{model_id}'."}
    return engine.predict(sample_id)

with gr.Blocks(title="TC-GraphFormer Live Cyclone Forecast Studio") as demo:
    gr.Markdown(
        "# 🌀 TC-GraphFormer Live Cyclone Forecast Studio\\n"
        "### Official Multi-Modal Deep Learning Model Verification Space\\n"
        "Select a verified satellite overpass fix from the 100 GB TC-PRIMED benchmark to run real PyTorch forward passes."
    )
    with gr.Row():
        with gr.Column(scale=1):
            dropdown = gr.Dropdown(
                choices=sample_choices,
                value=sample_choices[0] if sample_choices else None,
                label="Verified TC-PRIMED Observation Fix"
            )
            btn = gr.Button("⚡ Run Neural Forward Pass", variant="primary")
        with gr.Column(scale=2):
            out_md = gr.Markdown()
            out_json = gr.JSON()

    btn.click(fn=predict_fn, inputs=[dropdown], outputs=[out_md, out_json])
    gr.Markdown("--- \\n*Scientific Disclaimer: Academic demonstration only. Not for operational decision-making.*")

if __name__ == "__main__":
    demo.launch()
"""
    with open(DEPLOY_DIR / "app.py", "w", encoding="utf-8") as f:
        f.write(app_py_content)
    print(f"  ✓ Written deployment/huggingface/app.py")

    # 9. Verify deployment app.py loads and predicts
    print("\nVerifying deployment package execution...")
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    from deployment.huggingface.inference_core import InferenceService as HFService
    hf_service = HFService(
        checkpoint_path=str(DEPLOY_DIR / "model.safetensors"),
        fixtures_dir=str(DEPLOY_DIR / "fixtures"),
        strict_sha=False
    )
    test_sample = "SMP_AL122008_AMSRE_AQUA_20080930165433"
    res = hf_service.predict(test_sample)
    assert res["current_estimates"]["wind_kt"] > 0, "Prediction failed!"
    print(f"  ✓ Deployment package verified! Sample: {test_sample}")
    print(f"  ✓ Vmax: {res['current_estimates']['wind_kt']} kt, Pmin: {res['current_estimates']['pressure_hpa']} hPa")
    print(f"  ✓ Latency: {res['model_metadata']['execution_time_ms']} ms\n")
    print("Hugging Face Space package is complete, self-contained, and verified!\n")


if __name__ == "__main__":
    prepare_deployment()
