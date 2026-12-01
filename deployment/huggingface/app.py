"""TC-GraphFormer Hugging Face Space Application (Gradio UI + @gradio/client API)."""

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
        f"### Computed Forecast — {res['storm_id']}\n"
        f"**Sample:** `{res['sample_id']}` | **Checkpoint:** `{res['model_metadata']['model_id']}` "
        f"(SHA-256 `{res['model_metadata']['checkpoint_sha256'][:12]}...`)\n\n"
        f"| Diagnostic Variable | Computed Output |\n"
        f"|---|---|\n"
        f"| **Current Wind Estimate (Vmax)** | **{res['current_estimates']['wind_kt']} kt** |\n"
        f"| **Current Pressure Diagnosis (Pmin)** | **{res['current_estimates']['pressure_hpa']} hPa** |\n"
        f"| **WMO Developmental Stage** | **{res['current_estimates']['stage_name']}** ({res['current_estimates']['stage_label']}) |\n"
        f"| **24h Rapid Intensification Score** | **{res['forecast']['ri_probability_next_24h'] * 100:.1f}%** *(uncalibrated model output)* |\n"
        f"| **Forward Pass Time** | {res['model_metadata']['execution_time_ms']} ms (`{res['model_metadata']['device']}`) |\n"
    )
    return summary, res


def api_predict_sample(sample_id: str, model_id: str = "S24_Ep10") -> Dict[str, Any]:
    """Programmatic API endpoint for @gradio/client (/predict_sample)."""
    return _compute_sample(sample_id, model_id)


with gr.Blocks(title="TC-GraphFormer Research Forecast Inference") as demo:
    gr.Markdown(
        "# 🌀 TC-GraphFormer Research Forecast Inference\n"
        "### Retrospective Multi-Modal Neural Network Verification (`S24_Ep10`, 2,977,797 params)\n"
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
        "---\n"
        "**Non-Operational Scientific Notice:** Retrospective academic research demonstration only. "
        "Not an operational weather warning system. FINAL_TEST was evaluated once after model selection was frozen; "
        "no additional FINAL_TEST evaluation was performed during website development."
    )

if __name__ == "__main__":
    demo.queue(max_size=16).launch(server_name="0.0.0.0", server_port=7860)
