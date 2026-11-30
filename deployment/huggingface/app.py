# TC-GraphFormer Hugging Face Space Application (Standalone)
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
        f"### Forecast Results for {res['storm_id']}\n"
        f"**Sample**: `{res['sample_id']}`\n\n"
        f"| Diagnostic Variable | Estimated Value |\n"
        f"|---|---|\n"
        f"| **Current Intensity (Vmax)** | **{res['current_estimates']['wind_kt']} kt** |\n"
        f"| **Minimum Central Pressure (Pmin)** | **{res['current_estimates']['pressure_hpa']} hPa** |\n"
        f"| **Developmental Stage** | **{res['current_estimates']['stage_name']}** ({res['current_estimates']['stage_label']}) |\n"
        f"| **24h Rapid Intensification Score** | **{res['forecast']['ri_probability_next_24h']*100:.1f}%** *(uncalibrated)* |\n"
        f"| **Inference Latency** | {res['model_metadata']['execution_time_ms']} ms ({res['model_metadata']['device']}) |\n"
    )
    return summary, res

if has_spaces and spaces:
    predict_fn = spaces.GPU(_ui_predict)
else:
    predict_fn = _ui_predict

def predict_sample(sample_id: str, model_id: str = "S24_Ep10") -> dict:
    """Programmatic endpoint for @gradio/client."""
    if model_id != "S24_Ep10":
        return {"error": f"Invalid model_id '{model_id}'."}
    return engine.predict(sample_id)

with gr.Blocks(title="TC-GraphFormer Live Cyclone Forecast Studio") as demo:
    gr.Markdown(
        "# 🌀 TC-GraphFormer Live Cyclone Forecast Studio\n"
        "### Official Multi-Modal Deep Learning Model Verification Space\n"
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
    gr.Markdown("--- \n*Scientific Disclaimer: Academic demonstration only. Not for operational decision-making.*")

if __name__ == "__main__":
    demo.launch()
