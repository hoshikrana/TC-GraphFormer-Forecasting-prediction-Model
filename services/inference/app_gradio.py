"""
Gradio Space Application & API Wrapper for TC-GraphFormer (Phase 3).
Compatible with Hugging Face ZeroGPU and CPU Spaces.
Exposes interactive web UI and programmatic predict_sample API.
"""

import os
import sys
import json
from pathlib import Path

# Optional Hugging Face Spaces GPU decorator
try:
    import spaces
    has_spaces = True
except ImportError:
    has_spaces = False
    spaces = None

import gradio as gr
from services.inference.core import InferenceService

# Initialize shared core service
service = InferenceService()

samples_catalog = service.list_supported_samples()
sample_choices = [
    f"{s['sample_id']} ({s['storm_id']}, T={s['history_length']}, Radar={s['has_radar']})"
    for s in samples_catalog
]
sample_id_map = {
    f"{s['sample_id']} ({s['storm_id']}, T={s['history_length']}, Radar={s['has_radar']})": s["sample_id"]
    for s in samples_catalog
}


def _run_prediction(selected_label: str):
    if not selected_label:
        return "Please select a sample ID.", {}
    sample_id = sample_id_map.get(selected_label, selected_label.split(" ")[0])
    try:
        res = service.predict(sample_id)
        summary = (
            f"**Storm**: {res['storm_id']} | **Sample**: {res['sample_id']}\n\n"
            f"- **Estimated Vmax**: {res['current_estimates']['wind_kt']} kt\n"
            f"- **Estimated Pmin**: {res['current_estimates']['pressure_hpa']} hPa\n"
            f"- **Development Stage**: {res['current_estimates']['stage_name']} ({res['current_estimates']['stage_label']})\n"
            f"- **24h Rapid Intensification (RI) Score**: {res['forecast']['ri_probability_next_24h'] * 100:.1f}%\n"
            f"- **Execution Time**: {res['model_metadata']['execution_time_ms']} ms ({res['model_metadata']['device']})\n"
        )
        return summary, res
    except Exception as e:
        return f"Error: {str(e)}", {}


# If spaces is available, decorate for ZeroGPU
if has_spaces and spaces:
    predict_fn = spaces.GPU(_run_prediction)
else:
    predict_fn = _run_prediction


# Programmatic API endpoint for @gradio/client
def predict_sample(sample_id: str, model_id: str = "S24_Ep10") -> dict:
    if model_id != "S24_Ep10":
        return {"error": f"Invalid model_id '{model_id}'. Only 'S24_Ep10' supported."}
    return service.predict(sample_id)


with gr.Blocks(title="TC-GraphFormer Inference Studio") as demo:
    gr.Markdown(
        """
        # TC-GraphFormer: Multi-Modal Cyclone Forecasting
        ### Official Research Demonstration & Live Model Inference
        
        Select an observation fix from the 100 GB TC-PRIMED validation archive to run live inference through the primary PyTorch neural network (S24 Seed 42 Epoch 10, 2.98M parameters).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            dropdown = gr.Dropdown(
                choices=sample_choices,
                value=sample_choices[0] if sample_choices else None,
                label="Select Verified Validation Observation Fix",
            )
            btn = gr.Button("Run Neural Inference", variant="primary")

        with gr.Column(scale=2):
            output_md = gr.Markdown(label="Meteorological Diagnostics")
            output_json = gr.JSON(label="Full Model Prediction Payload")

    btn.click(
        fn=predict_fn,
        inputs=[dropdown],
        outputs=[output_md, output_json],
    )

    gr.Markdown(
        """
        ---
        **Notice**: Retrospective scientific evaluation only. Not an active operational weather advisory system.
        """
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

