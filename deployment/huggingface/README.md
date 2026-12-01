---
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
