---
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
1. **Intensity Estimation**: Current maximum sustained surface wind ($V_{\max}$) in knots.
2. **Pressure Estimation**: Instantaneous minimum central pressure ($P_{\min}$) in hPa.
3. **Developmental Stage**: WMO tropical cyclone classification (TD, TS, Cat 1-2, Cat 3-4, Cat 5).
4. **Multi-Horizon Intensity Trajectory**: 6, 12, 18, and 24-hour intensity changes ($\Delta V$).
5. **Rapid Intensification (RI)**: Diagnostic 24-hour probability score for $\Delta V_{24} \ge 30$ kt (*uncalibrated model output; not an operational probability*).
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
