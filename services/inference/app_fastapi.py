"""
FastAPI Serving Adapter for TC-GraphFormer (Phase 3).
Provides health, readiness, metadata, allowlisted sample catalog,
and real PyTorch model predictions over HTTP.
"""

import time
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from services.inference.core import InferenceService

app = FastAPI(
    title="TC-GraphFormer Inference Service",
    description="Scientific evaluation service for multi-modal tropical cyclone forecasting.",
    version="1.0.0",
)

# Enable CORS for local Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global service instance initialized immediately
service = InferenceService()



class PredictRequest(BaseModel):
    sample_id: str = Field(..., description="Allowlisted observation sample ID")
    model_id: str = Field("S24_Ep10", description="Model identifier")


@app.get("/health", tags=["Health"])
def health():
    if service is None or not service.is_ready:
        return {
            "status": "initializing",
            "service": "tc-graphformer-inference",
            "ready": False,
        }
    return {
        "status": "healthy",
        "service": "tc-graphformer-inference",
        "model_id": service.model_id,
        "version": service.model_version,
        "ready": service.is_ready,
        "device": str(service.device),
        "supported_samples_count": len(service.allowlisted_samples),
    }


@app.get("/readiness", tags=["Health"])
def readiness():
    if service is None or not service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is still initializing or checksum verification failed.",
        )
    return {
        "ready": True,
        "model_id": service.model_id,
        "checksum_verified": True,
    }


@app.get("/models", tags=["Metadata"])
def get_models():
    if service is None:
        raise HTTPException(status_code=503, detail="Service initializing")

    return {
        "models": [
            {
                "model_id": service.model_id,
                "name": "TC-GraphFormer S24 (Seed 42 Epoch 10)",
                "description": "Primary validation checkpoint from the S24 cosine recipe (lr 3e-4, wd 1e-4) trained on 100 GB TC-PRIMED.",
                "sha256": service.checkpoint_sha256,
                "parameters": 2982548,
                "tasks": [
                    "current_intensity_vmax",
                    "current_pressure_pmin",
                    "cyclone_development_stage",
                    "multi_horizon_intensity_change_dv",
                    "rapid_intensification_probability",
                    "geodetic_track_displacement",
                ],
            }
        ]
    }


@app.get("/supported-samples", tags=["Catalog"])
def get_supported_samples():
    if service is None:
        raise HTTPException(status_code=503, detail="Service initializing")
    return {
        "count": len(service.allowlisted_samples),
        "samples": service.list_supported_samples(),
    }


@app.post("/predict", tags=["Inference"])
def predict(req: PredictRequest):
    if service is None or not service.is_ready:
        raise HTTPException(status_code=503, detail="Inference service not ready")

    # Guard against invalid model request
    if req.model_id != service.model_id:
        raise HTTPException(
            status_code=400,
            detail=f"Requested model '{req.model_id}' is not available on this server. Available: '{service.model_id}'",
        )

    # Sanitize input: reject path traversal
    if ".." in req.sample_id or "/" in req.sample_id or "\\" in req.sample_id:
        raise HTTPException(status_code=400, detail="Invalid sample_id format.")

    try:
        result = service.predict(req.sample_id)
        return result
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
