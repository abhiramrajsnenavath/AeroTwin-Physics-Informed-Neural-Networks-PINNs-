
"""FastAPI server exposing live PyTorch & DeepXDE PINN thermal inference for the 3D dashboard."""

from __future__ import annotations

import json
import os
import sys
import time as pytime
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("DDE_BACKEND", "pytorch")

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

# Allow imports from the project root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.pinn_loader import load_pinn

OUTPUT_DIR = REPO_ROOT / "scientific_ml" / "outputs"
FRONTEND_DIR = REPO_ROOT / "frontend"
DEVICE = torch.device("cpu")

ModelName = Literal["pytorch_pinn"]


class PredictFieldRequest(BaseModel):
    """Coordinates and time for temperature prediction."""

    coords: list[list[float]] = Field(..., min_length=1, max_length=100_000)
    time: float = Field(..., ge=0.0, le=1.0)
    model: ModelName = "pytorch_pinn"

    @field_validator("coords")
    @classmethod
    def validate_coords(cls, value: list[list[float]]) -> list[list[float]]:
        for row in value:
            if len(row) != 3:
                raise ValueError(
                    "Each coordinate must contain exactly 3 values [x, y, z]"
                )

            for coordinate in row:
                if not 0.0 <= coordinate <= 1.0:
                    raise ValueError(
                        "All coordinates must be between 0 and 1"
                    )

        return value

class PredictFieldResponse(BaseModel):
    """Predicted temperatures and inference information."""

    model_used: ModelName
    time: float
    vertex_count: int
    temperatures: list[float]
    min_temp_k: float
    max_temp_k: float
    mean_temp_k: float
    inference_ms: float






def _load_audit_report(audit_path: Path) -> dict[str, Any] | None:
    if not audit_path.exists():
        return None

    return json.loads(audit_path.read_text())


class ModelRegistry:
    def __init__(self):
        self.models = {}
        self.audit = None
        self.bundle = None

    def load(self):
        model, self.bundle = load_pinn()
        self.models["pytorch_pinn"] = model
        self.audit = _load_audit_report(
            OUTPUT_DIR / "physics_audit.json"
        )


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(
    title="AeroTwin PINN Digital Twin API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return server and model status."""

    if not registry.models:
        registry.load()

    return {
        "status": "ok",
        "device": str(DEVICE),
        "available_models": list(registry.models.keys()),
        "audit": registry.audit,
    }


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    """Return the latest physics audit."""

    if registry.audit is None:
        registry.audit = _load_audit_report(
            OUTPUT_DIR / "physics_audit.json"
        )

    if registry.audit is None:
        raise HTTPException(
            status_code=404,
            detail="physics_audit.json not found"
        )

    return registry.audit


@app.post(
    "/api/predict-field",
    response_model=PredictFieldResponse
)
def predict_field(
    payload: PredictFieldRequest
) -> PredictFieldResponse:
    """Predict temperatures at supplied mesh vertices."""

    if not registry.models:
        registry.load()

    model = registry.models.get(payload.model)

    if model is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Model '{payload.model}' is not loaded. "
                f"Available: {list(registry.models.keys())}"
            ),
        )

    xyz = torch.tensor(
        payload.coords,
        dtype=torch.float32,
        device=DEVICE
    )

    t_col = torch.full(
        (xyz.shape[0], 1),
        float(payload.time),
        dtype=torch.float32,
        device=DEVICE
    )

    xyzt = torch.cat([xyz, t_col], dim=1)

    t0 = pytime.perf_counter()

    with torch.no_grad():
        temps_tensor = model(xyzt).squeeze(-1)

    inference_ms = (
        pytime.perf_counter() - t0
    ) * 1000.0

    temps = [
        float(v)
        for v in temps_tensor.cpu().tolist()
    ]

    return PredictFieldResponse(
        model_used=payload.model,
        time=float(payload.time),
        vertex_count=len(temps),
        temperatures=temps,
        min_temp_k=min(temps),
        max_temp_k=max(temps),
        mean_temp_k=sum(temps) / len(temps),
        inference_ms=round(inference_ms, 3),
    )


# Serve frontend files if the expected files exist.
if FRONTEND_DIR.exists():

    css_dir = FRONTEND_DIR / "css"
    js_dir = FRONTEND_DIR / "js"

    if css_dir.exists():
        app.mount(
            "/css",
            StaticFiles(directory=css_dir),
            name="css"
        )

    if js_dir.exists():
        app.mount(
            "/js",
            StaticFiles(directory=js_dir),
            name="js"
        )

    index_file = FRONTEND_DIR / "index.html"

    if index_file.exists():

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(index_file)
