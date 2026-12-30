"""FastAPI server exposing live PyTorch, DeepXDE, and Inverse PINN thermal inference."""

from __future__ import annotations

import json
import os
import sys
import time as pytime
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

os.environ.setdefault("DDE_BACKEND", "pytorch")

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from scientific_ml.inverse_pinn import InversePINN, diffusivity_to_conductivity
from scientific_ml.pinn_physics import AMPLITUDE_K, BASE_TEMP_K
from scientific_ml.train_pinn import PINN, train_forward_pinn

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "scientific_ml" / "outputs"
FRONTEND_DIR = REPO_ROOT / "frontend"
DEVICE = torch.device("cpu")
PLAYBACK_WINDOW_SEC = 10.0

ModelName = Literal["pytorch_pinn", "deepxde_pinn", "inverse_pinn"]


class PredictFieldRequest(BaseModel):
    """Batched spatial coordinates (x, y, z in [0, 1]) and time (normalized [0,1] or 0-10 s)."""

    coords: list[list[float]] = Field(..., min_length=1, max_length=100_000)
    time: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    time_sec: Optional[float] = Field(default=None, ge=0.0, le=PLAYBACK_WINDOW_SEC)
    model: ModelName = "pytorch_pinn"

    @field_validator("coords")
    @classmethod
    def _validate_coords(cls, value: list[list[float]]) -> list[list[float]]:
        for row in value:
            if len(row) != 3:
                raise ValueError("Each coordinate row must contain exactly 3 values [x, y, z]")
        return value

    @model_validator(mode="after")
    def _resolve_time(self) -> "PredictFieldRequest":
        if self.time is None and self.time_sec is None:
            raise ValueError("Either 'time' (in [0, 1]) or 'time_sec' (in [0, 10]) must be provided")
        if self.time is None and self.time_sec is not None:
            self.time = float(self.time_sec) / PLAYBACK_WINDOW_SEC
        elif self.time_sec is None and self.time is not None:
            self.time_sec = float(self.time) * PLAYBACK_WINDOW_SEC
        return self


class PredictFieldResponse(BaseModel):
    """Predicted Kelvin temperatures and inference telemetry for the requested mesh vertices."""

    model_used: ModelName
    time: float
    time_sec: float
    vertex_count: int
    temperatures: list[float]
    min_temp_k: float
    max_temp_k: float
    mean_temp_k: float
    inference_ms: float


def _load_pytorch_pinn(ckpt_path: Path) -> nn.Module:
    if not ckpt_path.exists():
        train_forward_pinn(
            adam_epochs=300,
            lbfgs_outer_steps=5,
            lbfgs_max_iter=30,
            n_interior=1024,
            n_initial=256,
            n_boundary=256,
            device=DEVICE,
        )
    model = PINN().to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _load_deepxde_pinn(ckpt_path: Path) -> nn.Module | None:
    if not ckpt_path.exists():
        return None
    prev_device = torch.get_default_device() if hasattr(torch, "get_default_device") else "cpu"
    if "deepxde" in sys.modules:
        import deepxde as dde

        if dde.backend.backend_name != "pytorch":
            return None
    from deepxde.nn import FNN

    if hasattr(torch, "set_default_device"):
        torch.set_default_device(prev_device)

    net = FNN([4, 64, 64, 64, 64, 1], "tanh", "Glorot normal")
    net.apply_output_transform(lambda _x, y: BASE_TEMP_K + AMPLITUDE_K * y)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    net.load_state_dict(state)
    net.to(DEVICE)
    net.eval()
    return net


def _load_inverse_pinn(ckpt_path: Path) -> tuple[nn.Module | None, dict[str, Any] | None]:
    if not ckpt_path.exists():
        return None, None
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model = InversePINN(initial_alpha=float(checkpoint.get("initial_alpha", 0.005))).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    summary_path = ckpt_path.parent / "inverse_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        est_alpha = float(model.alpha.item())
        true_alpha = float(checkpoint.get("true_alpha", 0.01))
        summary = {
            "true_alpha": true_alpha,
            "estimated_alpha": round(est_alpha, 6),
            "alpha_relative_error_pct": round(abs(est_alpha - true_alpha) / true_alpha * 100.0, 3),
            "reference_conductivity_w_mk": round(diffusivity_to_conductivity(true_alpha), 2),
            "estimated_conductivity_w_mk": round(diffusivity_to_conductivity(est_alpha), 2),
            "validation_mae_k": checkpoint.get("validation_mae_k"),
            "validation_rmse_k": checkpoint.get("validation_rmse_k"),
            "sensor_locations": [],
            "convergence_history": [],
        }
    return model, summary


def _load_audit_report(audit_path: Path) -> dict[str, Any] | None:
    if not audit_path.exists():
        return None
    return json.loads(audit_path.read_text())


class ModelRegistry:
    """Holds loaded PINN models, audit metrics, and inverse-discovery summary."""

    def __init__(self) -> None:
        self.models: dict[ModelName, nn.Module] = {}
        self.audit: dict[str, Any] | None = None
        self.inverse_summary: dict[str, Any] | None = None

    def load(self) -> None:
        self.models["pytorch_pinn"] = _load_pytorch_pinn(OUTPUT_DIR / "temperature_pinn.pt")
        deepxde_net = _load_deepxde_pinn(OUTPUT_DIR / "deepxde_pinn.pt")
        if deepxde_net is not None:
            self.models["deepxde_pinn"] = deepxde_net
        inverse_net, inverse_summary = _load_inverse_pinn(OUTPUT_DIR / "inverse_pinn" / "inverse_pinn.pth")
        if inverse_net is not None:
            self.models["inverse_pinn"] = inverse_net
        self.inverse_summary = inverse_summary
        self.audit = _load_audit_report(OUTPUT_DIR / "physics_audit.json")


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(title="AeroTwin PINN Digital Twin API", version="1.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return loaded model status, compute device, audit, and inverse-discovery metadata."""
    if not registry.models:
        registry.load()
    return {
        "status": "ok",
        "device": str(DEVICE),
        "playback_window_sec": PLAYBACK_WINDOW_SEC,
        "available_models": list(registry.models.keys()),
        "audit": registry.audit,
        "inverse_discovery": registry.inverse_summary,
    }


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    """Return the latest Mid-Project Physics Audit summary."""
    if registry.audit is None:
        registry.audit = _load_audit_report(OUTPUT_DIR / "physics_audit.json")
    if registry.audit is None:
        raise HTTPException(status_code=404, detail="physics_audit.json not found")
    return registry.audit


@app.get("/api/inverse-discovery")
def get_inverse_discovery() -> dict[str, Any]:
    """Return discovered thermal diffusivity, conductivity, and sensor probe metadata."""
    if registry.inverse_summary is None:
        _, registry.inverse_summary = _load_inverse_pinn(OUTPUT_DIR / "inverse_pinn" / "inverse_pinn.pth")
    if registry.inverse_summary is None:
        raise HTTPException(status_code=404, detail="inverse_pinn checkpoint not found")
    return registry.inverse_summary


@app.post("/api/predict-field", response_model=PredictFieldResponse)
def predict_field(payload: PredictFieldRequest) -> PredictFieldResponse:
    """Evaluate the selected trained PINN across all supplied blade mesh vertices."""
    if not registry.models:
        registry.load()

    model = registry.models.get(payload.model)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{payload.model}' is not loaded. Available: {list(registry.models.keys())}",
        )

    assert payload.time is not None and payload.time_sec is not None
    xyz = torch.tensor(payload.coords, dtype=torch.float32, device=DEVICE).clamp(0.0, 1.0)
    t_col = torch.full((xyz.shape[0], 1), float(payload.time), dtype=torch.float32, device=DEVICE)
    xyzt = torch.cat([xyz, t_col], dim=1)

    t0 = pytime.perf_counter()
    with torch.no_grad():
        temps_tensor = model(xyzt).squeeze(-1)
    inference_ms = (pytime.perf_counter() - t0) * 1000.0

    temps = [float(v) for v in temps_tensor.cpu().tolist()]
    return PredictFieldResponse(
        model_used=payload.model,
        time=float(payload.time),
        time_sec=float(payload.time_sec),
        vertex_count=len(temps),
        temperatures=temps,
        min_temp_k=min(temps),
        max_temp_k=max(temps),
        mean_temp_k=sum(temps) / len(temps),
        inference_ms=round(inference_ms, 3),
    )


if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
