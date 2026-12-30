"""Unit and integration tests for Week 3 Inverse Discovery PINN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scientific_ml.inverse_pinn import (
    InversePINN,
    compute_inverse_losses,
    diffusivity_to_conductivity,
    load_sensor_observations,
)
from scientific_ml.train_inverse_pinn import split_sensors, train_inverse_pinn

REPO_ROOT = Path(__file__).resolve().parent.parent
SENSOR_CSV = REPO_ROOT / "scientific_ml" / "data" / "sensor_observations.csv"
TRAINED_CKPT = REPO_ROOT / "scientific_ml" / "outputs" / "inverse_pinn" / "inverse_pinn.pth"


def test_inverse_pinn_alpha_is_positive_and_receives_gradients() -> None:
    model = InversePINN(initial_alpha=0.005)
    assert abs(model.alpha.item() - 0.005) < 1e-6
    assert diffusivity_to_conductivity(0.01) > 0.0

    coords = torch.rand((16, 4), dtype=torch.float32)
    temps = torch.full((16, 1), 400.0, dtype=torch.float32)
    ic = torch.rand((8, 4), dtype=torch.float32)
    ic[:, 3] = 0.0
    bc = torch.rand((8, 4), dtype=torch.float32)
    bc[:, 0] = 0.0

    loss, breakdown = compute_inverse_losses(model, coords, temps, coords, ic, bc)
    assert torch.isfinite(loss)
    assert breakdown["alpha"].item() > 0.0
    loss.backward()
    assert model.raw_alpha.grad is not None
    assert torch.isfinite(model.raw_alpha.grad)


def test_sensor_split_is_disjoint_by_sensor_location() -> None:
    coords, temps = load_sensor_observations(SENSOR_CSV)
    train_c, train_t, val_c, val_t, locations = split_sensors(coords, temps, seed=42)
    assert len(locations) == 50
    assert len(train_c) == 400 and len(train_t) == 400
    assert len(val_c) == 100 and len(val_t) == 100

    train_xyz = {tuple(np.round(row, 5)) for row in train_c[:, :3].numpy()}
    val_xyz = {tuple(np.round(row, 5)) for row in val_c[:, :3].numpy()}
    assert train_xyz.isdisjoint(val_xyz)


def test_train_inverse_pinn_smoke_updates_alpha_and_writes_artifacts(tmp_path: Path) -> None:
    result = train_inverse_pinn(
        data_path=SENSOR_CSV,
        output_dir=tmp_path,
        initial_alpha=0.005,
        adam_epochs=2,
        lbfgs_outer_steps=1,
        lbfgs_max_iter=2,
        n_interior=32,
        n_initial=16,
        n_boundary=18,
        device="cpu",
    )
    assert result["checkpoint_path"].is_file()
    assert result["history_path"].is_file()
    assert result["summary_path"].is_file()
    assert result["summary"]["estimated_alpha"] > 0.0
    assert result["summary"]["estimated_alpha"] != 0.005


def test_trained_inverse_checkpoint_recovers_alpha_within_five_percent() -> None:
    if not TRAINED_CKPT.is_file():
        return
    ckpt = torch.load(TRAINED_CKPT, map_location="cpu", weights_only=True)
    estimated = float(ckpt["estimated_alpha"])
    rel_err = abs(estimated - 0.01) / 0.01
    assert rel_err < 0.05
