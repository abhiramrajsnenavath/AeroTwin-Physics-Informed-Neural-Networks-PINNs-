
"""Inverse PINN for estimating unknown thermal diffusivity."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scientific_ml.model import TemperaturePINN
from scientific_ml.pinn_physics import (
    BASE_TEMP_K,
    AMPLITUDE_K,
    compute_heat_pde_residual,
)


class InversePINN(nn.Module):
    """Predict temperature while learning positive thermal diffusivity."""

    def __init__(
        self,
        initial_alpha: float = 0.005,
    ):
        super().__init__()

        if initial_alpha <= 0:
            raise ValueError("initial_alpha must be positive.")

        self.backbone = TemperaturePINN()

        # Inverse softplus: convert positive alpha to raw parameter.
        initial_value = torch.tensor(float(initial_alpha))
        raw_value = torch.log(torch.expm1(initial_value))

        self.raw_alpha = nn.Parameter(raw_value)

    @property
    def alpha(self):
        """Return positive trainable thermal diffusivity."""
        return F.softplus(self.raw_alpha)

    def forward(self, coords):
        """Convert normalized network output into Kelvin."""
        normalized_temperature = self.backbone(coords)

        return (
            BASE_TEMP_K
            + AMPLITUDE_K * normalized_temperature
        )


def load_sensor_observations(csv_path, device="cpu"):
    """Load sensor coordinates and measured temperatures."""

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Sensor dataset not found: {csv_path}"
        )

    data = np.loadtxt(
        csv_path,
        delimiter=",",
        skiprows=1,
        dtype=np.float32,
    )

    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError("Expected six sensor CSV columns.")

    if not np.isfinite(data).all():
        raise ValueError("Sensor data contains invalid values.")

    if not np.all(data[:, 1:5] >= 0.0):
        raise ValueError("Coordinates and time must be non-negative.")

    if not np.all(data[:, 1:5] <= 1.0):
        raise ValueError("Coordinates and time must be at most 1.")

    coordinates = torch.tensor(
        data[:, 1:5],
        dtype=torch.float32,
        device=device,
    )

    temperatures = torch.tensor(
        data[:, 5:6],
        dtype=torch.float32,
        device=device,
    )

    return coordinates, temperatures


def initial_temperature(coords):
    """Calculate the initial temperature at t = 0."""

    x = coords[:, 0:1]
    y = coords[:, 1:2]
    z = coords[:, 2:3]

    spatial = (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )

    return BASE_TEMP_K + AMPLITUDE_K * spatial


def compute_inverse_losses(
    model,
    sensor_coords,
    sensor_temperatures,
    interior_coords,
    initial_coords,
    boundary_coords,
    sensor_weight=1.0,
    physics_weight=1.0,
    initial_weight=1.0,
    boundary_weight=1.0,
):
    """Calculate sensor, PDE, initial and boundary losses."""

    # Sensor-data loss
    sensor_predictions = model(sensor_coords)

    sensor_loss = torch.mean(
        ((sensor_predictions - sensor_temperatures)
         / AMPLITUDE_K) ** 2
    )

    # Physics loss
    residual = compute_heat_pde_residual(
        model,
        interior_coords,
        model.alpha,
    )

    physics_loss = torch.mean(
        (residual / AMPLITUDE_K) ** 2
    )

    # Initial-condition loss
    initial_predictions = model(initial_coords)
    initial_targets = initial_temperature(initial_coords)

    initial_loss = torch.mean(
        ((initial_predictions - initial_targets)
         / AMPLITUDE_K) ** 2
    )

    # Boundary-condition loss
    boundary_predictions = model(boundary_coords)

    boundary_loss = torch.mean(
        ((boundary_predictions - BASE_TEMP_K)
         / AMPLITUDE_K) ** 2
    )

    total_loss = (
        sensor_weight * sensor_loss
        + physics_weight * physics_loss
        + initial_weight * initial_loss
        + boundary_weight * boundary_loss
    )

    loss_values = {
        "total": total_loss.detach(),
        "sensor": sensor_loss.detach(),
        "physics": physics_loss.detach(),
        "initial": initial_loss.detach(),
        "boundary": boundary_loss.detach(),
        "alpha": model.alpha.detach(),
    }

    return total_loss, loss_values
