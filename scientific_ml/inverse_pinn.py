
"""Inverse PINN for estimating unknown thermal diffusivity."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scientific_ml.model import TemperatureMLP
    from scientific_ml.pinn_physics import (
        BASE_TEMP_K,
        AMPLITUDE_K,
        compute_heat_pde_residual,
    )
except ImportError:
    from model import TemperatureMLP
    from pinn_physics import (
        BASE_TEMP_K,
        AMPLITUDE_K,
        compute_heat_pde_residual,
    )


# Representative turbine blade superalloy (Inconel 718) properties for k = alpha * rho * cp
REFERENCE_DENSITY_KG_M3 = 8190.0
REFERENCE_SPECIFIC_HEAT_J_KG_K = 435.0


def diffusivity_to_conductivity(
    alpha: float,
    density: float = REFERENCE_DENSITY_KG_M3,
    specific_heat: float = REFERENCE_SPECIFIC_HEAT_J_KG_K,
) -> float:
    """Convert thermal diffusivity alpha into thermal conductivity k = alpha * rho * cp."""
    return float(alpha) * density * specific_heat


class InversePINN(nn.Module):
    """Predict temperature while learning positive thermal diffusivity."""

    def __init__(
        self,
        initial_alpha=0.005,
        hidden_dim=64,
        num_hidden_layers=4,
    ):
        super().__init__()

        if initial_alpha <= 0:
            raise ValueError("initial_alpha must be positive.")

        self.backbone = TemperatureMLP(
            in_features=4,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            out_features=1,
        )

        # Convert the initial positive alpha into an unconstrained parameter.
        initial_value = torch.tensor(float(initial_alpha))
        raw_initial_value = torch.log(torch.expm1(initial_value))

        self.raw_alpha = nn.Parameter(raw_initial_value)

    @property
    def alpha(self):
        """Return a positive, trainable thermal diffusivity."""
        return F.softplus(self.raw_alpha)

    def forward(self, coords):
        """Predict temperature in Kelvin."""
        normalized_output = self.backbone(coords)
        return BASE_TEMP_K + AMPLITUDE_K * normalized_output


def load_sensor_observations(csv_path, device="cpu"):
    """Load x, y, z, t and measured temperature from the sensor CSV."""

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Sensor dataset not found: {csv_path}")

    data = np.loadtxt(
        csv_path,
        delimiter=",",
        skiprows=1,
        dtype=np.float32,
    )

    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError(
            "Expected six CSV columns: "
            "sensor_id, x, y, z, t, temperature."
        )

    if not np.isfinite(data).all():
        raise ValueError("Sensor dataset contains missing or invalid values.")

    coordinates = torch.tensor(
        data[:, 1:5],
        dtype=torch.float32,
        device=device,
    )

    measured_temperatures = torch.tensor(
        data[:, 5:6],
        dtype=torch.float32,
        device=device,
    )

    return coordinates, measured_temperatures


def initial_temperature(coords):
    """Manufactured initial condition at t = 0."""

    x = coords[:, 0:1]
    y = coords[:, 1:2]
    z = coords[:, 2:3]

    return BASE_TEMP_K + AMPLITUDE_K * (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )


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

    # 1. Sensor-data loss
    sensor_predictions = model(sensor_coords)

    sensor_loss = torch.mean(
        ((sensor_predictions - sensor_temperatures) / AMPLITUDE_K) ** 2
    )

    # 2. Physics loss using the model's current estimated alpha
    residual = compute_heat_pde_residual(
        model,
        interior_coords,
        model.alpha,
    )

    physics_loss = torch.mean(
        (residual / AMPLITUDE_K) ** 2
    )

    # 3. Initial-condition loss
    initial_predictions = model(initial_coords)
    initial_targets = initial_temperature(initial_coords)

    initial_loss = torch.mean(
        ((initial_predictions - initial_targets) / AMPLITUDE_K) ** 2
    )

    # 4. Boundary-condition loss: all cube faces are at base temperature
    boundary_predictions = model(boundary_coords)

    boundary_loss = torch.mean(
        ((boundary_predictions - BASE_TEMP_K) / AMPLITUDE_K) ** 2
    )

    # Combined objective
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
