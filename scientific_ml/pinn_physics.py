
"""Physics equations and PDE residual for AeroTwin inverse PINN."""

import math

import torch
import torch.nn as nn

DEFAULT_ALPHA = 0.01
BASE_TEMP_K = 300.0
AMPLITUDE_K = 500.0


def analytical_temperature(
    coords_xyzt: torch.Tensor,
    alpha: float = DEFAULT_ALPHA,
) -> torch.Tensor:
    """Calculate the analytical 3D heat-conduction temperature."""

    x = coords_xyzt[:, 0:1]
    y = coords_xyzt[:, 1:2]
    z = coords_xyzt[:, 2:3]
    t = coords_xyzt[:, 3:4]

    decay = torch.exp(-3.0 * alpha * math.pi**2 * t)

    spatial = (
        torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )

    return BASE_TEMP_K + AMPLITUDE_K * decay * spatial


def compute_heat_pde_residual(
    model: nn.Module,
    coords_xyzt: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Calculate T_t - alpha * (T_xx + T_yy + T_zz)."""

    coords = coords_xyzt.detach().clone().requires_grad_(True)

    temperature = model(coords)

    first_derivatives = torch.autograd.grad(
        outputs=temperature,
        inputs=coords,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]

    d_temperature_dt = first_derivatives[:, 3:4]

    laplacian = torch.zeros_like(d_temperature_dt)

    for dimension in range(3):

        first_derivative = first_derivatives[
            :, dimension:dimension + 1
        ]

        second_derivative = torch.autograd.grad(
            outputs=first_derivative,
            inputs=coords,
            grad_outputs=torch.ones_like(first_derivative),
            create_graph=True,
        )[0][:, dimension:dimension + 1]

        laplacian = laplacian + second_derivative

    return d_temperature_dt - alpha * laplacian
