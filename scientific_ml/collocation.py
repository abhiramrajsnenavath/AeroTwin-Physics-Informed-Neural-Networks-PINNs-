
"""Generate collocation points for 3D heat-conduction PINNs."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class CollocationBatch:
    """Stores interior, initial and boundary coordinates."""

    interior: torch.Tensor
    initial: torch.Tensor
    boundary: torch.Tensor


def sample_interior_points(
    n_samples: int,
    seed: int = 42,
) -> torch.Tensor:
    """Generate random (x, y, z, t) points inside the domain."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)

    points = rng.uniform(
        0.0,
        1.0,
        size=(n_samples, 4),
    )

    return torch.tensor(points, dtype=torch.float32)


def sample_initial_points(
    n_samples: int,
    seed: int = 43,
) -> torch.Tensor:
    """Generate spatial points at initial time t = 0."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)

    xyz = rng.uniform(
        0.0,
        1.0,
        size=(n_samples, 3),
    )

    time = np.zeros((n_samples, 1))

    points = np.hstack([xyz, time])

    return torch.tensor(points, dtype=torch.float32)


def sample_boundary_points(
    n_samples: int,
    seed: int = 44,
) -> torch.Tensor:
    """Generate points across all six spatial boundary faces."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)

    points = rng.uniform(
        0.0,
        1.0,
        size=(n_samples, 4),
    )

    # Distribute points among the six faces.
    face_ids = np.arange(n_samples) % 6
    rng.shuffle(face_ids)

    axes = face_ids // 2
    sides = (face_ids % 2).astype(np.float32)

    points[np.arange(n_samples), axes] = sides

    return torch.tensor(points, dtype=torch.float32)


def generate_collocation_batch(
    n_interior: int = 512,
    n_initial: int = 256,
    n_boundary: int = 256,
    seed: int = 42,
) -> CollocationBatch:
    """Generate a complete reproducible collocation batch."""

    return CollocationBatch(
        interior=sample_interior_points(
            n_interior, seed
        ),
        initial=sample_initial_points(
            n_initial, seed + 1
        ),
        boundary=sample_boundary_points(
            n_boundary, seed + 2
        ),
    )
