
"""Latin Hypercube collocation sampling for 3D heat PINNs."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import qmc


@dataclass
class CollocationBatch:
    interior: torch.Tensor
    initial: torch.Tensor
    boundary: torch.Tensor


def sample_interior_points(n_samples, seed=42):
    """Generate evenly distributed 4D interior points."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    sampler = qmc.LatinHypercube(
        d=4,
        seed=seed,
    )

    points = sampler.random(n=n_samples)

    return torch.tensor(points, dtype=torch.float32)


def sample_initial_points(n_samples, seed=43):
    """Generate LHS spatial points at time zero."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    sampler = qmc.LatinHypercube(
        d=3,
        seed=seed,
    )

    xyz = sampler.random(n=n_samples)
    time = np.zeros((n_samples, 1))

    points = np.hstack((xyz, time))

    return torch.tensor(points, dtype=torch.float32)


def sample_boundary_points(n_samples, seed=44):
    """Generate points on all six spatial boundary faces."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    sampler = qmc.LatinHypercube(
        d=4,
        seed=seed,
    )

    points = sampler.random(n=n_samples)

    rng = np.random.default_rng(seed)

    # Distribute points across six boundary faces.
    face_ids = np.arange(n_samples) % 6
    rng.shuffle(face_ids)

    axes = face_ids // 2
    sides = (face_ids % 2).astype(np.float64)

    points[np.arange(n_samples), axes] = sides

    return torch.tensor(points, dtype=torch.float32)


def generate_collocation_batch(
    n_interior=512,
    n_initial=256,
    n_boundary=256,
    seed=42,
):
    """Generate a reproducible LHS collocation batch."""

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

