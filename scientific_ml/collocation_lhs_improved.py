
"""Improved Latin Hypercube collocation sampling for 3D heat PINNs."""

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
    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    sampler = qmc.LatinHypercube(d=4, seed=seed)
    points = sampler.random(n=n_samples)

    return torch.tensor(points, dtype=torch.float32)


def sample_initial_points(n_samples, seed=43):
    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    sampler = qmc.LatinHypercube(d=3, seed=seed)
    xyz = sampler.random(n=n_samples)

    time = np.zeros((n_samples, 1))
    points = np.hstack((xyz, time))

    return torch.tensor(points, dtype=torch.float32)


def sample_boundary_points(n_samples, seed=44):
    """Generate LHS points independently on each of six faces."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    rng = np.random.default_rng(seed)

    # Allocate points as evenly as possible across six faces.
    face_ids = np.arange(n_samples) % 6
    rng.shuffle(face_ids)

    points = np.empty((n_samples, 4), dtype=np.float64)

    for face in range(6):
        indices = np.flatnonzero(face_ids == face)
        count = len(indices)

        if count == 0:
            continue

        # Each face has three free dimensions.
        sampler = qmc.LatinHypercube(
            d=3,
            seed=seed + face + 1,
        )

        face_points = sampler.random(n=count)

        axis = face // 2
        side = float(face % 2)

        free_axes = [dimension for dimension in range(4)
                     if dimension != axis]

        points[indices, axis] = side
        points[np.ix_(indices, free_axes)] = face_points

    return torch.tensor(points, dtype=torch.float32)


def generate_collocation_batch(
    n_interior=512,
    n_initial=256,
    n_boundary=256,
    seed=42,
):
    return CollocationBatch(
        interior=sample_interior_points(n_interior, seed),
        initial=sample_initial_points(n_initial, seed + 1),
        boundary=sample_boundary_points(n_boundary, seed + 2),
    )

