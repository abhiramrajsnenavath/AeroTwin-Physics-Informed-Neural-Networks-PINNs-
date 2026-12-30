
"""Evaluate inverse PINN on held-out sensor locations."""

from pathlib import Path

import numpy as np
import torch

from scientific_ml.inverse_pinn import (
    InversePINN,
    load_sensor_observations,
)

SEED = 42
TRUE_ALPHA = 0.01

DATA_PATH = Path("scientific_ml/data/sensor_observations.csv")
CHECKPOINT_PATH = Path(
    "scientific_ml/outputs/inverse_pinn/inverse_pinn.pth"
)


def create_sensor_split(coords, seed=SEED):
    """Reproduce the training script's sensor-level split."""

    locations, group_ids = np.unique(
        coords[:, :3].cpu().numpy(),
        axis=0,
        return_inverse=True,
    )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(locations))

    train_count = int(0.8 * len(locations))
    train_ids = order[:train_count]
    validation_ids = order[train_count:]

    validation_mask = np.isin(group_ids, validation_ids)

    return np.flatnonzero(validation_mask), len(locations), len(validation_ids)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    coords, temperatures = load_sensor_observations(DATA_PATH)

    validation_indices, total_sensors, validation_sensor_count = (
        create_sensor_split(coords)
    )

    validation_indices = torch.tensor(
        validation_indices, dtype=torch.long
    )

    validation_coords = coords[validation_indices]
    validation_targets = temperatures[validation_indices]

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = InversePINN(
        initial_alpha=checkpoint["initial_alpha"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        predictions = model(validation_coords)
        errors = predictions - validation_targets

        mse = torch.mean(errors ** 2).item()
        mae = torch.mean(torch.abs(errors)).item()
        rmse = np.sqrt(mse)

    estimated_alpha = model.alpha.item()
    alpha_error = (
        abs(estimated_alpha - TRUE_ALPHA) / TRUE_ALPHA
    ) * 100

    print("\nINVERSE PINN HELD-OUT EVALUATION")
    print("--------------------------------")
    print("Total sensors:", total_sensors)
    print("Validation sensors:", validation_sensor_count)
    print("Validation observations:", len(validation_coords))
    print("Estimated alpha:", estimated_alpha)
    print("Reference alpha:", TRUE_ALPHA)
    print("Alpha relative error (%):", alpha_error)
    print("Temperature MSE (K²):", mse)
    print("Temperature MAE (K):", mae)
    print("Temperature RMSE (K):", rmse)


if __name__ == "__main__":
    main()
