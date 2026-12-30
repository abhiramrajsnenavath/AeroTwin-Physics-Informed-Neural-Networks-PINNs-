"""Evaluate inverse PINN on held-out sensor locations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scientific_ml.inverse_pinn import (
    InversePINN,
    diffusivity_to_conductivity,
    load_sensor_observations,
)

SEED = 42
TRUE_ALPHA = 0.01

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "scientific_ml" / "data" / "sensor_observations.csv"
DEFAULT_CHECKPOINT_PATH = REPO_ROOT / "scientific_ml" / "outputs" / "inverse_pinn" / "inverse_pinn.pth"


def create_sensor_split(coords: torch.Tensor, seed: int = SEED) -> tuple[np.ndarray, int, int]:
    """Reproduce the training script's sensor-level split."""
    locations, group_ids = np.unique(
        coords[:, :3].cpu().numpy(),
        axis=0,
        return_inverse=True,
    )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(locations))

    train_count = int(0.8 * len(locations))
    validation_ids = order[train_count:]
    validation_mask = np.isin(group_ids, validation_ids)
    return np.flatnonzero(validation_mask), len(locations), len(validation_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an inverse PINN checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to the trained inverse PINN checkpoint.",
    )
    args = parser.parse_args()

    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. "
            "Train the inverse PINN or provide a valid path using --checkpoint."
        )

    coords, temperatures = load_sensor_observations(DATA_PATH)
    indices, total_sensors, validation_sensor_count = create_sensor_split(coords)
    indices_tensor = torch.tensor(indices, dtype=torch.long)

    validation_coords = coords[indices_tensor]
    validation_targets = temperatures[indices_tensor]

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = InversePINN(initial_alpha=checkpoint["initial_alpha"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        predictions = model(validation_coords)
        errors = predictions - validation_targets
        mse = float(torch.mean(errors**2).item())
        mae = float(torch.mean(torch.abs(errors)).item())
        rmse = float(np.sqrt(mse))

    estimated_alpha = float(model.alpha.item())
    alpha_error = abs(estimated_alpha - TRUE_ALPHA) / TRUE_ALPHA * 100.0
    estimated_k = diffusivity_to_conductivity(estimated_alpha)
    reference_k = diffusivity_to_conductivity(TRUE_ALPHA)

    print("\nINVERSE PINN HELD-OUT EVALUATION")
    print("--------------------------------")
    print(f"Total sensors: {total_sensors}")
    print(f"Validation sensors: {validation_sensor_count}")
    print(f"Validation observations: {len(validation_coords)}")
    print(f"Estimated alpha: {estimated_alpha:.6f}")
    print(f"Reference alpha: {TRUE_ALPHA:.6f}")
    print(f"Alpha relative error (%): {alpha_error:.3f}%")
    print(f"Estimated conductivity k (W/mK): {estimated_k:.2f} (ref: {reference_k:.2f})")
    print(f"Temperature MSE (K^2): {mse:.4f}")
    print(f"Temperature MAE (K): {mae:.4f}")
    print(f"Temperature RMSE (K): {rmse:.4f}")


if __name__ == "__main__":
    main()
