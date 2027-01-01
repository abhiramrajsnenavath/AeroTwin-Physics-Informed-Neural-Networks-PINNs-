
"""Compare saved inverse PINN checkpoints on identical held-out sensors."""

import csv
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
OUTPUT_DIR = Path("scientific_ml/outputs")
REPORT_PATH = OUTPUT_DIR / "inverse_checkpoint_comparison.csv"


def create_sensor_split(coords, seed=SEED):
    """Create a deterministic validation split by physical sensor location."""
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

    return np.flatnonzero(validation_mask), len(locations)


def discover_checkpoints():
    """Find inverse PINN checkpoints without including forward PINNs."""
    return sorted(
        path for path in OUTPUT_DIR.glob("*/*.pth")
        if path.name.startswith("inverse_pinn")
        and "inverse_pinn" in path.parent.name
    )


def evaluate_checkpoint(checkpoint_path, coords, targets, indices):
    """Evaluate one trusted local checkpoint on the common validation set."""
    # weights_only=False is used because these locally generated checkpoints
    # contain NumPy scalar metadata. Only load trusted project checkpoints.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required = {"model_state_dict", "initial_alpha"}
    if not required.issubset(checkpoint):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    model = InversePINN(
        initial_alpha=float(checkpoint["initial_alpha"])
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    validation_coords = coords[indices]
    validation_targets = targets[indices]

    with torch.no_grad():
        predictions = model(validation_coords)
        errors = predictions - validation_targets

        mse = torch.mean(errors.square()).item()
        mae = torch.mean(errors.abs()).item()
        rmse = float(np.sqrt(mse))

    estimated_alpha = model.alpha.item()
    alpha_error = (
        abs(estimated_alpha - TRUE_ALPHA) / TRUE_ALPHA
    ) * 100

    return {
        "experiment": checkpoint_path.parent.name,
        "checkpoint": str(checkpoint_path),
        "estimated_alpha": estimated_alpha,
        "alpha_error_percent": alpha_error,
        "validation_mse": mse,
        "validation_mae": mae,
        "validation_rmse": rmse,
        "validation_observations": len(indices),
    }


def save_comparison(results, report_path=REPORT_PATH):
    """Save experiment metrics in ascending validation RMSE order."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        raise ValueError("No checkpoint results to save.")

    fieldnames = list(results[0].keys())

    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    coords, temperatures = load_sensor_observations(DATA_PATH)

    indices, total_sensors = create_sensor_split(coords)
    checkpoints = discover_checkpoints()

    if not checkpoints:
        raise FileNotFoundError(
            f"No inverse PINN checkpoints found under {OUTPUT_DIR}"
        )

    print(f"Total physical sensors: {total_sensors}")
    print(f"Validation observations: {len(indices)}")
    print(f"Checkpoints discovered: {len(checkpoints)}")

    results = []

    for checkpoint_path in checkpoints:
        try:
            result = evaluate_checkpoint(
                checkpoint_path,
                coords,
                temperatures,
                indices,
            )
            results.append(result)
            print(
                f"{result['experiment']}: "
                f"alpha={result['estimated_alpha']:.8f}, "
                f"RMSE={result['validation_rmse']:.4f} K"
            )
        except (KeyError, ValueError, RuntimeError) as error:
            print(f"Skipped {checkpoint_path}: {error}")

    if not results:
        raise RuntimeError("No checkpoint could be evaluated.")

    results.sort(key=lambda item: item["validation_rmse"])
    save_comparison(results)

    print("\nINVERSE PINN CHECKPOINT RANKING")
    print("--------------------------------")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['experiment']} | "
            f"RMSE: {result['validation_rmse']:.4f} K | "
            f"Alpha error: {result['alpha_error_percent']:.4f}%"
        )

    print(f"\nComparison saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()

