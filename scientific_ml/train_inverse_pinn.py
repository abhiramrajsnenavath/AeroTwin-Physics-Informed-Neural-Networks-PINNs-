"""Train an inverse PINN (Adam warmup + L-BFGS refinement) to discover thermal diffusivity."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from scientific_ml.collocation import generate_collocation_batch
    from scientific_ml.inverse_pinn import (
        InversePINN,
        compute_inverse_losses,
        diffusivity_to_conductivity,
        load_sensor_observations,
    )
except ImportError:  # Support direct execution as `python scientific_ml/train_inverse_pinn.py`
    from collocation import generate_collocation_batch
    from inverse_pinn import (
        InversePINN,
        compute_inverse_losses,
        diffusivity_to_conductivity,
        load_sensor_observations,
    )

SEED = 42
TRUE_ALPHA = 0.01
INITIAL_ALPHA = 0.005
EPOCHS = 1200
LBFGS_OUTER_STEPS = 15
LBFGS_MAX_ITER = 40
LEARNING_RATE = 1e-3
ALPHA_LEARNING_RATE = 3e-3

N_INTERIOR = 2048
N_INITIAL = 512
N_BOUNDARY = 512

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "scientific_ml" / "data" / "sensor_observations.csv"
OUTPUT_DIR = REPO_ROOT / "scientific_ml" / "outputs" / "inverse_pinn"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_sensors(
    sensor_coords: torch.Tensor,
    sensor_temperatures: torch.Tensor,
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Split observations 80/20 by physical sensor location so held-out sensors are unseen."""
    sensor_locations, sensor_group_ids = np.unique(
        sensor_coords[:, :3].detach().cpu().numpy(),
        axis=0,
        return_inverse=True,
    )
    total_sensors = len(sensor_locations)
    rng = np.random.default_rng(seed)
    sensor_order = rng.permutation(total_sensors)

    train_sensor_count = max(1, int(0.8 * total_sensors))
    train_sensor_ids = sensor_order[:train_sensor_count]
    validation_sensor_ids = sensor_order[train_sensor_count:]

    device = sensor_coords.device
    train_mask = np.isin(sensor_group_ids, train_sensor_ids)
    validation_mask = np.isin(sensor_group_ids, validation_sensor_ids)

    train_idx = torch.tensor(np.flatnonzero(train_mask), dtype=torch.long, device=device)
    val_idx = torch.tensor(np.flatnonzero(validation_mask), dtype=torch.long, device=device)
    return (
        sensor_coords[train_idx],
        sensor_temperatures[train_idx],
        sensor_coords[val_idx],
        sensor_temperatures[val_idx],
        sensor_locations,
    )


def train_inverse_pinn(
    data_path: Path = DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
    initial_alpha: float = INITIAL_ALPHA,
    adam_epochs: int = EPOCHS,
    lbfgs_outer_steps: int = LBFGS_OUTER_STEPS,
    lbfgs_max_iter: int = LBFGS_MAX_ITER,
    n_interior: int = N_INTERIOR,
    n_initial: int = N_INITIAL,
    n_boundary: int = N_BOUNDARY,
    sensor_weight: float = 10.0,
    physics_weight: float = 15.0,
    initial_weight: float = 2.0,
    boundary_weight: float = 2.0,
    seed: int = SEED,
    device: torch.device | str = DEVICE,
) -> dict[str, Any]:
    """Train InversePINN with Adam warmup + L-BFGS refinement and persist artifacts."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    target_device = torch.device(device)

    sensor_coords, sensor_temperatures = load_sensor_observations(data_path, device=target_device)
    train_coords, train_temps, val_coords, val_temps, sensor_locations = split_sensors(
        sensor_coords, sensor_temperatures, seed=seed
    )

    batch = generate_collocation_batch(
        n_interior=n_interior,
        n_initial=n_initial,
        n_boundary=n_boundary,
        method="latin_hypercube",
        seed=seed,
        device=target_device,
    )

    model = InversePINN(initial_alpha=initial_alpha).to(target_device)
    optimizer = torch.optim.Adam(
        [
            {"params": model.backbone.parameters(), "lr": LEARNING_RATE},
            {"params": [model.raw_alpha], "lr": ALPHA_LEARNING_RATE},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, adam_epochs), eta_min=1e-4
    )

    print(
        f"Training InversePINN on {target_device} | "
        f"Sensors: {len(sensor_locations)} (train={len(train_coords)} obs, val={len(val_coords)} obs)"
    )
    print(f"Initial estimated alpha: {model.alpha.item():.8f} (True alpha: {TRUE_ALPHA:.8f})")

    start_time = time.perf_counter()
    history: list[list[float]] = []

    def _record_step(step_num: int, loss_vals: dict[str, torch.Tensor]) -> float:
        model.eval()
        with torch.no_grad():
            val_preds = model(val_coords) if len(val_coords) > 0 else model(train_coords)
            val_targets = val_temps if len(val_temps) > 0 else train_temps
            val_mse = float(torch.mean((val_preds - val_targets) ** 2).item())
        history.append(
            [
                float(step_num),
                float(loss_vals["total"].item()),
                float(loss_vals["sensor"].item()),
                float(loss_vals["physics"].item()),
                float(loss_vals["initial"].item()),
                float(loss_vals["boundary"].item()),
                val_mse,
                float(loss_vals["alpha"].item()),
            ]
        )
        return val_mse

    # Stage 1: Adam warmup
    for epoch in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()

        total_loss, loss_values = compute_inverse_losses(
            model=model,
            sensor_coords=train_coords,
            sensor_temperatures=train_temps,
            interior_coords=batch.interior,
            initial_coords=batch.initial,
            boundary_coords=batch.boundary,
            sensor_weight=sensor_weight,
            physics_weight=physics_weight,
            initial_weight=initial_weight,
            boundary_weight=boundary_weight,
        )
        if not torch.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")

        total_loss.backward()
        if model.raw_alpha.grad is None or not torch.isfinite(model.raw_alpha.grad):
            raise FloatingPointError(f"Invalid alpha gradient at epoch {epoch}")

        optimizer.step()
        scheduler.step()

        val_mse = _record_step(epoch, loss_values)
        if epoch == 1 or epoch % 200 == 0 or epoch == adam_epochs:
            print(
                f"[Adam {epoch:4d}/{adam_epochs}] "
                f"Loss: {loss_values['total'].item():.6f} | "
                f"Val MSE: {val_mse:.4f} | "
                f"alpha: {loss_values['alpha'].item():.6f}"
            )

    # Stage 2: Joint L-BFGS refinement over field weights and raw_alpha
    if lbfgs_outer_steps > 0 and lbfgs_max_iter > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_max_iter,
            max_eval=int(lbfgs_max_iter * 1.25),
            history_size=50,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )
        eval_counter = {"count": 0}

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            total_loss, _ = compute_inverse_losses(
                model=model,
                sensor_coords=train_coords,
                sensor_temperatures=train_temps,
                interior_coords=batch.interior,
                initial_coords=batch.initial,
                boundary_coords=batch.boundary,
                sensor_weight=sensor_weight,
                physics_weight=physics_weight,
                initial_weight=initial_weight,
                boundary_weight=boundary_weight,
            )
            if not torch.isfinite(total_loss):
                raise FloatingPointError("Non-finite loss during inverse L-BFGS optimization")
            total_loss.backward()
            eval_counter["count"] += 1
            return total_loss

        for step_idx in range(1, lbfgs_outer_steps + 1):
            model.train()
            lbfgs.step(closure)
            with torch.enable_grad():
                _, step_losses = compute_inverse_losses(
                    model=model,
                    sensor_coords=train_coords,
                    sensor_temperatures=train_temps,
                    interior_coords=batch.interior,
                    initial_coords=batch.initial,
                    boundary_coords=batch.boundary,
                    sensor_weight=sensor_weight,
                    physics_weight=physics_weight,
                    initial_weight=initial_weight,
                    boundary_weight=boundary_weight,
                )
            val_mse = _record_step(adam_epochs + step_idx, step_losses)
            if step_idx == 1 or step_idx % 5 == 0 or step_idx == lbfgs_outer_steps:
                print(
                    f"[L-BFGS {step_idx:2d}/{lbfgs_outer_steps} ({eval_counter['count']} evals)] "
                    f"Loss: {step_losses['total'].item():.6f} | "
                    f"Val MSE: {val_mse:.4f} | "
                    f"alpha: {step_losses['alpha'].item():.6f}"
                )

    elapsed_sec = time.perf_counter() - start_time

    model.eval()
    with torch.no_grad():
        val_preds = model(val_coords)
        val_errors = val_preds - val_temps
        val_mae = float(torch.mean(torch.abs(val_errors)).item())
        val_rmse = float(torch.sqrt(torch.mean(val_errors**2)).item())

    estimated_alpha = float(model.alpha.detach().cpu().item())
    alpha_rel_err_pct = abs(estimated_alpha - TRUE_ALPHA) / TRUE_ALPHA * 100.0
    estimated_k = diffusivity_to_conductivity(estimated_alpha)
    reference_k = diffusivity_to_conductivity(TRUE_ALPHA)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "inverse_pinn.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "estimated_alpha": estimated_alpha,
            "true_alpha": TRUE_ALPHA,
            "alpha_relative_error_pct": alpha_rel_err_pct,
            "estimated_conductivity_w_mk": estimated_k,
            "reference_conductivity_w_mk": reference_k,
            "initial_alpha": initial_alpha,
            "epochs": adam_epochs,
            "lbfgs_outer_steps": lbfgs_outer_steps,
            "learning_rate": LEARNING_RATE,
            "validation_mae_k": val_mae,
            "validation_rmse_k": val_rmse,
        },
        checkpoint_path,
    )

    history_path = output_dir / "training_history.csv"
    np.savetxt(
        history_path,
        np.asarray(history),
        delimiter=",",
        header="epoch,total_loss,sensor_loss,physics_loss,initial_loss,boundary_loss,validation_mse,estimated_alpha",
        comments="",
    )

    # Sample up to 60 points from the convergence curve for lightweight UI rendering.
    stride = max(1, len(history) // 60)
    sampled_curve = [
        {
            "step": int(row[0]),
            "total_loss": round(row[1], 6),
            "sensor_loss": round(row[2], 6),
            "physics_loss": round(row[3], 6),
            "validation_mse": round(row[6], 4),
            "estimated_alpha": round(row[7], 6),
        }
        for row in history[::stride]
    ]
    if history and sampled_curve[-1]["step"] != int(history[-1][0]):
        last = history[-1]
        sampled_curve.append(
            {
                "step": int(last[0]),
                "total_loss": round(last[1], 6),
                "sensor_loss": round(last[2], 6),
                "physics_loss": round(last[3], 6),
                "validation_mse": round(last[6], 4),
                "estimated_alpha": round(last[7], 6),
            }
        )

    summary = {
        "true_alpha": TRUE_ALPHA,
        "estimated_alpha": round(estimated_alpha, 6),
        "alpha_relative_error_pct": round(alpha_rel_err_pct, 3),
        "reference_conductivity_w_mk": round(reference_k, 2),
        "estimated_conductivity_w_mk": round(estimated_k, 2),
        "validation_mae_k": round(val_mae, 4),
        "validation_rmse_k": round(val_rmse, 4),
        "sensor_count": len(sensor_locations),
        "elapsed_sec": round(elapsed_sec, 3),
        "sensor_locations": [[round(float(v), 5) for v in loc] for loc in sensor_locations],
        "convergence_history": sampled_curve,
    }
    summary_path = output_dir / "inverse_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(
        f"\nInverse PINN completed in {elapsed_sec:.2f}s | "
        f"alpha: {estimated_alpha:.6f} (err: {alpha_rel_err_pct:.2f}%) | "
        f"Val MAE: {val_mae:.4f} K | Val RMSE: {val_rmse:.4f} K"
    )
    print(f"Saved checkpoint -> {checkpoint_path}")
    print(f"Saved summary    -> {summary_path}")
    return {
        "model": model,
        "summary": summary,
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
        "summary_path": summary_path,
    }


def main() -> None:
    train_inverse_pinn()


if __name__ == "__main__":
    main()
