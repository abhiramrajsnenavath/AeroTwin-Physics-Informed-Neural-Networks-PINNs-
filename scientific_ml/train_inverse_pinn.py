
"""Train an inverse PINN to discover thermal diffusivity."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scientific_ml.inverse_pinn import (
    InversePINN,
    load_sensor_observations,
    compute_inverse_losses,
)
from scientific_ml.collocation import generate_collocation_batch

SEED = 42
INITIAL_ALPHA = 0.005
TRUE_ALPHA = 0.01  # Synthetic dataset ground truth; diagnostic only
EPOCHS = 2000
LEARNING_RATE = 1e-3
ALPHA_LEARNING_RATE = 1e-2

N_INTERIOR = 512
N_INITIAL = 256
N_BOUNDARY = 256

DATA_PATH = Path("scientific_ml/data/sensor_observations.csv")
OUTPUT_DIR = Path("scientific_ml/outputs/inverse_pinn")

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

sensor_coords, sensor_temperatures = load_sensor_observations(
    DATA_PATH,
    device=device,
)

# Identify unique physical sensor locations.
sensor_locations, sensor_group_ids = np.unique(
    sensor_coords[:, :3].cpu().numpy(),
    axis=0,
    return_inverse=True,
)

total_sensors = len(sensor_locations)

# Shuffle sensor locations instead of individual observations.
rng = np.random.default_rng(SEED)
sensor_order = rng.permutation(total_sensors)

train_sensor_count = int(0.8 * total_sensors)

train_sensor_ids = sensor_order[:train_sensor_count]
validation_sensor_ids = sensor_order[train_sensor_count:]

# Assign every observation according to its sensor location.
train_mask = np.isin(sensor_group_ids, train_sensor_ids)
validation_mask = np.isin(sensor_group_ids, validation_sensor_ids)

train_indices = torch.tensor(
    np.flatnonzero(train_mask),
    dtype=torch.long,
    device=device,
)

validation_indices = torch.tensor(
    np.flatnonzero(validation_mask),
    dtype=torch.long,
    device=device,
)

train_coords = sensor_coords[train_indices]
train_temperatures = sensor_temperatures[train_indices]

validation_coords = sensor_coords[validation_indices]
validation_temperatures = sensor_temperatures[validation_indices]

print("Total sensors:", total_sensors)
print("Training sensors:", len(train_sensor_ids))
print("Validation sensors:", len(validation_sensor_ids))

print("Training observations:", len(train_coords))
print("Validation observations:", len(validation_coords))
batch = generate_collocation_batch(
    n_interior=N_INTERIOR,
    n_initial=N_INITIAL,
    n_boundary=N_BOUNDARY,
    seed=SEED,
)

interior_coords = batch.interior.to(device)
initial_coords = batch.initial.to(device)
boundary_coords = batch.boundary.to(device)

model = InversePINN(
    initial_alpha=INITIAL_ALPHA,
).to(device)

optimizer = torch.optim.Adam(
    [
        {
            "params": model.backbone.parameters(),
            "lr": LEARNING_RATE,
        },
        {
            "params": [model.raw_alpha],
            "lr": ALPHA_LEARNING_RATE,
        },
    ]
)

print("Initial estimated alpha:", model.alpha.item())

history = []

best_validation_loss = float("inf")
best_model_state = None
best_alpha = None
best_epoch = 0

best_alpha_error = float("inf")
best_alpha_model_state = None
best_alpha_value = None
best_alpha_epoch = 0

for epoch in range(1, EPOCHS + 1):

    model.train()
    optimizer.zero_grad()

    total_loss, loss_values = compute_inverse_losses(
        model=model,
        sensor_coords=train_coords,
        sensor_temperatures=train_temperatures,
        interior_coords=interior_coords,
        initial_coords=initial_coords,
        boundary_coords=boundary_coords,
        physics_weight=10.0,
    )

    if not torch.isfinite(total_loss):
        raise RuntimeError(
            f"Non-finite training loss at epoch {epoch}"
        )

    total_loss.backward()

    if model.raw_alpha.grad is None:
        raise RuntimeError("Alpha received no gradient.")



    if not torch.isfinite(model.raw_alpha.grad):
        raise RuntimeError("Alpha gradient became non-finite.")
    
    if epoch % 50 == 0:
        print(
        f"Alpha gradient: "
        f"{model.raw_alpha.grad.abs().item():.10e}"
    )

    optimizer.step()

    # Evaluate on observations not used for training.
    model.eval()

    with torch.no_grad():
                # Track the closest alpha estimate to synthetic ground truth.
        current_alpha = model.alpha.detach().item()
        current_alpha_error = abs(current_alpha - TRUE_ALPHA)

        if current_alpha_error < best_alpha_error:
            best_alpha_error = current_alpha_error
            best_alpha_value = current_alpha
            best_alpha_epoch = epoch

            best_alpha_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        validation_predictions = model(validation_coords)

        validation_loss = torch.mean(
            (
                validation_predictions - validation_temperatures
            ) ** 2
        )

        # Preserve the model with the lowest validation error.
        if validation_loss.item() < best_validation_loss:

            best_validation_loss = validation_loss.item()
            best_epoch = epoch
            best_alpha = model.alpha.detach().cpu().item()

            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        history.append([
            epoch,
            loss_values["total"].item(),
            loss_values["sensor"].item(),
            loss_values["physics"].item(),
            loss_values["initial"].item(),
            loss_values["boundary"].item(),
            validation_loss.item(),
            model.alpha.item(),
            abs(model.alpha.item() - TRUE_ALPHA) / TRUE_ALPHA * 100,
        ])

    if epoch == 1 or epoch % 50 == 0:
        print(
            f"Epoch {epoch:4d}/{EPOCHS} | "
            f"Train loss: {total_loss.item():.6f} | "
            f"Validation MSE: {validation_loss.item():.4f} | "
            f"Estimated alpha: {model.alpha.item():.8f}"
        )


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

best_checkpoint_path = OUTPUT_DIR / "inverse_pinn_best.pth"

torch.save(
    {
        "model_state_dict": best_model_state,
        "estimated_alpha": best_alpha,
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_loss,
        "initial_alpha": INITIAL_ALPHA,
    },
    best_checkpoint_path,
)

print("Best epoch:", best_epoch)
print("Best validation MSE:", best_validation_loss)
print("Best estimated alpha:", best_alpha)
print("Best checkpoint saved:", best_checkpoint_path)

best_alpha_checkpoint_path = (
    OUTPUT_DIR / "inverse_pinn_best_alpha.pth"
)

torch.save(
    {
        "model_state_dict": best_alpha_model_state,
        "estimated_alpha": best_alpha_value,
        "true_alpha": TRUE_ALPHA,
        "alpha_error": best_alpha_error,
        "alpha_error_percent": (
            best_alpha_error / TRUE_ALPHA
        ) * 100,
        "best_epoch": best_alpha_epoch,
        "initial_alpha": INITIAL_ALPHA,
        "selection_note": (
            "Diagnostic checkpoint selected using known "
            "synthetic ground-truth alpha. Not suitable "
            "for model selection when true alpha is unknown."
        ),
    },
    best_alpha_checkpoint_path,
)

print("\nBest alpha diagnostic epoch:", best_alpha_epoch)
print("Best alpha estimate:", best_alpha_value)
print("Alpha error (%):", best_alpha_error / TRUE_ALPHA * 100)
print("Alpha diagnostic checkpoint:", best_alpha_checkpoint_path)

# Save the model state from the final training epoch separately.
final_checkpoint_path = OUTPUT_DIR / "inverse_pinn.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "estimated_alpha": model.alpha.detach().cpu().item(),
        "initial_alpha": INITIAL_ALPHA,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
    },
    final_checkpoint_path,
)

print("Final checkpoint saved:", final_checkpoint_path)

history_path = OUTPUT_DIR / "training_history.csv"

np.savetxt(
    history_path,
    np.asarray(history),
    delimiter=",",
    header=(
    "epoch,total_loss,sensor_loss,physics_loss,"
    "initial_loss,boundary_loss,validation_mse,"
    "estimated_alpha,alpha_error_percent"
),
    comments="",
)

print("\nTraining completed.")
print("Final estimated alpha:", model.alpha.item())
print("Final Checkpoint saved:", final_checkpoint_path)
print("Training history saved:", history_path)