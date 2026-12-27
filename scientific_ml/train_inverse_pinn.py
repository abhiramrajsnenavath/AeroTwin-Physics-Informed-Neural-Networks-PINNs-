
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
EPOCHS = 500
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
        validation_predictions = model(validation_coords)

        validation_loss = torch.mean(
            (
                validation_predictions - validation_temperatures
            ) ** 2
        )

        history.append([
            epoch,
            loss_values["total"].item(),
            loss_values["sensor"].item(),
            loss_values["physics"].item(),
            loss_values["initial"].item(),
            loss_values["boundary"].item(),
            validation_loss.item(),
            model.alpha.item(),
        ])

    if epoch == 1 or epoch % 50 == 0:
        print(
            f"Epoch {epoch:4d}/{EPOCHS} | "
            f"Train loss: {total_loss.item():.6f} | "
            f"Validation MSE: {validation_loss.item():.4f} | "
            f"Estimated alpha: {model.alpha.item():.8f}"
        )


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

checkpoint_path = OUTPUT_DIR / "inverse_pinn.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "estimated_alpha": model.alpha.detach().cpu().item(),
        "initial_alpha": INITIAL_ALPHA,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
    },
    checkpoint_path,
)

history_path = OUTPUT_DIR / "training_history.csv"

np.savetxt(
    history_path,
    np.asarray(history),
    delimiter=",",
    header=(
    "epoch,total_loss,sensor_loss,physics_loss,"
    "initial_loss,boundary_loss,validation_mse,estimated_alpha"
),
    comments="",
)

print("\nTraining completed.")
print("Final estimated alpha:", model.alpha.item())
print("Checkpoint saved:", checkpoint_path)
print("Training history saved:", history_path)
