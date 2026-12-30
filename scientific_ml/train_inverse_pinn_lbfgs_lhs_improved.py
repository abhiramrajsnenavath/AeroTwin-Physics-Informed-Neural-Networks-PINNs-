
"""Independent Adam + L-BFGS inverse PINN experiment."""

from pathlib import Path

import numpy as np
import torch

from scientific_ml.inverse_pinn import (
    InversePINN,
    load_sensor_observations,
    compute_inverse_losses,
)
from scientific_ml.collocation_lhs_improved import generate_collocation_batch
SEED = 42
INITIAL_ALPHA = 0.005
TRUE_ALPHA = 0.01  # Synthetic diagnostic only

ADAM_EPOCHS = 2000
LBFGS_ITERATIONS = 200

LEARNING_RATE = 1e-3
ALPHA_LEARNING_RATE = 1e-2

DATA_PATH = Path("scientific_ml/data/sensor_observations.csv")
OUTPUT_DIR = Path(
    "scientific_ml/outputs/inverse_pinn_lhs_improved"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

# 1. Load sensor observations
coords, temperatures = load_sensor_observations(
    DATA_PATH,
    device=device,
)

# 2. Split by physical sensor location
locations, group_ids = np.unique(
    coords[:, :3].cpu().numpy(),
    axis=0,
    return_inverse=True,
)

rng = np.random.default_rng(SEED)
order = rng.permutation(len(locations))

split = int(0.8 * len(locations))

train_ids = order[:split]
validation_ids = order[split:]

train_mask = np.isin(group_ids, train_ids)
validation_mask = np.isin(group_ids, validation_ids)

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

train_coords = coords[train_indices]
train_temps = temperatures[train_indices]

validation_coords = coords[validation_indices]
validation_temps = temperatures[validation_indices]

print("Training sensors:", len(train_ids))
print("Validation sensors:", len(validation_ids))

# 3. Generate physics collocation points
batch = generate_collocation_batch(
    n_interior=512,
    n_initial=256,
    n_boundary=256,
    seed=SEED,
)

interior = batch.interior.to(device)
initial = batch.initial.to(device)
boundary = batch.boundary.to(device)

# 4. Initialize inverse PINN
model = InversePINN(
    initial_alpha=INITIAL_ALPHA
).to(device)

# 5. Stage 1: Adam
adam = torch.optim.Adam(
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

print("\nStarting Adam training...")

for epoch in range(1, ADAM_EPOCHS + 1):

    model.train()
    adam.zero_grad()

    loss, values = compute_inverse_losses(
        model,
        train_coords,
        train_temps,
        interior,
        initial,
        boundary,
        physics_weight=1.0,
    )

    if not torch.isfinite(loss):
        raise RuntimeError(f"Invalid loss at epoch {epoch}")

    loss.backward()

    if model.raw_alpha.grad is None:
        raise RuntimeError("Alpha gradient is missing.")

    if not torch.isfinite(model.raw_alpha.grad).all():
        raise RuntimeError("Alpha gradient is non-finite.")

    adam.step()

    if epoch == 1 or epoch % 200 == 0:
        print(
            f"Adam {epoch}/{ADAM_EPOCHS} | "
            f"Loss: {loss.item():.6f} | "
            f"Alpha: {model.alpha.item():.8f}"
        )

# 6. Stage 2: L-BFGS
print("\nStarting L-BFGS refinement...")

lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=0.5,
    max_iter=LBFGS_ITERATIONS,
    history_size=50,
    line_search_fn="strong_wolfe",
    tolerance_grad=1e-9,
    tolerance_change=1e-12,
)

closure_calls = 0


def closure():
    global closure_calls

    lbfgs.zero_grad()

    loss, _ = compute_inverse_losses(
        model,
        train_coords,
        train_temps,
        interior,
        initial,
        boundary,
        physics_weight=1.0,
    )

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite L-BFGS loss.")

    loss.backward()
    closure_calls += 1

    return loss


lbfgs.step(closure)

print("L-BFGS closure calls:", closure_calls)

# 7. Independent validation
model.eval()

with torch.no_grad():
    predictions = model(validation_coords)

    errors = predictions - validation_temps

    mse = torch.mean(errors ** 2).item()
    mae = torch.mean(torch.abs(errors)).item()
    rmse = np.sqrt(mse)

estimated_alpha = model.alpha.detach().item()
relative_error = (
    abs(estimated_alpha - TRUE_ALPHA) / TRUE_ALPHA * 100
)

print("\n--- Final Results ---")
print("Estimated alpha:", estimated_alpha)
print("Reference alpha:", TRUE_ALPHA)
print("Alpha relative error (%):", relative_error)
print("Validation MSE (K^2):", mse)
print("Validation MAE (K):", mae)
print("Validation RMSE (K):", rmse)

# 8. Save checkpoint and results
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

checkpoint_path = OUTPUT_DIR / "inverse_pinn_adam_lbfgs.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "estimated_alpha": estimated_alpha,
        "validation_mse": mse,
        "validation_mae": mae,
        "validation_rmse": rmse,
        "adam_epochs": ADAM_EPOCHS,
        "lbfgs_iterations": LBFGS_ITERATIONS,
        "initial_alpha": INITIAL_ALPHA,
    },
    checkpoint_path,
)

print("\nCheckpoint saved:", checkpoint_path)
