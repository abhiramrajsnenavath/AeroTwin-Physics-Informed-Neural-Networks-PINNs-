
"""Evaluate the trained inverse PINN."""

from pathlib import Path

import torch
import numpy as np

from scientific_ml.inverse_pinn import (
    InversePINN,
    load_sensor_observations,
)


DATA_PATH = Path("scientific_ml/data/sensor_observations.csv")
CHECKPOINT_PATH = Path(
    "scientific_ml/outputs/inverse_pinn/inverse_pinn.pth"
)

# Load all sensor observations.
coords, temperatures = load_sensor_observations(DATA_PATH)

# Recreate the trained model.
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

# Generate predictions.
with torch.no_grad():
    predictions = model(coords)

# Calculate errors in Kelvin.
errors = predictions - temperatures

mae = torch.mean(torch.abs(errors)).item()
rmse = torch.sqrt(torch.mean(errors ** 2)).item()

estimated_alpha = model.alpha.item()
true_alpha = 0.01

relative_error = (
    abs(estimated_alpha - true_alpha) / true_alpha
) * 100

print("\nINVERSE PINN EVALUATION")
print("-----------------------")
print("Estimated alpha:", estimated_alpha)
print("Reference alpha:", true_alpha)
print("Alpha relative error (%):", relative_error)
print("Temperature MAE (K):", mae)
print("Temperature RMSE (K):", rmse)
