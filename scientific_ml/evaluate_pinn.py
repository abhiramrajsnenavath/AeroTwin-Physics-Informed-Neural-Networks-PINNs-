
import os

# Select PyTorch backend before importing DeepXDE
os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
import numpy as np
from pathlib import Path

# 1. CONFIGURATION

alpha = 0.01

checkpoint_path = (
    "scientific_ml/outputs/pinn_temperature_model-10000.pt"
)

output_dir = Path("scientific_ml/outputs")
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("AEROTWIN PINN MODEL EVALUATION")
print("=" * 55)

print("Backend:", dde.backend.backend_name)
print("Thermal diffusivity:", alpha)

# 2. RECREATE THE NEURAL NETWORK

net = dde.nn.FNN(
    [4, 64, 64, 64, 64, 1],
    "tanh",
    "Glorot normal"
)

model = dde.Model(None, net)

model.compile(
    "adam",
    lr=0.001
)

print("\nNEURAL NETWORK CREATED")

# 3. RESTORE TRAINED CHECKPOINT

if not Path(checkpoint_path).exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path}"
    )

model.restore(
    checkpoint_path,
    verbose=1
)

print("TRAINED PINN CHECKPOINT RESTORED")

# 4. ANALYTICAL TEMPERATURE FUNCTION

def analytical_temperature(points):

    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]
    t = points[:, 3:4]

    temperature = (
        300.0
        + 500.0
        * np.exp(-3.0 * alpha * np.pi**2 * t)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )

    return temperature

# 5. PINN PREDICTION FUNCTION

def predict_temperature(points):

    # Predict normalized temperature
    predicted_normalized = model.predict(points)

    # Convert normalized predictions into Kelvin
    predicted_kelvin = (
        300.0 + 500.0 * predicted_normalized
    )

    return predicted_kelvin

# 6. EVALUATION METRICS

def calculate_metrics(predicted, exact):

    absolute_errors = np.abs(predicted - exact)

    mae = np.mean(absolute_errors)

    rmse = np.sqrt(
        np.mean((predicted - exact) ** 2)
    )

    max_error = np.max(absolute_errors)

    return float(mae), float(rmse), float(max_error)

# 7. FIVE-POINT EVALUATION

test_points = np.array(
    [
        [0.5, 0.5, 0.5, 0.0],
        [0.5, 0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5, 1.0],
        [0.0, 0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5, 0.25]
    ],
    dtype=np.float32
)

predicted_temperature = predict_temperature(test_points)

exact_temperature = analytical_temperature(test_points)

mae, rmse, max_error = calculate_metrics(
    predicted_temperature,
    exact_temperature
)

print("\n" + "=" * 55)
print("FIVE-POINT TEMPERATURE PREDICTIONS")
print("=" * 55)

for i in range(len(test_points)):

    print(
        f"Point {i + 1}: "
        f"Predicted = {predicted_temperature[i, 0]:.2f} K | "
        f"Exact = {exact_temperature[i, 0]:.2f} K | "
        f"Error = {abs(predicted_temperature[i, 0] - exact_temperature[i, 0]):.2f} K"
    )

print("\nFIVE-POINT EVALUATION")
print(f"MAE: {mae:.4f} K")
print(f"RMSE: {rmse:.4f} K")
print(f"Maximum error: {max_error:.4f} K")

# 8. FULL-DOMAIN EVALUATION (1000 RANDOM POINTS)

np.random.seed(42)

test_points_full = np.random.rand(
    1000, 4
).astype(np.float32)

predicted_full = predict_temperature(test_points_full)

exact_full = analytical_temperature(test_points_full)

mae_full, rmse_full, max_error_full = calculate_metrics(
    predicted_full,
    exact_full
)

print("\n" + "=" * 55)
print("FULL-DOMAIN EVALUATION")
print("=" * 55)

print("Number of test points:", len(test_points_full))
print(f"MAE: {mae_full:.4f} K")
print(f"RMSE: {rmse_full:.4f} K")
print(f"Maximum error: {max_error_full:.4f} K")

# 9. SAVE FULL-DOMAIN RESULTS

results = np.column_stack(
    (
        test_points_full,
        predicted_full.reshape(-1),
        exact_full.reshape(-1),
        np.abs(predicted_full - exact_full).reshape(-1)
    )
)

results_path = output_dir / "pinn_evaluation_results.csv"

np.savetxt(
    results_path,
    results,
    delimiter=",",
    header="x,y,z,t,predicted_temperature,exact_temperature,absolute_error",
    comments="",
    fmt="%.6f"
)

print("\nEVALUATION RESULTS SAVED")
print("File:", results_path)

# 10. FINAL SUMMARY

print("\n" + "=" * 55)
print("PINN EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 55)
