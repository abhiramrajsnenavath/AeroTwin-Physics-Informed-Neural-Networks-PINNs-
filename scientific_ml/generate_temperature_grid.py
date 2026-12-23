
import os

os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
import numpy as np
from pathlib import Path

# Configuration
alpha = 0.01
fixed_time = 0.5
grid_size = 21

checkpoint_path = (
    "scientific_ml/outputs/pinn_temperature_model-10000.pt"
)

output_dir = Path("scientific_ml/outputs")
output_dir.mkdir(parents=True, exist_ok=True)

# Recreate trained neural network
net = dde.nn.FNN(
    [4, 64, 64, 64, 64, 1],
    "tanh",
    "Glorot normal"
)

model = dde.Model(None, net)
model.compile("adam", lr=0.001)

# Restore trained PINN
if not Path(checkpoint_path).exists():
    raise FileNotFoundError(checkpoint_path)

model.restore(checkpoint_path, verbose=1)

print("TRAINED PINN RESTORED")

# Create structured 3D spatial grid
x_values = np.linspace(0, 1, grid_size)
y_values = np.linspace(0, 1, grid_size)
z_values = np.linspace(0, 1, grid_size)

X, Y, Z = np.meshgrid(
    x_values,
    y_values,
    z_values,
    indexing="ij"
)

# Flatten grid coordinates
x = X.reshape(-1, 1)
y = Y.reshape(-1, 1)
z = Z.reshape(-1, 1)

t = np.full_like(x, fixed_time)

# Combine x, y, z, t
grid_points = np.hstack((x, y, z, t)).astype(np.float32)

print("3D GRID CREATED")
print("Grid dimensions:", grid_size, "x", grid_size, "x", grid_size)
print("Total points:", len(grid_points))
print("Fixed time:", fixed_time)

# Predict normalized temperatures
predicted_normalized = model.predict(grid_points)

# Convert predictions into Kelvin
predicted_temperature = (
    300.0 + 500.0 * predicted_normalized
)

# Save structured temperature field
results = np.column_stack(
    (grid_points, predicted_temperature.reshape(-1))
)

output_path = output_dir / "pinn_temperature_grid.csv"

np.savetxt(
    output_path,
    results,
    delimiter=",",
    header="x,y,z,t,temperature",
    comments="",
    fmt="%.6f"
)

print("\nTEMPERATURE GRID GENERATED")
print("Output:", output_path)
print("Minimum temperature:", float(predicted_temperature.min()), "K")
print("Maximum temperature:", float(predicted_temperature.max()), "K")
print("Total saved points:", len(results))
