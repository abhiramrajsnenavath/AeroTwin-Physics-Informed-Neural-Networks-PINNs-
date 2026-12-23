import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load PINN temperature grid
data_path = Path("scientific_ml/outputs/pinn_temperature_grid.csv")

data = np.loadtxt(
    data_path,
    delimiter=",",
    skiprows=1
)

# Separate coordinates and temperature
x = data[:, 0]
y = data[:, 1]
z = data[:, 2]
t = data[:, 3]
temperature = data[:, 4]

print("TEMPERATURE DATA LOADED")
print("Total points:", len(temperature))
print("Temperature range:", temperature.min(), "-", temperature.max(), "K")
print("Fixed time:", np.unique(t))      

# 2D TEMPERATURE HEATMAP

# Select the z-plane closest to 0.5
z_values = np.unique(z)
z_selected = z_values[np.argmin(np.abs(z_values - 0.5))]

mask = np.isclose(z, z_selected)

x_slice = x[mask]
y_slice = y[mask]
temp_slice = temperature[mask]

# Get sorted coordinate values
x_values = np.unique(x_slice)
y_values = np.unique(y_slice)

# Arrange temperatures into a 2D grid
temperature_map = np.empty(
    (len(y_values), len(x_values))
)

for xi, yi, temp in zip(x_slice, y_slice, temp_slice):
    col = np.searchsorted(x_values, xi)
    row = np.searchsorted(y_values, yi)
    temperature_map[row, col] = temp

# Plot heatmap
plt.figure(figsize=(9, 7))

image = plt.imshow(
    temperature_map,
    extent=[
        x_values.min(), x_values.max(),
        y_values.min(), y_values.max()
    ],
    origin="lower",
    cmap="hot",
    aspect="equal"
)

plt.colorbar(image, label="Temperature (K)")

plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.title(f"PINN Temperature Distribution (z={z_selected:.2f}, t=0.5)")

plt.tight_layout()
plt.savefig(
    "scientific_ml/outputs/temperature_heatmap.png",
    dpi=300
)

plt.show()

print("TEMPERATURE HEATMAP GENERATED")
print("Saved: scientific_ml/outputs/temperature_heatmap.png")