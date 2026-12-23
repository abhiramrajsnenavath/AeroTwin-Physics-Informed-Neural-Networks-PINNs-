
import pandas as pd
import plotly.graph_objects as go

# Load generated PINN temperature grid
data = pd.read_csv(
    "scientific_ml/outputs/pinn_temperature_grid.csv"
)

print("DATA LOADED")
print("Columns:", data.columns.tolist())

# Identify temperature column
temperature_column = next(
    (c for c in ["temperature", "predicted_temperature", "T"]
     if c in data.columns),
    None
)

if temperature_column is None:
    raise ValueError("Temperature column not found. Check CSV columns.")

# Create interactive 3D temperature volume
fig = go.Figure(data=go.Volume(
    x=data["x"],
    y=data["y"],
    z=data["z"],
    value=data[temperature_column],
    isomin=float(data[temperature_column].min()),
    isomax=float(data[temperature_column].max()),
    opacity=0.12,
    surface_count=20,
    colorscale="Hot",
    colorbar=dict(title="Temperature (K)")
))

fig.update_layout(
    title="AeroTwin - 3D PINN Temperature Distribution",
    scene=dict(
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        zaxis_title="Z Coordinate",
        aspectmode="cube"
    ),
    width=1000,
    height=800
)

# Save interactive visualization
fig.write_html(
    "scientific_ml/outputs/temperature_3d.html"
)

fig.show()

print("3D TEMPERATURE VISUALIZATION GENERATED")
print("Saved: scientific_ml/outputs/temperature_3d.html")
