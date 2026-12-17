
import torch
from model import TemperaturePINN

# Recreate the model architecture
model = TemperaturePINN()

# Load saved model weights
model_path = "scientific_ml/outputs/temperature_model.pth"

state_dict = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

# Test different input points: x, y, z, t
sample_inputs = torch.tensor([
    [0.5, 0.5, 0.5, 0.0],
    [0.0, 0.5, 0.5, 0.0],
    [0.5, 0.5, 0.5, 1.0]
], dtype=torch.float32)

# Make predictions without training
with torch.no_grad():
    predictions = model(sample_inputs)

    # Convert normalized output back to Kelvin
    predictions = predictions * 500.0 + 300.0

print("SAVED MODEL LOADED SUCCESSFULLY")
print("\nTEMPERATURE PREDICTIONS")

for i, prediction in enumerate(predictions):
    print(f"Point {i + 1}: {prediction.item():.2f} K")
