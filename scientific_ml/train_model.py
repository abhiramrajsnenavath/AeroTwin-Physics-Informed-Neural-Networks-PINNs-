import numpy as np 
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

from model import TemperaturePINN

#load synthetic dataset

data = np.loadtxt(
    "data/synthetic_temp.csv",
    delimiter=",",
    skiprows=1,
    dtype=np.float32
)

#seperate inputs and target temp

x = data[:,:4]
y = data[:,4:5]

#splitting into training data
x_train, x_val, y_train, y_val = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42
)

#converting numpy arrays to PyTorch tensors

x_train = torch.from_numpy(x_train)
x_val = torch.from_numpy(x_val)
y_train = torch.from_numpy(y_train)
y_val = torch.from_numpy(y_val)

# Keep original validation temperatures for final evaluation
y_val_actual = y_val.clone()

# Normalize temperature values
y_train = (y_train - 300.0) / 500.0
y_val = (y_val - 300.0) / 500.0

print("DATA PREPARATION COMPLETED00")
print("TRAINING INPUTS: ", x_train.shape)
print("TRAINING TARGETS: ", y_train.shape)
print("VALIDATION INPUTS: ", x_val.shape)
print("VALIDATION TARGETS: ", y_val.shape)

model = TemperaturePINN()   #creation of neural network

criterion = torch.nn.MSELoss()      #defining loss function

#defining optimizer

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("MODEL CREATED")
print("LOSS FUNCTION: MSE")
print("OPTIMIZER: Adam")

#prepare tarining and validation batches
train_dataset = TensorDataset(x_train, y_train)
val_dataset = TensorDataset(x_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size = 64,
    shuffle = True
)

val_loader = DataLoader(
        val_dataset,
        batch_size = 64,
        shuffle = False
)

print("TRAINING BATCHES: ", len(train_loader))
print("VALIDATION LOADER: ", len(val_loader))



# Training configuration
epochs = 100

print("\nSTARTING MODEL TRAINING")

for epoch in range(epochs):

    # Training mode
    model.train()
    total_train_loss = 0.0

    for inputs, targets in train_loader:

        # 1. Clear previous gradients
        optimizer.zero_grad()

        # 2. Predict temperature
        predictions = model(inputs)

        # 3. Calculate prediction error
        loss = criterion(predictions, targets)

        # 4. Calculate gradients
        loss.backward()

        # 5. Update model weights
        optimizer.step()

        total_train_loss += loss.item() * inputs.size(0)

    # Average training loss
    train_loss = total_train_loss / len(train_dataset)

    # Validation mode
    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():

        for inputs, targets in val_loader:

            predictions = model(inputs)
            loss = criterion(predictions, targets)

            total_val_loss += loss.item() * inputs.size(0)

    val_loss = total_val_loss / len(val_dataset)

    # Display progress
    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

print("\nTRAINING COMPLETED")


# Evaluate model predictions
model.eval()

with torch.no_grad():
    sample_inputs = x_val[:5]
    actual_values = y_val_actual[:5]

    predicted_values = model(sample_inputs)

    # Convert normalized predictions back to Kelvin
    predicted_values = predicted_values * 500.0 + 300.0

print("\nSAMPLE PREDICTIONS")

for i in range(5):
    print(
        f"Actual: {actual_values[i].item():.2f} K | "
        f"Predicted: {predicted_values[i].item():.2f} K"
    )

# Calculate evaluation metrics
with torch.no_grad():
    all_predictions = model(x_val)
    all_predictions = all_predictions * 500.0 + 300.0

mae = torch.mean(torch.abs(all_predictions - y_val_actual))
rmse = torch.sqrt(torch.mean((all_predictions - y_val_actual) ** 2))

print("\nMODEL EVALUATION")
print("MAE:", mae.item(), "K")
print("RMSE:", rmse.item(), "K")


# Save trained model
from pathlib import Path

output_dir = Path("scientific_ml/outputs")
output_dir.mkdir(parents=True, exist_ok=True)

model_path = output_dir / "temperature_model.pth"

torch.save(model.state_dict(), model_path)

print("\nMODEL SAVED SUCCESSFULLY")
print("MODEL PATH:", model_path)
