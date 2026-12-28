
from pathlib import Path

import torch
import torch.nn as nn


class Backbone(nn.Module):
    def __init__(self, config):
        super().__init__()

        layers = []
        input_dim = config["in_features"]
        hidden_dim = config["hidden_dim"]
        hidden_layers = config["num_hidden_layers"]

        for _ in range(hidden_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.Tanh())
            input_dim = hidden_dim

        layers.append(
            nn.Linear(hidden_dim, config["out_features"])
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class PINN(nn.Module):
    def __init__(self, config, base_temp, amplitude):
        super().__init__()

        self.backbone = Backbone(config)
        self.base_temp = base_temp
        self.amplitude = amplitude

    def forward(self, x):
        normalized = self.backbone(x)
        return self.base_temp + self.amplitude * normalized


def load_pinn():
    root = Path(__file__).resolve().parent.parent

    checkpoint = (
        root / "scientific_ml" / "outputs"
        / "temperature_pinn_bundle.pt"
    )

    bundle = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model = PINN(
        bundle["model_config"],
        bundle["base_temperature"],
        bundle["temperature_amplitude"]
    )

    model.load_state_dict(bundle["model_state_dict"])
    model.eval()

    return model, bundle
