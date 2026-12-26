
"""
Generate synthetic temperature observations from fixed 3D sensors.

The generated CSV contains noisy measurements for inverse PINN training.
The true thermal diffusivity is used only to simulate the observations.
"""

from pathlib import Path

import numpy as np
import torch

try:
    from scientific_ml.pinn_physics import (
        analytical_temperature,
        DEFAULT_ALPHA,
    )
except ImportError:
    from pinn_physics import (
        analytical_temperature,
        DEFAULT_ALPHA,
    )


TRUE_ALPHA = DEFAULT_ALPHA

NUM_SENSORS = 50
NUM_TIME_STEPS = 10

NOISE_STD = 2.0
RANDOM_SEED = 42

SENSOR_MIN = 0.1
SENSOR_MAX = 0.9

TIME_START = 0.05
TIME_END = 1.0



def generate_sensor_locations(
    num_sensors: int,
    rng: np.random.Generator,
) -> np.ndarray:

    locations = rng.uniform(
        SENSOR_MIN,
        SENSOR_MAX,
        size=(num_sensors, 3),
    )

    return locations



def generate_observations():

    rng = np.random.default_rng(RANDOM_SEED)

    sensor_locations = generate_sensor_locations(
        NUM_SENSORS,
        rng,
    )

    times = np.linspace(
        TIME_START,
        TIME_END,
        NUM_TIME_STEPS,
    )

    rows = []

    for sensor_id, (x, y, z) in enumerate(sensor_locations):

        for t in times:

            coordinates = torch.tensor(
                [[x, y, z, t]],
                dtype=torch.float32,
            )

            with torch.no_grad():
                true_temperature = analytical_temperature(
                    coordinates,
                    alpha=TRUE_ALPHA,
                ).item()

            noise = rng.normal(
                loc=0.0,
                scale=NOISE_STD,
            )

            measured_temperature = true_temperature + noise

            rows.append([
                sensor_id,
                x,
                y,
                z,
                t,
                measured_temperature,
            ])

    return np.asarray(rows, dtype=np.float64)



def main():

    observations = generate_observations()

    output_directory = Path(__file__).resolve().parent / "data"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = output_directory / "sensor_observations.csv"

    header = (
        "sensor_id,x,y,z,t,temperature"
    )

    np.savetxt(
        output_file,
        observations,
        delimiter=",",
        header=header,
        comments="",
        fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f"],
    )

    print("Sensor dataset generated successfully!")
    print(f"Output file: {output_file}")
    print(f"Number of sensors: {NUM_SENSORS}")
    print(f"Time steps per sensor: {NUM_TIME_STEPS}")
    print(f"Total observations: {len(observations)}")
    print(f"Measurement noise standard deviation: {NOISE_STD} K")


if __name__ == "__main__":
    main()
