
"""
Generate synthetic temperature observations for inverse PINN training.

Uses the existing analytical heat-equation solution and adds
controlled measurement noise to simulate sensor readings.
"""

from pathlib import Path

import numpy as np

from scientific_ml.analytical_solution import temperature_field


# Physical configuration
TRUE_ALPHA = 0.01

# Sensor configuration
NUM_SENSORS = 50
NUM_TIME_STEPS = 10

# Measurement configuration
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
    """Generate fixed random 3D sensor positions."""

    return rng.uniform(
        SENSOR_MIN,
        SENSOR_MAX,
        size=(num_sensors, 3),
    )


def generate_observations() -> np.ndarray:
    """Generate noisy temperature readings for all sensors."""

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

            # Calculate theoretical temperature using known alpha
            true_temperature = temperature_field(
                x, y, z, t,
                alpha=TRUE_ALPHA,
            )

            # Simulate measurement noise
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

    observations = np.asarray(rows, dtype=np.float64)

    if observations.shape != (NUM_SENSORS * NUM_TIME_STEPS, 6):
        raise ValueError("Unexpected sensor dataset shape")

    if not np.isfinite(observations).all():
        raise ValueError("Dataset contains non-finite values")

    return observations


def main():

    observations = generate_observations()

    output_directory = Path(__file__).resolve().parent / "data"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = output_directory / "sensor_observations.csv"

    np.savetxt(
        output_file,
        observations,
        delimiter=",",
        header="sensor_id,x,y,z,t,temperature",
        comments="",
        fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f"],
    )

    print("Sensor dataset generated successfully!")
    print(f"Output: {output_file}")
    print(f"Sensors: {NUM_SENSORS}")
    print(f"Time steps per sensor: {NUM_TIME_STEPS}")
    print(f"Total observations: {len(observations)}")
    print(f"Noise standard deviation: {NOISE_STD} K")


if __name__ == "__main__":
    main()
