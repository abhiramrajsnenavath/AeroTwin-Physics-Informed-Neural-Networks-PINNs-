# WEEK 1 - DAY 1 - 14/12/26


import numpy as np


def temperature_field(x, y, z, t, alpha=0.01):
    """
    Calculate temperature using the
    analytical 3D heat conduction solution.
    """

    if alpha <= 0:
        raise ValueError("Alpha must be positive")

    decay = np.exp(-3 * alpha * np.pi**2 * t)

    spatial = (
        np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )

    temperature = 300 + 500 * decay * spatial

    return temperature


if __name__ == "__main__":

    result = temperature_field(
        0.5, 0.5, 0.5, 0.0
    )

    print("AeroTwin Analytical Solution")
    print("Temperature:", result, "K")
