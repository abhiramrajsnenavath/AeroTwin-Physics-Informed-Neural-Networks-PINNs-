
import unittest

import numpy as np

from scientific_ml.generate_sensors import (
    NUM_SENSORS,
    NUM_TIME_STEPS,
    generate_observations,
)


class TestSensorGeneration(unittest.TestCase):

    def setUp(self):
        self.data = generate_observations()

    def test_dataset_shape(self):
        self.assertEqual(
            self.data.shape,
            (NUM_SENSORS * NUM_TIME_STEPS, 6)
        )

    def test_all_values_are_finite(self):
        self.assertTrue(np.isfinite(self.data).all())

    def test_sensor_count(self):
        self.assertEqual(
            len(np.unique(self.data[:, 0])),
            NUM_SENSORS
        )

    def test_measurements_per_sensor(self):
        for sensor_id in np.unique(self.data[:, 0]):
            sensor_data = self.data[
                self.data[:, 0] == sensor_id
            ]
            self.assertEqual(len(sensor_data), NUM_TIME_STEPS)

    def test_coordinates_are_in_valid_range(self):
        coordinates = self.data[:, 1:4]
        self.assertTrue(np.all(coordinates >= 0.1))
        self.assertTrue(np.all(coordinates <= 0.9))

    def test_time_range(self):
        times = self.data[:, 4]
        self.assertTrue(np.all(times >= 0.05))
        self.assertTrue(np.all(times <= 1.0))

    def test_reproducibility(self):
        second_run = generate_observations()
        np.testing.assert_array_equal(self.data, second_run)


if __name__ == "__main__":
    unittest.main()
