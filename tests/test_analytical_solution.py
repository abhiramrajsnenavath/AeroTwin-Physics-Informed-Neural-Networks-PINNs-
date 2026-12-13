
import unittest
from scientific_ml.analytical_solution import temperature_field


class TestAnalyticalSolution(unittest.TestCase):

    def test_boundary_temperature(self):
        result = temperature_field(0, 0.5, 0.5, 0)
        self.assertAlmostEqual(result, 300.0)

    def test_initial_centre_temperature(self):
        result = temperature_field(0.5, 0.5, 0.5, 0)
        self.assertAlmostEqual(result, 800.0)

    def test_temperature_decreases_over_time(self):
        initial = temperature_field(0.5, 0.5, 0.5, 0)
        later = temperature_field(0.5, 0.5, 0.5, 1)
        self.assertLess(later, initial)


if __name__ == "__main__":
    unittest.main()
