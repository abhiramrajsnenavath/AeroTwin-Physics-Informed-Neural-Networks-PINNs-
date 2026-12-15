
import sys
import unittest
from pathlib import Path

import numpy as np

# Locate the scientific_ml folder
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "scientific_ml"))

from generate_dataset import generate_dataset


class TestDatasetGeneration(unittest.TestCase):

    def setUp(self):
        # Generate a fresh dataset before each test
        self.dataset = generate_dataset()

    def test_dataset_shape(self):
        self.assertEqual(self.dataset.shape, (12000, 5))

    def test_dataset_dtype(self):
        self.assertEqual(self.dataset.dtype, np.float32)

    def test_input_values_in_range(self):
        inputs = self.dataset[:, :4]
        self.assertTrue(np.all(inputs >= 0.0))
        self.assertTrue(np.all(inputs <= 1.0))

    def test_all_values_are_finite(self):
        self.assertTrue(np.isfinite(self.dataset).all())

    def test_reproducibility(self):
        first = generate_dataset(seed=42)
        second = generate_dataset(seed=42)
        self.assertTrue(np.array_equal(first, second))

    def test_different_seeds(self):
        first = generate_dataset(seed=42)
        second = generate_dataset(seed=99)
        self.assertFalse(np.array_equal(first, second))


if __name__ == "__main__":
    unittest.main()
