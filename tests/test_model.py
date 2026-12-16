import sys
import unittest
from pathlib import Path

import torch

#access scientic_ml folder
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root/"scientific_ml"))

from model import TemperaturePINN

class TestTemperatureModel(unittest.TestCase):
    def setUp(self):
        self.model = TemperaturePINN()

    def test_output_shape(self):
        inputs = torch.rand(5,4)
        predictions = self.model(inputs)

        self.assertEqual(predictions.shape, (5,1))
    
    def test_predictions_are_finite(self):
        inputs = torch.rand(5,4)
        predictions = self.model(inputs)

        self.assertTrue(torch.isfinite(predictions).all().item())

    def test_different_batch_sizes(self):
        for batch_size in [1, 10, 100]:
            inputs = torch.rand(batch_size, 4)
            predictions = self.model(inputs)

            self.assertEqual(
                predictions.shape,
                (batch_size, 1)
            )

if __name__ == "__main__":
    unittest.main()