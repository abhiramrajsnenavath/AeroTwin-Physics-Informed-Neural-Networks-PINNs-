
import unittest
import torch

from scientific_ml.collocation import generate_collocation_batch


class TestCollocationGeneration(unittest.TestCase):

    def setUp(self):
        self.batch = generate_collocation_batch()

    def test_interior_shape(self):
        self.assertEqual(self.batch.interior.shape, (512, 4))

    def test_initial_shape(self):
        self.assertEqual(self.batch.initial.shape, (256, 4))

    def test_boundary_shape(self):
        self.assertEqual(self.batch.boundary.shape, (256, 4))

    def test_all_values_are_finite(self):
        for points in [
            self.batch.interior,
            self.batch.initial,
            self.batch.boundary,
        ]:
            self.assertTrue(torch.isfinite(points).all())

    def test_points_within_domain(self):
        for points in [
            self.batch.interior,
            self.batch.initial,
            self.batch.boundary,
        ]:
            self.assertTrue(torch.all(points >= 0.0))
            self.assertTrue(torch.all(points <= 1.0))

    def test_initial_time_is_zero(self):
        self.assertTrue(
            torch.all(self.batch.initial[:, 3] == 0.0)
        )

    def test_boundary_covers_all_six_faces(self):
        boundary = self.batch.boundary

        faces = [
            torch.any(boundary[:, axis] == side).item()
            for axis in range(3)
            for side in (0.0, 1.0)
        ]

        self.assertTrue(all(faces))

    def test_reproducibility(self):
        second = generate_collocation_batch()

        torch.testing.assert_close(
            self.batch.interior, second.interior
        )
        torch.testing.assert_close(
            self.batch.initial, second.initial
        )
        torch.testing.assert_close(
            self.batch.boundary, second.boundary
        )


if __name__ == "__main__":
    unittest.main()
