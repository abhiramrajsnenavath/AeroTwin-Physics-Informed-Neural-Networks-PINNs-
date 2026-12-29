import sys
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

from app import app


class TestAeroTwinAPI(unittest.TestCase):

    def test_health_endpoint(self):
        with TestClient(app) as client:
            response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("device", data)
        self.assertIn("available_models", data)

    def test_rejects_coordinates_below_zero(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/predict-field",
                json={
                    "coords": [[-0.1, 0.5, 0.5]],
                    "time": 0.5
             }
            )

        self.assertEqual(response.status_code, 422)


    def test_rejects_coordinates_above_one(self):
        with TestClient(app) as client:
            response = client.post(
             "/api/predict-field",
                json={
                    "coords": [[0.5, 1.1, 0.5]],
                    "time": 0.5
             }
         )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()