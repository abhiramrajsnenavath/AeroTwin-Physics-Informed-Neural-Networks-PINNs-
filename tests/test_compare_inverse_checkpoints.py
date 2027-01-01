
import numpy as np
import pytest
import torch

from scientific_ml.compare_inverse_checkpoints import (
    create_sensor_split,
    save_comparison,
)


def test_sensor_split_is_reproducible():
    coords = torch.tensor([
        [0.1, 0.2, 0.3, 0.1],
        [0.1, 0.2, 0.3, 0.2],
        [0.4, 0.5, 0.6, 0.1],
        [0.4, 0.5, 0.6, 0.2],
        [0.7, 0.8, 0.9, 0.1],
        [0.7, 0.8, 0.9, 0.2],
        [0.2, 0.3, 0.4, 0.1],
        [0.2, 0.3, 0.4, 0.2],
        [0.3, 0.4, 0.5, 0.1],
        [0.3, 0.4, 0.5, 0.2],
    ])

    first, total = create_sensor_split(coords)
    second, _ = create_sensor_split(coords)

    assert total == 5
    assert np.array_equal(first, second)
    assert len(first) == 2


def test_sensor_split_keeps_locations_together():
    coords = torch.tensor([
        [0.1, 0.2, 0.3, 0.1],
        [0.1, 0.2, 0.3, 0.2],
        [0.4, 0.5, 0.6, 0.1],
        [0.4, 0.5, 0.6, 0.2],
        [0.7, 0.8, 0.9, 0.1],
        [0.7, 0.8, 0.9, 0.2],
        [0.2, 0.3, 0.4, 0.1],
        [0.2, 0.3, 0.4, 0.2],
        [0.3, 0.4, 0.5, 0.1],
        [0.3, 0.4, 0.5, 0.2],
    ])

    indices, _ = create_sensor_split(coords)
    selected = coords[indices]

    for location in torch.unique(selected[:, :3], dim=0):
        matching = torch.all(selected[:, :3] == location, dim=1)
        assert matching.sum().item() == 2


def test_save_comparison_sorts_by_validation_rmse(tmp_path):
    results = [
        {
            "experiment": "second",
            "validation_rmse": 3.0,
        },
        {
            "experiment": "first",
            "validation_rmse": 2.0,
        },
    ]

    report = tmp_path / "comparison.csv"
    ordered = sorted(results, key=lambda item: item["validation_rmse"])

    save_comparison(ordered, report)

    content = report.read_text(encoding="utf-8")

    assert content.index("first") < content.index("second")


def test_save_comparison_rejects_empty_results(tmp_path):
    with pytest.raises(ValueError):
        save_comparison([], tmp_path / "empty.csv")
