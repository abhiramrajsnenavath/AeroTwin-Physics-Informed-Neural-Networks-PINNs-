import torch

from scientific_ml.collocation_lhs_improved import (
    generate_collocation_batch,
)


def test_collocation_batch_shapes():
    batch = generate_collocation_batch(
        n_interior=512,
        n_initial=256,
        n_boundary=256,
        seed=42,
    )

    assert batch.interior.shape == (512, 4)
    assert batch.initial.shape == (256, 4)
    assert batch.boundary.shape == (256, 4)


def test_all_points_are_within_domain():
    batch = generate_collocation_batch(seed=42)

    for points in (batch.interior, batch.initial, batch.boundary):
        assert torch.all(points >= 0.0)
        assert torch.all(points <= 1.0)


def test_initial_points_have_zero_time():
    batch = generate_collocation_batch(seed=42)

    assert torch.all(batch.initial[:, 3] == 0.0)


def test_boundary_points_cover_all_six_faces():
    batch = generate_collocation_batch(seed=42)
    boundary = batch.boundary

    assert torch.any(boundary[:, 0] == 0.0)
    assert torch.any(boundary[:, 0] == 1.0)
    assert torch.any(boundary[:, 1] == 0.0)
    assert torch.any(boundary[:, 1] == 1.0)
    assert torch.any(boundary[:, 2] == 0.0)
    assert torch.any(boundary[:, 2] == 1.0)


def test_boundary_face_distribution_is_balanced():
    batch = generate_collocation_batch(n_boundary=256, seed=42)
    boundary = batch.boundary

    counts = [
        (boundary[:, 0] == 0.0).sum().item(),
        (boundary[:, 0] == 1.0).sum().item(),
        (boundary[:, 1] == 0.0).sum().item(),
        (boundary[:, 1] == 1.0).sum().item(),
        (boundary[:, 2] == 0.0).sum().item(),
        (boundary[:, 2] == 1.0).sum().item(),
    ]

    assert counts == [43, 43, 43, 43, 42, 42]


def test_sampling_is_reproducible():
    batch1 = generate_collocation_batch(seed=42)
    batch2 = generate_collocation_batch(seed=42)

    assert torch.equal(batch1.interior, batch2.interior)
    assert torch.equal(batch1.initial, batch2.initial)
    assert torch.equal(batch1.boundary, batch2.boundary)