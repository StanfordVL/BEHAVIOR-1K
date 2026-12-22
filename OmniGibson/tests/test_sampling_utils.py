"""Cuboid sampling on analytic surfaces, where the ray hits and the fitted plane are known without a simulator."""

from types import SimpleNamespace

import pytest
import torch as th

import omnigibson as og
from omnigibson.utils import sampling_utils


def test_projection_onto_plane_from_both_sides():
    generator = th.Generator().manual_seed(0)
    normal = th.tensor([1.0, -2.0, 2.0]) / 3.0
    centroid = th.tensor([0.3, -0.2, 1.0])
    on_plane = centroid + th.linalg.cross(th.randn(20, 3, generator=generator), normal.expand(20, 3))
    offsets = th.linspace(-0.05, 0.05, 20)

    projected = sampling_utils.get_projection_onto_plane(on_plane + offsets[:, None] * normal, centroid, normal)

    assert th.allclose(projected, on_plane, atol=1e-5)


@pytest.mark.parametrize("center_height", [-0.02, 0.02])
def test_cuboid_rests_on_fitted_plane(monkeypatch, center_height):
    # Flat ground at z = 0, except for a small dip or bump that only the center ray of the 3x3 grid hits
    def raytest_batch(start_points, end_points, ignore_bodies=None):
        results = []
        for start in start_points:
            height = center_height if th.norm(start[:2]) < 0.05 else 0.0
            position = th.tensor([start[0], start[1], height])
            results.append(
                {"hit": True, "position": position, "normal": th.tensor([0.0, 0.0, 1.0]), "rigidBody": "/World/obj"}
            )
        return results

    monkeypatch.setattr(og, "sim", SimpleNamespace(device="cpu"))
    monkeypatch.setattr(sampling_utils, "raytest_batch", raytest_batch)
    dimensions = th.tensor([0.2, 0.2, 0.1])

    results = sampling_utils.sample_cuboid_on_object(
        obj=None,
        start_points=th.tensor([[[0.0, 0.0, 1.0]]]),
        end_points=th.tensor([[[0.0, 0.0, -1.0]]]),
        cuboid_dimensions=dimensions,
        verify_cuboid_empty=False,
    )

    # The least-squares plane of the 9 hits is horizontal, at their mean height
    cuboid_center = results[0][0]
    assert cuboid_center[2].item() - dimensions[2].item() / 2 == pytest.approx(center_height / 9, abs=1e-4)
