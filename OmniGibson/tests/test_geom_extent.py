"""Local geometry bounds should agree with the indexed reduction during import."""

from types import SimpleNamespace

import pytest
import torch as th

from omnigibson.usd import geometry as geom_prim
from omnigibson.usd.handles import GeomPrim


@pytest.fixture(autouse=True)
def stopped_newton(monkeypatch):
    monkeypatch.setattr(geom_prim, "gm", SimpleNamespace(PHYSICS_BACKEND="newton"))
    monkeypatch.setattr(geom_prim.og, "sim", SimpleNamespace(is_stopped=lambda: True))


def geometry(points):
    mesh = object.__new__(GeomPrim)
    # Seed the cached property without constructing a USD stage.
    vars(mesh)["points_and_faces"] = (points, th.empty((0, 3), dtype=th.int))
    return mesh


@pytest.mark.parametrize("count", [1, 3, 8, 60, 1024])
def test_local_extent(count):
    points = th.randn(count, 3, generator=th.Generator().manual_seed(19))
    mesh = geometry(points)
    expected = th.max(points, dim=0).values - th.min(points, dim=0).values
    actual = mesh.extent
    assert mesh.extent is actual
    assert actual.numpy().tobytes() == expected.numpy().tobytes()


def test_local_extent_limits():
    for points in (
        th.tensor([[0.0, -0.0, -1.0], [-0.0, 0.0, -1.0]]),
        th.tensor([[1e-5, 1e-7, 1.0], [0.0, 0.0, 0.0]]),
        th.tensor([[float("inf"), 0, float("nan")], [1.0, 2.0, 3.0]]),
    ):
        expected = th.max(points, dim=0).values - th.min(points, dim=0).values
        assert geometry(points).extent.numpy().tobytes() == expected.numpy().tobytes()
    with pytest.raises(IndexError):
        _ = geometry(th.empty(0, 3)).extent


def test_first_index_gradient_on_ties():
    points = th.tensor([[1.0] * 3, [1.0] * 3, [-1.0] * 3], requires_grad=True)
    geometry(points).extent.sum().backward()
    assert points.grad is not None
    assert th.equal(points.grad, th.tensor([[1.0] * 3, [0.0] * 3, [-1.0] * 3]))


@pytest.mark.parametrize("backend,stopped", [("newton", False), ("physx", True), ("newton", None)])
def test_existing_reduction_outside_stopped_newton(monkeypatch, backend, stopped):
    geom_prim.gm.PHYSICS_BACKEND = backend
    geom_prim.og.sim = None if stopped is None else SimpleNamespace(is_stopped=lambda: stopped)
    points = th.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    monkeypatch.setattr(points, "amax", lambda **kwargs: pytest.fail("unexpected import reduction"))
    assert th.equal(geometry(points).extent, th.tensor([2.0, 2.0, 2.0]))
