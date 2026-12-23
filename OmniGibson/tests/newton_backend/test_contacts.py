"""Ordered contact reduction and ray query state."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch as th
import warp as wp

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.physics_backends.newton.contact import ContactSnapshots
from omnigibson.physics_backends.newton_backend import NewtonBackend, _NewtonRigidContactView
from omnigibson.robots.robot import Robot


def test_partial_frame_clamps_contacts_before_computing_offsets():
    backend = NewtonBackend(SimpleNamespace(device="cpu"))
    backend._model = SimpleNamespace(body_count=2, shape_body=wp.array([0, 1], dtype=wp.int32, device="cpu"))
    backend._contact_snaps = ContactSnapshots(
        generation=0,
        body_q=th.empty(3, 2, 7),
        count=th.tensor([3, 0, 1]),  # The first slot only has room for two contacts.
        shape0=th.tensor([[0, 1], [0, 0], [1, 0]]),
        shape1=th.tensor([[1, 0], [0, 0], [0, 1]]),
        force=th.arange(18, dtype=th.float32).view(3, 2, 3),
    )
    views = [_NewtonRigidContactView(backend, [i], [i], [1 - i], [1 - i], 2) for i in (0, 1)]
    backend.read_snapshot_counts()
    result = backend.snapshot_contact_results([2, 0], views, "matrix")
    expected = th.tensor([[-12, -13, -14], [-3, -3, -3]], dtype=th.float32)
    assert th.equal(result[id(views[0])][:, 0, 0], expected)
    assert th.equal(result[id(views[1])][:, 0, 0], -expected)


@pytest.mark.skipif(not th.cuda.is_available() or not gm.USE_NEWTON_STEP_GRAPH, reason="requires CUDA graphs")
def test_contact_graph_rebinds_views_and_preserves_reduction_order():
    with wp.ScopedDevice("cuda:0"):
        backend = NewtonBackend(SimpleNamespace(device="cuda:0"))
        backend._model = SimpleNamespace(body_count=2, shape_body=wp.array([0, 1, -1], dtype=wp.int32))
        rng = th.Generator(device="cuda").manual_seed(25)
        poses = th.randn(2, 2, 7, generator=rng, device="cuda")
        count = th.empty(2, dtype=th.int32, device="cuda")
        backend._contact_snaps = ContactSnapshots(
            generation=0,
            body_q=poses,
            count=count,
            shape0=th.randint(-1, 2, (2, 33), generator=rng, dtype=th.int32, device="cuda"),
            shape1=th.randint(-1, 2, (2, 33), generator=rng, dtype=th.int32, device="cuda"),
            force=th.randn(2, 33, 3, generator=rng, device="cuda"),
        )
        for rows in ([0, 1], [1, 0]):
            view = _NewtonRigidContactView(backend, rows, rows, rows, rows, 33)
            indices = th.tensor(rows, device="cuda")
            bodies = SimpleNamespace(count=2, _body_indices=indices, _refresh_if_stale=lambda: None)
            api = SimpleNamespace(
                _N_STEPS_GPU=object(),
                _CONTACT_VIEW={0: view},
                _RIGID_BODY_VIEW={0: bodies},
                _PENDING_IMPULSES_WP={0: wp.empty((2, 2, 2, 3))},
                _PENDING_NET_FORCES_WP={0: wp.empty((2, 2, 3))},
                _PENDING_TRANSFORMS_WP={0: wp.empty((2, 2, 7))},
            )
            for counts in ([0, 34], [31, 0]):
                count.copy_(th.tensor(counts))
                wp.synchronize()
                assert backend.write_contact_snapshots([0, 1], api)
                wp.synchronize()
                backend.read_snapshot_counts()
                for kind, output in (("matrix", api._PENDING_IMPULSES_WP), ("net", api._PENDING_NET_FORCES_WP)):
                    ref = backend.snapshot_contact_results([0, 1], [view], kind)[id(view)]
                    assert th.equal(wp.to_torch(output[0]).view(th.int32), ref.view(th.int32))
                assert th.equal(wp.to_torch(api._PENDING_TRANSFORMS_WP[0]), poses[:, indices])


def test_empty_grasp_refreshes_query_transforms_without_casting_rays(monkeypatch):
    import newton

    backend = NewtonBackend(SimpleNamespace(device="cpu"))
    monkeypatch.setattr(og, "sim", SimpleNamespace(physics_backend=backend))
    robot = object.__new__(Robot)
    robot._grasping_mode = "assisted"
    monkeypatch.setattr(Robot, "is_manipulation", True)
    monkeypatch.setattr(robot, "_find_gripper_contacts", lambda arm: (set(), {}))
    monkeypatch.setattr(robot, "_gripper_ray_inputs", lambda arm: ([0, 1], None, None, 1))
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
        backend._model = builder.finalize(device="cpu")
        backend._state_0 = backend._model.state()
        backend._body_path_map = {body: "/box/base"}
        poses = backend._state_0.body_q
        assert poses is not None
        for x, hit in ((5.0, False), (1.5, True)):
            poses.assign(np.array([[x, 0, 0, 0, 0, 0, 1]], dtype=np.float32))
            backend._bvh_dirty = True
            assert robot._calculate_in_hand_object("left") is None
            assert not backend._bvh_dirty
            assert backend.raycast_closest([0, 0, 0], [1, 0, 0], 2.0)["hit"] == hit
