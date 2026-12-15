"""Numerical regression tests for contact snapshots and position gripper history."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch as th
import warp as wp

from omnigibson.utils.usd_utils import RigidContactAPIImpl


def test_contact_pairs_recover_original_paths():
    api = RigidContactAPIImpl()
    api._PATH_TO_ROW_IDX = {0: {"a": 0, "b": 1, "c": 2}}
    api._PATH_TO_COL_IDX = {0: {"w": 0, "x": 1, "y": 2, "z": 3}}
    api._ROW_IDX_TO_PATH = {0: list("abc")}
    api._COL_IDX_TO_PATH = {0: list("wxyz")}
    api._CONTACT_MATRIX = {0: th.tensor([[0, 1, 0, 1], [0, 1, 0, 0], [1, 0, 1, 0]], dtype=th.bool)}
    api._CURRENT_CONTACT_MATRIX = {0: th.zeros((3, 4), dtype=th.bool)}
    rows = th.tensor([2, 0, 2])
    assert api.get_contact_pairs(0, rows, th.tensor([-1, 2]), False) == {("c", "y"), ("a", "z")}
    assert api.get_contact_pairs(0, {"b", "missing"}, None, False) == {("b", "x")}
    assert not api.get_contact_pairs(0, rows, None, True)
    assert not api.get_contact_pairs(0, set(), {"x"}, False)
    assert not api.get_contact_pairs(0, {"c"}, set(), False)


@pytest.fixture
def cuda_device():
    if not th.cuda.is_available():
        pytest.skip("requires CUDA")
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        yield th.device("cuda:0")


def test_snapshot_replay_matches_torch(cuda_device):
    from omnigibson.macros import gm
    from omnigibson.physics_backends.newton_backend import NewtonBackend, _NewtonRigidContactView

    if not gm.USE_NEWTON_STEP_GRAPH:
        pytest.skip("Newton graphs disabled")

    b = NewtonBackend.__new__(NewtonBackend)
    b.sim = SimpleNamespace(device=cuda_device)
    b._contact_group_cache = {}
    bodies = th.tensor([0, 1, 0, 2, -1], dtype=th.int32, device=cuda_device)
    b._model = SimpleNamespace(device=wp.get_device(), body_count=3, shape_body=wp.from_torch(bodies))
    gen = th.Generator(device=cuda_device).manual_seed(25)
    snap = b._contact_snaps = dict(
        n_slots=3,
        body_q=th.randn((3, 3, 7), device=cuda_device, generator=gen),
        count=th.tensor([0, 31, 129], dtype=th.int32, device=cuda_device),
        shape0=th.randint(-1, 5, (3, 129), dtype=th.int32, device=cuda_device, generator=gen),
        shape1=th.randint(-1, 5, (3, 129), dtype=th.int32, device=cuda_device, generator=gen),
        force=th.randn((3, 129, 3), device=cuda_device, generator=gen),
    )
    # Recreate views without replacing the Newton model. Graph pointers must be refreshed.
    for rows in ([1, 0], [2, 1, 0]):
        cols = [0, 2, -1, 1]
        view = _NewtonRigidContactView(b, rows, rows, cols, cols, 129)
        idx = th.tensor(rows, device=cuda_device)
        api = SimpleNamespace(
            _N_STEPS_GPU=object(),
            _CONTACT_VIEW={0: view},
            _RIGID_BODY_VIEW={0: SimpleNamespace(count=len(rows), _body_indices=idx, _refresh_if_stale=lambda: None)},
            _PENDING_IMPULSES_WP={0: wp.empty((3, len(rows), len(cols), 3))},
            _PENDING_NET_FORCES_WP={0: wp.empty((3, len(rows), 3))},
            _PENDING_TRANSFORMS_WP={0: wp.empty((3, len(rows), 7))},
        )
        assert not b.write_contact_snapshots([0], api)
        for counts in ([0, 31, 129], [98, 1, 0], [0, 0, 0]):
            snap["count"].copy_(th.tensor(counts))
            wp.synchronize()
            assert b.write_contact_snapshots([0, 1, 2], api)
            wp.synchronize()
            b.read_snapshot_counts()
            for kind, output in (("matrix", api._PENDING_IMPULSES_WP), ("net", api._PENDING_NET_FORCES_WP)):
                ref = b.snapshot_contact_results([0, 1, 2], [view], kind)[id(view)]
                assert th.equal(wp.to_torch(output[0]).view(th.int32), ref.view(th.int32))
            assert th.equal(wp.to_torch(api._PENDING_TRANSFORMS_WP[0]), snap["body_q"][:, idx])


def test_position_gripper_matches_eager_history(monkeypatch, cuda_device):
    """A delayed read must preserve the cursor and all samples even after whole turns of the ring."""
    from omnigibson.controllers.multi_finger_gripper_controller import MultiFingerGripperController
    from omnigibson.utils.backend_utils import _ComputeNumpyBackend, _compute_backend
    from omnigibson.utils.usd_utils import ControllableObjectViewAPI as views

    for name, method in vars(_ComputeNumpyBackend).items():
        if not name.startswith("__"):
            monkeypatch.setattr(_compute_backend, name, method, raising=False)
    limits = {"position": (-th.ones(5), th.ones(5)), "has_limit": [True] * 5}

    def make():
        group = MultiFingerGripperController(120, "position", limits, [1, 3], mode="binary")
        group.add_member("left")
        group.add_member("right")
        return group

    eager, deferred = make(), make()
    monkeypatch.setattr(views, "get_member_view_indices", lambda *_: [1, 0])
    monkeypatch.setattr(views, "get_all_joint_positions", lambda *_: cur)
    monkeypatch.setattr(views, "get_all_joint_velocities", lambda *a, **kw: (cur - prev) / dt)
    monkeypatch.setattr(views, "pending_joint_history", lambda *_: history)
    rng = np.random.default_rng(542)
    cur = np.zeros((2, 5), dtype=np.float32)
    for t in range(62):
        prev = cur
        dt = 1 / (60 + t % 3)
        cur = prev.copy() if t % 12 < 6 else rng.standard_normal((2, 5)).astype(np.float32)
        goals = {"target": rng.standard_normal((2, 1)).astype(np.float32)}
        history = None
        ref = eager.compute_control(goals)
        history = (th.as_tensor(cur, device=cuda_device), prev if t % 2 else th.as_tensor(prev, device=cuda_device), dt)
        out = deferred.compute_control(goals)
        assert ref.tobytes() == out.tobytes()
        out.fill(100.0)
        if t == 23:
            eager.reset(1)
            deferred.reset(1)
        if t in (1, 23, 31, 61):
            assert eager._is_grasping == deferred._is_grasping
            for field in ("past_samples", "current_idx", "fully_filled"):
                assert getattr(eager._vel_filter, field).tobytes() == getattr(deferred._vel_filter, field).tobytes()
