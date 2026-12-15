"""Check batched control transfers and per-environment diagnostics against scalar indexing."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch as th


@pytest.mark.parametrize("count", [1, 4, 32])
def test_per_env_info(monkeypatch, count):
    import omnigibson as og
    from omnigibson.tasks.task_base import BaseTask

    monkeypatch.setattr(og, "sim", SimpleNamespace(device="cpu"))
    task = SimpleNamespace(_num_envs=count, _termination_conditions={}, _reward_functions={})
    source = th.arange(2 * count)[::2] // 2
    infos = [{"prior": i} for i in range(count)]
    empty, info = BaseTask._step_termination(task, None, None, infos)
    assert not empty.any() and all(x["success"] is False for x in info)
    done = source % 2 == 0
    fail = source % 3 == 1
    a = (source.float() / 7.0) - 0.5
    b = source.float() * -0.0
    task._termination_conditions = {
        "goal": SimpleNamespace(step=lambda *_: (done, done)),
        "timeout": SimpleNamespace(step=lambda *_: (fail, th.zeros_like(fail))),
    }
    task._reward_functions = {
        "first": SimpleNamespace(step=lambda *_: (a, list(range(count)))),
        "second": SimpleNamespace(step=lambda *_: (b, [None] * count)),
    }
    dones, info = BaseTask._step_termination(task, None, None, infos)
    rewards, info = BaseTask._step_reward(task, None, None, info)
    assert th.equal(dones, done | fail)
    assert th.equal(rewards.view(th.int32), (a + b).view(th.int32))
    assert info is infos
    for i, item in enumerate(info):
        assert item == {
            "prior": i,
            "termination_conditions": {
                "goal": {"done": done[i].item(), "success": done[i].item()},
                "timeout": {"done": fail[i].item(), "success": False},
            },
            "success": done[i].item(),
            "first": i,
            "second": None,
            "reward_breakdown": {"first": a[i].item(), "second": b[i].item()},
        }
        assert item["success"] is done[i].item()
        assert np.signbit(item["reward_breakdown"]["second"])


def test_target_scatter_rows():
    from omnigibson.physics_backends.newton_backend import _NewtonBatchArticulationView

    view = _NewtonBatchArticulationView.__new__(_NewtonBatchArticulationView)
    view._dof_idx_cache = {}
    view._rows_tensor_cache = {}
    idx = th.tensor([[7, 2], [1, 9], [5, 0]])
    view._handles = [SimpleNamespace(_global_qd_idx=row) for row in idx]
    for rows in ([0, 1, 2], [2, 0], [], [1], [2, 0, 1]):
        target = th.full((10,), -1.0)
        ref = target.clone()
        data = th.arange(6, dtype=th.float32).reshape(3, 2)
        for row in rows:
            ref[idx[row]] = data[row]
        view._scatter_dof(target, data, th.tensor(rows, dtype=th.int32))
        assert th.equal(ref, target)


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires CUDA and pinned buffers")
def test_target_repeated_flush_and_partial_overwrite():
    from omnigibson.utils.usd_utils import _TargetWrites

    start = th.arange(12, device="cuda", dtype=th.float32).reshape(3, 4)
    expected = start.cpu().numpy().copy()
    writes = _TargetWrites(start)
    start.zero_()
    snapshots = []
    for i in range(10):
        row, cols = i % 3, [i % 4, (i + 2) % 4]
        writes[row, cols] = expected[row, cols] = (i, -i)
        snapshots.append((writes.merged(), expected.copy()))
        snapshots.append((writes.merged(), expected.copy()))
    for tensor, ref in snapshots:
        assert tensor.cpu().numpy().tobytes() == ref.tobytes()


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires CUDA")
def test_action_slices(monkeypatch):
    from omnigibson.controllers.controller_view import ControllerView
    from omnigibson.macros import gm
    from omnigibson.robots.robot import Robot
    from omnigibson.utils.backend_utils import _compute_backend

    if not gm.USE_NUMPY_CONTROLLER_BACKEND:
        pytest.skip("requires numpy controllers")
    parts = []
    monkeypatch.setattr(_compute_backend, "from_torch", lambda x: x.cpu().numpy())
    groups = {
        key: SimpleNamespace(command_dim=n, update_goal=lambda idx, x: parts.append((idx, x)))
        for key, n in (("arm", 3), ("base", 2), ("gripper", 1))
    }
    monkeypatch.setattr(ControllerView, "_controller_groups", groups)
    robot = SimpleNamespace(
        is_holonomic_base=False,
        _action_type="continuous",
        action_dim=6,
        _controllers={k: (k, i) for i, k in enumerate(groups)},
    )
    action = th.arange(12, dtype=th.float32, device="cuda")[::2]
    Robot.apply_action(robot, action)
    assert robot._last_action is action
    assert [i for i, _ in parts] == [0, 1, 2]
    assert [len(x) for _, x in parts] == [3, 2, 1]
    assert np.array_equal(np.concatenate([x for _, x in parts]), action.cpu().numpy())
