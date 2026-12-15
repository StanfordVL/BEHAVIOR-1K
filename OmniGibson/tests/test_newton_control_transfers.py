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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_control_upload_exact_changes_and_streams(monkeypatch, device):
    """Replaying a packet must never restore stale values in untouched joints."""
    from omnigibson.utils.usd_utils import _ControlUpload, _TargetWrites

    if device == "cuda" and not th.cuda.is_available():
        pytest.skip("requires CUDA")
    transfer = _ControlUpload()
    uploads = []
    stream = [0]
    if device == "cpu":
        # Only substitute the transfer and stream identity. Use real tensor views and merge on both devices.
        monkeypatch.setattr(th.cuda, "current_stream", lambda _: stream[0])
        copy = lambda packet, _: th.from_numpy(packet.copy())
    else:
        copy = transfer._upload

    def record(packet, target):
        uploads.append(len(packet))
        return copy(packet, target)

    monkeypatch.setattr(transfer, "_upload", record)
    saved = []

    def flush(step, col, word, shape=(2, 3)):
        start = th.arange(6, dtype=th.float32, device=device).reshape(shape) + step
        expected = start.cpu().numpy().copy()
        writes = _TargetWrites(start, transfer)
        start.zero_()
        value = np.asarray(word, dtype=np.uint32).view(np.float32)
        writes[0, col] = expected[0, col] = value
        tensor = writes.merged()
        assert writes.merged() is tensor
        saved.append((tensor, expected))

    flush(1, 0, 0)
    flush(2, 0, 0)
    assert len(uploads) == 1
    flush(3, 1, 0)
    flush(4, 1, 0x80000000)
    flush(5, 1, 0x7FC00001)
    flush(6, 1, 0x7FC00001)
    flush(7, 1, 0x7FC00002)
    flush(8, 1, 0x7FC00002, (3, 2))
    assert len(uploads) == 6
    if device == "cpu":
        stream[0] = 1
        flush(9, 1, 0x7FC00002, (3, 2))
    else:
        side = th.cuda.Stream()
        with th.cuda.stream(side):
            flush(9, 1, 0x7FC00002, (3, 2))
        side.synchronize()
    assert uploads == [30] * 7
    for data, ref in saved:
        assert data.cpu().numpy().tobytes() == ref.tobytes()


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires CUDA")
def test_control_upload_repeated_flush():
    from omnigibson.utils.usd_utils import _ControlUpload, _TargetWrites

    transfer = _ControlUpload()
    writes = _TargetWrites(th.zeros((4, 5), device="cuda"), transfer)
    ref = np.zeros((4, 5), dtype=np.float32)
    saved = []
    for i in range(64):
        writes[i % 4, [0, 3]] = ref[i % 4, [0, 3]] = [i, -i]
        writes[i % 4, 3] = ref[i % 4, 3] = i * 3
        saved.append((writes.merged(), ref.copy()))
    for tensor, expected in saved:
        assert tensor.cpu().numpy().tobytes() == expected.tobytes()
