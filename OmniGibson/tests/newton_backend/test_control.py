"""Partial control writes and deferred position-gripper history."""

from unittest.mock import patch

import numpy as np
import pytest
import torch as th

from omnigibson.controllers import controller_base, multi_finger_gripper_controller
from omnigibson.utils import processing_utils
from omnigibson.utils.backend_utils import _ComputeNumpyBackend
from omnigibson.utils.control_cache import ControlUpload, TargetWrites
from omnigibson.utils.usd_utils import ControllableObjectViewAPI


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires CUDA")
def test_reused_commands_preserve_unwritten_joints_and_signed_zero():
    upload = ControlUpload()

    def send(command, other):
        current = th.tensor([[1.0, other]], device="cuda")
        writes = TargetWrites(current, upload)
        writes[0, 0] = command
        current.zero_()
        return writes.merged()

    with patch.object(upload, "_upload", wraps=upload._upload) as copy:
        first = send(0.0, 1.0)
        second = send(0.0, 2.0)
        assert copy.call_count == 1
        third = send(-0.0, 3.0)
        assert copy.call_count == 2
        stream = th.cuda.Stream()
        with th.cuda.stream(stream):
            fourth = send(-0.0, 4.0)
        stream.synchronize()
        assert copy.call_count == 3
    expected = th.tensor([[0.0, 1.0], [0.0, 2.0], [-0.0, 3.0], [-0.0, 4.0]])
    actual = th.cat([first, second, third, fourth]).cpu()
    assert th.equal(actual.view(th.int32), expected.view(th.int32))


def test_deferred_gripper_history_matches_eager_after_ring_wrap(monkeypatch):
    for module in (controller_base, multi_finger_gripper_controller, processing_utils):
        monkeypatch.setattr(module, "cb", _ComputeNumpyBackend)
    limits = {"position": (-th.ones(2), th.ones(2)), "has_limit": [True, True]}

    def controller():
        group = multi_finger_gripper_controller.MultiFingerGripperController(
            120, "position", limits, [0, 1], mode="binary"
        )
        group.add_member("gripper")
        return group

    eager, deferred = controller(), controller()
    monkeypatch.setattr(ControllableObjectViewAPI, "get_member_view_indices", lambda *_: [0])
    monkeypatch.setattr(ControllableObjectViewAPI, "get_all_joint_positions", lambda *_: current)
    monkeypatch.setattr(
        ControllableObjectViewAPI, "get_all_joint_velocities", lambda *a, **kw: (current - previous) / dt
    )
    monkeypatch.setattr(ControllableObjectViewAPI, "pending_joint_history", lambda *_: history)

    rng = np.random.default_rng(542)
    current = np.zeros((1, 2), dtype=np.float32)
    assert eager._vel_filter is not None
    for i in range(2 * eager._vel_filter.filter_width + 1):
        previous, current = current, rng.standard_normal((1, 2), dtype=np.float32)
        dt = 1 / (60 + i % 3)
        goals = {"target": np.ones((1, 1), dtype=np.float32)}
        history = None
        expected = eager.compute_control(goals)
        history = (th.from_numpy(current), th.from_numpy(previous), dt)
        actual = deferred.compute_control(goals)
        np.testing.assert_array_equal(actual, expected)
    assert eager._is_grasping == deferred._is_grasping
    for field in ("past_samples", "current_idx", "fully_filled"):
        np.testing.assert_array_equal(getattr(eager._vel_filter, field), getattr(deferred._vel_filter, field))
