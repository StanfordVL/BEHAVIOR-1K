"""Assisted grasping needs both a contact and a ray hit on the same link."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch as th

import omnigibson as og
from omnigibson.prims.rigid_dynamic_prim import RigidDynamicPrim
from omnigibson.robots import robot as robot_module
from omnigibson.robots.robot import GraspingPoint, Robot


def pose(x):
    return th.tensor([x, 0.0, 0.0]), th.tensor([0.0, 0.0, 0.0, 1.0])


@pytest.fixture
def gripper(monkeypatch):
    monkeypatch.setattr(
        og, "sim", SimpleNamespace(device="cpu", physics_backend=SimpleNamespace(prepare_raycast_batch=Mock()))
    )
    monkeypatch.setattr(Robot, "prim_path", "/robot")
    robot = object.__new__(Robot)
    robot._definition = SimpleNamespace(
        manipulation=SimpleNamespace(
            arm_names=["left", "right"],
            supported_end_effector=None,
            assisted_grasp_start_points=None,
            assisted_grasp_end_points=None,
        )
    )
    robot._grasping_mode = "assisted"
    robot._links = {
        name: SimpleNamespace(prim_path=f"/robot/{name}", get_position_orientation=Mock(return_value=pose(x)))
        for name, x in (("a", 1.0), ("b", 2.0))
    }
    robot.finger_links = {"left": list(robot.links.values())}
    robot.eef_links = {"left": robot.links["a"]}
    robot._default_ag_start_points = {"left": [GraspingPoint("a", th.tensor([0.0, y, 0.0])) for y in (1.0, 2.0)]}
    robot._default_ag_end_points = {"left": [GraspingPoint("b", th.tensor([0.0, y, 0.0])) for y in (3.0, 4.0)]}
    robot._find_gripper_contacts = Mock(return_value=(set(), {}))
    rays = Mock(return_value=[{"hit": False}])
    monkeypatch.setattr(robot_module, "raytest_batch", rays)
    return robot, rays


def test_empty_contact_skips_query_but_checks_poses(gripper):
    robot, rays = gripper
    assert robot._calculate_in_hand_object() is None
    robot._find_gripper_contacts.assert_called_once_with(arm="left")
    for link in robot.links.values():
        assert link.get_position_orientation.called
    rays.assert_not_called()
    og.sim.physics_backend.prepare_raycast_batch.assert_called_once_with(4)
    robot._default_ag_start_points["left"] = []
    assert robot._calculate_in_hand_object() is None
    og.sim.physics_backend.prepare_raycast_batch.assert_called_with(0)


def test_backend_without_query_preparation_retains_original_rays(gripper):
    robot, rays = gripper
    og.sim.physics_backend = SimpleNamespace()
    assert robot._calculate_in_hand_object() is None
    rays.assert_called_once()


def test_empty_contact_still_rejects_bad_grasp_points(gripper):
    robot, rays = gripper
    with pytest.raises(KeyError, match="right"):
        robot._calculate_in_hand_object("right")
    robot._default_ag_end_points["right"] = None
    robot._default_ag_start_points["right"] = None
    with pytest.raises(AssertionError, match="assisted_grasp_start_points"):
        robot._calculate_in_hand_object("right")
    robot._default_ag_start_points["right"] = []
    with pytest.raises(AssertionError, match="assisted_grasp_end_points"):
        robot._calculate_in_hand_object("right")
    del robot.links["b"]
    with pytest.raises(KeyError, match="b"):
        robot._calculate_in_hand_object("left")
    robot.links["a"].get_position_orientation.side_effect = AssertionError("invalid orientation")
    with pytest.raises(AssertionError, match="invalid orientation"):
        robot._calculate_in_hand_object()
    rays.assert_not_called()


def test_sticky_does_not_require_rays_or_points(gripper):
    robot, rays = gripper
    robot._grasping_mode = "sticky"
    assert robot._calculate_in_hand_object("right") is None
    rays.assert_not_called()


def test_explicit_ray_queries_still_cast(gripper):
    robot, rays = gripper
    rays.return_value = [{"hit": True, "rigidBody": path} for path in ("/robot/a", "/box/base")]
    assert robot._find_gripper_raycast_collisions() == {"/box/base"}
    rays.assert_called_once()
    starts, ends = rays.call_args.args
    assert th.equal(starts, th.tensor([[1.0, y, 0.0] for y in (1, 2, 1, 2)]))
    assert th.equal(ends, th.tensor([[2.0, y, 0.0] for y in (3, 3, 4, 4)]) + 1e-8)


def test_contact_requires_ray_hit_and_two_fingers_on_same_link(gripper):
    robot, rays = gripper
    link = object.__new__(RigidDynamicPrim)
    link.get_position_orientation = lambda: pose(1.5)
    box = SimpleNamespace(links={"base": link})
    robot._scene = SimpleNamespace(object_registry=lambda key, name, default=None: box if name == "/box" else default)
    robot._scene_assigned = True
    fingers = {"/robot/a"}
    robot._find_gripper_contacts.return_value = ({"/box/base"}, {"/box/base": fingers})
    rays.return_value = [{"hit": True, "rigidBody": "/box/base"}]
    assert robot._calculate_in_hand_object() is None
    fingers.add("/robot/b")
    assert robot._calculate_in_hand_object() == (box, "base")
    rays.return_value = [{"hit": True, "rigidBody": "/box/other"}]
    assert robot._calculate_in_hand_object() is None
    assert rays.call_count == 3


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not th.cuda.is_available(), reason="CUDA required"))],
)
def test_empty_contacts_keep_newton_query_transforms_current(gripper, monkeypatch, device):
    import newton
    import numpy as np
    import warp as wp
    from omnigibson.physics_backends.newton_backend import NewtonBackend
    from omnigibson.utils.sampling_utils import raytest_batch

    robot, _ = gripper
    monkeypatch.setattr(robot_module, "raytest_batch", raytest_batch)
    og.sim.device = device
    backend = og.sim.physics_backend = NewtonBackend(og.sim)
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
        backend._model = builder.finalize(device=device)
        backend._state_0 = backend._model.state()
        backend._body_path_map = {body: "/box/base"}

        def move(x):
            backend._state_0.body_q.assign(np.array([[x, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
            backend._bvh_dirty = True

        move(5.0)
        assert robot._find_gripper_raycast_collisions() == set()
        assert not backend._bvh_dirty
        outside = backend._model.bvh_shape_world_transforms.numpy().copy()
        move(1.5)
        original = robot._default_ag_start_points["left"]
        robot._default_ag_start_points["left"] = []
        assert robot._calculate_in_hand_object() is None
        assert backend._bvh_dirty  # No start points, so the ordinary ray batch is empty too.
        robot._default_ag_start_points["left"] = original
        assert robot._calculate_in_hand_object() is None
        assert not backend._bvh_dirty
        current = backend._model.bvh_shape_world_transforms.numpy().copy()
        assert current.tobytes() != outside.tobytes()
        backend._bvh_dirty = True
        assert robot._find_gripper_raycast_collisions() == {"/box/base"}
        assert current.tobytes() == backend._model.bvh_shape_world_transforms.numpy().tobytes()
        assert not backend._bvh_dirty
        move(5.0)
        assert robot._calculate_in_hand_object() is None
        assert outside.tobytes() == backend._model.bvh_shape_world_transforms.numpy().tobytes()
        assert robot._find_gripper_raycast_collisions() == set()
