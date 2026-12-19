"""
Tests for assisted-grasping (AG) state serialization.

Covers:
  - dict roundtrip  (dump_state / load_state)
  - tensor roundtrip (dump_state serialized=True / load_state serialized=True)
  - single-arm grasps (left and right tested individually) and both-arms grasps
  - backwards compatibility: tensors that predate AG serialization (no magic sentinel) load cleanly
  - expected-value check: AG block in serialized tensor matches known hand-crafted params
"""

import os

import pytest
import torch as th

import omnigibson as og
from omnigibson.robots.robot import _AG_MAGIC, _AG_STATE_SIZE
from omnigibson.macros import gm
import omnigibson.utils.transform_utils as T

gm.ENABLE_OBJECT_STATES = True
gm.USE_GPU_DYNAMICS = True
gm.ENABLE_TRANSITION_RULES = False

# Deterministic frame params — different per arm so an accidental swap would be detectable.
_LEFT_FRAME = {
    "parent_frame_pos": th.tensor([0.1, 0.0, 0.0]),
    "parent_frame_orn": th.tensor([0.0, 0.0, 0.0, 1.0]),
    "child_frame_pos": th.tensor([0.0, 0.0, 0.05]),
    "child_frame_orn": th.tensor([0.0, 0.0, 0.0, 1.0]),
    "joint_type": "FixedJoint",
}
_RIGHT_FRAME = {
    "parent_frame_pos": th.tensor([0.2, 0.0, 0.0]),
    "parent_frame_orn": th.tensor([0.0, 0.0, 0.0, 1.0]),
    "child_frame_pos": th.tensor([0.0, 0.0, 0.07]),
    "child_frame_orn": th.tensor([0.0, 0.0, 0.0, 1.0]),
    "joint_type": "FixedJoint",
}

# Per-block element count in the serialized tensor: magic + arm_idx + payload
_AG_BLOCK_LEN = 2 + _AG_STATE_SIZE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _force_ag_grasp(robot, arm, target_obj, frame_params):
    """Create an AG joint on `arm` with deterministic hand-crafted params."""
    target_link_name = sorted(target_obj.links.keys())[0]
    frame_params = {k: v.to(og.sim.device) if isinstance(v, th.Tensor) else v for k, v in frame_params.items()}
    constraint_params = {
        "target_obj": target_obj,
        "target_link_name": target_link_name,
        **frame_params,
    }
    robot._create_assisted_grasp_joint(arm, constraint_params)
    return constraint_params


def _assert_ag_restored(robot, arm, original_params, target_obj):
    restored = robot._ag_obj_constraint_params[arm]
    assert restored is not None, f"AG constraint was not restored on arm {arm}"
    assert restored["target_obj"] is target_obj
    assert restored["target_link_name"] == original_params["target_link_name"]
    assert th.allclose(restored["parent_frame_pos"], original_params["parent_frame_pos"], atol=1e-5)
    assert th.allclose(restored["parent_frame_orn"], original_params["parent_frame_orn"], atol=1e-5)
    assert th.allclose(restored["child_frame_pos"], original_params["child_frame_pos"], atol=1e-5)
    assert th.allclose(restored["child_frame_orn"], original_params["child_frame_orn"], atol=1e-5)
    assert restored["joint_type"] == original_params["joint_type"]


def _release_and_flush(robot, *arms):
    for arm in arms:
        robot.release_grasp_immediately(arm=arm)
        assert robot._ag_obj_constraint_params[arm] is None
    # Step to flush the prim deletion and rebuild physics handles; without this,
    # SynchronizeToFabric() in editing_usd.__exit__ fires USD notices while the
    # guard is inactive and leaves a deferred error that breaks the next load_state.
    og.sim.step()


# ---------------------------------------------------------------------------
# Dict-path roundtrip tests
# ---------------------------------------------------------------------------


def test_ag_dict_no_grasp(env, assisted_robot):
    """No active grasp: dump/load leaves all arms ungrasped."""
    state = og.sim.dump_state()
    og.sim.load_state(state)
    for arm in assisted_robot.arm_names:
        assert assisted_robot._ag_obj_constraint_params[arm] is None


@pytest.mark.parametrize("arm_name,frame_params", [("left", _LEFT_FRAME), ("right", _RIGHT_FRAME)])
def test_ag_dict_single_arm(env, assisted_robot, apple, arm_name, frame_params):
    """dict roundtrip for a single-arm grasp, tested individually for each arm."""
    params = _force_ag_grasp(assisted_robot, arm_name, apple, frame_params)

    state = og.sim.dump_state()
    _release_and_flush(assisted_robot, arm_name)

    og.sim.load_state(state)
    _assert_ag_restored(assisted_robot, arm_name, params, apple)
    other_arm = "right" if arm_name == "left" else "left"
    assert assisted_robot._ag_obj_constraint_params[other_arm] is None


def test_ag_dict_both_arms(env, assisted_robot, apple, bowl):
    """dict roundtrip with both arms grasping different objects."""
    left_params = _force_ag_grasp(assisted_robot, "left", apple, _LEFT_FRAME)
    right_params = _force_ag_grasp(assisted_robot, "right", bowl, _RIGHT_FRAME)

    state = og.sim.dump_state()
    _release_and_flush(assisted_robot, "left", "right")

    og.sim.load_state(state)
    _assert_ag_restored(assisted_robot, "left", left_params, apple)
    _assert_ag_restored(assisted_robot, "right", right_params, bowl)


# ---------------------------------------------------------------------------
# Tensor-path roundtrip tests (serialized=True)
# ---------------------------------------------------------------------------


def test_ag_tensor_no_grasp(env, assisted_robot):
    """No active grasp: serialized dump/load leaves all arms ungrasped."""
    state = og.sim.dump_state(serialized=True)
    og.sim.load_state(state, serialized=True)
    for arm in assisted_robot.arm_names:
        assert assisted_robot._ag_obj_constraint_params[arm] is None


@pytest.mark.parametrize("arm_name,frame_params", [("left", _LEFT_FRAME), ("right", _RIGHT_FRAME)])
def test_ag_tensor_single_arm(env, assisted_robot, apple, arm_name, frame_params):
    """Tensor roundtrip for a single-arm grasp, tested individually for each arm."""
    params = _force_ag_grasp(assisted_robot, arm_name, apple, frame_params)

    state = og.sim.dump_state(serialized=True)
    _release_and_flush(assisted_robot, arm_name)

    og.sim.load_state(state, serialized=True)
    _assert_ag_restored(assisted_robot, arm_name, params, apple)
    other_arm = "right" if arm_name == "left" else "left"
    assert assisted_robot._ag_obj_constraint_params[other_arm] is None


def test_ag_tensor_both_arms(env, assisted_robot, apple, bowl):
    """Tensor roundtrip with both arms grasping different objects."""
    left_params = _force_ag_grasp(assisted_robot, "left", apple, _LEFT_FRAME)
    right_params = _force_ag_grasp(assisted_robot, "right", bowl, _RIGHT_FRAME)

    state = og.sim.dump_state(serialized=True)
    _release_and_flush(assisted_robot, "left", "right")

    og.sim.load_state(state, serialized=True)
    _assert_ag_restored(assisted_robot, "left", left_params, apple)
    _assert_ag_restored(assisted_robot, "right", right_params, bowl)


# ---------------------------------------------------------------------------
# Backwards-compatibility test
# ---------------------------------------------------------------------------


def test_ag_tensor_backwards_compat(env, assisted_robot, apple):
    """
    A tensor that predates AG serialization (no magic sentinel) deserializes cleanly
    with no grasp restored and no under/over-read.

    We simulate an old recording by serializing with a grasp active, then stripping
    the AG block at the tail, and re-running deserialize directly.
    """
    _force_ag_grasp(assisted_robot, "left", apple, _LEFT_FRAME)

    robot_state = assisted_robot._dump_state()
    full_tensor = assisted_robot.serialize(robot_state)

    # One grasping arm = one block = magic + arm_idx + _AG_STATE_SIZE payload
    assert full_tensor[-_AG_BLOCK_LEN].item() == _AG_MAGIC, "Expected AG magic at tail of serialized state"
    old_tensor = full_tensor[:-_AG_BLOCK_LEN]

    state_dict, idx = assisted_robot.deserialize(old_tensor)

    assert idx == len(old_tensor), f"deserialize consumed {idx} of {len(old_tensor)} elements"
    assert state_dict.get("ag_obj_constraint_params", {}) == {}


# ---------------------------------------------------------------------------
# Expected-value checks for the serialized AG block layout
# ---------------------------------------------------------------------------


def test_ag_serialized_block_right_arm_only(env, assisted_robot, apple):
    """
    A right-arm-only grasp produces exactly one block whose arm_idx == 1.
    This validates that arm_idx sits immediately after _AG_MAGIC and that no
    zero-padding is emitted for the non-grasping (left) arm.
    """
    _force_ag_grasp(assisted_robot, "right", apple, _RIGHT_FRAME)
    serialized = assisted_robot.serialize(assisted_robot._dump_state())

    ag_block = serialized[-_AG_BLOCK_LEN:]
    expected = th.tensor(
        [
            _AG_MAGIC,
            1.0,  # arm_idx — "right" is index 1 in r1pro's arm_names
            float(apple.uuid),
            0.0,  # link_idx (first sorted link)
            0.2,
            0.0,
            0.0,  # parent_frame_pos
            0.0,
            0.0,
            0.0,
            1.0,  # parent_frame_orn
            0.0,
            0.0,
            0.07,  # child_frame_pos
            0.0,
            0.0,
            0.0,
            1.0,  # child_frame_orn
            0.0,  # joint_type: FixedJoint
        ],
        device=ag_block.device,
    )
    assert th.allclose(ag_block, expected, atol=1e-6), (
        f"AG block mismatch.\n  actual:   {ag_block.tolist()}\n  expected: {expected.tolist()}"
    )


def test_ag_serialized_block_both_arms_layout(env, assisted_robot, apple, bowl):
    """
    Both-arms grasp emits two sequential magic-prefixed blocks in arm_names order
    (r1pro: left then right), each containing the correct arm_idx and uuid.
    """
    _force_ag_grasp(assisted_robot, "left", apple, _LEFT_FRAME)
    _force_ag_grasp(assisted_robot, "right", bowl, _RIGHT_FRAME)
    serialized = assisted_robot.serialize(assisted_robot._dump_state())

    blocks = serialized[-2 * _AG_BLOCK_LEN :]

    # Left block
    assert blocks[0].item() == _AG_MAGIC
    assert blocks[1].item() == 0.0  # arm_idx for "left"
    assert blocks[2].item() == float(apple.uuid)

    # Right block
    assert blocks[_AG_BLOCK_LEN].item() == _AG_MAGIC
    assert blocks[_AG_BLOCK_LEN + 1].item() == 1.0  # arm_idx for "right"
    assert blocks[_AG_BLOCK_LEN + 2].item() == float(bowl.uuid)


# ---------------------------------------------------------------------------
# AG physically holds the object with a fluid system active
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    gm.PHYSICS_BACKEND == "physx",
    reason="PhysX (GPU dynamics) leaves the apple frozen in place after its USD joint is deleted, on main too",
)
def test_ag_holds_with_fluid(env, assisted_robot, apple):
    """
    An AG attachment must hold its object with a fluid system active. Newton then couples MuJoCo with an MPM solver,
    whose MuJoCo view holds its own copy of the weld rows.
    """
    env.scene.get_system("water").generate_particles(positions=[[0.0, 0.0, 0.05 + 0.03 * i] for i in range(10)])
    og.sim.step()

    # Attach through the backend directly: the robot's own AG logic releases the grasp while its gripper is open
    eef = assisted_robot.eef_links[assisted_robot.default_arm]
    apple_link = apple.root_link
    offset = th.tensor([0.15, 0.0, 0.0], device=og.sim.device)
    identity = th.tensor([0.0, 0.0, 0.0, 1.0], device=og.sim.device)

    def apple_offset_from_target():
        eef_pos, eef_quat = eef.get_position_orientation()
        return apple_link.get_position_orientation()[0] - (eef_pos + T.quat_apply(eef_quat, offset))

    eef_pos, eef_quat = eef.get_position_orientation()
    apple.set_position_orientation(position=eef_pos + T.quat_apply(eef_quat, offset), orientation=eef_quat)
    apple.keep_still()
    handle = og.sim.physics_backend.create_attachment_constraint(
        prim_path=f"{eef.prim_path}/test_ag_constraint",
        joint_type="FixedJoint",
        body0=eef.prim_path,
        body1=apple_link.prim_path,
        joint_frame_in_parent_frame_pos=offset,
        joint_frame_in_parent_frame_quat=identity,
        joint_frame_in_child_frame_pos=th.zeros(3, device=og.sim.device),
        joint_frame_in_child_frame_quat=identity,
    )
    for _ in range(30):
        og.sim.step()
    drift = th.linalg.norm(apple_offset_from_target()).item()
    assert drift < 0.01, f"AG attachment did not hold the apple with fluid present: {drift:.3f} m from its target"

    # Released, the apple must fall away from the hand (rules out the hand and apple simply moving together)
    og.sim.physics_backend.remove_attachment_constraint(handle)
    for _ in range(30):
        og.sim.step()
    drop = -apple_offset_from_target()[2].item()
    assert drop > 0.05, f"Released apple did not fall away from the hand (dropped {drop:.3f} m)"


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Exercises Newton's preallocated attachment slot pool")
def test_ag_slot_pool_grows(env, assisted_robot, apple, bowl):
    """
    One attachment more than the preallocated slots must grow the pool and keep every attachment active, including
    the one that found no free slot when it was created.
    """
    backend = og.sim.physics_backend
    n_slots = len(backend._attachment_slots)
    assert n_slots > 0
    identity = th.tensor([0.0, 0.0, 0.0, 1.0], device=og.sim.device)
    zero = th.zeros(3, device=og.sim.device)

    def hold(obj, arm, offset):
        eef = assisted_robot.eef_links[arm]
        eef_pos, eef_quat = eef.get_position_orientation()
        obj.set_position_orientation(position=eef_pos + T.quat_apply(eef_quat, offset), orientation=eef_quat)
        obj.keep_still()
        return eef

    def offset_from_target(obj, eef, offset):
        eef_pos, eef_quat = eef.get_position_orientation()
        return obj.root_link.get_position_orientation()[0] - (eef_pos + T.quat_apply(eef_quat, offset))

    def enabled_slots():
        # Read what the MuJoCo solver sees: a coupled view's own copy if an earlier test left fluid behind
        solver = backend._get_mujoco_solver()
        eq_global_to_local = backend._mujoco_view_index_maps(solver)[0]
        enabled = solver.model.mujoco.equality_constraint_enabled.numpy()
        return sum(int(enabled[eq_global_to_local(s)]) for s in backend._attachment_slots)

    # Fill every slot with redundant welds of the apple to one hand, then hold the bowl in the other hand with the
    # attachment that overflows the pool: only it keeps the bowl from falling.
    arm, other_arm = assisted_robot.arm_names[:2]
    apple_offset = th.tensor([0.15, 0.0, 0.0], device=og.sim.device)
    bowl_offset = th.tensor([0.25, 0.0, 0.0], device=og.sim.device)
    apple_eef = hold(apple, arm, apple_offset)
    bowl_eef = hold(bowl, other_arm, bowl_offset)
    specs = [(f"{apple_eef.prim_path}/test_slot_{i}", apple_eef, apple, apple_offset) for i in range(n_slots)]
    specs.append((f"{bowl_eef.prim_path}/test_slot_overflow", bowl_eef, bowl, bowl_offset))
    handles = []
    try:
        for prim_path, eef, obj, offset in specs:
            handles.append(
                backend.create_attachment_constraint(
                    prim_path=prim_path,
                    joint_type="FixedJoint",
                    body0=eef.prim_path,
                    body1=obj.root_link.prim_path,
                    joint_frame_in_parent_frame_pos=offset,
                    joint_frame_in_parent_frame_quat=identity,
                    joint_frame_in_child_frame_pos=zero,
                    joint_frame_in_child_frame_quat=identity,
                )
            )
        for _ in range(30):
            og.sim.step()
        assert len(backend._attachment_slots) > n_slots, "The slot pool did not grow"
        assert enabled_slots() == len(specs), f"{enabled_slots()} of {len(specs)} attachments are active"
        for _, eef, obj, offset in (specs[0], specs[-1]):
            drift = th.linalg.norm(offset_from_target(obj, eef, offset)).item()
            assert drift < 0.01, f"{obj.name} drifted {drift:.3f} m from its target after the pool grew"

        # Releasing still works on the grown pool
        for handle in handles:
            backend.remove_attachment_constraint(handle)
        handles = []
        for _ in range(30):
            og.sim.step()
        assert enabled_slots() == 0
        drop = -offset_from_target(bowl, bowl_eef, bowl_offset)[2].item()
        assert drop > 0.05, f"Released bowl did not fall away from the hand (dropped {drop:.3f} m)"
    finally:
        for handle in handles:
            backend.remove_attachment_constraint(handle)


# ---------------------------------------------------------------------------
# Multi-env cross-model sanity check
# ---------------------------------------------------------------------------


def _run_ag_roundtrip(robot_model):
    """Spin up a fresh env with the given robot and verify dict+tensor roundtrip."""
    if og.sim is not None:
        og.clear()

    config = {
        "env": {"device": og.sim.device if og.sim is not None else os.environ.get("OMNIGIBSON_DEVICE")},
        "scene": {"type": "Scene"},
        "robots": [
            {
                "model": robot_model,
                "grasping_mode": "assisted",
                "obs_modalities": [],
                "position": [150, 150, 100],
                "orientation": [0, 0, 0, 1],
            }
        ],
        "objects": [
            {
                "type": "DatasetObject",
                "name": "apple",
                "category": "apple",
                "model": "agveuv",
                "position": [152, 150, 100],
            }
        ],
    }
    env = og.Environment(configs=config)
    og.sim.play()
    og.sim.step()

    robot = env.scene.robots[0]
    obj = env.scene.object_registry("name", "apple")
    arm = robot.arm_names[0]
    params = _force_ag_grasp(robot, arm, obj, _LEFT_FRAME)

    state = og.sim.dump_state()
    robot.release_grasp_immediately(arm=arm)
    og.sim.step()
    og.sim.load_state(state)
    _assert_ag_restored(robot, arm, params, obj)

    robot.release_grasp_immediately(arm=arm)
    og.sim.step()
    robot._create_assisted_grasp_joint(arm, {**params, "target_obj": obj})
    state_t = og.sim.dump_state(serialized=True)
    robot.release_grasp_immediately(arm=arm)
    og.sim.step()
    og.sim.load_state(state_t, serialized=True)
    _assert_ag_restored(robot, arm, params, obj)

    og.clear()


@pytest.mark.parametrize("robot_model", ["fetch", "franka"])
def test_ag_roundtrip_multi_env(robot_model):
    """AG state roundtrips correctly across different single-arm robot models."""
    _run_ag_roundtrip(robot_model)
