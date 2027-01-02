from pathlib import Path
from collections.abc import Iterable
from typing import NamedTuple

import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.controllers.controller_base import ControlType
from omnigibson.macros import create_module_macros
from omnigibson.entities.state import EntityState
from omnigibson.usd.entity import UsdProperties
from omnigibson.usd.stage import require_prim
from omnigibson.utils.constants import JointAxis, JointType
from omnigibson.utils.python_utils import Recreatable, assert_valid_key
from omnigibson.utils.usd_utils import create_joint, is_prim_path_valid
from omnigibson.utils.numpy_utils import gf_quat_to_torch, vtarray_to_torch

# Create settings for this module
# Retain the existing macro namespace for user overrides.
m = create_module_macros(module_path=Path(__file__).parents[1] / "prims" / "joint_prim.py")

m.DEFAULT_MAX_POS = 1000.0
m.DEFAULT_MAX_PRISMATIC_VEL = 1.0
m.DEFAULT_MAX_REVOLUTE_VEL = 15.0
m.DEFAULT_MAX_EFFORT = 100.0
m.INF_POS_THRESHOLD = 1e5
m.INF_VEL_THRESHOLD = 1e5
m.INF_EFFORT_THRESHOLD = 1e10
m.COMPONENT_SUFFIXES = ["x", "y", "z", "rx", "ry", "rz"]


def normalize_positions(positions, lower, upper):
    """Map physical positions to [-1, 1] for one joint or an entire articulation."""
    center = (lower + upper) / 2.0
    radius = (upper - lower) / 2.0
    return (positions - center) / radius


def denormalize_positions(positions, lower, upper, indices=None):
    """Apply the inverse map in the order requested by the controller."""
    center = (lower + upper) / 2.0
    radius = (upper - lower) / 2.0
    if indices is not None:
        center, radius = center[indices], radius[indices]
    return positions * radius + center


def active_articulation(owner):
    """Validate a joint or its parent independently before using their shared view."""
    view = owner._articulation_view
    # Standalone joints can receive their view before the scene is loaded.
    if view is not None:
        owner._check_target()
    return view


class JointLayout(NamedTuple):
    """One movable joint in the backend's ordered articulation view."""

    name: str
    path: str
    joint_index: int
    offset: int
    dof_count: int

    @classmethod
    def from_view(cls, view, index: int):
        offset = view.joint_dof_offsets[index]
        return cls(view.joint_names[index], view.dof_path(offset), index, offset, view.joint_dof_counts[index])

    def matches(self, view) -> bool:
        # The backend may refresh a view in place before its owning object updates its joints.
        return (
            view.has_dof_metadata
            and self.joint_index < view.joint_count
            and view.joint_names[self.joint_index] == self.name
            and view.joint_dof_offsets[self.joint_index] == self.offset
            and view.joint_dof_counts[self.joint_index] == self.dof_count
            and view.dof_path(self.offset) == self.path
        )


class JointAPI(UsdProperties, EntityState, Recreatable):
    """Read and edit a joint and access its degrees of freedom through an articulation view.

    An articulated joint must already exist on the stage. An unbound joint can author
    a new USD joint. State and control operations require a live articulation view.

    Args:
        relative_prim_path (str): USD path relative to the scene.
        name (str): Unique name within the scene.
        load_config (dict or None): Optional joint_type from JointType, driven flag and absolute
            body0 and body1 paths. A joint anchored to the world can omit one of the body paths.
        articulation_view: Backend view for an existing articulated joint, if available.
    """

    # The concrete binding initializes this field before the load hooks run.
    _load_config: dict

    def __init__(
        self,
        relative_prim_path,
        name,
        load_config=None,
        articulation_view=None,
    ):
        self._articulation_view = articulation_view
        self._joint_type = None
        self._control_type = None
        self._driven = None
        self._layout: JointLayout | None = None

        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            load_config=load_config,
        )

    def _load(self):
        assert not self.articulated, (
            "Joint cannot be created, since this is an articulated joint! We are assuming"
            "the joint already exists in the stage."
        )

        return create_joint(
            prim_path=self.prim_path,
            joint_type=self._load_config.get("joint_type", JointType.JOINT),
        )

    def _detach(self):
        self._articulation_view = None
        super()._detach()

    def _post_load(self):
        super()._post_load()
        self._read_joint_properties(self.prim)

    def _read_joint_properties(self, prim):
        self._driven = prim.HasAPI(lazy.pxr.UsdPhysics.DriveAPI) and self._load_config.get("driven", False)
        self._joint_type = JointType.get_type(prim.GetTypeName().split("Physics")[-1])
        if self._load_config.get("body0") is not None:
            self.body0 = self._load_config["body0"]
        if self._load_config.get("body1") is not None:
            self.body1 = self._load_config["body1"]

    def _initialize(self):
        super()._initialize()
        self.update_handles()
        if not self._driven:
            self._control_type = ControlType.NONE
            return

        view, indices = self._view_and_indices()
        stiffnesses, dampings = view.get_gains(joint_indices=indices)
        control_types = []
        for kp, kd in zip(stiffnesses[0], dampings[0]):
            if kp == 0.0:
                control_types.append(ControlType.EFFORT if kd == 0.0 else ControlType.VELOCITY)
            else:
                control_types.append(ControlType.POSITION)

        assert len(set(control_types)) == 1, f"Got multiple control types for this single joint: {control_types}"
        self._control_type = control_types[0]

    def update_handles(self):
        """Keep a matching row across rebuilds. Never reuse a range after a failed lookup."""
        previous, self._layout = self._layout, None
        view = active_articulation(self)
        if view is None or not view.has_dof_metadata:
            raise RuntimeError("Cannot resolve joint DOFs without a valid articulation view")
        path = self.prim_path
        if previous is not None and previous.path == path and previous.matches(view):
            self._layout = previous
            return
        offset = view.dof_index_of_path(path)
        offsets = view.joint_dof_offsets
        # A fixed joint shares its offset with the next movable joint.
        index = next(i for i in reversed(range(len(offsets))) if offsets[i] == offset)
        layout = JointLayout.from_view(view, index)
        if layout.path != path:
            raise ValueError(f"Inconsistent articulation path for {path}")
        self._layout = layout

    def _require_layout(self) -> JointLayout:
        if self._layout is None:
            raise RuntimeError("Joint DOFs are unavailable until update_handles() succeeds")
        return self._layout

    def set_control_type(self, control_type, kp=None, kd=None):
        """
        Sets the control type for this joint. Note that ControlType.NONE is equivalent to
        ControlType.EFFORT with 0 kp / kd

        Args:
            control_type (ControlType): What type of control to use for this joint.
                Valid options are: {ControlType.POSITION, ControlType.VELOCITY, ControlType.EFFORT, ControlType.NONE}
            kp (None or float): If specified, sets the kp gain value for this joint. Should only be set if
                setting ControlType.POSITION
            kd (None or float): If specified, sets the kd gain value for this joint. Should only be set if
                setting ControlType.VELOCITY
        """
        # Sanity check inputs
        assert_valid_key(key=control_type, valid_keys=ControlType.VALID_TYPES, name="control type")
        if self.is_mimic_joint:
            assert kp is None, "kp gain must not be specified for setting mimic joint control!"
            assert kd is None, "kd gain must not be specified for setting mimic joint control!"
            kp, kd = 0.0, 0.0
        else:
            if control_type == ControlType.POSITION:
                assert kp is not None, "kp gain must be specified for setting POSITION control!"
                if kd is None:
                    # kd could have been optionally set, if not, then set 0 as default
                    kd = 0.0
            elif control_type == ControlType.VELOCITY:
                assert kp is None, "kp gain must not be specified for setting VELOCITY control!"
                assert kd is not None, "kd gain must be specified for setting VELOCITY control!"
                kp = 0.0
            else:  # Efforts (or NONE -- equivalent)
                assert kp is None, "kp gain must not be specified for setting EFFORT control!"
                assert kd is None, "kd gain must not be specified for setting EFFORT control!"
                kp, kd = 0.0, 0.0

        # Set values
        view, indices = self._view_and_indices()
        kps = th.full((1, len(indices)), kp)
        kds = th.full((1, len(indices)), kd)
        view.set_gains(kps=kps, kds=kds, joint_indices=indices)

        # Update control type
        self._control_type = control_type

    def _body_target(self, relationship):
        # An editor can retarget a relationship without replacing the joint.
        targets = require_prim(self.prim).GetRelationship(relationship).GetTargets()
        return str(targets[0])

    def _set_body_target(self, relationship, path):
        assert is_prim_path_valid(path), f"Invalid {relationship} path specified: {path}"
        require_prim(self.prim).GetRelationship(relationship).SetTargets([lazy.pxr.Sdf.Path(path)])

    @property
    def body0(self):
        """Absolute link path for a joint with an authored parent."""
        return self._body_target("physics:body0")

    @body0.setter
    def body0(self, body0):
        self._set_body_target("physics:body0", body0)

    @property
    def body1(self):
        """Absolute link path for a joint with an authored child."""
        return self._body_target("physics:body1")

    @body1.setter
    def body1(self, body1):
        self._set_body_target("physics:body1", body1)

    @property
    def local_orientation_0(self):
        """
        Returns:
            4-array: (x,y,z,w) local quaternion orientation of this joint, relative to the parent link
        """
        return gf_quat_to_torch(self.get_attribute("physics:localRot0"))

    @property
    def local_orientation_1(self):
        """
        Returns:
            4-array: (x,y,z,w) local quaternion orientation of this joint, relative to the child link
        """
        return gf_quat_to_torch(self.get_attribute("physics:localRot1"))

    @property
    def local_position_0(self):
        """
        Returns:
            3-array: (x,y,z) local position of this joint, relative to the parent link
        """
        return vtarray_to_torch(self.get_attribute("physics:localPos0"))

    @property
    def local_position_1(self):
        """
        Returns:
            3-array: (x,y,z) local position of this joint, relative to the child link
        """
        return vtarray_to_torch(self.get_attribute("physics:localPos1"))

    @property
    def joint_name(self):
        """
        Returns:
            str or None: Name of this joint in the current model, if resolved.
        """
        return self._layout.name if self._layout is not None else None

    @property
    def joint_type(self):
        """
        Gets this joint's type (ignoring the "Physics" prefix)

        Returns:
            JointType: Joint's type. Should be one corresponding to:
                {JOINT_PRISMATIC, JOINT_REVOLUTE, JOINT_FIXED, JOINT_SPHERICAL}
        """
        return self._joint_type

    @property
    def driven(self):
        """
        Returns:
            bool: Whether this joint can be driven by a motor or not
        """
        return self._driven

    @property
    def control_type(self):
        """
        Gets the control types for this joint

        Returns:
            ControlType: control type for this joint
        """
        return self._control_type

    @property
    def max_velocity(self):
        """
        Gets this joint's maximum velocity

        Returns:
            float: maximum velocity for this joint
        """
        view, indices = self._single_dof_view()
        raw_vel = view.get_max_velocities(joint_indices=indices)[0][0]
        default_max_vel = (
            m.DEFAULT_MAX_REVOLUTE_VEL if self.joint_type == JointType.JOINT_REVOLUTE else m.DEFAULT_MAX_PRISMATIC_VEL
        )
        return default_max_vel if raw_vel is None or th.abs(raw_vel) > m.INF_VEL_THRESHOLD else raw_vel

    @max_velocity.setter
    def max_velocity(self, vel):
        """
        Sets this joint's maximum velocity

        Args:
            vel (float): Velocity to set
        """
        view, indices = self._single_dof_view()
        view.set_max_velocities(th.tensor([[vel]]), joint_indices=indices)

    @property
    def max_effort(self):
        """
        Gets this joint's maximum effort

        Returns:
            float: maximum effort for this joint
        """
        view, indices = self._single_dof_view()
        raw_effort = view.get_max_efforts(joint_indices=indices)[0][0]
        return m.DEFAULT_MAX_EFFORT if raw_effort is None or th.abs(raw_effort) > m.INF_EFFORT_THRESHOLD else raw_effort

    @max_effort.setter
    def max_effort(self, effort):
        """
        Sets this joint's maximum effort

        Args:
            effort (float): effort to set
        """
        view, indices = self._single_dof_view()
        view.set_max_efforts(th.tensor([[effort]], dtype=th.float32), joint_indices=indices)

    @property
    def stiffness(self):
        """
        Gets this joint's stiffness

        Returns:
            float: stiffness for this joint
        """
        view, indices = self._single_dof_view()
        stiffnesses = view.get_gains(joint_indices=indices)[0]
        return stiffnesses[0][0]

    @stiffness.setter
    def stiffness(self, stiffness):
        """
        Sets this joint's stiffness

        Args:
            stiffness (float): stiffness to set
        """
        view, indices = self._single_dof_view()
        view.set_gains(kps=th.tensor([[stiffness]]), joint_indices=indices)

    @property
    def damping(self):
        """
        Gets this joint's damping

        Returns:
            float: damping for this joint
        """
        view, indices = self._single_dof_view()
        dampings = view.get_gains(joint_indices=indices)[1]
        return dampings[0][0]

    @damping.setter
    def damping(self, damping):
        """
        Sets this joint's damping

        Args:
            damping (float): damping to set
        """
        view, indices = self._single_dof_view()
        view.set_gains(kds=th.tensor([[damping]]), joint_indices=indices)

    @property
    def friction(self):
        """
        Gets this joint's friction

        Returns:
            float: friction for this joint
        """
        if not og.require_simulator().is_playing():
            return self.get_attribute("physxJoint:jointFriction")
        view, indices = self._view_and_indices()
        return view.get_friction_coefficients(joint_indices=indices)[0][0]

    @friction.setter
    def friction(self, friction):
        """
        Sets this joint's friction

        Args:
            friction (float): friction to set
        """
        self.set_attribute("physxJoint:jointFriction", friction)
        if og.require_simulator().is_playing():
            view, indices = self._view_and_indices()
            view.set_friction_coefficients(th.tensor([[friction]]), joint_indices=indices)

    def _position_limit(self, *, upper):
        view, indices = self._single_dof_view()
        low, high = view.get_joint_limits(joint_indices=indices).flatten()
        limit = high if upper else low
        if limit is None or low == high or th.abs(limit) > m.INF_POS_THRESHOLD:
            return m.DEFAULT_MAX_POS if upper else -m.DEFAULT_MAX_POS
        return limit

    @property
    def lower_limit(self):
        """
        Gets this joint's lower_limit

        Returns:
            float: lower_limit for this joint
        """
        return self._position_limit(upper=False)

    @lower_limit.setter
    def lower_limit(self, lower_limit):
        """
        Sets this joint's lower_limit

        Args:
            lower_limit (float): lower_limit to set
        """
        view, indices = self._single_dof_view()
        view.set_joint_limits(th.tensor([[lower_limit, self.upper_limit]]), joint_indices=indices)

    @property
    def upper_limit(self):
        """
        Gets this joint's upper_limit

        Returns:
            float: upper_limit for this joint
        """
        return self._position_limit(upper=True)

    @upper_limit.setter
    def upper_limit(self, upper_limit):
        """
        Sets this joint's upper_limit

        Args:
            upper_limit (float): upper_limit to set
        """
        view, indices = self._single_dof_view()
        view.set_joint_limits(th.tensor([[self.lower_limit, upper_limit]]), joint_indices=indices)

    @property
    def has_limit(self):
        """
        Returns:
            bool: True if this joint has a limit, else False
        """
        view, indices = self._single_dof_view()
        return th.all(th.abs(view.get_joint_limits(joint_indices=indices)) < m.INF_POS_THRESHOLD)

    @property
    def axis(self):
        """
        Gets this joint's axis

        Returns:
            str: axis for this joint, one of "X", "Y, "Z"
        """
        assert self.is_single_dof, "Joint properties only supported for a single DOF currently!"
        axis = self.get_attribute("physics:axis")
        if axis == "":
            return "X"
        return axis

    @axis.setter
    def axis(self, axis):
        """
        Sets this joint's axis

        Args:
            str: axis for this joint, one of "X", "Y, "Z"
        """
        assert self.is_single_dof, "Joint properties only supported for a single DOF currently!"
        assert axis in JointAxis, f"Invalid joint axis specified: {axis}!"
        self.set_attribute("physics:axis", axis)

    @property
    def n_dof(self):
        """
        Returns:
            int or None: Number of degrees of freedom in the current model, if resolved.
        """
        return self._layout.dof_count if self._layout is not None else None

    @property
    def dof_indices(self):
        """
        Returns:
            list of int: Indices of this joint's DOFs in the parent articulation's DOF array
        """
        return self._view_and_indices()[1]

    def _single_dof_view(self):
        assert self.is_single_dof, "Joint properties only supported for a single DOF currently!"
        return self._view_and_indices()

    def _view_and_indices(self):
        """Use a single validated view and a fresh index list for one joint operation."""
        view = active_articulation(self)
        layout = self._require_layout()
        if view is None or not layout.matches(view):
            raise RuntimeError(f"Joint DOFs for {layout.path} are stale. Refresh the joint handles first.")
        return view, list(range(layout.offset, layout.offset + layout.dof_count))

    @property
    def articulated(self):
        """
        Returns:
             bool: Whether this joint is articulated or not
        """
        return active_articulation(self) is not None

    @property
    def is_revolute(self):
        """
        Returns:
            bool: Whether this joint is revolute or  not
        """
        return self._joint_type == JointType.JOINT_REVOLUTE

    @property
    def is_single_dof(self):
        """
        Returns:
            bool: Whether this joint has a single DOF or not
        """
        return self._joint_type in {JointType.JOINT_REVOLUTE, JointType.JOINT_PRISMATIC}

    def get_state(self, normalized=False):
        """
        (pos, vel, effort) state of this joint

        Args:
            normalized (bool): If True, will return normalized state of this joint, where pos, vel, and effort values
                are in range [-1, 1].

        Returns:
            3-tuple:
                - n-array: position of this joint, where n = number of DOF for this joint
                - n-array: velocity of this joint, where n = number of DOF for this joint
                - n-array: effort of this joint, where n = number of DOF for this joint
        """
        view, indices = self._view_and_indices()

        # Grab raw states
        pos = view.get_joint_positions(joint_indices=indices)[0]
        vel = view.get_joint_velocities(joint_indices=indices)[0]
        effort = view.get_measured_joint_efforts(joint_indices=indices)[0]

        # Potentially normalize if requested
        if normalized:
            pos = normalize_positions(pos, self.lower_limit, self.upper_limit)
            vel = vel / self.max_velocity
            effort = effort / self.max_effort

        return pos, vel, effort

    def get_target(self, normalized=False):
        """
        (pos, vel) target of this joint

        Args:
            normalized (bool): If True, will return normalized target of this joint

        Returns:
            2-tuple:
                - n-array: target position of this joint, where n = number of DOF for this joint
                - n-array: target velocity of this joint, where n = number of DOF for this joint
        """
        view, indices = self._view_and_indices()

        # Grab raw states
        targets = view.get_applied_actions()
        pos = targets.joint_positions[0][indices]
        vel = targets.joint_velocities[0][indices]

        # Potentially normalize if requested
        if normalized:
            pos = normalize_positions(pos, self.lower_limit, self.upper_limit)
            vel = vel / self.max_velocity

        return pos, vel

    def _command_tensor(self, value) -> th.Tensor:
        """Preserve input tensors and give scalar commands a DOF dimension."""
        if isinstance(value, th.Tensor):
            return value
        if self.n_dof == 1 and not isinstance(value, Iterable):
            value = [value]
        return th.tensor(value, dtype=th.float32)

    def set_pos(self, pos, normalized=False, drive=False):
        """
        Set the position of this joint in metric space

        Args:
            pos (float or n-array of float): Set the position(s) for this joint. Can be a single float or 1-array of
                float if the joint only has a single DOF, otherwise it should be an n-array of floats.
            normalized (bool): Whether the input is normalized to [-1, 1] (in this case, the values will be
                de-normalized first before being executed). Default is False
            drive (bool): Whether the joint should be driven naturally via its motor to the position being set or
                whether it should be instantaneously set. Default is False, corresponding to an
                instantaneous setting of the position
        """
        view, indices = self._view_and_indices()
        if drive:
            assert self.driven, "Can only use set_pos with drive=True if this joint is driven!"
            assert self._control_type == ControlType.POSITION, (
                "Trying to set joint position target, but control type is not position!"
            )

        pos = self._command_tensor(pos)
        if normalized:
            pos = denormalize_positions(pos, self.lower_limit, self.upper_limit)

        if not drive:
            view.set_joint_positions(positions=pos, joint_indices=indices)
        if self.driven:
            view.set_joint_position_targets(positions=pos, joint_indices=indices)
        if not drive:
            og.require_simulator().sync_physx_to_fabric()

        # OpenState (and any future joint-derived state) reads from a cached
        # ArticulatedObjectViewAPI._JOINT_POSITIONS that we've just bypassed; mark all
        # tensorized caches dirty so the next read forces a refresh.
        from omnigibson.object_states.tensorized_state import TensorizedState

        TensorizedState.caches_dirty = True

    def set_vel(self, vel, normalized=False, drive=False):
        """
        Set the velocity of this joint in metric space

        Args:
            vel (float or n-array of float): Set the velocity(s) for this joint. Can be a single float or 1-array of
                float if the joint only has a single DOF, otherwise it should be an n-array of floats.
            normalized (bool): Whether the input is normalized to [-1, 1] (in this case, the values will be
                de-normalized first before being executed). Default is False
            drive (bool): Whether the joint should be driven naturally via its motor to the velocity being set or
                whether it should be instantaneously set. Default is False, corresponding to an
                instantaneous setting of the velocity
        """
        view, indices = self._view_and_indices()
        if drive:
            assert self.driven, "Can only use set_vel with drive=True if this joint is driven!"
            assert self._control_type == ControlType.VELOCITY, (
                f"Trying to set joint velocity target for joint {self.name}, but control type is not velocity!"
            )

        vel = self._command_tensor(vel)
        if normalized:
            vel = vel * self.max_velocity

        if not drive:
            view.set_joint_velocities(velocities=vel, joint_indices=indices)
        if self.driven:
            view.set_joint_velocity_targets(velocities=vel, joint_indices=indices)

    def set_effort(self, effort, normalized=False):
        """
        Set the effort of this joint in metric space

        Args:
            effort (float or n-array of float): Set the effort(s) for this joint. Can be a single float or 1-array of
                float if the joint only has a single DOF, otherwise it should be an n-array of floats.
            normalized (bool): Whether the input is normalized to [-1, 1] (in this case, the values will be
                de-normalized first before being executed). Default is False
        """
        view, indices = self._view_and_indices()

        effort = self._command_tensor(effort)
        if normalized:
            effort = effort * self.max_effort

        # Set the DOF(s) in this joint
        view.set_joint_efforts(efforts=effort, joint_indices=indices)

    def keep_still(self):
        """
        Zero out all velocities for this prim
        """
        count = self._require_layout().dof_count
        self.set_vel(th.zeros(count))
        self.set_effort(th.zeros(count))

    def _dump_state(self):
        pos, vel, _ = self.get_state() if self.articulated else (th.empty(0), th.empty(0), th.empty(0))
        target_pos, target_vel = self.get_target() if self.articulated else (th.empty(0), th.empty(0))
        return dict(
            pos=pos,
            vel=vel,
            target_pos=target_pos,
            target_vel=target_vel,
        )

    def _load_state(self, state):
        if self.articulated:
            self.set_pos(state["pos"], drive=False)
            self.set_vel(state["vel"], drive=False)
            if self._control_type == ControlType.POSITION:
                self.set_pos(state["target_pos"], drive=True)
            elif self._control_type == ControlType.VELOCITY:
                self.set_vel(state["target_vel"], drive=True)

    def serialize(self, state):
        return th.cat(
            [
                state["pos"],
                state["vel"],
                state["target_pos"],
                state["target_vel"],
            ]
        )

    def deserialize(self, state):
        count = self._require_layout().dof_count
        return (
            dict(
                pos=state[:count],
                vel=state[count : 2 * count],
                target_pos=state[2 * count : 3 * count],
                target_vel=state[3 * count : 4 * count],
            ),
            4 * count,
        )

    @property
    def is_mimic_joint(self):
        """
        Returns:
            bool: True if this joint is a mimic joint, else False
        """
        return og.require_simulator().physics_backend.is_mimic_joint(self.prim)
