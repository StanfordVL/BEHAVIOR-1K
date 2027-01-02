import math
from typing import cast

import torch as th

import omnigibson as og
from omnigibson.entities.rigid import RigidBodyAPI
from omnigibson.usd.transform import PoseFrame


class DynamicBodyAPI(RigidBodyAPI):
    """Read and update a simulated rigid link.

    When playback stops, pose edits go through the authored transform. During playback,
    the backend supplies the current rigid body view.

    Args:
        relative_prim_path (str): USD path relative to the scene.
        name (str): Unique name within the scene.
        load_config (dict or None): Optional rigid body settings accepted by RigidBodyAPI.
    """

    def __init__(
        self,
        relative_prim_path,
        name,
        load_config=None,
    ):
        # Set up rigid body view which will be filled in later
        self._rigid_prim_view = None

        # Run super init
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            load_config=load_config,
        )

    def _post_load(self):
        self._set_body_mode(kinematic=False)
        sim = og.require_simulator()
        with sim.editing_usd():
            self._rigid_prim_view = sim.physics_backend.create_rigid_body_view(self.prim_path)
        super()._post_load()

    def _detach(self):
        self._rigid_prim_view = None
        super()._detach()

    def _require_body_view(self):
        # A replacement body may reuse a row even if the view has not changed.
        self._check_target()
        view = self._rigid_prim_view
        if view is None:
            raise RuntimeError(f"No rigid body view for {self.name}")
        return view

    def update_handles(self):
        """
        Updates all internal handles for this prim, in case they change since initialization
        """
        view = self._require_body_view()
        sim = og.require_simulator()
        if sim.is_playing():
            if self.initialized:
                assert view.is_physics_handle_valid() and view._physics_view.check(), (
                    "Rigid prim view must be valid if physics is running!"
                )
            assert view.is_valid, "Rigid prim view must be valid if physics is running!"
        view.initialize(sim.physics_backend.physics_sim_view)

    def set_linear_velocity(self, velocity):
        """
        Sets the linear velocity of the prim in stage.

        Args:
            velocity (th.tensor): linear velocity to set the rigid prim to. Shape (3,).
        """
        with og.require_simulator().editing_usd():
            self._require_body_view().set_linear_velocities(velocity[None, :])

    def get_linear_velocity(self, clone=True):
        """
        Args:
            clone (bool): Whether to clone the internal buffer or not when grabbing data

        Returns:
            th.tensor: current linear velocity of the the rigid prim. Shape (3,).
        """
        # PhysX supports several tensor frontends. Both OG backends select Torch.
        return cast(th.Tensor, self._require_body_view().get_linear_velocities(clone=clone))[0]

    def set_angular_velocity(self, velocity):
        """
        Sets the angular velocity of the prim in stage.

        Args:
            velocity (th.tensor): angular velocity to set the rigid prim to. Shape (3,).
        """
        with og.require_simulator().editing_usd():
            self._require_body_view().set_angular_velocities(velocity[None, :])

    def get_angular_velocity(self, clone=True):
        """
        Args:
            clone (bool): Whether to clone the internal buffer or not when grabbing data

        Returns:
            th.tensor: current angular velocity of the the rigid prim. Shape (3,).
        """
        return cast(th.Tensor, self._require_body_view().get_angular_velocities(clone=clone))[0]

    def set_position_orientation(self, position=None, orientation=None, frame: PoseFrame = "world"):
        """
        Set the position and orientation of the dynamic rigid body.

        Args:
            position (None or 3-array): The position to set the object to. If None, the position is not changed.
            orientation (None or 4-array): The orientation to set the object to. If None, the orientation is not changed.
            frame (PoseFrame): Only world and scene frames are valid for a physics pose.
                Scene frame sets position relative to the scene.
        """
        assert frame in ["world", "scene"], f"Invalid frame '{frame}'. Must be 'world' or 'scene'."

        # Physics views are unavailable while the simulation is stopped.
        sim = og.require_simulator()
        if sim.is_stopped():
            return super().set_position_orientation(position=position, orientation=orientation, frame=frame)

        # If no position or no orientation are given, get the current position and orientation of the object
        if position is None or orientation is None:
            current_position, current_orientation = self.get_position_orientation(frame=frame)
            position = current_position if position is None else position
            orientation = current_orientation if orientation is None else orientation

        # Convert to th.Tensor if necessary. Must land on og.sim.device explicitly -- see
        # TransformAPI.set_position_orientation() for the device selection rule.
        position = th.as_tensor(position, dtype=th.float32, device=sim.device)
        orientation = th.as_tensor(orientation, dtype=th.float32, device=sim.device)

        # Assert validity of the orientation
        assert math.isclose(th.norm(orientation).item(), 1, abs_tol=1e-3), (
            f"{self.prim_path} desired orientation {orientation} is not a unit quaternion."
        )

        # Convert to from scene-relative to world if necessary
        if frame == "scene":
            assert self.scene is not None, "cannot set position and orientation relative to scene without a scene"
            position, orientation = self.scene.convert_scene_relative_pose_to_world(position, orientation)

        view = self._require_body_view()
        assert view.is_physics_handle_valid(), "Unexpected: rigid prim view is not valid while simulation is playing."
        view.set_world_poses(positions=position[None, :], orientations=orientation[None, [3, 0, 1, 2]])
        sim.sync_physx_to_fabric()

        # Tensorized state caches (AABB / Touching / Adjacency / ...) read from pose tensors
        # that are now one frame behind. Flag them as stale so the next state read forces a
        # refresh via the lazy-refresh gate in TensorizedState._get_value.
        from omnigibson.object_states.tensorized_state import TensorizedState

        TensorizedState.caches_dirty = True

    def get_position_orientation(self, frame: PoseFrame = "world", clone=True):
        """
        Gets prim's pose with respect to the specified frame.

        Args:
            frame (PoseFrame): Only world and scene frames are valid for a physics pose.
            clone (bool): Whether to clone the internal buffer or not when grabbing data

        Returns:
            2-tuple:
                - th.Tensor: (x,y,z) position in the specified frame
                - th.Tensor: (x,y,z,w) quaternion orientation in the specified frame
        """
        assert frame in ["world", "scene"], f"Invalid frame '{frame}'. Must be 'world', or 'scene'."

        position, orientation = self._world_pose_xyzw(clone)

        # Assert that the orientation is a unit quaternion
        assert math.isclose(th.norm(orientation).item(), 1, abs_tol=1e-3), (
            f"{self.prim_path} orientation {orientation} is not a unit quaternion."
        )

        # If requested, compute the scene-local transform
        if frame == "scene":
            assert self.scene is not None, "Cannot get position and orientation relative to scene without a scene"
            position, orientation = self.scene.convert_world_pose_to_scene_relative(position, orientation)

        return position, orientation

    def _world_pose_xyzw(self, clone):
        positions, orientations = cast(
            "tuple[th.Tensor, th.Tensor]", self._require_body_view().get_world_poses(clone=clone)
        )
        return positions[0], orientations[0][[1, 2, 3, 0]]

    @property
    def center_of_mass(self):
        """
        Returns:
            th.Tensor: (x,y,z) position of link CoM in the link frame
        """
        positions, orientations = cast("tuple[th.Tensor, th.Tensor]", self._require_body_view().get_coms(clone=True))
        position = positions[0][0]
        return position

    @center_of_mass.setter
    def center_of_mass(self, com):
        """
        Args:
            com (th.Tensor): (x,y,z) position of link CoM in the link frame
        """
        with og.require_simulator().editing_usd():
            self._require_body_view().set_coms(positions=com.reshape(1, 1, 3))

    @property
    def mass(self):
        """
        Returns:
            float: mass of the rigid body in kg.
        """
        mass = self._require_body_view().get_masses()[0]

        # Fallback to analytical computation of volume * density
        if mass == 0:
            return self.volume * self.density

        return mass

    @mass.setter
    def mass(self, mass):
        """
        Args:
            mass (float): mass of the rigid body in kg.
        """
        with og.require_simulator().editing_usd():
            self._require_body_view().set_masses(th.tensor([mass]))

    @property
    def density(self):
        """
        Returns:
            float: density of the rigid body in kg / m^3.
        """
        mass = self._require_body_view().get_masses()[0]
        # We first check if the mass is specified, since mass overrides density. If so, density = mass / volume.
        # Otherwise, we try to directly grab the raw usd density value, and if that value does not exist,
        # we return 1000 since that is the canonical density assigned by omniverse
        if mass != 0.0:
            density = mass / self.volume
        else:
            density = self._require_body_view().get_densities()[0]
            if density == 0.0:
                density = 1000.0

        return density

    @density.setter
    def density(self, density):
        """
        Args:
            density (float): density of the rigid body in kg / m^3.
        """
        with og.require_simulator().editing_usd():
            self._require_body_view().set_densities(th.tensor([density]))

    @property
    def is_asleep(self):
        """
        Returns:
            bool: whether this rigid prim is asleep or not
        """
        return og.require_simulator().physics_backend.is_asleep(self._stage_path)

    def enable_gravity(self):
        """
        Enables gravity for this rigid body
        """
        with og.require_simulator().editing_usd():
            self._require_body_view().enable_gravities()

    def disable_gravity(self):
        """
        Disables gravity for this rigid body
        """
        with og.require_simulator().editing_usd():
            self._require_body_view().disable_gravities()

    def wake(self):
        """
        Enable physics for this rigid body
        """
        og.require_simulator().physics_backend.wake(self._stage_path)

    def sleep(self):
        """
        Disable physics for this rigid body
        """
        og.require_simulator().physics_backend.sleep(self._stage_path)

    @property
    def stabilization_threshold(self):
        """
        Returns:
            float: threshold for stabilizing this rigid body
        """
        return self.get_attribute("physxRigidBody:stabilizationThreshold")

    @stabilization_threshold.setter
    def stabilization_threshold(self, threshold):
        """
        Sets threshold for stabilizing this rigid body

        Args:
            threshold (float): stabilizing threshold
        """
        self.set_attribute("physxRigidBody:stabilizationThreshold", threshold)

    @property
    def sleep_threshold(self):
        """
        Returns:
            float: threshold for sleeping this rigid body
        """
        return self.get_attribute("physxRigidBody:sleepThreshold")

    @sleep_threshold.setter
    def sleep_threshold(self, threshold):
        """
        Sets threshold for sleeping this rigid body

        Args:
            threshold (float): Sleeping threshold
        """
        self.set_attribute("physxRigidBody:sleepThreshold", threshold)

    @property
    def solver_position_iteration_count(self):
        """
        Returns:
            int: How many position iterations to take per physics step by the physx solver
        """
        return self.get_attribute("physxRigidBody:solverPositionIterationCount")

    @solver_position_iteration_count.setter
    def solver_position_iteration_count(self, count):
        """
        Sets how many position iterations to take per physics step by the physx solver

        Args:
            count (int): How many position iterations to take per physics step by the physx solver
        """
        self.set_attribute("physxRigidBody:solverPositionIterationCount", count)

    @property
    def solver_velocity_iteration_count(self):
        """
        Returns:
            int: How many velocity iterations to take per physics step by the physx solver
        """
        return self.get_attribute("physxRigidBody:solverVelocityIterationCount")

    @solver_velocity_iteration_count.setter
    def solver_velocity_iteration_count(self, count):
        """
        Sets how many velocity iterations to take per physics step by the physx solver

        Args:
            count (int): How many velocity iterations to take per physics step by the physx solver
        """
        self.set_attribute("physxRigidBody:solverVelocityIterationCount", count)

    def _dump_state(self):
        # Grab pose from super class
        state = super()._dump_state()

        state["lin_vel"] = self.get_linear_velocity(clone=False)
        state["ang_vel"] = self.get_angular_velocity(clone=False)

        return state

    def _load_state(self, state):
        # If we are part of an articulation, there's nothing to do, the entityprim will take care
        # of setting everything for us.
        if self._belongs_to_articulation:
            return

        # Call super first
        super()._load_state(state=state)

        # Set velocities
        self.set_linear_velocity(
            state["lin_vel"] if isinstance(state["lin_vel"], th.Tensor) else th.tensor(state["lin_vel"])
        )
        self.set_angular_velocity(
            state["ang_vel"] if isinstance(state["ang_vel"], th.Tensor) else th.tensor(state["ang_vel"])
        )

    def serialize(self, state):
        # Run super first
        state_flat = super().serialize(state=state)

        return th.cat(
            [
                state_flat,
                state["lin_vel"],
                state["ang_vel"],
            ]
        )

    def deserialize(self, state):
        # Call supermethod first
        state_dic, idx = super().deserialize(state=state)
        # We deserialize deterministically by knowing the order of values -- lin_vel, ang_vel
        state_dic["lin_vel"] = state[idx : idx + 3]
        state_dic["ang_vel"] = state[idx + 3 : idx + 6]

        return state_dic, idx + 6
