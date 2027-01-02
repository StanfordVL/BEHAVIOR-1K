"""
Abstract interface for a pluggable physics-engine backend.

The Simulator constructs one PhysicsBackend instance (exposed as og.sim.physics_backend),
chosen via gm.PHYSICS_BACKEND.

Rendering lives in the sibling ``render_backends.RenderBackend`` interface.
"""

import math
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

import torch as th

import omnigibson as og
from omnigibson.utils.python_utils import Serializable


if TYPE_CHECKING:
    from typing import Protocol

    from omnigibson.scenes.scene_base import Scene

    class RigidBodyBatch(Protocol):
        @property
        def prim_paths(self) -> list[str]: ...
        def get_transforms(self) -> th.Tensor: ...

    class PhysicsView(Protocol):
        def create_rigid_body_view(self, pattern: str) -> RigidBodyBatch | None: ...


class PhysicsBackend(ABC):
    """
    Abstract base class for a physics engine backend.
    """

    supports_contact_reporting = False
    # How far (m) above a collider a physical particle may come to rest, which particle contact checks allow for
    particle_contact_slack = 0.0

    def __init__(self, sim=None):
        self.sim = sim

    # ---- Application lifecycle ----

    @classmethod
    def create_app(cls):
        """
        Creates and returns the application this backend needs to run at all. Called on the class,
        before any Simulator or backend instance exists, from `Simulator._launch_app()`.
        """
        raise NotImplementedError

    def assert_clean_start(self):
        """
        Raises if process-global state left over from a previous Simulator would break this backend.
        Called at the very top of `Simulator.__init__`. Default no-op.
        """

    def before_clear(self):
        """
        Hook called by `og.clear()` immediately before the Simulator tears down everything it owns.
        """

    def after_clear(self):
        """
        Hook called by `og.clear()` immediately after `Simulator._partial_clear()`, to undo
        `before_clear()` and release whatever engine-global state would otherwise leak into the
        replacement Simulator.
        """

    def finalize(self):
        """
        Hook called by `og.clear()` after `og.sim` has already been dropped, for engine-global
        teardown that must outlive the Simulator it belonged to.
        """

    def in_warmup(self):
        """
        Whether the engine is currently inside its own internal warmup stepping, during which
        OmniGibson's per-step controller/view bookkeeping must be skipped.

        Returns:
            bool: True if warming up. Default False; a backend with no concept of warmup returns False.
        """
        return False

    @abstractmethod
    def add_ground_plane(self, prim_path, visible=True, color=None):
        """
        Creates this backend's ground-plane collider at @prim_path.

        Args:
            prim_path (str): Absolute prim path to create the ground plane at.
            visible (bool): Whether the plane should be visible to a renderer.
            color (None or 3-array): Optional RGB color.
        """

    def enable_extensions(self):
        """
        One-time, process-level setup performed once before any Simulator/Kit app exists (called from
        `Simulator._launch_app()` on a transient, sim-less backend instance).
        """

    def scene_import(self, *, asset_hints=()) -> AbstractContextManager:
        """Scope resources shared by scene initialization and the subsequent robot import."""
        return nullcontext()

    def prepare_initial_model(self, scene) -> bool:
        """Return whether to include configured robots in the first physics model."""
        return False

    def initialization_step(self) -> AbstractContextManager:
        """Scope the scene's first physics step before task construction."""
        return nullcontext()

    def preload_scene_assets(self, scene_path, objects, resources, *, exports=None):
        """Optionally schedule read-only work on composed references. The caller owns the ExitStack."""

    def before_play(self, sim):
        """
        Hook called every time `Simulator.play()` transitions from stopped to playing.
        """

    def on_subtree_moved(self, prim_path, delta_pos, delta_quat):
        """
        Hook called after the USD xform at @prim_path was moved by a world-frame rigid transform. Backends that
        read USD poses back on their own need not do anything.

        Args:
            prim_path (str): Prim path of the moved xform
            delta_pos (th.Tensor): (3,) translation of the world-frame transform applied to the subtree
            delta_quat (th.Tensor): (4,) (x,y,z,w) rotation of the world-frame transform applied to the subtree
        """

    # ---- Lifecycle ----

    @abstractmethod
    def create_physics_context(self, physics_dt, rendering_dt, device):
        """Construct the sim-lifecycle context this backend uses for play/pause/stop/current_time bookkeeping."""

    @abstractmethod
    def stop_step_callbacks(self):
        """
        Tears down the subscriptions made by start_step_callbacks().
        """

    @abstractmethod
    def start_step_callbacks(self, pre_step_fn, post_step_fn, joint_break_fn):
        """
        Register the given callables to be invoked right before / after each physics step, and whenever
        a simulation event occurs.
        """

    @abstractmethod
    def apply_engine_settings(
        self,
        gravity,
        enable_ccd,
        use_gpu_dynamics,
        gpu_pairs_capacity,
        gpu_aggr_pairs_capacity,
        gpu_max_particle_contacts,
        gpu_max_rigid_contact_count,
        gpu_max_rigid_patch_count,
    ):
        """Apply global engine settings (gravity, CCD, GPU dynamics, buffer capacities)."""

    @abstractmethod
    def get_physics_context(self):
        """Return the low-level physics scene context object (used by particle/cloth authoring code)."""

    @property
    @abstractmethod
    def stage(self):
        """The USD stage backing this simulation."""

    @property
    @abstractmethod
    def current_time(self):
        pass

    @property
    @abstractmethod
    def current_time_step_index(self):
        pass

    @property
    @abstractmethod
    def initial_physics_dt(self):
        pass

    @property
    @abstractmethod
    def initial_rendering_dt(self):
        pass

    @abstractmethod
    def is_playing(self):
        pass

    @abstractmethod
    def is_stopped(self):
        pass

    @abstractmethod
    def get_physics_dt(self):
        pass

    @abstractmethod
    def get_rendering_dt(self):
        pass

    @abstractmethod
    def set_simulation_dt(self, physics_dt=None, rendering_dt=None):
        pass

    @abstractmethod
    def get_device(self):
        pass

    @abstractmethod
    def set_device(self, device):
        pass

    @abstractmethod
    def play(self):
        pass

    @abstractmethod
    def pause(self):
        pass

    @abstractmethod
    def stop(self):
        pass

    @abstractmethod
    def render(self):
        pass

    @abstractmethod
    def step(self, render):
        """Advance the underlying sim context and renderer by one step."""

    @abstractmethod
    def step_physics_once(self, current_time):
        """Advance physics only, used for manual single-step physics."""

    @property
    @abstractmethod
    def physics_sim_view(self) -> "PhysicsView | None":
        """
        The engine's batch-view factory object, exposing ``create_articulation_view(pattern)``,
        ``create_rigid_contact_view(pattern, filter_patterns, max_contact_data_count)``, and
        ``create_rigid_body_view(pattern)`` for pattern-based, scene-wide batch views.
        """

    def create_scene_rigid_body_view(self):
        """Return the batch view for scene links, or None if the engine tracks none of them."""
        view = self.physics_sim_view
        if view is None:
            raise RuntimeError("Cannot create a scene body view without a physics view")
        return view.create_rigid_body_view(pattern="/World/scene_*/*/*")

    @abstractmethod
    def refresh_physics_sim_view(self):
        """Rebuild/invalidate the batch physics views after the set of prims in the stage has changed."""

    @abstractmethod
    def invalidate_physics_sim_view(self):
        """
        Preemptively invalidate/de-initialize the batch physics views. A no-op if
        no view currently exists.
        """

    @abstractmethod
    def flush_changes(self):
        """Flush any pending USD changes into the physics engine's own simulation state."""

    @abstractmethod
    def sync_to_render_layer(self):
        """
        Push physics-side pose changes into the renderer layer (e.g. Fabric).
        """

    # ---- Batched DOF target writes ----
    #
    # @view is one of this backend's own articulation views. These methods take it explicitly because the
    # caller (`BatchControlViewAPIImpl`) holds one view spanning every controllable object rather
    # than one per prim.

    @abstractmethod
    def set_dof_position_targets(self, view, data, indices, cast=False):
        """Writes DOF position targets @data at @indices through @view."""

    @abstractmethod
    def set_dof_velocity_targets(self, view, data, indices, cast=False):
        """Writes DOF velocity targets @data at @indices through @view."""

    @abstractmethod
    def set_dof_actuation_forces(self, view, data, indices, cast=False):
        """Writes DOF actuation forces @data at @indices through @view."""

    # ---- Prim transform reads ----

    @abstractmethod
    def get_world_transform_with_scale(self, prim_path):
        """
        Returns:
            Gf.Matrix4d: @prim_path's world transform, including scale, read from wherever this
                backend keeps live poses.
        """

    @abstractmethod
    def get_local_transform_with_scale(self, prim_path):
        """
        Returns:
            Gf.Matrix4d: @prim_path's local (parent-relative) transform, including scale.
        """

    # ---- Engine-specific USD schema authoring ----
    #
    # OmniGibson authors the generic `UsdPhysics.*` schemas itself -- those are engine-agnostic and
    # every backend understands them. These hooks are for whatever an engine needs in addition.

    def apply_rigid_body_schemas(self, prim):
        """Applies any engine-specific rigid-body schema to @prim."""

    def apply_collision_schemas(self, prim):
        """Applies any engine-specific collider schema to @prim."""

    def configure_collision_approximation(self, prim, approximation_type):
        """
        Applies the engine-specific schema and tuning for @approximation_type (one of "convexHull",
        "convexDecomposition", "meshSimplification", "sdf", "none", ...) on @prim.
        """

    def apply_joint_schemas(self, prim):
        """Applies any engine-specific joint schema to @prim."""

    def apply_articulation_schemas(self, prim, self_collisions=False):
        """
        Applies any engine-specific articulation-root schema to @prim, configured for
        @self_collisions.
        """

    def strip_articulation_schemas(self, prim):
        """
        Removes any engine-specific articulation-root schema from @prim (the generic
        `UsdPhysics.ArticulationRootAPI` is removed by the caller).
        """

    def enable_contact_reporting(self, prim):
        """
        Opts @prim into per-body contact reporting, for an engine that needs it requested per body.
        """

    def contact_reporting_enabled(self, prim, visual_only):
        """
        Returns:
            bool: Whether contact reporting is active for @prim. Defaults to every
                non-visual-only body).
        """
        return not visual_only

    def get_collision_api(self, prim):
        """
        Returns:
            None or object: @prim's engine-specific collider API handle, whose attributes the caller
                writes collider settings through, or None if this engine has no such API.
        """
        return None

    def is_mimic_joint(self, prim):
        """
        Returns:
            bool: Whether @prim is a mimic joint (one whose motion is slaved to another joint's).
                Default False.
        """
        return False

    def get_live_world_pose(self, prim_path):
        """Return the live (position, xyzw orientation) world pose of a tracked rigid body, or None if untracked."""
        return None

    # ---- Cloth (backs ClothPrim) ----

    def get_cloth_local_points(self, prim_path):
        """(N, 3) cloth particle positions at @prim_path in the mesh's local frame. Defaults to its USD points."""
        from omnigibson.utils.numpy_utils import vtarray_to_torch

        return vtarray_to_torch(self.sim.stage.GetPrimAtPath(prim_path).GetAttribute("points").Get(), dtype=th.float32)

    def sync_cloth_particles_from_usd(self, prim_path):
        """
        Moves the cloth particles at @prim_path to the USD points just written to its mesh, at rest. Backends that
        simulate cloth from its USD points (e.g. PhysX) do nothing here.
        """
        pass

    def set_cloth_pose(self, prim_path, set_pose):
        """Sets the pose of the cloth mesh at @prim_path by calling @set_pose, moving its particles along with it."""
        set_pose()

    def create_cloth_crumple_walls(self, scene, centers, normals, half_extent):
        """
        Walls that crumple a cloth by pushing in from all four sides: kinematic boxes in @scene whose cloth-facing
        sides are at @centers, facing @normals, sized from the cloth's AABB @half_extent.

        Returns:
            2-tuple:
                - list: the walls, with get/set_position_orientation()
                - float: distance from a wall's position to its cloth-facing side
        """
        from omnigibson.objects.primitive_object import PrimitiveObject

        thickness = half_extent.max().item()
        span = 8.0 * thickness
        walls = []
        for i, (center, normal) in enumerate(zip(centers, normals)):
            wall = PrimitiveObject(
                name=f"crumple_wall_{i}",
                primitive_type="Cube",
                scale=[thickness if abs(normal[0]) > 0.5 else span, thickness if abs(normal[1]) > 0.5 else span, span],
                fixed_base=True,
                kinematic_only=True,
                visible=False,
            )
            scene.add_object(wall)
            wall.set_position_orientation(position=center - normal * thickness / 2.0)
            walls.append(wall)
        return walls, thickness / 2.0

    def remove_cloth_crumple_walls(self, scene, walls):
        """Removes the @walls create_cloth_crumple_walls() made in @scene."""
        for wall in walls:
            scene.remove_object(wall)

    def set_kinematic_world_pose(self, prim):
        """
        Moves the kinematic-only rigid body @prim to the world pose just written to its USD xform, while playing.
        Backends that pick up USD xform changes on their own (e.g. PhysX) do nothing here.
        """
        pass

    # ---- Per-prim articulation view I/O (backs EntityPrim / JointPrim) ----

    @abstractmethod
    def create_articulation_view(self, prim_path):
        """
        Return a handle for the articulation rooted at ``prim_path``, exposing: joint
        position/velocity/effort get+set, position/velocity targets, coriolis/gravity/mass-matrix/
        jacobian, world-pose set, solver iteration counts, and the public ``joint_count``/
        ``joint_dof_counts``/``joint_names``/``joint_dof_offsets``/``dof_path``/``dof_index_of_path``
        DOF-layout accessors, plus ``has_dof_metadata`` reporting whether those accessors are usable
        yet.
        """

    # ---- Per-prim rigid-body view I/O (backs RigidDynamicPrim) ----

    @abstractmethod
    def create_rigid_body_view(self, prim_path):
        """
        Return a handle for the rigid body at ``prim_path``, exposing: linear/angular
        velocity get+set, world-pose get+set, center-of-mass/mass/density get+set, and gravity
        enable/disable.
        """

    # ---- Sleep / wake ----

    @abstractmethod
    def is_asleep(self, prim_path):
        pass

    @abstractmethod
    def wake(self, prim_path):
        pass

    @abstractmethod
    def sleep(self, prim_path):
        pass

    @abstractmethod
    def apply_force_at_pos(self, prim_path, force, pos):
        pass

    @abstractmethod
    def apply_torque(self, prim_path, torque):
        pass

    # ---- Scene queries / raycasts ----

    @abstractmethod
    def raycast_closest(self, *args, **kwargs):
        pass

    def raycast_closest_batch(self, origins, dirs, distances):
        """
        Closest hit for a batch of rays.

        Args:
            origins (list of 3-array): per-ray (x,y,z) world-frame ray origin
            dirs (list of 3-array): per-ray unit-length world-frame ray direction
            distances (list of float): per-ray maximum hit distance

        Returns:
            list of dict: one raycast_closest() result per input ray, in the same order
        """
        return [
            self.raycast_closest(origin=origin, dir=dir, distance=distance)
            for origin, dir, distance in zip(origins, dirs, distances)
        ]

    @abstractmethod
    def raycast_all(self, *args, **kwargs):
        pass

    @abstractmethod
    def overlap_sphere(self, *args, **kwargs):
        pass

    @abstractmethod
    def overlap_box(self, *args, **kwargs):
        pass

    @abstractmethod
    def overlap_mesh(self, *args, **kwargs):
        pass

    @abstractmethod
    def overlap_shape(self, *args, **kwargs):
        pass

    @abstractmethod
    def overlap_sphere_any(self, radius, pos):
        pass

    # ---- Cloth particle state I/O (backs ClothPrim) ----
    # Positions/velocities are always in the WORLD frame -- each backend hides its own internal
    # convention (e.g. a local-mesh-frame USD attribute vs. an already-world-space solver state array).

    @abstractmethod
    def get_cloth_particle_positions(self, prim_path, idxs=None):
        """Return an (N, 3) (or (len(idxs), 3) if idxs given) world-frame particle position tensor."""

    @abstractmethod
    def set_cloth_particle_positions(self, prim_path, positions, idxs=None):
        """Set world-frame particle positions (shape must match get_cloth_particle_positions)."""

    @abstractmethod
    def get_cloth_particle_velocities(self, prim_path):
        """Return an (N, 3) world-frame particle velocity tensor."""

    @abstractmethod
    def set_cloth_particle_velocities(self, prim_path, velocities):
        """Set world-frame particle velocities (shape must match get_cloth_particle_velocities)."""

    @abstractmethod
    def get_cloth_stiffness(self, prim_path):
        """Return a dict with 'bend'/'damping'/'shear'/'stretch' stiffness values for this cloth."""

    @abstractmethod
    def set_cloth_stiffness(self, prim_path, bend=None, damping=None, shear=None, stretch=None):
        """Set any subset of this cloth's bend/damping/shear/stretch stiffness values (None = unchanged)."""

    # ---- Fluid/granular particles ----

    @abstractmethod
    def create_particle_instancer(
        self, system, name, idn, particle_group, positions, velocities, orientations, scales, prototype_indices
    ):
        """
        Create one set of particles for MicroPhysicalParticleSystem @system, which tracks it as @name / @idn.
        Positions and velocities are world-frame (N, 3); velocities, orientations and prototype_indices may be None.

        Returns:
            ParticleInstancer: this backend's handle on the new particles
        """

    # ---- Joint-break events ----

    @abstractmethod
    def is_joint_break_event(self, event):
        pass

    @abstractmethod
    def decode_joint_break_event(self, event):
        """Return the broken joint's prim path as a string, given a raw backend event."""

    # ---- Runtime attachment constraints ----

    def create_attachment_constraint(
        self,
        prim_path,
        joint_type,
        body0,
        body1,
        joint_frame_in_parent_frame_pos,
        joint_frame_in_parent_frame_quat,
        joint_frame_in_child_frame_pos,
        joint_frame_in_child_frame_quat,
    ):
        """
        Rigidly (FixedJoint) or point-wise (SphericalJoint) attaches @body1 to @body0 at runtime, e.g. for
        assisted grasping. This default implementation authors a USD joint for the engine to pick up.

        Args:
            prim_path (str): where a USD joint prim would be created (also used as an identifier)
            joint_type (str): "FixedJoint" or "SphericalJoint"
            body0 (str): prim path of the parent body
            body1 (str): prim path of the child body
            joint_frame_in_parent_frame_pos (th.tensor): joint frame position in @body0's (scaled) frame
            joint_frame_in_parent_frame_quat (th.tensor): joint frame (x,y,z,w) orientation in @body0's frame
            joint_frame_in_child_frame_pos (th.tensor): joint frame position in @body1's (scaled) frame
            joint_frame_in_child_frame_quat (th.tensor): joint frame (x,y,z,w) orientation in @body1's frame

        Returns:
            any: opaque handle to pass to remove_attachment_constraint()
        """
        from omnigibson.utils.usd_utils import create_joint

        return create_joint(
            prim_path=prim_path,
            joint_type=joint_type,
            body0=body0,
            body1=body1,
            enabled=True,
            exclude_from_articulation=True,
            joint_frame_in_parent_frame_pos=joint_frame_in_parent_frame_pos,
            joint_frame_in_parent_frame_quat=joint_frame_in_parent_frame_quat,
            joint_frame_in_child_frame_pos=joint_frame_in_child_frame_pos,
            joint_frame_in_child_frame_quat=joint_frame_in_child_frame_quat,
        )

    def remove_attachment_constraint(self, handle):
        """Removes a constraint previously created by create_attachment_constraint()."""
        import omnigibson as og
        from omnigibson.utils.usd_utils import delete_or_deactivate_prim

        delete_or_deactivate_prim(handle.GetPath().pathString)
        og.sim.update_handles()


class ParticleInstancer(Serializable):
    """
    One set of particles belonging to a MicroPhysicalParticleSystem, as a physics backend stores them. Created by
    PhysicsBackend.create_particle_instancer(). Positions and velocities are world-frame; state is scene-relative.

    Subclasses provide scene, idn, particle_group, add_particles(), remove_particles(), remove(), and the
    particle_positions / velocities / orientations / scales / prototype_ids properties with setters.
    """

    if TYPE_CHECKING:

        @property
        def scene(self) -> Scene: ...

    def remove_all_particles(self):
        self.remove_particles(idxs=th.arange(self.n_particles))

    @property
    def n_particles(self):
        """
        Returns:
            int: Number of particles owned by this instancer
        """
        return len(self.particle_positions)

    @property
    def state_size(self):
        # idn (1), particle_group (1), n_particles (1), and the corresponding states for each particle
        # N * (pos (3) + vel (3) + orn (4) + scale (3) + prototype_id (1))
        return 3 + self.n_particles * 14

    def _dump_state(self):
        if self.particle_positions.numel() == 0 and self.particle_orientations.numel() == 0:
            local_positions, local_orientations = [], []
        else:
            local_positions = []
            local_orientations = []
            for global_pos, global_ori in zip(self.particle_positions, self.particle_orientations):
                local_pos, local_ori = self.scene.convert_world_pose_to_scene_relative(
                    global_pos,
                    global_ori,
                )
                local_positions.append(local_pos)
                local_orientations.append(local_ori)
        return dict(
            idn=self.idn,
            particle_group=self.particle_group,
            n_particles=self.n_particles,
            particle_positions=(
                th.stack(local_positions)
                if len(local_positions) > 0
                else th.empty(0, dtype=th.float32, device=og.sim.device)
            ),
            particle_velocities=self.particle_velocities,
            particle_orientations=(
                th.stack(local_orientations)
                if len(local_orientations) > 0
                else th.empty(0, dtype=th.float32, device=og.sim.device)
            ),
            particle_scales=self.particle_scales,
            particle_prototype_ids=self.particle_prototype_ids,
        )

    def _load_state(self, state):
        # Sanity check the identification number and particle group
        assert self.idn == state["idn"], (
            f"Got mismatch in identification number for this particle instancer when "
            f"loading state! Should be: {self.idn}, got: {state['idn']}."
        )
        assert self.particle_group == state["particle_group"], (
            f"Got mismatch in particle group for this particle "
            f"instancer when loading state! Should be: {self.particle_group}, got: {state['particle_group']}."
        )

        local_positions = state["particle_positions"]
        local_orientations = state["particle_orientations"]
        if local_positions.numel() == 0 and local_orientations.numel() == 0:
            global_positions, global_orientations = th.tensor([]), th.tensor([])
            setattr(self, "particle_positions", global_positions)
            setattr(self, "particle_orientations", global_orientations)
        else:
            # JSON archives decode on the host. Move each array once before applying
            # the scene transform, preserving the per-particle operation order.
            device = self.scene.pose.device
            local_positions = local_positions.to(device)
            local_orientations = local_orientations.to(device)
            global_positions, global_orientations = zip(
                *[
                    self.scene.convert_scene_relative_pose_to_world(local_pos, local_ori)
                    for local_pos, local_ori in zip(local_positions, local_orientations)
                ]
            )
            setattr(self, "particle_positions", th.stack(global_positions))
            setattr(self, "particle_orientations", th.stack(global_orientations))

        # Set values appropriately
        keys = (
            "particle_velocities",
            "particle_scales",
            "particle_prototype_ids",
        )
        for key in keys:
            # Make sure the loaded state is a numpy array, it could have been accidentally casted into a list during
            # JSON-serialization
            val = th.tensor(state[key]) if not isinstance(state[key], th.Tensor) else state[key]
            setattr(self, key, val)

    def serialize(self, state):
        return self.pack_state(state)

    @staticmethod
    def pack_state(state):
        # Compress into a 1D array
        device = state["particle_positions"].device
        return th.cat(
            [
                th.tensor([state["idn"], state["particle_group"], state["n_particles"]], device=device),
                state["particle_positions"].reshape(-1).to(device),
                state["particle_velocities"].reshape(-1).to(device),
                state["particle_orientations"].reshape(-1).to(device),
                state["particle_scales"].reshape(-1).to(device),
                state["particle_prototype_ids"].to(device),
            ]
        )

    def deserialize(self, state):
        # Sanity check the identification number
        assert self.idn == state[0], (
            f"Got mismatch in identification number for this particle instancer when "
            f"deserializing state! Should be: {self.idn}, got: {state[0]}."
        )
        assert self.particle_group == state[1], (
            f"Got mismatch in particle group for this particle "
            f"instancer when deserializing state! Should be: {self.particle_group}, got: {state[1]}."
        )
        return self.unpack_state(state)

    @staticmethod
    def unpack_state(state):
        # De-compress from 1D array
        n_particles = int(state[2])
        state_dict = dict(
            idn=int(state[0]),
            particle_group=int(state[1]),
            n_particles=n_particles,
        )

        # Process remaining keys and reshape automatically
        keys = (
            "particle_positions",
            "particle_velocities",
            "particle_orientations",
            "particle_scales",
            "particle_prototype_ids",
        )
        sizes = ((n_particles, 3), (n_particles, 3), (n_particles, 4), (n_particles, 3), (n_particles,))

        idx = 3
        for key, size in zip(keys, sizes):
            length = math.prod(size)
            state_dict[key] = state[idx : idx + length].reshape(size)
            idx += length

        return state_dict, idx
