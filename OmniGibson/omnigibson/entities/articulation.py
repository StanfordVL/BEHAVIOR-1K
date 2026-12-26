from pathlib import Path
from functools import cached_property
import math
from typing import cast

import networkx as nx
import torch as th

from og_newton_runtime.assets import Topology, read_topology
import omnigibson as og
import omnigibson.utils.transform_utils as T
from omnigibson.macros import create_module_macros, gm
from omnigibson.entities.dynamic import DynamicBodyAPI
from omnigibson.entities.joint import JointLayout, active_articulation, denormalize_positions, normalize_positions
from omnigibson.entities.kinematic import KinematicBodyAPI
from omnigibson.usd.cloth import prepare_cloth_mesh
from omnigibson.usd.stage import require_prim
from omnigibson.usd.transform import PoseFrame, TransformAPI
from omnigibson.utils.constants import JointAxis, JointType, PrimType
from omnigibson.utils.usd_utils import (
    RigidBodyViewAPI,
    absolute_prim_path_to_scene_relative,
    count_joints,
    get_prim_property,
    set_prim_property,
)

# Create settings for this module
# Retain the existing macro namespace for user overrides.
m = create_module_macros(module_path=Path(__file__).parents[1] / "prims" / "entity_prim.py")

# Default sleep threshold for all objects -- see https://docs.omniverse.nvidia.com/extensions/latest/ext_physics/simulation-control/physics-settings.html?highlight=sleep#sleeping
# Mass-normalized kinetic energy threshold below which an actor may go to sleep
m.DEFAULT_SLEEP_THRESHOLD = 0.00005


def _articulation_tree(links, topology: Topology):
    """Build the public graph from the same snapshot used to select the root."""
    names = {link.prim_path: name for name, link in links.items()}
    tree = nx.DiGraph()
    tree.add_nodes_from(names)
    for joint in topology.joints:
        if joint.parent in names and joint.child in names and "Joint" in joint.type_name:
            joint_type = JointType.get_type(joint.type_name.split("Physics")[-1])
            tree.add_edge(joint.parent, joint.child, joint_name=joint.name, joint_type=joint_type)

    # Preserve the original NetworkX relabel order exposed to callers.
    nx.relabel_nodes(tree, names, copy=False)
    assert tree.in_degree(topology.root) == 0, "Root link should have in-degree of 0!"
    assert all(degree == 1 for name, degree in tree.in_degree() if name != topology.root), (
        "All non-root links should have in-degree of 1!"
    )
    return tree


class ArticulationAPI(TransformAPI):
    """Manage an object's links, joint order and state through the active physics backend.

    Loading reads the composed USD hierarchy. A subclass that creates an object from scratch
    must provide its own _load(). Single-link objects also use this interface.

    Args:
        relative_prim_path (str): USD path relative to the scene.
        name (str): Unique name within the scene.
        load_config (dict or None): Optional settings for link configuration, including visual_only and kinematic_only.
    """

    _name: str
    _dynamic_link_type: type
    _kinematic_link_type: type
    _cloth_link_type: type
    _joint_type: type
    _import_topology: Topology | None = None
    # Concrete objects resolve this address using their fixed-base policy.
    articulation_root_path: str | None

    def __init__(
        self,
        relative_prim_path,
        name,
        load_config=None,
    ):
        # Other values that will be filled in at runtime
        self._root_link_name = None  # Name of the root link
        self._n_dof = None
        self._links = None
        self._joints = None
        self._materials = None
        self._visual_only = None
        self._articulation_tree = None
        self._articulation_view = None

        # This needs to be initialized to be used for _load() of PrimitiveObject
        self._prim_type = (
            load_config["prim_type"] if load_config is not None and "prim_type" in load_config else PrimType.RIGID
        )
        assert self._prim_type in iter(PrimType), f"Unknown prim type {self._prim_type}!"

        # Run super init
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            load_config=load_config,
        )

    def _initialize(self):
        # Run super method
        super()._initialize()

        if not self.kinematic_only:
            # Set the default sleep threshold
            self.sleep_threshold = m.DEFAULT_SLEEP_THRESHOLD

        # A retry can reuse links that finished before a later link failed.
        for link in self._require_links().values():
            if not link.initialized:
                link.initialize()

        # Update joint information
        self.update_joints()

        # Re-apply entity scale after physics initialization. Isaac Sim's articulation warmup can reset
        # xformOp:scale on physics bodies with no collision geometry (e.g. meta links), so we enforce
        # consistency here by writing the scale back from the root link's current state.
        self.scale = self.scale

    def _load(self):
        # By default, this prim cannot be instantiated from scratch!
        raise NotImplementedError("By default, an entity prim cannot be created from scratch.")

    def _configure_input_geometry(self):
        """Allow procedural objects to resize their geometry before link creation or cloth remeshing."""

    def _post_load(self):
        self._configure_input_geometry()
        sim = og.require_simulator()
        if self._prim_type == PrimType.CLOTH:
            prepare_cloth_mesh(require_prim(self.prim), sim)

        self.update_links()

        # Prepare the articulation view.
        if self.articulated:
            with sim.editing_usd():
                self._articulation_view = sim.physics_backend.create_articulation_view(
                    f"{self.prim_path}/{self.root_link_name}"
                )

        # Set visual only flag
        # This automatically handles setting collisions / gravity appropriately per-link
        self.visual_only = (
            self._load_config["visual_only"]
            if "visual_only" in self._load_config and self._load_config["visual_only"] is not None
            else False
        ) or gm.VISUAL_ONLY

        links = self._require_links()
        if self._prim_type == PrimType.CLOTH:
            assert not self._visual_only, "Cloth cannot be visual-only."
            assert len(links) == 1, f"Cloth entity prim can only have one link; got: {len(links)}"

        # Globally disable any requested collision links
        for link_name in self.disabled_collision_link_names:
            links[link_name].disable_collisions()

        # Disable any requested collision pairs
        for a_name, b_name in self.disabled_collision_pairs:
            link_a, link_b = links[a_name], links[b_name]
            link_a.add_filtered_collision_pair(prim=link_b)

        # Run super
        super()._post_load()

        assert th.all(self.original_scale == 1.0), "scale should be [1, 1, 1] at the EntityPrim (object) level"

        # Cache material information
        materials = set()
        material_paths = set()
        if sim.render_backend.supports_materials:
            for link in links.values():
                xforms = [link] + list(link.visual_meshes.values()) if self.prim_type == PrimType.RIGID else [link]
                for xform in xforms:
                    if xform.has_material():
                        mat_path = xform.material.prim_path
                        if mat_path not in material_paths:
                            materials.add(xform.material)
                            material_paths.add(mat_path)

        self._materials = materials

    def remove(self) -> None:
        # First remove all joints
        if self._joints is not None:
            for joint in self._joints.values():
                joint.remove()

        # Then links
        if self._links is not None:
            for link in self._links.values():
                link.remove()

        # Finally, remove this prim
        super().remove()

    def _topology(self):
        """Only reuse a snapshot while it describes this composed object."""
        return self._import_topology

    def _joint_counts(self):
        topology = self._topology()
        if topology is None:
            return count_joints(self.prim)
        return topology.movable, topology.fixed, topology.has_attachment

    @staticmethod
    def _retire_bindings(bindings):
        """Persistent USD handles have independent lifetimes. Native views override this hook."""

    def update_links(self):
        """Publish the links and their graph together, in authored child order."""
        root = self.prim
        if not root:
            raise ValueError(f"Cannot refresh links without a bound root for {self.name}")
        topology = self._topology() or read_topology(
            root, link_type="Mesh" if self._prim_type == PrimType.CLOTH else "Xform"
        )
        links = {}
        try:
            for name in topology.links:
                prim = root.GetChild(name)
                link = self._create_link(prim, name, is_root=name == topology.root)
                self._bind_link(link, prim)
                links[name] = link
            tree = _articulation_tree(links, topology)
        except BaseException:
            self._retire_bindings(links)
            raise

        if self._links is not None:
            self._retire_bindings(self._links)
            for key in (
                "link_prim_paths",
                "kinematic_only",
                "has_attachment_points",
                "n_fixed_joints",
                "articulation_root_path",
            ):
                vars(self).pop(key, None)
        self._root_link_name = topology.root
        self._links = links
        self._articulation_tree = tree

    def _create_link(self, prim, name, *, is_root):
        # Fixed child links of a kinematic object must still be dynamic. USD
        # cannot create a joint between two static bodies.
        config = self._load_config
        kinematic = config.get("kinematic_only", False) if is_root else False
        if self._prim_type == PrimType.CLOTH:
            link_type = self._cloth_link_type
        else:
            link_type = self._kinematic_link_type if kinematic else self._dynamic_link_type
        return link_type(
            relative_prim_path=absolute_prim_path_to_scene_relative(self.scene, str(prim.GetPath())),
            name=f"{self.name}:{name}",
            load_config={
                "kinematic_only": kinematic,
                "belongs_to_articulation": self._articulation_view is not None and not is_root,
                "remesh": config.get("remesh", True),
                "xform_props_pre_loaded": config.get("xform_props_pre_loaded", False),
                "scale": config.get("scale"),
                "visual_only": config.get("visual_only", False),
            },
        )

    def _bind_link(self, link, prim):
        link.load(self.scene)

    def update_joints(self):
        """Rebind movable joints in backend order after a model rebuild."""
        if self._joints is not None:
            self._retire_bindings(self._joints)
            for key in ("joint_lower_limits", "joint_upper_limits", "n_fixed_joints", "articulation_root_path"):
                vars(self).pop(key, None)

        # update_handles() must not visit rows from the previous model. If a
        # new binding fails, neither the old nor a partial layout is usable.
        self._joints = {}
        self._n_dof = None
        try:
            self.update_handles()
            view = active_articulation(self)
            self._n_dof = 0
            if view is not None and not self.kinematic_only:
                self._n_dof = view.num_dof
                for index in range(view.joint_count):
                    if view.joint_dof_counts[index]:
                        layout = JointLayout.from_view(view, index)
                        self._joints[layout.name] = self._create_joint(view, layout)

            assert self.n_joints == len(self._joints), (
                f"Expected {self.n_joints} movable joints for {self.name}, found {len(self._joints)}"
            )
            self._update_joint_limits()
        except BaseException:
            self._retire_bindings(self._joints)
            self._joints = self._n_dof = None
            raise

    def _create_joint(self, view, layout):
        joint = self._joint_type(
            relative_prim_path=absolute_prim_path_to_scene_relative(self.scene, layout.path),
            name=f"{self.name}:joint_{layout.name}",
            load_config={"driven": self.is_driven},
            articulation_view=view,
        )
        joint._bind_layout(self.scene, layout)
        return joint

    def _update_joint_limits(self):
        """Scale prismatic limits along their authored axes."""
        scale = self.scale
        if th.allclose(scale, th.ones_like(scale)):
            return

        joints = [joint for joint in self._require_joints().values() if joint.joint_type == JointType.JOINT_PRISMATIC]
        if not joints:
            return

        if th.allclose(scale, scale[0]):
            factors = [scale[0]] * len(joints)
        else:
            assert not self.initialized, "Cannot rescale prismatic joints after nonuniform initialization."
            links = {link.prim_path: link for link in self._require_links().values()}
            # Resolve every parent before writing any limits. A missing parent has no local axis.
            factors = [scale[self._prismatic_scale_axis(joint, links)] for joint in joints]

        for joint, factor in zip(joints, factors):
            joint.lower_limit = joint.lower_limit * factor
            joint.upper_limit = joint.upper_limit * factor

    @staticmethod
    def _prismatic_scale_axis(joint, links):
        """Return the dominant object-space axis of the joint's authored translation."""
        parent = links.get(joint.body0)
        if parent is None:
            raise ValueError(f"Cannot scale prismatic joint {joint.prim_path}: unknown parent {joint.body0}")

        _, link_orientation = TransformAPI.get_position_orientation(parent, frame="parent")
        rotation = joint.get_attribute("physics:localRot0")
        local_orientation = th.tensor(
            [*rotation.GetImaginary(), rotation.GetReal()], dtype=th.float32, device=link_orientation.device
        )
        orientation = T.quat_multiply(quaternion1=local_orientation, quaternion0=link_orientation)
        axis = th.zeros(3, device=link_orientation.device)
        axis[JointAxis.index(joint.axis)] = 1.0
        return th.argmax(th.abs(T.quat2mat(orientation) @ axis))

    @property
    def is_driven(self) -> bool:
        """
        Returns:
            bool: Whether this object is actively controlled/driven or not
        """
        return False

    @property
    def prim_type(self):
        """
        Returns:
            str: Type of this entity prim, one of omnigibson.utils.constants.PrimType
        """
        return self._prim_type

    @property
    def articulated(self):
        """
        Returns:
             bool: Whether this prim is articulated or not
        """
        return self.articulation_root_path is not None

    @property
    def root_link_name(self):
        """
        Returns:
            str: Name of this entity's root link
        """
        return self._root_link_name

    @property
    def root_link(self):
        """
        Returns:
            RigidBodyAPI or ClothAPI: Root link of this object
        """
        return self._require_links()[self.root_link_name]

    @property
    def root_prim(self):
        """
        Returns:
            UsdPrim: Root prim object associated with the root link of this object prim
        """
        # The root prim belongs to the link with name root_link_name
        return self.root_link.prim

    @property
    def n_dof(self):
        """
        Returns:
            int: number of DoFs of the object
        """
        return self._n_dof

    @property
    def n_joints(self):
        """
        Returns:
            int: Number of joints owned by this articulation
        """
        if self.initialized:
            num = len(self._require_joints())
        else:
            num, _, _ = self._joint_counts()
        return num

    @cached_property
    def n_fixed_joints(self):
        """
        Returns:
        int: Number of fixed joints owned by this articulation
        """
        # If the articulation view is available, use it.
        view = active_articulation(self)
        if view and view.has_dof_metadata:
            return sum(1 for joint_dof in view.joint_dof_counts if joint_dof == 0)

        _, num, _ = self._joint_counts()
        return num

    @property
    def n_links(self):
        """
        Returns:
            int: Number of links owned by this articulation
        """
        return len(self._require_links())

    def _require_joints(self):
        if self._joints is None:
            raise RuntimeError(f"{self.name} has no initialized joints")
        return self._joints

    @property
    def joints(self):
        """
        Returns:
            dict: Movable joints by name, in articulation order. Each joint implements JointAPI.
        """
        return self._joints

    def _require_links(self):
        if self._links is None:
            raise RuntimeError(f"{self.name} has no loaded links")
        return self._links

    @property
    def links(self):
        """
        Returns:
            dict: Links by name, in load order. Each link implements RigidBodyAPI or ClothAPI.
        """
        return self._links

    @cached_property
    def link_prim_paths(self):
        return [link.prim_path for link in self._require_links().values()]

    @cached_property
    def has_attachment_points(self):
        """
        Returns:
            bool: Whether this object has any attachment points
        """
        _, _, has_attachment = self._joint_counts()
        return has_attachment

    @property
    def articulation_tree(self):
        return self._articulation_tree

    def get_fixed_link_names_in_subtree(self, subtree_root_link_name=None):
        """
        Find all the links that are fixed to a given search subtree root link.

        If the subtree root link name is not provided, the object's root link will be used.
        """
        if subtree_root_link_name is None:
            subtree_root_link_name = self.root_link_name
        tree = self.articulation_tree
        if tree is None:
            raise RuntimeError("The articulation tree must be built before traversing fixed joints")
        is_edge_fixed = lambda f, t: tree[f][t]["joint_type"] == JointType.JOINT_FIXED
        only_fixed_joints = nx.subgraph_view(tree, filter_edge=is_edge_fixed)
        return nx.descendants(only_fixed_joints, subtree_root_link_name) | {subtree_root_link_name}

    @property
    def materials(self):
        """
        Loop through each link and their visual meshes to gather all the materials that belong to this object

        Returns:
            set of MaterialPrim: a set of MaterialPrim that belongs to this object
        """
        return self._materials

    @property
    def visual_only(self):
        """
        Returns:
            bool: Whether this link is a visual-only link (i.e.: no gravity or collisions applied)
        """
        return self._visual_only

    @visual_only.setter
    def visual_only(self, val):
        """
        Sets the visual only state of this link

        Args:
            val (bool): Whether this link should be a visual-only link (i.e.: no gravity or collisions applied)
        """
        # Iterate over all owned links and set their respective visual-only properties accordingly
        for link in self._require_links().values():
            link.visual_only = val

        # Also set the internal value
        self._visual_only = val

    def enable_gravity(self) -> None:
        """
        Enables gravity for this entity
        """
        for link in self._require_links().values():
            if isinstance(link, DynamicBodyAPI):
                link.enable_gravity()

    def disable_gravity(self) -> None:
        """
        Disables gravity for this entity
        """
        for link in self._require_links().values():
            if isinstance(link, DynamicBodyAPI):
                link.disable_gravity()

    def reset(self):
        """
        Resets this entity to some default, pre-defined state
        """
        # Make sure simulation is playing, otherwise, we cannot reset because physx requires active running
        # simulation in order to set joints
        assert og.require_simulator().is_playing(), (
            "Simulator must be playing in order to reset controllable object's joints!"
        )

        # If this is a cloth, reset the particle positions
        if self.prim_type == PrimType.CLOTH:
            self.root_link.reset()

        # Otherwise, set all joints to have 0 position and 0 velocity if this object has joints
        elif self.n_joints > 0:
            count = self._require_dof_count()
            self.set_joint_positions(positions=th.zeros(count), drive=False)
            self.set_joint_velocities(velocities=th.zeros(count), drive=False)

    def _require_dof_count(self) -> int:
        count = self.n_dof
        if count is None:
            raise RuntimeError(f"Joint layout for {self.name} has not been initialized")
        return count

    def _require_articulation_view(self):
        view = active_articulation(self)
        if view is None:
            raise RuntimeError(f"No articulation view for {self.name}")
        return view

    def set_joint_positions(self, positions, indices=None, normalized=False, drive=False):
        """
        Set the joint positions (both actual value and target values) in simulation. Note: only works if the simulator
        is actively running!

        Args:
            positions (th.tensor): positions to set. This should be n-DOF length if all joints are being set,
                or k-length (k < n) if specific indices are being set. In this case, the length of @positions must
                be the same length as @indices!
            indices (None or k-array): If specified, should be k (k < n) length array of specific DOF positions to set.
                Default is None, which assumes that all joints are being set.
            normalized (bool): Whether the inputted joint positions should be interpreted as normalized values. Default
                is False
            drive (bool): Whether the positions being set are values that should be driven naturally by this entity's
                motors or manual values to immediately set. Default is False, corresponding to an instantaneous
                setting of the positions
        """
        # Run sanity checks -- make sure that we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        # Possibly de-normalize the inputs
        if normalized:
            positions = denormalize_positions(positions, self.joint_lower_limits, self.joint_upper_limits, indices)

        # Set the DOF states
        sim = og.require_simulator()
        with sim.editing_usd():
            view = self._require_articulation_view()
            if drive:
                view.set_joint_position_targets(positions, joint_indices=indices)
            else:
                view.set_joint_positions(positions, joint_indices=indices)
        if not drive:
            sim.sync_physx_to_fabric()

        # Tensorized state caches (AABB / Touching / Adjacency / ...) read from pose tensors
        # that are now one frame behind. Flag them as stale so the next state read forces a
        # refresh via the lazy-refresh gate in TensorizedState._get_value.
        from omnigibson.object_states.tensorized_state import TensorizedState

        TensorizedState.caches_dirty = True

    def set_joint_velocities(self, velocities, indices=None, normalized=False, drive=False):
        """
        Set the joint velocities (both actual value and target values) in simulation. Note: only works if the simulator
        is actively running!

        Args:
            velocities (th.tensor): velocities to set. This should be n-DOF length if all joints are being set,
                or k-length (k < n) if specific indices are being set. In this case, the length of @velocities must
                be the same length as @indices!
            indices (None or k-array): If specified, should be k (k < n) length array of specific DOF velocities to set.
                Default is None, which assumes that all joints are being set.
            normalized (bool): Whether the inputted joint velocities should be interpreted as normalized values. Default
                is False
            drive (bool): Whether the velocities being set are values that should be driven naturally by this entity's
                motors or manual values to immediately set. Default is False, corresponding to an instantaneous
                setting of the velocities
        """
        # Run sanity checks -- make sure we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        # Possibly de-normalize the inputs
        if normalized:
            limits = self.max_joint_velocities
            velocities = velocities * (limits if indices is None else limits[indices])

        # Set the DOF states
        sim = og.require_simulator()
        with sim.editing_usd():
            view = self._require_articulation_view()
            if drive:
                view.set_joint_velocity_targets(velocities, joint_indices=indices)
            else:
                view.set_joint_velocities(velocities, joint_indices=indices)

    def set_joint_efforts(self, efforts, indices=None, normalized=False):
        """
        Set the joint efforts (both actual value and target values) in simulation. Note: only works if the simulator
        is actively running!

        Args:
            efforts (th.tensor): efforts to set. This should be n-DOF length if all joints are being set,
                or k-length (k < n) if specific indices are being set. In this case, the length of @efforts must
                be the same length as @indices!
            indices (None or k-array): If specified, should be k (k < n) length array of specific DOF efforts to set.
                Default is None, which assumes that all joints are being set.
            normalized (bool): Whether the inputted joint efforts should be interpreted as normalized values. Default
                is False
        """
        # Run sanity checks -- make sure we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        # Possibly de-normalize the inputs
        if normalized:
            limits = self.max_joint_efforts
            efforts = efforts * (limits if indices is None else limits[indices])

        # Set the DOF states
        with og.require_simulator().editing_usd():
            self._require_articulation_view().set_joint_efforts(efforts, joint_indices=indices)

    def update_handles(self):
        """
        Updates all internal handles for this prim, in case they change since initialization
        """
        sim = og.require_simulator()
        assert sim.is_playing(), "Simulator must be playing if updating handles!"

        # Reinitialize the articulation view
        view = active_articulation(self)
        if view is not None:
            view.initialize(sim.physics_backend.physics_sim_view)

        # Update all links and joints as well
        for link in self._require_links().values():
            if not link.initialized:
                link.initialize()
            link.update_handles()

        for joint in self._require_joints().values():
            if not joint.initialized:
                joint.initialize()
            joint.update_handles()

    def get_joint_positions(self, normalized=False):
        """
        Grabs this entity's joint positions

        Args:
            normalized (bool): Whether returned values should be normalized to range [-1, 1] based on limits or not.

        Returns:
            n-array: n-DOF length array of positions
        """
        # Run sanity checks -- make sure we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        view = self._require_articulation_view()
        joint_positions = view.get_joint_positions().view(self._require_dof_count())

        # Possibly normalize values when returning
        return (
            normalize_positions(joint_positions, self.joint_lower_limits, self.joint_upper_limits)
            if normalized
            else joint_positions
        )

    def get_joint_dof_types(self):
        """
        Per-DOF type mask for this articulation's joints.

        Each articulation view reports this itself, so that whatever engine-specific DOF-type
        representation it has (PhysX's `omni.physics.tensors.DofType` enum, which is not even
        importable without Kit) never leaves the backend. The resulting boolean tensor can be used
        directly with ``th.where`` to pick per-DOF-type values (e.g. degree-vs-meter thresholds).

        Returns:
            th.Tensor: (n_dof,) boolean tensor. True for rotational DOFs, False for translational.
        """
        return th.as_tensor(
            self._require_articulation_view().get_dof_is_rotational(), device=og.require_simulator().device
        )

    def get_joint_velocities(self, normalized=False):
        """
        Grabs this entity's joint velocities

        Args:
            normalized (bool): Whether returned values should be normalized to range [-1, 1] based on limits or not.

        Returns:
            n-array: n-DOF length array of velocities
        """
        # Run sanity checks -- make sure we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        view = self._require_articulation_view()
        joint_velocities = view.get_joint_velocities().view(self._require_dof_count())

        # Possibly normalize values when returning
        return joint_velocities / self.max_joint_velocities if normalized else joint_velocities

    def get_joint_efforts(self, normalized=False):
        """
        Grabs this entity's "measured" joint efforts

        Args:
            normalized (bool): Whether returned values should be normalized to range [-1, 1] based on limits or not.

        Returns:
            n-array: n-DOF length array of efforts
        """
        # Run sanity checks -- make sure we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        view = self._require_articulation_view()
        joint_efforts = view.get_measured_joint_efforts().view(self._require_dof_count())

        # Possibly normalize values when returning
        return joint_efforts / self.max_joint_efforts if normalized else joint_efforts

    def get_joint_position_targets(self, normalized=False):
        """
        Grabs this entity's joint position targets

        Args:
            normalized (bool): Whether returned values should be normalized to range [-1, 1] based on limits or not.

        Returns:
            n-array: n-DOF length array of position targets
        """
        # Run sanity checks -- make sure we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        view = self._require_articulation_view()
        joint_positions = cast(th.Tensor, view.get_joint_position_targets()).view(self._require_dof_count())

        # Possibly normalize values when returning
        return (
            normalize_positions(joint_positions, self.joint_lower_limits, self.joint_upper_limits)
            if normalized
            else joint_positions
        )

    def get_joint_velocity_targets(self, normalized=False):
        """
        Grabs this entity's joint velocity targets

        Args:
            normalized (bool): Whether returned values should be normalized to range [-1, 1] based on limits or not.

        Returns:
            n-array: n-DOF length array of velocity targets
        """
        # Run sanity checks -- make sure we are articulated
        assert self.n_joints > 0, "Tried to call method not intended for entity prim with no joints!"

        view = self._require_articulation_view()
        joint_velocities = cast(th.Tensor, view.get_joint_velocity_targets()).view(self._require_dof_count())

        # Possibly normalize values when returning
        return joint_velocities / self.max_joint_velocities if normalized else joint_velocities

    def set_linear_velocity(self, velocity: th.Tensor):
        """
        Sets the linear velocity of the root prim in stage.

        Args:
            velocity (th.tensor): linear velocity to set the rigid prim to, in the world frame. Shape (3,).
        """
        self.root_link.set_linear_velocity(velocity)

    def get_linear_velocity(self):
        """
        Gets the linear velocity of the root prim in stage.

        Returns:
            velocity (th.tensor): linear velocity to set the rigid prim to, in the world frame. Shape (3,).
        """
        return self.root_link.get_linear_velocity()

    def set_angular_velocity(self, velocity):
        """
        Sets the angular velocity of the root prim in stage.

        Args:
            velocity (th.tensor): angular velocity to set the rigid prim to, in the world frame. Shape (3,).
        """
        self.root_link.set_angular_velocity(velocity)

    def get_angular_velocity(self):
        """Gets the angular velocity of the root prim in stage.

        Returns:
            velocity (th.tensor): angular velocity to set the rigid prim to, in the world frame. Shape (3,).
        """
        return self.root_link.get_angular_velocity()

    def get_relative_linear_velocity(self):
        """
        Returns:
            3-array: (x,y,z) Linear velocity of root link in its own frame
        """
        return T.quat2mat(self.get_position_orientation()[1]).T @ self.get_linear_velocity()

    def get_relative_angular_velocity(self):
        """
        Returns:
            3-array: (ax,ay,az) angular velocity of root link in its own frame
        """
        return T.quat2mat(self.get_position_orientation()[1]).T @ self.get_angular_velocity()

    def set_position_orientation(self, position=None, orientation=None, frame: PoseFrame = "world"):
        """
        Set the position and orientation of entry prim object.

        Args:
            position (None or 3-array): The position to set the object to. If None, the position is not changed.
            orientation (None or 4-array): The orientation to set the object to. If None, the orientation is not changed.
            frame (PoseFrame): Only world and scene frames are valid for a physics pose.
                scene frame sets position relative to the scene.
        """
        assert frame in ["world", "scene"], f"Invalid frame '{frame}'. Must be 'world', or 'scene'."

        # If the simulation is stopped, we can just move the entity prim directly. This is appropriate because
        # it's the only numerically stable way to move the root link and all of the child links together.
        # It does create a dual path for places where the transform might end up being set, but is a necessary evil.
        # In this case, we also want to make sure that the root link does not have a relative pose to the entity prim.
        sim = og.require_simulator()
        if sim.is_stopped():
            this_position, this_orientation = TransformAPI.get_position_orientation(self, frame=frame)
            root_link_position, root_link_orientation = self.root_link.get_position_orientation(frame=frame)
            assert th.allclose(this_position, root_link_position, atol=1e-2), (
                "Position mismatch between entity prim and root link"
            )
            assert th.allclose(this_orientation, root_link_orientation, atol=1e-2), (
                "Orientation mismatch between entity prim and root link"
            )
            TransformAPI.set_position_orientation(self, position=position, orientation=orientation, frame=frame)
            if self.kinematic_only:
                RigidBodyViewAPI.invalidate_kinematic(
                    [link for link in self._require_links().values() if isinstance(link, KinematicBodyAPI)]
                )
        else:
            # Otherwise, we simply move the object in PhysX and force it to update Fabric, too.
            if self.articulated:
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
                    assert self.scene is not None, (
                        "cannot set position and orientation relative to scene without a scene"
                    )
                    position, orientation = self.scene.convert_scene_relative_pose_to_world(position, orientation)

                # Check that the articulation view is valid and can write directly to PhysX
                view = self._require_articulation_view()
                assert view.is_physics_handle_valid(), (
                    "Unexpected: articulation view is not valid while simulation is playing."
                )
                view.set_world_poses(positions=position[None, :], orientations=orientation[None, [3, 0, 1, 2]])
                sim.sync_physx_to_fabric()

                # Tensorized state caches (AABB / Touching / Adjacency / ...) read from pose tensors
                # that are now one frame behind. Flag them as stale so the next state read forces a
                # refresh via the lazy-refresh gate in TensorizedState._get_value.
                from omnigibson.object_states.tensorized_state import TensorizedState

                TensorizedState.caches_dirty = True
            else:
                self.root_link.set_position_orientation(position=position, orientation=orientation, frame=frame)

    def get_position_orientation(self, frame: PoseFrame = "world", clone=True):
        """
        Gets prim's pose with respect to the specified frame.

        Args:
            frame (Literal): frame to get the pose with respect to. Default to world.
                scene frame get position relative to the scene.
            clone (bool): Whether to clone the underlying tensor buffer or not

        Returns:
            2-tuple:
                - th.Tensor: (x,y,z) position in the specified frame
                - th.Tensor: (x,y,z,w) quaternion orientation in the specified frame
        """
        assert frame in ["world", "scene"], f"Invalid frame '{frame}'. Must be 'world' or 'scene'."

        return self.root_link.get_position_orientation(frame=frame, clone=clone)

    # TODO: Is the omni joint damping (used for driving motors) same as dissipative joint damping (what we had in pb)?
    @property
    def joint_damping(self):
        """
        Returns:
            n-array: joint damping values for this prim
        """
        return th.cat([joint.damping for joint in self._require_joints().values()])

    # TODO: These are cached, but they are not updated when the joint limit is changed
    @cached_property
    def joint_lower_limits(self):
        """
        Returns:
            n-array: minimum values for this robot's joints. If joint does not have a range, returns -1000
                for that joint
        """
        return th.tensor(
            [joint.lower_limit for joint in self._require_joints().values()], device=og.require_simulator().device
        )

    # TODO: These are cached, but they are not updated when the joint limit is changed
    @cached_property
    def joint_upper_limits(self):
        """
        Returns:
            n-array: maximum values for this robot's joints. If joint does not have a range, returns 1000
                for that joint
        """
        return th.tensor(
            [joint.upper_limit for joint in self._require_joints().values()], device=og.require_simulator().device
        )

    @property
    def joint_range(self):
        """
        Returns:
            n-array: joint range values for this robot's joints
        """
        return self.joint_upper_limits - self.joint_lower_limits

    @property
    def max_joint_velocities(self):
        """
        Returns:
            n-array: maximum velocities for this robot's joints
        """
        return th.tensor(
            [joint.max_velocity for joint in self._require_joints().values()], device=og.require_simulator().device
        )

    @property
    def max_joint_efforts(self):
        """
        Returns:
            n-array: maximum efforts for this robot's joints
        """
        return th.tensor(
            [joint.max_effort for joint in self._require_joints().values()], device=og.require_simulator().device
        )

    @property
    def joint_position_limits(self):
        """
        Returns:
            2-tuple:
                - n-array: min joint position limits, where each is an n-DOF length array
                - n-array: max joint position limits, where each is an n-DOF length array
        """
        return self.joint_lower_limits, self.joint_upper_limits

    @property
    def joint_velocity_limits(self):
        """
        Returns:
            2-tuple:
                - n-array: min joint velocity limits, where each is an n-DOF length array
                - n-array: max joint velocity limits, where each is an n-DOF length array
        """
        return -self.max_joint_velocities, self.max_joint_velocities

    @property
    def joint_effort_limits(self):
        """
        Returns:
            2-tuple:
                - n-array: min joint effort limits, where each is an n-DOF length array
                - n-array: max joint effort limits, where each is an n-DOF length array
        """
        return -self.max_joint_efforts, self.max_joint_efforts

    @property
    def joint_at_limits(self):
        """
        Returns:
            n-array: n-DOF length array specifying whether joint is at its limit,
                with 1.0 --> at limit, otherwise 0.0
        """
        return 1.0 * (th.abs(self.get_joint_positions(normalized=True)) > 0.99)

    @property
    def joint_has_limits(self):
        """
        Returns:
            n-array: n-DOF length array specifying whether joint has a limit or not
        """
        return th.tensor([j.has_limit for j in self._require_joints().values()], device=og.require_simulator().device)

    @property
    def disabled_collision_link_names(self):
        """
        Returns:
            list of str: List of link names for this entity whose collisions should be globally disabled
        """
        return []

    @property
    def disabled_collision_pairs(self):
        """
        Returns:
            list of (str, str): List of rigid body collision pairs to disable within this object prim.
                Default is an empty list (no pairs)
        """
        return []

    @property
    def scale(self):
        # Object scale is relative to each link's original, possibly nonuniform scale.
        return self.root_link.scale / self.root_link.original_scale

    @scale.setter
    def scale(self, scale):
        # Scale each link in its own frame to keep the meshes aligned as joints rotate.
        for link in self._require_links().values():
            link.scale = scale * link.original_scale

    @property
    def _articulation_stage_path(self):
        """Validate the object or floating root link before using a path-based API."""
        path = self.articulation_root_path
        if path == self.prim_path:
            return self._stage_path
        if path == self.root_link.prim_path:
            return self.root_link._stage_path
        return path

    @property
    def solver_position_iteration_count(self):
        """Number of position iterations authored for the PhysX solver."""
        if self.articulated:
            return get_prim_property(self._articulation_stage_path, "physxArticulation:solverPositionIterationCount")
        return self.root_link.solver_position_iteration_count

    @solver_position_iteration_count.setter
    def solver_position_iteration_count(self, count):
        if self.articulated:
            with og.require_simulator().editing_usd():
                set_prim_property(
                    self._articulation_stage_path, "physxArticulation:solverPositionIterationCount", count
                )
        else:
            for link in self._require_links().values():
                link.solver_position_iteration_count = count

    @property
    def solver_velocity_iteration_count(self):
        """Number of velocity iterations authored for the PhysX solver."""
        if self.articulated:
            return get_prim_property(self._articulation_stage_path, "physxArticulation:solverVelocityIterationCount")
        return self.root_link.solver_velocity_iteration_count

    @solver_velocity_iteration_count.setter
    def solver_velocity_iteration_count(self, count):
        if self.articulated:
            with og.require_simulator().editing_usd():
                set_prim_property(
                    self._articulation_stage_path, "physxArticulation:solverVelocityIterationCount", count
                )
        else:
            for link in self._require_links().values():
                link.solver_velocity_iteration_count = count

    @property
    def stabilization_threshold(self):
        """Stabilization threshold for the articulation or its rigid links."""
        if self.articulated:
            return get_prim_property(self._articulation_stage_path, "physxArticulation:stabilizationThreshold")
        return self.root_link.stabilization_threshold

    @stabilization_threshold.setter
    def stabilization_threshold(self, threshold):
        if self.articulated:
            # This setter is used inside the caller's USD edit block.
            set_prim_property(self._articulation_stage_path, "physxArticulation:stabilizationThreshold", threshold)
        else:
            for link in self._require_links().values():
                link.stabilization_threshold = threshold

    @property
    def sleep_threshold(self):
        """Sleep threshold for the articulation or its rigid links."""
        if self.articulated:
            return get_prim_property(self._articulation_stage_path, "physxArticulation:sleepThreshold")
        return self.root_link.sleep_threshold

    @sleep_threshold.setter
    def sleep_threshold(self, threshold):
        if self.articulated:
            with og.require_simulator().editing_usd():
                set_prim_property(self._articulation_stage_path, "physxArticulation:sleepThreshold", threshold)
        else:
            for link in self._require_links().values():
                link.sleep_threshold = threshold

    @property
    def is_asleep(self):
        """Whether this simulated body or articulation is sleeping."""
        if self.kinematic_only or self.prim_type != PrimType.RIGID:
            return False
        if self.articulated:
            return og.require_simulator().physics_backend.is_asleep(self._articulation_stage_path)
        return self.root_link.is_asleep

    @property
    def self_collisions(self):
        """Whether this articulation permits self-collisions."""
        return get_prim_property(self._articulation_stage_path, "physxArticulation:enabledSelfCollisions")

    @cached_property
    def kinematic_only(self):
        """
        Returns:
            bool: Whether this object is a kinematic-only object (otherwise, it is a rigid body). A kinematic-only
                object is not subject to simulator dynamics, and remains fixed unless the user explicitly sets the
                body's pose / velocities. See https://docs.omniverse.nvidia.com/app_create/prod_extensions/ext_physics/rigid-bodies.html?highlight=rigid%20body%20enabled#kinematic-rigid-bodies
                for more information
        """
        return isinstance(self.root_link, KinematicBodyAPI)

    @property
    def collision_points_world(self):
        """Get all collision points in world coordinates.

        For cloth objects, returns particle positions.
        For rigid objects, returns collision boundary points from all links.
        """
        if self._prim_type == PrimType.CLOTH:
            return self.root_link.compute_particle_positions()
        else:
            points_world = [link.collision_boundary_points_world for link in self._require_links().values()]
            return th.cat([p for p in points_world if p is not None], dim=0)

    @property
    def aabb(self):
        """Compute axis-aligned bounding box from collision mesh points."""
        points = self.collision_points_world
        if self._prim_type == PrimType.CLOTH:
            particle_contact_offset = self.root_link.cloth_system.particle_contact_offset
            aabb_lo = th.min(points, dim=0).values - particle_contact_offset
            aabb_hi = th.max(points, dim=0).values + particle_contact_offset
        else:
            aabb_lo = th.min(points, dim=0).values
            aabb_hi = th.max(points, dim=0).values
        return aabb_lo, aabb_hi

    @property
    def aabb_extent(self):
        """
        Get this xform's actual bounding box extent

        Returns:
            3-array: (x,y,z) bounding box
        """
        min_corner, max_corner = self.aabb
        return max_corner - min_corner

    @property
    def aabb_center(self):
        """
        Get this xform's actual bounding box center

        Returns:
            3-array: (x,y,z) bounding box center
        """
        min_corner, max_corner = self.aabb
        return (max_corner + min_corner) / 2.0

    def get_coriolis_and_centrifugal_forces(self, clone=True):
        """
        Args:
            clone (bool): Whether to clone the underlying tensor buffer or not

        Returns:
            n-array: (N,) shaped per-DOF coriolis and centrifugal forces experienced by the entity, if articulated
        """
        assert self.articulated, "Cannot get coriolis and centrifugal forces for non-articulated entity!"
        view = self._require_articulation_view()
        return view.get_coriolis_and_centrifugal_forces(clone=clone).view(self._require_dof_count())

    def get_generalized_gravity_forces(self, clone=True):
        """
        Args:
            clone (bool): Whether to clone the underlying tensor buffer or not

        Returns:
            n-array: (N, N) shaped per-DOF gravity forces, if articulated
        """
        assert self.articulated, "Cannot get generalized gravity forces for non-articulated entity!"
        view = self._require_articulation_view()
        return view.get_generalized_gravity_forces(clone=clone).view(self._require_dof_count())

    def get_mass_matrix(self, clone=True):
        """
        Args:
            clone (bool): Whether to clone the underlying tensor buffer or not

        Returns:
            n-array: (N, N) shaped per-DOF mass matrix, if articulated
        """
        assert self.articulated, "Cannot get mass matrix for non-articulated entity!"
        view = self._require_articulation_view()
        count = self._require_dof_count()
        return view.get_mass_matrices(clone=clone).view(count, count)

    def get_jacobian(self, clone=True):
        """
        Args:
            clone (bool): Whether to clone the underlying tensor buffer or not

        Returns:
            n-array: (N_links - 1 [+ 1], 6, N_dof [+ 6]) shaped per-link jacobian, if articulated. Note that the first
                dimension is +1 and the final dimension is +6 if the entity does not have a fixed base
                (i.e.: there is an additional "floating" joint tying the robot to the world frame)
        """
        assert self.articulated, "Cannot get jacobian for non-articulated entity!"
        return self._require_articulation_view().get_jacobians(clone=clone).squeeze(dim=0)

    def get_relative_jacobian(self, clone=True):
        """
        Args:
            clone (bool): Whether to clone the underlying tensor buffer or not

        Returns:
            n-array: (N_links - 1 [+ 1], 6, N_dof [+ 6]) shaped per-link relative jacobian, if articulated (expressed in
                this entity's base frame). Note that the first dimension is +1 and the final dimension is +6 if the
                entity does not have a fixed base (i.e.: there is an additional "floating" joint tying the robot to
                the world frame)
        """
        jac = self.get_jacobian(clone=clone)
        ori_t = T.quat2mat(self.get_position_orientation()[1]).T
        tf = th.zeros((1, 6, 6), dtype=th.float32, device=ori_t.device)
        tf[:, :3, :3] = ori_t
        tf[:, 3:, 3:] = ori_t
        return tf @ jac

    def wake(self):
        """
        Enable physics for this articulation
        """
        if self.articulated:
            og.require_simulator().physics_backend.wake(self._articulation_stage_path)
        else:
            for link in self._require_links().values():
                if isinstance(link, DynamicBodyAPI):
                    link.wake()

    def sleep(self):
        """
        Disable physics for this articulation
        """
        if self.articulated:
            og.require_simulator().physics_backend.sleep(self._articulation_stage_path)
        else:
            for link in self._require_links().values():
                if isinstance(link, DynamicBodyAPI):
                    link.sleep()

    def keep_still(self):
        """Stop the base and joints, then wake the articulation."""
        if self.kinematic_only:
            return
        sim = og.require_simulator()
        self.set_linear_velocity(velocity=th.zeros(3, device=sim.device))
        self.set_angular_velocity(velocity=th.zeros(3, device=sim.device))
        if self.initialized and self._joints:
            self._keep_joints_still(self._joints.values())
        self.wake()

    def _keep_joints_still(self, joints):
        for joint in joints:
            joint.keep_still()

    def _dump_state(self):
        # We don't call super, instead, this state is simply the root link state and all joint states
        state = dict(is_asleep=self.is_asleep, root_link=self.root_link._dump_state())
        if self.n_joints > 0:
            state["joint_pos"] = self.get_joint_positions()
            state["joint_vel"] = self.get_joint_velocities()

            # We do NOT save joint pos / vel targets because this is only relevant for motorized joints (e.g.: robots).
            # Such control (a) only relies on the joint state, and not joint targets, when computing control, and
            # (b) these targets will be immediately overwritten as soon as the next physics step occurs.
            # In other words, when loading the sim state, we will load the joint pos / vel and the controller state (e.g. goal)
            # and then when we take a physics step, right before the physics step actually occurs, @og.sim._on_physics_step()
            # will be called, which computes the control based on the just-loaded joint state and overwrites the joint targets with the new control.
            # So because these values are not used and require additional memory / compute, we do not save targets

        return state

    def _load_state(self, state):
        restore_sleep = False
        if state.get("is_asleep", False):
            pos, orn = state["root_link"]["pos"], state["root_link"]["ori"]
            cur_pos, cur_orn = self.get_position_orientation()
            same_pos = bool(th.allclose(cur_pos, pos, rtol=0.0, atol=1e-7))
            same_orn = bool((1.0 - th.abs(th.dot(cur_orn, orn))) < 1e-7)
            restore_sleep = same_pos and same_orn

        # Load base link state and joint states
        self.root_link._load_state(state=state["root_link"])

        # TODO: Remove this backwards-compatible part once we re-sample scenes
        if "joints" in state:
            for joint_name, joint_state in state["joints"].items():
                self._require_joints()[joint_name]._load_state(state=joint_state)

        elif self.n_joints > 0:
            self.set_joint_positions(state["joint_pos"])
            self.set_joint_velocities(state["joint_vel"])

        if restore_sleep:
            self.sleep()
        else:
            self.wake()

    def serialize(self, state):
        # We serialize by first flattening the root link state and then iterating over all joints and
        # adding them to the a flattened array
        root_link_state = self.root_link.serialize(state=state["root_link"])
        # is_asleep is a plain bool (not already a device-tagged tensor coming from physics state), so
        # it must be placed on whatever device the rest of this object's state lives on explicitly --
        # th.tensor(...) with no device defaults to CPU, which silently breaks th.cat below whenever
        # physics state lives on CUDA (e.g. USE_GPU_DYNAMICS=True).
        state_flat = [
            th.tensor([state["is_asleep"]], dtype=th.int, device=root_link_state.device),
            root_link_state,
        ]
        if self.n_joints > 0:
            state_flat += [
                state["joint_pos"],
                state["joint_vel"],
            ]

        return th.cat(state_flat)

    def deserialize(self, state):
        # Get sleep state first
        is_asleep = bool(state[0].item())
        # We deserialize by first de-flattening the root link state and then iterating over all joints and
        # sequentially grabbing from the flattened state array, incrementing along the way
        root_link_state, idx = self.root_link.deserialize(state=state[1:])
        idx += 1  # Incremented 1 from is_asleep value
        state_dict = dict(is_asleep=is_asleep, root_link=root_link_state)
        if self.n_joints > 0:
            for jnt_state in ("pos", "vel"):
                state_dict[f"joint_{jnt_state}"] = state[idx : idx + self.n_joints]
                idx += self.n_joints

        return state_dict, idx
