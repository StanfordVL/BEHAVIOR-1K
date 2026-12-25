"""USD point instancers used only by the PhysX backend."""

import torch as th

import omnigibson.lazy as lazy
from omnigibson.physics_backends.base import ParticleInstancer
from omnigibson.usd.legacy_base import BasePrim
from omnigibson.utils.numpy_utils import vtarray_to_torch
from omnigibson.utils.python_utils import torch_delete
from omnigibson.utils.usd_utils import absolute_prim_path_to_scene_relative


class PhysxParticleInstancer(ParticleInstancer, BasePrim):
    """
    Simple class that wraps the raw omniverse point instancer prim and provides convenience functions for
    particle access
    """

    def __init__(self, relative_prim_path, name, idn):
        """
        Args:
            relative_prim_path (str): scene-local prim path of the Instancer to encapsulate or create.
            name (str): Name for the object. Names need to be unique per scene.
            idn (int): Unique identification number to assign to this particle instancer. This is used to
                deterministically reproduce individual particle instancer states dynamically, even if we
                delete / add additional ones at runtime during simulation.
        """
        # Store inputs
        self._idn = idn

        # Run super method directly
        super().__init__(relative_prim_path=relative_prim_path, name=name)

    def _load(self):
        # We raise an error, this should NOT be created from scratch
        raise NotImplementedError("PhysxPointInstancer should NOT be loaded via this class! Should be created before.")

    def remove(self):
        # We need to create this parent prim to avoid calling the low level omniverse delete prim method
        prim = self.prim
        parent = prim.GetParent() if prim is not None else None
        if not parent:
            raise ValueError(f"Missing parent for particle instancer {self.name}")
        parent_absolute_path = parent.GetPath().pathString
        parent_relative_path = absolute_prim_path_to_scene_relative(self.scene, parent_absolute_path)
        self._parent_prim = BasePrim(relative_prim_path=parent_relative_path, name=f"{self._name}_parent")
        self._parent_prim.load(self.scene)
        super().remove()
        self._parent_prim.remove()

    def add_particles(
        self,
        positions,
        velocities=None,
        orientations=None,
        scales=None,
        prototype_indices=None,
    ):
        """
        Adds particles to this particle instancer.

        positions (th.tensor): (n_particles, 3) shaped array specifying per-particle (x,y,z) positions.
        velocities (None or th.tensor): (n_particles, 3) shaped array specifying per-particle (x,y,z) velocities.
            If not specified, all will be set to 0
        orientations (None or th.tensor): (n_particles, 4) shaped array specifying per-particle (x,y,z,w) quaternion
            orientations. If not specified, all will be set to canonical orientation (0, 0, 0, 1)
        scales (None or th.tensor): (n_particles, 3) shaped array specifying per-particle (x,y,z) scales.
            If not specified, will be scale [1, 1, 1] by default
        prototype_indices (None or list of int): If specified, should specify which prototype should be used for
            each particle. If None, will use all 0s (i.e.: the first prototype created)
        """
        n_new_particles = len(positions)

        velocities = th.zeros((n_new_particles, 3), device=positions.device) if velocities is None else velocities
        if orientations is None:
            orientations = th.zeros((n_new_particles, 4), device=positions.device)
            orientations[:, -1] = 1.0
        scales = (
            th.ones((n_new_particles, 3), device=positions.device) * th.ones((1, 3), device=positions.device)
            if scales is None
            else scales
        )
        prototype_indices = (
            th.zeros(n_new_particles, dtype=th.int64, device=positions.device)
            if prototype_indices is None
            else prototype_indices
        )

        self.particle_positions = (
            th.vstack([self.particle_positions, positions]) if self.particle_positions.numel() > 0 else positions
        )
        self.particle_velocities = (
            th.vstack([self.particle_velocities, velocities]) if self.particle_velocities.numel() > 0 else velocities
        )
        self.particle_orientations = (
            th.vstack([self.particle_orientations, orientations])
            if self.particle_orientations.numel() > 0
            else orientations
        )
        self.particle_scales = th.vstack([self.particle_scales, scales]) if self.particle_scales.numel() > 0 else scales
        self.particle_prototype_ids = (
            th.cat([self.particle_prototype_ids, prototype_indices])
            if self.particle_prototype_ids.numel() > 0
            else prototype_indices
        )

    def remove_particles(self, idxs):
        """
        Remove particles from this instancer, specified by their indices @idxs in the data array

        Args:
            idxs (list or th.tensor of int): IDs corresponding to the indices of specific particles to remove from this
                instancer
        """
        if len(idxs) > 0:
            # Remove all requested indices and write to all the internal data arrays
            self.particle_positions = torch_delete(self.particle_positions, idxs, dim=0)
            self.particle_velocities = torch_delete(self.particle_velocities, idxs, dim=0)
            self.particle_orientations = torch_delete(self.particle_orientations, idxs, dim=0)
            self.particle_scales = torch_delete(self.particle_scales, idxs, dim=0)
            self.particle_prototype_ids = torch_delete(self.particle_prototype_ids, idxs, dim=0)

    @property
    def idn(self):
        """
        Returns:
            int: Identification number of this particle instancer
        """
        return self._idn

    @property
    def particle_group(self):
        """
        Returns:
            int: Particle group this instancer belongs to
        """
        return self.get_attribute(attr="physxParticle:particleGroup")

    @particle_group.setter
    def particle_group(self, group):
        """
        Args:
            group (int): Particle group this instancer belongs to
        """
        self.set_attribute(attr="physxParticle:particleGroup", val=group)

    @property
    def particle_positions(self):
        """
        Returns:
            th.tensor: (N, 3) numpy array, where each of the N particles' positions are expressed in (x,y,z)
                cartesian coordinates relative to this instancer's parent prim
        """
        return vtarray_to_torch(self.get_attribute(attr="positions"))

    @particle_positions.setter
    def particle_positions(self, pos):
        """
        Set the particle positions for this instancer

        Args:
            th.tensor: (N, 3) numpy array, where each of the N particles' desired positions are expressed in (x,y,z)
                cartesian coordinates relative to this instancer's parent prim
        """
        self.set_attribute(attr="positions", val=lazy.pxr.Vt.Vec3fArray(pos.tolist()))

    @property
    def particle_orientations(self):
        """
        Returns:
            th.tensor: (N, 4) numpy array, where each of the N particles' orientations are expressed in (x,y,z,w)
                quaternion coordinates relative to this instancer's parent prim
        """
        orientations = self.get_attribute(attr="orientations")
        if orientations is None:
            raise ValueError(f"Missing orientations for particle instancer {self.name}")
        if len(orientations) == 0:
            return th.empty(0, dtype=th.float32)
        else:
            return th.tensor(
                [[ori.imaginary[0], ori.imaginary[1], ori.imaginary[2], ori.real] for ori in orientations],
                dtype=th.float32,
            )

    @particle_orientations.setter
    def particle_orientations(self, quat):
        """
        Set the particle positions for this instancer

        Args:
            th.tensor: (N, 4) numpy array, where each of the N particles' desired orientations are expressed in (x,y,z,w)
                quaternion coordinates relative to this instancer's parent prim
        """
        assert quat.shape[0] == self.n_particles, (
            f"Got mismatch in particle setting size: {quat.shape[0]}, vs. number of particles {self.n_particles}!"
        )
        # If the number of particles is nonzero, swap w position, since Quath takes (w,x,y,z)
        quat = quat
        if self.n_particles > 0:
            quat = quat[:, [3, 0, 1, 2]]
        self.set_attribute(attr="orientations", val=lazy.pxr.Vt.QuathArray.FromNumpy(quat.cpu().numpy()))

    @property
    def particle_velocities(self):
        """
        Returns:
            th.tensor: (N, 3) numpy array, where each of the N particles' velocities are expressed in (x,y,z)
                cartesian coordinates relative to this instancer's parent prim
        """
        return vtarray_to_torch(self.get_attribute(attr="velocities"))

    @particle_velocities.setter
    def particle_velocities(self, vel):
        """
        Set the particle velocities for this instancer

        Args:
            th.tensor: (N, 3) numpy array, where each of the N particles' desired velocities are expressed in (x,y,z)
                cartesian coordinates relative to this instancer's parent prim
        """
        assert vel.shape[0] == self.n_particles, (
            f"Got mismatch in particle setting size: {vel.shape[0]}, vs. number of particles {self.n_particles}!"
        )
        self.set_attribute(attr="velocities", val=lazy.pxr.Vt.Vec3fArray(vel.tolist()))

    @property
    def particle_scales(self):
        """
        Returns:
            th.tensor: (N, 3) numpy array, where each of the N particles' scales are expressed in (x,y,z)
                cartesian coordinates relative to this instancer's parent prim
        """
        return vtarray_to_torch(self.get_attribute(attr="scales"))

    @particle_scales.setter
    def particle_scales(self, scales):
        """
        Set the particle scales for this instancer

        Args:
            th.tensor: (N, 3) numpy array, where each of the N particles' desired scales are expressed in (x,y,z)
                cartesian coordinates relative to this instancer's parent prim
        """
        assert scales.shape[0] == self.n_particles, (
            f"Got mismatch in particle setting size: {scales.shape[0]}, vs. number of particles {self.n_particles}!"
        )
        self.set_attribute(attr="scales", val=lazy.pxr.Vt.Vec3fArray(scales.tolist()))

    @property
    def particle_prototype_ids(self):
        """
        Returns:
            th.tensor: (N,) numpy array, where each of the N particles' prototype_id (i.e.: which prototype is being used
                for that particle)
        """
        return vtarray_to_torch(self.get_attribute(attr="protoIndices"))

    @particle_prototype_ids.setter
    def particle_prototype_ids(self, prototype_ids):
        """
        Set the particle prototype_ids for this instancer

        Args:
            th.tensor: (N,) numpy array, where each of the N particles' desired prototype_id
                (i.e.: which prototype is being used for that particle)
        """
        assert prototype_ids.shape[0] == self.n_particles, (
            f"Got mismatch in particle setting size: {prototype_ids.shape[0]}, vs. number of particles {self.n_particles}!"
        )
        self.set_attribute(attr="protoIndices", val=prototype_ids.int().cpu().numpy())
