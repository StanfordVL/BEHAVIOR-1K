from typing import Literal

import torch as th

import omnigibson as og
from omnigibson.entities.rigid import RigidBodyAPI
from omnigibson.utils.usd_utils import RigidBodyViewAPI


class KinematicBodyAPI(RigidBodyAPI):
    """Control a rigid link whose pose is set by the caller.

    Pose changes invalidate the cached kinematic pose for the link.

    Args:
        relative_prim_path (str): USD path relative to the scene.
        name (str): Unique name within the scene.
        load_config (dict or None): Optional rigid body settings accepted by RigidBodyAPI.
    """

    def _post_load(self):
        self._set_body_mode(kinematic=True)
        super()._post_load()

    def set_position_orientation(
        self, position=None, orientation=None, frame: Literal["world", "scene", "parent"] = "world"
    ):
        """
        Set the position and orientation of the kinematic rigid body.

        Args:
            position (None or 3-array): The position to set the object to. If None, the position is not changed.
            orientation (None or 4-array): The orientation to set the object to. If None, the orientation is not changed.
            frame (Literal): Set the pose relative to the world, scene, or USD parent.
                During play, the backend uses the resulting world pose.
        """
        super().set_position_orientation(position=position, orientation=orientation, frame=frame)

        sim = og.require_simulator()
        if not sim.is_stopped():
            sim.physics_backend.set_kinematic_world_pose(self.prim)

        RigidBodyViewAPI.invalidate_kinematic([self])

    # Dynamic-only operations return neutral values or leave the kinematic link unchanged.

    @property
    def center_of_mass(self):
        """
        Returns:
            th.Tensor: (x,y,z) position of link CoM in the link frame
        """
        return th.zeros(3)

    @center_of_mass.setter
    def center_of_mass(self, com):
        """
        Args:
            com (th.Tensor): (x,y,z) position of link CoM in the link frame
        """
        pass

    @property
    def mass(self):
        """
        Returns:
            float: mass of the rigid body in kg.
        """
        return 0.0

    @mass.setter
    def mass(self, _):
        """
        Args:
            mass (float): mass of the rigid body in kg.
        """
        pass

    @property
    def density(self):
        """
        Returns:
            float: density of the rigid body in kg / m^3.
        """
        return 0.0

    @density.setter
    def density(self, _):
        """
        Args:
            density (float): density of the rigid body in kg / m^3.
        """
        pass

    def enable_gravity(self):
        """
        Enables gravity for this rigid body
        """
        pass

    def disable_gravity(self):
        """
        Disables gravity for this rigid body
        """
        pass
