"""
Set of rendering utility functions when working with Omni
"""

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.utils.physx_utils import bind_material
from omnigibson.utils.ui_utils import create_module_logger


# Create module logger
log = create_module_logger(module_name=__name__)


def make_glass(prim):
    """
    Links the OmniGlass material with EntityPrim, RigidPrim, or GeomPrim @obj, and procedurally generates
    the necessary OmniGlass material prim if necessary.

    Args:
        prim (EntityPrim or RigidPrim or GeomPrim): Desired prim to convert into glass
    """
    # Do this here to avoid circular imports
    from omnigibson.entities.articulation import ArticulationAPI
    from omnigibson.entities.rigid import RigidBodyAPI
    from omnigibson.usd.handles import GeomPrim

    # Generate the set of visual meshes we'll convert into glass
    if isinstance(prim, ArticulationAPI):
        # Grab all visual meshes from all links
        visual_meshes = [vm for link in prim.links.values() for vm in link.visual_meshes.values()]
    elif isinstance(prim, RigidBodyAPI):
        # Grab all visual meshes from the link
        visual_meshes = [vm for vm in prim.visual_meshes.values()]
    elif isinstance(prim, GeomPrim):
        # Just use this visual mesh
        visual_meshes = [prim]
    else:
        raise ValueError(
            "Inputted prim must an instance of EntityPrim, RigidPrim, or GeomPrim in order to be converted into glass!"
        )

    # Grab the glass material prim; if it doesn't exist, we create it on the fly
    glass_prim_path = "/Looks/OmniGlass"
    if not lazy.isaacsim.core.utils.prims.get_prim_at_path(glass_prim_path):
        mtl_created = []
        lazy.omni.kit.commands.execute(
            "CreateAndBindMdlMaterialFromLibrary",
            mdl_name="OmniGlass.mdl",
            mtl_name="OmniGlass",
            mtl_created_list=mtl_created,
        )

    # Iterate over all meshes and bind the glass material to the mesh
    for vm in visual_meshes:
        bind_material(vm.prim_path, material_path=glass_prim_path)


def create_pbr_material(prim_path):
    """
    Creates an omni pbr material prim at the specified @prim_path

    Args:
        prim_path (str): Prim path where the PBR material should be generated

    Returns:
        Usd.Prim: Generated PBR material prim
    """
    # Use DeepWater omni present for rendering water
    mtl_created = []
    with og.sim.editing_usd():
        lazy.omni.kit.commands.execute(
            "CreateAndBindMdlMaterialFromLibrary",
            mdl_name="OmniPBR.mdl",
            mtl_name="OmniPBR",
            mtl_created_list=mtl_created,
        )
        material_path = mtl_created[0]

        # Move prim to desired location
        lazy.omni.kit.commands.execute("MovePrim", path_from=material_path, path_to=prim_path)

    # Return generated material
    return lazy.isaacsim.core.utils.prims.get_prim_at_path(material_path)
