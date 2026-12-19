"""
Ray-traced render backend (``gm.RENDER_BACKEND = "ovrtx"``) through Newton's ``ViewerRTX``. See newton_viewer_backend.py.

``ViewerRTX`` bakes its camera's FOV into the renderer when it initializes, so under OVRTX cameras only share a
viewer when both their resolution and their FOV match. The scene's UsdLux lights are copied into the RTX stage
once, when the viewer is built.
"""

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.render_backends.newton_viewer_backend import NewtonViewerRenderBackend
from omnigibson.utils.ui_utils import create_module_logger

log = create_module_logger(module_name=__name__)

# UsdLux light prim types copied into the RTX viewer's stage (see _copy_scene_lights_into_rtx_viewer). UsdLux has no
# point light type: a point light is a SphereLight with treatAsPoint set. GeometryLight is left out because the mesh it
# emits from isn't on the RTX stage.
_USD_LIGHT_TYPES = (
    "SphereLight",
    "RectLight",
    "DiskLight",
    "DistantLight",
    "DomeLight",
    "CylinderLight",
    "PortalLight",
)


def _is_copied_light_attribute(name):
    """
    Whether a light attribute is copied into the RTX viewer's stage: the light's inputs (intensity, color, radius,
    shaping, shadow, ...), its light:* settings and treatAsPoint. Transforms are baked separately, and light/shadow
    link collections point at OmniGibson prims that don't exist on the RTX stage.
    """
    return name.startswith(("inputs:", "light:")) or name == "treatAsPoint"


def _copy_scene_lights_into_rtx_viewer(viewer):
    """
    Copy every visible UsdLux light on the OmniGibson stage into ``viewer``'s own USD stage (under
    ``/root/_OGSceneLights/``), baking each light's world transform onto the copy.

    The Newton model carries only geometry, so without the scene's own lights an enclosed interior renders near-black
    under RTX (its default dome + sun rig is blocked by walls and ceilings). Lights are copied once, before the first
    frame: OVRTX serializes its stage at init and crashes on later light edits.

    Args:
        viewer (ViewerRTX): Viewer whose stage receives the lights

    Returns:
        int: Number of lights copied
    """
    copied = 0
    for prim in og.sim.stage.Traverse():
        if prim.GetTypeName() not in _USD_LIGHT_TYPES:
            if prim.GetTypeName() == "GeometryLight":
                log.warning(f"Skipping GeometryLight {prim.GetPath()}: its emitting mesh isn't on the RTX stage")
            continue
        if lazy.pxr.UsdGeom.Imageable(prim).ComputeVisibility() == lazy.pxr.UsdGeom.Tokens.invisible:
            continue

        dst = viewer.stage.DefinePrim(f"/root/_OGSceneLights/light_{copied}", prim.GetTypeName())
        # Applied schemas such as ShapingAPI and ShadowAPI decide whether the renderer reads their inputs
        for schema in prim.GetAppliedSchemas():
            dst.AddAppliedSchema(schema)
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if not _is_copied_light_attribute(name):
                continue
            value = attr.Get()
            if value is None:
                continue
            dst.CreateAttribute(name, attr.GetTypeName()).Set(value)

        world = lazy.pxr.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(lazy.pxr.Usd.TimeCode.Default())
        dst_xf = lazy.pxr.UsdGeom.Xformable(dst)
        dst_xf.ClearXformOpOrder()
        dst_xf.AddTransformOp().Set(lazy.pxr.Gf.Matrix4d(world))
        copied += 1

    log.info(f"Copied {copied} scene light(s) into the RTX viewer stage")
    return copied


class OVRTXRenderBackend(NewtonViewerRenderBackend):
    """
    Ray-traced rendering through Newton's ``ViewerRTX`` (ovrtx), lit by the scene's own UsdLux lights.
    """

    fov_fixed_at_build = True

    def _create_viewer(self, width, height, *, headless=True):
        # Default environment, not "studio": mutating the studio rig's light prims after construction crashed OVRTX
        # Scene and sensor viewers share the OVRTX runtime. Complete each frame before another viewer submits work.
        viewer = lazy.newton.viewer.ViewerRTX(width=width, height=height, headless=headless, async_rendering=False)
        _copy_scene_lights_into_rtx_viewer(viewer)
        return viewer

    def _window_for_viewer(self, viewer):
        return viewer._window

    def _read_viewer_rgb(self, viewer):
        return viewer._capture_screenshot_pixels()[..., :3]

    def _rebind_viewer(self, viewer, model):
        # ViewerRTX serializes its stage once at init, so set_model() on a live one renders black
        viewer.close()
        return None
