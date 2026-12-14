from omnigibson.render_backends.kit_backend import KitRenderBackend
from omnigibson.render_backends.gl_backend import GLRenderBackend
from omnigibson.render_backends.null_backend import NullRenderBackend
from omnigibson.render_backends.ovrtx_backend import OVRTXRenderBackend
from omnigibson.render_backends.warp_backend import WarpRenderBackend

RENDER_BACKENDS = {
    "none": NullRenderBackend,
    "kit": KitRenderBackend,
    "gl": GLRenderBackend,
    "ovrtx": OVRTXRenderBackend,
    "warp": WarpRenderBackend,
}

# (gm.PHYSICS_BACKEND, gm.RENDER_BACKEND) pairs that are supported. PhysX lives inside Kit, so it only renders through
# Kit; Newton renders through Kit (which it then launches), Newton's own viewers (gl, ovrtx), Warp, or not at all.
SUPPORTED_BACKEND_COMBINATIONS = (
    ("physx", "kit"),
    ("newton", "kit"),
    ("newton", "none"),
    ("newton", "gl"),
    ("newton", "ovrtx"),
    ("newton", "warp"),
)
