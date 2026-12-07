"""TEMPORARY workaround for a Newton >= 1.8 contact regression; remove once Newton fixes it upstream.

Newton commit 42ad3fdc ("Fix convex contact depths and witnesses", #4674) added a planarity check to the multi-contact
manifold (geometry/multicontact.py): for BOX / CONVEX_MESH shapes the perturbed support samples must be coplanar
within 1e-5, otherwise the manifold is dropped and only the single deepest contact is kept. OmniGibson's convex
collision pieces often have shallow bevels (e.g. the edge of a table top), so the tilted samples land on bevel
vertices, the check fails, and an object resting on such a piece gets ONE contact point instead of a face manifold:
box stacks collapse, resting objects drift and rotate (physics suite r1 / r2 / r4 regress vs Newton 1.7).

This removes CONVEX_MESH from the check (boxes, planes and triangles keep it), which restores the Newton 1.7
manifold for convex meshes. It is applied only to the exact upstream function it was written against (sha256 of its
source); otherwise it warns and does nothing. It must run before Newton builds its collision kernels (Warp resolves
the function by name when it generates their code), so the backend calls apply() before creating any pipeline.
"""

import hashlib
import inspect
import textwrap

from omnigibson.utils.ui_utils import create_module_logger

log = create_module_logger(module_name=__name__)

_EXPECTED_SHA256 = "933a5b272e1edbb2d76497612982276eaa03840bab5c6ffc7d1a26f33344e9ee"  # Newton 1.9.0rc1
_state = {"done": False}


def apply():
    """Patch newton's multicontact.has_planar_contact_feature once per process (no-op if Newton changed it)."""
    if _state["done"]:
        return
    _state["done"] = True
    import warp as wp

    try:
        from newton._src.geometry import multicontact as MC
        from newton._src.geometry.support_function import GeoTypeEx
        from newton._src.geometry.types import GeoType
    except ImportError:
        return  # Newton without the check (<= 1.7)
    orig = getattr(MC, "has_planar_contact_feature", None)
    if orig is None:
        return
    src = textwrap.dedent(inspect.getsource(getattr(orig, "func", orig)))
    if hashlib.sha256(src.encode()).hexdigest() != _EXPECTED_SHA256:
        log.warning("Newton's multicontact.has_planar_contact_feature changed; convex manifold workaround not applied")
        return

    @wp.func
    def has_planar_contact_feature(geom: MC.Any) -> bool:
        return (
            geom.shape_type == int(GeoType.BOX)
            or geom.shape_type == int(GeoType.PLANE)
            or geom.shape_type == int(GeoTypeEx.TRIANGLE)
            or geom.shape_type == int(GeoTypeEx.TRIANGLE_PRISM)
        )

    MC.has_planar_contact_feature = has_planar_contact_feature
