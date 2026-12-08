"""
newton.intersect_ray with its kernel built once per option set.

newton.intersect_ray (Newton 1.7 to 1.9) defines its Warp kernel inside the function with module="unique", so every
call creates a new kernel and Warp re-hashes its source and every function it calls before launching (about 2 ms per
call on an RTX 4090 Laptop, for a launch of a few microseconds). The backend raycasts on every physics step (assisted
grasp), so that cost dominates robot scenes.

intersect_ray below launches the same kernel, built once per (enable_global_world, outputs written, fast_math) and
kept. The kernel body is Newton's, unchanged (newton/_src/geometry/raycast.py, Apache-2.0, Copyright The Newton
Developers). It is used only when Newton's intersect_ray source is one of the versions it was copied from
(_KNOWN_SOURCE_SHA256); for any other Newton the call goes to newton.intersect_ray itself (correct, just slower).
"""

import functools
import hashlib
import inspect

from omnigibson.utils.ui_utils import create_module_logger

log = create_module_logger(module_name=__name__)

# sha256 of inspect.getsource(newton._src.geometry.raycast.intersect_ray) for the Newton releases whose kernel this
# module copies (the kernel body is identical in all of them)
_KNOWN_SOURCE_SHA256 = {
    "1.7.0": "c8d7119b5c7c85ee94a1f55907f1641dc8db2d9ae8bcd571eee0a0a7bc7cb261",
    "1.9.0rc1": "65c428b2cb65aa0ca7b292e256918d11a7f0f6ee53eb21dc1132736782476a9e",
}


@functools.cache
def _newton_source_known():
    import newton
    from newton._src.geometry import raycast

    sha = hashlib.sha256(inspect.getsource(raycast.intersect_ray).encode()).hexdigest()
    known = sha in _KNOWN_SOURCE_SHA256.values()
    if not known:
        log.warning(
            f"newton {newton.__version__}: intersect_ray differs from the versions newton_raycast copies "
            f"({sorted(_KNOWN_SOURCE_SHA256)}); using newton.intersect_ray (rebuilds its kernel every call)"
        )
    return known


@functools.cache
def _intersect_ray_kernel(enable_global_world, write_dist, write_shape_id, write_normal, fast_math):
    import warp as wp
    from newton._src.core import MAXVAL
    from newton._src.geometry.raycast import map_ray_to_local, ray_intersect_mesh, ray_intersect_shape
    from newton._src.geometry.types import GeoType

    # Body copied verbatim from newton.intersect_ray (see the module docstring)
    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": fast_math})
    def _intersect_ray_kernel(
        bvh_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_shape_enabled: wp.array[wp.uint32],
        shape_transform_world: wp.array[wp.transform],
        shape_type: wp.array[int],
        shape_scale: wp.array[wp.vec3],
        shape_source_ptr: wp.array[wp.uint64],
        ray_origin: wp.array[wp.vec3],
        ray_direction: wp.array[wp.vec3],
        ray_world: wp.array[wp.int32],
        out_dist: wp.array[float],
        out_shape_id: wp.array[wp.int32],
        out_normal: wp.array[wp.vec3],
    ):
        rayid = wp.tid()

        origin = ray_origin[rayid]
        direction = ray_direction[rayid]

        min_dist = float(MAXVAL)
        min_shape_id = wp.int32(-1)
        min_normal = wp.vec3(0.0)

        # Pass 0 queries the ray's own world; pass 1 the global world shared by all.
        for i in range(wp.static(2 if enable_global_world else 1)):
            groupid = ray_world[rayid] if i == 0 else bvh_shapes_group_roots.shape[0] - 1

            bvh_root = bvh_shapes_group_roots[groupid]
            if bvh_root < 0:
                continue

            query = wp.bvh_query_ray(bvh_id, origin, direction, bvh_root)
            bvh_shape_id = wp.int32(0)

            while wp.bvh_query_next(query, bvh_shape_id, min_dist):
                shape_id = wp.int32(bvh_shape_enabled[bvh_shape_id])
                geom_type = shape_type[shape_id]

                if geom_type == GeoType.MESH or geom_type == GeoType.CONVEX_MESH or geom_type == GeoType.HFIELD:
                    geom_to_world = shape_transform_world[shape_id]
                    ray_origin_local, ray_direction_local = map_ray_to_local(
                        geom_to_world, origin, direction, shape_scale[shape_id]
                    )
                    hit_dist, hit_normal_local, _u, _v, _face = ray_intersect_mesh(
                        ray_origin_local,
                        ray_direction_local,
                        shape_scale[shape_id],
                        shape_source_ptr[shape_id],
                        False,
                        min_dist,
                    )
                    hit_normal = wp.vec3(0.0)
                    if hit_dist >= 0.0:
                        hit_normal = wp.normalize(wp.transform_vector(geom_to_world, hit_normal_local))
                else:
                    hit_dist, hit_normal = ray_intersect_shape(
                        shape_transform_world[shape_id],
                        shape_scale[shape_id],
                        geom_type,
                        origin,
                        direction,
                        False,
                    )
                if hit_dist >= 0.0 and hit_dist < min_dist:
                    min_dist = hit_dist
                    min_shape_id = shape_id
                    min_normal = hit_normal

        if wp.static(write_dist):
            out_dist[rayid] = wp.where(min_shape_id < 0, -1.0, min_dist)
        if wp.static(write_shape_id):
            out_shape_id[rayid] = min_shape_id
        if wp.static(write_normal):
            out_normal[rayid] = min_normal

    return _intersect_ray_kernel


def intersect_ray(
    model,
    *,
    ray_origins,
    ray_directions,
    ray_worlds,
    enable_global_world=True,
    out_dist=None,
    out_shape_id=None,
    out_normal=None,
    fast_math=True,
):
    """
    Same arguments and results as newton.intersect_ray (Warp BVH backend), without rebuilding the kernel per call.
    """
    import newton
    import warp as wp

    if not _newton_source_known():
        newton.intersect_ray(
            model,
            ray_origins=ray_origins,
            ray_directions=ray_directions,
            ray_worlds=ray_worlds,
            enable_global_world=enable_global_world,
            out_dist=out_dist,
            out_shape_id=out_shape_id,
            out_normal=out_normal,
            fast_math=fast_math,
        )
        return
    if model.bvh_shapes is None:
        raise RuntimeError(
            "BVH raycasting requires a shape BVH built for the queried state. "
            "ModelBuilder.finalize() builds one for the initial state; call "
            "model.bvh_build_shapes(state) for manually populated models and "
            "model.bvh_refit_shapes(state) after state changes."
        )
    kernel = _intersect_ray_kernel(
        bool(enable_global_world), out_dist is not None, out_shape_id is not None, out_normal is not None, fast_math
    )
    wp.launch(
        kernel=kernel,
        dim=ray_origins.shape[0],
        inputs=[
            model.bvh_shapes.id,
            model.bvh_shapes_group_roots,
            model.bvh_shape_enabled,
            model.bvh_shape_world_transforms,
            model.shape_type,
            model.shape_scale,
            model.shape_source_ptr,
            ray_origins,
            ray_directions,
            ray_worlds,
        ],
        outputs=[out_dist, out_shape_id, out_normal],
        device=model.device,
    )
