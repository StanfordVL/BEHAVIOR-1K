"""Cache Newton 1.9's Warp ray kernel across assisted-grasp queries.

Newton builds a unique kernel on every call. Only the output selection, world
scope and math mode affect compilation. Other installations use the public API.
"""

import functools

from ._compat import matches_installation


@functools.cache
def _supports_cached_kernel():
    import newton

    if newton.__version__ != "1.9.0":
        return False
    from newton._src.geometry import raycast

    return matches_installation(newton, raycast)


@functools.cache
def _intersect_ray_kernel(enable_global_world, write_dist, write_shape_id, write_normal, fast_math):
    import warp as wp
    from newton._src.core import MAXVAL
    from newton._src.geometry.bvh import BVH_SHAPE_INACTIVE
    from newton._src.geometry.raycast import map_ray_to_local, ray_intersect_mesh, ray_intersect_shape
    from newton._src.geometry.types import GeoType

    # From newton/_src/geometry/raycast.py, Copyright (c) 2025 The Newton Developers, Apache-2.0.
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
                if bvh_shape_enabled[bvh_shape_id] != BVH_SHAPE_INACTIVE:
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

    if not _supports_cached_kernel() or model.bvh_shapes is None or model.bvh_shape_count_enabled == 0:
        return newton.intersect_ray(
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
    kernel = _intersect_ray_kernel(
        bool(enable_global_world), out_dist is not None, out_shape_id is not None, out_normal is not None, fast_math
    )
    wp.launch(
        kernel=kernel,
        dim=ray_origins.shape[0],
        inputs=[
            model.bvh_shapes.id,
            model.bvh_shapes_group_roots,
            model._bvh_shape_active_leaves,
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
