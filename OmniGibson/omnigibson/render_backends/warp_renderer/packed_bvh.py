"""Two-level acceleration for opaque rigid meshes in vector environments.

Pack siblings together and reuse each identical body-local tree. Only the upper
tree needs updating when bodies move. Intersect original world-space triangles
to preserve the face IDs, barycentrics and material mapping of the regular mesh.
"""

import hashlib

import numpy as np
import warp as wp

# Warp's SAH builder can merge more triangles than requested into a leaf at
# BVH_QUERY_STACK_SIZE. Keep each half of the 64-entry traversal stack below it.
_DEPTH_LIMIT = 32


@wp.struct
class _Body:
    index: wp.int32
    first: wp.int32
    root: wp.int32
    center: wp.vec3
    extent: wp.vec3


@wp.struct
class Instance:
    position: wp.vec3
    inverse_rotation: wp.quat
    error_scale: wp.float32
    first: wp.int32
    root: wp.int32


@wp.kernel(enable_backward=False)
def _update(
    bodies: wp.array(dtype=_Body),
    poses: wp.array(dtype=wp.transform),
    instances: wp.array(dtype=Instance),
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    body = bodies[i]
    pose = poses[body.index]
    instance = Instance()
    instance.position = wp.transform_get_translation(pose)
    instance.inverse_rotation = wp.quat_inverse(wp.transform_get_rotation(pose))
    # World vertices are rounded once when translated. Rotation error scales with the local mesh radius.
    instance.error_scale = wp.length(instance.position) + 16.0 * wp.length(wp.abs(body.center) + body.extent)
    instance.first = body.first
    instance.root = body.root
    instances[i] = instance
    center = wp.transform_point(pose, body.center)
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(pose))
    extent = wp.vec3(0.0)
    for j in range(3):
        extent[j] = wp.dot(wp.abs(rotation[j]), body.extent)
    # Cover rounding in the rotated box and the world-space triangle vertices.
    margin = (wp.abs(center) + extent) * 1.0e-6
    lower[i] = center - extent - margin
    upper[i] = center + extent + margin


@wp.func_native("""
    using namespace wp;
    const auto b = top ? bvh_get(handle) : mesh_get(handle).bvh;
    if (i == 0) {
        info.data[0] = *b.root - b.num_leaf_nodes;
        info.data[1] = b.max_depth;
    }
    if (i >= b.num_nodes - b.num_leaf_nodes) return;
    const int parent = b.num_leaf_nodes + i;
    // An interior node has two consecutive (lower, upper) box pairs. Negative
    // child indices encode leaves with one or two original triangle indices.
    const float eps = 1.e-5f;
    float4* pair = reinterpret_cast<float4*>(nodes.data) + 4*(offset+i);
    for (int k = 0; k < 2; ++k) {
        const int child = k ? b.node_uppers[parent].i : b.node_lowers[parent].i;
        const auto lo = b.node_lowers[child], hi = b.node_uppers[child];
        int first = offset + child - b.num_leaf_nodes;
        int second = -1;
        if (lo.b) {
            first = ~b.primitive_indices[lo.i];
            if (lo.i + 1 < hi.i)
                second = b.primitive_indices[lo.i + 1];
        }
        pair[2*k] = make_float4(lo.x-eps, lo.y-eps, lo.z-eps, __int_as_float(first));
        pair[2*k+1] = make_float4(hi.x+eps, hi.y+eps, hi.z+eps, __int_as_float(second));
    }
""")
def _pack(
    handle: wp.uint64, top: bool, i: int, offset: int, nodes: wp.array(dtype=wp.vec4), info: wp.array(dtype=int)
): ...


@wp.kernel(enable_backward=False)
def _pack_nodes(handle: wp.uint64, top: bool, offset: int, nodes: wp.array(dtype=wp.vec4), info: wp.array(dtype=int)):
    _pack(handle, top, wp.tid(), offset, nodes, info)


@wp.kernel(enable_backward=False)
def _scene_roots(tree: wp.uint64, count: int, root: int, roots: wp.array(dtype=int)):
    i = wp.tid()
    if i == 0:
        roots[i] = root
    else:
        # Packed node indices exclude the leaves at the beginning of Warp's tree.
        roots[i] = wp.bvh_get_group_root(tree, i) - count


class RigidBVH:
    """Refit the world tree while retaining one local tree per distinct set of vertices."""

    def __init__(self, bodies, nodes, poses, info, groups, scene_count):
        device = nodes.device
        self.nodes = nodes
        self.bodies = wp.array(bodies, dtype=_Body, device=device)
        self.instances = wp.empty(len(bodies), dtype=Instance, device=device)
        self.lower = wp.empty(len(bodies), dtype=wp.vec3, device=device)
        self.upper = wp.empty_like(self.lower)
        self._info = info
        self._update_bounds(poses)
        self.tree = wp.Bvh(
            self.lower, self.upper, constructor="sah", leaf_size=1, groups=wp.array(groups, dtype=int, device=device)
        )
        self._pack_tree()
        self.root, self.depth = map(int, info.numpy())
        self.roots = wp.empty(scene_count + 1, dtype=int, device=device)
        wp.launch(_scene_roots, len(self.roots), [self.tree.id, len(bodies), self.root, self.roots], device=device)

    def _update_bounds(self, poses):
        wp.launch(
            _update,
            len(self.bodies),
            [self.bodies, poses, self.instances, self.lower, self.upper],
            device=self.nodes.device,
        )

    def _pack_tree(self):
        wp.launch(
            _pack_nodes, len(self.bodies), [self.tree.id, True, 0, self.nodes, self._info], device=self.nodes.device
        )

    def refit(self, poses):
        self._update_bounds(poses)
        self.tree.refit()
        self._pack_tree()


def build(scene, device, poses, face_groups, scene_count):
    """Return None for trees with leaf roots or more levels than the traversal stack supports."""
    boundary = (scene.d_body[1:] != scene.d_body[:-1]) | (face_groups[1:] != face_groups[:-1])
    ranges = np.flatnonzero(np.r_[True, boundary, True])
    if len(ranges) < 3 or np.any(np.diff(ranges) <= 2):
        return None

    # Each scene needs an interior root. Shared geometry requires the regular multi-root query.
    groups = face_groups[ranges[:-1]] // 2
    if np.any(groups == 0) or np.any(np.bincount(groups, minlength=scene_count + 1)[1:] < 2):
        return None

    # Reserve one node per leaf as an upper bound. The first range holds the world tree.
    count = len(ranges) - 1
    assets = {}
    parts = []
    for first, end in zip(ranges[:-1], ranges[1:]):
        points = np.ascontiguousarray(scene.d_pos[first:end].reshape(-1, 3))
        key = hashlib.blake2b(points, digest_size=24).digest()
        if key not in assets:
            assets[key] = (count, points)
            count += int(end - first)
        parts.append((int(first), key))

    nodes = wp.empty(4 * count, dtype=wp.vec4, device=device)
    info = wp.empty(2, dtype=int, device=device)
    trees = {}
    for key, (offset, points) in assets.items():
        mesh = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3, device=device),
            indices=wp.array(np.arange(len(points), dtype=np.int32), device=device),
            bvh_constructor="sah",
            bvh_leaf_size=2,
        )
        wp.launch(_pack_nodes, len(points) // 3, [mesh.id, False, offset, nodes, info], device=device)
        root, depth = map(int, info.numpy())
        if root < 0 or depth >= _DEPTH_LIMIT:
            return None
        low, high = points.min(0), points.max(0)
        trees[key] = (offset + root, wp.vec3(*((low + high) * 0.5)), wp.vec3(*((high - low) * 0.5)))

    bodies = []
    for first, key in parts:
        body = _Body()
        body.index = int(scene.d_body[first])
        body.first = first
        body.root, body.center, body.extent = trees[key]
        bodies.append(body)
    tree = RigidBVH(bodies, nodes, poses, info, groups, scene_count)
    if tree.root < 0 or tree.depth >= _DEPTH_LIMIT:
        return None
    return tree


@wp.func_native("""
    using namespace wp;
    const float4* nodes = reinterpret_cast<const float4*>(packed.data);
    vec3 start = origin, dir = direction;
    const vec3 rd = mesh_query_ray_safe_dir(dir);
    const vec3 rcp(1.f / rd[0], 1.f / rd[1], 1.f / rd[2]);
    vec3 inv = rcp;
    // Traverse the world tree, then the selected body's local tree on the same stack.
    int first = -1, base = 0;
    float pad = 0.f;
    int2 stack[64];
    int size = 0;
    int2 current = make_int2(root, -1);
    int best = -1;
    bool tied = false;
    float u = 0.f, v = 0.f;
    bool done = false;
    while (!done) {
        // Save one leaf per ray so neighboring lanes can test triangles together.
        // Stop at a second leaf and resume there after testing the pending one.
        int2 pending = make_int2(-1, -1);
        do {
            if (current.x >= 0) {
                const float4* node = nodes + 4*current.x;
                const float4 a = node[0], b = node[1], c = node[2], d = node[3];
                float x = FLT_MAX, y = FLT_MAX;
                // Test both child boxes against the current hit distance. Keep Warp's
                // robust slab test for rays nearly parallel to a box face.
                const bool fast = mesh_query_ray_use_fast_aabb(dir);
                auto intersects = [&](float4 lo, float4 hi, float& t) {
                    if (!fast)
                        return mesh_query_ray_intersect_aabb(start, dir, inv, false,
                            vec3(lo.x-pad,lo.y-pad,lo.z-pad), vec3(hi.x+pad,hi.y+pad,hi.z+pad), t) && t <= limit;
                    float ax = (lo.x-pad-start[0])*inv[0], bx = (hi.x+pad-start[0])*inv[0];
                    float ay = (lo.y-pad-start[1])*inv[1], by = (hi.y+pad-start[1])*inv[1];
                    float az = (lo.z-pad-start[2])*inv[2], bz = (hi.z+pad-start[2])*inv[2];
                    t = fmaxf(fminf(ax,bx), fmaxf(fminf(ay,by), fminf(az,bz)));
                    float far = fminf(fmaxf(ax,bx), fminf(fmaxf(ay,by), fmaxf(az,bz)));
                    return fmaxf(0.f, t) <= fminf(far, limit);
                };
                bool left = intersects(a, b, x);
                bool right = intersects(c, d, y);
                if (left || right) {
                    const int2 l = make_int2(__float_as_int(a.w), __float_as_int(b.w));
                    const int2 r = make_int2(__float_as_int(c.w), __float_as_int(d.w));
                    bool near_left = left && (!right || x < y);
                    if (left && right)
                        stack[size++] = near_left ? r : l;
                    current = near_left ? l : r;
                    continue;
                }
            } else if (first == -1) {
                const auto instance = instances.data[~current.x];
                base = size;
                first = instance.first;
                // Subtract before rotating so distant rooms don't require padding for two large rotated positions.
                start = quat_rotate(instance.inverse_rotation, origin - instance.position);
                pad = FLT_EPSILON * (instance.error_scale + 16.f * length(start));
                dir = quat_rotate(instance.inverse_rotation, direction);
                vec3 safe = mesh_query_ray_safe_dir(dir);
                inv = vec3(1.f/safe[0], 1.f/safe[1], 1.f/safe[2]);
                current = make_int2(instance.root, -1);
                continue;
            } else {
                if (pending.x >= 0)
                    break;
                // Traversal may leave this instance before we test its triangles.
                pending.x = first + (~current.x);
                pending.y = current.y < 0 ? -1 : first + current.y;
            }
            if (!size) {
                done = true;
                break;
            }
            if (size <= base) {
                first = -1;
                pad = 0.f;
                start = origin;
                dir = direction;
                inv = rcp;
            }
            current = stack[--size];
        } while (__any_sync(__activemask(), pending.x < 0));

        for (int i = 0; i < 2; ++i) {
            const int face = i == 0 ? pending.x : pending.y;
            if (face < 0)
                break;
            // Test world-space vertices with the same ray as wp.mesh_query_ray.
            const vec3* p = points.data + 3*face;
            float t, a, b, sign;
            vec3 normal;
            if (intersect_ray_tri_woop(origin, direction, p[0], p[1], p[2], t, a, b, sign, &normal)
                && t >= 0.f && t <= limit) {
                if (t == limit) {
                    tied = best >= 0;
                    continue;
                }
                tied = false;
                if (any_hit)
                    return vec4(t, a, b, __int_as_float(face));
                limit = t;
                best = face;
                u = a;
                v = b;
            }
        }
    }
    return vec4(limit, u, v, __int_as_float(tied ? -2 : best));
""")
def query(
    packed: wp.array(dtype=wp.vec4),
    root: int,
    instances: wp.array(dtype=Instance),
    points: wp.array(dtype=wp.vec3),
    origin: wp.vec3,
    direction: wp.vec3,
    limit: float,
    any_hit: bool,
) -> wp.vec4: ...


@wp.func_native("return __float_as_int(value);")
def face_id(value: float) -> int: ...
