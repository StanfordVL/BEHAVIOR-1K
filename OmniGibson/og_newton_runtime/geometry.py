"""Per-scene collision geometry, independent of OmniGibson, Prim wrappers and GPU state.

Source triangles are used for dimensions and Newton input. Trimesh also merges
vertices during processing, so its processed topology is kept separately for
volume calculations. Never substitute one representation for the other.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

# Match the two distinct identity tests in Trimesh.apply_transform.
_IDENTITY_TOLERANCE = 1e-8
_ROTATION_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class Triangles:
    """A snapshot in USD point and corner order. All face counts are exactly three."""

    points: bytes
    indices: bytes
    merge_digits: int

    def arrays(self):
        return (
            np.frombuffer(self.points, dtype=np.float32).reshape(-1, 3),
            np.frombuffer(self.indices, dtype=np.int32).reshape(-1, 3),
        )


def read_triangles(prim, max_bytes, topology=None):
    """Read one default-time triangle mesh. Decline unsupported data before any processing."""
    if prim is not None and prim.GetTypeName() != "Mesh":
        return None
    if topology is not None:
        counts, points, indices = topology.counts, topology.points, topology.indices
    elif prim is not None:
        counts = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
        points = np.asarray(prim.GetAttribute("points").Get())
        indices = np.asarray(prim.GetAttribute("faceVertexIndices").Get())
    else:
        return None
    if counts.dtype != np.int32 or counts.ndim != 1 or not counts.size or not (counts == 3).all():
        return None
    if not (
        points.dtype == np.float32
        and points.ndim == 2
        and points.shape[1] == 3
        and points.size
        and indices.dtype == np.int32
        and indices.shape == (3 * counts.size,)
        and points.nbytes + indices.nbytes <= max_bytes
    ):
        return None
    # Capture the caller's tolerance. CPU workers need only NumPy and must
    # not pick up a different process's global Trimesh settings.
    import trimesh

    digits = trimesh.util.decimal_to_digits(trimesh.constants.tol.merge)
    return Triangles(points.tobytes(), indices.tobytes(), digits)


@dataclass(frozen=True, slots=True)
class CollisionGeometry:
    """Validated local volume with immutable inputs for later world-frame measurements."""

    source: Triangles
    vertices: bytes
    faces: bytes
    volume: np.float64
    center: bytes

    @property
    def size(self):
        return sum(map(len, (self.source.points, self.source.indices, self.vertices, self.faces, self.center)))

    def center_mass(self):
        return np.frombuffer(self.center, dtype=np.float64).copy()

    def matches(self, prim, topology=None):
        return self.source == read_triangles(prim, len(self.source.points) + len(self.source.indices), topology)

    def world_volume(self, transform):
        """Measure the processed triangles without creating another full mesh."""
        import trimesh

        matrix = np.asanyarray(transform, dtype=np.float64, order="C")
        if matrix.shape != (4, 4):
            raise ValueError("Transformation matrix must be (4, 4)!")
        if trimesh.util.allclose(matrix, np.eye(4), _IDENTITY_TOLERANCE):
            return self.volume

        vertices = np.frombuffer(self.vertices, dtype=np.float64).reshape(-1, 3)
        faces = np.frombuffer(self.faces, dtype=np.int64).reshape(-1, 3)
        world = trimesh.transformations.transform_points(vertices, matrix)
        # Follow Trimesh.apply_transform, including its conditional winding
        # test. The test can consume random samples even for a proper rotation.
        if not trimesh.util.allclose(
            matrix[:3, :3], np.eye(3), atol=_ROTATION_TOLERANCE
        ) and trimesh.transformations.flips_winding(matrix):
            faces = faces[:, ::-1]
        return _volume_with_finite_center(np.ascontiguousarray(world)[faces])


def _volume_with_finite_center(triangles):
    moments = _first_moments(triangles)
    return None if moments is None else moments[0]


def _first_moments(triangles):
    """Integrate volume and first moments in the same order as Trimesh, without inertia."""
    # The divergence theorem reduces each integral to a sum over oriented
    # triangles. Keep one contiguous row per integral for NumPy's reduction.
    sides = triangles[:, 1:] - triangles[:, :2]
    cross = np.cross(sides[:, 0], sides[:, 1])
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    linear = a + b + c
    quadratic = a**2 + b**2 + a * b + c * linear
    terms = np.empty((4, len(triangles)), dtype=np.float64)
    terms[0] = cross[:, 0] * linear[:, 0]
    terms[1:] = (cross * quadratic).T
    integrals = terms.sum(axis=1)
    volume = integrals[0] / 6.0
    if volume > 0.0:
        center = (integrals[1:] / 24.0) / volume
        if np.isfinite(center).all():
            return volume, center
    return None


def _process_triangles(vertices, faces, digits):
    """Weld finite, untextured triangles for volume only. Preserve USD buffers for Newton."""
    # Trimesh.merge_vertices drops unreferenced points and keeps the first occurrence
    # of each rounded position. There are no vertex normals or UVs in this input.
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    points = vertices[used].astype(np.float64)
    rounded = (points * (10**digits)).round().astype(np.int64)
    rows = rounded.view(np.dtype((np.void, rounded.strides[0]))).ravel()
    _, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
    order = first.argsort()
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    remap = np.zeros(len(vertices), dtype=np.int64)
    remap[used] = rank[inverse]
    return points[first[order]], remap[faces]


def _closed_and_oriented(faces):
    """Each undirected edge must occur exactly twice, once in each direction."""
    if len(faces) % 2:
        return False
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    # The source has nonnegative int32 indices and welding only reduces them.
    keys = (np.minimum(a, b) << 32) | np.maximum(a, b)
    order = keys.argsort()
    keys = keys[order]
    return (
        np.array_equal(keys[::2], keys[1::2])
        and not np.any(keys[1:-1:2] == keys[2::2])
        and np.array_equal(a[order[::2]], b[order[1::2]])
    )


def _prepare_collision(source):
    """Pure numerical work. No stage, registry, device or random state."""
    vertices, faces = source.arrays()
    if faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        return None
    points, triangles = _process_triangles(vertices, faces, source.merge_digits)
    if not _closed_and_oriented(triangles):
        return None
    moments = _first_moments(points[triangles])
    if moments is None:
        return None
    volume, center = moments
    return CollisionGeometry(source, points.tobytes(), triangles.tobytes(), volume, center.tobytes())


def _prepare_object(sources):
    return tuple(_prepare_collision(source) for source in sources)


# Bound dictionary overhead and retained buffers separately. One large input
# can expand to both the original and the processed triangle representation.
_MAX_MESH_ENTRIES = 8192
_COLLISION_CACHE_BYTES = 32 << 20
_MAX_SOURCE_BYTES = 8 << 20


class CollisionGeometryPool:
    """Share local numerical data within a physics context, including between asset instances."""

    def __init__(self, max_entries=_MAX_MESH_ENTRIES, max_bytes=_COLLISION_CACHE_BYTES):
        self._max_entries = max_entries
        self._limit = min(max_bytes, _MAX_SOURCE_BYTES)
        self._remaining = max_bytes
        self._items = {}
        self._pending = {}

    @contextmanager
    def scene(self, inputs, workers):
        """Retain results only until the last ordered object has been loaded."""
        try:
            if workers is not None:
                self.dispatch(inputs, workers)
            yield
        finally:
            self._pending.clear()

    def dispatch(self, inputs, workers):
        """Issue one job per object with new triangle inputs. Publish only on read()."""
        remaining = self._remaining
        capacity = self._max_entries - len(self._items)
        for item in inputs:
            sources = {}
            for mesh in item.meshes.values():
                if capacity <= 0:
                    break
                source = read_triangles(None, min(remaining, self._limit), mesh)
                if (
                    source is not None
                    and source not in self._items
                    and source not in self._pending
                    and source not in sources
                ):
                    sources[source] = None
                    remaining -= len(source.points) + len(source.indices)
                    capacity -= 1
            if not sources:
                continue
            try:
                future = workers.submit_geometry(tuple(sources))
            except (OSError, RuntimeError):
                break
            for i, source in enumerate(sources):
                self._pending[source] = future, i

    def read(self, prim, topology=None):
        source = read_triangles(prim, self._limit, topology)
        if source is None:
            return None
        known = self._items.get(source)
        if known is not None:
            return known
        if len(self._items) >= self._max_entries or len(source.points) + len(source.indices) > self._remaining:
            return None
        pending = self._pending.pop(source, None)
        if pending is None:
            data = _prepare_collision(source)
        else:
            future, index = pending
            try:
                data = future.result()[index]
            except Exception:
                # Re-run in order so input errors surface at the same object.
                data = _prepare_collision(source)
        if data is None or data.size > self._remaining:
            return None
        self._items[source] = data
        self._remaining -= data.size
        return data
