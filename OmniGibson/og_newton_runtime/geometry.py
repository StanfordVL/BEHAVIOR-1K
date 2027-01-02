"""Per-scene collision geometry, independent of OmniGibson, Prim wrappers and GPU state.

Source triangles are used for dimensions and Newton input. Trimesh also merges
vertices during processing, so its processed topology is kept separately for
volume calculations. Never substitute one representation for the other.
"""

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True, slots=True)
class Triangles:
    """A snapshot in USD point and corner order. All face counts are exactly three."""

    points: bytes
    indices: bytes

    def arrays(self):
        return (
            np.frombuffer(self.points, dtype=np.float32).reshape(-1, 3),
            np.frombuffer(self.indices, dtype=np.int32).reshape(-1, 3),
        )


def read_triangles(prim, max_bytes):
    """Read one default-time triangle mesh. Decline unsupported data before any processing."""
    if prim.GetTypeName() != "Mesh":
        return None
    counts = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
    if counts.dtype != np.int32 or counts.ndim != 1 or not counts.size or not (counts == 3).all():
        return None
    points = np.asarray(prim.GetAttribute("points").Get())
    indices = np.asarray(prim.GetAttribute("faceVertexIndices").Get())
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
    return Triangles(points.tobytes(), indices.tobytes())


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

    def matches(self, prim):
        return self.source == read_triangles(prim, len(self.source.points) + len(self.source.indices))

    def world_volume(self, transform):
        # Keep Trimesh's exact transform, including its near-identity test and winding rule.
        # Reprocessing these already merged points can change vertex order.
        transformed = trimesh.Trimesh(
            vertices=np.frombuffer(self.vertices, dtype=np.float64).reshape(-1, 3).copy(),
            faces=np.frombuffer(self.faces, dtype=np.int64).reshape(-1, 3).copy(),
            process=False,
        )
        transformed.apply_transform(transform)
        # The source already passed the closed-manifold and winding checks. A
        # transform can reverse every face at once but cannot change connectivity.
        # Let the caller use the normal convex-hull fallback for invalid results.
        if np.isfinite(transformed.center_mass).all() and transformed.volume > 0.0:
            return transformed.volume
        return None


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

    def read(self, prim):
        source = read_triangles(prim, self._limit)
        if source is None:
            return None
        known = self._items.get(source)
        if known is not None:
            return known
        if len(self._items) >= self._max_entries or len(source.points) + len(source.indices) > self._remaining:
            return None
        vertices, faces = source.arrays()
        if faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
            return None
        mesh = trimesh.Trimesh(vertices=vertices.copy(), faces=faces.copy())
        if not mesh.is_volume or mesh.vertices.dtype != np.float64 or mesh.faces.dtype != np.int64:
            return None
        data = CollisionGeometry(
            source,
            mesh.vertices.tobytes(),
            mesh.faces.tobytes(),
            mesh.volume,
            np.asarray(mesh.center_mass, dtype=np.float64).tobytes(),
        )
        if data.size > self._remaining:
            return None
        self._items[source] = data
        self._remaining -= data.size
        return data
