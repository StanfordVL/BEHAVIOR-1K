"""Newton view registration and immutable topology. No scene, USD, or Prim imports.

The index contains only structural data. Newton can swap live state and control
buffers between steps without changing the model.
"""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from operator import itemgetter
from types import MappingProxyType


_pending_views: ContextVar[list | None] = ContextVar("pending_newton_views", default=None)


@contextmanager
def stage_views():
    """Keep the last successful binding visible until this import finishes.

    A link refresh inside an object load commits with its parent. Discard just
    the failed group's writes if a caller catches an error and retries.
    """
    parent = _pending_views.get()
    updates = []
    token = _pending_views.set(updates)
    try:
        yield
    finally:
        _pending_views.reset(token)
    if parent is not None:
        parent.extend(updates)
    else:
        for registry, path, view in updates:
            registry[path] = view


def register_view(registry, path, view):
    pending = _pending_views.get()
    if pending is None:
        registry[path] = view
    else:
        pending.append((registry, path, view))
    return view


def _indices(values):
    """Own the bytes even if the caller passed a CPU view of a mutable model."""
    import numpy as np

    data = np.array(values, dtype=np.int32, copy=True)
    data.flags.writeable = False
    return data


def _path_maps(paths):
    # Own the import order, including aliases. The last path for each index
    # wins reverse lookup, as in the original backend and root-frame writer.
    forward = dict(paths)
    return MappingProxyType(forward), MappingProxyType({idx: path for path, idx in forward.items()})


def _links_by_ancestor(bodies):
    # Stable sorting preserves import order among aliases. A path belongs to
    # every enclosing scope, including nested links, but not to itself.
    groups = {}
    for link in sorted(bodies.items(), key=itemgetter(1)):
        path = link[0]
        while "/" in path:
            path = path.rsplit("/", 1)[0]
            groups.setdefault(path, []).append(link)
    return {scope: tuple(links) for scope, links in groups.items()}


def _breadth_first_joint_order(joint_parent, joint_child, global_joint_idx):
    by_parent = {}
    for j in global_joint_idx:
        by_parent.setdefault(int(joint_parent[j]), []).append(j)
    child_bodies = {int(joint_child[j]) for j in global_joint_idx}
    queue = deque(sorted(set(by_parent) - child_bodies))
    ordered, seen_joints, seen_bodies = [], set(), set(queue)
    while queue:
        body = queue.popleft()
        for j in by_parent.get(body, ()):
            if j in seen_joints:
                continue
            seen_joints.add(j)
            ordered.append(j)
            child = int(joint_child[j])
            if child not in seen_bodies:
                seen_bodies.add(child)
                queue.append(child)
    ordered.extend(j for j in global_joint_idx if j not in seen_joints)
    assert sorted(ordered) == sorted(global_joint_idx), "joint reordering dropped or duplicated a joint"
    return ordered


class NewtonEntityIndex:
    """Resolve links, free joints and shapes once, including joints without a USD path."""

    def __init__(self, bodies, joints, parent, child, types, q_start, qd_start, shape_body, free_type):
        self.bodies, self.body_paths = _path_maps(bodies)
        self.joints, self.joint_paths = _path_maps(joints)
        self._links = _links_by_ancestor(self.bodies)
        self.parent = _indices(parent)
        self.child = _indices(child)
        self.types = _indices(types)
        self.q_start = _indices(q_start)
        self.qd_start = _indices(qd_start)
        self.shape_body = _indices(shape_body)
        self._world_joints = {}
        self._by_body = {}
        self._first_free = {}
        self._last_free = {}
        for j in range(len(child)):
            body = int(child[j])
            if parent[j] == -1:
                self._world_joints[body, int(types[j])] = j
            if j in self.joint_paths:
                self._by_body.setdefault(body, []).append(j)
            if types[j] == free_type:
                starts = int(q_start[j]), int(qd_start[j])
                # Preserve the different scalar and batch semantics even on duplicate links.
                self._first_free.setdefault(body, starts)
                self._last_free[body] = starts

    @classmethod
    def from_builder(cls, builder, bodies, joints, free_type):
        """Copy the exact host topology used by Newton 1.9 finalize, including the two end offsets.

        Call after finalize. This owns its data even when the builder gets reused.
        Dynamic state and corrected inertias always come from the model itself.
        """
        return cls(
            bodies,
            joints,
            builder.joint_parent,
            builder.joint_child,
            builder.joint_type,
            [*builder.joint_q_start, builder.joint_coord_count],
            [*builder.joint_qd_start, builder.joint_dof_count],
            builder.shape_body,
            free_type,
        )

    def world_joint(self, body, kind):
        """Last matching world joint, including generated joints without a USD path."""
        return self._world_joints.get((body, int(kind)))

    def root_offsets(self, body):
        return self._first_free.get(body, (None, None))

    def batch_offsets(self, bodies):
        q, qd = {}, {}
        for body in bodies:
            if body in self._last_free:
                q[body], qd[body] = self._last_free[body]
        return q, qd

    def links_below(self, path):
        """Strict descendants in body order. A link alias remains a separate path."""
        return self._links.get(path.rstrip("/"), ())

    def entity_links(self, path):
        """A floating articulation is addressed by its root link, a fixed one by its scope."""
        scope = path.rsplit("/", 1)[0] if path in self.bodies else path
        return self.links_below(scope)

    def articulation_joints(self, root_path):
        # Preserve the old entity-prefix rule, including nested links, and the
        # breadth-first ordering used by serialization and controller DOF indices.
        bodies = {self.bodies[root_path]}
        bodies.update(idx for _, idx in self.entity_links(root_path))
        joints = sorted(j for idx in bodies for j in self._by_body.get(idx, ()))
        return _breadth_first_joint_order(self.parent, self.child, joints)
