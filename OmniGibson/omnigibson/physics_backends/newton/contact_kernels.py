"""Consume Newton contact snapshots on the GPU, in the order used by the torch contact views."""

import warp as wp

from omnigibson.physics_backends.newton.contact import ContactSnapshots


@wp.func_native("return __ballot_sync(0xffffffffu, hit);")
def _ballot(hit: bool) -> wp.uint32: ...


@wp.func_native("return __ffs(mask) - 1;")
def _first(mask: wp.uint32) -> int: ...


@wp.func
def _body(shape_body: wp.array[int], shape: int) -> int:
    # Match torch shape_body[shape] for a missing Newton shape (MuJoCo flex uses -1).
    return shape_body[shape if shape >= 0 else shape + shape_body.shape[0]]


@wp.kernel(enable_backward=False)
def _forces(
    count: wp.array[int],
    shape0: wp.array2d[int],
    shape1: wp.array2d[int],
    force: wp.array3d[float],
    shape_body: wp.array[int],
    rows: wp.array[wp.int64],
    cols: wp.array[wp.int64],
    impulses: wp.array4d[float],
    backward: wp.array4d[float],
    net: wp.array3d[float],
):
    # Exactly one warp owns each (step, sensor) row. Lanes identify matching contacts in parallel.
    # Visit set bits low to high, forward before reverse, so even cancelling contributions add in
    # the same order as the two index_put_(accumulate=True) calls. Never read unused capacity.
    step, row, lane = wp.tid()
    n = wp.min(count[step], shape0.shape[1])
    total = float(0.0)
    for reverse in range(2):
        subtotal = float(0.0)
        for start in range(0, n, 32):
            idx = start + lane
            hit = bool(False)
            if idx < n:
                src = shape0[step, idx] if reverse == 0 else shape1[step, idx]
                hit = int(rows[_body(shape_body, src) + 1]) == row
            mask = _ballot(hit)
            if lane < 3:
                while mask != wp.uint32(0):
                    i = start + _first(mask)
                    mask = mask & (mask - wp.uint32(1))
                    f = force[step, i, lane]
                    other = shape1[step, i]
                    if reverse != 0:
                        f = -f
                        other = shape0[step, i]
                    subtotal += f
                    col = int(cols[_body(shape_body, other) + 1])
                    # A self-pair contributes twice to the net force but once to the matrix.
                    if col >= 0:
                        if reverse == 0:
                            impulses[step, row, col, lane] = impulses[step, row, col, lane] + f
                        elif _body(shape_body, other) != _body(shape_body, shape1[step, i]):
                            backward[step, row, col, lane] = backward[step, row, col, lane] + f
        # Each torch scatter sums its inputs starting at zero, then adds the subtotal to the destination.
        total += subtotal
    if lane < 3:
        net[step, row, lane] = total


@wp.kernel(enable_backward=False)
def _combine(impulses: wp.array4d[float], backward: wp.array4d[float]):
    s, r, c, k = wp.tid()
    impulses[s, r, c, k] = impulses[s, r, c, k] + backward[s, r, c, k]


@wp.kernel(enable_backward=False)
def _transforms(body_q: wp.array3d[float], indices: wp.array[wp.int64], transforms: wp.array3d[float]):
    s, b, k = wp.tid()
    transforms[s, b, k] = body_q[s, int(indices[b]), k]


class ContactViewGraph:
    """Keep the graph and its scratch arrays alive for one set of RigidContactAPI buffers."""

    def __init__(self, snap: ContactSnapshots, shape_body, api):
        # initialize_view replaces the step counter together with every lookup and output array.
        self.view_token = api._N_STEPS_GPU
        self._backward = {i: wp.empty_like(a) for i, a in api._PENDING_IMPULSES_WP.items()}
        wp.load_module(module=__name__, device=shape_body.device, block_dim=32)
        with wp.ScopedCapture(device=shape_body.device) as capture:
            _write_views(snap, shape_body, api, self._backward)
        if capture.graph is None:
            raise RuntimeError("Warp did not return a contact view graph")
        self.graph = capture.graph


def _write_views(snap: ContactSnapshots, shape_body, api, backward_buffers):
    inputs = [wp.from_torch(a) for a in (snap.count, snap.shape0, snap.shape1, snap.force)]
    poses = wp.from_torch(snap.body_q)
    device = shape_body.device
    for scene, view in api._CONTACT_VIEW.items():
        impulses = api._PENDING_IMPULSES_WP[scene]
        net = api._PENDING_NET_FORCES_WP[scene]
        transforms = api._PENDING_TRANSFORMS_WP[scene]
        indices = api._RIGID_BODY_VIEW[scene]._body_indices
        backward = backward_buffers[scene]
        impulses.zero_()
        backward.zero_()
        wp.launch(
            _forces,
            dim=(snap.n_slots, view.sensor_count, 32),
            inputs=[*inputs, shape_body, wp.from_torch(view._row_lookup), wp.from_torch(view._col_lookup)],
            outputs=[impulses, backward, net],
            device=device,
            block_dim=32,
        )
        wp.launch(_combine, dim=impulses.shape, inputs=[impulses, backward], device=device, block_dim=32)
        wp.launch(
            _transforms,
            dim=transforms.shape,
            inputs=[poses, wp.from_torch(indices)],
            outputs=[transforms],
            block_dim=32,
            device=device,
        )


@wp.kernel(enable_backward=False)
def _snapshot(
    count: wp.array[int],
    src0: wp.array[int],
    src1: wp.array[int],
    forces: wp.array[wp.spatial_vector],
    dst_count: wp.array[int],
    dst0: wp.array[int],
    dst1: wp.array[int],
    dst_force: wp.array2d[float],
):
    i = wp.tid()
    if i == 0:
        dst_count[0] = count[0]
    if i < count[0]:
        dst0[i] = src0[i]
        dst1[i] = src1[i]
        f = forces[i]
        for k in range(3):
            dst_force[i, k] = f[k]


def capture_slot(solver, contacts, body_q, snap: ContactSnapshots, slot):
    """Record one contact export and its active prefix. The body state alternates between two buffers."""
    device = body_q.device
    wp.load_module(module=__name__, device=device, block_dim=32)
    with wp.ScopedCapture(device=device) as capture:
        solver._populate_contact_observables(contacts, contacts.force)
        wp.copy(wp.from_torch(snap.body_q[slot], dtype=body_q.dtype), body_q)
        wp.launch(
            _snapshot,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.force,
            ],
            outputs=[
                wp.from_torch(snap.count[slot : slot + 1]),
                wp.from_torch(snap.shape0[slot]),
                wp.from_torch(snap.shape1[slot]),
                wp.from_torch(snap.force[slot]),
            ],
            device=device,
            block_dim=32,
        )
    return capture.graph
