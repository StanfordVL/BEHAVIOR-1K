"""grad and |grad|^2 per world without Warp's recorded atomics.

MJW 4.1 `solver._update_gradient_grad(stable_fast, deterministic)` is launched on (nworld, nv): each thread writes
grad = Ma - qfrc_smooth - qfrc_constraint and adds grad^2 to grad_dot[world] (zeroed before by
`_update_gradient_zero_grad_dot`) with a float atomic, which DeterminismType.ATOMICS turns into a recorded atomic
(~1.5 ms per step in a 36-box pile: two launches per Newton iteration, records sized by capacity).

Replacement (Newton solver; ATOMICS set): the factory returns a kernel with the same signature and launch that only
writes grad. grad_dot is added by `reduce_grad_dot`, which hmat.py's `_cholesky_factorize_solve` wrapper calls first:
in MJW both gradient launch sites (`_update_gradient`, `_update_gradient_incremental`) call
`_cholesky_factorize_solve` right after the gradient and the H update, nothing reads grad_dot in between, and the
cholesky call's skip_noflip is the gradient's stable_fast. One thread block per world sums grad^2 over its dofs (each
thread a fixed strided set, float64), then a tile reduction in a fixed tree order (as MJW's own CG kernel
`_update_gradient_grad_tiled`): run-to-run identical. Same skip rules: done worlds; with stable_fast, worlds whose
state did not change.
"""

import warp as wp

BLOCK = 128
_cache = {}


def _make(stable_fast: bool):
    STABLE_FAST = stable_fast

    @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
    def det_gradient_grad(
        qfrc_smooth_in: wp.array2d(dtype=float),
        qfrc_constraint_in: wp.array2d(dtype=float),
        efc_Ma_in: wp.array2d(dtype=float),
        state_changed_count_in: wp.array(dtype=int),
        ctx_done_in: wp.array(dtype=bool),
        ctx_grad_out: wp.array2d(dtype=float),
        ctx_grad_dot_out: wp.array(dtype=float),
    ):
        worldid, dofid = wp.tid()
        if ctx_done_in[worldid]:
            return
        if wp.static(STABLE_FAST):
            if state_changed_count_in[worldid] == 0:
                return
        ctx_grad_out[worldid, dofid] = (
            efc_Ma_in[worldid, dofid] - qfrc_smooth_in[worldid, dofid] - qfrc_constraint_in[worldid, dofid]
        )

    return det_gradient_grad


def _make_reduce(stable_fast: bool):
    STABLE_FAST = stable_fast

    @wp.kernel(module="unique", enable_backward=False)
    def det_grad_dot(
        nv: int,
        grad_in: wp.array2d(dtype=float),
        state_changed_count_in: wp.array(dtype=int),
        ctx_done_in: wp.array(dtype=bool),
        ctx_grad_dot_out: wp.array(dtype=float),
    ):
        worldid, lane = wp.tid()
        skip = ctx_done_in[worldid]
        if wp.static(STABLE_FAST):
            skip = skip or state_changed_count_in[worldid] == 0
        acc = wp.float64(0.0)
        if not skip:
            for i in range(lane, nv, wp.static(BLOCK)):
                g = grad_in[worldid, i]
                acc += wp.float64(g * g)
        total = wp.tile_reduce(wp.add, wp.tile(acc, preserve_type=True))
        if lane == 0 and not skip:
            ctx_grad_dot_out[worldid] = ctx_grad_dot_out[worldid] + wp.float32(total[0])

    return det_grad_dot


_reduce = {}


def reduce_grad_dot(m, d, ctx, stable_fast: bool):
    k = _reduce.get(stable_fast)
    if k is None:
        k = _reduce[stable_fast] = _make_reduce(stable_fast)
    changed = ctx.state_changed_count if stable_fast else d.nefc
    wp.launch_tiled(k, dim=d.nworld, inputs=[m.nv, ctx.grad, changed, ctx.done, ctx.grad_dot], block_dim=BLOCK)


def update_gradient_grad(orig):
    """Replacement factory for solver._update_gradient_grad(stable_fast, deterministic=False)."""

    def _update_gradient_grad(stable_fast, deterministic=False):
        if not deterministic:
            return orig(stable_fast, deterministic)
        k = _cache.get(stable_fast)
        if k is None:
            k = _cache[stable_fast] = _make(stable_fast)
        return k

    _update_gradient_grad._newton_det = True
    return _update_gradient_grad
