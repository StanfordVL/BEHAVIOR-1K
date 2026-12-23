"""Compute gradients per DOF and reduce their squared norm in a fixed tree per world.

Both gradient paths call Cholesky before the first read of grad_dot. Its wrapper
launches the reduction with the same skip flags as the gradient kernel.
"""

from functools import cache

import warp as wp

BLOCK = 128


@cache
def _gradient_kernel(stable_fast: bool):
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


@cache
def _reduction_kernel(stable_fast: bool):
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


def reduce_grad_dot(m, d, ctx, stable_fast: bool):
    kernel = _reduction_kernel(stable_fast)
    changed = ctx.state_changed_count if stable_fast else d.nefc
    wp.launch_tiled(kernel, dim=d.nworld, inputs=[m.nv, ctx.grad, changed, ctx.done, ctx.grad_dot], block_dim=BLOCK)


def update_gradient_grad(orig):
    """Replacement factory for solver._update_gradient_grad(stable_fast, deterministic=False)."""

    def _update_gradient_grad(stable_fast, deterministic=False):
        if not deterministic:
            return orig(stable_fast, deterministic)
        return _gradient_kernel(stable_fast)

    return _update_gradient_grad
