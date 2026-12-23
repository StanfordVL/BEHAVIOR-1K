"""Accumulate J transpose times force, preserving the upstream order within each block.

A block contributes a single partial sum per column. Integer atomics combine
those partial sums before the result is added to the initialized friction force.
"""

from functools import cache

import warp as wp

from .accumulator import force_buffer, sa_add, sa_take

LANES = 32  # threads per block group: lane k takes columns k, k + 32, ...
GROUPS = 256  # block groups per world (grid stride over the JTDAJ blocks)


@cache
def _scatter_kernel(compact: bool):
    COMPACT = compact

    @wp.kernel(module="unique", enable_backward=False)
    def det_qfrc_blocks(
        efc_jtdaj_adr_in: wp.array2d(dtype=int),
        efc_jtdaj_nrow_in: wp.array2d(dtype=int),
        efc_jtdaj_nblock_in: wp.array(dtype=int),
        efc_J_rownnz_in: wp.array2d(dtype=int),
        efc_J_rowadr_in: wp.array2d(dtype=int),
        efc_J_colind_in: wp.array3d(dtype=int),
        efc_J_in: wp.array3d(dtype=float),
        efc_force_in: wp.array2d(dtype=float),
        dof_cdof_in: wp.array2d(dtype=int),
        njmax_in: int,
        changed_in: wp.array(dtype=int),
        done_in: wp.array(dtype=bool),
        words: wp.array3d(dtype=wp.int64),
    ):
        worldid, slot, lane = wp.tid()
        if done_in[worldid] or changed_in[worldid] == 0:
            return
        nblock = wp.min(efc_jtdaj_nblock_in[worldid], njmax_in)
        for blockid in range(slot, nblock, wp.static(GROUPS)):
            head = efc_jtdaj_adr_in[worldid, blockid]
            nrow = efc_jtdaj_nrow_in[worldid, blockid]
            nonzero = int(0)
            for row in range(nrow):
                if efc_force_in[worldid, head + row] != 0.0:
                    nonzero = 1
            if nonzero == 0:
                continue
            adr = efc_J_rowadr_in[worldid, head]
            width = efc_J_rownnz_in[worldid, head]
            for col in range(lane, width, wp.static(LANES)):
                sparseid = adr + col
                colind = efc_J_colind_in[worldid, 0, sparseid]
                if wp.static(COMPACT):
                    colind = dof_cdof_in[worldid, colind]
                    if colind < 0:
                        continue
                # same partial sum, same row order as MJW's _scatter_qfrc_blocks (a block's rows are back to back)
                qfrc = float(0.0)
                for row in range(nrow):
                    qfrc += efc_J_in[worldid, 0, sparseid + row * width] * efc_force_in[worldid, head + row]
                sa_add(words, worldid, colind, qfrc)

    return det_qfrc_blocks


@wp.kernel(module="unique", enable_backward=False)
def det_qfrc_take(
    changed_in: wp.array(dtype=int),
    done_in: wp.array(dtype=bool),
    words: wp.array3d(dtype=wp.int64),
    qfrc_constraint_out: wp.array2d(dtype=float),
):
    worldid, dofid = wp.tid()
    if done_in[worldid] or changed_in[worldid] == 0:
        return
    v = sa_take(words, worldid, dofid)
    qfrc_constraint_out[worldid, dofid] = qfrc_constraint_out[worldid, dofid] + v


def update_qfrc_constraint_blocks(solver, types):
    orig = solver._update_qfrc_constraint_blocks

    def _update_qfrc_constraint_blocks(m, d, ctx, changed):
        if not (m.opt.deterministic & types.DeterminismType.ATOMICS):
            return orig(m, d, ctx, changed)
        sc = solver._sparse_compact(ctx)
        dj = ctx.compact_d_full if sc else d
        nv = d.qfrc_constraint.shape[1]
        words = force_buffer(d, "_og_constraint_forces", nv)
        wp.launch(
            _scatter_kernel(sc),
            dim=(d.nworld, GROUPS, LANES),
            inputs=[
                dj.efc.jtdaj_adr,
                dj.efc.jtdaj_nrow,
                dj.efc.jtdaj_nblock,
                dj.efc.J_rownnz,
                dj.efc.J_rowadr,
                dj.efc.J_colind,
                dj.efc.J,
                d.efc.force,
                dj.dof_cdof,
                d.njmax,
                changed,
                ctx.done,
                words,
            ],
            block_dim=LANES,
        )
        wp.launch(det_qfrc_take, dim=(d.nworld, nv), inputs=[changed, ctx.done, words], outputs=[d.qfrc_constraint])

    return _update_qfrc_constraint_blocks
