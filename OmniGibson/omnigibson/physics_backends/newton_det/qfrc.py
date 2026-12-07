"""qfrc_constraint = J' f over the JTDAJ blocks, summed exactly (sa.py) instead of with Warp's recorded atomics.

MuJoCo Warp 4.1 (Newton solver, sparse J) computes J' f per iteration in `solver._update_qfrc_constraint`:
`_init_qfrc_constraint_sparse` writes each dof's DOF-friction force (or 0), then `_update_qfrc_constraint_blocks`
adds, for every JTDAJ block (the rows of one constraint, stored back to back) and every column of the block, the
block's partial sum sum_row J[row, col] f[row] with one float atomic per (block, column). With
DeterminismType.ATOMICS MJW makes those atomics run-to-run deterministic with Warp's RUN_TO_RUN records (record,
radix sort, reduce by key): about 2.5 ms per step of the 2.9 ms total in a 36-box pile, more than the whole
default step.

Here `_update_qfrc_constraint_blocks` is replaced (when ATOMICS is set): the same per-(block, column) partial sum, in the
same row order, goes into 4 int64 words per dof with two integer atomics (exact, so the order of the blocks does not
matter; 32 lanes share a block's columns), then one kernel adds the rounded sum to the friction value written by the init kernel and resets the words.
Same skip rules as MJW: worlds that are done, or whose state did not change (`changed[w] == 0`), are left as they are.
"""

import warp as wp

from .sa import sa_add, sa_take

_buffers: dict = {}


def _words(d, nv: int):
    key = (id(d), d.nworld, nv)
    buf = _buffers.get(key)
    if buf is None:
        if wp.get_device(d.qacc.device).is_capturing:
            raise RuntimeError(
                "newton_det: run one eager solver step before CUDA graph capture (J'f scratch not allocated)"
            )
        buf = wp.zeros((d.nworld, nv, 4), dtype=wp.int64, device=d.qacc.device)
        _buffers[key] = buf
    return buf


LANES = 32  # threads per block group: lane k takes columns k, k + 32, ...
GROUPS = 256  # block groups per world (grid stride over the JTDAJ blocks)


def _make_scatter(compact: bool):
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


_scatter = {}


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


def update_qfrc_constraint_blocks(S, types, orig):
    """Factory for the replacement of solver._update_qfrc_constraint_blocks (same signature)."""

    def _update_qfrc_constraint_blocks(m, d, ctx, changed):
        if not (m.opt.deterministic & types.DeterminismType.ATOMICS):
            return orig(m, d, ctx, changed)
        sc = S._sparse_compact(ctx)
        dj = ctx.compact_d_full if sc else d
        nv = d.qfrc_constraint.shape[1]
        words = _words(d, nv)
        k = _scatter.get(sc)
        if k is None:
            k = _scatter[sc] = _make_scatter(sc)
        wp.launch(
            k,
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

    _update_qfrc_constraint_blocks._newton_det = True
    return _update_qfrc_constraint_blocks
