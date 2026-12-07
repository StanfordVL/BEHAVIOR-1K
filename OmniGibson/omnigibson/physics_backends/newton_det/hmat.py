"""H = M + J' D J (Newton solver, sparse J, pyramidal cones) summed exactly (sa.py) instead of with recorded atomics.

MJW 4.1 builds H once per step in `solver._update_gradient` (`_update_gradient_init_h_sparse` writes M and the DOF
friction diagonal into the upper triangle of ctx.h, then `_JTDACJ_sparse` adds sum_member J_i D J_j per JTDAJ block and
entry with a float atomic) and updates it every Newton iteration in `_update_h_incremental`
(`_update_gradient_h_incremental_sparse`: +/- D J_i J_j for each row that entered / left the QUADRATIC state, one float
atomic per entry). With DeterminismType.ATOMICS both use Warp's recorded atomics, sized by capacity: ~1.2 ms per step
in a 36-box pile (about 240 us per Newton iteration for the incremental update alone).

Replacement (only when ATOMICS is set, the cone is pyramidal and the integrator is not DISCRETE):
  * the two factories return a kernel with the same signature that does nothing (no records);
  * `_cholesky_factorize_solve` (called right after either update, on the same stream, before anything reads ctx.h) is
    wrapped. Full build (skip_unchanged=False, from _update_gradient): copy ctx.h (= M part) to hbase, zero the words,
    add every term with the same per-block partial sums as MJW into 4 int64 words per upper-triangle entry, then write
    h = hbase + sum (rounded once) for every upper-triangle entry. Incremental (skip_unchanged=True): add the changed
    rows' +/- terms into the same words, then rewrite the entries those rows touch. The words persist through the step's
    iterations, so H after k updates is hbase + the exact sum of all terms so far: independent of the order of the
    additions, and a row that leaves and re-enters adds and removes exactly the same terms.
"""

import warp as wp

from .sa import sa_add, sa_peek

THREADS = 32  # lanes per row group, as MJW's _JTDAJ_THREADS_PER_GROUP
GROUPS = 256  # row groups per world (grid stride over blocks / changed rows)

_buffers: dict = {}


@wp.func
def _tri(i: int, j: int) -> int:
    return j * (j + 1) // 2 + i


def _bufs(d, ctx):
    n = ctx.h.shape[1]
    key = (id(d), d.nworld, n)
    b = _buffers.get(key)
    if b is None:
        if wp.get_device(d.qacc.device).is_capturing:
            raise RuntimeError(
                "newton_det: run one eager solver step before CUDA graph capture (H scratch not allocated)"
            )
        dev = d.qacc.device
        b = (
            wp.zeros((d.nworld, n * (n + 1) // 2, 4), dtype=wp.int64, device=dev),
            wp.zeros(ctx.h.shape, dtype=float, device=dev),
        )
        _buffers[key] = b
    return b


_kernels: dict = {}


def _make(compact: bool):
    COMPACT = compact

    @wp.kernel(module="unique", enable_backward=False)
    def det_jtdaj_add(
        efc_jtdaj_adr_in: wp.array2d(dtype=int),
        efc_jtdaj_nrow_in: wp.array2d(dtype=int),
        efc_jtdaj_nblock_in: wp.array(dtype=int),
        efc_J_rownnz_in: wp.array2d(dtype=int),
        efc_J_rowadr_in: wp.array2d(dtype=int),
        efc_J_colind_in: wp.array3d(dtype=int),
        efc_J_in: wp.array3d(dtype=float),
        efc_D_in: wp.array2d(dtype=float),
        efc_state_in: wp.array2d(dtype=int),
        dof_cdof_in: wp.array2d(dtype=int),
        ctx_done_in: wp.array(dtype=bool),
        njmax_in: int,
        words: wp.array3d(dtype=wp.int64),
    ):
        # MJW _JTDACJ_sparse (pyramidal): same entries, same per-entry partial sum over the block's QUADRATIC rows
        worldid, slot, lane = wp.tid()
        if ctx_done_in[worldid]:
            return
        count = wp.min(efc_jtdaj_nblock_in[worldid], njmax_in)
        for groupid in range(slot, count, wp.static(GROUPS)):
            head_row = efc_jtdaj_adr_in[worldid, groupid]
            block_rows = efc_jtdaj_nrow_in[worldid, groupid]
            head_adr = efc_J_rowadr_in[worldid, head_row]
            support = efc_J_rownnz_in[worldid, head_row]
            n_entries = support * (support + 1) // 2
            for entry in range(lane, n_entries, wp.static(THREADS)):
                block_col = int((wp.sqrt(float(8 * entry + 1)) - 1.0) * 0.5)
                block_row = entry - block_col * (block_col + 1) // 2
                dof_row = efc_J_colind_in[worldid, 0, head_adr + block_row]
                dof_col = efc_J_colind_in[worldid, 0, head_adr + block_col]
                hval = float(0.0)
                for member in range(block_rows):
                    member_row = head_row + member
                    if efc_state_in[worldid, member_row] == 1:  # ConstraintState.QUADRATIC (checked in apply)
                        member_adr = efc_J_rowadr_in[worldid, member_row]
                        j_row = efc_J_in[worldid, 0, member_adr + block_row]
                        j_col = efc_J_in[worldid, 0, member_adr + block_col]
                        hval += j_row * efc_D_in[worldid, member_row] * j_col
                if hval != 0.0:
                    if wp.static(COMPACT):
                        dof_row = dof_cdof_in[worldid, dof_row]
                        dof_col = dof_cdof_in[worldid, dof_col]
                        if dof_row < 0 or dof_col < 0:
                            continue
                    sa_add(words, worldid, _tri(wp.min(dof_row, dof_col), wp.max(dof_row, dof_col)), hval)

    @wp.kernel(module="unique", enable_backward=False)
    def det_hinc_add(
        efc_J_rownnz_in: wp.array2d(dtype=int),
        efc_J_rowadr_in: wp.array2d(dtype=int),
        efc_J_colind_in: wp.array3d(dtype=int),
        efc_J_in: wp.array3d(dtype=float),
        efc_D_in: wp.array2d(dtype=float),
        efc_state_in: wp.array2d(dtype=int),
        dof_cdof_in: wp.array2d(dtype=int),
        quad_changed_ids_in: wp.array2d(dtype=int),
        quad_changed_count_in: wp.array(dtype=int),
        ctx_done_in: wp.array(dtype=bool),
        write: int,
        words: wp.array3d(dtype=wp.int64),
        hbase: wp.array3d(dtype=float),
        h_out: wp.array3d(dtype=float),
    ):
        # MJW _update_gradient_h_incremental_sparse: same terms (sign * Ji * Jj), into the words (write == 0), or
        # rewrite the touched entries from the words (write == 1, a second launch)
        worldid, slot, lane = wp.tid()
        n_changes = quad_changed_count_in[worldid]
        for change_idx in range(slot, n_changes, wp.static(GROUPS)):
            efcid = quad_changed_ids_in[worldid, change_idx]
            D = efc_D_in[worldid, efcid]
            sign = float(0.0)
            if efc_state_in[worldid, efcid] == 1:  # QUADRATIC
                sign = D
            else:
                sign = -D
            rownnz = efc_J_rownnz_in[worldid, efcid]
            rowadr = efc_J_rowadr_in[worldid, efcid]
            n_entries = rownnz * (rownnz + 1) // 2
            for entry in range(lane, n_entries, wp.static(THREADS)):
                ii = int((wp.sqrt(float(8 * entry + 1)) - 1.0) * 0.5)
                jj = entry - ii * (ii + 1) // 2
                Ji = efc_J_in[worldid, 0, rowadr + ii]
                Jj = efc_J_in[worldid, 0, rowadr + jj]
                h = sign * Ji * Jj
                if h != 0.0:
                    colindi = efc_J_colind_in[worldid, 0, rowadr + ii]
                    colindj = efc_J_colind_in[worldid, 0, rowadr + jj]
                    if wp.static(COMPACT):
                        colindi = dof_cdof_in[worldid, colindi]
                        colindj = dof_cdof_in[worldid, colindj]
                        if colindi < 0 or colindj < 0:
                            continue
                    a = wp.min(colindi, colindj)
                    b = wp.max(colindi, colindj)
                    if write == 0:
                        sa_add(words, worldid, _tri(a, b), h)
                    else:
                        h_out[worldid, a, b] = hbase[worldid, a, b] + sa_peek(words, worldid, _tri(a, b))

    return det_jtdaj_add, det_hinc_add


@wp.kernel(module="unique", enable_backward=False)
def det_h_write_all(
    ctx_done_in: wp.array(dtype=bool),
    words: wp.array3d(dtype=wp.int64),
    hbase: wp.array3d(dtype=float),
    h_out: wp.array3d(dtype=float),
):
    worldid, e = wp.tid()
    if ctx_done_in[worldid]:
        return
    j = int((wp.sqrt(float(8 * e + 1)) - 1.0) * 0.5)
    # float sqrt is inexact for large e: correct j so that j(j+1)/2 <= e < (j+1)(j+2)/2
    while j > 0 and j * (j + 1) // 2 > e:
        j -= 1
    while (j + 1) * (j + 2) // 2 <= e:
        j += 1
    i = e - j * (j + 1) // 2
    h_out[worldid, i, j] = hbase[worldid, i, j] + sa_peek(words, worldid, e)


def _ours(m, types) -> bool:
    return (
        bool(m.opt.deterministic & types.DeterminismType.ATOMICS)
        and m.opt.cone == types.ConeType.PYRAMIDAL
        and m.opt.integrator != types.IntegratorType.DISCRETE
    )


_noop: dict = {}


def _noop_like(kernel_factory_args, make_sig):
    k = _noop.get(kernel_factory_args)
    if k is None:
        k = _noop[kernel_factory_args] = make_sig()
    return k


def _noop_jtdacj():
    @wp.kernel(module="unique", enable_backward=False)
    def det_noop_jtdacj(
        opt_impratio_invsqrt: wp.array(dtype=float),
        contact_friction_in: wp.array(dtype=wp.types.vector(5, float)),
        contact_dim_in: wp.array(dtype=int),
        efc_id_in: wp.array2d(dtype=int),
        efc_jtdaj_adr_in: wp.array2d(dtype=int),
        efc_jtdaj_nrow_in: wp.array2d(dtype=int),
        efc_jtdaj_nblock_in: wp.array(dtype=int),
        efc_J_rownnz_in: wp.array2d(dtype=int),
        efc_J_rowadr_in: wp.array2d(dtype=int),
        efc_J_colind_in: wp.array3d(dtype=int),
        efc_J_in: wp.array3d(dtype=float),
        efc_D_in: wp.array2d(dtype=float),
        efc_state_in: wp.array2d(dtype=int),
        dof_cdof_in: wp.array2d(dtype=int),
        ctx_Jaref_in: wp.array2d(dtype=float),
        ctx_done_in: wp.array(dtype=bool),
        groups_per_world: int,
        h_out: wp.array3d(dtype=float),
    ):
        pass

    return det_noop_jtdacj


def _noop_hinc():
    @wp.kernel(module="unique", enable_backward=False)
    def det_noop_hinc(
        efc_J_rownnz_in: wp.array2d(dtype=int),
        efc_J_rowadr_in: wp.array2d(dtype=int),
        efc_J_colind_in: wp.array3d(dtype=int),
        efc_J_in: wp.array3d(dtype=float),
        efc_D_in: wp.array2d(dtype=float),
        efc_state_in: wp.array2d(dtype=int),
        dof_cdof_in: wp.array2d(dtype=int),
        quad_changed_ids_in: wp.array2d(dtype=int),
        quad_changed_count_in: wp.array(dtype=int),
        slots_per_world: int,
        ctx_h_out: wp.array3d(dtype=float),
    ):
        pass

    return det_noop_hinc


def patch(S, types, pre_hook=None) -> list[str]:
    orig_jtdacj = S._JTDACJ_sparse
    orig_hinc = S._update_gradient_h_incremental_sparse
    orig_chol = S._cholesky_factorize_solve
    PYR = types.ConeType.PYRAMIDAL

    def _JTDACJ_sparse(compact, cone, max_condim, block_dim, max_records=0, is_discrete=False, deterministic=False):
        if deterministic and cone == PYR and not is_discrete:
            return _noop_like(("jtdacj",), _noop_jtdacj)
        return orig_jtdacj(compact, cone, max_condim, block_dim, max_records, is_discrete, deterministic)

    def _update_gradient_h_incremental_sparse(compact, max_records=0, deterministic=False):
        # only called with deterministic=True when the model's ATOMICS flag is set; DISCRETE / elliptic models are
        # refused at the first full build below (the incremental factory does not see the cone or integrator)
        if deterministic:
            return _noop_like(("hinc",), _noop_hinc)
        return orig_hinc(compact, max_records, deterministic)

    def _cholesky_factorize_solve(m, d, ctx, skip_unchanged=False, skip_noflip=False, compact=False):
        if bool(m.opt.deterministic & types.DeterminismType.ATOMICS):
            if pre_hook is not None:
                pre_hook(m, d, ctx, skip_noflip)  # grad.reduce_grad_dot
            if not _ours(m, types):
                raise NotImplementedError(
                    "newton_det: deterministic H supports pyramidal cones, integrator != DISCRETE"
                )
            sc = S._sparse_compact(ctx)
            if m.is_sparse or sc:
                _update_h(S, m, d, ctx, skip_unchanged, sc)
        return orig_chol(m, d, ctx, skip_unchanged, skip_noflip, compact)

    S._JTDACJ_sparse = _JTDACJ_sparse
    S._update_gradient_h_incremental_sparse = _update_gradient_h_incremental_sparse
    S._cholesky_factorize_solve = _cholesky_factorize_solve
    return ["solver._JTDACJ_sparse / _update_gradient_h_incremental_sparse / _cholesky_factorize_solve: exact H"]


def _update_h(S, m, d, ctx, incremental: bool, sc: bool):
    dj = ctx.compact_d_full if sc else d
    words, hbase = _bufs(d, ctx)
    ks = _kernels.get(sc)
    if ks is None:
        ks = _kernels[sc] = _make(sc)
    jtdaj_add, hinc_add = ks
    n = ctx.h.shape[1]
    if not incremental:
        wp.copy(hbase, ctx.h)
        words.zero_()
        wp.launch(
            jtdaj_add,
            dim=(d.nworld, GROUPS, THREADS),
            inputs=[
                dj.efc.jtdaj_adr,
                dj.efc.jtdaj_nrow,
                dj.efc.jtdaj_nblock,
                dj.efc.J_rownnz,
                dj.efc.J_rowadr,
                dj.efc.J_colind,
                dj.efc.J,
                d.efc.D,
                d.efc.state,
                dj.dof_cdof,
                ctx.done,
                d.njmax,
                words,
            ],
            block_dim=THREADS,
        )
        wp.launch(det_h_write_all, dim=(d.nworld, n * (n + 1) // 2), inputs=[ctx.done, words, hbase, ctx.h])
    else:
        args = [
            dj.efc.J_rownnz,
            dj.efc.J_rowadr,
            dj.efc.J_colind,
            dj.efc.J,
            d.efc.D,
            d.efc.state,
            dj.dof_cdof,
            ctx.quad_changed_ids,
            ctx.quad_changed_count,
            ctx.done,
        ]
        wp.launch(hinc_add, dim=(d.nworld, GROUPS, THREADS), inputs=[*args, 0, words, hbase, ctx.h], block_dim=THREADS)
        wp.launch(hinc_add, dim=(d.nworld, GROUPS, THREADS), inputs=[*args, 1, words, hbase, ctx.h], block_dim=THREADS)
