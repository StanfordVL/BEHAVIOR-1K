"""Body wrenches to dof space (support.apply_ft, sparse wrenches) summed exactly (sa.py) instead of recorded atomics.

MJW 4.1 `support.apply_ft(m, d, ft, qfrc, flg_add, sparse=True)` (xfrc_applied -> qfrc_applied every step) launches one
thread per body that walks the body's ancestor dofs and adds cdof . wrench into qfrc with a float atomic per dof; with
DeterminismType.ATOMICS these are recorded (~0.08 ms per step in a 36-box pile). The dense variant (one thread per dof
gathering its subtree) is already one writer per dof and is left alone.

Replacement for sparse=True with ATOMICS set: the same per-(body, dof) terms, computed by the same expressions, go into
4 int64 words per dof; a second kernel writes qfrc = (qfrc if flg_add else 0) + the rounded sum and resets the words.
"""

import warp as wp

from .sa import sa_add, sa_take

_buffers: dict = {}


@wp.kernel(module="unique", enable_backward=False)
def det_ft_scatter(
    body_rootid: wp.array(dtype=int),
    body_weldid: wp.array(dtype=int),
    body_dofnum: wp.array(dtype=int),
    body_dofadr: wp.array(dtype=int),
    dof_parentid: wp.array(dtype=int),
    xipos_in: wp.array2d(dtype=wp.vec3),
    subtree_com_in: wp.array2d(dtype=wp.vec3),
    cdof_in: wp.array2d(dtype=wp.spatial_vector),
    ft_in: wp.array2d(dtype=wp.spatial_vector),
    words: wp.array3d(dtype=wp.int64),
):
    # MJW support._apply_ft_scatter, terms into the words
    worldid, bodyid = wp.tid()
    ft = ft_in[worldid, bodyid]
    if ft == wp.spatial_vector():
        return
    weldid = body_weldid[bodyid]
    dofnum = body_dofnum[weldid]
    if dofnum == 0:
        return
    force = wp.spatial_top(ft)
    offset = xipos_in[worldid, bodyid] - subtree_com_in[worldid, body_rootid[bodyid]]
    torque = wp.spatial_bottom(ft) + wp.cross(offset, force)
    dofid = body_dofadr[weldid] + dofnum - 1
    while dofid >= 0:
        cdof = cdof_in[worldid, dofid]
        qfrc = wp.dot(wp.spatial_bottom(cdof), force) + wp.dot(wp.spatial_top(cdof), torque)
        sa_add(words, worldid, dofid, qfrc)
        dofid = dof_parentid[dofid]


@wp.kernel(module="unique", enable_backward=False)
def det_ft_take(flg_add: int, words: wp.array3d(dtype=wp.int64), qfrc_out: wp.array2d(dtype=float)):
    worldid, dofid = wp.tid()
    v = sa_take(words, worldid, dofid)
    if flg_add != 0:
        v = qfrc_out[worldid, dofid] + v
    qfrc_out[worldid, dofid] = v


def patch(SUP, types) -> list[str]:
    orig = SUP.apply_ft

    def apply_ft(m, d, ft, qfrc, flg_add, sparse=False):
        if not sparse or not (m.opt.deterministic & types.DeterminismType.ATOMICS):
            return orig(m, d, ft, qfrc, flg_add, sparse)
        key = (id(d), d.nworld, m.nv)
        b = _buffers.get(key)
        if b is None:
            if wp.get_device(d.qacc.device).is_capturing:
                raise RuntimeError("newton_det: run one eager solver step before CUDA graph capture (apply_ft scratch)")
            b = _buffers[key] = wp.zeros((d.nworld, m.nv, 4), dtype=wp.int64, device=d.qacc.device)
        words = b
        wp.launch(
            det_ft_scatter,
            dim=(d.nworld, m.nbody),
            inputs=[
                m.body_rootid,
                m.body_weldid,
                m.body_dofnum,
                m.body_dofadr,
                m.dof_parentid,
                d.xipos,
                d.subtree_com,
                d.cdof,
                ft,
                words,
            ],
        )
        wp.launch(det_ft_take, dim=(d.nworld, m.nv), inputs=[int(flg_add), words], outputs=[qfrc])

    SUP.apply_ft = apply_ft
    return ["support.apply_ft (sparse wrenches): exact sum"]
