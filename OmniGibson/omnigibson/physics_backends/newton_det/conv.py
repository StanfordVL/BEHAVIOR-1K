"""Newton -> MJW contact conversion: compacted slots from a prefix sum instead of a replayed atomic counter.

Newton 1.9 `kernels.convert_newton_contacts_to_mjwarp_kernel` (one thread per Newton contact, launched by
`SolverMuJoCo._convert_contacts_to_mjwarp`) gives each eligible contact a compacted MJW slot with
`cid = wp.atomic_add(nacon_out, 0, 1)`. With deterministic=RUN_TO_RUN Newton compiles that module with Warp's
deterministic mode, which replays the counter so that slots follow thread order (~0.1 ms per physics step in
OmniGibson, mostly fixed cost over the contact capacity).

Replacement (solver deterministic mode RUN_TO_RUN): the same kernel recompiled from Newton's source twice, with
checked edits, and an exclusive prefix sum in between:
  pass A: every thread clears its flag; an eligible contact (it reaches the slot allocation) sets flag = 1. A
          writes nothing else except tid_to_cid = -1 (B rewrites every entry it touches); on the fast path
          (contact set unchanged) A does nothing.
  scan:   slot[tid] = sum of flags of threads < tid (integer, exact).
  pass B: the original kernel with `cid = slot[tid]`, then nacon_out += number of eligible contacts on the full
          path (what the counter would hold).
Slots therefore follow thread order, as with Warp's replayed counter: the output is the same, bit for bit
(checked against Newton's own kernel).
"""

import warp as wp

from ._srcpatch import redefine

_SIG = """    compact_stale: bool,
):
"""
_KERNEL_A = [
    ('@wp.kernel(module="unique", module_options={"fast_math": True})\n', ""),
    (
        _SIG,
        """    compact_stale: bool,
    det_flag: wp.array[wp.int32],
):
""",
    ),
    (
        """    tid = wp.tid()
""",
        """    tid = wp.tid()
    det_flag[tid] = 0
""",
    ),
    # pass A prints nothing (pass B keeps Newton's warning)
    (
        """        if tid == 0 and not compact_stale and count > naconmax:""",
        """        if tid < 0 and not compact_stale and count > naconmax:""",
    ),
    (
        """        cid = wp.atomic_add(nacon_out, 0, 1)
""",
        """        det_flag[tid] = 1
        cid = naconmax
""",
    ),
    # fast path: nothing to do in pass A
    (
        """        cid = tid_to_cid[tid]
""",
        """        cid = -1
""",
    ),
    ("def convert_newton_contacts_to_mjwarp_kernel(", "def det_convert_pass_a("),
]
_KERNEL_B = [
    ('@wp.kernel(module="unique", module_options={"fast_math": True})\n', ""),
    (
        _SIG,
        """    compact_stale: bool,
    det_slot: wp.array[wp.int32],
):
""",
    ),
    (
        """        cid = wp.atomic_add(nacon_out, 0, 1)
""",
        """        cid = det_slot[tid]
""",
    ),
    ("def convert_newton_contacts_to_mjwarp_kernel(", "def det_convert_pass_b("),
]
_METHOD = [
    # (source dedented to the def)
    (
        """    wp.launch(
        convert_newton_contacts_to_mjwarp_kernel,
""",
        """    _newton_det_convert_launch(
        self,
""",
    ),
]


@wp.kernel(module="unique", enable_backward=False)
def det_convert_count(
    n: int, flag: wp.array(dtype=wp.int32), slot: wp.array(dtype=wp.int32), nacon_out: wp.array(dtype=int)
):
    # flags are all 0 on the fast path, so the counter is left as it is there
    if n > 0:
        nacon_out[0] = nacon_out[0] + slot[n - 1] + flag[n - 1]


_scratch: dict = {}
_OPTS = {"fast_math": True, "deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False}


def patch(K, SM, sha_kernel: str, sha_method: str, src_obj) -> list[str]:
    orig_kernel = K.convert_newton_contacts_to_mjwarp_kernel
    ns = dict(K.__dict__)
    fa = redefine(
        src_obj(orig_kernel),
        sha_kernel,
        _KERNEL_A,
        "det_convert_pass_a",
        ns,
        "kernels.convert_newton_contacts_to_mjwarp_kernel",
        future_annotations=True,
    )
    fb = redefine(
        src_obj(orig_kernel),
        sha_kernel,
        _KERNEL_B,
        "det_convert_pass_b",
        ns,
        "kernels.convert_newton_contacts_to_mjwarp_kernel",
        future_annotations=True,
    )
    ka = wp.kernel(fa, module="unique", module_options=dict(_OPTS))
    kb = wp.kernel(fb, module="unique", module_options=dict(_OPTS))
    names = [a.label for a in orig_kernel.adj.args]
    i_nacon = names.index("nacon_out")
    RTR = wp.DeterministicMode.RUN_TO_RUN

    def _newton_det_convert_launch(solver, dim, inputs, device, block_dim):
        if solver._deterministic != RTR:
            return wp.launch(orig_kernel, dim=dim, inputs=inputs, device=device, block_dim=block_dim)
        n = int(dim[0])
        key = (str(device), n)
        buf = _scratch.get(key)
        if buf is None:
            if wp.get_device(device).is_capturing:
                raise RuntimeError("newton_det: run one eager solver step before CUDA graph capture (contact scratch)")
            buf = _scratch[key] = (
                wp.zeros(n, dtype=wp.int32, device=device),
                wp.zeros(n, dtype=wp.int32, device=device),
            )
        flag, slot = buf
        wp.launch(ka, dim=dim, inputs=list(inputs) + [flag], device=device, block_dim=block_dim)
        wp.utils.array_scan(flag, slot, inclusive=False)
        wp.launch(kb, dim=dim, inputs=list(inputs) + [slot], device=device, block_dim=block_dim)
        wp.launch(det_convert_count, dim=1, inputs=[n, flag, slot, inputs[i_nacon]], device=device)

    method_ns = dict(SM.__dict__)
    method_ns["_newton_det_convert_launch"] = _newton_det_convert_launch
    new_method = redefine(
        src_obj(SM.SolverMuJoCo._convert_contacts_to_mjwarp),
        sha_method,
        _METHOD,
        "_convert_contacts_to_mjwarp",
        method_ns,
        "solver_mujoco.SolverMuJoCo._convert_contacts_to_mjwarp",
        future_annotations=True,
    )
    SM.SolverMuJoCo._convert_contacts_to_mjwarp = new_method
    return ["kernels.convert_newton_contacts_to_mjwarp_kernel: slots by prefix sum (two passes)"]
