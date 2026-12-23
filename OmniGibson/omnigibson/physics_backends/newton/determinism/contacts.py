"""Assign MuJoCo Warp contact slots in Newton thread order.

First mark eligible contacts, scan the flags, then run the same conversion
with preassigned slots. The fast path reuses the existing slot map.
"""

import warp as wp

from ._source import redefine

_KERNEL = [
    ('@wp.kernel(module="unique", module_options={"fast_math": True})\n', ""),
    ("    compact_stale: bool,\n", "    compact_stale: bool,\n    slots: wp.array[wp.int32],\n"),
]
_ALLOCATE = "cid = wp.atomic_add(nacon_out, 0, 1)"
_MARK = [
    *_KERNEL,
    ("    tid = wp.tid()", "    tid = wp.tid()\n    slots[tid] = 0"),
    # Only the write pass should warn about capacity or update existing slots.
    ("if tid == 0 and not compact_stale and count > naconmax:", "if wp.static(False):"),
    (_ALLOCATE, "slots[tid] = 1\n        cid = naconmax"),
    ("cid = tid_to_cid[tid]", "cid = -1"),
]
_WRITE = [*_KERNEL, (_ALLOCATE, "cid = slots[tid]")]
_METHOD = [
    ("wp.launch(\n        convert_newton_contacts_to_mjwarp_kernel,", "_launch_contacts(self,"),
]


@wp.kernel(module="unique", enable_backward=False)
def det_convert_count(
    n: int, flag: wp.array(dtype=wp.int32), slot: wp.array(dtype=wp.int32), nacon_out: wp.array(dtype=int)
):
    # flags are all 0 on the fast path, so the counter is left as it is there
    if n > 0:
        nacon_out[0] = nacon_out[0] + slot[n - 1] + flag[n - 1]


_OPTIONS = {"fast_math": True, "deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False}


def convert_contacts(kernels, solver_type):
    original = kernels.convert_newton_contacts_to_mjwarp_kernel
    mark = wp.kernel(
        redefine(original, _MARK, name="det_convert_pass_a"), module="unique", module_options=dict(_OPTIONS)
    )
    write = wp.kernel(
        redefine(original, _WRITE, name="det_convert_pass_b"), module="unique", module_options=dict(_OPTIONS)
    )
    count_index = [arg.label for arg in original.adj.args].index("nacon_out")

    def launch(solver, dim, inputs, device, block_dim):
        if solver._deterministic != wp.DeterministicMode.RUN_TO_RUN:
            return wp.launch(original, dim=dim, inputs=inputs, device=device, block_dim=block_dim)

        n = int(dim[0])
        buffers = getattr(solver, "_og_contact_slots", None)
        if buffers is None or buffers[0].size != n:
            if wp.get_device(device).is_capturing:
                raise RuntimeError("Run an eager solver step before capturing contact conversion.")
            buffers = (wp.empty(n, dtype=wp.int32, device=device), wp.empty(n, dtype=wp.int32, device=device))
            solver._og_contact_slots = buffers
        flags, slots = buffers
        wp.launch(mark, dim=dim, inputs=[*inputs, flags], device=device, block_dim=block_dim)
        wp.utils.array_scan(flags, slots, inclusive=False)
        wp.launch(write, dim=dim, inputs=[*inputs, slots], device=device, block_dim=block_dim)
        wp.launch(det_convert_count, dim=1, inputs=[n, flags, slots, inputs[count_index]], device=device)

    return redefine(solver_type._convert_contacts_to_mjwarp, _METHOD, _launch_contacts=launch)
