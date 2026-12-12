"""Contact Jacobian (sparse J, pyramidal): efc.Jqvel summed by one thread per contact, in dof order.

MJW 4.1 `constraint._efc_contact_jac_sparse` gives each contact 8 lanes; lane k writes nonzeros k, k + 8, ... of every
row of the contact (J and its column index: one writer each) and accumulates a per-lane partial of J * qvel per row,
added into efc.Jqvel with one float atomic per (lane, row), i.e. in a run-dependent order. DeterminismType.ATOMICS
records these atomics (~0.27 ms per step in a 36-box pile).

Replacement (ATOMICS set, pyramidal cones): the same kernel recompiled from MJW's source with four checked edits, so
lane 0 of each contact walks all nonzeros in order (the merged dof chain advanced one nonzero at a time:
_dof_chain_advance(n) is n single steps, so the dofs visited are the same) and adds its full row sums to the zeroed
Jqvel rows: one writer, a fixed order. J and the column indices are computed by the same expressions.
"""

from ._srcpatch import redefine

_SUBS = [
    (
        """  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    module_options["deterministic_max_records"] = max_records
""",
        "",
    ),
    (
        """      if lane >= rownnz:
        continue
""",
        """      if lane != 0 or rownnz == 0:
        continue
""",
    ),
    (
        """      for nnz in range(lane, rownnz, _CONTACT_JAC_LANES):
""",
        """      for nnz in range(rownnz):
""",
    ),
    (
        """        if nnz + _CONTACT_JAC_LANES < rownnz:
          da1, da2 = _dof_chain_advance(dof_parentid, da1, da2, _CONTACT_JAC_LANES)
""",
        """        if nnz + 1 < rownnz:
          da1, da2 = _dof_chain_advance(dof_parentid, da1, da2, 1)
""",
    ),
    (
        """          wp.atomic_add(efc_Jqvel_out, worldid, efcid, Jqvel[dimid])
""",
        """          efc_Jqvel_out[worldid, efcid] = efc_Jqvel_out[worldid, efcid] + Jqvel[dimid]
""",
    ),
    ("def _efc_contact_jac_sparse(", "def _newton_det_efc_contact_jac_sparse("),
]


def patch(C, types, sha, src_obj) -> list[str]:
    orig = C._efc_contact_jac_sparse
    ours = redefine(
        src_obj(orig),
        sha,
        _SUBS,
        "_newton_det_efc_contact_jac_sparse",
        C.__dict__,
        "constraint._efc_contact_jac_sparse",
    )
    PYR = types.ConeType.PYRAMIDAL

    def _efc_contact_jac_sparse(cone_type, nmaxdim, max_records=0, deterministic=False):
        if deterministic and cone_type == PYR:
            return ours(cone_type, nmaxdim, 0, False)
        return orig(cone_type, nmaxdim, max_records, deterministic)

    C._efc_contact_jac_sparse = _efc_contact_jac_sparse
    return ["constraint._efc_contact_jac_sparse: one writer per Jqvel row"]
