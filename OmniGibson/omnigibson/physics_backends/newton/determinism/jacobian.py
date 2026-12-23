"""Use one writer per pyramidal contact row to sum J times velocity in DOF order."""

from ._source import redefine

_ONE_WRITER = [
    ("if lane >= rownnz:", "if lane != 0 or rownnz == 0:"),
    ("range(lane, rownnz, _CONTACT_JAC_LANES)", "range(rownnz)"),
    ("nnz + _CONTACT_JAC_LANES < rownnz", "nnz + 1 < rownnz"),
    ("_dof_chain_advance(dof_parentid, da1, da2, _CONTACT_JAC_LANES)", "_dof_chain_advance(dof_parentid, da1, da2, 1)"),
    (
        "wp.atomic_add(efc_Jqvel_out, worldid, efcid, Jqvel[dimid])",
        "efc_Jqvel_out[worldid, efcid] = efc_Jqvel_out[worldid, efcid] + Jqvel[dimid]",
    ),
]


def contact_jacobian(constraint, types):
    orig = constraint._efc_contact_jac_sparse
    ordered = redefine(orig, _ONE_WRITER, name="_ordered_contact_jacobian")

    def _efc_contact_jac_sparse(cone_type, nmaxdim, max_records=0, deterministic=False):
        if deterministic and cone_type == types.ConeType.PYRAMIDAL:
            return ordered(cone_type, nmaxdim, 0, False)
        return orig(cone_type, nmaxdim, max_records, deterministic)

    return _efc_contact_jac_sparse
