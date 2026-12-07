"""Constraint state update without recording the order of the changed-row list.

MJW 4.1 `solver._update_constraint_efc(track_changes, cone_rows, is_discrete, deterministic)` writes each row's force
and state (one writer per row), counts state changes per world (integer atomics: order-free) and appends the rows that
entered or left QUADRATIC to ctx.quad_changed_ids through an atomic slot counter. With DeterminismType.ATOMICS the slot
counter is recorded so the list comes out in a fixed order (~0.35 ms per step in a 36-box pile).

The list order matters only to the readers of the list: MJW's dense incremental H update (sums over the list in order)
and its sparse one, which newton_det replaces by an order-free exact sum (hmat.py); the Cholesky tile marking reads only the
counts and the states. So, for sparse J with newton_det's H active, `_update_efc_force` builds the kernel without
records; every value it produces except the list order is the same, and the list as a set is the same.
"""

_state = {"unordered": False}


def patch(S, types, hmat_active) -> list[str]:
    orig_factory = S._update_constraint_efc
    orig_force = S._update_efc_force

    def _update_constraint_efc(track_changes, cone_rows=False, is_discrete=False, deterministic=False):
        if deterministic and _state["unordered"]:
            return orig_factory(track_changes, cone_rows, is_discrete, False)
        return orig_factory(track_changes, cone_rows, is_discrete, deterministic)

    def _update_efc_force(m, d, ctx, track_changes=False):
        sparse = m.is_sparse or S._sparse_compact(ctx)
        _state["unordered"] = bool(sparse and hmat_active(m))
        try:
            return orig_force(m, d, ctx, track_changes)
        finally:
            _state["unordered"] = False

    S._update_constraint_efc = _update_constraint_efc
    S._update_efc_force = _update_efc_force
    return ["solver._update_efc_force: changed-row list without recorded order (sparse, newton_det H)"]
