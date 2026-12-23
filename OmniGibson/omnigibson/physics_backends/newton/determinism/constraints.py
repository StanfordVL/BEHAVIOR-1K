"""Only the sparse fixed-point Hessian can consume changed rows in any order."""

from contextvars import ContextVar

from .hessian import uses_fixed_point


def replacements(solver, types):
    unordered = ContextVar("unordered_constraint_rows", default=False)
    factory = solver._update_constraint_efc
    update_force = solver._update_efc_force

    def _update_constraint_efc(track_changes, cone_rows=False, is_discrete=False, deterministic=False):
        return factory(track_changes, cone_rows, is_discrete, deterministic and not unordered.get())

    def _update_efc_force(m, d, ctx, track_changes=False):
        sparse = m.is_sparse or solver._sparse_compact(ctx)
        token = unordered.set(sparse and uses_fixed_point(m, types))
        try:
            return update_force(m, d, ctx, track_changes)
        finally:
            unordered.reset(token)

    return [(solver, _update_constraint_efc), (solver, _update_efc_force)]
