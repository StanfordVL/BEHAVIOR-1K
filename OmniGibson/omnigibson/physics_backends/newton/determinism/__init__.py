"""Deterministic reductions for Newton's rigid-body solver.

Newton owns contact ordering and enables Warp's run-to-run mode. The replacements
below avoid recording atomics where a fixed reduction order or integer sum suffices.
Install them once, before constructing the first deterministic solver.
"""

from functools import cache

from .._compat import matches_installation


@cache
def apply() -> None:
    """Validate the installed libraries and prepare all replacements before changing any binding."""
    import mujoco_warp
    import newton
    import warp as wp

    for package, version in ((wp, "1.20.0"), (newton, "1.9.0"), (mujoco_warp, "4.1.0")):
        if package.__version__ != version:
            raise RuntimeError(
                f"Deterministic Newton requires {package.__name__} {version}, found {package.__version__}"
            )

    from mujoco_warp._src import constraint, derivative, forward, solver, sort, support, types
    from newton._src.solvers.mujoco import kernels, solver_mujoco

    if not matches_installation(newton, kernels, solver_mujoco) or not matches_installation(
        mujoco_warp, constraint, derivative, forward, solver, sort, support, types
    ):
        raise RuntimeError("Deterministic Newton requires unmodified Newton and MuJoCo Warp wheels.")
    if types.ConstraintState.QUADRATIC.value != 1:
        raise RuntimeError("Unexpected MuJoCo Warp constraint state layout.")

    from . import (
        actuators,
        constraint_forces,
        constraints,
        contacts,
        external_forces,
        gradient,
        hessian,
        jacobian,
        ordering,
    )

    replacements = [
        (solver, constraint_forces.update_qfrc_constraint_blocks(solver, types)),
        (solver, gradient.update_gradient_grad(solver._update_gradient_grad)),
        *hessian.replacements(solver, types),
        *constraints.replacements(solver, types),
        *actuators.replacements(forward, derivative, types),
        (support, external_forces.apply_ft(support, types)),
        (constraint, jacobian.contact_jacobian(constraint, types)),
        (sort, ordering.permutation(sort)),
        (solver_mujoco.SolverMuJoCo, contacts.convert_contacts(kernels, solver_mujoco.SolverMuJoCo)),
    ]
    for owner, replacement in replacements:
        setattr(owner, replacement.__name__, replacement)
