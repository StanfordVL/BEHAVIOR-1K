"""Skip atomic recording when each actuator sum has at most two terms.

Joint transmissions affect disjoint DOF ranges across joints. Counting actuators
per joint therefore bounds both force entries and velocity derivative pairs.
Adding at most two finite terms to zero is independent of their order.
"""

from collections import Counter
from contextvars import ContextVar
from functools import wraps

import warp as wp


def _at_most_two_terms(model, types):
    known = getattr(model, "_og_two_term_actuators", None)
    if known is not None:
        return known
    if wp.get_device().is_capturing:
        return False

    joint_types = (types.TrnType.JOINT, types.TrnType.JOINTINPARENT)
    eligible = not model.nactuator or (
        all(kind in joint_types for kind in model.actuator_trntype.numpy())
        and max(Counter(model.actuator_trnid.numpy()[:, 0]).values(), default=0) <= 2
    )
    model._og_two_term_actuators = eligible
    return eligible


def replacements(forward, derivative, types):
    skip_recording = ContextVar("skip_actuator_recording", default=False)
    force = forward._qfrc_actuator
    derivative_force = derivative._qderiv_actuator_passive_actuation_sparse

    def _qfrc_actuator(nv, deterministic=False):
        if deterministic and skip_recording.get():
            return force(0, False)
        return force(nv, deterministic)

    def _qderiv_actuator_passive_actuation_sparse(nM, deterministic=False):
        if deterministic and skip_recording.get():
            return derivative_force(0, False)
        return derivative_force(nM, deterministic)

    def with_model(original):
        @wraps(original)
        def call(m, d, *args, **kwargs):
            enabled = bool(m.opt.deterministic & types.DeterminismType.ATOMICS)
            token = skip_recording.set(enabled and _at_most_two_terms(m, types))
            try:
                return original(m, d, *args, **kwargs)
            finally:
                skip_recording.reset(token)

        return call

    return [
        (forward, _qfrc_actuator),
        (derivative, _qderiv_actuator_passive_actuation_sparse),
        (forward, with_model(forward.fwd_actuation)),
        (derivative, with_model(derivative.deriv_smooth_vel)),
    ]
