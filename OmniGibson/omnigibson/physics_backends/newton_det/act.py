"""Actuator force and its velocity derivative: no records when the model proves at most two terms per target.

MJW 4.1 scatters per actuator, with float atomics, into zeroed outputs:
  * forward.fwd_actuation: `_qfrc_actuator` adds moment[a, k] * force[a] into qfrc_actuator[dof];
  * derivative.deriv_smooth_vel: `_qderiv_actuator_passive_actuation_sparse` adds moment_i * moment_j * vel[a] into
    qDeriv[M element (dof_i, dof_j)] (then `_qderiv_actuator_passive` has one writer per element).
With DeterminismType.ATOMICS both are recorded (~0.16 ms per physics step in OmniGibson's R1Pro scene).

A float atomic sum of at most two terms onto +0 is the same in any order: +0 + a = a exactly, and a + b = b + a
(IEEE addition is commutative). If every actuator has a JOINT / JOINTINPARENT transmission, its moment row's columns
are its joint's dofs (static), so the number of terms per dof and per (dof_i, dof_j) element is known from the model.
When the maximum is <= 2 (checked once per model on the host, outside graph capture, and cached), the two factories
return MJW's own kernel without records; otherwise, or before the check could run, MJW's recorded kernel is kept.
"""

import collections

_ok_cache: dict = {}
_state = {"ok": False}


def _two_terms_at_most(m, types) -> bool:
    key = id(m)
    if key in _ok_cache:
        return _ok_cache[key]
    import warp as wp

    if wp.get_device().is_capturing:
        return False  # unknown yet: keep the recorded kernels
    ok = True
    if m.nactuator > 0:
        trntype = m.actuator_trntype.numpy()
        joint = {int(types.TrnType.JOINT), int(types.TrnType.JOINTINPARENT)}
        if not all(int(t) in joint for t in trntype):
            ok = False
        else:
            trnid = m.actuator_trnid.numpy()[:, 0]
            jnt_dofadr, jnt_type = m.jnt_dofadr.numpy(), m.jnt_type.numpy()
            ndof = {
                int(types.JointType.FREE): 6,
                int(types.JointType.BALL): 3,
                int(types.JointType.SLIDE): 1,
                int(types.JointType.HINGE): 1,
            }
            per_dof, per_pair = collections.Counter(), collections.Counter()
            for j in trnid:
                dofs = range(int(jnt_dofadr[j]), int(jnt_dofadr[j]) + ndof[int(jnt_type[j])])
                for a in dofs:
                    per_dof[a] += 1
                    for b in dofs:
                        if b <= a:
                            per_pair[(a, b)] += 1
            ok = max(per_dof.values()) <= 2 and max(per_pair.values()) <= 2
    _ok_cache[key] = ok
    return ok


def patch(FWD, DER, types) -> list[str]:
    orig_qfrc, orig_qderiv = FWD._qfrc_actuator, DER._qderiv_actuator_passive_actuation_sparse
    orig_fwd, orig_deriv = FWD.fwd_actuation, DER.deriv_smooth_vel

    def _qfrc_actuator(nv, deterministic=False):
        if deterministic and _state["ok"]:
            return orig_qfrc(0, False)
        return orig_qfrc(nv, deterministic)

    def _qderiv_actuator_passive_actuation_sparse(nM, deterministic=False):
        if deterministic and _state["ok"]:
            return orig_qderiv(0, False)
        return orig_qderiv(nM, deterministic)

    def _scoped(orig):
        def f(m, d, *a, **k):
            _state["ok"] = bool(m.opt.deterministic & types.DeterminismType.ATOMICS) and _two_terms_at_most(m, types)
            try:
                return orig(m, d, *a, **k)
            finally:
                _state["ok"] = False

        return f

    FWD._qfrc_actuator = _qfrc_actuator
    DER._qderiv_actuator_passive_actuation_sparse = _qderiv_actuator_passive_actuation_sparse
    FWD.fwd_actuation = _scoped(orig_fwd)
    DER.deriv_smooth_vel = _scoped(orig_deriv)
    return ["forward._qfrc_actuator / derivative._qderiv_actuator_passive_actuation_sparse: <= 2 terms, no records"]
