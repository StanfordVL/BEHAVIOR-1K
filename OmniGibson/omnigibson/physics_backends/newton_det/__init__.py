"""newton_det: cheap run-to-run determinism for Newton 1.9 SolverMuJoCo (MuJoCo Warp 4.1).

Newton 1.9 / MJW 4.1 ship their own run-to-run determinism: SolverMuJoCo(deterministic=wp.DeterministicMode.RUN_TO_RUN)
sets MJW's DeterminismType.ALL (contact sort, canonical constraint rows, and every float atomic made deterministic by
Warp's RUN_TO_RUN records), and CollisionPipeline(deterministic=True) sorts Newton's contacts. It covers every path but
costs ~2.7x per step, almost all in the recorded float atomics of a few hot solver kernels.

newton_det keeps the native mode (so every path stays covered) and replaces only those hot reductions with exact
fixed-point sums (sa.py), which are order-independent without records or sorting. Each replacement only acts when the
model's ATOMICS flag is set; otherwise MJW's own code runs. MJW's canonical sorts, which only run in its
deterministic modes, are replaced by a parallel counting rank on a window sized to the counts (sortfast.py); a stable
sort under a total order is unique, so the permutation is MJW's.

Usage (before the solver is created; OmniGibson does this when gm.NEWTON_DETERMINISTIC is set):
    from omnigibson.physics_backends import newton_det; newton_det.apply()
    solver = SolverMuJoCo(model, ..., deterministic=wp.DeterministicMode.RUN_TO_RUN)
    pipe = CollisionPipeline(model, ..., deterministic=True)

Pins: warp 1.20.0, newton 1.9.0rc1, mujoco_warp 4.1.0, and a sha256 of every upstream function replaced or relied on;
any mismatch -> apply() raises and patches nothing.
"""

from __future__ import annotations

PINNED = {"warp": "1.20.0", "newton": "1.9.0rc1", "mujoco_warp": "4.1.0"}

# solver.<name>: functions replaced, or whose behavior a replacement mirrors / relies on
_SHAS = {
    "solver._update_qfrc_constraint_blocks": "f22051affa2d3cd03c3d44fab6ee7a3c2674d206f393f3b2738b2f05fa9fb8bf",
    "solver._scatter_qfrc_blocks": "be6d5e721cb6db52ef465875a04c9d566b3a0bdd25138cdd9135ca52aa6b0810",
    "solver._update_constraint_init_qfrc_constraint_blocks": "53d277f51112b32b4da9b2476fed140b58935db4af105342b63e3e7476b81acd",
    "solver._update_qfrc_constraint": "8e3ba470abd0dc692025a3d7da249b4e4ad88bf2940c6a56e05dd4f9a781370d",
    "solver._init_qfrc_constraint_sparse": "99f2fe1123d13cb7c2007150d028d0ba48ecdd1f33c8714a4fe8e260ad09dd59",
    "solver._update_gradient_grad": "ddc637ad5ebba5c535c4462a59d2e1b10b8bb5ab3bbe001ee9fa4bd560df3d70",
    "solver._update_gradient_zero_grad_dot": "644b6f6f644e5d79e8e0659947aba87b44ae1874f1a4266d41dab9a3f2540b4f",
    "solver._update_gradient": "75192acb376953982369554164f6654015563df524727d6b1f467ee6c33c705e",
    "solver._JTDACJ_sparse": "79bfdcb3d745c3928dd5f3efbd87be7081f1648025cc05fe1b14ef91969092b1",
    "solver._update_gradient_h_incremental_sparse": "2b8dac804a19f2a273c7a717306061a357a1010ab7b0b9bdd38da672ba6170cb",
    "solver._cholesky_factorize_solve": "2030d5598e041ebabd815d22fd4f454aa3318670e72310e560d86130cf248959",
    "solver._update_h_incremental": "7bda9550a0774fb78a3613e73a465aa030ae4ae22f42679e4beba8276923b967",
    "solver._update_gradient_init_h_sparse": "f3efed555b545613a01ebd3ef6693eb48ae5af9e59a4309bcce77300ed173329",
    "solver._update_constraint_efc": "cb6de4930de192164d810f769aae0b42dfdae71593b5346daf3581c5a75c4999",
    "solver._update_efc_force": "46a7d3a24726b00ee65e3f3da0faa8eeece434f2bdd095f761d2ffaf357b3efe",
    "constraint._efc_contact_jac_sparse": "684f81ac5365d220a9b835d4bc4accc8ee6266e143b9bb4f9a968086167453b2",
    "constraint._dof_chain_advance": "f51ba982bed1d77a428317cfe4fe4237512c2af815d2fefa5c7c8c15dd99c25e",
    "constraint._efc_contact_init": "b5271eedecf02157abce5f817309c329ed08a3b1b131281e843b4dc2e309ae43",
    "constraint.make_constraint": "9107f988ec3470961ff4974b38b43a1cff8f1a03d8abe35511e655ab99239b36",
    "support.apply_ft": "e001fa29415a16ae53b67425c277bc01171e0b8737ea86ebdfca04a20f181ccf",
    "support._apply_ft_scatter": "6be852e36dfef531c08528d27e79aa5d451d4d5cd5b17f8ce1e7decdc12ad78b",
    "support.xfrc_accumulate": "312f827931f929057f1a50a04795d70e7b7f3272f71600c033d358ac7779ebd6",
    "forward._qfrc_actuator": "3be540e876f2e604c970c295a5f53d5653c33c514965f15c2bcc516113a1ef9f",
    "forward.fwd_actuation": "af1901b9d2be7a2971656da8b0dc224fd1c9448386f0a8ec6b6c8b2c08b1e6fa",
    "derivative._qderiv_actuator_passive_actuation_sparse": "aaecb986f773fcc07ecbe01d932531ac34aa2597f39ce3cbd469d9c28fccefbf",
    "derivative._qderiv_actuator_passive": "f25d7f7e4f26e7a39a559e5de71272f2f8cf4c2ebdf4fffb63815527db937e22",
    "derivative.deriv_smooth_vel": "cead7e1cf56dfc3d0e50b20740f1bdaf8335ba063c10ac6128628cb02adb08b1",
    "sort.permutation": "ac9d3221cb997ae22e98dc05c240ae2d0f8169ed30a6136e6732c54fc49ed674",
    "sort._rank": "5d2eff08461f1a52426c0f6efa72e0655f2ba5c54abe08c5ea202ae4a30fb1d9",
    "sort._merge": "61c6a94501f87556093f791fcb0236f925dcd648b1eb2b04d7601a28eab4eb55",
    "sort._rank_width": "34e759899435a8261ff499a168a4575a1edbf2d95a45831da2d91cf6915a6fa2",
    "sort.constraints": "2a7f0952f425d7137d6cd25fd444f6ad070b77abf1eb4804efd6db19948a66f9",
    "sort._contact_less": "91449ea71b8ff04ae038ec26200fe0f0fe555073f8be2b76003e3c8a9424db58",
    "sort._constraint_less": "4ee8a705cc20fff2aac1f7fad761135e80bd3e7993c8f28dc0c6f2f712c4f9a3",
    "sort._block_less": "3177c924cd44c65c5a3304a15693c3895c96df33925397fc6ea5e01d64b6cb43",
    "sort.contact_permutation": "e2717a1076d2b43e05651512148700f4773d0d916892000f7a4c540848855779",
    "kernels.convert_newton_contacts_to_mjwarp_kernel": "3ed45bc51816cc84ef98261e2f022c313a242732829cda14ac1add00c763be9c",
    "kernels._sync_nacon_count": "7345de941d62af4de451cb33e7d269ef074fd30ccfb3b7cccd7a46669ca92f0a",
    "solver_mujoco.SolverMuJoCo._convert_contacts_to_mjwarp": "c0ffc2bddec62da133774381b027792190ec796640b2b3fe1184f08be10ef6c4",
    "solver._update_gradient_incremental": "2be4bd868233fadec9132d159835bf262609c78dfb9f407097a48493249057be",
}

_applied: list[str] | None = None


def versions() -> dict:
    import mujoco_warp
    import newton
    import warp

    return {"warp": warp.__version__, "newton": newton.__version__, "mujoco_warp": mujoco_warp.__version__}


def _src_obj(obj):
    obj = getattr(obj, "__wrapped__", obj)
    return getattr(obj, "func", obj)


def _resolve(name):
    from mujoco_warp._src import constraint as C
    from mujoco_warp._src import solver as S
    from mujoco_warp._src import derivative as DER
    from mujoco_warp._src import forward as FWD
    from mujoco_warp._src import support as SUP

    from mujoco_warp._src import sort as SORT
    from newton._src.solvers.mujoco import kernels as NK
    from newton._src.solvers.mujoco import solver_mujoco as SM

    mod, attr, *rest = name.split(".")
    obj = {
        "solver": S,
        "constraint": C,
        "support": SUP,
        "forward": FWD,
        "derivative": DER,
        "kernels": NK,
        "solver_mujoco": SM,
        "sort": SORT,
    }[mod].__dict__[attr]
    for a in rest:
        obj = obj.__dict__[a]
    return obj


def shas_now() -> dict:
    from ._srcpatch import sha256, source_of

    return {name: sha256(source_of(_src_obj(_resolve(name)))) for name in _SHAS}


def apply() -> list[str]:
    """Patch this process. Idempotent. Returns the list of patched items."""
    global _applied
    if _applied is not None:
        return _applied
    v = versions()
    if v != PINNED:
        raise RuntimeError(f"newton_det: pinned to {PINNED}, found {v}; refusing to patch")
    from ._srcpatch import check_source

    for name, sha in _SHAS.items():
        check_source(_src_obj(_resolve(name)), sha, name)

    from mujoco_warp._src import solver as S
    from mujoco_warp._src import types as T

    from mujoco_warp._src import constraint as C

    from mujoco_warp._src import support as SUP

    from mujoco_warp._src import derivative as DER
    from mujoco_warp._src import forward as FWD

    from . import act, efc, ft, grad, hmat, jac, qfrc

    if int(T.ConstraintState.QUADRATIC.value) != 1:
        raise RuntimeError("newton_det: ConstraintState.QUADRATIC changed")

    done = []
    S._update_qfrc_constraint_blocks = qfrc.update_qfrc_constraint_blocks(S, T, S._update_qfrc_constraint_blocks)
    done.append("solver._update_qfrc_constraint_blocks: exact J'f")
    # |grad|^2 is reduced in the wrapper of _cholesky_factorize_solve that hmat installs (see grad.py)
    S._update_gradient_grad = grad.update_gradient_grad(S._update_gradient_grad)
    done.append("solver._update_gradient_grad: |grad|^2 by a fixed-order block reduction")
    done += hmat.patch(S, T, pre_hook=grad.reduce_grad_dot)
    done += efc.patch(S, T, lambda m: hmat._ours(m, T))
    done += act.patch(FWD, DER, T)
    done += ft.patch(SUP, T)
    done += jac.patch(C, T, _SHAS["constraint._efc_contact_jac_sparse"], _src_obj)

    from mujoco_warp._src import sort as SORT

    from . import sortfast

    done += sortfast.patch(SORT)

    from newton._src.solvers.mujoco import kernels as NK
    from newton._src.solvers.mujoco import solver_mujoco as SM

    from . import conv

    done += conv.patch(
        NK,
        SM,
        _SHAS["kernels.convert_newton_contacts_to_mjwarp_kernel"],
        _SHAS["solver_mujoco.SolverMuJoCo._convert_contacts_to_mjwarp"],
        _src_obj,
    )
    _applied = done
    return done
