"""Invalidation and output ownership across Newton graph replays."""

from unittest.mock import Mock

import pytest
import torch as th

from omnigibson.physics_backends.newton_backend import NewtonBackend


def test_pending_property_edits_are_published_once_before_read():
    import newton

    backend = NewtonBackend()
    solver = backend._solver = Mock(spec=newton.solvers.SolverMuJoCo)
    backend._step_graphs["old"] = object()
    backend._notify_inertial_properties_changed()
    backend._notify_dof_properties_changed()
    backend._notify_dof_properties_changed()
    solver.notify_model_changed.assert_not_called()
    assert backend._get_mujoco_solver() is solver
    assert not backend._step_graphs
    backend._flush_model_notifications()
    solver.notify_model_changed.assert_called_once_with(
        newton.ModelFlags.JOINT_DOF_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
    )


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires CUDA")
def test_pose_graph_preserves_previous_observations_and_rejects_invalid_inputs():
    from omnigibson.physics_backends.newton import proprio

    rng = th.Generator(device="cuda").manual_seed(431)
    poses = [th.randn(2, width, device="cuda", generator=rng) for width in (3, 4, 3, 4)]
    for q in poses[1::2]:
        q.div_(q.norm(dim=1, keepdim=True))
    graph = proprio.PoseGraph(poses)
    first = graph.replay(poses)
    expected = proprio.scalar(poses)
    poses[0].add_(1)
    second = graph.replay(poses)
    for actual, reference in zip(first + second, expected + proprio.scalar(poses)):
        assert th.equal(actual.view(th.int32), reference.view(th.int32))
    poses[1][1].fill_(float("nan"))
    with pytest.raises(AssertionError):
        graph.replay(poses)
