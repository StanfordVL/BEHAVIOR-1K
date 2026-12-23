"""Pose observations across Newton graph replays."""

import pytest
import torch as th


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
