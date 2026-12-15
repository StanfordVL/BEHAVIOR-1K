"""Scalar end-effector pose replay preserves the reference calls and their failure checks."""

import pytest
import torch as th

from omnigibson.utils import transform_utils as T


def test_deferred_validation():
    valid = th.eye(4).unsqueeze(0)
    singular = valid.clone()
    singular[0, 1, 1] = 0.0
    perspective = valid.clone()
    perspective[0, 3, 0] = 1e-3
    assert T._decompose_mat(valid, True)[-1].item()
    for hmat in (singular, perspective):
        assert not T._decompose_mat(hmat, True)[-1].item()
    with pytest.raises(AssertionError, match="singular"):
        T._decompose_mat(singular, False)
    with pytest.raises(ValueError, match="perspective"):
        T._decompose_mat(perspective, False)


@pytest.mark.skipif(not th.cuda.is_available(), reason="requires CUDA")
def test_scalar_graph_matches_reference():
    from omnigibson.physics_backends import newton_proprio

    generator = th.Generator().manual_seed(431)

    def poses():
        def values(width):
            return th.randn(2, width, generator=generator).cuda()

        return values(3), th.nn.functional.normalize(values(4)), values(3), th.nn.functional.normalize(values(4))

    initial = poses()
    graph = newton_proprio.PoseGraph(initial)
    saved = graph.replay(initial)
    expected = newton_proprio.scalar(initial)
    for i in range(100):
        args = poses()
        if i == 0:
            args[1].copy_(args[3])
        elif i == 1:
            args[1][:] = th.tensor([[1, 0, 0, 0], [0, 0, 1, 0]])
            args[3][:] = th.tensor([0, 0, 0, 1])
        output = graph.replay(args)
        ref = newton_proprio.scalar(args)
        for actual, target in zip(output, ref):
            assert actual.cpu().numpy().tobytes() == target.cpu().numpy().tobytes(), i
    for actual, target in zip(saved, expected):
        assert actual.cpu().numpy().tobytes() == target.cpu().numpy().tobytes()

    invalid = poses()
    invalid[1][1].fill_(float("nan"))
    with pytest.raises(AssertionError):
        graph.replay(invalid)
