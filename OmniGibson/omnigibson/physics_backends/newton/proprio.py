"""Replay two scalar relative transforms for deterministic proprioception.

The scalar torch.compile specialization rounds differently from the batched one. Keep its two
independent calls in the graph, including all three validity checks, and read one flag per request.
"""

import torch as th

from omnigibson.utils import transform_utils as T


@th.compile
def _transform(pos1, quat1, pos0, quat0):
    mat0 = T.pose2mat((pos0, quat0))
    mat1 = T.pose2mat((pos1, quat1))
    _, _, quat, trans, valid = T._decompose_mat((T.pose_inv(mat0) @ mat1).unsqueeze(0), True)
    return trans.squeeze(0), quat.squeeze(0), valid


def _compute(poses):
    rows = [_transform(*row) for row in zip(*poses)]
    pos, quat, valid = (th.stack(field) for field in zip(*rows))
    return pos, quat, valid.all()


def scalar(poses):
    """Reference path, also reports the original exception for an invalid pose."""
    return tuple(th.stack(field) for field in zip(*(T.relative_pose_transform(*row) for row in zip(*poses))))


class PoseGraph:
    def __init__(self, poses):
        # Own all input storage. Neither the model's current state buffer nor the robot identities
        # are baked into this graph. The caller keys the graph by device, stream, and math mode.
        self.inputs = [x.clone() for x in poses]
        caller = th.cuda.current_stream()
        stream = th.cuda.Stream()
        stream.wait_stream(caller)
        try:
            with th.cuda.stream(stream):
                for _ in range(3):
                    _compute(self.inputs)
                self.graph = th.cuda.CUDAGraph()
                with th.cuda.graph(self.graph, stream=stream):
                    self.outputs = _compute(self.inputs)
        finally:
            caller.wait_stream(stream)

    def replay(self, poses):
        for dst, src in zip(self.inputs, poses):
            dst.copy_(src)
        self.graph.replay()
        pos, quat, valid = self.outputs
        if not valid.item():
            return scalar(poses)
        # Return fresh tensors. Old observations must remain stable after the next replay.
        return pos.clone(), quat.clone()
