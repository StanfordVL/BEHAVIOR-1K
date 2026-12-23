"""Replay two scalar relative transforms for deterministic proprioception.

The scalar torch.compile specialization rounds differently from the batched one. Keep its two
independent calls in the graph, including all three validity checks, and read one flag per request.
"""

import torch as th

from omnigibson.macros import gm
from omnigibson.utils import transform_utils as T
from omnigibson.utils.ui_utils import create_module_logger

log = create_module_logger(module_name=__name__)

# Each cached graph retains its input and output buffers for the lifetime of the backend.
_MAX_POSE_GRAPHS = 4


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


def relative_poses(poses, graphs):
    """Reuse graphs only for the same CUDA stream, math settings and inference mode."""
    device = poses[0].device
    with th.cuda.device(device):
        if th.cuda.is_current_stream_capturing():
            return None
        if not gm.USE_NEWTON_STEP_GRAPH or th.is_autocast_enabled("cuda"):
            return scalar(poses)
        key = (
            device,
            th.cuda.current_stream().cuda_stream,
            th.get_float32_matmul_precision(),
            th.are_deterministic_algorithms_enabled(),
            th.is_inference_mode_enabled(),
        )
        if key not in graphs:
            if len(graphs) >= _MAX_POSE_GRAPHS:
                return scalar(poses)
            try:
                graph = PoseGraph(poses)
            except RuntimeError as e:
                log.warning(f"Newton end effector capture failed ({e}). Using scalar transforms.")
                graph = None
            graphs[key] = graph
        graph = graphs[key]
        return graph.replay(poses) if graph is not None else scalar(poses)
