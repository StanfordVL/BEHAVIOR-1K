"""Per-step articulation snapshots and partial controller writes shared by physics backends."""

from collections import defaultdict

import numpy as np
import torch as th


class ControlReadCache:
    """Keep private CUDA snapshots until the first NumPy read, then copy once per dtype."""

    def __init__(self):
        self._values = {}
        self._pending: dict[str, th.Tensor] = {}

    def defer(self, key: str, tensor: th.Tensor):
        self._values.pop(key, None)
        self._pending[key] = tensor.clone()

    def pending(self, key: str) -> th.Tensor | None:
        """Borrow an unread snapshot without triggering a host copy."""
        return self._pending.get(key)

    def take_history(self, keys: tuple[str, ...], copy):
        """Move unread snapshots and copy exposed arrays before discarding this step's cache."""
        if not all(key in self for key in keys):
            return None
        history = ControlReadCache()
        for key in keys:
            if key in self._pending:
                history._pending[key] = self._pending.pop(key)
            else:
                history[key] = copy(self[key])
        return history

    def _materialize(self):
        by_dtype = defaultdict(list)
        for key, tensor in self._pending.items():
            by_dtype[tensor.dtype].append((key, tensor))
        for items in by_dtype.values():
            flat = th.cat([tensor.reshape(-1) for _, tensor in items]).cpu().numpy()
            offset = 0
            for key, tensor in items:
                end = offset + tensor.numel()
                self._values[key] = flat[offset:end].reshape(tensor.shape)
                offset = end
        self._pending.clear()

    def __contains__(self, key):
        return key in self._pending or key in self._values

    def __getitem__(self, key):
        if key in self._pending:
            self._materialize()
        return self._values[key]

    def __setitem__(self, key, value):
        self._pending.pop(key, None)
        self._values[key] = value


class ControlUpload:
    """One immutable device copy of the last float32 commands and mask on this view and channel."""

    def __init__(self):
        self._signature = None

    @staticmethod
    def _upload(packet, device):
        # PyTorch's pinned allocator tracks the async transfer before recycling this storage.
        pinned = th.empty(len(packet), dtype=th.uint8, pin_memory=True)
        pinned.numpy()[:] = packet
        return pinned.to(device, non_blocking=True)

    def merge(self, packet, current):
        # The CPU comparison includes every bit (including signed zero and NaN payloads).
        # Restrict reuse to the same stream. No cross-stream wait or device read is needed.
        signature = (current.shape, current.device, th.cuda.current_stream(current.device), packet.tobytes())
        if signature != self._signature:
            data = self._upload(packet, current.device)
            size = current.nbytes
            self._values = data[:size].view(th.float32).view(current.shape)
            self._written = data[size:].view(th.bool).view(current.shape)
            self._signature = signature
        # Always use this substep's fresh snapshot for untouched joints.
        return th.where(self._written, self._values, current)


class TargetWrites:
    """Merge partial host writes with the device snapshot taken before this step's first write."""

    def __init__(self, current: th.Tensor, upload: ControlUpload | None = None):
        self.current = current.clone()
        self._upload = upload if current.dtype == th.float32 and not current.requires_grad else None
        self._writes = None
        self._pinned = None
        self._packet = None

    def _new_buffers(self):
        shape = self.current.shape
        if self._upload is not None:
            # One transfer contains the float32 values followed by one mask byte per joint.
            size = self.current.nbytes
            self._packet = np.zeros(size + self.current.numel(), dtype=np.uint8)
            values = self._packet[:size].view(np.float32).reshape(shape)
            written = self._packet[size:].view(np.bool_).reshape(shape)
            return values, written

        # Other dtypes and tensors that require gradients use separate pinned buffers.
        values = th.zeros(shape, dtype=self.current.dtype, pin_memory=True)
        written = th.zeros(shape, dtype=th.bool, pin_memory=True)
        self._pinned = values, written
        return values.numpy(), written.numpy()

    def __setitem__(self, index, value):
        if self._writes is None:
            self._writes = self._new_buffers()
        values, written = self._writes
        values[index] = value
        written[index] = True

    def merged(self) -> th.Tensor:
        if self._pinned is not None:
            values, written = self._pinned
            device = self.current.device
            self.current = th.where(
                written.to(device, non_blocking=True), values.to(device, non_blocking=True), self.current
            )
        elif self._packet is not None and self._upload is not None:
            self.current = self._upload.merge(self._packet, self.current)
        self._writes = self._pinned = self._packet = None
        return self.current
