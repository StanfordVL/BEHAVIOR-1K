"""Newton contact snapshots and the force layout shared with live views."""

from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING

import torch as th

if TYPE_CHECKING:
    from omnigibson.physics_backends.newton.contact_kernels import ContactViewGraph


@dataclass(eq=False, slots=True)
class ContactSnapshots:
    """One frame of contact reports and body poses with stable storage for CUDA graph replay."""

    generation: int
    body_q: th.Tensor
    count: th.Tensor
    shape0: th.Tensor
    shape1: th.Tensor
    force: th.Tensor
    counts_host: list[int] | None = None
    # A slot graph in the backend's step cache must never address a replacement allocation.
    slot_token: object = field(default_factory=object, init=False)
    view_graph: "ContactViewGraph | None" = None
    capture_failed: bool = False

    @classmethod
    def allocate(cls, generation: int, body_q: th.Tensor, n_slots: int, capacity: int):
        device = body_q.device
        return cls(
            generation=generation,
            body_q=th.empty((n_slots, *body_q.shape), dtype=body_q.dtype, device=device),
            count=th.zeros(n_slots, dtype=th.int32, device=device),
            shape0=th.empty((n_slots, capacity), dtype=th.int32, device=device),
            shape1=th.empty((n_slots, capacity), dtype=th.int32, device=device),
            force=th.empty((n_slots, capacity, 3), dtype=th.float32, device=device),
        )

    def segments(self, slots):
        """Return (output step, source slot, stored count) for nonempty reports in request order."""
        counts = self.counts_host
        if counts is None:
            return []
        # Newton can report more contacts than fit. Bound the force slices and step offsets together.
        capacity = self.capacity
        return [(i, slot, min(counts[slot], capacity)) for i, slot in enumerate(slots) if counts[slot] > 0]

    @property
    def n_slots(self) -> int:
        return self.count.shape[0]

    @property
    def capacity(self) -> int:
        return self.shape0.shape[1]


class ContactLayout:
    """Map a group of views to disjoint cells of one force buffer per physics step."""

    def __init__(self, views, kind):
        self.views = tuple(views)
        self.rows = th.stack([v._row_lookup for v in self.views])
        self.cols = th.stack([v._col_lookup for v in self.views]) if kind == "matrix" else None
        widths = [v.filter_count if self.cols is not None else 1 for v in self.views]
        sizes = [v.sensor_count * width for v, width in zip(self.views, widths)]
        starts = list(accumulate(sizes, initial=0))
        self.slices = [slice(start, end) for start, end in zip(starts, starts[1:])]
        self.size = starts[-1]
        self.widths = th.tensor(widths, dtype=th.long, device=self.rows.device).unsqueeze(1)
        self.offsets = th.tensor(starts[:-1], dtype=th.long, device=self.rows.device).unsqueeze(1)

    def matches(self, views):
        return len(self.views) == len(views) and all(a is b for a, b in zip(self.views, views))

    def _unpack(self, cells):
        """Keep the leading step dimension only for a batch of snapshots."""
        result = {}
        for view, region in zip(self.views, self.slices):
            values = cells[..., region, :]
            if self.cols is not None:
                values = values.view(*cells.shape[:-2], view.sensor_count, view.filter_count, 3)
            result[id(view)] = values
        return result

    def empty_snapshots(self, steps):
        return self._unpack(th.zeros((steps, self.size, 3), device=self.rows.device, dtype=th.float32))

    def sum_forces(self, body0, body1, force, *, steps: int | None = None, step_offsets: int | th.Tensor = 0):
        """Sum forward, then reverse pairs in contact order, just like a single view."""
        n_views, n_contacts = len(self.views), body0.shape[0]
        size = self.size if steps is None else self.size * steps
        # Give each excluded pair its own scratch row. Boolean indexing would sync with
        # the host, and accumulating every excluded pair into one row serializes the sum.
        flat = th.zeros((size + n_views * n_contacts, 3), device=force.device, dtype=th.float32)
        spare = size + th.arange(n_views * n_contacts, device=force.device).view(n_views, n_contacts)
        b0, b1 = body0 + 1, body1 + 1
        r0, r1 = self.rows[:, b0], self.rows[:, b1]
        if self.cols is None:
            forward = th.where(r0 >= 0, step_offsets + self.offsets + r0, spare)
            reverse = th.where(r1 >= 0, step_offsets + self.offsets + r1, spare)
        else:
            c1, c0 = self.cols[:, b1], self.cols[:, b0]
            valid = (r0 >= 0) & (c1 >= 0)
            # A self-pair contributes only once to the matrix.
            flipped = (r1 >= 0) & (c0 >= 0) & ~((r1 == r0) & (c0 == c1))
            forward = th.where(valid, step_offsets + self.offsets + r0 * self.widths + c1, spare)
            reverse = th.where(flipped, step_offsets + self.offsets + r1 * self.widths + c0, spare)
        flat.index_put_((forward.reshape(-1),), force.repeat(n_views, 1), accumulate=True)
        flat.index_put_((reverse.reshape(-1),), (-force).repeat(n_views, 1), accumulate=True)
        cells = flat[:size]
        return self._unpack(cells if steps is None else cells.view(steps, self.size, 3))
