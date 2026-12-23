"""Torch contact reduction shared by live views and partial snapshot batches."""

from itertools import accumulate

import torch as th


class ContactLayout:
    """Map a group of views to disjoint cells of one force buffer per physics step."""

    def __init__(self, views, kind):
        self.views = tuple(views)
        self.rows = th.stack([v._row_lookup for v in views])
        self.cols = th.stack([v._col_lookup for v in views]) if kind == "matrix" else None
        widths = [v.filter_count if self.cols is not None else 1 for v in views]
        sizes = [v.sensor_count * width for v, width in zip(views, widths)]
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
