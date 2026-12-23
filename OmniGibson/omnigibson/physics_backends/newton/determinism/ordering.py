"""Rank small contact and constraint lists in one window, breaking ties by input index.

Use MuJoCo Warp's merge passes if any world exceeds the window. Both branches
produce the same stable order. Allocate all storage before the CUDA conditional.
"""

from functools import cache
from math import ceil

import warp as wp

from .launch import COMPARISONS_PER_THREAD, RANK_WINDOW


@wp.kernel(module="unique", enable_backward=False)
def det_sort_branch(count: wp.array[int], fits: wp.array[int]):
    fits[0] = 1
    for world in range(count.shape[0]):
        if count[world] > wp.static(RANK_WINDOW):
            fits[0] = 0
            return


@wp.kernel(module="unique", enable_backward=False)
def det_sort_take(src: wp.array2d[int], order_out: wp.array2d[int], inverse_out: wp.array2d[int]):
    w, i = wp.tid()
    v = i
    if i < src.shape[1]:
        v = src[w, i]
    order_out[w, i] = v
    if inverse_out.shape[1] > 0:
        inverse_out[w, v] = i


@cache
def _pair_rank(compare):
    """rank[w, i] += number of j in the thread's chunk that precede i (MJW `_rank` rule, whole window)."""
    key_type = compare.input_types["keys"]

    @wp.kernel(module="unique", enable_backward=False)
    def det_sort_pair_rank(count_in: wp.array[int], keys_in: key_type, capacity: int, rank: wp.array2d[int]):
        worldid, i, chunk = wp.tid()
        n = wp.min(count_in[worldid], capacity)
        j0 = chunk * COMPARISONS_PER_THREAD
        if i >= n or j0 >= n:
            return
        r = int(0)
        for j in range(j0, wp.min(j0 + COMPARISONS_PER_THREAD, n)):
            if j < i:
                if not compare(keys_in, worldid, i, j):
                    r += 1
            elif j > i:
                if compare(keys_in, worldid, j, i):
                    r += 1
        if r > 0:
            wp.atomic_add(rank, worldid, i, r)

    return det_sort_pair_rank


@wp.kernel(module="unique", enable_backward=False)
def det_sort_scatter(
    count_in: wp.array[int],
    rank: wp.array2d[int],
    order_out: wp.array2d[int],
    inverse_out: wp.array2d[int],
):
    """Order and inverse from window ranks over the whole capacity (identity past the count); clears the ranks."""
    w, i = wp.tid()
    n = wp.min(count_in[w], order_out.shape[1])
    if i < n:
        r = rank[w, i]
        order_out[w, r] = i
        if inverse_out.shape[1] > 0:
            inverse_out[w, i] = r
    else:
        order_out[w, i] = i
        if inverse_out.shape[1] > 0:
            inverse_out[w, i] = i
    if i < rank.shape[1]:
        rank[w, i] = 0


class _Passes:
    """MJW's rank + merge passes for a buffer of `size` slots, buffers allocated up front (a conditional body
    may not allocate)."""

    def __init__(self, sort, nworld, size, compare):
        self.sort, self.size, self.compare = sort, size, compare
        self.shape = (nworld, size)
        self.bufs = (wp.empty(self.shape, dtype=int), wp.empty(self.shape, dtype=int))
        self.unused = wp.empty((0, 0), dtype=int)
        self.width = sort._rank_width(nworld, size)

    def run(self, count, keys):
        """Returns the buffer holding the order."""
        sort, unused = self.sort, self.unused
        order, scratch = self.bufs
        width = self.width
        wp.launch(sort._rank(self.compare), dim=self.shape, inputs=[count, keys, width], outputs=[order, unused])
        while width < self.size:
            wp.launch(
                sort._merge(self.compare), dim=self.shape, inputs=[count, keys, order, width], outputs=[scratch, unused]
            )
            order, scratch = scratch, order
            width *= 2
        return order


def permutation(sort):
    original = sort.permutation

    def permutation(count, capacity, keys, compare, inverse=None):
        if capacity <= RANK_WINDOW:
            return original(count, capacity, keys, compare, inverse)

        shape = (count.size, capacity)
        order = wp.empty(shape, dtype=int)
        inv = inverse if inverse is not None else wp.empty((0, 0), dtype=int)
        fits = wp.empty(1, dtype=int)
        wp.launch(det_sort_branch, dim=1, inputs=[count], outputs=[fits])

        rank = wp.zeros((count.size, RANK_WINDOW), dtype=int)
        kernel = _pair_rank(compare)
        passes = _Passes(sort, count.size, capacity, compare)

        def rank_window():
            dim = (count.size, RANK_WINDOW, ceil(RANK_WINDOW / COMPARISONS_PER_THREAD))
            wp.launch(kernel, dim=dim, inputs=[count, keys, capacity, rank])
            wp.launch(det_sort_scatter, dim=shape, inputs=[count, rank], outputs=[order, inv])

        def merge_all():
            src = passes.run(count, keys)
            wp.launch(det_sort_take, dim=shape, inputs=[src], outputs=[order, inv])

        wp.capture_if(fits, on_true=rank_window, on_false=merge_all)
        return order

    return permutation
