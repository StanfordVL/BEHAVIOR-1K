"""MJW's canonical sorts on a window sized to the counts.

MJW 4.1 `sort.permutation(count, capacity, keys, compare, inverse)` (contacts in `constraints`, constraint rows,
JTDAJ blocks) ranks blocks of elements by counting (`_rank`), then runs log2(capacity / width) merge passes
(`_merge`), every launch over the whole capacity. With OmniGibson's buffers (naconmax ~250k, njmax 32768) that is
14 + 9 + 9 merge launches and three ~250k / 32k-thread rank launches per step, although each world sorts at most
~1000 elements (measured: vec4 <= 212, Rs_int + R1Pro <= 1015).

Here, if every world's count is <= 2048, the elements are ranked inside a window of that many slots by
counting, all pairs in parallel: element i's rank is the number of elements that precede it (`compare`, ties by
index), the same rule as MJW's `_rank`, so it is the position of i in the stable order. Each thread compares one i
with a chunk of CHUNK others and adds its count with an integer atomic (exact in any order). One launch over the
whole capacity then writes the order (position rank[i] gets i; the identity past the count, as MJW's passes leave
it) and the inverse (inverse[order[i]] = i, what MJW's last pass writes), and clears the ranks for the next call.
Larger counts run MJW's own passes over the whole capacity, followed by the same copy. The branch is chosen on the
device (`wp.capture_if`: conditional nodes in a captured graph, host reads in eager mode; nothing is allocated in a
branch, which a conditional body may not do). A stable sort under one strict weak order is unique, so every branch
gives MJW's permutation.
"""

import warp as wp

WINDOWS = (2048,)  # window sizes, ascending (at most 4: the bounds are passed as a vec4i)


@wp.kernel(module="unique", enable_backward=False)
def det_sort_branch(
    count: wp.array(dtype=int), capacity: int, bounds: wp.vec4i, nbounds: int, flags: wp.array(dtype=int)
):
    """flags[k] = 1 if window k holds every world's count (windows ascending)."""
    n = int(0)
    for w in range(count.shape[0]):
        n = wp.max(n, wp.min(count[w], capacity))
    for k in range(nbounds):
        flags[k] = wp.where(n <= bounds[k], 1, 0)


@wp.kernel(module="unique", enable_backward=False)
def det_sort_take(src: wp.array2d(dtype=int), order_out: wp.array2d(dtype=int), inverse_out: wp.array2d(dtype=int)):
    w, i = wp.tid()
    v = i
    if i < src.shape[1]:
        v = src[w, i]
    order_out[w, i] = v
    if inverse_out.shape[1] > 0:
        inverse_out[w, v] = i


CHUNK = 8  # elements each thread compares with
_pair_rank_cache: dict = {}


def _pair_rank(compare):
    """rank[w, i] += number of j in the thread's chunk that precede i (MJW `_rank` rule, whole window)."""
    if compare in _pair_rank_cache:
        return _pair_rank_cache[compare]
    key_type = compare.input_types["keys"]

    @wp.kernel(module="unique", enable_backward=False)
    def det_sort_pair_rank(
        count_in: wp.array(dtype=int), keys_in: key_type, capacity: int, chunk: int, rank: wp.array2d(dtype=int)
    ):
        worldid, i, c = wp.tid()
        n = wp.min(count_in[worldid], capacity)
        j0 = c * chunk
        if i >= n or j0 >= n:
            return
        r = int(0)
        for j in range(j0, wp.min(j0 + chunk, n)):
            if j < i:
                if not compare(keys_in, worldid, i, j):
                    r += 1
            elif j > i:
                if compare(keys_in, worldid, j, i):
                    r += 1
        if r > 0:
            wp.atomic_add(rank, worldid, i, r)

    _pair_rank_cache[compare] = det_sort_pair_rank
    return det_sort_pair_rank


@wp.kernel(module="unique", enable_backward=False)
def det_sort_scatter(
    count_in: wp.array(dtype=int),
    rank: wp.array2d(dtype=int),
    order_out: wp.array2d(dtype=int),
    inverse_out: wp.array2d(dtype=int),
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


class _Window:
    """Counting ranks of a window of `size` slots; the rank buffer is allocated (zeroed) up front."""

    def __init__(self, nworld, size, compare):
        self.size, self.kernel = size, _pair_rank(compare)
        self.rank = wp.zeros((nworld, size), dtype=int)
        self.dim = (nworld, size, (size + CHUNK - 1) // CHUNK)

    def run(self, count, keys, capacity, order, inv):
        wp.launch(self.kernel, dim=self.dim, inputs=[count, keys, capacity, CHUNK, self.rank])
        wp.launch(det_sort_scatter, dim=order.shape, inputs=[count, self.rank], outputs=[order, inv])


class _Passes:
    """MJW's rank + merge passes for a buffer of `size` slots, buffers allocated up front (a conditional body
    may not allocate)."""

    def __init__(self, SORT, nworld, size, compare):
        self.SORT, self.size, self.compare = SORT, size, compare
        self.shape = (nworld, size)
        self.bufs = (wp.empty(self.shape, dtype=int), wp.empty(self.shape, dtype=int))
        self.unused = wp.empty((0, 0), dtype=int)
        self.width = SORT._rank_width(nworld, size)

    def run(self, count, keys):
        """Returns the buffer holding the order."""
        SORT, unused = self.SORT, self.unused
        order, scratch = self.bufs
        width = self.width
        wp.launch(SORT._rank(self.compare), dim=self.shape, inputs=[count, keys, width], outputs=[order, unused])
        while width < self.size:
            wp.launch(
                SORT._merge(self.compare), dim=self.shape, inputs=[count, keys, order, width], outputs=[scratch, unused]
            )
            order, scratch = scratch, order
            width *= 2
        return order


def patch(SORT) -> list[str]:
    orig = SORT.permutation

    def permutation(count, capacity, keys, compare, inverse=None):
        windows = [w for w in WINDOWS if w < capacity]
        if not windows:
            return orig(count, capacity, keys, compare, inverse)
        shape = (count.size, capacity)
        unused = wp.empty((0, 0), dtype=int)
        order = wp.empty(shape, dtype=int)
        inv = inverse if inverse is not None else unused
        flags = wp.empty(len(windows), dtype=int)
        bounds = wp.vec4i(*(windows + [0] * (4 - len(windows))))
        wp.launch(det_sort_branch, dim=1, inputs=[count, capacity, bounds, len(windows), flags])
        wins = [_Window(count.size, size, compare) for size in windows]
        passes = _Passes(SORT, count.size, capacity, compare)

        def full():
            src = passes.run(count, keys)
            wp.launch(det_sort_take, dim=shape, inputs=[src], outputs=[order, inv])

        def choose(k):  # if/else chain: window k if it holds the counts, else the next one, else the full passes
            other = full if k + 1 == len(wins) else (lambda: choose(k + 1))
            wp.capture_if(
                flags[k : k + 1], on_true=lambda: wins[k].run(count, keys, capacity, order, inv), on_false=other
            )

        choose(0)
        return order

    SORT.permutation = permutation
    return [
        f"sort.permutation: parallel counting ranks in a window of {'/'.join(map(str, WINDOWS))} slots when the counts fit"
    ]
