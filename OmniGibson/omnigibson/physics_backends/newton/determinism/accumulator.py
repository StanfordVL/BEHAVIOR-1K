"""Order-independent sums of float32 terms using four signed 40-bit windows.

Word k has weight 2**(40*k - 70). Integer atomics accumulate each term in
at most two windows. Values below the resolution of the lowest word truncate
toward zero. Terms outside the supported range, infinities and NaNs mark
the result as NaN. The high word reserves bit 62 for this marker.
"""

import warp as wp

_SA_T1 = wp.constant(9.313225746154785e-10)  # 2^-30
_SA_T2 = wp.constant(1024.0)  # 2^10
_SA_T3 = wp.constant(1125899906842624.0)  # 2^50
_SA_TOP = wp.constant(3.094850098213451e26)  # 2^88
_POISON = wp.constant(wp.int64(4611686018427387904))  # 2^62
_POISON_MIN = wp.constant(wp.int64(2305843009213693952))  # 2^61


def force_buffer(data, name, nv):
    """Keep each scratch buffer alive for the lifetime of its solver data and CUDA graph."""
    shape = (data.nworld, nv, 4)
    words = getattr(data, name, None)
    if words is None or words.shape != shape:
        if data.qacc.device.is_capturing:
            raise RuntimeError("Run an eager solver step before capturing force accumulation.")
        words = wp.zeros(shape, dtype=wp.int64, device=data.qacc.device)
        setattr(data, name, words)
    return words


@wp.func
def sa_add(words: wp.array3d(dtype=wp.int64), w: int, i: int, t: float):
    if t == 0.0:
        return
    a = wp.abs(t)
    if not (a < _SA_TOP):  # also catches inf / nan
        wp.atomic_exch(words, w, i, 3, _POISON)
        return
    k1 = int(0)
    up = float(1.1805916207174113e21)  # 2^(70 - 40 k1)
    if a >= _SA_T1:
        k1 = 1
        up = 1073741824.0  # 2^30
    if a >= _SA_T2:
        k1 = 2
        up = 0.0009765625  # 2^-10
    if a >= _SA_T3:
        k1 = 3
        up = 8.881784197001252e-16  # 2^-50
    hi = wp.int64(t * up)  # |hi| < 2^40, truncated toward 0
    wp.atomic_add(words, w, i, k1, hi)
    if k1 > 0:
        r = t - float(hi) / up  # exact: the low bits of t
        if r != 0.0:
            lo = wp.int64(r * (up * 1099511627776.0))  # 2^(70 - 40 (k1 - 1))
            wp.atomic_add(words, w, i, k1 - 1, lo)


@wp.func
def sa_peek(words: wp.array3d(dtype=wp.int64), w: int, i: int) -> float:
    """The sum held at (w, i), rounded once to float32 (NaN if poisoned)."""
    w3 = words[w, i, 3]
    if w3 >= _POISON_MIN or w3 <= -_POISON_MIN:
        return wp.nan
    v = wp.float64(w3) * wp.float64(1125899906842624.0)
    v += wp.float64(words[w, i, 2]) * wp.float64(1024.0)
    v += wp.float64(words[w, i, 1]) * wp.float64(9.313225746154785e-10)
    v += wp.float64(words[w, i, 0]) * wp.float64(8.470329472543003e-22)
    return wp.float32(v)


@wp.func
def sa_take(words: wp.array3d(dtype=wp.int64), w: int, i: int) -> float:
    """sa_peek, then reset the words."""
    v = sa_peek(words, w, i)
    words[w, i, 0] = wp.int64(0)
    words[w, i, 1] = wp.int64(0)
    words[w, i, 2] = wp.int64(0)
    words[w, i, 3] = wp.int64(0)
    return v
