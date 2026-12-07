"""Exact, order-independent float sums on the GPU (fixed point, 4 x int64 words per value).

value = sum_k words[k] * 2^(40 k - 70). Each float32 term t is split exactly into the two 40-bit windows that hold its
24 significant bits and added with two integer atomics, so the sum does not depend on the order of the additions.
Terms below 2^-70 (~8.5e-22) are dropped. A term with |t| >= 2^88, inf or nan poisons the sum: word 3 is set to
2^62 (no sum of fewer than 2^23 finite terms reaches 2^61 there, each adding < 2^38), and the value reads as NaN, as
the float sum would be. Converted once: float64 sum of the 4 words, then float32.
"""

import warp as wp

_SA_T1 = wp.constant(9.313225746154785e-10)  # 2^-30
_SA_T2 = wp.constant(1024.0)  # 2^10
_SA_T3 = wp.constant(1125899906842624.0)  # 2^50
_SA_TOP = wp.constant(3.094850098213451e26)  # 2^88
_POISON = wp.constant(wp.int64(4611686018427387904))  # 2^62
_POISON_MIN = wp.constant(wp.int64(2305843009213693952))  # 2^61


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
