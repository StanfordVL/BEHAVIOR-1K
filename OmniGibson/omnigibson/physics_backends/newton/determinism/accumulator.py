"""Order-independent sums of float32 terms in signed int64 words.

A term spans at most two adjacent words. Bits below the lowest word are
truncated toward zero. Non-finite and out-of-range terms mark the sum as NaN.
"""

import warp as wp

# Word k has weight 2**(-70 + 40*k). Each addition uses at most 40 magnitude
# bits, leaving 23 bits of headroom for accumulating terms in a signed int64.
WORD_COUNT = 4
_WORD_BITS = 40
_LOWEST_EXPONENT = -70
_RADIX = 2.0**_WORD_BITS
_WEIGHTS = tuple(2.0 ** (_LOWEST_EXPONENT + k * _WORD_BITS) for k in range(WORD_COUNT))
_TOP_WORD = WORD_COUNT - 1

# Reserve two extra bits in the top word. With up to 2**23 terms, valid sums
# stay below half the marker, even if other threads add after an invalid term.
_TERM_LIMIT = wp.constant(_WEIGHTS[-1] * (1 << (_WORD_BITS - 2)))
_MARKER = 1 << 62
_INVALID = wp.constant(wp.int64(_MARKER))
_INVALID_THRESHOLD = wp.constant(wp.int64(_MARKER // 2))


def force_buffer(data, name, nv):
    """Keep each scratch buffer alive for the lifetime of its solver data and CUDA graph."""
    shape = (data.nworld, nv, WORD_COUNT)
    words = getattr(data, name, None)
    if words is None or words.shape != shape:
        if data.qacc.device.is_capturing:
            raise RuntimeError("Run an eager solver step before capturing force accumulation.")
        words = wp.zeros(shape, dtype=wp.int64, device=data.qacc.device)
        setattr(data, name, words)
    return words


@wp.func
def sa_add(words: wp.array3d[wp.int64], w: int, i: int, term: float):
    if term == 0.0:
        return
    magnitude = wp.abs(term)
    if not (magnitude < _TERM_LIMIT):  # Includes NaN.
        wp.atomic_exch(words, w, i, wp.static(_TOP_WORD), _INVALID)
        return

    # Warp unrolls the search and folds all scales at compile time.
    word = int(0)
    scale = float(wp.static(1.0 / _WEIGHTS[0]))
    for k in range(1, wp.static(WORD_COUNT)):
        if magnitude >= wp.static(_WEIGHTS[k]):
            word = k
            scale = wp.static(1.0 / _WEIGHTS[k])

    high = wp.int64(term * scale)
    wp.atomic_add(words, w, i, word, high)
    if word > 0:
        remainder = term - float(high) / scale
        if remainder != 0.0:
            low = wp.int64(remainder * (scale * wp.static(_RADIX)))
            wp.atomic_add(words, w, i, word - 1, low)


@wp.func
def sa_peek(words: wp.array3d[wp.int64], w: int, i: int) -> float:
    """Combine the words from high to low in float64 before rounding to float32."""
    top = words[w, i, wp.static(_TOP_WORD)]
    if top >= _INVALID_THRESHOLD or top <= -_INVALID_THRESHOLD:
        return wp.nan
    total = wp.float64(top) * wp.float64(wp.static(_WEIGHTS[_TOP_WORD]))
    for k in range(wp.static(_TOP_WORD - 1), -1, -1):
        total += wp.float64(words[w, i, k]) * wp.float64(wp.static(_WEIGHTS[k]))
    return wp.float32(total)


@wp.func
def sa_take(words: wp.array3d[wp.int64], w: int, i: int) -> float:
    """Read the sum and clear the accumulator."""
    total = sa_peek(words, w, i)
    for k in range(wp.static(WORD_COUNT)):
        words[w, i, k] = wp.int64(0)
    return total
