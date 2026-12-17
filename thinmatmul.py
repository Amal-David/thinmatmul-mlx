"""Finite circuits from Uznański, Thin Matrix Multiplication in O(N²) Time.
The default backend is mlx.core. Pass xp=numpy for the reference checks.
"""

from itertools import product


def _inputs(a, b, xp):
    if xp is None:
        import mlx.core as xp
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[0]
        or min(*a.shape, *b.shape) < 1
    ):
        raise ValueError("expected nonempty (m,k) and (k,n) matrices")
    if a.dtype != b.dtype:
        raise TypeError("use matching dtypes")
    dtype = a.dtype
    if dtype in (xp.float16, getattr(xp, "bfloat16", None)):
        a, b = a.astype(xp.float32), b.astype(xp.float32)
    elif dtype not in (xp.float32, xp.int32):
        raise TypeError("supported types are float16, bfloat16, float32 and int32")
    return xp, a, b, dtype


def paired(m, a, b, *, xp=None):
    """Return M a and M.T b, with optional leading batch dimensions."""
    if xp is None:
        import mlx.core as xp
    p = m * (a[..., None, :] + b[..., :, None])
    return (
        xp.sum(p, axis=-1) - xp.sum(m, axis=-1) * b,
        xp.sum(p, axis=-2) - xp.sum(m, axis=-2) * a,
    )


def thin_matmul(a, b, *, xp=None):
    """Section 2, applied to successive column pairs. Odd tail uses a matvec."""
    xp, a, b, dtype = _inputs(a, b, xp)
    m, k = a.shape
    n = b.shape[1]
    if n == 1:
        return xp.sum(a * b[:, 0], axis=1)[:, None].astype(dtype)
    # Rectangular extension. Each block row has s rows and two s-wide blocks.
    s = (k + 1) // 2
    rows = (m + s - 1) // s
    blocks = xp.pad(a, [(0, rows * s - m), (0, 2 * s - k)]).reshape(rows, s, 2 * s)
    left = blocks[:, :, :s]
    right = xp.swapaxes(blocks[:, :, s:], 1, 2)
    forms = xp.stack([left, right, left + right], axis=0)
    rhs = xp.pad(b, [(0, 2 * s - k), (0, 0)])
    out = []
    for j in range(0, n - 1, 2):
        x, y = rhs[:s, j], rhs[:s, j + 1]
        u, v = rhs[s:, j], rhs[s:, j + 1]
        f, t = paired(
            forms,
            xp.stack([x, y, y])[:, None, :],
            xp.stack([v, u, v])[:, None, :],
            xp=xp,
        )
        out.extend(
            [
                (f[0] + t[1]).reshape(-1)[:m],
                ((f[2] - f[1]) + (t[2] - t[0])).reshape(-1)[:m],
            ]
        )
    if n % 2:
        out.append(xp.sum(a * b[:, -1], axis=1))
    return xp.stack(out, axis=1).astype(dtype)


# Each of eight layouts chooses one digit from each pair of binary digits.
_COL = [
    tuple(2 * j + bit for j, bit in enumerate(bits))
    for bits in product(range(2), repeat=3)
]
_ROW = [tuple(i ^ 1 for i in c) for c in _COL]


def _layouts(array, vectors, xp):
    # Leading axes batch block rows and groups of eight blocks.
    lifted = {
        h: y.reshape(*y.shape[:-1], *(2 if i in _COL[h] else 1 for i in range(6)))
        for h, y in vectors.items()
    }
    shared = array * sum(lifted.values())
    answers = {}
    for j in vectors:
        axes = tuple(2 + i for i in _COL[j])
        z = xp.sum(shared, axis=axes, keepdims=True)
        for h, y in lifted.items():
            if h == j:
                continue
            # Reduce digits absent from y BEFORE multiplying by it.
            free = tuple(2 + i for i in _COL[j] if i not in _COL[h])
            common = tuple(i for i in axes if i not in free)
            cross = xp.sum(array, axis=free, keepdims=True) * y
            z = z - (xp.sum(cross, axis=common, keepdims=True) if common else cross)
        answers[j] = z.reshape(*array.shape[:2], 8)
    return answers


def digit_panel(a, b, *, xp=None):
    """Small Appendix A instance, four columns, binary digits, direct reductions."""
    xp, a, b, dtype = _inputs(a, b, xp)
    if b.shape[1] != 4:
        raise ValueError("digit_panel requires four columns")
    m, k = a.shape
    r, g = (m + 7) // 8, (k + 63) // 64
    blocks = xp.pad(a, [(0, 8 * r - m), (0, 64 * g - k)]).reshape(r, 8, g, 8, 8)
    rhs = xp.pad(b, [(0, 64 * g - k), (0, 0)]).reshape(g, 8, 8, 4)
    arrays = []
    for h in range(8):
        digits = blocks[:, :, :, h, :].reshape(r, 2, 2, 2, g, 2, 2, 2)
        order = _ROW[h] + _COL[h]
        arrays.append(
            xp.transpose(
                digits, [0, 4] + [(1, 2, 3, 5, 6, 7)[order.index(i)] for i in range(6)]
            )
        )
    # Recovery 0 uses X_h. Recovery d+1 uses (X_h + X_neighbor) - X_neighbor.
    # Route all negative terms to the same scan as the direct terms.
    outputs = [0] * 4
    for h, array in enumerate(arrays):
        vec = {h: rhs[:, h, :, 0]}
        for d in range(3):
            neighbor = h ^ (1 << d)
            vec[neighbor] = rhs[:, neighbor, :, d + 1]
        ans = _layouts(array, vec, xp)
        outputs[0] = outputs[0] + ans[h]
        for d in range(3):
            other = h ^ (1 << d)
            outputs[d + 1] = outputs[d + 1] - ans[other]
            if h < other:
                pair = _layouts(
                    array + arrays[other],
                    {i: rhs[:, i, :, d + 1] for i in (h, other)},
                    xp,
                )
                outputs[d + 1] = outputs[d + 1] + pair[h] + pair[other]
    return xp.sum(xp.stack(outputs, axis=-1), axis=1).reshape(-1, 4)[:m].astype(dtype)
