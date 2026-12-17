"""Two-column Metal kernels. No implicit fallback to native matmul."""

from functools import lru_cache
from pathlib import Path
import mlx.core as mx


@lru_cache(None)
def _kernel(name):
    return mx.fast.metal_kernel(
        name="thin_" + name,
        input_names=["lhs", "rhs"],
        output_names=["dst"],
        source=Path(__file__).with_name(name + ".metal").read_text(),
        ensure_row_contiguous=True,
    )


def fused(a, b, *, method="pair"):
    if a.ndim != 2 or b.shape != (a.shape[1], 2) or min(a.shape) < 1:
        raise ValueError("expected (M,K) and (K,2), positive dimensions")
    if a.dtype != b.dtype or a.dtype not in (mx.float16, mx.float32):
        raise TypeError("use matching float16 or float32 inputs")
    m, k = a.shape
    if m * k >= 2**32 or k >= 2**30 or m >= 2**27:
        raise ValueError("index exceeds supported grid range")
    if method == "pair":
        if m % 16 or k % 32:
            raise ValueError("pair requires M divisible by 16 and K divisible by 32")
        grid = (256 * (k // 32), m // 16, 1)
        shape = (m, k // 32, 2)
    elif method == "direct":
        grid = (m * 32, 1, 1)
        shape = (m, 2)
    else:
        raise ValueError("method must be pair or direct")
    (out,) = _kernel(method)(
        inputs=[a, b],
        template=[("K", k)],
        grid=grid,
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
    )
    if method == "pair":
        out = mx.sum(out, axis=1)
    return out.astype(a.dtype)
