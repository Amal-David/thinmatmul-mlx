"""Mirror pair.metal indexing, shuffles and corrections without a GPU."""

import unittest
import numpy as np


def tile(a, b):
    left, right = a[:, :16], a[:, 16:].T
    x, y = b[:16].T
    u, v = b[16:].T
    p = left * (x + v[:, None])
    q = right * (y + u[:, None])
    r = (left + right) * (y + v[:, None])
    f = np.stack([p, r - q, left, right])
    g = np.stack([q, r - p, right, left]).transpose(0, 2, 1)
    for d in (8, 4, 2, 1):
        f = f + f[:, :, np.arange(16) ^ d]
        g = g + g[:, :, np.arange(16) ^ d]
    f, g = f[:, :, 0], g[:, :, 0]
    return np.stack(
        [
            (f[0] - f[2] * v) + (g[0] - g[2] * y),
            (f[1] - (f[2] + f[3]) * v + f[3] * u)
            + (g[1] - (g[2] + g[3]) * y + g[3] * x),
        ],
        axis=1,
    )


class Tiles(unittest.TestCase):
    def test_basis(self):
        a = np.arange(512).reshape(16, 32)
        for j in range(32):
            b = np.eye(32, dtype=int)[:, [j, 31 - j]]
            np.testing.assert_array_equal(tile(a, b), a @ b)

    def test_multi(self):
        rng = np.random.default_rng(37)
        for dtype in (np.float32, np.float16):
            a, b = [
                rng.normal(size=s).astype(dtype).astype(np.float32)
                for s in [(48, 256), (256, 2)]
            ]
            out = np.concatenate(
                [
                    sum(
                        tile(a[i : i + 16, j : j + 32], b[j : j + 32])
                        for j in range(0, 256, 32)
                    )
                    for i in range(0, 48, 16)
                ]
            )
            np.testing.assert_allclose(
                out, a.astype(float) @ b.astype(float), atol=1e-4
            )


if __name__ == "__main__":
    unittest.main()
