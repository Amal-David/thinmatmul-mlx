import os
import unittest
import numpy as np

if os.getenv("TEST_NUMPY"):
    xp = np
else:
    import mlx.core as xp
from thinmatmul import thin_matmul, digit_panel


class TestThin(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(9)
        for m, k, n in [
            (1, 1, 1),
            (2, 2, 2),
            (7, 7, 5),
            (16, 16, 6),
            (23, 23, 9),
            (4, 13, 3),
            (12, 5, 4),
            (64, 64, 4),
            (129, 129, 7),
        ]:
            a, b = [
                rng.integers(-5, 6, size=shape, dtype=np.int32)
                for shape in [(m, k), (k, n)]
            ]
            result = thin_matmul(xp.array(a), xp.array(b), xp=xp)
            np.testing.assert_array_equal(np.asarray(result), a @ b)
            if n >= 4:
                got = digit_panel(xp.array(a), xp.array(b[:, :4]), xp=xp)
                np.testing.assert_array_equal(np.asarray(got), a @ b[:, :4])

    def test_basis(self):
        # Exercise every block, digit, and recovery with distinct weights.
        a = np.arange(8 * 64, dtype=np.int32).reshape(8, 64)
        for j in range(0, 64, 4):
            b = np.eye(64, dtype=np.int32)[:, j : j + 4]
            got = digit_panel(xp.array(a), xp.array(b), xp=xp)
            np.testing.assert_array_equal(np.asarray(got), a[:, j : j + 4])

    def test_float(self):
        rng = np.random.default_rng(42)
        for dtype in (np.float16, np.float32):
            a, b = [rng.normal(size=s).astype(dtype) for s in [(65, 65), (65, 4)]]
            for fn in (thin_matmul, digit_panel):
                out = np.asarray(fn(xp.array(a), xp.array(b), xp=xp))
                self.assertEqual(out.dtype, dtype)
                np.testing.assert_allclose(
                    out,
                    a.astype(float) @ b.astype(float),
                    atol=0.02 if dtype == np.float16 else 2e-4,
                    rtol=1e-3 if dtype == np.float16 else 1e-5,
                )

    def test_bad_inputs(self):
        for a, b in [((2, 3), (4, 2)), ((2,), (2, 1)), ((1, 0), (0, 1))]:
            with self.assertRaises(ValueError):
                thin_matmul(xp.zeros(a), xp.zeros(b), xp=xp)
        with self.assertRaises(ValueError):
            digit_panel(xp.zeros((4, 4)), xp.zeros((4, 3)), xp=xp)


if __name__ == "__main__":
    unittest.main()
