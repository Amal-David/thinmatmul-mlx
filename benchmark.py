"""Measure end-to-end latency including graph construction and evaluation."""

import argparse
from statistics import median
from time import perf_counter
import mlx.core as mx
from thinmatmul import thin_matmul, digit_panel


def measure(fn, repeats):
    samples = []
    for i in range(repeats + 3):
        start = perf_counter()
        result = fn()
        mx.eval(result)
        elapsed = perf_counter() - start
        if i >= 3:
            samples.append(elapsed * 1000)
    return median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--digits", action="store_true")
    args = parser.parse_args()
    n, k = args.size, args.width
    if min(n, k, args.repeats) < 1 or (args.digits and k != 4):
        parser.error("use positive arguments and width 4 for --digits")
    mx.random.seed(17)
    a = mx.random.normal((n, n)) / n**0.5
    b = mx.random.normal((n, k))
    mx.eval(a, b)

    def native():
        return a @ b

    ref = native()
    mx.eval(ref)
    cases = {"pairs": lambda: thin_matmul(a, b)}
    if args.digits:
        cases["digits"] = lambda: digit_panel(a, b)
    print(mx.default_device(), n, k)
    base = measure(native, args.repeats)
    print(f"native {base:.4f} ms")
    for label, fn in cases.items():
        error = mx.max(mx.abs(fn() - ref)).item()
        if not error < 1e-3:
            raise ValueError(f"{label} maximum absolute error {error}")
        ms = measure(fn, args.repeats)
        print(
            f"{label} {ms:.4f} ms, native/time {base / ms:.3f}x, max abs error {error:.3g}"
        )


if __name__ == "__main__":
    main()
