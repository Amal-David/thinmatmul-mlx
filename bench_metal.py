"""Compare two-column kernels, timing through the final MLX reduction."""

import argparse
import json
import random
from statistics import median
from time import perf_counter_ns
from pathlib import Path
import mlx.core as mx
from fused import fused


def run(n, dtype, repeats):
    a = (mx.random.normal((n, n)) / n**0.5).astype(dtype)
    b = mx.random.normal((n, 2)).astype(dtype)
    mx.eval(a, b)
    methods = {
        "native": lambda: a @ b,
        "pair": lambda: fused(a, b),
        "direct": lambda: fused(a, b, method="direct"),
    }
    ref = a.astype(mx.float32) @ b.astype(mx.float32)
    mx.eval(ref)
    errors = {}
    for name, fn in methods.items():
        out = fn()
        error = mx.max(mx.abs(out.astype(mx.float32) - ref)).item()
        errors[name] = error
        if not error < (0.005 if dtype == mx.float16 else 0.001):
            raise ValueError(f"{name} failed at {n}, {dtype}, max abs error {error}")
    times = {key: [] for key in methods}
    order = list(methods)
    rng = random.Random(43)
    for i in range(repeats + 5):
        rng.shuffle(order)
        for name in order:
            fn = methods[name]
            start = perf_counter_ns()
            result = fn()
            mx.eval(result)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 5:
                times[name].append(elapsed)
    ms = {key: median(samples) for key, samples in times.items()}
    ratios = {key: ms["native"] / v for key, v in ms.items()}
    print(
        n,
        dtype,
        "median ms",
        ms,
        "speedup",
        ratios,
        "max abs error",
        errors,
        flush=True,
    )
    return dict(
        size=n,
        dtype=str(dtype),
        median_ms=ms,
        speedup=ratios,
        max_abs_error=errors,
        samples_ms=times,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if args.repeats < 1 or any(n <= 0 or n % 32 for n in args.sizes):
        parser.error("use positive repeats and sizes divisible by 32")
    mx.set_default_device(mx.gpu)
    mx.random.seed(42)
    report = dict(device=mx.device_info(), mlx=mx.__version__, results=[])
    print(report["device"], report["mlx"])
    for dtype in (mx.float32, mx.float16):
        for n in args.sizes:
            report["results"].append(run(n, dtype, args.repeats))
            args.output.write_text(json.dumps(report, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
