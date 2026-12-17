# Thin matrix multiplication on MLX

Research implementation of two finite constructions from [Przemysław Uznański’s paper](https://github.com/izulin/thinmatmul/blob/main/main.pdf). Includes native Metal and MLX array implementations.

## Native Metal benchmark (no Python)

On Apple silicon with Xcode's Metal toolchain and Homebrew MLX installed, run from the repository root

```sh
make -s -C native run > results.csv
```

For another native MLX installation, pass `-B MLX_ROOT=/path/to/prefix` to make. The prefix must contain include/mlx and lib/libmlx.dylib. Device and MLX version go to stderr. The runner needs a visible GPU.

The C/Objective-C driver dispatches precompiled Metal shaders. A small C++ bridge calls MLX matmul on the GPU. Both paths use identical resident input values. The pair path includes a second Metal dispatch to sum partials. Both custom paths reuse output buffers, while the MLX call includes creation of the result array. These measurements describe call latency for the implementations as written.

- Every output is checked against a double-precision CPU calculation before timing.
- Six warmups precede 31 synchronized samples per method, rotating execution order. Tests cover FP16 and FP32 for N = 512 through 8192.
- `wall_ms` measures median host time including submission and completion. `speedup_vs_mlx` divides MLX wall time by the method's wall time. Above one means faster.
- `gpu_ms` measures the median Metal command-buffer interval including the reduction for pair. MLX manages its own command buffers, so that field stays blank for MLX. Compare like-for-like using wall time.

Both native builds linked locally with MLX 0.24.0 and 0.32.5. No GPU was exposed to the development process. Runtime correctness and speedup remain unverified.

## Python benchmark on an M4 Pro

From the repository root on a Mac with Metal access, run

```sh
uv run --no-project --with mlx==0.32.5 python bench_metal.py
```

Each trial multiplies an N×N matrix by an N×2 matrix. The runner checks against FP32 matmul, warms up five times, then randomizes method order over 31 rounds. It records device, MLX version, errors, raw samples, median milliseconds and native median divided by candidate median in `results.json`. Above 1× means faster. These are synchronized end-to-end call latencies with resident inputs, including Python overhead and output conversion. JIT compilation is excluded.

| Method | Computation |
|---|---|
| native | MLX `a @ b` |
| pair | Section 2 on 16×32 tiles, then an MLX sum across tiles |
| direct | One SIMD group per row, accumulating both columns in one pass |

`from fused import fused` exposes `fused(a,b,method="pair")` and `method="direct"`. Both accept matching FP16 or FP32 inputs and use FP32 accumulation. The pair kernel requires M divisible by 16 and K divisible by 32. It keeps the three products in registers, exchanges column contributions through threadgroup memory and writes two partials per tile row. The final reduction is a separate operation. With tile corrections, this version uses 864 bilinear products per tile versus 1024 directly. Extra additions, synchronization and memory traffic may outweigh that saving. Both kernels assume 32-lane Apple GPU SIMD groups.

### Validation status

Both kernel bodies compiled offline for half and float with the Apple Metal compiler. The independent NumPy tile model passed basis and multi-tile tests. The development session had no accessible Metal device, so MLX JIT execution, GPU correctness and performance are still unverified. No measured speedup is claimed.

```sh
python3 check_metal.py  # requires the Apple Metal toolchain
TEST_NUMPY=1 uv run --no-project --with numpy python -m unittest test_tiles test_thin
```

## Array reference on Apple silicon

From the extracted directory, with uv installed and a Metal device available, run

```sh
uv run --no-project --with mlx --with numpy python test_thin.py
uv run --no-project --with mlx python benchmark.py --size 2048 --width 2
uv run --no-project --with mlx python benchmark.py --size 128 --width 4 --digits
```

The benchmark uses normalized FP32 inputs, checks maximum absolute error against native matmul and reports median synchronous latency after three warmups. A ratio above one means the experimental code was faster. To check the same array logic without MLX, run
`TEST_NUMPY=1 uv run --no-project --with numpy python test_thin.py`.

```python
import mlx.core as mx
from thinmatmul import thin_matmul, digit_panel
a = mx.random.normal((128,128))
b = mx.random.normal((128,4))
c = thin_matmul(a,b)
d = digit_panel(a,b)
mx.eval(c,d)
```

## What this implements

- `paired(M, a, b)` shares one pointwise product across M a and Mᵀ b, then corrects both sums. Use FP32 for this low-level primitive.
- `thin_matmul(A,B)` implements the Section 2 example. It batches the three forms for every block row, reuses them for each column pair, and handles a leftover column directly. For even square side N and two columns the circuit uses 1.5 N² + 6 N scalar products versus 2 N² classically. The count excludes additions and memory traffic.
- `digit_panel(A,B)` implements the disjoint recoveries and many-layout contractions from Appendix A at small scale. It pads to groups of eight 8×8 blocks, uses one direct and three single-digit recoveries, and reduces cross terms before multiplying. It uses ordinary reductions in place of the asymptotic packet encoder. This educational configuration has substantial overhead.

Inputs are nonempty 2D matrices (m,k) and (k,n) with matching float32, float16, bfloat16 or int32 types. The panel requires n=4. Half inputs accumulate in float32 and results return to the input dtype. Subtractive cancellation can worsen error. Use small integers for exact comparisons to avoid overflow.

## Limits

Repeated pairs cost O(N² n) for square inputs. This does not implement the growing-width theorem, shared scan codes or Section 3’s short list construction. The proof’s parameters include a digit alphabet of 2³² and at least 16 digits, giving at least 2⁵¹² blocks in the stated narrow-panel construction. The demo scales those parameters down and makes no claim to preserve that bound. Temporary arrays can be large, especially for very wide left matrices. Prefer native MLX matmul for production until measured otherwise.

The NumPy checks passed during development. The local MLX 0.32.5 import failed because Metal was unavailable, so GPU correctness and timing remain unverified.
