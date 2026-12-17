# Thin matrix multiplication on MLX

Research implementation of two finite constructions from [Przemysław Uznański’s paper](https://github.com/izulin/thinmatmul/blob/main/main.pdf). Includes native Metal and MLX array implementations.

## M4 Pro results

For N×N times N×2 on a 20-core Apple M4 Pro GPU, **direct beat MLX in all 50 native comparisons**. Median speedups ranged from 1.22× to 1.53× across sizes and precisions. In Python, direct won at every FP32 size by median speedup, but MLX was faster for FP16 through N = 2048.

![Four charts of speedup by matrix size. Native direct stays above MLX for both precisions. Python direct crosses 1× at 4096 for FP16. Pair trails MLX at 8192 in all four charts.](benchmarks/m4-pro/speedup.png)

Above the dashed 1× line, the kernel finishes faster than MLX. Each point shows the median speedup over five runs. The table counts individual wins across five sizes, two precisions and five runs.

| Runner | Kernel | Wins vs MLX | Median speedup range |
|---|---|---:|---:|
| Native | Direct | **50/50** | **1.22×–1.53×** |
| Native | Pair | 27/50 | 0.43×–1.31× |
| Python | Direct | **35/50** | **0.92×–1.38×** |
| Python | Pair | 1/50 | 0.37×–0.95× |

The paired construction saves 15.6% of the tile multiplications. It beat native MLX consistently at N = 512 and 1024, but lost at N = 8192 in both precisions. At that size, pair writes 16 MiB of FP32 partials for a second dispatch to reduce. Direct writes the two results per row in one pass.

See the [full comparison and measurements](benchmarks/m4-pro/) for MLX 0.32.5. These are synchronized call times on one machine. The native Metal paths reuse output buffers, so the results include differences in allocation and submission costs.

### Does this speed up local MLX-LM generation?

No. MLX-LM does not call these kernels. The 1.22×–1.53× result measures one dense matrix operation with exactly two input vectors. In [local Qwen3.5 tests](benchmarks/m4-pro/#mlx-lm-compatibility), decoding one token for one chat supplied one vector per projection. Batching two chats supplied two vectors, but both models used packed 4-bit weights and BF16 activations. Neither kernel supports that combination. No tokens-per-second gain was measured.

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

Both MLX 0.24.0 and 0.32.5 passed the native GPU accuracy checks at all ten size and precision combinations.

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

Both kernel bodies compiled offline for half and float and passed the MLX JIT accuracy checks on the M4 Pro. The independent NumPy tile model passed basis and multi-tile tests.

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

The array reference tests passed with NumPy and MLX 0.32.5. Both array examples above ran slower than MLX matmul on the M4 Pro.
