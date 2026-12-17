# Two-column matmul on Apple M4 Pro

Measured 2026-12-17 at `48253d0` on macOS 27.2 (26B5101f), 20 GPU cores, 48 GiB unified memory. Both runners used MLX 0.32.5 from the same Python wheel. Each ran five times in alternating order, with 31 timed calls per method and case per run.

Times are medians of the five run medians in milliseconds. Speedup is the median of five **within-run** ratios (MLX wall time divided by candidate wall time), so it can differ from dividing the displayed times. Parentheses count runs faster than MLX. Compare methods within each runner because the inputs, reductions and allocation behavior differ.

| Runner | Type | N | MLX ms | Pair ms | Pair speedup | Direct ms | Direct speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| native | FP16 | 512 | 0.433 | 0.408 | 1.11× (5/5) | 0.287 | 1.34× (5/5) |
| native | FP16 | 1024 | 0.521 | 0.350 | 1.31× (5/5) | 0.296 | 1.53× (5/5) |
| native | FP16 | 2048 | 0.429 | 0.421 | 0.94× (1/5) | 0.337 | 1.31× (5/5) |
| native | FP16 | 4096 | 0.634 | 0.929 | 0.69× (0/5) | 0.467 | 1.26× (5/5) |
| native | FP16 | 8192 | 1.375 | 3.291 | 0.43× (0/5) | 1.126 | 1.26× (5/5) |
| native | FP32 | 512 | 0.242 | 0.184 | 1.23× (5/5) | 0.182 | 1.24× (5/5) |
| native | FP32 | 1024 | 0.221 | 0.202 | 1.10× (5/5) | 0.175 | 1.22× (5/5) |
| native | FP32 | 2048 | 0.356 | 0.328 | 1.14× (4/5) | 0.262 | 1.30× (5/5) |
| native | FP32 | 4096 | 0.764 | 0.746 | 0.99× (2/5) | 0.606 | 1.31× (5/5) |
| native | FP32 | 8192 | 2.356 | 3.071 | 0.77× (0/5) | 1.809 | 1.37× (5/5) |
| python | FP16 | 512 | 0.296 | 0.391 | 0.86× (0/5) | 0.349 | 0.92× (2/5) |
| python | FP16 | 1024 | 0.441 | 0.520 | 0.85× (0/5) | 0.421 | 0.96× (2/5) |
| python | FP16 | 2048 | 0.582 | 0.982 | 0.71× (0/5) | 0.667 | 0.97× (0/5) |
| python | FP16 | 4096 | 0.942 | 1.925 | 0.47× (0/5) | 0.746 | 1.14× (4/5) |
| python | FP16 | 8192 | 2.908 | 8.207 | 0.37× (0/5) | 1.942 | 1.33× (5/5) |
| python | FP32 | 512 | 0.251 | 0.273 | 0.95× (1/5) | 0.215 | 1.13× (4/5) |
| python | FP32 | 1024 | 0.266 | 0.300 | 0.87× (0/5) | 0.231 | 1.15× (4/5) |
| python | FP32 | 2048 | 0.331 | 0.467 | 0.74× (0/5) | 0.298 | 1.04× (4/5) |
| python | FP32 | 4096 | 0.797 | 0.988 | 0.75× (0/5) | 0.598 | 1.24× (5/5) |
| python | FP32 | 8192 | 2.989 | 5.119 | 0.58× (0/5) | 1.857 | 1.38× (5/5) |

All accuracy checks passed. Maximum absolute errors across methods were 4.89e-4 (FP16) and 2.59e-6 (FP32) against the native CPU double reference, and 1.43e-3 and 9.54e-6 against Python's FP32 MLX reference.

## MLX-LM compatibility

On the same M4 Pro, MLX-LM 0.31.3 with MLX 0.32.0 ran two 4-bit mlx-community checkpoints. For each batch size (1 and 2), the test created a fresh prompt cache, processed eight copies of token ID 1 per sequence, then passed one more token per sequence with that cache. A Python wrapper counted calls to `mx.quantized_matmul` and recorded input shapes and quantization settings. All eight forward passes produced finite logits.

| Model | Calls per forward pass | Input width (calls) | Calls supported by these kernels |
|---|---:|---|---:|
| Qwen3.5-2B-4bit | 187 | 2048 (163), 6144 (24) | 0 |
| Qwen3.5-4B-4bit | 249 | 2560 (185), 4096 (32), 9216 (32) | 0 |

Every counted call used BF16 activations and 4-bit weights in groups of 64. Activations had shape `[batch, tokens, width]`. A cached step for two sequences gives two vectors that could share weight reads. The current kernels require matching dense FP16 or FP32 inputs. Two successive tokens in a single chat also depend on each other, so ordinary decoding cannot process them together this way.

These counts describe Python calls, not GPU dispatches or time spent. To test the idea for two concurrent chats, a kernel would need to read packed weights directly and beat MLX's quantized operation on these shapes. Measure both total tokens per second and per-chat latency after integration.

## Reproduce

From the repository root, run the following once per repetition with a distinct output name. The native CSV files contain medians and errors. The Python JSON files also contain individual samples. The separate [Homebrew MLX 0.24.0 run](native-0.24.0.csv) is excluded from the table.

```sh
uv run --no-project --with mlx==0.32.5 python bench_metal.py --output results.json
prefix=$(uv run --no-project --with mlx==0.32.5 python -c 'import mlx.core as mx, pathlib; print(pathlib.Path(mx.__file__).parent)')
make -s -B -C native MLX_ROOT="$prefix" run > results.csv
```

## Array examples

One separate run of each [array example](../../README.md#array-reference-on-apple-silicon) used FP32 and ten timed calls per method. At N = 2048 and width 2, MLX took 0.2906 ms and pairs took 2.2463 ms. At N = 128 and width 4, MLX took 0.2310 ms, pairs 0.4675 ms and digits 5.0095 ms.
