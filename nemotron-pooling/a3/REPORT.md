# Ascend A3 verification of SGLang PR #55005

HiDevLab provisioned a single Ascend A3 NPU. ACL returned `Ascend910_9382`. Both new test files ran from the PR head `f6d22a59f528875fd9abf0de0f401a7141e67ad9`, built on `303484f3da5789f0a405bc8cfc158dff6d3791b8`. The image was CANN 9.2.2 on openEuler. Native Ascend attention was used with FIA and FA disabled.

## Full-model accuracy

The eight model-card inputs used checkpoint `c0c9fea93ea424587517f2c59e20db9f1d6bf615`. Its weight SHA-256 was verified before launch. The HTTP client compared the 2048-dimensional A3 embeddings against the saved RTX 5090 BF16 reference under three request orders. Both paths pool and normalize in FP32.

| Inputs | Minimum cosine vs RTX 5090 | Max absolute retrieval-score difference | Top-1 |
|---|---:|---:|---:|
| packed | 0.999973238 | 0.000701472 | 4/4 |
| reversed | 0.999973238 | 0.000701472 | 4/4 |
| singleton | 0.999946058 | 0.000647195 | 4/4 |

The CPU unit suite and the registered real-checkpoint NPU test both passed. The real-checkpoint test compares against a masked CPU FP32 reference and exercises singleton, equal-length, mixed and reversed batches on A3. [Test summaries](tests.txt) · [Full accuracy matrices](accuracy.json) · [Environment](environment.json)

## Pooling and normalization

Baseline and candidate used the same inputs, process and A3. The baseline pooler is from `c6506670f1b0e2ed13e182bd072a2b536002a15e`. The following medians cover eager pooling plus L2 normalization. End-to-end service latency was not benchmarked.

| Input | Baseline µs | Candidate µs | Speedup |
|---|---:|---:|---:|
| ragged | 323.14 | 320.28 | 1.01× |
| 1x32 | 269.43 | 85.50 | 3.15× |
| 1x512 | 244.89 | 79.10 | 3.10× |
| 1x4096 | 600.69 | 89.57 | 6.71× |
| 8x128 | 288.25 | 85.11 | 3.39× |
| 8x512 | 647.08 | 96.72 | 6.69× |

[Raw timing samples](pooling.json) · [Benchmark script](../bench_pool.py) · [Full-model reproduction steps and GPU reference](../REPORT.md#reproduce)

![Adaptation session](../skill-session.png)
