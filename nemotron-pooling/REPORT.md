# Nemotron-3-Embed FP32 pooling on Ascend and CUDA

The candidate reduces each equal-length request independently in FP32, including a singleton. It excludes trailing scheduler padding before the reduction. This avoids a batch-wide cumulative sum and cancellation between adjacent requests. Mixed-length batches and batches with only device-side length metadata use the existing implementation.

## Same-device comparison

The baseline is the actual pooling code from [sgl-project/sglang#54791 at c650667](https://github.com/sgl-project/sglang/pull/54791/commits/c6506670f1b0e2ed13e182bd072a2b536002a15e). Both pooling source files are byte-identical to the files at upstream base 303484f. The candidate is [f6d22a5](https://github.com/WinnieJQ/sglang/commit/f6d22a59f528875fd9abf0de0f401a7141e67ad9). The two implementations ran on identical in-memory tensors on each device. The table gives median microseconds for pooling including L2 normalization. It does not measure the transformer or HTTP throughput.

| Requests × tokens | A2 baseline | A2 candidate | RTX 5090 baseline | RTX 5090 candidate |
|---|---:|---:|---:|---:|
| 1 × 32 | 395.41 | 139.60 | 116.80 | 38.06 |
| 1 × 512 | 392.14 | 140.22 | 169.00 | 60.69 |
| 1 × 4096 | 728.67 | 134.59 | 627.37 | 70.34 |
| 8 × 128 | 419.57 | 135.42 | 218.72 | 59.90 |
| 8 × 512 | 768.70 | 137.47 | 631.35 | 37.42 |
| 8 mixed, lengths 13–97 | 464.10 | 464.82 | 137.17 | 141.35 |

HiDevLab Ascend910B3 A2 vNPU, CANN 9.2.2, PyTorch/torch-npu 2.13.0. RTX 5090, Windows, PyTorch 2.12.0+cu132. Warm-up used 15 calls per version, followed by 11 alternating pairs of 40 eager calls. Synchronized device-event times include gaps between eager launches. Timing inputs were seeded BF16 tensors with 2048 features. Real-checkpoint hidden states were checked separately for singleton, equal-length and mixed batches against independent CPU FP64 per-request reductions. The maximum component error on these checkpoint cases was 7.46e-9 on either device. The synthetic cancellation regression in the PR fails on the baseline and passes on the candidate. The equal-length change does not address cancellation in the mixed-length fallback.

[All A2 measurements](pool-a2-metrics.json) · [All CUDA measurements](metrics-final.json) · [Benchmark script](bench_pool.py)

## Model accuracy

The HiDevLab A2 also served nvidia/Nemotron-3-Embed-1B-BF16 through SGLang's native Ascend attention backend with FIA and FA disabled. We used checkpoint c0c9fea93ea424587517f2c59e20db9f1d6bf615. The end-to-end service used a checkout of upstream 75b5144 with only the two candidate pooling files overlaid. The two original pooling source files were identical at the PR base and the service base. The GPU reference used the same weights on RTX 5090, BF16 attention, FP32 masked mean and L2 normalization.

| Input order | Min cosine vs RTX 5090, 8 × 2048 | Max absolute difference in 4 × 4 retrieval scores | Top-1 |
|---|---:|---:|---:|
| Mixed | 0.999975920 | 0.000497878 | 4/4 |
| Reversed | 0.999975920 | 0.000497878 | 4/4 |
| Singleton requests | 0.999976039 | 0.000497878 | 4/4 |

This run covers the pooling contribution. The accelerated encoder-attention fix is tracked separately in [#54791](https://github.com/sgl-project/sglang/pull/54791). The same pooling contribution subsequently passed on Ascend A3 at the exact PR head. [A3 results and reproduction](a3/REPORT.md). Upstream merge is pending for [Ascend/sglang#1469](https://github.com/Ascend/sglang/issues/1469).

[A2 service results, including full matrices](pool-a2-native-accuracy.json) · [RTX 5090 results](cuda-report.json) · [Reference vectors](cuda-reference.npz) · [Accuracy comparison script](reproduce.py)

## Reproduce

Use separate checkouts for baseline and candidate and a local snapshot of the pinned model. Run the pooling benchmark in a PyTorch/Transformers environment with the appropriate accelerator backend.

```bash
python bench_pool.py --baseline /path/to/baseline --candidate /path/to/candidate --model /path/to/model --device npu --output npu.json
python bench_pool.py --baseline /path/to/baseline --candidate /path/to/candidate --model /path/to/model --device cuda --output cuda.json
```

From a compatible candidate SGLang environment, run these tests in the checkout. The standalone test uses Hugging Face's padding mask to build its CPU FP32 reference.

```bash
python test/registered/unit/models/test_nemotron3_mean_pooling.py
python test/registered/npu/accuracy/test_npu_nemotron3_embedding.py
```

To reproduce the HTTP comparison on NPU, start the model with the settings below and run the client from a second terminal. The snapshot directory must contain the original model card. The included CUDA reference can also be regenerated with the cuda command.

```bash
ASCEND_USE_FIA=0 ASCEND_USE_FA=0 python -m sglang.launch_server \
  --model-path /path/to/model --served-model-name nvidia/Nemotron-3-Embed-1B-BF16 \
  --device npu --attention-backend ascend --dtype bfloat16 --context-length 512 \
  --mem-fraction-static 0.55 --max-running-requests 8 --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --enable-tokenizer-batch-encode --host 127.0.0.1 --port 30000
python reproduce.py compare --card /path/to/model/README.md --reference cuda-reference.npz \
  --url http://127.0.0.1:30000 --report result.json
python reproduce.py cuda --model-dir /path/to/model --card /path/to/model/README.md \
  --reference rerun-reference.npz --report rerun-cuda.json
```

## Adaptation session

The image shows the adaptation skill initialization log and the local workstation device check. Hardware measurements above ran on the remote accelerators.

![sglang-npu-adapter session log](skill-session.png)
