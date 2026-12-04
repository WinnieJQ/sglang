# Nemotron-3-Embed on a single Ascend A3

[PR #55005](https://github.com/sgl-project/sglang/pull/55005) at `d0e3811b69aba7f9e0eb9b43feb544f5329200fc`. The model uses packed, bidirectional attention directly on the input keys and values when it receives full, unpadded BF16 encoder sequences with prefix reuse and chunked prefill disabled. Equal-length requests have an independent FP32 mean reduction.

## Accuracy

Both pooling unit tests passed. Native attention and fused infer attention (FIA) both passed the real-checkpoint regression against padded Hugging Face CPU FP32 inference. The two end-to-end tests ran in 66.689 seconds on the A3 host. In two independently restarted FIA services, eight NVIDIA model-card prompts matched the same-checkpoint RTX 5090 reference for all four retrieval queries when batched, reversed and sent individually. The lowest cosine over the 2048-dimensional embeddings was 0.99994552. See [test summaries](tests.txt) and [file checksums](final-files.json).

## HTTP latency

| Implementation | Mixed batch of 8 (ms) | Equal batch of 8 (ms) | Single request (ms) |
|---|---:|---:|---:|
| #55005 at d0e3811b | 33.85 / 33.38 | 34.06 / 33.25 | 24.10 / 23.61 |
| #53400 at 27082fa6 | 34.35 / 34.32 | 36.79 / 36.68 | 24.62 / 24.51 |
| #54791 at c6506670 | 34.25 / 36.06 | 36.63 / 38.04 | 24.46 / 26.17 |

Each cell gives two independent service-start medians. The three implementations ran sequentially on the same A3 in the same software environment using the same local checkpoint. Three warmups preceded 15 timed requests per workload per start. Workloads were interleaved in a seeded order. The equal batch used eight distinct prompts of 130 tokens each. Latency includes the HTTP request and response parsing. These measurements cover eager BF16 encoding with context length 512 and at most eight running requests. They do not measure concurrent throughput, long contexts, graph execution or multi-device inference. Small latency differences can vary across runs. Each JSON file contains the raw samples, score matrices, errors and per-order retrieval results.

## Reproduction

1. Check out the [candidate](https://github.com/WinnieJQ/sglang/commit/d0e3811b69aba7f9e0eb9b43feb544f5329200fc), [first baseline](https://github.com/sgl-project/sglang/pull/53400/commits/27082fa6ee3e8260d79eb6ba623e90924ec8df64), or [second baseline](https://github.com/sgl-project/sglang/pull/54791/commits/c6506670f1b0e2ed13e182bd072a2b536002a15e). Point PYTHONPATH to that checkout's python directory. Use the model nvidia/Nemotron-3-Embed-1B-BF16 at revision c0c9fea93ea424587517f2c59e20db9f1d6bf615.
2. On CUDA generate the reference using the [comparison script](reproduce.py) in cuda mode. On A3, see the [device environment](environment.json) and [A3 setup report](../a3/REPORT.md). For the measured layout, put the model snapshot in /workspace/pr55005-a3/model and the reference in /workspace/pr55005-a3/cuda-reference.npz.
3. Start the service for each checkout using the command below. Run `python measure.py samples.json` in a second shell after the health check passes. Restart and repeat for the second sample file.
4. From the candidate checkout run `python test/registered/unit/models/test_nemotron3_mean_pooling.py` and `python test/registered/npu/accuracy/test_npu_nemotron3_embedding.py`. The latter runs both attention modes against the independent FP32 reference.

```sh
ASCEND_USE_FIA=1 ASCEND_USE_FA=0 OMP_NUM_THREADS=4 python -m sglang.launch_server \
  --model-path /workspace/pr55005-a3/model --served-model-name nvidia/Nemotron-3-Embed-1B-BF16 \
  --device npu --attention-backend ascend --dtype bfloat16 --context-length 512 \
  --mem-fraction-static 0.55 --max-running-requests 8 --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph --enable-tokenizer-batch-encode --host 127.0.0.1 --port 30351
```

![Model adaptation session](../skill-session.png)
