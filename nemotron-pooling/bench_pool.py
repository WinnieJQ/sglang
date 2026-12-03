"""Compare the pooling code from two SGLang source trees on identical tensors."""
import argparse
import ast
import json
import platform
import statistics
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn

def load_pooler(root):
    # Isolate the actual pooler classes from server imports (works on Windows).
    ns = dict(torch=torch, nn=nn, dataclass=dataclass, IntEnum=IntEnum,
              Optional=Optional, ForwardBatch=object, _disable_normalize_embedding=lambda: False)
    for suffix, names in [
        ("layers/pooler.py", {"EmbeddingPoolerOutput", "PoolingType", "pool_hidden_states", "Pooler"}),
        ("models/nemotron3_embedding.py", {"_FP32Pooler"}),
    ]:
        path = root / "python/sglang/srt" / suffix
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [node for node in tree.body if getattr(node, "name", "") in names]
        exec(compile(tree, str(path), "exec"), ns)
    return ns["_FP32Pooler"](ns["PoolingType"].MEAN, True)

def get_states(model_dir, device):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to(device).eval()
    texts = ["query: freshwater tides", "query: maritime routes",
             "passage: Boats return to shore during the morning tide."]
    tokens = tok(texts, padding=True, return_tensors="pt").to(device)
    states = model(**tokens, use_cache=False).last_hidden_state
    return [row[mask.bool()].clone() for row, mask in zip(states, tokens.attention_mask)]

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["baseline", "candidate", "model", "output"]:
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", choices=["cuda", "npu"], default="cuda")
    args = parser.parse_args()
    device = args.device
    if device == "npu":
        import torch_npu
    runtime = getattr(torch, device)
    models = [load_pooler(args.baseline), load_pooler(args.candidate)]
    states = get_states(args.model, device)
    torch.manual_seed(1469)
    results = []
    for name, rows, timed in [
        ("checkpoint_single", states[:1], False),
        ("checkpoint_equal", [row[:min(map(len, states[:2]))] for row in states[:2]], False),
        ("checkpoint_mixed", states, False),
        ("bench_ragged", [torch.randn(t,2048,device=device,dtype=torch.bfloat16) for t in (19,22,18,13,65,41,61,97)], True),
    ] + [(f"bench_{b}x{t}", [torch.randn(t,2048,device=device,dtype=torch.bfloat16) for _ in range(b)], True)
         for b,t in [(1,32),(1,512),(1,4096),(8,128),(8,512)]]:
        lengths = [len(x) for x in rows]
        valid = torch.cat(rows)
        # Set tail padding to NaN so accidentally including it cannot pass.
        hidden = torch.cat([valid, torch.full_like(valid[:1], float('nan'))])
        ref = nn.functional.normalize(torch.stack([x.cpu().double().mean(0) for x in rows]), dim=-1).float().to(device)
        fb = SimpleNamespace(extend_seq_lens_cpu=lengths,
                             extend_seq_lens=torch.tensor(lengths,device=device),dimensions=None)
        def run(i):
            return models[i](hidden,fb).embeddings
        outputs = [run(i) for i in range(2)]
        for out in outputs:
            torch.testing.assert_close(out,ref,rtol=2e-4,atol=2e-5)
        rec = dict(case=name,lengths=lengths, max_abs_vs_fp64=[(x-ref).abs().max().item() for x in outputs])
        if timed:
            samples = [[],[]]
            for _ in range(15):
                for i in (0,1): run(i)
            runtime.synchronize()
            for k in range(11):
                for i in (k%2,1-k%2):
                    a,b=runtime.Event(enable_timing=True),runtime.Event(enable_timing=True)
                    a.record()
                    for _ in range(40): run(i)
                    b.record(); b.synchronize()
                    samples[i].append(1000*a.elapsed_time(b)/40)
            rec["device_median_us"] = [statistics.median(s) for s in samples]
            rec["device_samples_us"] = samples
            peak = []
            for i in (0,1):
                runtime.synchronize()
                start=runtime.memory_allocated()
                runtime.reset_peak_memory_stats()
                run(i)
                runtime.synchronize()
                peak.append(runtime.max_memory_allocated()-start)
            rec["temporary_peak_bytes"]=peak
        results.append(rec)
    args.output.write_text(json.dumps(dict(device=runtime.get_device_name(0),torch=str(torch.__version__),
            os=platform.system(),results=results),indent=2))
if __name__=="__main__": main()
