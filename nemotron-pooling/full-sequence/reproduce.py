"""Run the published retrieval example and compare SGLang to full CUDA embeddings."""
import argparse
import ast
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

MODEL = "nvidia/Nemotron-3-Embed-1B-BF16"
REVISION = "c0c9fea93ea424587517f2c59e20db9f1d6bf615"
CARD_SHA = "6e811480c966ca54fca9a5cbd0e5ae60df15244bfc70bb9db155c2b92fa23f8e"
UPSTREAM = "75b5144d5786caea38da4dd38780c9bb11126ce1"


def load_example(path):
    raw = path.read_bytes() if path else urllib.request.urlopen(
        f"https://huggingface.co/{MODEL}/raw/{REVISION}/README.md", timeout=60
    ).read()
    if hashlib.sha256(raw).hexdigest() != CARD_SHA:
        raise ValueError("Use the unmodified README.md from the pinned model revision")
    section = raw.decode().split("\n### Transformers\n", 1)[1]
    tree = ast.parse(section.split("```python\n", 1)[1].split("```", 1)[0])
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"QUERIES", "DOCUMENTS"}:
                values[name] = ast.literal_eval(node.value)
    queries, docs = values["QUERIES"], values["DOCUMENTS"]
    table = section.split("Transformers Expected Output</summary>", 1)[1].split("```text", 1)[1].split("```", 1)[0]
    published = np.array([line.split()[1:] for line in table.splitlines()
                          if re.match(r"^q\[\d+\]", line)], dtype=np.float32)
    assert len(queries) == len(docs) == 4 and published.shape == (4, 4)
    return ["query: " + q for q in queries] + ["passage: " + d for d in docs], published


def summarize(vectors, published):
    if vectors.shape != (8, 2048) or not np.isfinite(vectors).all():
        raise ValueError("Expected eight finite 2048-dimensional embeddings")
    scores = vectors[:4] @ vectors[4:].T
    return {
        "score_matrix": scores.tolist(),
        "max_abs_vs_nvidia_published": float(np.abs(scores - published).max()),
        "top1": scores.argmax(axis=1).tolist(),
        "max_unit_norm_error": float(np.abs(np.linalg.norm(vectors, axis=1) - 1).max()),
    }


def run_reference(args, texts):
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required for the acceptance reference")
    opts = {} if args.model_dir else {"revision": REVISION}
    model_id = args.model_dir or MODEL
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right", **opts)
    model = AutoModel.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa", **opts
    ).to("cuda").eval()
    if model.config.is_causal or model.config.hidden_size != 2048:
        raise ValueError("Unexpected checkpoint configuration")
    tokens = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
    mask = tokens.attention_mask.bool()
    with torch.inference_mode():
        hidden = model(**tokens, use_cache=False).last_hidden_state.float()
        mean = hidden.masked_fill(~mask[..., None], 0).sum(1) / mask.sum(1, keepdim=True)
        vectors = F.normalize(mean, dim=-1).cpu().numpy()
    return vectors, {"reference_device": torch.cuda.get_device_name(0),
                     "torch": str(torch.__version__), "cuda": torch.version.cuda,
                     "transformers": transformers.__version__, "attention": "sdpa",
                     "token_lengths": mask.sum(1).tolist(), "pooling": "masked FP32 mean + L2"}


def encode_server(args, prompts):
    payload = json.dumps({"model": args.served_model, "input": prompts,
                          "encoding_format": "float"}).encode()
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/embeddings", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        data = sorted(json.load(response)["data"], key=lambda x: x["index"])
    if [item["index"] for item in data] != list(range(len(prompts))):
        raise ValueError("Missing or duplicate embedding indices")
    vectors = np.asarray([item["embedding"] for item in data], dtype=np.float32)
    if vectors.shape != (len(prompts), 2048) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding shape or non-finite response")
    return vectors


def min_cosine(x, y):
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    if np.any(denom == 0):
        return 0.0
    return float(((x * y).sum(axis=1) / denom).min())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cuda", "compare"])
    parser.add_argument("--card", type=Path, help="Pinned NVIDIA model card, optional offline copy")
    parser.add_argument("--model-dir", help="Local snapshot of the pinned revision for CUDA")
    parser.add_argument("--reference", required=True, type=Path, help="CUDA .npz, written or read")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--served-model", default=MODEL)
    args = parser.parse_args()
    texts, published = load_example(args.card)
    report = {"model": MODEL, "model_revision": REVISION, "upstream_base": UPSTREAM,
              "nvidia_published": published.tolist(), "mode": args.mode}
    if args.mode == "cuda":
        vectors, env = run_reference(args, texts)
        report.update(env, **summarize(vectors, published))
        with args.reference.open("wb") as out:
            np.savez_compressed(out, vectors=vectors, model_revision=REVISION, card_sha256=CARD_SHA)
        passed = (report["max_unit_norm_error"] < 1e-4 and report["top1"] == [0, 1, 2, 3]
                  and report["max_abs_vs_nvidia_published"] <= 0.02)
    else:
        with np.load(args.reference, allow_pickle=False) as ref:
            if ref["model_revision"].item() != REVISION or ref["card_sha256"].item() != CARD_SHA:
                raise ValueError("Mismatched CUDA reference provenance")
            golden = ref["vectors"]
        golden_scores = np.array(summarize(golden, published)["score_matrix"])
        batched = encode_server(args, texts)
        reverse = encode_server(args, list(reversed(texts)))[::-1]
        singles = np.vstack([encode_server(args, [text]) for text in texts])
        passed = True
        for label, actual in (("packed", batched), ("reversed", reverse), ("singleton", singles)):
            scores = summarize(actual, published)
            scores["min_cosine_vs_cuda"] = min_cosine(actual, golden)
            scores["embedding_max_abs_vs_cuda"] = float(np.abs(actual - golden).max())
            scores["score_matrix_max_abs_vs_cuda"] = float(
                np.abs(np.asarray(scores["score_matrix"]) - golden_scores).max()
            )
            scores["min_cosine_vs_singleton"] = min_cosine(actual, singles)
            report[label] = scores
            passed &= (scores["min_cosine_vs_cuda"] >= 0.999 and scores["min_cosine_vs_singleton"] >= 0.999
                       and scores["max_unit_norm_error"] < 1e-4 and scores["top1"] == [0, 1, 2, 3]
                       and scores["max_abs_vs_nvidia_published"] <= 0.02)
    report["passed"] = bool(passed)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.report.read_text(encoding="utf-8"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
