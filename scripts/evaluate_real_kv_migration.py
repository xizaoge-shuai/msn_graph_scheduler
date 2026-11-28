"""Measure real Qwen KV tensor copies and verify resumed decoding on a second GPU.

Same-host, two resident model replicas. Partial groups measure payload copies
only; full-cache migration also verifies next-token logits. No network,
mobility prediction, or distributed block execution is claimed.
"""
from __future__ import annotations
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache


def sync(*devices):
    for d in devices:
        torch.cuda.synchronize(d)


def transfer(pairs, src, dst):
    sync(src, dst)
    start = time.perf_counter()
    copied = [(k.to(dst, non_blocking=True, copy=True),
               v.to(dst, non_blocking=True, copy=True)) for k, v in pairs]
    sync(src, dst)
    return copied, (time.perf_counter() - start) * 1000


def gpu_snapshot():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,power.draw",
             "--format=csv"], text=True).strip()
    except Exception as e:
        return str(e)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--tokens", nargs="+", type=int, default=[128, 512, 1024, 2048])
    p.add_argument("--groups", nargs="+", type=int, default=[4, 8, 16, 28])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--seed", type=int, default=30007)
    a = p.parse_args()
    if a.repeat < 1 or min(a.batches + a.tokens + a.groups) < 1:
        p.error("Positive configurations required")
    if torch.cuda.device_count() < 2:
        p.error("Two visible CUDA devices required")
    if a.output.exists():
        p.error("Use a fresh output directory")
    a.output.mkdir(parents=True)
    src, dst = torch.device("cuda:0"), torch.device("cuda:1")
    before = gpu_snapshot()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    models = [AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, local_files_only=True,
        low_cpu_mem_usage=True).to(d).eval() for d in (src, dst)]
    cfg = models[0].config
    n_layers = int(cfg.num_hidden_layers)
    if max(a.groups) > n_layers or n_layers not in a.groups:
        p.error("Groups must include the full model and not exceed its layer count")
    head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
    bytes_per_token_layer = 2 * cfg.num_key_value_heads * head_dim * 2
    meta = dict(model=a.model, dtype="bfloat16", torch=torch.__version__,
                transformers=transformers.__version__,
                gpu0=torch.cuda.get_device_name(src), gpu1=torch.cuda.get_device_name(dst),
                p2p_capable=bool(torch.cuda.can_device_access_peer(0, 1)),
                cuda_visible_devices=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
                layers=n_layers, kv_bytes_per_token_layer=bytes_per_token_layer,
                seed=a.seed, repeat=a.repeat, gpu_before=before,
                scope="same_host_cuda_tensor_copy_two_model_replicas")
    (a.output/"metadata.json").write_text(json.dumps(meta, indent=2))
    copy_fields = ["batch", "tokens", "group", "repeat", "payload_bytes",
                   "copy_ms", "effective_gb_s"]
    verify_fields = ["batch", "tokens", "layers", "payload_bytes",
                     "restore_ms", "local_decode_ms", "remote_decode_ms",
                     "max_abs_logit_diff", "top1_match_fraction", "logits_close",
                     "cache_tokens_after"]
    with (a.output/"copy.csv").open("w", newline="") as cf, \
         (a.output/"verify.csv").open("w", newline="") as vf:
        cw, vw = csv.DictWriter(cf, fieldnames=copy_fields), csv.DictWriter(vf, fieldnames=verify_fields)
        cw.writeheader()
        vw.writeheader()
        for b in a.batches:
            for t in a.tokens:
                x = torch.randint(0, cfg.vocab_size, (b, t), device=src)
                out = models[0](input_ids=x, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                next_token = out.logits[:, -1:].argmax(-1)
                del out
                pairs = [(layer.keys, layer.values) for layer in cache.layers]
                assert len(pairs) == n_layers
                for k, v in pairs:
                    assert k.shape == v.shape and k.shape[-2] == t
                    assert k.device == src and v.device == src
                for g in a.groups:
                    subset = pairs[:g]
                    nbytes = sum(z.numel() * z.element_size() for pair in subset for z in pair)
                    assert nbytes == b * t * g * bytes_per_token_layer
                    warm, _ = transfer(subset, src, dst)
                    del warm
                    for rep in range(a.repeat):
                        copied, ms = transfer(subset, src, dst)
                        cw.writerow(dict(batch=b, tokens=t, group=g, repeat=rep,
                                         payload_bytes=nbytes, copy_ms=ms,
                                         effective_gb_s=nbytes / ms / 1e6))
                        cf.flush()
                        del copied
                # An independent full copy for reconstruction/continuation.
                copied, _ = transfer(pairs, src, dst)
                sync(dst)
                start = time.perf_counter()
                migrated = DynamicCache()
                for i, (k, v) in enumerate(copied):
                    migrated.update(k, v, i)
                sync(dst)
                restore_ms = (time.perf_counter() - start) * 1000
                assert migrated.get_seq_length() == t
                for (k, v), layer in zip(pairs, migrated.layers):
                    assert torch.equal(k, layer.keys.to(src))
                    assert torch.equal(v, layer.values.to(src))
                del copied
                remote_token = next_token.to(dst)
                # Warm both replica execution paths using throwaway short caches.
                for model, d in zip(models, (src, dst)):
                    warm = model(input_ids=torch.ones((1, 8), dtype=torch.long, device=d),
                                 use_cache=True, logits_to_keep=1)
                    warm2 = model(input_ids=torch.ones((1, 1), dtype=torch.long, device=d),
                                  past_key_values=warm.past_key_values, use_cache=True,
                                  logits_to_keep=1)
                    del warm, warm2
                sync(src, dst)
                start = time.perf_counter()
                local = models[0](input_ids=next_token, past_key_values=cache,
                                  use_cache=True, logits_to_keep=1)
                sync(src)
                local_ms = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                remote = models[1](input_ids=remote_token, past_key_values=migrated,
                                   use_cache=True, logits_to_keep=1)
                sync(dst)
                remote_ms = (time.perf_counter() - start) * 1000
                l, r = local.logits.float().cpu(), remote.logits.float().cpu()
                close = bool(torch.allclose(l, r, atol=0.125, rtol=0.02))
                top1 = float((l.argmax(-1) == r.argmax(-1)).float().mean())
                length = remote.past_key_values.get_seq_length()
                row = dict(batch=b, tokens=t, layers=n_layers,
                           payload_bytes=b*t*n_layers*bytes_per_token_layer,
                           restore_ms=restore_ms, local_decode_ms=local_ms,
                           remote_decode_ms=remote_ms,
                           max_abs_logit_diff=float((l-r).abs().max()),
                           top1_match_fraction=top1, logits_close=close,
                           cache_tokens_after=length)
                vw.writerow(row)
                vf.flush()
                print(row, flush=True)
                assert length == t+1 and close and top1 == 1.0, "Continuation mismatch"
                del local, remote, migrated, cache, pairs, subset, k, v, layer, x, next_token, remote_token
    meta["gpu_after"] = gpu_snapshot()
    (a.output/"metadata.json").write_text(json.dumps(meta, indent=2))
    print("KV MIGRATION CHECK: PASS", flush=True)


if __name__ == "__main__":
    main()
