"""Real single-GPU Qwen compute validation using existing batchers and LB mapping.

This is a compute-only replay, not physical distributed block placement or KV
migration. Random token IDs and a decode cap define a controlled workload.
Network, mobility, and mapping latency are NOT added to the serving clock.
Derived from the 2026-08-17 temporary real-Qwen baseline runner.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_batchers as base
from msn_scheduler.batching import (
    FixedSizeBatcher, NodeConditionedDPBatcher,
    SequentialGreedyBatcher, SingleRequestBatcher,
)
from msn_scheduler.config import load_config
from msn_scheduler.env import SchedulingEnv
from msn_scheduler.profiles import ModelProfile, ProfileTable
from msn_scheduler.synthetic import make_request_queue, make_synthetic_infrastructure


class RealQwenExecutor:
    def __init__(self, model_path, device, dtype, decode_cap):
        self.device = torch.device(device)
        self.decode_cap = decode_cap
        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.vocab_size = int(cfg.vocab_size)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=getattr(torch, dtype),
            low_cpu_mem_usage=True, local_files_only=True,
        ).to(self.device).eval()
        print("Loaded:", torch.cuda.get_device_name(self.device), flush=True)
        x = torch.randint(0, self.vocab_size, (1, 128), device=self.device)
        with torch.inference_mode():
            for _ in range(2):
                out = self.model(input_ids=x, use_cache=True)
                del out
        self.sync()
        del x
        torch.cuda.empty_cache()

    def sync(self):
        torch.cuda.synchronize(self.device)

    def execute(self, requests):
        b = len(requests)
        input_len = max(int(r.input_tokens) for r in requests)
        output_len = min(self.decode_cap,
                         max(int(r.expected_output_tokens) for r in requests))
        input_ids = torch.randint(0, self.vocab_size, (b, input_len),
                                  device=self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.sync()
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model(input_ids=input_ids, use_cache=True)
        self.sync()
        prefill = (time.perf_counter() - start) * 1000
        past = out.past_key_values
        del out
        next_token = torch.randint(0, self.vocab_size, (b, 1), device=self.device)
        self.sync()
        start = time.perf_counter()
        with torch.inference_mode():
            for _ in range(output_len):
                out = self.model(input_ids=next_token, past_key_values=past,
                                 use_cache=True)
                past = out.past_key_values
                del out
        self.sync()
        decode = (time.perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(self.device) / 1024**3
        del input_ids, next_token, past
        torch.cuda.empty_cache()
        return prefill, decode, peak, output_len


def run_episode(cfg, profile, batcher, infra, queue, executor, args):
    future = sorted(queue, key=lambda r: r.arrival_ms)
    if not future:
        raise ValueError("Empty request queue")
    pending, cursor = [], 0
    now = float(future[0].arrival_ms)
    served, failures = 0, 0
    sizes, latencies, prefill, decode, service, peak, steps = (
        [], [], [], [], [], [], []
    )
    while len(sizes) < args.max_batches:
        while cursor < len(future) and future[cursor].arrival_ms <= now + 1e-9:
            pending.append(future[cursor])
            cursor += 1
        if not pending:
            if cursor >= len(future):
                break
            now = max(now, float(future[cursor].arrival_ms))
            continue
        env = SchedulingEnv(cfg, profile, batcher)
        try:
            base.run_one_mapping(env=env, infra=infra, queue=pending,
                                 now_ms=now, max_steps=args.max_steps, agent=None)
        except RuntimeError as exc:
            print("MAPPING_FAILURE:", exc, flush=True)
            pending.pop(0)
            failures += 1
            continue
        if env.batch is None or not env.batch.requests:
            raise RuntimeError("Mapping did not select a nonempty batch")
        selected = list(env.batch.requests)
        ids = {r.request_id for r in selected}
        if len(ids) != len(selected) or not ids <= {r.request_id for r in pending}:
            raise RuntimeError("Invalid selected request IDs")
        p, d, m, n = executor.execute(selected)
        now += p + d
        latencies.extend(now - float(r.arrival_ms) for r in selected)
        pending = [r for r in pending if r.request_id not in ids]
        served += len(selected)
        sizes.append(len(selected))
        prefill.append(p)
        decode.append(d)
        service.append(p + d)
        peak.append(m)
        steps.append(n)
    total = len(future)
    mean = lambda x: float(np.mean(x)) if x else float("nan")
    return dict(
        total_requests=total, served_requests=served,
        dropped_requests=total-served, mapping_failures=failures,
        completion_ratio=served/total, batches=len(sizes),
        mean_batch_size=mean(sizes), avg_e2e_ms=mean(latencies),
        p95_e2e_ms=float(np.quantile(latencies, .95)) if latencies else float("nan"),
        throughput_rps=served/max(now/1000, 1e-9),
        mean_real_prefill_ms=mean(prefill), mean_real_decode_ms=mean(decode),
        mean_real_service_ms=mean(service),
        peak_cuda_memory_gb=max(peak) if peak else float("nan"),
        mean_decode_steps=mean(steps),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_online_cpu.yaml")
    parser.add_argument("--profile-csv", required=True)
    parser.add_argument("--request-trace", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--methods", nargs="+",
                        choices=["no_batch", "fixed_4", "sequential_greedy", "node_dp"],
                        default=["no_batch", "fixed_4", "sequential_greedy"])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--arrival-rate-rps", type=float, required=True)
    parser.add_argument("--max-requests", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--max-batches", type=int, default=256)
    parser.add_argument("--decode-cap", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if min(args.episodes, args.max_requests, args.max_steps, args.max_batches,
           args.decode_cap, args.arrival_rate_rps) <= 0:
        parser.error("Run sizes, decode cap and arrival rate must be positive")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Duplicate method")
    out = Path(args.output)
    if out.exists():
        parser.error(f"Output already exists: {out}; use a fresh path")
    cfg = load_config(args.config)
    # Historical q100 setup. Leave the original scheduling parameters intact.
    cfg["requests"]["queue_size"] = max(100, args.max_requests)
    cfg["requests"]["window_size"] = 16
    cfg["batching"]["max_batch_size"] = 8
    model = ModelProfile(**{k: cfg["model"][k] for k in (
        "num_blocks", "hidden_size", "bytes_per_element",
        "block_parameter_gb", "kv_bytes_per_token_per_block")})
    measured = pd.read_csv(args.profile_csv)
    if "tokens" not in measured.columns and "token_length" in measured.columns:
        measured = measured.rename(columns={"token_length": "tokens"})
    need = {"node_type", "phase", "batch_size", "tokens", "group_size", "latency_ms"}
    if not need <= set(measured.columns) or measured.empty:
        raise ValueError(f"Invalid profile CSV; missing {need-set(measured.columns)}")
    profile = ProfileTable(model=model, measured=measured)
    pool = pd.read_csv(args.request_trace)
    executor = RealQwenExecutor(args.model, args.device, args.dtype, args.decode_cap)
    factories = dict(
        no_batch=lambda: SingleRequestBatcher(cfg, profile),
        fixed_4=lambda: FixedSizeBatcher(cfg, profile, 4),
        sequential_greedy=lambda: SequentialGreedyBatcher(cfg, profile),
        node_dp=lambda: NodeConditionedDPBatcher(cfg, profile),
    )
    rows = []
    for method in args.methods:
        for episode in range(args.episodes):
            seed = int(cfg["seed"]) + 30000 + episode
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            infra = make_synthetic_infrastructure(cfg, rng)
            queue = make_request_queue(cfg, rng, request_pool=pool)[:args.max_requests]
            queue = base.assign_poisson_arrivals(queue, rng, args.arrival_rate_rps)
            if len(queue) != args.max_requests:
                raise RuntimeError(f"Expected {args.max_requests} requests, got {len(queue)}")
            print(f"RUN method={method} episode={episode} seed={seed} requests={len(queue)}",
                  flush=True)
            metrics = run_episode(cfg, profile, factories[method](), infra, queue,
                                  executor, args)
            row = dict(method=method, episode=episode, seed=seed,
                       arrival_rate_rps=args.arrival_rate_rps,
                       decode_cap=args.decode_cap,
                       validation_scope="real_qwen_compute", **metrics)
            rows.append(row)
            print(pd.DataFrame([row]).to_string(index=False), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved:", out, flush=True)


if __name__ == "__main__":
    main()
