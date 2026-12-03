#!/usr/bin/env python3
"""Profile Inkling 2 Mini B=1 decode step breakdown + dense vs SSA sparsity/speedup tracker."""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict

import torch
from transformers import StaticCache

sys.path.insert(0, "/data/prithvi/inkling-work/inkling")
import inkling_fa as FA
import inkling_rows as RW
import inkling_static as ist
import lb2_local as L


def _fill_fake_cache(model, n_ctx: int, max_len: int):
    """Allocate a StaticCache of length max_len and advance it to n_ctx via a short real prefill + fast fill."""
    dev = "cuda"
    FA.set_mode(model, "prefill")
    ist.set_experts(model, "grouped_mm")
    cache = StaticCache(config=model.config, max_cache_len=max_len)
    # Run 2048 real tokens so all 48 cache layers + conv states + sliding caches are properly initialized & full
    x = torch.randint(100, 50000, (1, 2048), device=dev)
    with torch.no_grad():
        model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        # Fast-forward full-attention layers to n_ctx with realistic random bf16 keys/values
        for v in RW.FULL_VISITS:
            layer = cache.layers[v]
            k_src = layer.keys[:, :, :2048]
            v_src = layer.values[:, :, :2048]
            # tile real keys/values + slight noise so k-means has realistic structure
            reps = (n_ctx + 2047) // 2048
            layer.keys[:, :, :n_ctx].copy_(k_src.repeat(1, 1, reps, 1)[:, :, :n_ctx])
            layer.values[:, :, :n_ctx].copy_(v_src.repeat(1, 1, reps, 1)[:, :, :n_ctx])
            layer.keys[:, :, 2048:n_ctx].add_(torch.randn_like(layer.keys[:, :, 2048:n_ctx]) * 0.1)
            layer.cumulative_length.fill_(n_ctx)
        # Keep sliding layers at cumulative_length_int = n_ctx (buffer already full at 1024)
        for i, layer in enumerate(cache.layers):
            if i not in RW.FULL_VISITS and hasattr(layer, "cumulative_length_int"):
                layer.cumulative_length_int = n_ctx
    torch.cuda.synchronize()
    return cache


def bench_mode(model, L_ctx: int, mode: str, fast: str = "v3", budget: float = 0.02, profile: bool = False):
    dev = "cuda"
    max_new = 128
    max_len = ((L_ctx + max_new + 64 + 15) // 16) * 16
    with torch.no_grad():
        cache = _fill_fake_cache(model, L_ctx, max_len)
        RW.Rows.uninstall()
        rows = RW.Rows(
            cache, [mode], L0=L_ctx, n_prompt=L_ctx + 16, max_new=max_new,
            scaling=128 ** -0.5, budget=budget, heavy_share=1.0 / 3.0, seed=0, fast=fast,
        )
        rows.install()
        # Run 16 question tokens so SSA codes & cache are at L_ctx + 16
        FA.set_mode(model, "prefill")
        ist.set_experts(model, "grouped_mm")
        qx = torch.randint(100, 50000, (1, 16), device=dev)
        lg = model(qx, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        first = lg.argmax(-1, keepdim=True)

        FA.set_mode(model, "decode")
        ist.set_experts(model, "batched_mm")
        g = RW.GraphedRowsDecode(model, cache, first, L_ctx + 16, 96, temperature=1.0)
        # Warmup graph replays
        for _ in range(5):
            g.graph.replay()
        torch.cuda.synchronize()

        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        N = 40
        t0.record()
        for _ in range(N):
            g.graph.replay()
        t1.record()
        torch.cuda.synchronize()
        ms = t0.elapsed_time(t1) / N

        # Sparsity verification for sparse modes
        sparsity_info = {}
        if mode != "dense":
            sel = rows.sel[(RW.FULL_VISITS[0], 0)]
            w = sel.w_buf[:24]
            nz = float((w > 0).float().sum(-1).mean())
            eff_L = L_ctx + 16 + 45
            sparsity_info = {
                "S": sel.S,
                "k_h": sel.k_h,
                "m": sel.m,
                "S_over_L_pct": round(100.0 * sel.S / eff_L, 3),
                "mean_nonzero_keys": round(nz, 1),
                "nonzero_over_L_pct": round(100.0 * nz / eff_L, 3),
            }

        prof_summary = None
        if profile:
            # Profile 1 eager decode step (inside inference_mode) to see exact module + kernel attribution
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                for _ in range(3):
                    g.graph.replay()
                torch.cuda.synchronize()
            buckets = defaultdict(float)
            top_kernels = []
            for evt in prof.key_averages():
                t_us = evt.self_device_time_total / 3.0
                if t_us <= 0:
                    continue
                name = evt.key
                top_kernels.append((t_us, evt.count // 3, name))
                lo = name.lower()
                if "_fa_decode" in lo:
                    buckets["full_attn_dense"] += t_us
                elif "_ssa_" in lo or "sparse_optimized" in lo or "batchdecode" in lo:
                    buckets["full_attn_ssa"] += t_us
                elif "index" in lo or "gather" in lo or "catarray" in lo:
                    buckets["index_gather_cat"] += t_us
                elif "gemm" in lo or "gemv" in lo or "cutlass" in lo or "cublas" in lo or "nvjet" in lo or "splitk" in lo:
                    buckets["gemm_bmm"] += t_us
                elif "conv" in lo or "cudnn" in lo:
                    buckets["conv1d"] += t_us
                elif "softmax" in lo:
                    buckets["softmax"] += t_us
                elif "elementwise" in lo or "vectorized" in lo or "unrolled" in lo or "copy" in lo or "fill" in lo:
                    buckets["elementwise_copy"] += t_us
                elif "reduce" in lo or "norm" in lo:
                    buckets["reduce_norm"] += t_us
                else:
                    buckets["other"] += t_us
            top_kernels.sort(reverse=True)
            prof_summary = (buckets, top_kernels[:25])

        peak_gb = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        del g, rows, cache
        RW.Rows.uninstall()
        FA.set_mode(model, "prefill")
        torch.cuda.empty_cache()
        return ms, peak_gb, sparsity_info, prof_summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contexts", default="131072,262144,524288")
    p.add_argument("--profile-L", type=int, default=131072)
    args = p.parse_args()

    model, _ = L.load_model()
    for L_ctx in [int(x) for x in args.contexts.split(",")]:
        ms_d, mem_d, _, prof_d = bench_mode(model, L_ctx, "dense", profile=(L_ctx == args.profile_L))
        ms_v3, mem_v3, sp_v3, prof_v3 = bench_mode(model, L_ctx, "ssa", fast="v3", profile=(L_ctx == args.profile_L))
        ms_v4, mem_v4, sp_v4, _ = bench_mode(model, L_ctx, "ssa", fast="v4", profile=False)
        print(
            f"L={L_ctx:7d} | dense={ms_d:6.2f}ms ({mem_d}G) | "
            f"ssa_v3={ms_v3:6.2f}ms ({ms_d/ms_v3:.2f}x) | "
            f"ssa_v4={ms_v4:6.2f}ms ({ms_d/ms_v4:.2f}x) | sparsity={sp_v3}",
            flush=True,
        )
        if prof_d:
            buckets, topk = prof_d
            print("\n=== DENSE 131k CUDA KERNEL BUCKETS (us/step) ===")
            tot = sum(buckets.values())
            for k, v in sorted(buckets.items(), key=lambda x: -x[1]):
                print(f"  {k:22s}: {v:8.1f} us ({100*v/tot:5.1f}%)")
            print(f"  {'TOTAL_KERNEL_TIME':22s}: {tot:8.1f} us  (wall={ms_d*1000:.1f} us)")
            print("\n=== TOP 25 CUDA KERNELS (DENSE 131k, us/step) ===")
            for t_us, cnt, name in topk:
                print(f"  {t_us:8.1f} us  x{cnt:4d}  {name[:110]}")
            print()


if __name__ == "__main__":
    main()
