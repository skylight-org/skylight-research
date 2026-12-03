#!/usr/bin/env python3
"""Unit correctness + real Inkling-2-Mini equivalence + speed & sparsity profile for inkling_fast."""
from __future__ import annotations

import copy
import sys
import time
from collections import defaultdict

import torch
from transformers import StaticCache

sys.path.insert(0, "/data/prithvi/inkling-work/inkling")
import inkling_fa as FA
import inkling_fast as IF
import inkling_rows as RW
import inkling_ssa as SS
import inkling_static as ist
import lb2_local as L


def cmp(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float().flatten(), b.float().flatten()
    cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0))
    mx = float((af - bf).abs().max())
    return round(cos, 7), float(f"{mx:.3g}")


def test_real_model_equiv_and_bench():
    dev = "cuda"
    model, tok = L.load_model()

    # ------------------------------------------------------------------
    # 1. Exact equivalence test on real Inkling-2-Mini (2048 prefill + 24 decode steps + 16-tok post-prefill)
    # ------------------------------------------------------------------
    torch.manual_seed(123)
    x_pre = torch.randint(100, 50000, (1, 2048), device=dev)
    x_post = torch.randint(100, 50000, (1, 16), device=dev)
    max_len = 2304

    with torch.no_grad():
        # Baseline run (before install_fast)
        FA.set_mode(model, "prefill")
        ist.set_experts(model, "grouped_mm")
        c_ref = StaticCache(config=model.config, max_cache_len=max_len)
        lg0_ref = model(x_pre, past_key_values=c_ref, use_cache=True, logits_to_keep=1).logits[:, -1]
        first = lg0_ref.argmax(-1, keepdim=True)
        rows_ref = RW.Rows(c_ref, ["dense"], L0=2048, n_prompt=2048, max_new=64, scaling=128 ** -0.5, fast="v3")
        rows_ref.install()
        FA.set_mode(model, "decode")
        ist.set_experts(model, "batched_mm")
        g_ref = RW.GraphedRowsDecode(model, c_ref, first.clone(), 2048, 32, temperature=0.0)
        g_ref.run_until([-1], burst=24)
        toks_ref = g_ref.tokens[0, :24].clone()
        # Post-decode prefill (tests budget-force path)
        FA.set_mode(model, "prefill")
        ist.set_experts(model, "grouped_mm")
        lg_post_ref = model(x_post, past_key_values=c_ref, use_cache=True, logits_to_keep=1).logits[:, -1].clone()
        del g_ref, rows_ref, c_ref
        RW.Rows.uninstall()
        torch.cuda.empty_cache()

        # Fast run (after install_fast)
        IF.install_fast(model)
        IF.set_fast_decode(model, None, enabled=False)
        c_fast = StaticCache(config=model.config, max_cache_len=max_len)
        lg0_fast = model(x_pre, past_key_values=c_fast, use_cache=True, logits_to_keep=1).logits[:, -1]
        rows_fast = RW.Rows(c_fast, ["dense"], L0=2048, n_prompt=2048, max_new=64, scaling=128 ** -0.5, fast="v3")
        rows_fast.install()
        IF.set_fast_decode(model, c_fast, enabled=True)
        g_fast = RW.GraphedRowsDecode(model, c_fast, first.clone(), 2048, 32, temperature=0.0)
        g_fast.run_until([-1], burst=24)
        toks_fast = g_fast.tokens[0, :24].clone()
        # Linearize ring cache and run post-decode prefill
        IF.linearize_ring_cache(c_fast, 2048 + g_fast.n_done - 1)
        IF.set_fast_decode(model, None, enabled=False)
        lg_post_fast = model(x_post, past_key_values=c_fast, use_cache=True, logits_to_keep=1).logits[:, -1].clone()
        del g_fast, rows_fast, c_fast
        RW.Rows.uninstall()
        torch.cuda.empty_cache()

    print("=== REAL INKLING-2-MINI EQUIVALENCE CHECK ===", flush=True)
    print("prefill logits:", cmp(lg0_fast, lg0_ref), flush=True)
    print("decode tokens match:", int((toks_ref == toks_fast).sum()), "/ 24", flush=True)
    if not bool((toks_ref == toks_fast).all()):
        print("  ref :", toks_ref.tolist())
        print("  fast:", toks_fast.tolist())
    print("post-decode prefill logits (ring linearized):", cmp(lg_post_fast, lg_post_ref), flush=True)

    # ------------------------------------------------------------------
    # 2. SSA exact parity check (baseline vs fast code_keys + tb=mode1)
    # ------------------------------------------------------------------
    with torch.no_grad():
        IF.FAST_STATE["enabled"] = False
        IF.FAST_STATE["decode_ring"] = False
        FA.set_mode(model, "prefill")
        ist.set_experts(model, "grouped_mm")
        c1 = StaticCache(config=model.config, max_cache_len=max_len)
        model(x_pre, past_key_values=c1, use_cache=True, logits_to_keep=1)
        r1 = RW.Rows(c1, ["ssa"], L0=2048, n_prompt=2048, max_new=64, scaling=128 ** -0.5, seed=7, fast="v3")
        r1.install()
        FA.set_mode(model, "decode")
        ist.set_experts(model, "batched_mm")
        g1 = RW.GraphedRowsDecode(model, c1, first.clone(), 2048, 24, temperature=0.0)
        g1.run_until([-1], burst=16)
        toks_ssa_ref = g1.tokens[0, :16].clone()
        s_ref = r1.sel[(RW.FULL_VISITS[0], 0)].S
        nz_ref = float((r1.sel[(RW.FULL_VISITS[0], 0)].w_buf[:24] > 0).float().sum(-1).mean())
        del g1, r1, c1
        RW.Rows.uninstall()
        torch.cuda.empty_cache()

        IF.set_fast_decode(model, None, enabled=False)
        c2 = StaticCache(config=model.config, max_cache_len=max_len)
        model(x_pre, past_key_values=c2, use_cache=True, logits_to_keep=1)
        r2 = RW.Rows(c2, ["ssa"], L0=2048, n_prompt=2048, max_new=64, scaling=128 ** -0.5, seed=7, fast="v3")
        r2.install()
        IF.set_fast_decode(model, c2, enabled=True)
        g2 = RW.GraphedRowsDecode(model, c2, first.clone(), 2048, 24, temperature=0.0)
        g2.run_until([-1], burst=16)
        toks_ssa_fast = g2.tokens[0, :16].clone()
        s_fast = r2.sel[(RW.FULL_VISITS[0], 0)].S
        nz_fast = float((r2.sel[(RW.FULL_VISITS[0], 0)].w_buf[:24] > 0).float().sum(-1).mean())
        del g2, r2, c2
        RW.Rows.uninstall()
        torch.cuda.empty_cache()

    print("=== REAL INKLING-2-MINI SSA PARITY CHECK ===", flush=True)
    print(f"SSA tokens match: {int((toks_ssa_ref == toks_ssa_fast).sum())}/16 | S={s_ref} vs {s_fast} | nz={nz_ref:.1f} vs {nz_fast:.1f}", flush=True)
    if not bool((toks_ssa_ref == toks_ssa_fast).all()):
        print("  ssa_ref :", toks_ssa_ref.tolist())
        print("  ssa_fast:", toks_ssa_fast.tolist())

    # ------------------------------------------------------------------
    # 3. Benchmark fast decode at 131k, 262k, 524k (dense vs SSA v3 vs SSA v4)
    # ------------------------------------------------------------------
    import prof_decode as PD

    def bench_fast(L_ctx: int, mode: str, fast: str = "v3", profile: bool = False):
        max_new = 128
        ml = ((L_ctx + max_new + 64 + 15) // 16) * 16
        with torch.no_grad():
            IF.set_fast_decode(model, None, enabled=False)
            cache = PD._fill_fake_cache(model, L_ctx, ml)
            RW.Rows.uninstall()
            rows = RW.Rows(
                cache, [mode], L0=L_ctx, n_prompt=L_ctx + 16, max_new=max_new,
                scaling=128 ** -0.5, budget=0.02, heavy_share=1.0 / 3.0, seed=0, fast=fast,
            )
            rows.install()
            IF.set_fast_decode(model, None, enabled=False)
            qx = torch.randint(100, 50000, (1, 16), device=dev)
            lg = model(qx, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
            f0 = lg.argmax(-1, keepdim=True)

            IF.set_fast_decode(model, cache, enabled=True)
            g = RW.GraphedRowsDecode(model, cache, f0, L_ctx + 16, 96, temperature=1.0)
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

            sp = {}
            if mode != "dense":
                sel = rows.sel[(RW.FULL_VISITS[0], 0)]
                nz = float((sel.w_buf[:24] > 0).float().sum(-1).mean())
                eff_L = L_ctx + 16 + 45
                sp = {
                    "S": sel.S, "k_h": sel.k_h, "m": sel.m,
                    "S_over_L_pct": round(100.0 * sel.S / eff_L, 3),
                    "nz_over_L_pct": round(100.0 * nz / eff_L, 3),
                }

            prof_out = None
            if profile:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        g.graph.replay()
                    torch.cuda.synchronize()
                top = []
                tot = 0.0
                for evt in prof.key_averages():
                    t_us = evt.self_device_time_total / 3.0
                    if t_us <= 0:
                        continue
                    tot += t_us
                    top.append((t_us, evt.count // 3, evt.key))
                top.sort(reverse=True)
                prof_out = (tot, top[:25])

            peak_gb = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
            del g, rows, cache
            RW.Rows.uninstall()
            IF.set_fast_decode(model, None, enabled=False)
            torch.cuda.empty_cache()
            return ms, peak_gb, sp, prof_out

    print("\n=== HILLCLIMB ROUND 1 BENCHMARKS (inkling_fast) ===", flush=True)
    for L_ctx in (131072, 262144, 524288):
        ms_d, mem_d, _, prof_d = bench_fast(L_ctx, "dense", profile=(L_ctx == 131072))
        ms_v3, mem_v3, sp_v3, prof_v3 = bench_fast(L_ctx, "ssa", fast="v3", profile=(L_ctx == 524288))
        ms_v4, mem_v4, sp_v4, _ = bench_fast(L_ctx, "ssa", fast="v4", profile=False)
        print(
            f"L={L_ctx:7d} | dense={ms_d:6.2f}ms ({mem_d}G) | "
            f"ssa_v3={ms_v3:6.2f}ms ({ms_d/ms_v3:.2f}x) | "
            f"ssa_v4={ms_v4:6.2f}ms ({ms_d/ms_v4:.2f}x) | sparsity={sp_v3}",
            flush=True,
        )
        if prof_d:
            tot, top = prof_d
            print(f"\n=== FAST DENSE 131k TOP 25 CUDA KERNELS (total={tot:.1f} us, wall={ms_d*1000:.1f} us) ===")
            for t_us, cnt, name in top:
                print(f"  {t_us:8.1f} us  x{cnt:4d}  {name[:110]}")
            print()
        if prof_v3:
            tot, top = prof_v3
            print(f"\n=== FAST SSA_V3 524k TOP 25 CUDA KERNELS (total={tot:.1f} us, wall={ms_v3*1000:.1f} us) ===")
            for t_us, cnt, name in top:
                print(f"  {t_us:8.1f} us  x{cnt:4d}  {name[:110]}")
            print()


if __name__ == "__main__":
    test_real_model_equiv_and_bench()
