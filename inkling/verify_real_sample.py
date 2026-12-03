#!/usr/bin/env python3
"""Verify exact dense & SSA equivalence, exact SSA sparsity, and prefill+decode speed on real LB2 sample."""
from __future__ import annotations

import json
import sys
import time

import torch
from transformers import StaticCache

sys.path.insert(0, "/data/prithvi/inkling-work/inkling")
import inkling_fa as FA
import inkling_fast as IF
import inkling_rows as RW
import inkling_static as ist
import lb2_local as L


def cmp(a: torch.Tensor, b: torch.Tensor):
    af, bf = a.float().flatten(), b.float().flatten()
    cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0))
    mx = float((af - bf).abs().max())
    return round(cos, 7), float(f"{mx:.3g}")


def main():
    dev = "cuda"
    data_dir = L._data_dir(512000, "high")
    meta_list = L._stratified_order(json.load(open(f"{data_dir}/meta.json")), seed=42)
    # Use sample 1 (short/hard, L=27,389) for quick exact baseline vs fast comparison, and sample 0 (137k) for prefill+decode speed!
    m_short = meta_list[1]
    m_med = meta_list[0]

    model, tok = L.load_model()

    # 1. Exact parity on real LB2 sample 1 (27,389 tokens): baseline vs fast, both dense and SSA!
    ids, n_ctx = L.prompt_ids(tok, m_short, "high", data_dir)
    n = len(ids)
    max_buf = ((n + 128 + 15) // 16) * 16
    x = torch.tensor(ids, device=dev)[None]

    def run_check(mode: str, use_fast: bool):
        with torch.no_grad():
            if use_fast:
                IF.install_fast(model)
                IF.set_fast_decode(model, None, enabled=False)
            else:
                IF.FAST_STATE["enabled"] = False
                IF.FAST_STATE["decode_ring"] = False
                FA.set_mode(model, "prefill")
                ist.set_experts(model, "grouped_mm")
            cache = StaticCache(config=model.config, max_cache_len=max_buf)
            torch.cuda.synchronize()
            tp = time.time()
            for s in range(0, n_ctx, 8192):
                model(x[:, s:min(s + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            pre_s = time.time() - tp

            RW.Rows.uninstall()
            rows = RW.Rows(cache, [mode], L0=n_ctx, n_prompt=n, max_new=64, scaling=128 ** -0.5,
                           budget=0.02, heavy_share=1.0 / 3.0, seed=42, fast="v3")
            rows.install()
            if use_fast:
                IF.set_fast_decode(model, None, enabled=False)
            else:
                FA.set_mode(model, "prefill")
                ist.set_experts(model, "grouped_mm")
            q = x[:, n_ctx:]
            lg0 = model(q, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].clone()
            first = lg0.argmax(-1, keepdim=True)

            if use_fast:
                IF.set_fast_decode(model, cache, enabled=True)
            else:
                FA.set_mode(model, "decode")
                ist.set_experts(model, "batched_mm")
            # Run 1 eager step to capture exact step-1 logits, then 24 graphed greedy steps
            pos = torch.full((1, 1), n, dtype=torch.long, device=dev)
            lg1 = model(input_ids=first, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].clone()
            nxt = lg1.argmax(-1, keepdim=True)
            g = RW.GraphedRowsDecode(model, cache, nxt, n + 1, 32, temperature=0.0)
            g.run_until([-1], burst=24)
            toks = g.tokens[0, :24].clone()
            sp = {}
            if mode != "dense":
                sel = rows.sel[(RW.FULL_VISITS[0], 0)]
                nz = float((sel.w_buf[:24] > 0).float().sum(-1).mean())
                sp = {"S": sel.S, "k_h": sel.k_h, "m": sel.m, "nz": round(nz, 1),
                      "S_pct": round(100 * sel.S / (n + 25), 3), "nz_pct": round(100 * nz / (n + 25), 3)}
            del g, rows, cache
            RW.Rows.uninstall()
            torch.cuda.empty_cache()
            return pre_s, lg0, lg1, toks, sp

    for mode in ("dense", "ssa"):
        pre_r, lg0_r, lg1_r, t_r, sp_r = run_check(mode, False)
        pre_f, lg0_f, lg1_f, t_f, sp_f = run_check(mode, True)
        print(f"=== REAL LB2 {mode.upper()} (L={n}) ===", flush=True)
        print(f"  prefill_s: base={pre_r:.2f}s -> fast={pre_f:.2f}s ({pre_r/pre_f:.2f}x)", flush=True)
        print(f"  q_logits cos/max : {cmp(lg0_f, lg0_r)}", flush=True)
        print(f"  step1    cos/max : {cmp(lg1_f, lg1_r)}", flush=True)
        print(f"  greedy 24 tokens : {int((t_r == t_f).sum())}/24 match", flush=True)
        if mode != "dense":
            print(f"  sparsity base={sp_r} | fast={sp_f}", flush=True)

    # 2. Measure 137k real sample prefill speed with fast enabled (baseline was 21.1s)
    ids2, n_ctx2 = L.prompt_ids(tok, m_med, "high", data_dir)
    n2 = len(ids2)
    max_buf2 = ((n2 + 128 + 15) // 16) * 16
    x2 = torch.tensor(ids2, device=dev)[None]
    with torch.no_grad():
        IF.set_fast_decode(model, None, enabled=False)
        c2 = StaticCache(config=model.config, max_cache_len=max_buf2)
        torch.cuda.synchronize()
        tp = time.time()
        for s in range(0, n_ctx2, 8192):
            model(x2[:, s:min(s + 8192, n_ctx2)], past_key_values=c2, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        pre2 = time.time() - tp
        print(f"=== REAL LB2 137k PREFILL (baseline=21.1s) -> fast={pre2:.2f}s ({n_ctx2/pre2:.0f} tok/s, {21.1/pre2:.2f}x) ===", flush=True)
        del c2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
