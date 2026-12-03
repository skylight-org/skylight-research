#!/usr/bin/env python3
"""Verify Round 6 unit exactness, real LB2 parity, 137k prefill speed, and full 131k-524k decode (max_new=16384)."""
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
    model, tok = L.load_model()
    IF.install_fast(model)

    # 1. Unit tests for all new R6 kernels
    print("=== 1. R6 KERNEL UNIT EXACTNESS ===", flush=True)
    with torch.no_grad():
        torch.manual_seed(0)
        # a) ShortConv prefill (2 chunks: first without prev state, second with prev state!)
        sc = model.model.language_model.layers[0].post_attention_convolution
        x1 = torch.randn(1, 257, 2304, dtype=torch.bfloat16, device=dev)
        x2 = torch.randn(1, 131, 2304, dtype=torch.bfloat16, device=dev)
        c_ref = StaticCache(config=model.config, max_cache_len=512)
        c_fst = StaticCache(config=model.config, max_cache_len=512)
        IF.FAST_STATE["enabled"] = False
        r1 = sc(x1, cache=c_ref); r2 = sc(x2, cache=c_ref)
        IF.FAST_STATE["enabled"] = True
        f1 = sc(x1, cache=c_fst); f2 = sc(x2, cache=c_fst)
        st_r = c_ref.get_conv_state(0, sc.conv_idx); st_f = c_fst.get_conv_state(0, sc.conv_idx)
        print("  ShortConv prefill chunk1:", cmp(f1, r1), "| chunk2:", cmp(f2, r2), "| state:", cmp(st_f, st_r), flush=True)

        # b) DynShortConv prefill (2 chunks!)
        dsc = model.model.language_model.layers[5].self_attn.k_proj.sconv
        xk1 = torch.randn(1, 257, 1024, dtype=torch.bfloat16, device=dev)
        xk2 = torch.randn(1, 131, 1024, dtype=torch.bfloat16, device=dev)
        IF.FAST_STATE["enabled"] = False
        dr1 = dsc(xk1, x1, cache=c_ref); dr2 = dsc(xk2, x2, cache=c_ref)
        IF.FAST_STATE["enabled"] = True
        df1 = dsc(xk1, x1, cache=c_fst); df2 = dsc(xk2, x2, cache=c_fst)
        dst_r = c_ref.get_conv_state(5, dsc.conv_idx); dst_f = c_fst.get_conv_state(5, dsc.conv_idx)
        print("  DynSConv  prefill chunk1:", cmp(df1, dr1), "| chunk2:", cmp(df2, dr2), "| state:", cmp(dst_f, dst_r), flush=True)
        del c_ref, c_fst

        # c) MsgGate + RMSNorm fused
        l6 = model.model.language_model.layers[6]
        hf = torch.randn(1, 1, 2304, dtype=torch.float32, device=dev)
        mf = torch.randn(1, 1, 2304, dtype=torch.float32, device=dev)
        IF.FAST_STATE["enabled"] = False
        ref_mg = l6.input_layernorm(l6.q_message_gate(hf, mf)).to(torch.bfloat16)
        IF.FAST_STATE["enabled"] = True
        fst_mg = IF._run_msg_gate_rmsnorm(l6.q_message_gate, l6.input_layernorm, hf, mf, torch.bfloat16)
        print("  MsgGate+RMSNorm:", cmp(fst_mg, ref_mg), flush=True)

        # d) BlockAR + RMSNorm (1q and 3q)
        blk = torch.randn(1, 1, 4, 2304, dtype=torch.float32, device=dev)
        l5 = model.model.language_model.layers[5]
        IF.FAST_STATE["enabled"] = False
        ref_ar1 = l6.input_layernorm(l6.attention_input(blk, hf)[0]).to(torch.bfloat16)
        rq, rk, rv = l5.attention_input(blk, hf)
        ref_ar3 = torch.stack([l5.q_input_layernorm(rq).to(torch.bfloat16),
                               l5.k_input_layernorm(rk).to(torch.bfloat16),
                               l5.v_input_layernorm(rv).to(torch.bfloat16)])
        IF.FAST_STATE["enabled"] = True
        fst_ar1 = IF._run_block_ar_rmsnorm_1q(l6.attention_input, l6.input_layernorm, blk, hf, torch.bfloat16)
        fq, fk, fv = IF._run_block_ar_rmsnorm_3q(l5.attention_input, l5.q_input_layernorm, l5.k_input_layernorm,
                                                 l5.v_input_layernorm, blk, hf, torch.bfloat16)
        fst_ar3 = torch.stack([fq, fk, fv])
        print("  BlockAR+RMSNorm 1q:", cmp(fst_ar1, ref_ar1), "| 3q:", cmp(fst_ar3, ref_ar3), flush=True)

        # e) Router GEMV bf16->fp32
        rtr = model.model.language_model.layers[0].mlp.gate
        hb = torch.randn(1, 1, 2304, dtype=torch.bfloat16, device=dev)
        IF.FAST_STATE["enabled"] = False; rl0, rw0, ri0 = rtr(hb)
        IF.FAST_STATE["enabled"] = True;  rl1, rw1, ri1 = rtr(hb)
        s0 = ri0.argsort(-1); s1 = ri1.argsort(-1)
        print("  Router GEMV: logits=", cmp(rl1, rl0), "idx_eq=", float((ri0.gather(-1, s0) == ri1.gather(-1, s1)).float().mean()), flush=True)

    # 2. Real LB2 sample parity (L=27389) + 137k prefill speed
    print("\n=== 2. REAL LB2 PARITY (L=27389) & 137k PREFILL SPEED ===", flush=True)
    data_dir = L._data_dir(512000, "high")
    meta_list = L._stratified_order(json.load(open(f"{data_dir}/meta.json")), seed=42)
    m_short, m_med = meta_list[1], meta_list[0]
    ids, n_ctx = L.prompt_ids(tok, m_short, "high", data_dir)
    n = len(ids); x = torch.tensor(ids, device=dev)[None]
    max_buf = ((n + 128 + 15) // 16) * 16

    def run_sample(mode: str, fast_pre: bool, fast_dec: bool, ssa_v: str = "v5"):
        with torch.no_grad():
            IF.FAST_STATE["enabled"] = fast_pre
            IF.FAST_STATE["decode_ring"] = False
            FA.set_mode(model, "prefill"); ist.set_experts(model, "grouped_mm")
            cache = StaticCache(config=model.config, max_cache_len=max_buf)
            torch.cuda.synchronize(); tp = time.time()
            for s in range(0, n_ctx, 8192):
                model(x[:, s:min(s + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize(); pre_s = time.time() - tp
            RW.Rows.uninstall()
            rows = RW.Rows(cache, [mode], L0=n_ctx, n_prompt=n, max_new=64, scaling=128**-0.5,
                           budget=0.02, heavy_share=1.0/3.0, seed=42, fast=ssa_v)
            rows.install()
            FA.set_mode(model, "prefill"); ist.set_experts(model, "grouped_mm")
            lg0 = model(x[:, n_ctx:], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].clone()
            first = lg0.argmax(-1, keepdim=True)
            if fast_dec:
                IF.set_fast_decode(model, cache, enabled=True)
            else:
                IF.FAST_STATE["enabled"] = False; IF.FAST_STATE["decode_ring"] = False
                FA.set_mode(model, "decode"); ist.set_experts(model, "batched_mm")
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
            del g, rows, cache; RW.Rows.uninstall(); torch.cuda.empty_cache()
            return pre_s, lg0, lg1, toks, sp

    p_r, lg0_r, lg1_r, t_r, _ = run_sample("dense", False, False)
    p_d, lg0_d, lg1_d, t_d, _ = run_sample("dense", False, True)
    p_b, lg0_b, lg1_b, t_b, _ = run_sample("dense", True, True)
    print(f"  DENSE 27k prefill: base={p_r:.2f}s -> fast={p_b:.2f}s ({p_r/p_b:.2f}x)", flush=True)
    print(f"  DENSE fast_dec only : q={cmp(lg0_d, lg0_r)} step1={cmp(lg1_d, lg1_r)} greedy={int((t_d==t_r).sum())}/24", flush=True)
    print(f"  DENSE fast_pre+dec  : q={cmp(lg0_b, lg0_r)} step1={cmp(lg1_b, lg1_r)} greedy={int((t_b==t_r).sum())}/24", flush=True)

    _, s0_r, s1_r, st_r, sp_r = run_sample("ssa", False, False, ssa_v="v3")
    _, s0_d, s1_d, st_d, sp_d = run_sample("ssa", False, True, ssa_v="v5")
    print(f"  SSA   fast_dec (v5 vs base v3): q={cmp(s0_d, s0_r)} step1={cmp(s1_d, s1_r)} greedy={int((st_d==st_r).sum())}/24", flush=True)
    print(f"  SSA   sparsity base_v3={sp_r} | fast_v5={sp_d}", flush=True)

    # 137k real prefill speed
    ids2, n_ctx2 = L.prompt_ids(tok, m_med, "high", data_dir)
    n2 = len(ids2); x2 = torch.tensor(ids2, device=dev)[None]
    max_buf2 = ((n2 + 128 + 15) // 16) * 16
    with torch.no_grad():
        IF.set_fast_decode(model, None, enabled=False)
        c2 = StaticCache(config=model.config, max_cache_len=max_buf2)
        torch.cuda.synchronize(); tp = time.time()
        for s in range(0, n_ctx2, 8192):
            model(x2[:, s:min(s + 8192, n_ctx2)], past_key_values=c2, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize(); pre2 = time.time() - tp
        print(f"  REAL LB2 137k PREFILL (baseline=21.1s, R5=17.6s) -> R6={pre2:.2f}s ({n_ctx2/pre2:.0f} tok/s, {21.1/pre2:.2f}x)", flush=True)
        del c2; torch.cuda.empty_cache()

    # 3. Full CUDA-graphed decode benchmark at REAL max_new=16384 across 131k, 262k, 524k!
    print("\n=== 3. FULL R6 DECODE BENCHMARK (REAL max_new=16384, CUDA-GRAPHED) ===", flush=True)
    dummy = torch.randint(10, 50000, (1, 1024), device=dev)
    for L_ctx in (131072, 262144, 524288):
        max_new = 16384
        max_len = ((L_ctx + max_new + 15) // 16) * 16
        with torch.no_grad():
            IF.set_fast_decode(model, None, enabled=False)
            cache = StaticCache(config=model.config, max_cache_len=max_len)
            model(dummy, past_key_values=cache, use_cache=True, logits_to_keep=1)
            for lyr in cache.layers:
                if hasattr(lyr, "cumulative_length") and lyr.keys.shape[2] >= L_ctx:
                    lyr.cumulative_length.fill_(L_ctx)
                    lyr.cumulative_length_int = L_ctx
            res = {}
            sp_info = ""
            for mode in ("dense", "ssa"):
                RW.Rows.uninstall()
                rows = RW.Rows(cache, [mode], L0=L_ctx - 64, n_prompt=L_ctx, max_new=max_new,
                               scaling=128**-0.5, budget=0.02, heavy_share=1.0/3.0, seed=42, fast="v5")
                rows.install()
                IF.set_fast_decode(model, cache, enabled=True)
                torch.cuda.reset_peak_memory_stats()
                first = torch.tensor([[42]], device=dev)
                g = RW.GraphedRowsDecode(model, cache, first, L_ctx, 64, temperature=0.0)
                for _ in range(4):
                    g.graph.replay()
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(40):
                    g.graph.replay()
                torch.cuda.synchronize()
                ms = (time.time() - t0) * 1000 / 40
                gb = torch.cuda.max_memory_allocated() / 1e9
                res[mode] = (ms, gb)
                if mode == "ssa":
                    sel = rows.sel[(RW.FULL_VISITS[0], 0)]
                    nz = float((sel.w_buf[:24] > 0).float().sum(-1).mean())
                    sp_info = f"S={sel.S} ({sel.k_h}+{sel.m}+256), S/L={100*sel.S/L_ctx:.3f}%, nz/L={100*nz/L_ctx:.3f}%"
                del g, rows
                RW.Rows.uninstall()
                # reset full lengths & linearize ring for next mode
                IF.linearize_ring_cache(cache, L_ctx + 48)
                for lyr in cache.layers:
                    if hasattr(lyr, "cumulative_length") and lyr.keys.shape[2] >= L_ctx:
                        lyr.cumulative_length.fill_(L_ctx)
                        lyr.cumulative_length_int = L_ctx
            del cache; torch.cuda.empty_cache()
            dm, dg = res["dense"]; sm, sg = res["ssa"]
            print(f"  L={L_ctx:6d}: R6 Dense={dm:.2f}ms ({dg:.1f}G) | R6 SSA_v5={sm:.2f}ms ({sg:.1f}G) | SSA vs Dense={dm/sm:.2f}x | {sp_info}", flush=True)


if __name__ == "__main__":
    main()
