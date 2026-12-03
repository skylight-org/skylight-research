#!/usr/bin/env python3
"""Local (non-Modal) runner for Inkling 2 Mini sparse attention & LongBench v2.

Mirrors lb2_prep.py, ssa_modal.py, and lb2_modal.py on a local CUDA machine (e.g. H100-80GB).

Examples:
    # 1. Prep LongBench v2 (CPU)
    python lb2_local.py prep --max-len 120000 --effort high

    # 2. Small random-Inkling kernel + SSA correctness tests (GPU)
    python lb2_local.py tiny

    # 3. SSA v3 / v4 vs dense FlashInfer operator timings on this GPU (32k..1M)
    python lb2_local.py opbreak3 --contexts 32768,65536,131072,262144,524288,1048576

    # 4. Real Inkling-2-Mini equivalence checks (FA vs eager, 120k prefill, rows, SSA vs ref)
    python lb2_local.py checks

    # 5. Full operator + prefill + decode benchmarks on real & synthetic keys
    python lb2_local.py bench

    # 6. LongBench v2 resumable run (direct + optional reasoning)
    python lb2_local.py run2 --tag lb2_main --effort low --modes dense,ssa,pqc --budget 0.02 --fast v3 --n-reason 0

    # 7. Paired statistical analysis
    python lb2_local.py analyze --tag lb2_main --modes dense,ssa,pqc
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODEL_PATH = os.environ.get("INKLING_MODEL_PATH", "/data/prithvi/models/Inkling-2-Mini")
DATA_ROOT = os.environ.get("INKLING_DATA_ROOT", "/data/prithvi/inkling-data/lb2")
RESULTS_ROOT = os.environ.get("INKLING_RESULTS_ROOT", "/data/prithvi/inkling-results/lb2")
HF_CACHE = os.environ.get("HF_HOME", "/data/prithvi/hf_cache")
EOS = 200006

TEMPLATE_CTX = "Please read the following text and answer the question below.\n\n<text>\n$DOC$\n</text>\n\n"
TEMPLATE_Q = (
    "What is the correct answer to this question: $Q$\nChoices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n"
    "(D) $C_D$\n\nFormat your response as follows: \"The correct answer is (insert answer here)\"."
)


def _data_dir(max_len: int = 120000, effort: str = "high") -> str:
    return f"{DATA_ROOT}/ml{max_len}_{effort}"


# ------------------------------------------------------------------------------------------------------------
# Shared helpers (matching lb2_modal.py / ssa_modal.py)
# ------------------------------------------------------------------------------------------------------------
def _cmp(a, b) -> dict:
    import torch

    a, b = a.float().flatten(), b.float().flatten()
    return {
        "cos": round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 6),
        "max_abs": float(f"{float((a - b).abs().max()):.3g}"),
        "rel": float(f"{float((a - b).norm() / b.norm().clamp(min=1e-12)):.3g}"),
    }


def _attn_ref(q, k, v, table, sinks, q_off, kv_off, scale, window):
    import torch

    B, HQ, MQ, D = q.shape
    N = k.shape[2]
    G = HQ // k.shape[1]
    R = table.shape[-1]
    kk, vv = k.repeat_interleave(G, 1).float(), v.repeat_interleave(G, 1).float()
    s = q.float() @ kk.transpose(-1, -2) * scale
    dist = (torch.arange(MQ, device=q.device) + q_off)[:, None] - (torch.arange(N, device=q.device) + kv_off)[None]
    bias = table.float().gather(-1, dist.clamp(0, R - 1).expand(B, HQ, -1, -1)).masked_fill((dist < 0) | (dist >= R), 0)
    ok = dist >= 0
    if window:
        ok = ok & (dist < window)
    s = (s + bias).masked_fill(~ok, float("-inf"))
    p = torch.softmax(torch.cat([s, sinks.float()[..., None]], -1), -1)[..., :-1]
    return (p @ vv).transpose(1, 2)


def _tiny_model():
    import torch
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    torch.manual_seed(0)
    cfg = Inkling2LoopTextConfig(
        hidden_size=256, num_attention_heads=24, num_key_value_heads=8, head_dim=128,
        swa_num_attention_heads=24, swa_num_key_value_heads=8, swa_head_dim=128,
        sliding_window_size=1024, rel_extent=1024, d_rel=16,
        moe_intermediate_size=64, n_routed_experts=16, num_experts_per_tok=8,
        loop_gate_rank=16,
    )
    cfg._attn_implementation = "eager"
    return Inkling2LoopForCausalLM._from_config(cfg, dtype=torch.bfloat16).cuda().eval(), cfg


def load_model(model_path: str = MODEL_PATH):
    import torch
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

    import inkling_fa as FA
    import inkling_static as ist

    t = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    tok = AutoTokenizer.from_pretrained(model_path)
    FA.install(model)
    ist.patch_static_sliding_update()
    print(f"model loaded from {model_path} in {time.time() - t:.1f}s ({torch.cuda.get_device_name(0)})", flush=True)
    return model, tok


def effort_ids(tok, effort: str):
    s = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, reasoning_effort=effort)
    return tok.encode(s[:s.index("<|message_user|>")], add_special_tokens=False)


def prompt_ids(tok, meta: dict, effort: str, data_dir: str):
    import numpy as np

    ids = np.load(f"{data_dir}/{meta['_id']}.npy").tolist()
    hi, new = effort_ids(tok, "high"), effort_ids(tok, effort)
    assert ids[:len(hi)] == hi, "unexpected prompt prefix"
    ids = new + ids[len(hi):]
    return ids, meta["n_ctx"] + len(new) - len(hi)


def extract_answer(response: str):
    response = response.replace("*", "")
    m = re.search(r"The correct answer is \(([A-D])\)", response) or re.search(r"The correct answer is ([A-D])", response)
    return m.group(1) if m else None


def parse(tok, toks):
    cut = toks.index(EOS) if EOS in toks else len(toks)
    text = tok.decode(toks[:cut], skip_special_tokens=False)
    think = ""
    if "<|content_thinking|>" in text:
        think = text.split("<|content_thinking|>", 1)[1].split("<|end_message|>", 1)[0]
    answer = text.rsplit("<|content_text|>", 1)[1].split("<|end_message|>", 1)[0] if "<|content_text|>" in text else ""
    n_think = len(tok.encode(think, add_special_tokens=False)) if think else 0
    return {
        "pred": extract_answer(answer),
        "finished": EOS in toks,
        "n_gen": cut,
        "n_think": n_think,
        "answer_text": answer.strip()[-300:],
    }


def answer_tokens(tok):
    seqs = {c: tok.encode(f"The correct answer is ({c})", add_special_tokens=False) for c in "ABCD"}
    k = 0
    while all(len(s) > k for s in seqs.values()) and len({s[k] for s in seqs.values()}) == 1:
        k += 1
    prefix = seqs["A"][:k]
    letters = {c: s[k] for c, s in seqs.items()}
    assert len(set(letters.values())) == 4, seqs
    return prefix, letters


def _pick(data_dir: str, n: int, seed: int = 0, exclude=()):
    meta = json.load(open(f"{data_dir}/meta.json"))
    rng = random.Random(seed)
    out = []
    for L in ("short", "medium", "long"):
        pool = [m for m in meta if m["length"] == L and m["_id"] not in exclude]
        rng.shuffle(pool)
        out += pool[:(n + 2) // 3]
    return out[:n]


def _order_ids(data_dir: str, limit: int = 0) -> list[str]:
    meta = json.load(open(f"{data_dir}/meta.json"))
    if limit:
        meta = meta[:limit]
    cost = lambda m: (m["n_ctx"] + m["n_q"]) / 1e3 + ((m["n_ctx"] + m["n_q"]) / 1e3) ** 2 / 400 + 60  # noqa: E731
    meta.sort(key=lambda m: -cost(m))
    return [m["_id"] for m in meta]


def _graph_time_us(fn, it: int = 50) -> float:
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(it):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return round(e0.elapsed_time(e1) / it * 1000, 1)


def _parse_fast(val: str):
    if val in ("v2", "v3", "v4", "v5", "v6"):
        return val
    if val.lower() in ("true", "1", "v1"):
        return True
    if val.lower() in ("false", "0", "torch"):
        return False
    raise ValueError(f"Unknown --fast value: {val}")


# ------------------------------------------------------------------------------------------------------------
# 1. prep
# ------------------------------------------------------------------------------------------------------------
def cmd_prep(args):
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_path)
    ds = load_dataset("THUDM/LongBench-v2", split="train", cache_dir=f"{HF_CACHE}/datasets")
    out_dir = _data_dir(args.max_len, args.effort)
    os.makedirs(out_dir, exist_ok=True)
    marker = "\u0000SPLIT\u0000"
    meta = []
    example = {}
    for i, it in enumerate(ds):
        doc = it["context"].strip()
        q = (
            TEMPLATE_Q.replace("$Q$", it["question"].strip())
            .replace("$C_A$", it["choice_A"].strip())
            .replace("$C_B$", it["choice_B"].strip())
            .replace("$C_C$", it["choice_C"].strip())
            .replace("$C_D$", it["choice_D"].strip())
        )
        user = TEMPLATE_CTX.replace("$DOC$", doc) + q
        full_user_ids = tok.encode(user, add_special_tokens=False)
        n_raw = len(full_user_ids)
        if n_raw > args.max_len:
            user = tok.decode(
                full_user_ids[:args.max_len // 2] + full_user_ids[-args.max_len // 2:],
                skip_special_tokens=True,
            )
        cut = user.rfind("What is the correct answer to this question:")
        assert cut > 0, it["_id"]
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": user[:cut] + marker + user[cut:]}],
            tokenize=False, add_generation_prompt=True, reasoning_effort=args.effort,
        )
        a, b = rendered.split(marker)
        ids_a = tok.encode(a, add_special_tokens=False)
        ids_b = tok.encode(b, add_special_tokens=False)
        np.save(f"{out_dir}/{it['_id']}.npy", np.array(ids_a + ids_b, dtype=np.int32))
        meta.append({
            "_id": it["_id"], "domain": it["domain"], "sub_domain": it["sub_domain"],
            "difficulty": it["difficulty"], "length": it["length"], "answer": it["answer"],
            "n_raw": n_raw, "n_ctx": len(ids_a), "n_q": len(ids_b),
        })
        if i == 0:
            example = {"head": rendered[:300], "tail": rendered[-700:]}
        if i % 50 == 0:
            print(f"[{time.time() - t0:6.1f}s] {i}/{len(ds)} n_raw={n_raw} n_ctx={len(ids_a)} n_q={len(ids_b)}", flush=True)
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f)

    raw = np.array([m["n_raw"] for m in meta])
    tot = np.array([m["n_ctx"] + m["n_q"] for m in meta])
    stats = {
        "out_dir": out_dir, "n": len(meta), "tokens_total_truncated": int(tot.sum()),
        "mean_truncated": float(tot.mean()),
        "q_tokens_mean": float(np.mean([m["n_q"] for m in meta])),
        "q_tokens_max": int(max(m["n_q"] for m in meta)),
        "raw_percentiles": {p: int(np.percentile(raw, p)) for p in (10, 25, 50, 75, 90, 99)},
        "example": example,
        "seconds": round(time.time() - t0, 1),
    }
    print("RESULT_JSON " + json.dumps(stats))


# ------------------------------------------------------------------------------------------------------------
# 2. tiny (ssa_modal.py::tiny_tests)
# ------------------------------------------------------------------------------------------------------------
def cmd_tiny(args):
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_rows as RW
    import inkling_ssa as SS
    import inkling_static as ist

    res: dict = {"gpu": torch.cuda.get_device_name(0)}
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)  # noqa: E731
    dev = "cuda"
    torch.manual_seed(0)

    # T1: fused prefill vs exact
    try:
        out = {}
        for name, (B, M, N, q_off, kv_off, win) in {
            "full_mid_chunk": (2, 300, 2000, 1700, 0, 0),
            "full_from0": (1, 777, 777, 0, 0, 0),
            "sliding_offset": (2, 500, 1523, 2200, 1177, 1024),
            "one_query": (1, 1, 4000, 3999, 0, 0),
        }.items():
            q = torch.randn(B, 24, M, 128, device=dev, dtype=torch.bfloat16) * 0.6
            k = torch.randn(B, 8, N, 128, device=dev, dtype=torch.bfloat16) * 0.6
            v = torch.randn(B, 8, N, 128, device=dev, dtype=torch.bfloat16)
            tab = torch.randn(B, 24, M, 1024, device=dev, dtype=torch.bfloat16) * 2
            sk = torch.randn(B, 24, M, device=dev, dtype=torch.bfloat16) * 2
            qv = q.transpose(1, 2).contiguous().transpose(1, 2)
            got = FA.fa_prefill(qv, k, v, tab, sk, q_off, kv_off, 128 ** -0.5, window=win)
            out[name] = _cmp(got, _attn_ref(q, k, v, tab, sk, q_off, kv_off, 128 ** -0.5, win))
        res["T1_fa_prefill_vs_exact"] = out
    except Exception:
        res["T1_error"] = traceback.format_exc()[-2500:]
    log("T1", res.get("T1_fa_prefill_vs_exact", res.get("T1_error")))

    # T2: flash-decode vs exact
    try:
        B, max_len, L = 3, 4096, 3001
        q = torch.randn(B, 24, 128, device=dev, dtype=torch.bfloat16) * 0.6
        k = torch.randn(B, 8, max_len, 128, device=dev, dtype=torch.bfloat16) * 0.6
        v = torch.randn(B, 8, max_len, 128, device=dev, dtype=torch.bfloat16)
        tab = torch.randn(B, 24, 1, 1024, device=dev, dtype=torch.bfloat16) * 2
        dist = (L - 1) - torch.arange(max_len, device=dev)
        pb = tab[:, :, 0].float().gather(-1, dist.clamp(0, 1023).expand(B, 24, -1)).masked_fill(
            (dist < 0) | (dist >= 1024), 0
        ).to(torch.bfloat16)
        sk = torch.randn(B, 24, device=dev, dtype=torch.bfloat16)
        fd = FA.FlashDecode([0, 2], 24, 128, dev)
        o = torch.zeros(B, 24, 128, device=dev, dtype=torch.bfloat16)
        fd(q, k, v, pb, torch.tensor(L, device=dev), sk, o, 128 ** -0.5)
        ref = _attn_ref(q[:, :, None], k[:, :, :L], v[:, :, :L], tab, sk[:, :, None], L - 1, 0, 128 ** -0.5, 0)[:, 0]
        res["T2_flash_decode_vs_exact"] = {
            "row0": _cmp(o[0], ref[0]), "row2": _cmp(o[2], ref[2]),
            "row1_untouched": bool(o[1].abs().max() == 0),
        }
    except Exception:
        res["T2_error"] = traceback.format_exc()[-2500:]
    log("T2", res.get("T2_flash_decode_vs_exact", res.get("T2_error")))

    # T3: SSA selection + attention vs per-key reference
    try:
        L, max_len, Hkv, D = 6000, 6144, 8, 128
        centers = torch.randn(Hkv, 40, D, device=dev)
        keys = torch.zeros(1, Hkv, max_len, D, device=dev, dtype=torch.bfloat16)
        assign = torch.randint(0, 40, (Hkv, L), device=dev)
        keys[0, :, :L] = (
            centers.gather(1, assign[..., None].expand(-1, -1, D))
            + 0.4 * torch.randn(Hkv, L, D, device=dev)
        ).to(torch.bfloat16)
        vals = torch.randn(1, Hkv, max_len, D, device=dev, dtype=torch.bfloat16)
        ctx = SS.SSAContext(keys[0], L0=L - 200, iters=10, seed=1)
        row = SS.SSARow(ctx, 0)
        row.code_keys(keys[0], torch.arange(L - 200, L, device=dev))
        sel = SS.SSASelector(row, L_end_max=L + 64, n_keys=L, heavy_frac=0.02 / 3, sample_frac=0.04 / 3, scaling=128 ** -0.5)
        pos = L - 1
        q = (torch.randn(24, D, device=dev) * 1.5).to(torch.bfloat16)
        band = torch.zeros(24, max_len, device=dev)
        dd = pos - torch.arange(max_len, device=dev)
        inb = (dd >= 0) & (dd < 1024)
        band[:, inb] = torch.randn(24, int(inb.sum()), device=dev) * 0.5

        def bias_of(idx):
            return band.gather(-1, idx[0])[None]

        posT = torch.tensor([pos], device=dev)
        ref = SS.reference_select(q.float(), pos, row.codes, ctx.C, band, 128 ** -0.5, sel.k_h, sel.m, L)
        fast = SS.SSAFast(row, L_end_max=L + 64, n_keys=L, heavy_frac=0.02 / 3, sample_frac=0.04 / 3, scaling=128 ** -0.5)
        sinks = torch.randn(1, 24, device=dev)
        fused2 = SS.SSAFused(row, L_end_max=L + 64, n_keys=L, heavy_frac=0.02 / 3, sample_frac=0.04 / 3, scaling=128 ** -0.5)
        fused3 = SS.SSAFusedV3(row, L_end_max=L + 64, n_keys=L, heavy_frac=0.02 / 3, sample_frac=0.04 / 3, scaling=128 ** -0.5)
        fused4 = SS.SSAFusedV4(row, L_end_max=L + 64, n_keys=L, heavy_frac=0.02 / 3, sample_frac=0.04 / 3, scaling=128 ** -0.5)
        att = SS.SSAAttention(1, 0, 1, Hkv, max_len, D, dev)
        variants = {
            "torch": (
                lambda: [t.view(24, -1) for t in sel.select(q[None], posT, bias_of)],
                lambda ii, ww: att.run(q[None].contiguous(), keys, vals, ii.view(1, 24, -1), ww.view(1, 24, -1), sinks)[0],
            ),
            "fused": (
                lambda: list(fast.select_fast(q[None], posT, pb=band)),
                lambda ii, ww: fast.attend(q[None], keys, vals, 0, ii.contiguous(), ww.contiguous(), sinks)[0],
            ),
            "fused2": (
                lambda: [t.long().clone() if t.dtype == torch.int32 else t.clone() for t in fused2.select_fused(q[None], posT, pb=band)],
                lambda ii, ww: fused2.attend(q[None], keys, vals, 0, ii.to(torch.int32).contiguous(), ww.contiguous(), sinks)[0],
            ),
            "fused3": (
                lambda: [t.long().clone() if t.dtype == torch.int32 else t.clone() for t in fused3.select_fused(q[None], posT, pb=band)],
                lambda ii, ww: fused3.attend(q[None], keys, vals, 0, ii.to(torch.int32).contiguous(), ww.contiguous(), sinks)[0],
            ),
            "fused4": (
                lambda: [t.long().clone() if t.dtype == torch.int32 else t.clone() for t in fused4.select_fused(q[None], posT, pb=band)],
                lambda ii, ww: fused4.attend(q[None], keys, vals, 0, ii.to(torch.int32).contiguous(), ww.contiguous(), sinks)[0],
            ),
        }
        kk = keys[0].repeat_interleave(3, 0).float()
        vv = vals[0].repeat_interleave(3, 0).float()
        sfull = (q.float()[:, None, :] * kk[:, :L]).sum(-1) * 128 ** -0.5 + band[:, :L]
        pfull = torch.softmax(torch.cat([sfull, sinks[0][:, None]], -1), -1)[:, :-1]
        dense = (pfull[..., None] * vv[:, :L]).sum(1)
        k_h, m0 = sel.k_h, SS.SINK + SS.WINDOW
        out_t3 = {"budget_S": sel.S, "k_heavy": k_h, "m_draws": sel.m}
        for vname, (select_fn, attend_fn) in variants.items():
            idx, w = select_fn()
            heavy_dev, pi_dev = [], []
            for h in range(24):
                mine = idx[h, m0:m0 + k_h]
                lg = ref[h]["logits"]
                heavy_dev.append(float((lg[mine].sort().values - lg[ref[h]["heavy"]].sort().values).abs().max()))
                ws, ks = w[h, m0 + k_h:], idx[h, m0 + k_h:]
                live = ws > 0
                pi_m = torch.exp(band[h, ks[live]]) / ws[live]
                pi_r = (-torch.expm1(sel.m * torch.log1p(-ref[h]["p"][ks[live]]))).clamp(min=SS.MIN_PI)
                pi_dev.append(float(((pi_m - pi_r).abs() / pi_r).max()))
            reps = 200
            freq = torch.zeros(3, max_len, device=dev)
            for _ in range(reps):
                ii, ww = select_fn()
                for h in range(3):
                    s_idx, s_w = ii[h, m0 + k_h:], ww[h, m0 + k_h:]
                    freq[h].index_add_(0, s_idx[s_w > 0], torch.ones(int((s_w > 0).sum()), device=dev))
            freq /= reps
            fr = []
            for h in range(3):
                pi_r = -torch.expm1(sel.m * torch.log1p(-ref[h]["p"]))
                big = pi_r > 0.05
                fr.append({
                    "n": int(big.sum()),
                    "mae": round(float((freq[h, :L][big] - pi_r[big]).abs().mean()), 4),
                    "sd": round(float((pi_r[big] * (1 - pi_r[big]) / reps).sqrt().mean()), 4),
                    "mass_err": round(float((freq[h, :L].sum() - pi_r.sum()).abs() / pi_r.sum()), 4),
                })
            o = attend_fn(idx, w)
            ii = idx
            sx = (q.float()[:, None, :] * kk.gather(1, ii[..., None].expand(-1, -1, D))).sum(-1) * 128 ** -0.5
            mx = sx.max(-1, keepdim=True).values
            ex = w * torch.exp(sx - mx)
            num = (ex[..., None] * vv.gather(1, ii[..., None].expand(-1, -1, D))).sum(1)
            den = ex.sum(-1, keepdim=True) + torch.exp(sinks[0][:, None] - mx)
            acc = torch.zeros_like(dense)
            for _ in range(100):
                acc += attend_fn(*select_fn()).float()
            out_t3[vname] = {
                "heavy_logit_maxdev": max(heavy_dev), "pi_rel_err_max": max(pi_dev),
                "inclusion_freq_vs_pi": fr, "kernel_vs_formula": _cmp(o, num / den),
                "single_draw_vs_dense": _cmp(o, dense), "mean100_vs_dense": _cmp(acc / 100, dense),
            }
        res["T3_ssa"] = out_t3
    except Exception:
        res["T3_error"] = traceback.format_exc()[-3000:]
    log("T3", res.get("T3_ssa", res.get("T3_error")))

    # T4/T5: tiny Inkling end to end
    try:
        model, cfg = _tiny_model()
        FA.install(model)
        ist.patch_static_sliding_update()
        L0, Qn, steps = 3000, 40, 8
        ids = torch.randint(0, 200000, (1, L0 + Qn), device=dev)
        max_len = ((L0 + Qn + steps + 64 + 15) // 16) * 16

        def use_eager():
            ist.install_attention(model)
            FA.STATE["lazy"] = False

        def prefill(chunk, mode):
            c = StaticCache(config=cfg, max_cache_len=max_len)
            if mode == "eager":
                use_eager()
            else:
                FA.set_mode(model, "prefill")
            with torch.no_grad():
                for s in range(0, L0, chunk):
                    lg = model(ids[:, s:min(s + chunk, L0)], past_key_values=c, use_cache=True, logits_to_keep=1).logits
            return c, lg[0, -1]

        def eager_decode(c, first, n):
            use_eager()
            outs, toks, nxt = [], [], first
            with torch.no_grad():
                for _ in range(n):
                    lg = model(nxt, past_key_values=c, use_cache=True, logits_to_keep=1).logits[:, -1]
                    outs.append(lg[0].float())
                    nxt = lg.argmax(-1, keepdim=True)
                    toks.append(int(nxt))
            return outs, toks

        ist.set_experts(model, "grouped_mm")
        c_e, lg_e = prefill(512, "eager")
        c_f, lg_f = prefill(700, "fa")
        res["T4_prefill_fa_vs_eager_last_logits"] = _cmp(lg_f, lg_e)
        ref_c = copy.deepcopy(c_f)
        FA.set_mode(model, "prefill")
        with torch.no_grad():
            lq = model(ids[:, L0:], past_key_values=ref_c, use_cache=True, logits_to_keep=1).logits[:, -1]
        first = lq.argmax(-1, keepdim=True)
        _, ref_toks = eager_decode(ref_c, first, steps)
        e_c = copy.deepcopy(c_e)
        use_eager()
        with torch.no_grad():
            lqe = model(ids[:, L0:], past_key_values=e_c, use_cache=True, logits_to_keep=1).logits[:, -1]
        res["T4_question_fa_vs_eager"] = _cmp(lq[0], lqe[0])

        for tag, fast_impl in (("v1", True), ("v3", "v3")):
            cR = RW.repeat_cache(c_f, 4)
            rows = RW.Rows(cR, ["dense", "full", "ssa", "pqc"], L0=L0, n_prompt=L0 + Qn, max_new=steps + 8,
                           scaling=128 ** -0.5, fast=fast_impl)
            rows.install()
            FA.set_mode(model, "prefill")
            ist.set_experts(model, "grouped_mm")
            with torch.no_grad():
                lr = model(ids[:, L0:].expand(4, -1), past_key_values=cR, use_cache=True, logits_to_keep=1).logits[:, -1]
            res[f"T5_{tag}_question_rows_vs_ref"] = {
                "dense": _cmp(lr[0], lq[0]), "full": _cmp(lr[1], lq[0]),
                "ssa2%": _cmp(lr[2], lq[0]), "pqc2%": _cmp(lr[3], lq[0]),
            }
            FA.set_mode(model, "decode")
            ist.set_experts(model, "batched_mm")
            g = RW.GraphedRowsDecode(model, cR, first.expand(4, 1).contiguous(), L0 + Qn, steps + 2, temperature=0.0)
            g.run_until([-1], burst=steps + 2)
            toks = g.tokens[:, 1:steps + 1].tolist()
            res[f"T5_{tag}_graph_tokens"] = {
                "ref": ref_toks, "dense": toks[0], "full": toks[1], "ssa": toks[2], "pqc": toks[3],
                "dense_exact_match": toks[0] == ref_toks,
                "full_exact_match": toks[1] == ref_toks,
            }
            RW.Rows.uninstall()
            del g, rows, cR
            torch.cuda.empty_cache()
    except Exception:
        res["T45_error"] = traceback.format_exc()[-3000:]
    log("T4/T5", {k: v for k, v in res.items() if k.startswith(("T4", "T5"))})
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    out_path = f"{RESULTS_ROOT}/tiny_{int(t0)}.json"
    json.dump(res, open(out_path, "w"), indent=2, default=str)
    print(f"Saved -> {out_path}")
    print("RESULT_JSON " + json.dumps(res, default=str))


# ------------------------------------------------------------------------------------------------------------
# 3. opbreak3 (SSA v3 & v4 vs FlashInfer dense on this GPU)
# ------------------------------------------------------------------------------------------------------------
def cmd_opbreak3(args):
    import torch
    from original_optimized import BatchDecodeWithPagedKVCacheWrapper as DenseDecode

    import inkling_ssa as SS

    dev = "cuda"
    res: dict = {"gpu": torch.cuda.get_device_name(0), "contexts": {}}
    t0 = time.time()
    for L in [int(x) for x in args.contexts.split(",")]:
        torch.manual_seed(0)
        max_len = L + 1024
        keys = torch.randn(1, 8, max_len, 128, device=dev, dtype=torch.bfloat16)
        vals = torch.randn(1, 8, max_len, 128, device=dev, dtype=torch.bfloat16)
        q = torch.randn(1, 24, 128, device=dev).to(torch.bfloat16)
        sinks = torch.randn(1, 24, device=dev)
        pb = torch.zeros(24, max_len, device=dev, dtype=torch.bfloat16)
        ctx = SS.SSAContext(keys[0], L0=L - 1, iters=10, seed=0)
        row = SS.SSARow(ctx, 0)
        posT = torch.tensor([L - 1], device=dev)
        f = SS.SSAFusedV3(row, L + 64, L, 0.02 / 3, 0.04 / 3, 128 ** -0.5, max_q=1)
        rows, c, inv = 24, ctx, SS.LOG2E
        out = {"NI": f.NI, "ni_pad": f.ni_pad, "S": f.S, "n_split": f.n_split, "nblk": f.nblk}
        out["bump"] = _graph_time_us(lambda: SS._bump_seed[(1,)](f.seed))
        out["lut"] = _graph_time_us(lambda: SS._ssa_lut_kernel[(rows,)](
            q, c.C, f.lut, q.stride(0), q.stride(1), HQ=24, G=3, NCc=SS.NC, DS=c.dsub, scale=f.scaling
        ))
        logits, cnts = f.items(q, posT, pb, None)
        out["lut+items"] = _graph_time_us(lambda: f.items(q, posT, pb, None))
        for nw in (4, 8, 16):
            out[f"select_k_w{nw}"] = _graph_time_us(lambda nw=nw: SS._ssa_select_kernel[(rows,)](
                logits, cnts, f.hoff, f.wcdf, f.zt, f.vmax, f.NI, f.k_h, inv, NI_PAD=f.ni_pad, num_warps=nw
            ))
        out["expblk"] = _graph_time_us(lambda: SS._ssa_expblk_kernel[(rows, f.nblk)](f.seed, f.eb, f.m, f.nblk, BS=f.BS))
        out["select_total"] = _graph_time_us(lambda: f.select_fused(q, posT, pb=pb))
        idx, w = f.select_fused(q, posT, pb=pb)
        out["slots_only~"] = round(out["select_total"] - out["lut+items"] - out["select_k_w16"] - out["expblk"] - out["bump"], 1)
        out["attend"] = _graph_time_us(lambda: f.attend(q, keys, vals, 0, idx, w, sinks))
        out["v3_total"] = _graph_time_us(lambda: f(q, posT, keys, vals, 0, sinks, pb=pb))

        P = max_len // 16
        npg = (L + 15) // 16
        i32 = dict(dtype=torch.int32, device=dev)
        fi = DenseDecode(torch.zeros(128 << 20, dtype=torch.uint8, device=dev), "HND")
        fi.plan(
            torch.arange(0, 8 * npg + 1, npg, **i32),
            (torch.arange(8, device=dev)[:, None] * P + torch.arange(npg, device=dev)[None]).reshape(-1).to(torch.int32),
            torch.full((8,), L - (npg - 1) * 16, **i32),
            3, 1, 128, 16, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        kvp = (keys.view(-1, 1, 16, 128), vals.view(-1, 1, 16, 128))
        out["dense_flashinfer"] = _graph_time_us(lambda: fi.run(q[0].view(8, 3, 128), kvp))
        out["speedup_v3_vs_flashinfer"] = round(out["dense_flashinfer"] / out["v3_total"], 2)
        res["contexts"][str(L)] = out
        print(f"L={L:7d} | dense_fi={out['dense_flashinfer']:7.1f} us | ssa_v3={out['v3_total']:6.1f} us | speedup={out['speedup_v3_vs_flashinfer']:.2f}x | {out}", flush=True)
        del keys, vals, ctx, row, f, fi
        torch.cuda.empty_cache()

    os.makedirs(RESULTS_ROOT, exist_ok=True)
    out_path = f"{RESULTS_ROOT}/opbreak3_{int(t0)}.json"
    json.dump(res, open(out_path, "w"), indent=2, default=str)
    print(f"Saved -> {out_path}")
    print("RESULT_JSON " + json.dumps(res, default=str))


# ------------------------------------------------------------------------------------------------------------
# 4. checks (real Inkling-2-Mini)
# ------------------------------------------------------------------------------------------------------------
def _m_eager(model, q, keys, vals, band, sinks, L):
    import torch
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M

    mod = next(m for m in model.modules() if isinstance(m, M.Inkling2LoopFullAttention))
    max_len = keys.shape[2]
    mask = torch.zeros(1, 1, 1, max_len, device=q.device, dtype=torch.bfloat16)
    mask[..., L:] = float("-inf")
    return M.eager_attention_forward(
        mod, q[None, :, None], keys[:1], vals[:1], mask, scaling=128 ** -0.5,
        position_bias=band[None, :, None].to(torch.bfloat16),
        sinks=sinks[None, :, None, None].to(torch.bfloat16),
    )


def cmd_checks(args):
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_rows as RW
    import inkling_ssa as SS
    import inkling_static as ist

    data_dir = _data_dir(args.max_len, "high")
    res: dict = {"gpu": torch.cuda.get_device_name(0)}
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    model, tok = load_model(args.model_path)
    res["load_s"] = round(time.time() - t0, 1)
    meta_all = json.load(open(f"{data_dir}/meta.json"))
    dev = "cuda"

    def use_eager():
        ist.install_attention(model)
        FA.STATE["lazy"] = False

    # C1: real-model prefill FA vs eager on 12k prefix + 16 greedy tokens
    try:
        m = next(x for x in meta_all if 14000 < x["n_ctx"] < 30000)
        ids, _ = prompt_ids(tok, m, "none", data_dir)
        Lp = 12000
        x = torch.tensor(ids[:Lp], device=dev)[None]
        follow = torch.tensor(ids[Lp:Lp + 1], device=dev)[None]
        out = {}
        with torch.no_grad():
            ist.set_experts(model, "grouped_mm")
            caches = {}
            for name, chunk in (("eager1024", 1024), ("fa4096", 4096)):
                c = StaticCache(config=model.config, max_cache_len=Lp + 64)
                if name.startswith("eager"):
                    use_eager()
                else:
                    FA.set_mode(model, "prefill")
                torch.cuda.synchronize()
                t = time.time()
                for s in range(0, Lp, chunk):
                    lg = model(x[:, s:s + chunk], past_key_values=c, use_cache=True, logits_to_keep=1).logits[0, -1]
                torch.cuda.synchronize()
                out[f"{name}_s"] = round(time.time() - t, 2)
                caches[name] = (c, lg.float())
            out["last_logits"] = _cmp(caches["fa4096"][1], caches["eager1024"][1])
            use_eager()
            ist.set_experts(model, "batched_mm")
            toks = {}
            for name, (c, _) in caches.items():
                nxt, tt = follow, []
                for _ in range(16):
                    nxt = model(nxt, past_key_values=c, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
                    tt.append(int(nxt))
                toks[name] = tt
            out["greedy16_match"] = sum(a == b for a, b in zip(toks["fa4096"], toks["eager1024"]))
            out["text_fa"] = tok.decode(toks["fa4096"])
            del caches
        torch.cuda.empty_cache()
        res["C1_prefill_equivalence_12k"] = out
    except Exception:
        res["C1_error"] = traceback.format_exc()[-2500:]
    log("C1", res.get("C1_prefill_equivalence_12k", res.get("C1_error")))

    # C2: 120k prefill throughput + peak mem
    big = max(meta_all, key=lambda x: x["n_ctx"])
    ids, n_ctx = prompt_ids(tok, big, "none", data_dir)
    n = len(ids)
    max_new = 64
    max_len = ((n + max_new + 64 + 15) // 16) * 16
    x = torch.tensor(ids, device=dev)[None]
    cache = None
    try:
        with torch.no_grad():
            FA.set_mode(model, "prefill")
            ist.set_experts(model, "grouped_mm")
            cache = StaticCache(config=model.config, max_cache_len=max_len)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.time()
            for s in range(0, n_ctx, 8192):
                model(x[:, s:min(s + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            t_main = time.time() - t
            res["C2_prefill_120k"] = {
                "n_ctx": n_ctx, "seconds": round(t_main, 2),
                "tokens_per_s": round(n_ctx / t_main),
                "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
            }
    except Exception:
        res["C2_error"] = traceback.format_exc()[-2500:]
    log("C2", res.get("C2_prefill_120k", res.get("C2_error")))

    # C3: rows at 120k with SSA v3
    try:
        with torch.no_grad():
            ref_c = copy.deepcopy(cache)
            modes = ["dense", "ssa", "pqc"]
            cR = RW.repeat_cache(cache, 3)
            cache = None
            torch.cuda.empty_cache()
            rows = RW.Rows(cR, modes, L0=n_ctx, n_prompt=n, max_new=max_new, scaling=128 ** -0.5, fast="v3")
            rows.install()
            FA.set_mode(model, "prefill")
            lg = model(x[:, n_ctx:].expand(3, -1), past_key_values=cR, use_cache=True, logits_to_keep=1).logits[:, -1]
            first = lg.argmax(-1, keepdim=True)
            RW.Rows.uninstall()
            FA.set_mode(model, "prefill")
            lq = model(x[:, n_ctx:], past_key_values=ref_c, use_cache=True, logits_to_keep=1).logits[:, -1]
            use_eager()
            ist.set_experts(model, "batched_mm")
            nxt, ref_toks = lq.argmax(-1, keepdim=True), [int(lq.argmax())]
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(15):
                nxt = model(nxt, past_key_values=ref_c, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
                ref_toks.append(int(nxt))
            torch.cuda.synchronize()
            eager_ms = 1000 * (time.time() - t) / 15
            del ref_c
            torch.cuda.empty_cache()
            rows.install()
            FA.set_mode(model, "decode")
            g = RW.GraphedRowsDecode(model, cR, first, n, 40, temperature=0.0)
            torch.cuda.synchronize()
            t = time.time()
            g.run_until([-1], burst=37)
            torch.cuda.synchronize()
            ms = 1000 * (time.time() - t) / 37
            toks = g.tokens[:, :16].tolist()
            res["C3_rows_120k_v3"] = {
                "dense_row_vs_eager_tokens_match": sum(a == b for a, b in zip(toks[0], ref_toks)),
                "ssa_vs_dense_match": sum(a == b for a, b in zip(toks[1], toks[0])),
                "pqc_vs_dense_match": sum(a == b for a, b in zip(toks[2], toks[0])),
                "graph_ms_per_step_R3": round(ms, 2),
                "eager_B1_ms_per_step": round(eager_ms, 2),
                "budget_tokens": rows.budget_tokens,
                "text": {m: tok.decode(toks[b]) for b, m in enumerate(modes)},
                "ref_text": tok.decode(ref_toks),
            }
            del g, cR, rows
            RW.Rows.uninstall()
            torch.cuda.empty_cache()
    except Exception:
        res["C3_error"] = traceback.format_exc()[-3000:]
    log("C3", res.get("C3_rows_120k_v3", res.get("C3_error")))

    res["total_s"] = round(time.time() - t0, 1)
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    out_path = f"{RESULTS_ROOT}/checks_{int(t0)}.json"
    json.dump(res, open(out_path, "w"), indent=2, default=str)
    print(f"Saved -> {out_path}")
    print("RESULT_JSON " + json.dumps(res, default=str))


# ------------------------------------------------------------------------------------------------------------
# 5. run2 (resumable LongBench v2 evaluation: direct + optional reasoning)
# ------------------------------------------------------------------------------------------------------------
def run_sample2(model, tok, meta, modes, effort, reasoning: bool, max_new: int, data_dir: str,
                temperature: float = 1.0, chunk: int = 8192, seed: int = 0, budget: float = 0.02,
                heavy_share: float = 1.0 / 3.0, fast="v3", log=print):
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_rows as RW
    import inkling_static as ist

    ids, n_ctx = prompt_ids(tok, meta, effort, data_dir)
    n = len(ids)
    prefix, letters = answer_tokens(tok)
    forced = ids[n_ctx:] + tok.encode("<|message_model|><|content_text|>", add_special_tokens=False) + prefix
    rec = {
        "_id": meta["_id"], "domain": meta["domain"], "difficulty": meta["difficulty"],
        "length": meta["length"], "answer": meta["answer"], "n_prompt": n, "n_ctx": n_ctx,
        "effort": effort, "modes": list(modes), "budget": budget, "heavy_share": heavy_share,
    }
    max_len = ((max(n + max_new, n_ctx + len(forced)) + 64 + 15) // 16) * 16
    dev = "cuda"
    x = torch.tensor(ids, device=dev)[None]
    torch.manual_seed(seed)
    RW.Rows.uninstall()
    R = len(modes)
    with torch.no_grad():
        FA.set_mode(model, "prefill")
        ist.set_experts(model, "grouped_mm")
        cache = StaticCache(config=model.config, max_cache_len=max_len)
        torch.cuda.synchronize()
        t = time.time()
        for s in range(0, n_ctx, chunk):
            model(x[:, s:min(s + chunk, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        rec["prefill_s"] = round(time.time() - t, 2)

        # (a) direct answer
        t = time.time()
        cR = RW.repeat_cache(cache, R)
        rows = RW.Rows(
            cR, modes, L0=n_ctx, n_prompt=n_ctx + len(forced), max_new=8, scaling=128 ** -0.5,
            budget=budget, heavy_share=heavy_share, seed=seed, fast=fast,
        )
        rows.install()
        fx = torch.tensor(forced, device=dev)[None].expand(R, -1)
        for a in range(0, fx.shape[1], 1024):
            lg = model(fx[:, a:a + 1024], past_key_values=cR, use_cache=True, logits_to_keep=1).logits[:, -1].float()
        lid = torch.tensor([letters[c] for c in "ABCD"], device=dev)
        lp = torch.log_softmax(lg[:, lid], -1)
        rec["direct"] = {}
        for b, m in enumerate(modes):
            pred = "ABCD"[int(lp[b].argmax())]
            rec["direct"][m] = {
                "pred": pred, "judge": pred == meta["answer"],
                "logp": [round(float(v), 4) for v in lp[b]],
                "p_letters_total": round(float(torch.softmax(lg[b], -1)[lid].sum()), 4),
            }
        rec["budget_tokens"] = rows.budget_tokens
        RW.Rows.uninstall()
        del rows, cR
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        rec["direct_s"] = round(time.time() - t, 2)

        # (b) reasoning
        if reasoning:
            t = time.time()
            cR = RW.repeat_cache(cache, R)
            rows = RW.Rows(
                cR, modes, L0=n_ctx, n_prompt=n, max_new=max_new, scaling=128 ** -0.5,
                budget=budget, heavy_share=heavy_share, seed=seed, fast=fast,
            )
            rows.install()
            FA.set_mode(model, "prefill")
            ist.set_experts(model, "grouped_mm")
            q = x[:, n_ctx:].expand(R, -1)
            for a in range(0, q.shape[1], 1024):
                lg = model(q[:, a:a + 1024], past_key_values=cR, use_cache=True, logits_to_keep=1).logits[:, -1]
            first = RW.sample_first(lg, temperature)
            FA.set_mode(model, "decode")
            ist.set_experts(model, "batched_mm")
            g = RW.GraphedRowsDecode(model, cR, first, n, max_new, temperature)
            torch.cuda.synchronize()
            t1 = time.time()
            steps = g.run_until([EOS], burst=32)
            torch.cuda.synchronize()
            rec["decode_steps"] = steps
            rec["ms_per_step"] = round(1000 * (time.time() - t1) / max(steps - 3, 1), 2)
            toks = g.tokens[:, :steps].tolist()
            rec["reasoning"] = {}
            for b, m in enumerate(modes):
                r = parse(tok, toks[b])
                r["judge"] = r["pred"] == meta["answer"]
                rec["reasoning"][m] = r
            del g, rows, cR
            RW.Rows.uninstall()
            FA.set_mode(model, "prefill")
            torch.cuda.synchronize()
            rec["reasoning_s"] = round(time.time() - t, 2)
        del cache
    torch.cuda.empty_cache()
    log(
        meta["_id"], meta["length"], n,
        {k: rec.get(k) for k in ("prefill_s", "direct_s", "reasoning_s", "decode_steps", "ms_per_step")},
        "direct", {m: (r["pred"], r["judge"]) for m, r in rec["direct"].items()},
        "reasoning", {m: (r["pred"], r["judge"], r["n_gen"]) for m, r in rec.get("reasoning", {}).items()},
        "ans", meta["answer"],
    )
    return rec


def _collect_records(out_dir: str) -> list[dict]:
    by_id: dict[str, dict] = {}
    if not os.path.isdir(out_dir):
        return []
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith(".jsonl"):
            with open(f"{out_dir}/{fn}") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    prev = by_id.get(r["_id"])
                    if prev is None or ("error" in prev and "error" not in r) or (
                        "reasoning" in r and "reasoning" not in prev
                    ):
                        by_id[r["_id"]] = r
    return list(by_id.values())


def _analyze(recs: list, modes: list) -> dict:
    def mcnemar(b, c):
        n = b + c
        if n == 0:
            return 1.0
        k = min(b, c)
        return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

    out = {"n_records": len(recs), "errors": [r["_id"] for r in recs if "error" in r]}
    for part in ("direct", "reasoning"):
        rows = [r for r in recs if part in r]
        if not rows:
            continue
        P = {"n": len(rows)}
        for m in modes:
            J = [bool(r[part][m]["judge"]) for r in rows]
            d = {"acc": round(100 * sum(J) / len(J), 1)}
            for key, sel in (
                ("easy", lambda r: r["difficulty"] == "easy"),
                ("hard", lambda r: r["difficulty"] == "hard"),
                ("short", lambda r: r["length"] == "short"),
                ("medium", lambda r: r["length"] == "medium"),
                ("long", lambda r: r["length"] == "long"),
            ):
                s = [r for r in rows if sel(r)]
                d[key] = (round(100 * sum(r[part][m]["judge"] for r in s) / len(s), 1), len(s)) if s else None
            if part == "direct":
                lp = [r[part][m]["logp"]["ABCD".index(r["answer"])] for r in rows]
                d["mean_logp_correct"] = round(sum(lp) / len(lp), 4)
            else:
                d["unfinished"] = sum(not r[part][m]["finished"] for r in rows)
                d["no_answer"] = sum(r[part][m]["pred"] is None for r in rows)
                d["mean_gen_tokens"] = round(sum(r[part][m]["n_gen"] for r in rows) / len(rows))
            if m != "dense" and "dense" in modes:
                D = [bool(r[part]["dense"]["judge"]) for r in rows]
                b = sum(a and not s for a, s in zip(D, J))
                c = sum(s and not a for a, s in zip(D, J))
                rng = random.Random(0)
                diffs = []
                for _ in range(2000):
                    ii = [rng.randrange(len(rows)) for _ in rows]
                    diffs.append(100 * sum(J[i] - D[i] for i in ii) / len(ii))
                diffs.sort()
                d["vs_dense"] = {
                    "diff_pts": round(100 * (sum(J) - sum(D)) / len(J), 1),
                    "ci95": [round(diffs[50], 1), round(diffs[1949], 1)],
                    "dense_only_right": b, "sparse_only_right": c,
                    "mcnemar_p": round(mcnemar(b, c), 3),
                    "same_letter_pct": round(100 * sum(r[part]["dense"]["pred"] == r[part][m]["pred"] for r in rows) / len(rows), 1),
                }
                if part == "direct":
                    dl = [
                        r[part][m]["logp"]["ABCD".index(r["answer"])]
                        - r[part]["dense"]["logp"]["ABCD".index(r["answer"])]
                        for r in rows
                    ]
                    d["vs_dense"]["mean_delta_logp_correct"] = round(sum(dl) / len(dl), 4)
            P[m] = d
        out[part] = P
    dens = [r["budget_tokens"]["ssa"] / r["n_prompt"] for r in recs if "budget_tokens" in r and r.get("budget_tokens", {}).get("ssa")]
    if dens:
        dens.sort()
        out["ssa_effective_density_pct"] = {
            "median": round(100 * dens[len(dens) // 2], 2),
            "min": round(100 * dens[0], 2),
            "max": round(100 * dens[-1], 2),
        }
    pf = [(r["n_ctx"], r["prefill_s"]) for r in recs if "prefill_s" in r]
    if pf:
        out["prefill"] = {
            "total_tokens": sum(a for a, _ in pf),
            "total_s": round(sum(b for _, b in pf)),
            "tok_per_s": round(sum(a for a, _ in pf) / max(sum(b for _, b in pf), 1e-9)),
        }
    ms = [r["ms_per_step"] for r in recs if r.get("ms_per_step")]
    if ms:
        out["reasoning_ms_per_step_3rows"] = round(sum(ms) / len(ms), 1)
    return out


def cmd_run2(args):
    import torch

    data_dir = _data_dir(args.max_len, "high")
    meta = {m["_id"]: m for m in json.load(open(f"{data_dir}/meta.json"))}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    fast = _parse_fast(args.fast)
    ids = _order_ids(data_dir, args.limit)
    if args.n_reason < 0:
        reason_ids = {ids[-1]}
    elif args.n_reason > 0:
        reason_ids = {m["_id"] for m in _pick(data_dir, args.n_reason, seed=args.reason_seed)}
    else:
        reason_ids = set()

    out_dir = f"{RESULTS_ROOT}/{args.tag}"
    os.makedirs(out_dir, exist_ok=True)
    existing = _collect_records(out_dir)
    done = {
        r["_id"] for r in existing
        if "direct" in r and (r["_id"] not in reason_ids or "reasoning" in r)
    }
    todo = [i for i in ids if i not in done]
    print(f"tag={args.tag} total={len(ids)} already_done={len(done)} todo={len(todo)} reason={len(reason_ids & set(todo))} fast={fast}", flush=True)
    if not todo:
        print("ANALYSIS_JSON " + json.dumps(_analyze(existing, modes), indent=2))
        return

    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    model, tok = load_model(args.model_path)
    out_path = f"{out_dir}/run_{int(t0)}.jsonl"
    for k, _id in enumerate(todo):
        log(f"--- [{k + 1}/{len(todo)}] {_id} (reason={_id in reason_ids}) ---")
        try:
            rec = run_sample2(
                model, tok, meta[_id], modes, args.effort, _id in reason_ids, args.max_new,
                data_dir=data_dir, temperature=args.temperature, chunk=args.chunk,
                seed=sum(map(ord, _id)), budget=args.budget, heavy_share=args.heavy_share,
                fast=fast, log=log,
            )
        except Exception:
            rec = {"_id": _id, "error": traceback.format_exc()[-2000:]}
            log("ERROR", _id, rec["error"][-600:])
            torch.cuda.empty_cache()
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    recs = _collect_records(out_dir)
    print("ANALYSIS_JSON " + json.dumps(_analyze(recs, modes), indent=2))


def cmd_analyze(args):
    out_dir = f"{RESULTS_ROOT}/{args.tag}"
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    recs = _collect_records(out_dir)
    print("ANALYSIS_JSON " + json.dumps(_analyze(recs, modes), indent=2))


def _op_bench(keys, vals, L: int, n_prompt: int, dev, tag: str) -> dict:
    import torch
    from original_optimized import BatchDecodeWithPagedKVCacheWrapper as DenseDecode

    import inkling_fa as FA
    import inkling_ssa as SS

    out = {"context": L}
    torch.manual_seed(0)
    q = (torch.randn(24, 128, device=dev) * 1.0).to(torch.bfloat16)
    sinks = torch.randn(1, 24, device=dev)
    max_len = keys.shape[2]
    dd = (L - 1) - torch.arange(max_len, device=dev)
    pb = (torch.randn(24, max_len, device=dev) * 0.5).masked_fill(((dd < 0) | (dd >= 1024))[None], 0).to(torch.bfloat16)
    B = keys.shape[0]
    P = max_len // 16
    npg = (L + 15) // 16
    i32 = dict(dtype=torch.int32, device=dev)
    fi = DenseDecode(torch.zeros(128 << 20, dtype=torch.uint8, device=dev), "HND")
    fi.plan(
        torch.arange(0, 8 * npg + 1, npg, **i32),
        (torch.arange(8, device=dev)[:, None] * P + torch.arange(npg, device=dev)[None]).reshape(-1).to(torch.int32),
        torch.full((8,), L - (npg - 1) * 16, **i32),
        3, 1, 128, 16, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
    )
    kvp = (keys.view(-1, 1, 16, 128), vals.view(-1, 1, 16, 128))
    out["dense_flashinfer_nobias_us"] = _graph_time_us(lambda: fi.run(q.view(8, 3, 128), kvp))
    fd = FA.FlashDecode([0], 24, 128, dev)
    Lt = torch.tensor(L, device=dev)
    qB = q[None].expand(B, -1, -1).contiguous()
    pbB = pb[None].expand(B, -1, -1).contiguous()
    skB = sinks.expand(B, -1).contiguous()
    o = torch.empty(B, 24, 128, dtype=torch.bfloat16, device=dev)
    out["dense_ours_us"] = _graph_time_us(lambda: fd(qB, keys, vals, pbB, Lt, skB, o, 128 ** -0.5))
    ctx = SS.SSAContext(keys[0], L0=L - 1, iters=10, seed=0)
    row = SS.SSARow(ctx, 0)
    posT = torch.tensor([L - 1], device=dev)
    row.code_keys(keys[0], posT)
    for name, (hf, sf) in (("ssa2%", (0.02 / 3, 0.04 / 3)), ("pqc2%", (0.02, 0.0))):
        f3 = SS.SSAFusedV3(row, n_prompt + 64, n_prompt, hf, sf, 128 ** -0.5, max_q=1)
        out[f"{name}_budget_keys_per_head"] = f3.S
        out[f"{name}_fused_v3_us"] = _graph_time_us(lambda f3=f3: f3(q[None], posT, keys, vals, 0, sinks, pb=pb))
        out[f"{name}_select_v3_us"] = _graph_time_us(lambda f3=f3: f3.select_fused(q[None], posT, pb=pb))
    out["speedup_ssa_v3_vs_flashinfer_dense"] = round(out["dense_flashinfer_nobias_us"] / out["ssa2%_fused_v3_us"], 2)
    out["speedup_ssa_v3_vs_our_dense"] = round(out["dense_ours_us"] / out["ssa2%_fused_v3_us"], 2)
    print(tag, out, flush=True)
    return out


def cmd_bench(args):
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_rows as RW
    import inkling_static as ist

    data_dir = _data_dir(args.max_len, "high")
    res: dict = {"gpu": torch.cuda.get_device_name(0)}
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    dev = "cuda"
    for L in (262144, 524288, 1048576):
        try:
            max_len = L + 1024
            keys = torch.randn(1, 8, max_len, 128, device=dev, dtype=torch.bfloat16)
            vals = torch.randn(1, 8, max_len, 128, device=dev, dtype=torch.bfloat16)
            res[f"op_synthetic_{L}"] = _op_bench(keys, vals, L, L, dev, f"synthetic{L}")
            del keys, vals
            torch.cuda.empty_cache()
        except Exception:
            res[f"op_synthetic_{L}_error"] = traceback.format_exc()[-1500:]
            log(res[f"op_synthetic_{L}_error"][-500:])

    model, tok = load_model(args.model_path)
    meta_all = json.load(open(f"{data_dir}/meta.json"))
    for target in (32000, 120000):
        m = min(meta_all, key=lambda x: abs(x["n_ctx"] - target))
        ids, n_ctx = prompt_ids(tok, m, "none", data_dir)
        n = len(ids)
        max_new = 64
        max_len = ((n + max_new + 64 + 15) // 16) * 16
        x = torch.tensor(ids, device=dev)[None]
        with torch.no_grad():
            FA.set_mode(model, "prefill")
            ist.set_experts(model, "grouped_mm")
            cache = StaticCache(config=model.config, max_cache_len=max_len)
            torch.cuda.synchronize()
            t = time.time()
            for s in range(0, n_ctx, 8192):
                model(x[:, s:min(s + 8192, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            t_main = time.time() - t
            res[f"prefill_{target}"] = {"n_ctx": n_ctx, "seconds": round(t_main, 2), "tok_per_s": round(n_ctx / t_main)}
            log("prefill", target, res[f"prefill_{target}"])
            res[f"op_real_{target}"] = _op_bench(cache.layers[29].keys, cache.layers[29].values, n_ctx, n, dev, f"real{target}")
            for modes in (["dense"], ["ssa"], ["dense", "ssa"], ["dense", "ssa", "pqc"]):
                key = f"step_ms_{target}_{'+'.join(modes)}_v3"
                cR = RW.repeat_cache(cache, len(modes))
                rows = RW.Rows(cR, modes, L0=n_ctx, n_prompt=n, max_new=max_new, scaling=128 ** -0.5, fast="v3")
                rows.install()
                FA.set_mode(model, "prefill")
                ist.set_experts(model, "grouped_mm")
                lg = model(x[:, n_ctx:].expand(len(modes), -1), past_key_values=cR, use_cache=True, logits_to_keep=1).logits[:, -1]
                FA.set_mode(model, "decode")
                ist.set_experts(model, "batched_mm")
                g = RW.GraphedRowsDecode(model, cR, lg.argmax(-1, keepdim=True), n, 48, temperature=1.0)
                torch.cuda.synchronize()
                t = time.time()
                g.run_until([-1], burst=40)
                torch.cuda.synchronize()
                res[key] = round(1000 * (time.time() - t) / 40, 2)
                del g, rows, cR
                RW.Rows.uninstall()
                torch.cuda.empty_cache()
                log(key, res[key])
            del cache
            torch.cuda.empty_cache()
    res["total_s"] = round(time.time() - t0, 1)
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    out_path = f"{RESULTS_ROOT}/bench_{int(t0)}.json"
    json.dump(res, open(out_path, "w"), indent=2, default=str)
    print(f"Saved -> {out_path}")
    print("RESULT_JSON " + json.dumps(res, default=str))


def _stratified_order(meta: list[dict], seed: int = 42) -> list[dict]:
    """Deterministic proportional interleave across (length, difficulty) so any prefix is representative."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = {}
    for m in meta:
        buckets.setdefault((m["length"], m["difficulty"]), []).append(m)
    for b in buckets.values():
        rng.shuffle(b)
    # Assign each item a fractional position in [0, 1) within its stratum, then sort globally
    scored = []
    for key in sorted(buckets.keys()):
        b = buckets[key]
        n = len(b)
        for i, m in enumerate(b):
            scored.append(((i + 0.5) / n, key, m))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored]


def _summarize_eval(recs: list[dict]) -> dict:
    ok = [r for r in recs if "result" in r]
    if not ok:
        return {"n": 0, "errors": len(recs)}

    def acc(sel, key="judge"):
        s = [r for r in ok if sel(r)]
        return (round(100 * sum(bool(r["result"].get(key)) for r in s) / len(s), 1), len(s)) if s else (None, 0)

    out = {
        "n": len(ok),
        "errors": sum("error" in r for r in recs),
        "overall": acc(lambda r: True),
        "easy": acc(lambda r: r["difficulty"] == "easy"),
        "hard": acc(lambda r: r["difficulty"] == "hard"),
        "short": acc(lambda r: r["length"] == "short"),
        "medium": acc(lambda r: r["length"] == "medium"),
        "long": acc(lambda r: r["length"] == "long"),
        "unfinished": sum(not r["result"]["finished"] for r in ok),
        "no_answer": sum(r["result"]["pred"] is None for r in ok),
        "mean_n_gen": round(sum(r["result"]["n_gen"] for r in ok) / len(ok), 1),
        "mean_n_think": round(sum(r["result"]["n_think"] for r in ok) / len(ok), 1),
        "mean_prefill_s": round(sum(r["prefill_s"] for r in ok) / len(ok), 2),
        "mean_decode_s": round(sum(r["decode_s"] for r in ok) / len(ok), 2),
        "mean_ms_per_step": round(sum(r["ms_per_step"] for r in ok) / len(ok), 2),
        "prefill_tok_per_s": round(sum(r["n_ctx"] for r in ok) / max(sum(r["prefill_s"] for r in ok), 1e-9)),
        "decode_tok_per_s": round(sum(r["decode_steps"] for r in ok) / max(sum(r["decode_s"] for r in ok), 1e-9), 1),
    }
    if any("forced_judge" in r["result"] for r in ok):
        out["overall_with_forced"] = acc(lambda r: True, key="judge_or_forced")
    sp_recs = [r["sparsity"] for r in ok if r.get("sparsity")]
    if sp_recs:
        out["mean_S_over_L_pct"] = round(sum(s["S_over_L_pct"] for s in sp_recs) / len(sp_recs), 3)
        out["mean_nz_over_L_pct"] = round(sum(s["nonzero_over_L_pct"] for s in sp_recs) / len(sp_recs), 3)
        out["mean_S"] = round(sum(s["S"] for s in sp_recs) / len(sp_recs), 1)
        out["mean_nz"] = round(sum(s["mean_nonzero_keys"] for s in sp_recs) / len(sp_recs), 1)
    return out


def cmd_eval(args):
    """Single-mode zero-copy B=1 LongBench v2 reasoning eval (supports up to 512k context on 80GB H100)."""
    import torch
    from transformers import StaticCache

    import inkling_fa as FA
    import inkling_fast as IF
    import inkling_rows as RW
    import inkling_static as ist

    data_dir = _data_dir(args.max_len, "high")
    meta_list = json.load(open(f"{data_dir}/meta.json"))
    if args.order == "stratified":
        meta_list = _stratified_order(meta_list, seed=args.order_seed)
    elif args.order == "longest":
        meta_list = sorted(meta_list, key=lambda m: -(m["n_ctx"] + m["n_q"]))
    elif args.order == "shortest":
        meta_list = sorted(meta_list, key=lambda m: (m["n_ctx"] + m["n_q"]))
    if args.limit:
        meta_list = meta_list[:args.limit]

    out_dir = f"{RESULTS_ROOT}/{args.tag}"
    os.makedirs(out_dir, exist_ok=True)
    existing = _collect_records(out_dir)
    done = {r["_id"] for r in existing if "result" in r}
    todo = [m for m in meta_list if m["_id"] not in done]
    fast = _parse_fast(args.fast)
    use_fast_kernels = not getattr(args, "no_fast_kernels", False)
    print(
        f"eval tag={args.tag} mode={args.mode} effort={args.effort} max_len={args.max_len} "
        f"max_new={args.max_new} budget={args.budget} fast={fast} fast_kernels={use_fast_kernels} "
        f"temp={args.temperature} total={len(meta_list)} done={len(done)} todo={len(todo)}",
        flush=True,
    )
    if not todo:
        print("SUMMARY_JSON " + json.dumps(_summarize_eval(existing), indent=2))
        return

    t0 = time.time()
    model, tok = load_model(args.model_path)
    if use_fast_kernels:
        IF.install_fast(model)
    prefix, letters = answer_tokens(tok)
    force_suffix = tok.encode("<|end_message|><|message_model|><|content_text|>", add_special_tokens=False) + prefix
    lid = torch.tensor([letters[c] for c in "ABCD"], device="cuda")
    out_path = f"{out_dir}/eval_{int(t0)}.jsonl"
    recs = list(existing)

    for k, meta in enumerate(todo):
        _id = meta["_id"]
        ts = time.time()
        try:
            ids, n_ctx = prompt_ids(tok, meta, args.effort, data_dir)
            n = len(ids)
            max_buf = ((n + args.max_new + len(force_suffix) + 128 + 15) // 16) * 16
            dev = "cuda"
            x = torch.tensor(ids, device=dev)[None]
            seed = sum(map(ord, _id)) + args.seed_offset
            torch.manual_seed(seed)
            RW.Rows.uninstall()
            eff_chunk = min(args.chunk, 4096) if n_ctx > 260000 else args.chunk

            with torch.no_grad():
                torch.cuda.reset_peak_memory_stats()
                if use_fast_kernels:
                    IF.set_fast_decode(model, None, enabled=False)
                else:
                    FA.set_mode(model, "prefill")
                    ist.set_experts(model, "grouped_mm")
                cache = StaticCache(config=model.config, max_cache_len=max_buf)
                torch.cuda.synchronize()
                tp = time.time()
                for s in range(0, n_ctx, eff_chunk):
                    model(x[:, s:min(s + eff_chunk, n_ctx)], past_key_values=cache, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                prefill_s = time.time() - tp

                tb = time.time()
                rows = RW.Rows(
                    cache, [args.mode], L0=n_ctx, n_prompt=n, max_new=args.max_new + len(force_suffix) + 16,
                    scaling=128 ** -0.5, budget=args.budget, heavy_share=args.heavy_share,
                    seed=seed, fast=fast,
                )
                rows.install()
                torch.cuda.synchronize()
                build_s = time.time() - tb

                if use_fast_kernels:
                    IF.set_fast_decode(model, None, enabled=False)
                else:
                    FA.set_mode(model, "prefill")
                    ist.set_experts(model, "grouped_mm")
                q = x[:, n_ctx:]
                for a in range(0, q.shape[1], 1024):
                    lg = model(q[:, a:a + 1024], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
                first = RW.sample_first(lg, args.temperature)

                if use_fast_kernels:
                    IF.set_fast_decode(model, cache, enabled=True)
                else:
                    FA.set_mode(model, "decode")
                    ist.set_experts(model, "batched_mm")
                g = RW.GraphedRowsDecode(model, cache, first, n, args.max_new, args.temperature)
                torch.cuda.synchronize()
                td = time.time()
                steps = g.run_until([EOS], burst=32)
                torch.cuda.synchronize()
                decode_s = time.time() - td
                final_pos = int(g.pos.item())
                toks = g.tokens[0, :steps].tolist()
                r = parse(tok, toks)
                r["judge"] = r["pred"] == meta["answer"]
                r["judge_or_forced"] = r["judge"]

                sparsity = None
                if args.mode != "dense":
                    sel = rows.sel[(RW.FULL_VISITS[-1], 0)]
                    if hasattr(sel, "w_buf"):
                        if getattr(sel, "_is_logw", False):
                            nz = float((~torch.isinf(sel.w_buf[:sel.HQ])).float().sum(-1).mean())
                        else:
                            nz = float((sel.w_buf[:sel.HQ] > 0).float().sum(-1).mean())
                    else:
                        nz = float(sel.S)
                    L_fin = max(final_pos, n + 1)
                    sparsity = {
                        "S": int(sel.S),
                        "k_h": int(sel.k_h),
                        "m": int(sel.m),
                        "L_final": L_fin,
                        "S_over_L_pct": round(100.0 * sel.S / L_fin, 3),
                        "mean_nonzero_keys": round(nz, 1),
                        "nonzero_over_L_pct": round(100.0 * nz / L_fin, 3),
                        "target_budget_pct": round(100.0 * args.budget, 3),
                    }

                if (not r["finished"] or r["pred"] is None) and args.budget_force:
                    if use_fast_kernels:
                        IF.linearize_ring_cache(cache, final_pos)
                        IF.set_fast_decode(model, None, enabled=False)
                    else:
                        FA.set_mode(model, "prefill")
                        ist.set_experts(model, "grouped_mm")
                    fx = torch.tensor(force_suffix, device=dev)[None]
                    lg_f = model(fx, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
                    lp = torch.log_softmax(lg_f[lid], -1)
                    fpred = "ABCD"[int(lp.argmax())]
                    r["forced_pred"] = fpred
                    r["forced_judge"] = fpred == meta["answer"]
                    r["judge_or_forced"] = r["judge"] if r["pred"] is not None else r["forced_judge"]

                peak_gb = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
                decode_steps = max(steps - 3, 1)
                rec = {
                    "_id": _id, "domain": meta["domain"], "difficulty": meta["difficulty"],
                    "length": meta["length"], "answer": meta["answer"], "n_raw": meta["n_raw"],
                    "n_prompt": n, "n_ctx": n_ctx, "effort": args.effort, "mode": args.mode,
                    "budget": args.budget, "fast": str(fast), "fast_kernels": use_fast_kernels,
                    "max_new": args.max_new,
                    "prefill_s": round(prefill_s, 2), "ssa_build_s": round(build_s, 2),
                    "decode_s": round(decode_s, 2), "decode_steps": decode_steps,
                    "ms_per_step": round(1000 * decode_s / decode_steps, 2),
                    "peak_mem_gb": peak_gb, "budget_tokens": rows.budget_tokens,
                    "sparsity": sparsity,
                    "result": r, "total_sample_s": round(time.time() - ts, 2),
                }
                del g, rows, cache
                RW.Rows.uninstall()
                if use_fast_kernels:
                    IF.set_fast_decode(model, None, enabled=False)
                else:
                    FA.set_mode(model, "prefill")
            torch.cuda.empty_cache()
        except Exception:
            rec = {"_id": _id, "error": traceback.format_exc()[-2500:]}
            RW.Rows.uninstall()
            if use_fast_kernels:
                IF.set_fast_decode(model, None, enabled=False)
            torch.cuda.empty_cache()

        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        recs.append(rec)
        summ = _summarize_eval(recs)
        if "result" in rec:
            rr = rec["result"]
            fstr = f" forced={rr['forced_pred']}({rr['forced_judge']})" if "forced_pred" in rr else ""
            sstr = f" sp={rec['sparsity']['nonzero_over_L_pct']:.2f}%(S={rec['sparsity']['S']})" if rec.get("sparsity") else ""
            print(
                f"[{time.time() - t0:7.1f}s] [{k + 1}/{len(todo)}] {_id[:8]} {meta['length']:6s}/{meta['difficulty']:4s} "
                f"L={rec['n_prompt']:6d} pre={rec['prefill_s']:5.1f}s dec={rec['decode_s']:5.1f}s "
                f"gen={rr['n_gen']:5d} ({rec['ms_per_step']:4.1f}ms/st) mem={rec['peak_mem_gb']:4.1f}G{sstr} "
                f"pred={rr['pred']}/ans={meta['answer']} ok={rr['judge']} fin={rr['finished']}{fstr} | "
                f"CUMUL n={summ['n']} acc={summ['overall'][0]}% "
                f"(S={summ['short'][0]} M={summ['medium'][0]} L={summ['long'][0]}) unfin={summ['unfinished']}",
                flush=True,
            )
        else:
            print(f"[{time.time() - t0:7.1f}s] [{k + 1}/{len(todo)}] ERROR {_id}: {rec['error'][-400:]}", flush=True)

    print("SUMMARY_JSON " + json.dumps(_summarize_eval(recs), indent=2))


def main():
    p = argparse.ArgumentParser(description="Local Inkling 2 Mini sparse attention runner")
    p.add_argument("--model-path", default=MODEL_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prep", help="Download & tokenize LongBench v2")
    sp.add_argument("--max-len", type=int, default=120000)
    sp.add_argument("--effort", default="high")
    sp.set_defaults(fn=cmd_prep)

    sp = sub.add_parser("tiny", help="Small random-Inkling correctness tests")
    sp.set_defaults(fn=cmd_tiny)

    sp = sub.add_parser("opbreak3", help="SSA v3 vs FlashInfer dense operator timings")
    sp.add_argument("--contexts", default="32768,65536,131072,262144,524288,1048576")
    sp.set_defaults(fn=cmd_opbreak3)

    sp = sub.add_parser("checks", help="Real Inkling-2-Mini equivalence & 120k checks")
    sp.add_argument("--max-len", type=int, default=120000)
    sp.set_defaults(fn=cmd_checks)

    sp = sub.add_parser("bench", help="Operator + real-model prefill/decode benchmarks")
    sp.add_argument("--max-len", type=int, default=120000)
    sp.set_defaults(fn=cmd_bench)

    sp = sub.add_parser("run2", help="Resumable LongBench v2 run (direct + optional reasoning)")
    sp.add_argument("--tag", default="lb2_main")
    sp.add_argument("--max-len", type=int, default=120000)
    sp.add_argument("--effort", default="low")
    sp.add_argument("--modes", default="dense,ssa,pqc")
    sp.add_argument("--budget", type=float, default=0.02)
    sp.add_argument("--heavy-share", type=float, default=1.0 / 3.0)
    sp.add_argument("--fast", default="v3")
    sp.add_argument("--n-reason", type=int, default=0)
    sp.add_argument("--reason-seed", type=int, default=1)
    sp.add_argument("--max-new", type=int, default=2048)
    sp.add_argument("--temperature", type=float, default=1.0)
    sp.add_argument("--chunk", type=int, default=8192)
    sp.add_argument("--limit", type=int, default=0)
    sp.set_defaults(fn=cmd_run2)

    sp = sub.add_parser("analyze", help="Analyze LongBench v2 results")
    sp.add_argument("--tag", default="lb2_main")
    sp.add_argument("--modes", default="dense,ssa,pqc")
    sp.set_defaults(fn=cmd_analyze)

    sp = sub.add_parser("eval", help="Zero-copy B=1 LongBench v2 reasoning eval (dense or sparse, up to 512k)")
    sp.add_argument("--tag", required=True)
    sp.add_argument("--mode", default="dense", choices=["dense", "ssa", "pqc"])
    sp.add_argument("--max-len", type=int, default=512000)
    sp.add_argument("--effort", default="high")
    sp.add_argument("--max-new", type=int, default=16384)
    sp.add_argument("--temperature", type=float, default=1.0)
    sp.add_argument("--budget", type=float, default=0.02)
    sp.add_argument("--heavy-share", type=float, default=1.0 / 3.0)
    sp.add_argument("--fast", default="v6")
    sp.add_argument("--no-fast-kernels", action="store_true", help="Disable inkling_fast fused Triton kernels")
    sp.add_argument("--chunk", type=int, default=8192)
    sp.add_argument("--order", default="stratified", choices=["stratified", "longest", "shortest", "dataset"])
    sp.add_argument("--order-seed", type=int, default=42)
    sp.add_argument("--seed-offset", type=int, default=0)
    sp.add_argument("--budget-force", action="store_true", help="Also log forced answer if unfinished (non-destructive)")
    sp.add_argument("--limit", type=int, default=0)
    sp.set_defaults(fn=cmd_eval)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
