#!/usr/bin/env python3
"""Micro-benchmark and autotune MoE GEMV, split-K SWA, and fused QKV GEMV on H100."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


def time_us(fn, iters=100, warmup=20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters // 10):
        g.replay()
    t1.record()
    torch.cuda.synchronize()
    return 1000.0 * t0.elapsed_time(t1) / iters


# ---- MoE Gate+Up+SwiGLU with split-K / different tilings ----
@triton.jit
def _moe_gu_v2(
    X, W, EIDS, OUT,
    TOP_K, INTER, HIDDEN: tl.constexpr,
    sxm, swe, swn, som,
    GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_mk = tl.program_id(1)
    tok = pid_mk // TOP_K
    e = tl.load(EIDS + pid_mk).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < INTER
    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    x_base = X + tok * sxm
    wg_base = W + e * swe + offs_n[:, None] * swn
    wu_base = W + e * swe + (offs_n + INTER)[:, None] * swn
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        xv = tl.load(x_base + offs_k).to(tl.float32)
        wg = tl.load(wg_base + offs_k[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        wu = tl.load(wu_base + offs_k[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        acc_g += tl.sum(wg * xv[None, :], axis=1)
        acc_u += tl.sum(wu * xv[None, :], axis=1)
    tg = (2.0 * tl.sigmoid(2.0 * (acc_g / GATE_CAP)) - 1.0) * GATE_CAP
    tu = (2.0 * tl.sigmoid(2.0 * (acc_u / UP_CAP)) - 1.0) * UP_CAP
    val = tg * tl.sigmoid(acc_g) * tu
    tl.store(OUT + pid_mk * som + offs_n, val.to(OUT.dtype.element_ty), mask=n_ok)


# Split-E down projection: each CTA computes 1 expert (or E_PER_CTA experts) for BLOCK_N outputs,
# writing partial [TOP_K, HIDDEN] -> tiny 2us reduction (or atomic_add)
@triton.jit
def _moe_down_splite(
    H, W, EIDS, WEIGHTS, PARTIAL,
    TOP_K, HIDDEN, INTER: tl.constexpr,
    shm, swe, swn, sp_mk,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_mk = tl.program_id(1)
    e = tl.load(EIDS + pid_mk).to(tl.int64)
    rw = tl.load(WEIGHTS + pid_mk).to(tl.float32)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < HIDDEN
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    h_base = H + pid_mk * shm
    w_base = W + e * swe + offs_n[:, None] * swn
    for k0 in range(0, INTER, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        hv = tl.load(h_base + offs_k).to(tl.float32)
        wv = tl.load(w_base + offs_k[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * hv[None, :], axis=1)
    tl.store(PARTIAL + pid_mk * sp_mk + offs_n, acc * rw, mask=n_ok)


@triton.jit
def _moe_reduce_e(PARTIAL, OUT, TOP_K: tl.constexpr, HIDDEN, sp_mk, so, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    tok = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < HIDDEN
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for ki in tl.static_range(TOP_K):
        acc += tl.load(PARTIAL + (tok * TOP_K + ki) * sp_mk + offs_n, mask=n_ok, other=0.0)
    tl.store(OUT + tok * so + offs_n, acc.to(OUT.dtype.element_ty), mask=n_ok)


# Atomic version (zero partial buffer, zero second launch, deterministic enough? let's compare speed!)
@triton.jit
def _moe_down_atomic(
    H, W, EIDS, WEIGHTS, OUT_FP32,
    TOP_K, HIDDEN, INTER: tl.constexpr,
    shm, swe, swn, so,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_mk = tl.program_id(1)
    tok = pid_mk // TOP_K
    e = tl.load(EIDS + pid_mk).to(tl.int64)
    rw = tl.load(WEIGHTS + pid_mk).to(tl.float32)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < HIDDEN
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    h_base = H + pid_mk * shm
    w_base = W + e * swe + offs_n[:, None] * swn
    for k0 in range(0, INTER, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        hv = tl.load(h_base + offs_k).to(tl.float32)
        wv = tl.load(w_base + offs_k[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * hv[None, :], axis=1)
    tl.atomic_add(OUT_FP32 + tok * so + offs_n, acc * rw, mask=n_ok)


# ---- Split-K Sliding Window Decode ----
@triton.jit
def _swa_ring_write_and_split(
    Q, K_NEW, V_NEW, K_CACHE, V_CACHE, TB, POS, OP, ML,
    sqb, sqh, sknb, sknh, skb, skh, skn, svb, svh, svn, stb, sth,
    L0_RING, qk_scale,
    N_SPLIT: tl.constexpr, HQ: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
    WIN: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    hk = tl.program_id(0)
    sp = tl.program_id(1)
    b = tl.program_id(2)
    pos = tl.load(POS).to(tl.int32)
    slot = (pos - L0_RING) & (WIN - 1)
    offs_d = tl.arange(0, D)
    kbase = K_CACHE + b * skb + hk * skh
    vbase = V_CACHE + b * svb + hk * svh
    per = WIN // N_SPLIT
    start = sp * per
    end = start + per
    # Only the split owning `slot` writes the new K/V before reading! Zero cross-CTA race!
    if (slot >= start) & (slot < end):
        kn = tl.load(K_NEW + b * sknb + hk * sknh + offs_d)
        vn = tl.load(V_NEW + b * sknb + hk * sknh + offs_d)
        tl.store(kbase + slot * skn + offs_d, kn)
        tl.store(vbase + slot * svn + offs_d, vn)
        tl.debug_barrier()
    offs_g = tl.arange(0, GP)
    g_ok = offs_g < G
    heads = hk * G + offs_g
    q = tl.load(Q + b * sqb + heads[:, None] * sqh + offs_d[None, :], mask=g_ok[:, None], other=0.0)
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for st in range(start, end, BLOCK_N):
        offs_n = st + tl.arange(0, BLOCK_N)
        k = tl.load(kbase + offs_n[None, :] * skn + offs_d[:, None])
        s = tl.dot(q, k) * qk_scale
        dist = (slot - offs_n) & (WIN - 1)
        tb = tl.load(TB + b * stb + heads[:, None] * sth + dist[None, :], mask=g_ok[:, None], other=0.0).to(tl.float32)
        s = s + tb * 1.4426950408889634
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vbase + offs_n[:, None] * svn + offs_d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    base = (b * HQ + heads) * N_SPLIT + sp
    tl.store(OP + base[:, None] * D + offs_d[None, :], acc, mask=g_ok[:, None])
    tl.store(ML + base * 2, m_i, mask=g_ok)
    tl.store(ML + base * 2 + 1, l_i, mask=g_ok)


@triton.jit
def _swa_merge(OP, ML, SNK, O, ssb, ssh, sob, soh, HQ: tl.constexpr, N_SPLIT: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // HQ
    h = pid % HQ
    offs_s = tl.arange(0, N_SPLIT)
    offs_d = tl.arange(0, D)
    m = tl.load(ML + (pid * N_SPLIT + offs_s) * 2)
    l = tl.load(ML + (pid * N_SPLIT + offs_s) * 2 + 1)
    acc = tl.load(OP + (pid * N_SPLIT + offs_s)[:, None] * D + offs_d[None, :])
    sk = tl.load(SNK + b * ssb + h * ssh).to(tl.float32) * 1.4426950408889634
    mx = tl.maximum(tl.max(m, 0), sk)
    w = tl.exp2(m - mx)
    num = tl.sum(acc * w[:, None], 0)
    den = tl.sum(l * w, 0) + tl.exp2(sk - mx)
    tl.store(O + b * sob + h * soh + offs_d, (num / den).to(O.dtype.element_ty))


def main():
    dev = "cuda"
    torch.manual_seed(0)
    E, H, I, K = 128, 2304, 1152, 8
    x = torch.randn(1, H, device=dev, dtype=torch.bfloat16)
    gu = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) * 0.02
    dn = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) * 0.02
    eids = torch.randperm(E, device=dev)[:K]
    w = torch.softmax(torch.randn(K, device=dev), dim=0)
    h_buf = torch.empty(K, I, device=dev, dtype=torch.bfloat16)
    part = torch.empty(K, H, device=dev, dtype=torch.float32)
    out = torch.empty(1, H, device=dev, dtype=torch.bfloat16)

    print("=== MoE GATE+UP+SWIGLU (x48 layers = ms/step) ===")
    for bn in (8, 16, 32):
        for bk in (128, 256):
            for nw in (2, 4, 8):
                for ns in (2, 3):
                    fn = lambda bn=bn, bk=bk, nw=nw, ns=ns: _moe_gu_v2[(triton.cdiv(I, bn), K)](
                        x, gu, eids, h_buf, K, I, H, x.stride(0), gu.stride(0), gu.stride(1), h_buf.stride(0),
                        GATE_CAP=4.0, UP_CAP=25.0, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns,
                    )
                    try:
                        us = time_us(fn)
                        if us < 45:
                            print(f"  gu bn={bn:2d} bk={bk:3d} nw={nw} ns={ns}: {us:5.1f} us  (x48 = {us*48/1000:.2f} ms)")
                    except Exception:
                        pass

    print("=== MoE DOWN SPLIT-E + REDUCE (x48 layers = ms/step) ===")
    for bn in (16, 32, 64):
        for bk in (64, 128, 256):
            for nw in (2, 4, 8):
                def fn(bn=bn, bk=bk, nw=nw):
                    _moe_down_splite[(triton.cdiv(H, bn), K)](
                        h_buf, dn, eids, w, part, K, H, I, h_buf.stride(0), dn.stride(0), dn.stride(1), part.stride(0),
                        BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=2,
                    )
                    _moe_reduce_e[(triton.cdiv(H, 128), 1)](part, out, K, H, part.stride(0), out.stride(0), BLOCK_N=128, num_warps=4)
                try:
                    us = time_us(fn)
                    if us < 35:
                        print(f"  dn_splite bn={bn:2d} bk={bk:3d} nw={nw}: {us:5.1f} us  (x48 = {us*48/1000:.2f} ms)")
                except Exception:
                    pass

    print("=== SWA RING SPLIT-K (x40 layers = ms/step) ===")
    q = torch.randn(1, 24, 128, device=dev, dtype=torch.bfloat16)
    kn = torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16)
    vn = torch.randn(1, 8, 128, device=dev, dtype=torch.bfloat16)
    kc = torch.randn(1, 8, 1024, 128, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(1, 8, 1024, 128, device=dev, dtype=torch.bfloat16)
    tb = torch.randn(1, 24, 1024, device=dev, dtype=torch.bfloat16)
    sk = torch.randn(1, 24, device=dev, dtype=torch.bfloat16)
    pos = torch.tensor([2048], device=dev, dtype=torch.long)
    o = torch.empty(1, 24, 128, device=dev, dtype=torch.bfloat16)
    for nsp in (4, 8, 16):
        op = torch.empty(24 * nsp, 128, device=dev, dtype=torch.float32)
        ml = torch.empty(24 * nsp, 2, device=dev, dtype=torch.float32)
        for bn in (32, 64):
            if 1024 // nsp < bn:
                continue
            def fn(nsp=nsp, bn=bn, op=op, ml=ml):
                _swa_ring_write_and_split[(8, nsp, 1)](
                    q, kn, vn, kc, vc, tb, pos, op, ml,
                    q.stride(0), q.stride(1), kn.stride(0), kn.stride(1),
                    kc.stride(0), kc.stride(1), kc.stride(2),
                    vc.stride(0), vc.stride(1), vc.stride(2),
                    tb.stride(0), tb.stride(1), 2048, 128 ** -0.5 * 1.4426950408889634,
                    N_SPLIT=nsp, HQ=24, G=3, GP=16, WIN=1024, BLOCK_N=bn, D=128, num_warps=4, num_stages=2,
                )
                _swa_merge[(24,)](op, ml, sk, o, sk.stride(0), sk.stride(1), o.stride(0), o.stride(1), HQ=24, N_SPLIT=nsp, D=128)
            us = time_us(fn)
            print(f"  swa n_split={nsp:2d} bn={bn:2d}: {us:5.1f} us  (x40 = {us*40/1000:.2f} ms)")

    print("=== FUSED QKV+GATE+REL+SINK GEMV vs 6 SEPARATE (x48 layers = ms/step) ===")
    ws = [torch.randn(d, H, device=dev, dtype=torch.bfloat16) * 0.02 for d in (3072, 1024, 1024, 3072, 384, 24)]
    w_cat = torch.cat(ws, dim=0).contiguous()
    u_sep = time_us(lambda: [x @ wi.T for wi in ws])
    u_cat = time_us(lambda: x @ w_cat.T)
    print(f"  6 separate linear: {u_sep:5.1f} us (x48={u_sep*48/1000:.2f}ms) vs 1 fused linear: {u_cat:5.1f} us (x48={u_cat*48/1000:.2f}ms)")


if __name__ == "__main__":
    main()
