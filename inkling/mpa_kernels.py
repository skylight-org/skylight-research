"""Fused Triton decode kernels for multipole attention (MPA): one query token per row, CUDA-graph safe.

Per full-attention visit and KV head h (G = 3 query heads share it, padded to 16 rows for tensor cores):

  scan   grid (Hkv, NSPLIT + NB)
         programs sp < NSPLIT stream the cluster summaries (mu_k, mu_v, s: bf16, 768 B per cluster):
             z = q^ BW,  kappa_C = (z*z).s_C,  ell_C = log n_C + q^.mu_C + kappa_C / 2
         write ell / kappa per cluster and a split partial (m, l, sum w mu_v, sum w s) of the far field.
         programs sp >= NSPLIT compute exactly the sink block [0, 128) and the band [A_end, L) with the bias table.
  open   grid (Hkv, NE)
         reduce the scan partials to the estimated normalizer Z(q), test each cluster of its range
             max_g  exp(ell_Cg - log Z_g) * kappa_Cg  >  tau        (Barnes-Hut opening criterion)
         compact the opened ones, then compute their keys exactly (the far region of the cache is stored
         cluster-contiguous: beyond 1024 tokens Inkling's logits do not depend on position, so the order of those
         keys is free) and emit a partial that cancels their far-field term.
  merge  grid (HQ,)
         combine all partials and the sink:  out = (sum w v + MBW (sum w s  (.)  z)) / Z.

Everything is read once: HBM bytes per far key ~ 768 / nbar (summaries) + opened fraction * 512 (K and V).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

SINKN, BAND = 128, 1024


@triton.jit
def _mpa_scan_kernel(Q, BW, MK, MV, S, LOGN, K, V, TAB, Lp, Zb, ELL, KAP, PM, PL, PV, PT,
                     sq_h, sk_h, sk_n, sv_h, sv_n, st_h, scaling, C, CMAX, CPS, A_end,
                     G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BC: tl.constexpr, BN: tl.constexpr,
                     NSPLIT: tl.constexpr, NB: tl.constexpr, NP: tl.constexpr, SINKN: tl.constexpr,
                     BAND: tl.constexpr, ZPRE: tl.constexpr):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    g = tl.arange(0, GP)
    gm = g < G
    d = tl.arange(0, D)
    NEG_INF = -float("inf")
    q = tl.load(Q + (h * G + g)[:, None] * sq_h + d[None, :], mask=gm[:, None], other=0.0).to(tl.float32) * scaling
    qb = q.to(tl.bfloat16)
    m_i = tl.full([GP], NEG_INF, tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    accv = tl.zeros([GP, D], tl.float32)
    acct = tl.zeros([GP, D], tl.float32)
    if sp < NSPLIT:
        if ZPRE:
            z = tl.load(Zb + (h * GP + g)[:, None] * D + d[None, :])                # from _mpa_z_kernel
        else:
            bw = tl.load(BW + h * D * D + d[:, None] * D + d[None, :])
            z = tl.dot(qb, bw)                                                      # [GP, D], bf16 MMA
            if sp == 0:
                tl.store(Zb + (h * GP + g)[:, None] * D + d[None, :], z)
        z2 = (z * z).to(tl.bfloat16)
        c_lo = sp * CPS
        c_hi = tl.minimum(c_lo + CPS, C)
        for c0 in range(c_lo, c_hi, BC):
            ci = c0 + tl.arange(0, BC)
            cm = ci < c_hi
            off = (h * CMAX + ci)[:, None] * D + d[None, :]
            mk = tl.load(MK + off, mask=cm[:, None], other=0.0)
            sv = tl.load(S + off, mask=cm[:, None], other=0.0)
            ln = tl.load(LOGN + h * CMAX + ci, mask=cm, other=NEG_INF)
            kap = tl.dot(z2, tl.trans(sv))                                          # [GP, BC]
            ell = ln[None, :] + tl.dot(qb, tl.trans(mk)) + 0.5 * kap
            ok = gm[:, None] & cm[None, :]
            ell = tl.where(ok, ell, NEG_INF)
            eo = (h * G + g)[:, None] * CMAX + ci[None, :]
            tl.store(ELL + eo, ell, mask=ok)
            tl.store(KAP + eo, kap, mask=ok)
            m_new = tl.maximum(m_i, tl.max(ell, 1))
            m_s = tl.where(m_new == NEG_INF, 0.0, m_new)
            p = tl.exp(ell - m_s[:, None])
            alpha = tl.exp(m_i - m_s)
            l_i = l_i * alpha + tl.sum(p, 1)
            mv = tl.load(MV + off, mask=cm[:, None], other=0.0)
            pb = p.to(tl.bfloat16)
            accv = accv * alpha[:, None] + tl.dot(pb, mv)
            acct = acct * alpha[:, None] + tl.dot(pb, sv)
            m_i = m_new
    else:
        Lv = tl.load(Lp).to(tl.int32)
        pos = Lv - 1
        nband = SINKN + (Lv - A_end)
        j = sp - NSPLIT
        for b0 in range(j * BN, nband, NB * BN):
            bi = b0 + tl.arange(0, BN)
            bm = bi < nband
            kp = tl.where(bi < SINKN, bi, A_end + bi - SINKN)
            kt = tl.load(K + h * sk_h + kp[:, None] * sk_n + d[None, :], mask=bm[:, None], other=0.0)
            s = tl.dot(qb, tl.trans(kt))                                            # [GP, BN]
            dist = pos - kp
            inb = bm & (dist >= 0) & (dist < BAND)
            bias = tl.load(TAB + (h * G + g)[:, None] * st_h + dist[None, :], mask=gm[:, None] & inb[None, :],
                           other=0.0).to(tl.float32)
            ok = gm[:, None] & (bm & (dist >= 0))[None, :]
            s = tl.where(ok, s + bias, NEG_INF)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_s = tl.where(m_new == NEG_INF, 0.0, m_new)
            p = tl.exp(s - m_s[:, None])
            alpha = tl.exp(m_i - m_s)
            l_i = l_i * alpha + tl.sum(p, 1)
            vt = tl.load(V + h * sv_h + kp[:, None] * sv_n + d[None, :], mask=bm[:, None], other=0.0)
            accv = accv * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt)
            m_i = m_new
    slot = h * NP + sp
    tl.store(PM + slot * GP + g, m_i)
    tl.store(PL + slot * GP + g, l_i)
    po = (slot * G + g)[:, None] * D + d[None, :]
    tl.store(PV + po, accv, mask=gm[:, None])
    tl.store(PT + po, acct, mask=gm[:, None])



@triton.jit
def _mpa_open_kernel(Q, K, V, MV, S, ELL, KAP, CST, SINKS, PM, PL, PV, PT, LC, LS, LE, CNT, FSTR,
                     sq_h, sk_h, sk_n, sv_h, sv_n, ss_h, scaling, tau, C, CMAX, CPS, CPE,
                     G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BC: tl.constexpr, BN: tl.constexpr,
                     NSPLIT: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr, NE: tl.constexpr,
                     NP: tl.constexpr, SINKN: tl.constexpr, FORCE: tl.constexpr, KO: tl.constexpr,
                     NB: tl.constexpr):
    h = tl.program_id(0)
    e = tl.program_id(1)
    g = tl.arange(0, GP)
    gm = g < G
    d = tl.arange(0, D)
    NEG_INF = -float("inf")
    # estimated normalizer Z(q) from the scan partials (far field + band) and the sink
    sl = tl.arange(0, NSP)
    slm = sl < NS
    pm = tl.load(PM + (h * NP + sl)[:, None] * GP + g[None, :], mask=slm[:, None] & gm[None, :], other=NEG_INF)
    pl = tl.load(PL + (h * NP + sl)[:, None] * GP + g[None, :], mask=slm[:, None] & gm[None, :], other=0.0)
    sk = tl.load(SINKS + (h * G + g) * ss_h, mask=gm, other=NEG_INF).to(tl.float32)
    M = tl.maximum(tl.max(pm, 0), sk)
    Ms = tl.where(M == NEG_INF, 0.0, M)
    Z = tl.sum(pl * tl.exp(pm - Ms[None, :]), 0) + tl.exp(sk - Ms)
    invZ = tl.where(gm, 1.0 / tl.where(gm, Z, 1.0), 0.0)
    # opening test over this program's clusters (sub-range e % KO of scan split e // KO): opened clusters and their
    # key ranges are compacted into LC / LS / LE
    s_lo = (e // KO) * CPS
    c_lo = s_lo + (e % KO) * CPE
    c_hi = tl.minimum(tl.minimum(c_lo + CPE, s_lo + CPS), C)
    base = (h * NE + e) * CPE
    cnt = tl.full([], 0, tl.int32)
    for c0 in range(c_lo, c_hi, BC):
        ci = c0 + tl.arange(0, BC)
        cm = ci < c_hi
        eo = (h * G + g)[:, None] * CMAX + ci[None, :]
        okm = gm[:, None] & cm[None, :]
        ell = tl.load(ELL + eo, mask=okm, other=NEG_INF)
        kap = tl.load(KAP + eo, mask=okm, other=0.0)
        score = tl.max(tl.where(okm, tl.exp(ell - Ms[:, None]) * invZ[:, None] * kap, 0.0), 0)
        if FORCE > 0:
            op = cm & ((ci % FORCE) == 0)
        elif FORCE == -1:                                                            # per-head stride (timing)
            op = cm & ((ci % tl.load(FSTR + h)) == 0)
        else:
            op = cm & (score > tau)
        opi = op.to(tl.int32)
        posn = cnt + tl.cumsum(opi, 0) - opi
        cs = tl.load(CST + h * (CMAX + 1) + ci, mask=op, other=0)
        ce = tl.load(CST + h * (CMAX + 1) + ci + 1, mask=op, other=0)
        tl.store(LC + base + posn, ci, mask=op)
        tl.store(LS + base + posn, cs, mask=op)
        tl.store(LE + base + posn, ce, mask=op)
        cnt += tl.sum(opi, 0)
    tl.store(CNT + h * NE + e, cnt)
    tl.debug_barrier()
    # exact attention over the opened clusters minus their far-field terms, all in the fixed scale Ms (exact logits
    # of opened keys sit within a few nats of their cluster's log-mass, which is <= Ms)
    q = tl.load(Q + (h * G + g)[:, None] * sq_h + d[None, :], mask=gm[:, None], other=0.0).to(tl.float32) * scaling
    qb = q.to(tl.bfloat16)
    l_x = tl.zeros([GP], tl.float32)
    acc_v = tl.zeros([GP, D], tl.float32)
    acc_t = tl.zeros([GP, D], tl.float32)
    for i in range(0, cnt):
        c = tl.load(LC + base + i)
        st = tl.load(LS + base + i)
        en = tl.load(LE + base + i)
        a = tl.exp(tl.load(ELL + (h * G + g) * CMAX + c, mask=gm, other=NEG_INF) - Ms)
        mvc = tl.load(MV + (h * CMAX + c) * D + d).to(tl.float32)
        svc = tl.load(S + (h * CMAX + c) * D + d).to(tl.float32)
        l_x -= a
        acc_v -= a[:, None] * mvc[None, :]
        acc_t -= a[:, None] * svc[None, :]
        for k0 in range(st, en, BN):
            ki = k0 + tl.arange(0, BN)
            km = ki < en
            kp = SINKN + ki
            kt = tl.load(K + h * sk_h + kp[:, None] * sk_n + d[None, :], mask=km[:, None], other=0.0)
            vt = tl.load(V + h * sv_h + kp[:, None] * sv_n + d[None, :], mask=km[:, None], other=0.0)
            s = tl.dot(qb, tl.trans(kt))
            p = tl.where(gm[:, None] & km[None, :], tl.exp(tl.minimum(s - Ms[:, None], 80.0)), 0.0)
            l_x += tl.sum(p, 1)
            acc_v += tl.dot(p.to(tl.bfloat16), vt)
    # one output partial in the common scale Ms (>= every scan / band partial max): the correction above, plus scan
    # split e // KO (absorbed by its first sub-range), plus the NB band partials (absorbed by program 0)
    first = (e % KO) == 0
    sp = h * NP + e // KO
    fp = tl.where(first, tl.exp(tl.load(PM + sp * GP + g) - Ms), 0.0)
    l_x += fp * tl.where(first, tl.load(PL + sp * GP + g), 0.0)
    po = (sp * G + g)[:, None] * D + d[None, :]
    acc_v += fp[:, None] * tl.where(first, tl.load(PV + po, mask=gm[:, None], other=0.0), 0.0)
    acc_t += fp[:, None] * tl.where(first, tl.load(PT + po, mask=gm[:, None], other=0.0), 0.0)
    if e == 0:
        for b in tl.static_range(NB):
            sb = h * NP + NSPLIT + b
            fb = tl.exp(tl.load(PM + sb * GP + g) - Ms)
            l_x += fb * tl.load(PL + sb * GP + g)
            pb = (sb * G + g)[:, None] * D + d[None, :]
            acc_v += fb[:, None] * tl.load(PV + pb, mask=gm[:, None], other=0.0)
    so = h * NP + NS + e
    tl.store(PM + so * GP + g, Ms)
    tl.store(PL + so * GP + g, l_x)
    po = (so * G + g)[:, None] * D + d[None, :]
    tl.store(PV + po, acc_v, mask=gm[:, None])
    tl.store(PT + po, acc_t, mask=gm[:, None])


@triton.jit
def _mpa_merge_kernel(PM, PL, PV, PT, Zb, MBW, SINKS, OUT, ss_h, so_h,
                      G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, NS: tl.constexpr, NP: tl.constexpr,
                      CH: tl.constexpr):
    """All open partials are in the same scale Ms: a plain sum, then the tilt and the sink."""
    r = tl.program_id(0)                       # query head
    h = r // G
    gg = r % G
    d = tl.arange(0, D)
    sk = tl.load(SINKS + r * ss_h).to(tl.float32)
    Ms = tl.load(PM + (h * NP + NS) * GP + gg)
    Z = tl.exp(sk - Ms)
    accv = tl.zeros([D], tl.float32)
    acct = tl.zeros([D], tl.float32)
    for c0 in range(NS, NP, CH):
        sl = c0 + tl.arange(0, CH)
        slm = sl < NP
        Z += tl.sum(tl.load(PL + (h * NP + sl) * GP + gg, mask=slm, other=0.0), 0)
        po = ((h * NP + sl) * G + gg)[:, None] * D + d[None, :]
        accv += tl.sum(tl.load(PV + po, mask=slm[:, None], other=0.0), 0)
        acct += tl.sum(tl.load(PT + po, mask=slm[:, None], other=0.0), 0)
    z = tl.load(Zb + (h * GP + gg) * D + d)
    u = acct * z
    mbw = tl.load(MBW + h * D * D + d[:, None] * D + d[None, :])                  # MBW[i, j]
    tilt = tl.sum(mbw * u[None, :], 1)
    o = (accv + tilt) / Z
    tl.store(OUT + r * so_h + d, o.to(OUT.dtype.element_ty))


@triton.jit
def _mpa_z_kernel(Q, BW, Zb, sq_h, scaling, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    q = tl.load(Q + (h * G + g)[:, None] * sq_h + d[None, :], mask=(g < G)[:, None], other=0.0).to(tl.float32)
    bw = tl.load(BW + h * D * D + d[:, None] * D + d[None, :])
    tl.store(Zb + (h * GP + g)[:, None] * D + d[None, :], tl.dot((q * scaling).to(tl.bfloat16), bw))


class MPAKernelState:
    """Per-visit decode buffers: bf16 summaries, log-counts, cluster starts and the two D x D maps."""

    def __init__(self, MK, MV, S, LOGN, CST, BW, MBW, A_end: int):
        self.MK, self.MV, self.S, self.LOGN, self.CST = MK, MV, S, LOGN, CST
        self.BW, self.MBW = BW.float().contiguous(), MBW.float().contiguous()
        self.BWb = self.BW.to(torch.bfloat16).contiguous()
        self.Hkv, self.C, self.D = MK.shape
        self.A_end = int(A_end)
        self.n = (CST[:, 1:] - CST[:, :-1]).float()

    @classmethod
    def from_ref(cls, st, keys: torch.Tensor, values: torch.Tensor, permute: bool = True) -> "MPAKernelState":
        """From an mpa.MPAState; with permute=True the far region [128, A_end) of keys/values ([Hkv, max_len, D],
        one row of the cache) is rewritten in place in cluster order."""
        bf = torch.bfloat16
        logn = torch.where(st.n > 0, st.n.clamp(min=1).log(), torch.full_like(st.n, float("-inf")))
        cst = torch.cat([st.cstart, st.cstart[:, -1:] + st.n[:, -1:].long()], 1).to(torch.int32)
        if permute:
            for h in range(keys.shape[0]):
                p = st.perm[h].long()
                keys[h, SINKN:st.A_end] = keys[h, p]
                values[h, SINKN:st.A_end] = values[h, p]
        return cls(st.mk.to(bf).contiguous(), st.mv.to(bf).contiguous(), st.s.to(bf).contiguous(),
                   logn.float().contiguous(), cst.contiguous(), st.BW, st.MBW, st.A_end)

    @classmethod
    def synthetic(cls, Hkv: int, n_far: int, D: int, A_end: int, nbar: int = 64, device="cuda", seed: int = 0):
        """Random summaries of the right shapes (timing only)."""
        g = torch.Generator(device=device).manual_seed(seed)
        C = max(1, n_far // nbar)
        bf = torch.bfloat16
        mk = (torch.randn(Hkv, C, D, generator=g, device=device) * 0.3).to(bf)
        mv = (torch.randn(Hkv, C, D, generator=g, device=device) * 0.3).to(bf)
        s = (torch.rand(Hkv, C, D, generator=g, device=device) * 0.05).to(bf)
        logn = torch.full((Hkv, C), math.log(nbar), device=device)
        cst = (torch.arange(C + 1, device=device, dtype=torch.int32) * nbar).clamp(max=n_far)[None].repeat(Hkv, 1)
        BW = torch.linalg.qr(torch.randn(Hkv, D, D, generator=g, device=device))[0]
        MBW = torch.randn(Hkv, D, D, generator=g, device=device) * 0.05
        return cls(mk, mv, s, logn, cst.contiguous(), BW, MBW, A_end)

    def bytes_per_step(self, opened_frac: float = 0.0) -> float:
        return self.Hkv * self.C * 3 * self.D * 2 + opened_frac * self.n.sum().item() * 2 * self.D * 2




class MPADecoder:
    """Launches scan / open / merge for one row; scratch is shared by all visits with the same cluster count.
    Partial slots per KV head: [0, NSPLIT) scan splits, [NSPLIT, NS) band, [NS, NS + NSPLIT) open (= final far)."""

    def __init__(self, Hkv: int, HQ: int, D: int, C: int, device="cuda", nsplit: Optional[int] = None,
                 nb: int = 8, bc: int = 64, bn: int = 64, cps: int = 128, warps_s: int = 4, warps_o: int = 4,
                 stages_s: int = 2, stages_o: int = 2, ko: int = 0, zpre: Optional[bool] = None, ch_m: int = 32,
                 warps_m: int = 4):
        self.Hkv, self.HQ, self.D, self.C, self.G, self.GP = Hkv, HQ, D, C, HQ // Hkv, 16
        self.NSPLIT = nsplit or max(4, triton.cdiv(C, cps))
        self.NB, self.BC, self.BN = nb, bc, bn
        self.CPS = triton.cdiv(C, self.NSPLIT)
        self.NS = self.NSPLIT + nb
        self.KO = ko or max(1, min(4, 8192 // max(C, 1)))
        self.zpre = False if zpre is None else bool(zpre)
        self.ch_m, self.warps_m = ch_m, warps_m
        self.NE = self.KO * self.NSPLIT
        self.CPE = triton.cdiv(self.CPS, self.KO)
        self.NP = self.NS + self.NE
        self.warps_s, self.warps_o, self.stages_s, self.stages_o = warps_s, warps_o, stages_s, stages_o
        f = dict(device=device, dtype=torch.float32)
        self.PM = torch.empty(Hkv, self.NP, self.GP, **f)
        self.PL = torch.empty(Hkv, self.NP, self.GP, **f)
        self.PV = torch.empty(Hkv, self.NP, self.G, D, **f)
        self.PT = torch.empty(Hkv, self.NP, self.G, D, **f)
        self.Zb = torch.empty(Hkv, self.GP, D, **f)
        self.ELL = torch.empty(Hkv, self.G, C, **f)
        self.KAP = torch.empty(Hkv, self.G, C, **f)
        self.LC = torch.empty(Hkv, self.NE, self.CPE, device=device, dtype=torch.int32)
        self.LS = torch.empty(Hkv, self.NE, self.CPE, device=device, dtype=torch.int32)
        self.LE = torch.empty(Hkv, self.NE, self.CPE, device=device, dtype=torch.int32)
        self.CNT = torch.zeros(Hkv, self.NE, device=device, dtype=torch.int32)
        self.FSTR = torch.ones(Hkv, device=device, dtype=torch.int32)              # per-head forced stride (timing)

    def __call__(self, st: "MPAKernelState", q, keys, values, tb, sk, L, scaling: float, out, tau: float = 0.01,
                 force: int = 0, parts: str = "som"):
        """q [HQ, D]; keys/values [Hkv, max_len, D] (this row); tb [HQ, 1024]; sk [HQ]; L: device scalar (length
        including the current token); out [HQ, D]."""
        assert st.C == self.C and q.stride(-1) == 1 and keys.stride(-1) == 1 and tb.stride(-1) == 1
        if "s" in parts:
            self._scan(st, q, keys, values, tb, L, scaling)
        if "o" in parts:
            self._open(st, q, keys, values, sk, scaling, tau, force)
        if "m" in parts:
            self._merge(st, sk, out)
        return out

    def _scan(self, st, q, keys, values, tb, L, scaling):
        if self.zpre:
            _mpa_z_kernel[(self.Hkv,)](q, st.BWb, self.Zb, q.stride(0), float(scaling), G=self.G, GP=self.GP, D=self.D,
                                       num_warps=4)
        _mpa_scan_kernel[(self.Hkv, self.NSPLIT + self.NB)](
            q, st.BWb, st.MK, st.MV, st.S, st.LOGN, keys, values, tb, L, self.Zb, self.ELL, self.KAP,
            self.PM, self.PL, self.PV, self.PT,
            q.stride(0), keys.stride(0), keys.stride(1), values.stride(0), values.stride(1), tb.stride(0),
            float(scaling), st.C, st.C, self.CPS, st.A_end,
            G=self.G, GP=self.GP, D=self.D, BC=self.BC, BN=self.BN, NSPLIT=self.NSPLIT, NB=self.NB, NP=self.NP,
            SINKN=SINKN, BAND=BAND, ZPRE=self.zpre, num_warps=self.warps_s, num_stages=self.stages_s)

    def _open(self, st, q, keys, values, sk, scaling, tau, force):
        _mpa_open_kernel[(self.Hkv, self.NE)](
            q, keys, values, st.MV, st.S, self.ELL, self.KAP, st.CST, sk, self.PM, self.PL, self.PV, self.PT,
            self.LC, self.LS, self.LE, self.CNT, self.FSTR,
            q.stride(0), keys.stride(0), keys.stride(1), values.stride(0), values.stride(1), sk.stride(0),
            float(scaling), float(tau), st.C, st.C, self.CPS, self.CPE,
            G=self.G, GP=self.GP, D=self.D, BC=self.BC, BN=self.BN, NSPLIT=self.NSPLIT, NS=self.NS,
            NSP=triton.next_power_of_2(self.NS), NE=self.NE, NP=self.NP, SINKN=SINKN, FORCE=int(force), KO=self.KO,
            NB=self.NB,
            num_warps=self.warps_o, num_stages=self.stages_o)

    def _merge(self, st, sk, out):
        _mpa_merge_kernel[(self.HQ,)](
            self.PM, self.PL, self.PV, self.PT, self.Zb, st.MBW, sk, out, sk.stride(0), out.stride(0),
            G=self.G, GP=self.GP, D=self.D, NS=self.NS, NP=self.NP, CH=self.ch_m, num_warps=self.warps_m)

    def opened_clusters(self) -> torch.Tensor:
        """[Hkv] number of clusters opened at the last call."""
        return self.CNT.sum(1)

    def opened_keys(self) -> torch.Tensor:
        """[Hkv] number of far keys computed exactly at the last call."""
        m = torch.arange(self.CPE, device=self.CNT.device)[None, None] < self.CNT[..., None]
        return ((self.LE - self.LS) * m).sum((1, 2))


class MPAHook:
    """FA.STATE["decode_hook"] for the pd/inkling fast decode path (B = 1): full visits go through MPA."""

    def __init__(self, cache, states, dec: MPADecoder, tau: float = 0.01, force: int = 0):
        self.cache, self.states, self.dec, self.tau, self.force = cache, states, dec, tau, force
        k0 = next(iter(states.values()))
        self.out = torch.empty(1, dec.HQ, dec.D, dtype=torch.bfloat16, device=k0.MK.device)

    def __call__(self, module, query, key, value, position_bias, sinks, scaling):
        v = module._sah_visit_idx
        L = self.cache.layers[v].cumulative_length
        q = query[0, :, 0]
        tb = position_bias.table[0, :, 0]
        sk = sinks[0, :, 0, 0]
        self.dec(self.states[v], q, key[0], value[0], tb, sk, L, scaling, self.out[0], self.tau, self.force)
        return self.out.unsqueeze(1)

    def warm(self, scaling: float = 128 ** -0.5) -> None:
        """Compile the kernels outside CUDA-graph capture (same stride patterns as the decode call)."""
        v, st = next(iter(self.states.items()))
        lay = self.cache.layers[v]
        dev = st.MK.device
        q = torch.zeros(1, self.dec.HQ, 1, self.dec.D, dtype=torch.bfloat16, device=dev)[0, :, 0]
        tb = torch.zeros(1, self.dec.HQ, 1, BAND, dtype=torch.bfloat16, device=dev)[0, :, 0]
        sk = torch.zeros(1, self.dec.HQ, 1, 1, dtype=torch.bfloat16, device=dev)[0, :, 0, 0]
        self.dec(st, q, lay.keys[0], lay.values[0], tb, sk, lay.cumulative_length, scaling, self.out[0], self.tau,
                 self.force)
        torch.cuda.synchronize()
