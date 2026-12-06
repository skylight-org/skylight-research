"""Multipole attention (MPA) lab: offline evaluation on captured Inkling 2 Mini K/V/Q (real LongBench v2 questions).

Attention over far keys is a normalized Laplace transform of the key/value measure:
    F(q) = sum_j exp(q.k_j) [1, v_j].
Clusters C of keys are summarized by moments.  For a joint Gaussian (k, v) the exponential tilt is closed form:
    log Z_C(q) = log n_C + q.mu_C + 1/2 q^T Sigma_C q,     E_C[v | q] = mu_v + Cov_C(v, k) q,
so the far field is a sum over cluster summaries, and only clusters whose summary cannot be trusted for this query
(large mass x large logit spread, Barnes-Hut's opening criterion) are expanded and computed exactly.  No key is
dropped.  Keys are clustered in the metric of the query distribution, ||k - k'||^2_{E[qq^T]} = E_q (q.(k - k'))^2,
which is exactly the within-cluster logit variance the expansion has to absorb.

This file evaluates many variants against dense attention, the branch's SSA selector and exact top-k.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch

SINK, BAND = 128, 1024


# ----------------------------------------------------------------------------------------------------------------
# clustering
# ----------------------------------------------------------------------------------------------------------------
def kmeans(X: torch.Tensor, C: int, iters: int = 12, seed: int = 0):
    """Lloyd k-means on P problems. X [P, N, d] fp32 -> centroids [P, C, d], assignment [P, N] long."""
    P, N, d = X.shape
    g = torch.Generator(device=X.device).manual_seed(seed)
    idx = torch.stack([torch.randperm(N, generator=g, device=X.device)[:C] for _ in range(P)])
    Cen = X.gather(1, idx[..., None].expand(-1, -1, d)).clone()
    a = torch.empty(P, N, dtype=torch.long, device=X.device)
    ch = 32768

    def assign():
        cc = (Cen * Cen).sum(-1)[:, None, :]
        for s in range(0, N, ch):
            a[:, s:s + ch] = (cc - 2.0 * torch.bmm(X[:, s:s + ch], Cen.transpose(1, 2))).argmin(-1)

    for _ in range(iters):
        assign()
        sums = torch.zeros(P, C, d, device=X.device).scatter_add_(1, a[..., None].expand(-1, -1, d), X)
        cnt = torch.zeros(P, C, device=X.device).scatter_add_(1, a, torch.ones(P, N, device=X.device))
        rnd = X.gather(1, torch.randint(0, N, (P, C), generator=g, device=X.device)[..., None].expand(-1, -1, d))
        Cen = torch.where((cnt > 0)[..., None], sums / cnt.clamp(min=1)[..., None], rnd)
    assign()
    return Cen, a


def metric_sqrt(Sqq: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """(Sigma_q + lam * mean_eig * I)^(1/2) per KV head. Sqq [Hkv, d, d]."""
    ev, U = torch.linalg.eigh(Sqq.double())
    ev = ev.clamp(min=0) + lam * ev.clamp(min=0).mean(-1, keepdim=True)
    return (U * ev.sqrt()[:, None, :] @ U.transpose(1, 2)).float()


def cluster(Kf: torch.Tensor, nbar: int, A: torch.Tensor | None, seg: int = 0, iters: int = 12, seed: int = 0):
    """Kf [P, Nf, d] -> cluster ids [P, Nf] in [0, C).  A: metric square root [P, d, d] or None (euclidean).
    seg > 0: independent k-means inside consecutive position segments of that length (incremental-friendly)."""
    X = Kf if A is None else torch.bmm(Kf, A)
    P, Nf, _ = X.shape
    if not seg:
        return kmeans(X, max(1, Nf // nbar), iters, seed)[1]
    ids = torch.empty(P, Nf, dtype=torch.long, device=X.device)
    bounds = list(range(0, Nf, seg))
    if len(bounds) > 1 and Nf - bounds[-1] < seg // 2:
        bounds.pop()
    bounds.append(Nf)
    off = 0
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        c = max(1, (e - s) // nbar)
        ids[:, s:e] = kmeans(X[:, s:e].contiguous(), c, iters, seed + i)[1] + off
        off += c
    return ids


def summarize(Kf: torch.Tensor, Vf: torch.Tensor, cid: torch.Tensor, Pb: torch.Tensor, full: bool = False):
    """Moments of each cluster of one KV head. Kf, Vf [Nf, d] fp32; cid [Nf]; Pb [d, r] query-subspace basis."""
    _, cid = torch.unique(cid, return_inverse=True)
    C = int(cid.max()) + 1
    d, r = Kf.shape[1], Pb.shape[1]
    n = torch.bincount(cid, minlength=C).float()
    mk = torch.zeros(C, d, device=Kf.device).index_add_(0, cid, Kf) / n[:, None]
    mv = torch.zeros(C, d, device=Kf.device).index_add_(0, cid, Vf) / n[:, None]
    dk, dv = Kf - mk[cid], Vf - mv[cid]
    y = dk @ Pb                                                                        # [Nf, r]
    S = torch.zeros(C, r, r, device=Kf.device).index_add_(0, cid, y[:, :, None] * y[:, None, :]) / n[:, None, None]
    perp = dk - y @ Pb.T
    pn2 = (perp * perp).sum(-1)
    sp = torch.zeros(C, device=Kf.device).index_add_(0, cid, pn2) / (n * (d - r))
    G = torch.zeros(C, d, r, device=Kf.device).index_add_(0, cid, dv[:, :, None] * y[:, None, :]) / n[:, None, None]
    a = torch.zeros(C, r, device=Kf.device).scatter_reduce_(0, cid[:, None].expand(-1, r), y.abs(), "amax")
    rp = torch.zeros(C, device=Kf.device).scatter_reduce_(0, cid, pn2.sqrt(), "amax")
    out = dict(cid=cid, C=C, n=n, logn=n.log(), mk=mk, mv=mv, S=S, sp=sp, G=G, a=a, rp=rp)
    if full:
        Sig = torch.zeros(C, d, d, device=Kf.device)
        CVK = torch.zeros(C, d, d, device=Kf.device)
        for s in range(0, Kf.shape[0], 8192):
            e = s + 8192
            Sig.index_add_(0, cid[s:e], dk[s:e, :, None] * dk[s:e, None, :])
            CVK.index_add_(0, cid[s:e], dv[s:e, :, None] * dk[s:e, None, :])
        out["Sig"], out["CVK"] = Sig / n[:, None, None], CVK / n[:, None, None]
    return out


# ----------------------------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------------------------
class Acc:
    """Per-method error accumulator: per (query, head) relative error, and per-query layer error."""

    def __init__(self):
        self.rel: Dict[str, List[torch.Tensor]] = {}
        self.se: Dict[str, torch.Tensor] = {}
        self.open: Dict[str, List[torch.Tensor]] = {}
        self.lay: Dict[str, List[torch.Tensor]] = {}
        self.bytes: Dict[str, List[torch.Tensor]] = {}       # HBM bytes per far key per KV head (all 3 q heads)

    def add(self, name, o, od, t_idx, T, opened=None):
        """o, od [Tc, G, d] for the heads of one KV head; t_idx [Tc] query indices into [0, T)."""
        err = (o - od).norm(dim=-1)
        nrm = od.norm(dim=-1).clamp(min=1e-12)
        self.rel.setdefault(name, []).append((err / nrm).flatten().cpu())
        se = self.se.setdefault(name, torch.zeros(T, 2))
        se[t_idx.cpu(), 0] += (err ** 2).sum(-1).cpu()
        se[t_idx.cpu(), 1] += (nrm ** 2).sum(-1).cpu()
        if opened is not None:
            self.open.setdefault(name, []).append(opened.float().flatten().cpu())

    def layer(self, k):
        se = self.se[k]
        return (se[:, 0] / se[:, 1].clamp(min=1e-12)).sqrt()[se[:, 1] > 0]

    def merge_into(self, glob: "Acc"):
        for k, v in self.rel.items():
            glob.rel.setdefault(k, []).extend(v)
            glob.lay.setdefault(k, []).append(self.layer(k))
            if k in self.open:
                glob.open.setdefault(k, []).extend(self.open[k])
            if k in self.bytes:
                glob.bytes.setdefault(k, []).extend(self.bytes[k])

    def summary(self):
        out = {}
        for k, v in self.rel.items():
            x = torch.cat(v)
            lay = torch.cat(self.lay[k]) if k in self.lay else self.layer(k)
            out[k] = {"mean": round(float(x.mean()), 4), "median": round(float(x.median()), 4),
                      "p90": round(float(x.quantile(0.9)), 4), "p99": round(float(x.quantile(0.99)), 4),
                      "layer_mean": round(float(lay.mean()), 4), "n": int(x.numel())}
            if k in self.open:
                out[k]["opened_frac"] = round(float(torch.cat(self.open[k]).mean()), 5)
            if k in self.bytes:
                out[k]["bytes_per_key"] = round(float(torch.cat(self.bytes[k]).float().mean()), 2)
        return out


def open_by_budget(score: torch.Tensor, n: torch.Tensor, budget_keys: float) -> torch.Tensor:
    """score [Tc, C] -> boolean open mask: clusters in score order until budget_keys keys are opened."""
    order = score.argsort(-1, descending=True)
    sz = n[order]
    before = sz.cumsum(-1) - sz
    keep = before < budget_keys
    return torch.zeros_like(keep).scatter_(1, order, keep)


def run_visit(cap: dict, cfg: dict, acc: Acc, log=print, ssa_mod=None) -> dict:
    """All methods on one captured visit. cap: q [T,24,d], table [T,24,1024], sinks [T,24], p0, n, k/v [8,n,d]."""
    dev = "cuda"
    sc = cap["scaling"]
    q = cap["q"].to(dev) * sc                                                         # scaled queries [T, 24, d]
    T, HQ, d = q.shape
    tab = cap["table"].to(dev)
    snk = cap["sinks"].to(dev)
    p0, n = cap["p0"], cap["n"]
    pos = cap["pos"].to(dev) if "pos" in cap else torch.arange(p0, p0 + T, device=dev)
    p0 = int(pos.min())
    K = cap["k"].to(dev).float()
    V = cap["v"].to(dev).float()
    Hkv, G = K.shape[0], HQ // K.shape[0]
    A_end = p0 - BAND + 1                                    # keys < A_end are >= 1024 behind every test query
    Nf = A_end - SINK
    Sqq = cap["Sqq"].to(dev)                                                          # [24, d, d], scaled q
    Sk = Sqq.view(Hkv, G, d, d).sum(1)                                                # metric per KV head
    ev, U = torch.linalg.eigh(Sk.double())
    r = cfg.get("r", 8)
    Pbs = U.flip(-1)[..., :r].float()                                                 # top-r query directions
    Kf = K[:, SINK:A_end].contiguous()
    diag = {"Nf": Nf, "T": T, "q_energy_in_top_r": [], "far_mass": [], "kappa_w": {}}

    # clusterings (batched over KV heads)
    Am = metric_sqrt(Sk, cfg.get("lam", 1e-2))
    clus = {}
    for name, (nbar, metric, seg) in cfg["clusterings"].items():
        clus[name] = cluster(Kf, nbar, Am if metric else None, seg=seg, iters=cfg.get("iters", 12), seed=cfg.get("seed", 0))
    log(f"  clustered: {list(clus)}")

    # exact region: sink + [A_end, n)
    xi = torch.cat([torch.arange(SINK, device=dev), torch.arange(A_end, n, device=dev)])
    dist = pos[:, None] - xi[None]                                                    # [T, Nx]
    valid = dist >= 0
    inband = valid & (dist < BAND)
    budgets = cfg["budgets"]
    Tc = cfg.get("tc", 8)

    for h in range(Hkv):
        hs = slice(h * G, (h + 1) * G)
        Pb = Pbs[h]
        Kx, Vx = K[h, xi], V[h, xi]
        Kfh, Vfh = Kf[h], V[h, SINK:A_end]
        sums = {cn: summarize(Kfh, Vfh, clus[cn][h], Pb, full=(cn in cfg.get("full_for", ())))
                for cn in clus}
        for t0 in range(0, T, Tc):
            tt = torch.arange(t0, min(T, t0 + Tc), device=dev)
            qh = q[tt][:, hs]                                                         # [Tc, G, d]
            Sx = qh @ Kx.T                                                            # [Tc, G, Nx]
            bias = tab[tt][:, hs].gather(-1, dist[tt].clamp(0, BAND - 1)[:, None].expand(-1, G, -1))
            Sx = (Sx + bias * inband[tt][:, None]).masked_fill(~valid[tt][:, None], float("-inf"))
            Sf = qh @ Kfh.T                                                           # [Tc, G, Nf]
            sk = snk[tt][:, hs]
            m = torch.maximum(torch.maximum(Sx.amax(-1), Sf.amax(-1)), sk)
            Ex = torch.exp(Sx - m[..., None])
            Ze, Ne = Ex.sum(-1), Ex @ Vx
            Ef = torch.exp(Sf - m[..., None])
            Zs = torch.exp(sk - m)
            Zf = Ef.sum(-1)
            Nf_ = Ef @ Vfh
            Zd = Ze + Zs + Zf
            od = (Ne + Nf_) / Zd[..., None]
            diag["far_mass"].append((Zf / Zd).flatten().cpu())
            p = qh @ Pb
            diag["q_energy_in_top_r"].append(((p * p).sum(-1) / (qh * qh).sum(-1)).flatten().cpu())

            # ---- baselines on exact scores: top-k (sink + window 128 + top-k by exact logit) -----------------
            for b in cfg.get("topk", ()):
                kk = int(b * n)
                Sall = torch.cat([Sx, Sf], -1)
                Vall_idx = None  # noqa: F841
                pos_all = torch.cat([xi, torch.arange(SINK, A_end, device=dev)])
                win = (pos[tt][:, None] - pos_all[None] < 128) & (pos[tt][:, None] - pos_all[None] >= 0)
                fixed = (pos_all < SINK)[None] | win                                   # [Tc, Nall]
                cand = Sall.masked_fill(fixed[:, None], float("-inf"))
                thr = cand.topk(kk, dim=-1).values[..., -1:]
                keep = fixed[:, None] | (cand >= thr)
                E = torch.exp(Sall - m[..., None]) * keep
                Vall = torch.cat([Vx, Vfh], 0)
                o = (E @ Vall) / (E.sum(-1) + Zs)[..., None]
                acc.add(f"topk_exact_{b}", o, od, tt, T)

            # ---- multipole variants --------------------------------------------------------------------------
            for cn, s in sums.items():
                cid, C, nC = s["cid"], s["C"], s["n"]
                Zex = torch.zeros(len(tt), G, C, device=dev).index_add_(2, cid, Ef)
                Nex = torch.zeros(len(tt) * G, C, d, device=dev).index_add_(
                    1, cid, Ef.reshape(-1, Nf)[:, :, None] * Vfh[None]).view(len(tt), G, C, d)
                base = qh @ s["mk"].T                                                  # [Tc, G, C]
                l0 = s["logn"] + base
                q2 = (qh * qh).sum(-1)
                qp2 = (q2 - (p * p).sum(-1)).clamp(min=0)
                kap = torch.einsum("tgr,crs,tgs->tgc", p, s["S"], p) + s["sp"] * qp2[..., None]
                ub = l0 + p.abs() @ s["a"].T + qp2.sqrt()[..., None] * s["rp"]
                l2 = torch.minimum(l0 + 0.5 * kap, ub)
                vt0 = s["mv"][None, None].expand(len(tt), G, -1, -1)
                vt2 = vt0 + torch.einsum("cdr,tgr->tgcd", s["G"], p)
                variants = {"M0": (l0, vt0), "M2n": (l2, vt0), "M2": (l2, vt2)}
                if "Sig" in s:
                    kf = torch.einsum("tgd,cde,tge->tgc", qh, s["Sig"], qh)
                    variants["M2f"] = (torch.minimum(l0 + 0.5 * kf, ub),
                                       vt0 + torch.einsum("cde,tge->tgcd", s["CVK"], qh))
                # mass-weighted logit variance (how well the clustering resolves the queries)
                w = (Zex / Zf[..., None].clamp(min=1e-30))
                diag["kappa_w"].setdefault(cn, []).append((w * kap).sum(-1).flatten().cpu())
                Zbound = torch.exp((ub - m[..., None]).clamp(max=60))
                for vn, (ll, vt) in variants.items():
                    if vn not in cfg["variants"].get(cn, ("M0", "M2")):
                        continue
                    Zap = torch.exp((ll - m[..., None]).clamp(max=60))
                    Nap = Zap[..., None] * vt
                    Zest = Ze + Zs + Zap.sum(-1)
                    share = Zap / Zest[..., None]
                    scores = {"mass": share.amax(1), "err": (share * kap).amax(1),
                              "bound": (Zbound / Zest[..., None]).amax(1)}
                    if "oracle" in cfg["rules"]:
                        dN = Nex - Nap
                        dZ = Zex - Zap
                        scores["oracle"] = ((dN - od[:, :, None] * dZ[..., None]).norm(dim=-1)
                                            / Zd[..., None]).sum(1)

                    def emit(name, op):
                        Z = Ze + Zs + torch.where(op[:, None], Zex, Zap).sum(-1)
                        N = Ne + torch.where(op[:, None, :, None], Nex, Nap).sum(2)
                        acc.add(name, N / Z[..., None], od, tt, T,
                                opened=(op.float() * nC).sum(-1) / Nf)

                    emit(f"{cn}|{vn}|none", torch.zeros(len(tt), C, dtype=torch.bool, device=dev))
                    for rule in cfg["rules"]:
                        for b in budgets:
                            emit(f"{cn}|{vn}|{rule}|b{b}", open_by_budget(scores[rule], nC, b * Nf))
                    for rule, taus in cfg.get("thresholds", {}).items():
                        if vn != "M2":
                            continue
                        for tau in taus:
                            emit(f"{cn}|{vn}|{rule}|t{tau}", scores[rule] > tau)
                    if vn == "M0" and cfg.get("drop", True):          # ClusterKV-style: open by centroid score, drop rest
                        for b in budgets:
                            op = open_by_budget(scores["mass"], nC, b * Nf)
                            Z = Ze + Zs + (Zex * op[:, None]).sum(-1)
                            N = Ne + (Nex * op[:, None, :, None]).sum(2)
                            acc.add(f"{cn}|clusterdrop|b{b}", N / Z[..., None], od, tt, T,
                                    opened=(op.float() * nC).sum(-1) / Nf)
        log(f"  kv head {h} done")

    # ---- SSA (the branch's selector, same queries) ---------------------------------------------------------
    if ssa_mod is not None and cfg.get("ssa"):
        SS = ssa_mod
        keys_bf = cap["k"].to(dev)
        vals_f = V
        ctx = SS.SSAContext(keys_bf, p0, iters=10, seed=0)
        row = SS.SSARow(ctx, 0)
        row.code_keys(keys_bf, torch.arange(p0, n, device=dev))
        kk3 = K.repeat_interleave(G, 0)
        vv3 = vals_f.repeat_interleave(G, 0)
        qraw = cap["q"].to(dev)
        for b in cfg["ssa"]:
            sel = SS.SSASelector(row, n + 8, n, b / 3, 2 * b / 3, sc)
            for t0 in range(0, T, 4):
                tt = torch.arange(t0, min(T, t0 + 4), device=dev)
                pp = pos[tt]
                tb = tab[tt]

                def bias_of(idx, pp=pp, tb=tb):
                    dd = pp[:, None, None] - idx
                    ok = (dd >= 0) & (dd < BAND)
                    return tb.gather(-1, dd.clamp(0, BAND - 1)).float().masked_fill(~ok, 0.0)

                idx, wts = sel.select(qraw[tt], pp, bias_of)                         # [Tc, 24, S]
                Tc_, _, S_ = idx.shape
                hidx = torch.arange(HQ, device=dev)[None, :, None].expand(Tc_, -1, S_)
                ks = kk3[hidx, idx]                                                   # [Tc, 24, S, d]
                vs = vv3[hidx, idx]
                lg = (q[tt][:, :, None] * ks).sum(-1)
                mx = torch.maximum(lg.amax(-1), snk[tt])
                e = wts * torch.exp(lg - mx[..., None])
                o = (e[..., None] * vs).sum(2) / (e.sum(-1) + torch.exp(snk[tt] - mx))[..., None]
                # dense reference for these queries (all heads)
                od_all = _dense(q[tt], K, V, tab[tt], snk[tt], pos[tt], G)
                for hh in range(Hkv):
                    acc.add(f"ssa_{b}", o[:, hh * G:(hh + 1) * G], od_all[:, hh * G:(hh + 1) * G], tt, T)
    return {k: (torch.cat(v).mean().item() if isinstance(v, list) and v and torch.is_tensor(v[0]) else
                {kk: torch.cat(vv).mean().item() for kk, vv in v.items()} if isinstance(v, dict) else v)
            for k, v in diag.items()}


def _dense(qs, K, V, tab, snk, pos, G):
    """Exact attention for a few queries: qs [Tc, 24, d] scaled; K, V [Hkv, n, d] fp32."""
    Tc, HQ, d = qs.shape
    n = K.shape[1]
    kk = K.repeat_interleave(G, 0)
    vv = V.repeat_interleave(G, 0)
    lg = torch.einsum("thd,hnd->thn", qs, kk)
    j = torch.arange(n, device=qs.device)
    dd = pos[:, None] - j[None]
    lg = lg + tab.gather(-1, dd.clamp(0, BAND - 1)[:, None].expand(-1, HQ, -1)) * ((dd >= 0) & (dd < BAND))[:, None]
    lg = lg.masked_fill((dd < 0)[:, None], float("-inf"))
    mx = torch.maximum(lg.amax(-1), snk)
    e = torch.exp(lg - mx[..., None])
    return torch.einsum("thn,hnd->thd", e, vv) / (e.sum(-1) + torch.exp(snk - mx))[..., None]


# ----------------------------------------------------------------------------------------------------------------
# round 2: compact second-order summaries and a two-level tree
# ----------------------------------------------------------------------------------------------------------------
def full_moments(Kf, Vf, cid):
    """Exact per-cluster moments (n, means, key covariance, value-key cross covariance). Mergeable (a monoid)."""
    _, cid = torch.unique(cid, return_inverse=True)
    C = int(cid.max()) + 1
    d = Kf.shape[1]
    dev = Kf.device
    n = torch.bincount(cid, minlength=C).float()
    mk = torch.zeros(C, d, device=dev).index_add_(0, cid, Kf) / n[:, None]
    mv = torch.zeros(C, d, device=dev).index_add_(0, cid, Vf) / n[:, None]
    dk, dv = Kf - mk[cid], Vf - mv[cid]
    Sig = torch.zeros(C, d, d, device=dev)
    CVK = torch.zeros(C, d, d, device=dev)
    for s in range(0, Kf.shape[0], 8192):
        e = s + 8192
        Sig.index_add_(0, cid[s:e], dk[s:e, :, None] * dk[s:e, None, :])
        CVK.index_add_(0, cid[s:e], dv[s:e, :, None] * dk[s:e, None, :])
    Sig /= n[:, None, None]
    CVK /= n[:, None, None]
    return dict(cid=cid, C=C, n=n, logn=n.log(), mk=mk, mv=mv, Sig=Sig, CVK=CVK)


def merge_moments(m, parent, Cc):
    """Coarse moments from fine ones (exact): parent [Cf] -> [0, Cc)."""
    n, mk, mv = m["n"], m["mk"], m["mv"]
    nc = torch.zeros(Cc, device=n.device).index_add_(0, parent, n)
    mkc = torch.zeros(Cc, mk.shape[1], device=n.device).index_add_(0, parent, n[:, None] * mk) / nc[:, None]
    mvc = torch.zeros(Cc, mv.shape[1], device=n.device).index_add_(0, parent, n[:, None] * mv) / nc[:, None]
    a = mk - mkc[parent]
    b = mv - mvc[parent]
    Sig = torch.zeros(Cc, *m["Sig"].shape[1:], device=n.device).index_add_(
        0, parent, n[:, None, None] * (m["Sig"] + a[:, :, None] * a[:, None, :])) / nc[:, None, None]
    CVK = torch.zeros(Cc, *m["CVK"].shape[1:], device=n.device).index_add_(
        0, parent, n[:, None, None] * (m["CVK"] + b[:, :, None] * a[:, None, :])) / nc[:, None, None]
    return dict(C=Cc, n=nc, logn=nc.log(), mk=mkc, mv=mvc, Sig=Sig, CVK=CVK)


def derive(m, A, Ainv, BP, kmax=2, eig=True, Mreg=None):
    """Compact forms: diagonal variances in a shared basis (query basis BP, within-cluster basis BW), the pooled
    within-cluster regression of values on keys (v ~ M k, so Cov(v,k) ~ M Sigma), and optionally per-cluster
    rank-k eigenpairs in the query metric."""
    Sig, CVK, n = m["Sig"], m["CVK"], m["n"]
    d = Sig.shape[1]
    m["sP"] = torch.einsum("di,cde,ei->ci", BP, Sig, BP)
    W = (Sig * n[:, None, None]).sum(0) / n.sum()
    BW = torch.linalg.eigh(W.double())[1].float()
    m["BW"] = BW
    m["sW"] = torch.einsum("di,cde,ei->ci", BW, Sig, BW)
    if Mreg is None:
        Wvk = (CVK * n[:, None, None]).sum(0) / n.sum()
        Mreg = (Wvk.double() @ torch.linalg.inv(W.double() + 1e-4 * W.diagonal().mean() * torch.eye(d, device=W.device, dtype=torch.float64))).float()
    m["M"] = Mreg
    m["MBP"], m["MBW"] = Mreg @ BP, Mreg @ BW
    # how much of each cluster's value-key covariance the global linear model explains (mass weighted)
    resid = CVK - Mreg[None] @ Sig
    m["M_r2"] = float(1 - (n * resid.pow(2).sum((1, 2))).sum() / (n * CVK.pow(2).sum((1, 2))).sum().clamp(min=1e-30))
    if not eig:
        return m
    M = A[None] @ Sig @ A[None]
    mu, Wv = torch.linalg.eigh(M)                                                      # ascending
    mu, Wv = mu.flip(-1), Wv.flip(-1)
    tr = mu.sum(-1)
    m["mu"] = mu[:, :kmax].clamp(min=0)
    m["ahat"] = Ainv[None] @ Wv[:, :, :kmax]                                           # [C, d, k]
    m["g"] = CVK @ (A[None] @ Wv[:, :, :kmax])                                         # [C, d, k]
    m["res"] = torch.stack([((tr - mu[:, :k].sum(-1)) / (d - k)).clamp(min=0) for k in range(1, kmax + 1)], -1)
    return m


def approx_terms(m, qh, variant, Ainv, BP):
    """Log-mass estimate and tilted value per cluster for scaled queries qh [Tc, G, d]."""
    l0 = m["logn"] + qh @ m["mk"].T
    vt = m["mv"][None, None].expand(qh.shape[0], qh.shape[1], -1, -1)
    if variant == "M0":
        return l0, vt, None
    d = qh.shape[-1]
    if variant in ("Mdp_M", "Mdw_M"):
        B, s, MB = (BP, m["sP"], m["MBP"]) if variant == "Mdp_M" else (m["BW"], m["sW"], m["MBW"])
        z = qh @ B                                                                     # [Tc, G, d]
        kap = (z * z) @ s.T
        vt = vt + (s[None, None] * z[:, :, None, :]) @ MB.T                            # M B diag(s) B^T q
        return l0 + 0.5 * kap, vt, kap
    if variant == "Mf_M":
        Sq = torch.einsum("cde,tge->tgcd", m["Sig"], qh)
        kap = (Sq * qh[:, :, None, :]).sum(-1)
        return l0 + 0.5 * kap, vt + Sq @ m["M"].T, kap
    if variant in ("Mf", "Mfn"):
        kap = torch.einsum("tgd,cde,tge->tgc", qh, m["Sig"], qh)
        if variant == "Mf":
            vt = vt + torch.einsum("cde,tge->tgcd", m["CVK"], qh)
    elif variant.startswith("Mdp"):
        kap = (qh @ BP) ** 2 @ m["sP"].T
        if variant == "Mdp_t1":
            pr = torch.einsum("tgd,cd->tgc", qh, m["ahat"][:, :, 0])
            vt = vt + pr[..., None] * m["g"][None, None, :, :, 0]
    elif variant == "Mdw":
        kap = (qh @ m["BW"]) ** 2 @ m["sW"].T
    elif variant.startswith("Mk"):
        k = int(variant[2])
        pr = torch.einsum("tgd,cdk->tgck", qh, m["ahat"][:, :, :k])
        z2 = ((qh @ Ainv) ** 2).sum(-1)                                                # ||A^-1 q||^2
        kap = (pr ** 2 * m["mu"][None, None, :, :k]).sum(-1) + m["res"][:, k - 1] * (z2[..., None] - (pr ** 2).sum(-1)).clamp(min=0)
        if not variant.endswith("n"):
            vt = vt + torch.einsum("tgck,cdk->tgcd", pr, m["g"][:, :, :k])
    else:
        raise ValueError(variant)
    return l0 + 0.5 * kap, vt, kap


FLOATS = {"M0": lambda d: 2 * d, "Mdp": lambda d: 3 * d, "Mdw": lambda d: 3 * d, "Mdp_t1": lambda d: 5 * d,
          "Mk1": lambda d: 4 * d + 1, "Mk2": lambda d: 6 * d + 2, "Mk1n": lambda d: 3 * d + 1,
          "Mk2n": lambda d: 4 * d + 2, "Mfn": lambda d: 2 * d + d * d, "Mf": lambda d: 2 * d + 2 * d * d,
          "Mdp_M": lambda d: 3 * d, "Mdw_M": lambda d: 3 * d, "Mf_M": lambda d: 2 * d + d * d}


def run_visit2(cap: dict, cfg: dict, acc: Acc, log=print, ssa_mod=None) -> dict:
    dev = "cuda"
    sc = cap["scaling"]
    q = cap["q"].to(dev) * sc
    T, HQ, d = q.shape
    tab, snk = cap["table"].to(dev), cap["sinks"].to(dev)
    n = cap["n"]
    pos = cap["pos"].to(dev)
    p0 = int(pos.min())
    K, V = cap["k"].to(dev).float(), cap["v"].to(dev).float()
    Hkv, G = K.shape[0], HQ // K.shape[0]
    A_end = p0 - BAND + 1
    Nf = A_end - SINK
    Sk = cap["Sqq"].to(dev).view(Hkv, G, d, d).sum(1)
    BPs = torch.linalg.eigh(Sk.double())[1].flip(-1).float()                         # full query eigenbasis
    Am = metric_sqrt(Sk, cfg.get("lam", 1e-2))
    Ainvs = torch.linalg.inv(Am.double()).float()
    Kf = K[:, SINK:A_end].contiguous()
    diag = {"Nf": Nf, "T": T, "far_mass": [], "dense_check": [], "M_r2": {}}
    need_eig = any(v.startswith("Mk") or v == "Mdp_t1" for vs in cfg["variants"].values() for v in vs)
    clus = {nm: cluster(Kf, nb, Am if met else None, iters=cfg.get("iters", 12), seed=cfg.get("seed", 0))
            for nm, (nb, met, _) in cfg["clusterings"].items()}
    log(f"  clustered: {list(clus)}")
    xi = torch.cat([torch.arange(SINK, device=dev), torch.arange(A_end, n, device=dev)])
    dist = pos[:, None] - xi[None]
    valid = dist >= 0
    inband = valid & (dist < BAND)
    budgets = cfg["budgets"]
    Tc = cfg.get("tc", 16)
    for h in range(Hkv):
        hs = slice(h * G, (h + 1) * G)
        A, Ainv, BP = Am[h], Ainvs[h], BPs[h]
        Kx, Vx = K[h, xi], V[h, xi]
        Kfh, Vfh = Kf[h], V[h, SINK:A_end]
        mom = {cn: derive(full_moments(Kfh, Vfh, clus[cn][h]), A, Ainv, BP, eig=need_eig) for cn in clus}
        for cn in mom:
            diag["M_r2"].setdefault(cn, []).append(mom[cn]["M_r2"])
        tree = {}
        for cn, ng in cfg.get("tree", {}).items():                                     # two-level: group fine clusters
            m = mom[cn]
            Cc = max(1, m["C"] // ng)
            parent = kmeans((m["mk"] @ A)[None].contiguous(), Cc, 12, 0)[1][0]
            _, parent = torch.unique(parent, return_inverse=True)
            Cc = int(parent.max()) + 1
            tree[cn] = (parent, Cc, derive(merge_moments(m, parent, Cc), A, Ainv, BP, eig=False, Mreg=m["M"]))
        for t0 in range(0, T, Tc):
            tt = torch.arange(t0, min(T, t0 + Tc), device=dev)
            nt = len(tt)
            qh = q[tt][:, hs]
            Sx = qh @ Kx.T
            bias = tab[tt][:, hs].gather(-1, dist[tt].clamp(0, BAND - 1)[:, None].expand(-1, G, -1))
            Sx = (Sx + bias * inband[tt][:, None]).masked_fill(~valid[tt][:, None], float("-inf"))
            Sf = qh @ Kfh.T
            sk = snk[tt][:, hs]
            mx = torch.maximum(torch.maximum(Sx.amax(-1), Sf.amax(-1)), sk)
            Ex = torch.exp(Sx - mx[..., None])
            Ze, Ne = Ex.sum(-1), Ex @ Vx
            Ef = torch.exp(Sf - mx[..., None])
            Zs = torch.exp(sk - mx)
            Zf = Ef.sum(-1)
            Zd = Ze + Zs + Zf
            od = (Ne + Ef @ Vfh) / Zd[..., None]
            diag["far_mass"].append((Zf / Zd).flatten().cpu())
            if h == 0 and t0 == 0:
                ref = _dense(q[tt], K, V, tab[tt], snk[tt], pos[tt], G)[:, hs]
                diag["dense_check"].append(((ref - od).norm(dim=-1) / od.norm(dim=-1)).max().reshape(1).cpu())
            for b in cfg.get("topk", ()):
                kk = int(b * n)
                Sall = torch.cat([Sx, Sf], -1)
                pos_all = torch.cat([xi, torch.arange(SINK, A_end, device=dev)])
                dd = pos[tt][:, None] - pos_all[None]
                fixed = (pos_all < SINK)[None] | ((dd >= 0) & (dd < 128))
                cand = Sall.masked_fill(fixed[:, None], float("-inf"))
                thr = cand.topk(kk, dim=-1).values[..., -1:]
                keep = fixed[:, None] | (cand >= thr)
                E = torch.exp(Sall - mx[..., None]) * keep
                o = (E @ torch.cat([Vx, Vfh], 0)) / (E.sum(-1) + Zs)[..., None]
                acc.add(f"topk_exact_{b}", o, od, tt, T)
            cache = {}
            for cn, m in mom.items():
                cid, C, nC = m["cid"], m["C"], m["n"]
                Zex = torch.zeros(nt, G, C, device=dev).index_add_(2, cid, Ef)
                Nex = torch.zeros(nt * G, C, d, device=dev).index_add_(
                    1, cid, Ef.reshape(-1, Nf)[:, :, None] * Vfh[None]).view(nt, G, C, d)
                cache[cn] = (Zex, Nex)
                nbar = cfg["clusterings"][cn][0]
                for vn in cfg["variants"][cn]:
                    ll, vt, kap = approx_terms(m, qh, vn, Ainv, BP)
                    if kap is None:
                        kap = (qh @ BP) ** 2 @ m["sP"].T
                    Zap = torch.exp((ll - mx[..., None]).clamp(max=60))
                    Nap = Zap[..., None] * vt
                    Zest = Ze + Zs + Zap.sum(-1)
                    share = Zap / Zest[..., None]
                    scores = {"mass": share.amax(1), "err": (share * kap).amax(1)}
                    if "oracle" in cfg["rules"].get(vn, ()):
                        scores["oracle"] = ((Nex - Nap - od[:, :, None] * (Zex - Zap)[..., None]).norm(dim=-1)
                                            / Zd[..., None]).sum(1)
                    bpk = FLOATS[vn](d) * 2 / nbar

                    def emit(name, op):
                        Z = Ze + Zs + torch.where(op[:, None], Zex, Zap).sum(-1)
                        N = Ne + torch.where(op[:, None, :, None], Nex, Nap).sum(2)
                        of = (op.float() * nC).sum(-1) / Nf
                        acc.add(name, N / Z[..., None], od, tt, T, opened=of)
                        acc.bytes.setdefault(name, []).append((bpk + of * 512).cpu())

                    emit(f"{cn}|{vn}|none", torch.zeros(nt, C, dtype=torch.bool, device=dev))
                    for rule in cfg["rules"].get(vn, ("err",)):
                        for b in budgets:
                            emit(f"{cn}|{vn}|{rule}|b{b}", open_by_budget(scores[rule], nC, b * Nf))
                    for tau in cfg.get("thresholds", {}).get(vn, ()):
                        emit(f"{cn}|{vn}|err|t{tau}", scores["err"] > tau)
            # two-level tree
            for cn, (parent, Cc, mc) in tree.items():
                m = mom[cn]
                Zex, Nex = cache[cn]
                vn = cfg["tree_variant"]
                llf, vtf, kapf = approx_terms(m, qh, vn, Ainv, BP)
                llc, vtc, kapc = approx_terms(mc, qh, vn, Ainv, BP)
                Zf_ap = torch.exp((llf - mx[..., None]).clamp(max=60))
                Zc_ap = torch.exp((llc - mx[..., None]).clamp(max=60))
                Nf_ap, Nc_ap = Zf_ap[..., None] * vtf, Zc_ap[..., None] * vtc
                Zest_c = Ze + Zs + Zc_ap.sum(-1)
                sc_c = (Zc_ap / Zest_c[..., None] * kapc).amax(1)                      # coarse error score
                ncnt = torch.bincount(parent, minlength=Cc).float()
                for e in cfg["tree_expand"]:
                    Ex_ = open_by_budget(sc_c, ncnt, e * m["C"])                       # expand ~e of fine clusters
                    chE = Ex_[:, parent]                                               # [nt, Cf]
                    Zest_f = Ze + Zs + (Zc_ap * ~Ex_[:, None]).sum(-1) + (Zf_ap * chE[:, None]).sum(-1)
                    sc_f = (Zf_ap / Zest_f[..., None] * kapf).amax(1).masked_fill(~chE, -1.0)
                    for b in cfg["tree_open"]:
                        O = open_by_budget(sc_f, m["n"], b * Nf) & chE
                        Z = (Ze + Zs + (Zc_ap * ~Ex_[:, None]).sum(-1)
                             + torch.where(O[:, None], Zex, Zf_ap * chE[:, None]).sum(-1))
                        N = (Ne + (Nc_ap * (~Ex_)[:, None, :, None]).sum(2)
                             + torch.where(O[:, None, :, None], Nex, Nf_ap * chE[:, None, :, None]).sum(2))
                        of = (O.float() * m["n"]).sum(-1) / Nf
                        name = f"tree:{cn}|{vn}|e{e}|b{b}"
                        acc.add(name, N / Z[..., None], od, tt, T, opened=of)
                        nb = cfg["clusterings"][cn][0]
                        byt = (FLOATS[vn](d) * 2 * (Cc + chE.float().sum(-1)) / Nf + of * 512)
                        acc.bytes.setdefault(name, []).append(byt.cpu())
        log(f"  kv head {h} done")
    if ssa_mod is not None and cfg.get("ssa"):
        _ssa_eval(ssa_mod, cap, cfg, acc, q, K, V, tab, snk, pos, G)
    return {k: (torch.cat(v).mean().item() if isinstance(v, list) and v and torch.is_tensor(v[0]) else v)
            for k, v in diag.items()}


def _ssa_eval(SS, cap, cfg, acc, q, K, V, tab, snk, pos, G):
    dev = "cuda"
    T, HQ, d = q.shape
    n, sc = cap["n"], cap["scaling"]
    p0 = int(pos.min())
    keys_bf = cap["k"].to(dev)
    ctx = SS.SSAContext(keys_bf, p0, iters=10, seed=0)
    row = SS.SSARow(ctx, 0)
    row.code_keys(keys_bf, torch.arange(p0, n, device=dev))
    kk3, vv3 = K.repeat_interleave(G, 0), V.repeat_interleave(G, 0)
    qraw = cap["q"].to(dev)
    for b in cfg["ssa"]:
        sel = SS.SSASelector(row, n + 8, n, b / 3, 2 * b / 3, sc)
        for t0 in range(0, T, 4):
            tt = torch.arange(t0, min(T, t0 + 4), device=dev)
            pp, tb = pos[tt], tab[tt]

            def bias_of(idx, pp=pp, tb=tb):
                dd = pp[:, None, None] - idx
                ok = (dd >= 0) & (dd < BAND)
                return tb.gather(-1, dd.clamp(0, BAND - 1)).float().masked_fill(~ok, 0.0)

            idx, wts = sel.select(qraw[tt], pp, bias_of)
            Tc_, _, S_ = idx.shape
            hidx = torch.arange(HQ, device=dev)[None, :, None].expand(Tc_, -1, S_)
            ks, vs = kk3[hidx, idx], vv3[hidx, idx]
            lg = (q[tt][:, :, None] * ks).sum(-1)
            mxx = torch.maximum(lg.amax(-1), snk[tt])
            e = wts * torch.exp(lg - mxx[..., None])
            o = (e[..., None] * vs).sum(2) / (e.sum(-1) + torch.exp(snk[tt] - mxx))[..., None]
            od_all = _dense(q[tt], K, V, tab[tt], snk[tt], pos[tt], G)
            S_eff = (wts > 0).float().sum(-1)                                          # [Tc, 24]
            for hh in range(K.shape[0]):
                hs = slice(hh * G, (hh + 1) * G)
                acc.add(f"ssa_{b}", o[:, hs], od_all[:, hs], tt, T)
                acc.bytes.setdefault(f"ssa_{b}", []).append((S_eff[:, hs].sum(-1) * 512 / n).cpu())
