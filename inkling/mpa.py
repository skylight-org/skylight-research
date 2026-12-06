"""Multipole attention (MPA) for Inkling 2 Mini's full-attention visits.

Attention over keys far behind the query (distance >= 1024, where Inkling's position bias is zero) is the normalized
Laplace transform of the key/value measure.  We never drop a key and never sample one:

  * build (once, after prefill): cluster far keys by k-means in the metric of the query distribution
    ||k - k'||^2_{E[qq^T]} = E_q (q.(k - k'))^2, and keep per cluster the moments
        n_C, mu_C = E[k], nu_C = E[v], s_C = diag(B^T Sigma_C B)   (B: eigenbasis of the pooled within-cluster
                                                                     key covariance, shared by all clusters)
    plus, per KV head, the pooled within-cluster regression of values on keys, v ~ M k (keys and values are both
    projections of the same hidden state, so Cov_C(v, k) ~ M Sigma_C).
  * query: every cluster contributes through its exponential tilt (closed form for a Gaussian):
        log Z_C(q) = log n_C + q.mu_C + 1/2 q^T Sigma_C q,      E_C[v | q] = nu_C + M Sigma_C q,
    with Sigma_C ~ B diag(s_C) B^T.  Clusters whose expansion cannot be trusted for this query, i.e. whose share of
    the softmax times their logit variance kappa_C(q) = q^T Sigma_C q is large (Barnes-Hut's opening criterion),
    are opened and computed exactly; their tilt estimate is swapped for the exact sum.
  * exact everywhere the true logit depends on position: the first 128 keys and everything from A_end on (the
    1024-token bias band, the question and generated tokens).

This module is the PyTorch reference used for accuracy (question chunks in the LongBench v2 rows); the decode
kernels live in mpa_kernels.py.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

SINK, BAND = 128, 1024


def metric_sqrt(Sqq: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    ev, U = torch.linalg.eigh(Sqq.double())
    ev = ev.clamp(min=0) + lam * ev.clamp(min=0).mean(-1, keepdim=True)
    return (U * ev.sqrt()[:, None, :] @ U.transpose(1, 2)).float()


def _lloyd(X: torch.Tensor, C: int, iters: int, g: torch.Generator) -> torch.Tensor:
    """Lloyd iterations on X [P, N, d]; returns the centroids [P, C, d]."""
    P, N, d = X.shape
    idx = torch.stack([torch.randperm(N, generator=g, device=X.device)[:C] for _ in range(P)])
    Cen = X.gather(1, idx[..., None].expand(-1, -1, d)).clone()
    a = torch.empty(P, N, dtype=torch.long, device=X.device)
    for _ in range(iters):
        cc = (Cen * Cen).sum(-1)[:, None, :]
        for s in range(0, N, 32768):
            a[:, s:s + 32768] = (cc - 2.0 * torch.bmm(X[:, s:s + 32768], Cen.transpose(1, 2))).argmin(-1)
        sums = torch.zeros(P, C, d, device=X.device).scatter_add_(1, a[..., None].expand(-1, -1, d), X)
        cnt = torch.zeros(P, C, device=X.device).scatter_add_(1, a, torch.ones(P, N, device=X.device))
        rnd = X.gather(1, torch.randint(0, N, (P, C), generator=g, device=X.device)[..., None].expand(-1, -1, d))
        Cen = torch.where((cnt > 0)[..., None], sums / cnt.clamp(min=1)[..., None], rnd)
    return Cen


def kmeans(X: torch.Tensor, C: int, iters: int = 12, seed: int = 0, sub: int = 0):
    """Lloyd k-means on P problems. X [P, N, d] fp32 -> assignment [P, N] long.  sub > 0: fit the centroids on a
    random subsample of sub * C points, then assign every point once (build cost ~ (iters * sub * C + N) instead of
    (iters + 1) * N distance rows)."""
    P, N, d = X.shape
    g = torch.Generator(device=X.device).manual_seed(seed)
    if sub and N > 2 * sub * C:
        Xs = X[:, torch.randperm(N, generator=g, device=X.device)[:sub * C]]
        Cen = _lloyd(Xs, C, iters, g)
        a = torch.empty(P, N, dtype=torch.long, device=X.device)
        cc = (Cen * Cen).sum(-1)[:, None, :]
        for s in range(0, N, 32768):
            a[:, s:s + 32768] = (cc - 2.0 * torch.bmm(X[:, s:s + 32768], Cen.transpose(1, 2))).argmin(-1)
        return a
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
    return a


def split_big(cid: torch.Tensor, X: torch.Tensor, C: int, nmax: int):
    """Split every cluster with more than nmax members into ceil(n / nmax) equal pieces along each head's principal
    direction of X (the metric-transformed keys).  Balances the decode work per cluster and refines the clusters
    that hold the most keys.  cid [P, N] -> (new cid [P, N], number of clusters, padded to the largest head)."""
    P, N, d = X.shape
    dev = X.device
    n = torch.zeros(P, C, device=dev).scatter_add_(1, cid, torch.ones(P, N, device=dev))
    Xc = X - X.mean(1, keepdim=True)
    u = torch.linalg.eigh((Xc.transpose(1, 2) @ Xc).double())[1][..., -1].float()          # [P, d]
    proj = (X * u[:, None, :]).sum(-1)
    o1 = proj.argsort(1)
    o2 = torch.sort(cid.gather(1, o1), dim=1, stable=True)[1]
    order = o1.gather(1, o2)                                                                  # by (cluster, proj)
    cs = cid.gather(1, order)
    start = (n.cumsum(1) - n).long()
    r = torch.arange(N, device=dev)[None] - start.gather(1, cs)
    k = (n / nmax).ceil().clamp(min=1)
    size = (n / k).ceil().clamp(min=1).long()
    base = (k.cumsum(1) - k).long()
    new_sorted = base.gather(1, cs) + r // size.gather(1, cs)
    new = torch.empty_like(cid).scatter_(1, order, new_sorted)
    return new, int(k.sum(1).max())


class MPAState:
    """Clusters and moments of the far keys of one cache row at one full-attention visit."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor, L0: int, Sqq: torch.Tensor, nbar: int = 32,
                 iters: int = 12, lam: float = 1e-2, seed: int = 0, tau: float = 1e-2, max_open: float = 0.05,
                 sub: int = 0, nmax: int = 0):
        """keys/values [Hkv, max_len, D] (one batch row of the cache); L0 = first query position; Sqq [Hkv, D, D] =
        E[q q^T] of the (scaled) queries of the context, summed over each KV head's query heads."""
        Hkv, _, D = keys.shape
        dev = keys.device
        self.Hkv, self.D, self.L0, self.tau = Hkv, D, L0, tau
        self.A_end = L0 - BAND + 1
        Nf = self.A_end - SINK
        assert Nf > 4 * nbar, (L0, Nf)
        self.Nf = Nf
        Kf = keys[:, SINK:self.A_end].float()
        Vf = values[:, SINK:self.A_end].float()
        A = metric_sqrt(Sqq, lam)
        C = max(1, Nf // nbar)
        X = torch.bmm(Kf, A)
        cid = kmeans(X, C, iters, seed, sub)                                                    # [Hkv, Nf]
        if nmax:
            cid, C = split_big(cid, X, C, nmax)
        del X
        n = torch.zeros(Hkv, C, device=dev).scatter_add_(1, cid, torch.ones_like(cid, dtype=torch.float32))
        mk = torch.zeros(Hkv, C, D, device=dev).scatter_add_(1, cid[..., None].expand(-1, -1, D), Kf)
        mv = torch.zeros(Hkv, C, D, device=dev).scatter_add_(1, cid[..., None].expand(-1, -1, D), Vf)
        mk /= n.clamp(min=1)[..., None]
        mv /= n.clamp(min=1)[..., None]
        dk = Kf - mk.gather(1, cid[..., None].expand(-1, -1, D))
        dv = Vf - mv.gather(1, cid[..., None].expand(-1, -1, D))
        W = torch.bmm(dk.transpose(1, 2), dk) / Nf                                        # pooled within-cluster cov
        Wvk = torch.bmm(dv.transpose(1, 2), dk) / Nf
        BW = torch.linalg.eigh(W.double())[1].float()                                     # [Hkv, D, D]
        y2 = torch.bmm(dk, BW) ** 2
        s = torch.zeros(Hkv, C, D, device=dev).scatter_add_(1, cid[..., None].expand(-1, -1, D), y2)
        s /= n.clamp(min=1)[..., None]
        eye = torch.eye(D, device=dev, dtype=torch.float64)
        Wd = W.double()
        M = (Wvk.double() @ torch.linalg.inv(Wd + 1e-4 * Wd.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * eye)).float()
        self.n, self.logn = n, torch.where(n > 0, n.clamp(min=1).log(), torch.full_like(n, -1e30))
        self.mk, self.mv, self.s, self.BW, self.MBW = mk, mv, s, BW, M @ BW
        order = torch.argsort(cid, dim=1, stable=True)
        self.perm = (order + SINK).to(torch.int32)                                       # cluster-sorted far keys
        self.cstart = (n.cumsum(1) - n).long()
        self.cid_sorted = torch.gather(cid, 1, order)                                     # [Hkv, Nf]
        self.C = C
        self.max_open = max(1, int(max_open * C))
        self.stats: Dict[str, list] = {"opened_frac": []}

    def bytes_per_cluster(self) -> int:
        return 3 * self.D * 2 + 4

    @torch.no_grad()
    def attend(self, q: torch.Tensor, pos: torch.Tensor, table: torch.Tensor, sinks: torch.Tensor,
               keys: torch.Tensor, values: torch.Tensor, scaling: float, tc: int = 16) -> torch.Tensor:
        """q [Qn, HQ, D] (raw); pos [Qn] absolute positions (>= L0); table [Qn, HQ, 1024]; sinks [Qn, HQ];
        keys/values [Hkv, max_len, D] (this row, the chunk's own K/V already written). Returns [Qn, HQ, D]."""
        Qn, HQ, D = q.shape
        G = HQ // self.Hkv
        dev = q.device
        out = torch.empty(Qn, HQ, D, dtype=torch.float32, device=dev)
        pmax = int(pos.max())
        xi = torch.cat([torch.arange(SINK, device=dev), torch.arange(self.A_end, pmax + 1, device=dev)])
        opened = []
        for h in range(self.Hkv):
            hs = slice(h * G, (h + 1) * G)
            Kx, Vx = keys[h, xi].float(), values[h, xi].float()
            pk = self.perm[h].long()
            Kf, Vf = keys[h, pk].float(), values[h, pk].float()                          # cluster-sorted far keys
            cs = self.cid_sorted[h]
            for t0 in range(0, Qn, tc):
                t1 = min(Qn, t0 + tc)
                qh = q[t0:t1, hs].float() * scaling                                       # [T, G, D]
                dist = pos[t0:t1, None] - xi[None]
                ok = dist >= 0
                Sx = qh @ Kx.T
                bias = table[t0:t1, hs].float().gather(-1, dist.clamp(0, BAND - 1)[:, None].expand(-1, G, -1))
                Sx = (Sx + bias * (ok & (dist < BAND))[:, None]).masked_fill(~ok[:, None], float("-inf"))
                z = qh @ self.BW[h]
                kap = (z * z) @ self.s[h].T                                               # [T, G, C]
                ell = self.logn[h] + qh @ self.mk[h].T + 0.5 * kap
                sk = sinks[t0:t1, hs].float()
                mx = torch.maximum(torch.maximum(Sx.amax(-1), ell.amax(-1)), sk)
                Ex = torch.exp(Sx - mx[..., None])
                Zap = torch.exp((ell - mx[..., None]).clamp(max=60))
                Zs = torch.exp(sk - mx)
                Zest = Ex.sum(-1) + Zs + Zap.sum(-1)
                score = (Zap / Zest[..., None] * kap).amax(1)                             # [T, C]
                op = score > self.tau
                if op.sum(-1).max() > self.max_open:                                      # cap: keep the largest scores
                    thr = score.topk(self.max_open, dim=-1).values[:, -1:]
                    op &= score >= thr
                opened.append((op.float() * self.n[h]).sum(-1) / self.Nf)
                # exact logits of the far keys, kept only where their cluster is open
                Sf = qh @ Kf.T
                mx2 = torch.maximum(mx, torch.where(op[:, None, cs], Sf, torch.full_like(Sf, -1e30)).amax(-1))
                sc = torch.exp(mx - mx2)
                Ex, Zap, Zs = Ex * sc[..., None], Zap * sc[..., None], Zs * sc
                Ef = torch.exp(Sf - mx2[..., None]) * op[:, None, cs]
                Zo = Zap * ~op[:, None]                                                   # approx for closed clusters
                Z = Ex.sum(-1) + Zs + Zo.sum(-1) + Ef.sum(-1)
                N = (Ex @ Vx + Zo @ self.mv[h] + ((Zo @ self.s[h]) * z) @ self.MBW[h].T + Ef @ Vf)
                out[t0:t1, hs] = N / Z[..., None]
        self.stats["opened_frac"].append(float(torch.cat(opened).mean()))
        return out
