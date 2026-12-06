"""LongBench v2 rows for multipole attention: dense and SSA rows come from the branch's inkling_rows.Rows, MPA rows
(any number of opening thresholds, all sharing one MPAState per full visit) are computed by mpa.MPAState.attend.

The context is prefilled once, densely; the rows differ from the first question token on, at every full-attention
visit (the SSA paper's protocol).  With check=True every sparse row's attention output is also compared, in place,
with dense attention of that row's own queries over that row's own cache (operator error measured on real
question tokens of every document, not only the captured ones).
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch

import inkling_fa as FA
import inkling_rows as RW
import mpa as MP


class SqqSpy:
    """row_hook used during the dense context prefill: second moment of each full visit's scaled queries."""

    def __init__(self, HQ: int = 24, D: int = 128, stride: int = 2):
        self.S: Dict[int, torch.Tensor] = {}
        self.n: Dict[int, int] = {}
        self.HQ, self.D, self.stride = HQ, D, stride

    def __call__(self, module, query, key, value, lb, sinks, scaling):
        v = module._sah_visit_idx
        q = query[0, :, ::self.stride].float() * scaling                       # [HQ, Qc, D]
        if v not in self.S:
            self.S[v] = torch.zeros(self.HQ, self.D, self.D, device=query.device)
            self.n[v] = 0
        self.S[v] += torch.einsum("hqd,hqe->hde", q, q)
        self.n[v] += q.shape[1]
        return None

    def per_kv(self, Hkv: int) -> Dict[int, torch.Tensor]:
        return {v: (S / max(self.n[v], 1)).view(Hkv, -1, self.D, self.D).sum(1) for v, S in self.S.items()}


class MPARows(RW.Rows):
    """modes like ["dense", "ssa", "mpa0.01", "mpa0.03"]: dense first, then SSA/PQC rows, MPA rows last."""

    def __init__(self, cache, modes: Sequence[str], L0: int, n_prompt: int, Sqq: Dict[int, torch.Tensor],
                 nbar: int = 64, tc: int = 64, check: bool = True, **kw):
        modes = list(modes)
        base = [m for m in modes if not m.startswith("mpa")]
        assert modes[:len(base)] == base, "MPA rows must come last"
        super().__init__(cache, base, L0, n_prompt, **kw)
        self.modes, self.R = modes, len(modes)
        self.out = torch.empty(self.R, self.HQ, self.D, dtype=self.out.dtype, device=self.out.device)
        self.mpa = [(b, float(m[3:])) for b, m in enumerate(modes) if m.startswith("mpa")]
        self.tc, self.check = tc, check
        self.mstate: Dict[int, MP.MPAState] = {}
        if self.mpa:
            b0 = self.mpa[0][0]
            for v in RW.FULL_VISITS:
                lay = cache.layers[v]
                self.mstate[v] = MP.MPAState(lay.keys[b0], lay.values[b0], L0, Sqq[v], nbar=nbar, seed=v)
        self.err: Dict[str, Dict[int, list]] = {m: {} for m in modes[self.n_dense:]}
        self.opened: Dict[str, Dict[int, list]] = {m: {} for m in modes if m.startswith("mpa")}

    def row_hook(self, module, query, key, value, lb, sinks, scaling):
        out = super().row_hook(module, query, key, value, lb, sinks, scaling)     # dense + SSA rows
        v = module._sah_visit_idx
        rd = lb.rd
        Qn = query.shape[2]
        pos = rd.q_off + torch.arange(Qn, device=query.device)
        st = self.mstate.get(v)
        for b, tau in self.mpa:
            st.tau = tau
            o = st.attend(query[b].transpose(0, 1), pos, lb.table[b].transpose(0, 1),
                          sinks[b, :, :, 0].transpose(0, 1), key[b], value[b], scaling, tc=self.tc)
            out[b] = o.to(out.dtype)
            self.opened[self.modes[b]].setdefault(v, []).append(st.stats["opened_frac"][-1])
        if self.check:
            for b in range(self.n_dense, self.R):
                od = FA.fa_prefill(query[b:b + 1], key[b:b + 1], value[b:b + 1], lb.table[b:b + 1],
                                   sinks[b:b + 1, ..., 0], rd.q_off, rd.kv_off, scaling)[0].float()
                d = out[b].float() - od
                eh = d.norm(dim=-1) / od.norm(dim=-1).clamp_min(1e-6)               # [Qn, HQ] per head
                el = d.norm(dim=(-1, -2)) / od.norm(dim=(-1, -2)).clamp_min(1e-6)   # [Qn] whole layer
                a = self.err[self.modes[b]].setdefault(v, [0.0, 0.0, 0])
                a[0] += float(eh.mean(1).sum())
                a[1] += float(el.sum())
                a[2] += Qn
        return out
