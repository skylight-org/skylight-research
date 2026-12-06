"""Multipole attention (MPA) for full generation on the pd/inkling fast decode path (B = 1).

This is the join between the MPA pieces and the LongBench v2 reasoning loop (`dense_lb2_modal.dense_reason`):

  1. context prefill (dense, as for SSA), with `SqqSpy` as row_hook collecting E[q q^T] per full visit;
  2. `MPAGen(cache, L0, Sqq)` clusters the far keys of the REAL prefilled cache (mpa.MPAState, one per full visit);
  3. `install_question()`: the question chunk (multi-token) goes through MPA too (mpa.MPAState.attend);
  4. `install_decode()`: the far region of each full visit is rewritten in cluster order, the bf16 summaries are
     built (mpa_kernels.MPAKernelState) and `MPAGenHook` becomes FA.STATE["decode_hook"], so every generated token,
     inside the captured CUDA graph, attends through the Triton scan / open / merge kernels.

Opening rule is the same in both phases (Barnes-Hut test with threshold tau, no cap on the number opened).
"""

from __future__ import annotations

from typing import Dict

import torch

import inkling_fa as FA
import mpa as MP
import mpa_kernels as MK

FULL_VISITS = (5, 11, 17, 23, 29, 35, 41, 47)


class SqqSpy:
    """row_hook for the dense context prefill: second moment of each full visit's scaled queries (returns None, so
    attention itself runs as usual)."""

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


class MPAGenHook:
    """FA.STATE["decode_hook"]: every full visit goes through the MPA decode kernels. One MPADecoder per distinct
    cluster count (visits with the same count share scratch)."""

    def __init__(self, cache, states: Dict[int, MK.MPAKernelState], decs: Dict[int, MK.MPADecoder], tau: float):
        self.cache, self.states, self.decs, self.tau = cache, states, decs, tau
        k0 = next(iter(states.values()))
        HQ, D = next(iter(decs.values())).HQ, k0.D
        self.out = torch.empty(1, HQ, D, dtype=torch.bfloat16, device=k0.MK.device)

    def __call__(self, module, query, key, value, position_bias, sinks, scaling):
        v = module._sah_visit_idx
        st = self.states[v]
        L = self.cache.layers[v].cumulative_length
        self.decs[st.C](st, query[0, :, 0], key[0], value[0], position_bias.table[0, :, 0], sinks[0, :, 0, 0], L,
                        scaling, self.out[0], self.tau, 0)
        return self.out.unsqueeze(1)

    def warm(self, scaling: float = 128 ** -0.5) -> None:
        """Compile every decoder outside CUDA-graph capture (same stride patterns as the decode call)."""
        seen = set()
        for v, st in self.states.items():
            if st.C in seen:
                continue
            seen.add(st.C)
            dec = self.decs[st.C]
            lay = self.cache.layers[v]
            dev = st.MK.device
            q = torch.zeros(1, dec.HQ, 1, dec.D, dtype=torch.bfloat16, device=dev)[0, :, 0]
            tb = torch.zeros(1, dec.HQ, 1, MK.BAND, dtype=torch.bfloat16, device=dev)[0, :, 0]
            sk = torch.zeros(1, dec.HQ, 1, 1, dtype=torch.bfloat16, device=dev)[0, :, 0, 0]
            dec(st, q, lay.keys[0], lay.values[0], tb, sk, lay.cumulative_length, scaling, self.out[0], self.tau, 0)
        torch.cuda.synchronize()


class MPAGen:
    """MPA for one prompt: clusters from the real prefilled cache, question through the reference, generation
    through the kernels."""

    def __init__(self, cache, L0: int, Sqq: Dict[int, torch.Tensor], tau: float = 0.01, nbar: int = 64,
                 nmax: int = 128, sub: int = 0, tc: int = 64):
        missing = [v for v in FULL_VISITS if v not in Sqq]
        assert not missing, f"no query statistics for full visits {missing} (SqqSpy not called during prefill?)"
        self.cache, self.L0, self.tau, self.tc = cache, L0, tau, tc
        self.ref: Dict[int, MP.MPAState] = {}
        for v in FULL_VISITS:
            lay = cache.layers[v]
            st = MP.MPAState(lay.keys[0], lay.values[0], L0, Sqq[v], nbar=nbar, seed=v, tau=tau, max_open=1.0,
                             sub=sub, nmax=nmax)
            st.max_open = st.C                                                   # no cap, as in the kernels
            self.ref[v] = st
        self.C = {v: st.C for v, st in self.ref.items()}
        self.Nf = self.ref[FULL_VISITS[0]].Nf
        self.q_opened: Dict[int, list] = {}
        self.hook = None

    @staticmethod
    def fits(L0: int, nbar: int = 64) -> bool:
        return L0 - MP.BAND + 1 - MP.SINK > 4 * nbar

    def row_hook(self, module, query, key, value, lb, sinks, scaling):
        v = module._sah_visit_idx
        st = self.ref[v]
        Qn = query.shape[2]
        pos = lb.rd.q_off + torch.arange(Qn, device=query.device)
        o = st.attend(query[0].transpose(0, 1), pos, lb.table[0].transpose(0, 1), sinks[0, :, :, 0].transpose(0, 1),
                      key[0], value[0], scaling, tc=self.tc)
        self.q_opened.setdefault(v, []).append(st.stats["opened_frac"][-1])
        return o.to(query.dtype)[None]                                           # [1, Qn, HQ, D]

    def install_question(self) -> None:
        FA.STATE["row_hook"] = self.row_hook
        FA.STATE["decode_hook"] = None
        FA.STATE["rows"] = None

    def install_decode(self, scaling: float = 128 ** -0.5) -> MPAGenHook:
        """After the question: rewrite the far keys in cluster order, build the kernel summaries, install the hook.
        The reference states are dropped (their key permutation no longer matches the cache)."""
        states, decs = {}, {}
        for v, st in self.ref.items():
            lay = self.cache.layers[v]
            states[v] = MK.MPAKernelState.from_ref(st, lay.keys[0], lay.values[0], permute=True)
            if st.C not in decs:
                decs[st.C] = MK.MPADecoder(st.Hkv, 24, st.D, st.C)
        self.ref = {}
        self.hook = MPAGenHook(self.cache, states, decs, self.tau)
        self.hook.warm(scaling)
        FA.STATE["row_hook"] = None
        FA.STATE["decode_hook"] = self.hook
        FA.STATE["rows"] = None
        return self.hook

    def question_opened(self) -> float:
        xs = [x for o in self.q_opened.values() for x in o]
        return round(sum(xs) / max(len(xs), 1), 5)

    def decode_opened(self) -> float:
        """Fraction of far keys computed exactly at the last decode step, mean over the decoders."""
        if self.hook is None:
            return float("nan")
        fr = [float(d.opened_keys().sum()) / (self.Nf * d.Hkv) for d in self.hook.decs.values()]
        return round(sum(fr) / len(fr), 5)
