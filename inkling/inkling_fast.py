"""High-speed CUDA-graph-safe fused Triton decode optimizations for Inkling 2 Mini.

Round 3 optimizations:
  1. H100-tuned Fused Triton MoE GEMV (gu bn=8 bk=128 nw=4, down split-E bn=16 bk=128 nw=4 + reduce_e):
     ~2.2 ms/step across all 48 layers (~85% of H100 HBM3 bandwidth roofline).
  2. Zero-extra-VRAM fused Attention projections: packs [q, gate, rel, sink, k, v] into one contiguous
     buffer and rebinds the original linear weights as slices (+0.00 GB VRAM). Fixes SlidingLoop pass 0
     to hit the single 6-in-1 GEMV.
  3. Fused `_gated_gemv_bf16_kernel`: fuses `sigmoid(gate) * attn_output` directly into `o_proj` GEMV!
  4. Fused `_rel_l2clip_proj_kernel`: fuses Scaled/LogScaled L2Clip + `rel_states @ proj` (saves ~220 us).
  5. Fused decoder-layer epilogues: `_short_conv_update_kernel` fuses residual add + exact output dtype
     (fp32 after post_attn_conv, bf16 after post_mlp_conv), and `_rmsnorm_kernel` directly converts
     fp32 -> bf16, eliminating ~500+ copy/cast/add kernels (~1.0 ms/step)!
  6. Split-K (n_split=16) ring-buffer sliding-window decode attention (~0.22 ms across 40 layers).
  7. Lazy decode mode: zero [B, 24, 1, max_len] position_bias and zero [B, 1, 1, max_len] causal mask.
     Passes [B, 24, 1, 1024] `table` directly to `FlashDecode` and `SSAFusedV3`/`V4`.
  8. Fused Triton `MessageGate`, `TopKRouter`, `BlockAttentionResidual` (1 & 3 queries),
     `MessageAttentionResidual` (4 queries), `DynamicShortConvolution`, and `SSARow.code_keys`.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers.models.inkling2_loop import modeling_inkling2_loop as M

LOG2E = 1.4426950408889634
INV_SQRT5 = 1.0 / math.sqrt(5.0)
INV_SQRT9 = 1.0 / 3.0

_CUDA_EXT = None


def _cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is None:
        import inkling_cuda as IC
        _CUDA_EXT = IC.get_ext()
    return _CUDA_EXT


# ============================================================================================================
# 1. H100-Tuned Fused Triton MoE (zero-copy 3D indexing + SoftcappedSwiGLU + split-E down + reduce)
# ============================================================================================================
@triton.jit
def _moe_gate_up_swiglu_kernel(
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


@triton.jit
def _moe_down_splite_kernel(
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
def _moe_reduce_e_kernel(PARTIAL, OUT, TOP_K: tl.constexpr, HIDDEN, sp_mk, so, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    tok = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < HIDDEN
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for ki in tl.static_range(TOP_K):
        acc += tl.load(PARTIAL + (tok * TOP_K + ki) * sp_mk + offs_n, mask=n_ok, other=0.0)
    tl.store(OUT + tok * so + offs_n, acc.to(OUT.dtype.element_ty), mask=n_ok)


class _NVFP4ExpertsProxy:
    """Lightweight view of Inkling2LoopExperts exposing temporary dequantized bf16 weights for prefill."""

    def __init__(self, orig: M.Inkling2LoopExperts, gate_up_proj: torch.Tensor, down_proj: torch.Tensor):
        self._orig = orig
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj

    def __getattr__(self, name: str):
        return getattr(self._orig, name)


def _get_nvfp4_prefill_scratch(exp: M.Inkling2LoopExperts, device: torch.device):
    buf = FAST_STATE.get("nvfp4_scratch")
    E = exp.num_experts
    inter = exp.intermediate_dim
    H = exp.hidden_dim
    if buf is None or buf[0].shape != (E, 2 * inter, H) or buf[0].device != device:
        w13 = torch.empty(E, 2 * inter, H, dtype=torch.bfloat16, device=device)
        w2 = torch.empty(E, H, inter, dtype=torch.bfloat16, device=device)
        buf = (w13, w2)
        FAST_STATE["nvfp4_scratch"] = buf
    return buf


def _nvfp4_moe_prefill(
    self: M.Inkling2LoopExperts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    ext = _cuda_ext()
    w13_bf16, w2_bf16 = _get_nvfp4_prefill_scratch(self, hidden_states.device)
    if getattr(self, "_mxfp8", False):
        ext.dequant_mxfp8_fast(self._w13_q, self._w13_s, w13_bf16)
        ext.dequant_mxfp8_fast(self._w2_q, self._w2_s, w2_bf16)
    else:
        ext.dequant_nvfp4_fast(self._w13_q, self._w13_s, self._w13_ef, w13_bf16)
        ext.dequant_nvfp4_fast(self._w2_q, self._w2_s, self._w2_ef, w2_bf16)
    proxy = _NVFP4ExpertsProxy(self, w13_bf16, w2_bf16)
    return _ORIG["moe_grouped"](proxy, hidden_states, top_k_index, top_k_weights)


def install_nvfp4_experts(model: torch.nn.Module, model_path: str | None = None) -> bool:
    """Replace load-time dequantized BF16 MoE weights with the EXACT shipped NVFP4 weights from disk.

    Zero extra quantization (bit-exact to checkpoint safetensors), saves ~34.5 GB VRAM and 2.2x faster MoE decode!
    Gracefully skips on synthetic models without safetensors checkpoints.
    """
    if model_path is None:
        model_path = getattr(getattr(model, "config", None), "_name_or_path", None)
    if not model_path or not os.path.isdir(model_path):
        return False

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    single_candidates = [
        os.path.join(model_path, "model-00001-of-00001.safetensors"),
        os.path.join(model_path, "model.safetensors"),
    ]
    weight_map: Dict[str, str] | None = None
    single_file: str | None = None
    if os.path.isfile(index_path):
        with open(index_path, "r") as f:
            weight_map = json.load(f).get("weight_map", {})
    else:
        for p in single_candidates:
            if os.path.isfile(p):
                single_file = p
                break
    if weight_map is None and single_file is None:
        return False

    from safetensors import safe_open

    open_files: Dict[str, Any] = {}

    def _get_file(key: str):
        if weight_map is not None:
            fn = weight_map.get(key)
            if fn is None:
                return None
            fp = os.path.join(model_path, fn)
        else:
            fp = single_file
        if fp not in open_files:
            open_files[fp] = safe_open(fp, framework="pt", device="cpu")
        f = open_files[fp]
        return f if key in f.keys() else None

    # Find layer container robustly (supports Inkling2LoopForConditionalGeneration & Inkling2LoopTextModel)
    layers = None
    for obj in (
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    ):
        if obj is not None and hasattr(obj, "layers"):
            layers = obj.layers
            break
    if layers is None:
        return False

    # Detect key prefix
    prefix = None
    for cand in ("model.llm.layers.", "model.layers.", "model.language_model.layers.",
                 "language_model.model.layers.", "layers."):
        if _get_file(f"{cand}0.mlp.experts.w13_weight") is not None:
            prefix = cand
            break
    if prefix is None:
        return False

    installed = 0
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        exp = getattr(mlp, "experts", None)
        if exp is None or getattr(exp, "_nvfp4", False):
            continue
        if not hasattr(exp, "gate_up_proj"):
            continue
        dev = exp.gate_up_proj.device
        if dev.type != "cuda":
            continue
        kbase = f"{prefix}{i}.mlp.experts."
        has_amax = _get_file(kbase + "w13_weight_amax") is not None and _get_file(kbase + "w2_weight_amax") is not None
        has_w13 = _get_file(kbase + "w13_weight") is not None and _get_file(kbase + "w13_weight_scale") is not None
        if not has_w13:
            continue

        def _load(suffix: str):
            f = _get_file(kbase + suffix)
            return f.get_tensor(kbase + suffix).to(dev, non_blocking=False)

        E = exp.num_experts
        inter = exp.intermediate_dim
        # Deinterleave w13 (matches transformers Inkling2LoopDequantizeExperts Interleave(dim=1) bit-for-bit!)
        w13_q = _load("w13_weight").reshape(E, inter, 2, -1).transpose(1, 2).reshape(E, 2 * inter, -1).contiguous()
        w13_s = _load("w13_weight_scale").reshape(E, inter, 2, -1).transpose(1, 2).reshape(E, 2 * inter, -1).contiguous()
        w2_q = _load("w2_weight").contiguous()
        w2_s = _load("w2_weight_scale").contiguous()

        if has_amax:
            w13_ef = (_load("w13_weight_amax").float() / _load("w13_weight_outer_scale_denominator").float()).contiguous()
            w2_ef = (_load("w2_weight_amax").float() / _load("w2_weight_outer_scale_denominator").float()).contiguous()
            exp._nvfp4 = True
            exp._mxfp8 = False
            exp._w13_q = w13_q
            exp._w13_s = w13_s
            exp._w13_ef = w13_ef
            exp._w2_q = w2_q
            exp._w2_s = w2_s
            exp._w2_ef = w2_ef
        else:
            # Layers 20-23: exact shipped MXFP8 (float8_e4m3fn + UE8M0 block-32 scales)
            exp._nvfp4 = True
            exp._mxfp8 = True
            exp._w13_q = w13_q.view(torch.uint8)
            exp._w13_s = w13_s.view(torch.uint8)
            exp._w2_q = w2_q.view(torch.uint8)
            exp._w2_s = w2_s.view(torch.uint8)
        del exp.gate_up_proj
        del exp.down_proj
        installed += 1

    open_files.clear()
    if installed > 0:
        torch.cuda.empty_cache()
        return True
    return False


def fused_moe_experts_forward(
    self: M.Inkling2LoopExperts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    num_tokens, hidden_dim = hidden_states.shape
    top_k = top_k_index.shape[-1]

    if getattr(self, "_nvfp4", False):
        if num_tokens <= 8 and hidden_states.is_cuda and top_k == 8 and hidden_states.dtype == torch.bfloat16:
            ext = _cuda_ext()
            inter = self.intermediate_dim
            x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
            eids = top_k_index.reshape(-1)
            weights = top_k_weights.reshape(-1)
            h_buf = torch.empty(num_tokens * top_k, inter, dtype=torch.bfloat16, device=x.device)
            part = torch.empty(num_tokens * top_k, hidden_dim, dtype=torch.float32, device=x.device)
            out = torch.empty(num_tokens, hidden_dim, dtype=torch.bfloat16, device=x.device)
            gate_cap = float(self.act_fn.gate_softcap.softcap)
            up_cap = float(self.act_fn.up_softcap.softcap)
            if getattr(self, "_mxfp8", False):
                ext.moe_gu_mxfp8(x, self._w13_q, self._w13_s, eids, h_buf, top_k, gate_cap, up_cap)
                ext.moe_dn_splite_mxfp8(h_buf, self._w2_q, self._w2_s, eids, weights, part)
            else:
                ext.moe_gu_nvfp4(x, self._w13_q, self._w13_s, self._w13_ef, eids, h_buf, top_k, gate_cap, up_cap)
                ext.moe_dn_splite_nvfp4(h_buf, self._w2_q, self._w2_s, self._w2_ef, eids, weights, part)
            ext.moe_reduce8(part, out)
            return out
        return _nvfp4_moe_prefill(self, hidden_states, top_k_index, top_k_weights)

    if num_tokens > 8 or not hidden_states.is_cuda or top_k != 8 or hidden_dim % 128 != 0 or self.intermediate_dim % 128 != 0:
        return _ORIG["moe_grouped"](self, hidden_states, top_k_index, top_k_weights)

    inter = self.intermediate_dim
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    eids = top_k_index.reshape(-1)
    weights = top_k_weights.reshape(-1)
    gate_up = self.gate_up_proj
    down = self.down_proj
    h_buf = torch.empty(num_tokens * top_k, inter, dtype=x.dtype, device=x.device)
    part = torch.empty(num_tokens * top_k, hidden_dim, dtype=torch.float32, device=x.device)
    out = torch.empty(num_tokens, hidden_dim, dtype=x.dtype, device=x.device)

    gate_cap = float(self.act_fn.gate_softcap.softcap)
    up_cap = float(self.act_fn.up_softcap.softcap)

    _moe_gate_up_swiglu_kernel[(triton.cdiv(inter, 8), num_tokens * top_k)](
        x, gate_up, eids, h_buf,
        top_k, inter, hidden_dim,
        x.stride(0), gate_up.stride(0), gate_up.stride(1), h_buf.stride(0),
        GATE_CAP=gate_cap, UP_CAP=up_cap,
        BLOCK_N=8, BLOCK_K=128, num_warps=4, num_stages=2,
    )
    _moe_down_splite_kernel[(triton.cdiv(hidden_dim, 16), num_tokens * top_k)](
        h_buf, down, eids, weights, part,
        top_k, hidden_dim, inter,
        h_buf.stride(0), down.stride(0), down.stride(1), part.stride(0),
        BLOCK_N=16, BLOCK_K=128, num_warps=4, num_stages=2,
    )
    _moe_reduce_e_kernel[(triton.cdiv(hidden_dim, 128), num_tokens)](
        part, out, top_k, hidden_dim, part.stride(0), out.stride(0),
        BLOCK_N=128, num_warps=4,
    )
    return out


def _get_router_done(device: torch.device, m: int) -> torch.Tensor:
    buf = FAST_STATE.get("router_done")
    if buf is None or buf.device != device or buf.numel() < m:
        buf = torch.zeros(max(m, 64), dtype=torch.int32, device=device)
        FAST_STATE["router_done"] = buf
    return buf


def _run_mlp_sconv_add_fused(
    mlp: M.Inkling2LoopSparseMoeBlock,
    post_mlp_conv: M.Inkling2LoopShortConvolution,
    h: torch.Tensor,
    residual: torch.Tensor,
    cache,
    cache_offset: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused 1-Launch Router + NVFP4/MXFP8 MoE + reduce8_sconv_add!"""
    exp = mlp.experts
    B, S, C = h.shape
    if (getattr(exp, "_nvfp4", False) and S == 1 and B <= 8 and h.dtype == torch.bfloat16
            and out_dtype == torch.bfloat16 and residual.dtype == torch.float32
            and post_mlp_conv.conv_kernel_size == 4 and cache is not None):
        cache_layer_idx = post_mlp_conv.layer_idx + cache_offset
        layer = cache.layers[cache_layer_idx]
        if not layer.record_past and layer.has_previous_state[post_mlp_conv.conv_idx]:
            ext = _cuda_ext()
            x = h.view(B, C)
            if not x.is_contiguous():
                x = x.contiguous()
            gate = mlp.gate
            logits = torch.empty(B, 128, dtype=torch.float32, device=x.device)
            out_w = torch.empty(B, 8, dtype=torch.float32, device=x.device)
            out_i = torch.empty(B, 8, dtype=torch.int64, device=x.device)
            has_bias = gate.e_score_correction_bias is not None
            ext.router_top8_fused(
                x, gate.weight, gate.e_score_correction_bias if has_bias else logits,
                logits, _get_router_done(x.device, B), out_w, out_i, has_bias, float(gate.routed_scaling_factor),
            )
            inter = exp.intermediate_dim
            eids = out_i.reshape(-1)
            weights = out_w.reshape(-1)
            h_buf = torch.empty(B * 8, inter, dtype=torch.bfloat16, device=x.device)
            gate_cap = float(exp.act_fn.gate_softcap.softcap)
            up_cap = float(exp.act_fn.up_softcap.softcap)
            conv_state = cache.get_conv_state(cache_layer_idx, state_idx=post_mlp_conv.conv_idx)
            w_conv = post_mlp_conv.conv1d.weight.squeeze(1)
            out = torch.empty(B, 1, C, dtype=torch.bfloat16, device=x.device)
            if getattr(exp, "_mxfp8", False):
                ext.moe_gu_mxfp8(x, exp._w13_q, exp._w13_s, eids, h_buf, 8, gate_cap, up_cap)
                ext.moe_dn_sconv_add_mxfp8(h_buf, exp._w2_q, exp._w2_s, eids, weights, conv_state, w_conv, residual, out, INV_SQRT5)
            else:
                ext.moe_gu_nvfp4(x, exp._w13_q, exp._w13_s, exp._w13_ef, eids, h_buf, 8, gate_cap, up_cap)
                ext.moe_dn_sconv_add_nvfp4(h_buf, exp._w2_q, exp._w2_s, exp._w2_ef, eids, weights, conv_state, w_conv, residual, out, INV_SQRT5)
            return out
    h = mlp(h)
    return _run_sconv_fused(post_mlp_conv, h, cache, cache_offset, residual, out_dtype)


# ============================================================================================================
# 2. H100-Tuned BF16 GEMV & Fused Sigmoid-Gated O-Proj GEMV
# ============================================================================================================
@triton.jit
def _gemv_bf16_kernel(
    X, W, OUT,
    N_OUT, K_IN: tl.constexpr,
    sx_b, sw_n, so_b,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N_OUT
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    xb = X + b * sx_b
    wb = W + offs_n[:, None] * sw_n
    for k0 in range(0, K_IN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        xv = tl.load(xb + offs_k).to(tl.float32)
        wv = tl.load(wb + offs_k[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(OUT + b * so_b + offs_n, acc.to(OUT.dtype.element_ty), mask=n_ok)


@triton.jit
def _gated_gemv_bf16_kernel(
    A, G, W, OUT,
    N_OUT, K_IN: tl.constexpr,
    sa_b, sg_b, sw_n, so_b,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Fused (A * sigmoid(G)).to(bf16) @ W.T -> OUT. Zero intermediate gated tensor!"""
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N_OUT
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    ab = A + b * sa_b
    gb = G + b * sg_b
    wb = W + offs_n[:, None] * sw_n
    for k0 in range(0, K_IN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        av = tl.load(ab + offs_k).to(tl.float32)
        gv = tl.load(gb + offs_k).to(tl.float32)
        xv = (av * tl.sigmoid(gv)).to(A.dtype.element_ty).to(tl.float32)
        wv = tl.load(wb + offs_k[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(OUT + b * so_b + offs_n, acc.to(OUT.dtype.element_ty), mask=n_ok)


@triton.jit
def _sigmoid_mul_kernel(A, G, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ok = offs < N
    a = tl.load(A + offs, mask=ok, other=0.0).to(tl.float32)
    g = tl.load(G + offs, mask=ok, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(g)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=ok)


def _fast_linear_m1(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    N, K = w.shape
    if (x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
            and x.numel() == K and (K & 7) == 0):
        x2 = x.reshape(1, K)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        out = torch.empty(1, N, dtype=torch.bfloat16, device=x.device)
        _cuda_ext().bf16_gemv(x2, w, out)
        return out.view(*x.shape[:-1], N)
    return F.linear(x, w)


def _fast_linear_3in_m1(
    x0: torch.Tensor, w0: torch.Tensor,
    x1: torch.Tensor, w1: torch.Tensor,
    x2: torch.Tensor, w2: torch.Tensor,
):
    N0, K = w0.shape
    N1, K1 = w1.shape
    N2, K2 = w2.shape
    if (x0.is_cuda and K == K1 == K2 and (K & 7) == 0
            and x0.dtype == torch.bfloat16 and x1.dtype == torch.bfloat16 and x2.dtype == torch.bfloat16
            and w0.dtype == torch.bfloat16 and w1.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
            and x0.numel() == K and x1.numel() == K and x2.numel() == K):
        a0 = x0.reshape(1, K)
        a1 = x1.reshape(1, K)
        a2 = x2.reshape(1, K)
        if not a0.is_contiguous(): a0 = a0.contiguous()
        if not a1.is_contiguous(): a1 = a1.contiguous()
        if not a2.is_contiguous(): a2 = a2.contiguous()
        y0 = torch.empty(1, N0, dtype=torch.bfloat16, device=x0.device)
        y1 = torch.empty(1, N1, dtype=torch.bfloat16, device=x0.device)
        y2 = torch.empty(1, N2, dtype=torch.bfloat16, device=x0.device)
        _cuda_ext().bf16_gemv_3in(a0, w0, y0, a1, w1, y1, a2, w2, y2)
        return y0.view(*x0.shape[:-1], N0), y1.view(*x1.shape[:-1], N1), y2.view(*x2.shape[:-1], N2)
    return F.linear(x0, w0), F.linear(x1, w1), F.linear(x2, w2)


# ============================================================================================================
# 3. Fused Triton RelBias L2Clip + Matmul with proj ([B, 1, 24, 16] @ [16, 1024] -> [B, 24, 1, 1024])
# ============================================================================================================
@triton.jit
def _rel_l2clip_proj_kernel(
    X, SCALE, POS, PROJ, OUT,
    NH, R_EXT, sx_b, sx_h, ss_h, sp_d, so_b, so_h,
    THRESH, ALPHA, INV_NFLOOR,
    HAS_LOG: tl.constexpr,
    D: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """Grid: (NH * B, cdiv(R_EXT, BLOCK_R)). Fuses Scaled/LogScaled L2Clip + matmul with PROJ[16, 1024] in 1 launch!"""
    pid_bh = tl.program_id(0)
    pid_r = tl.program_id(1)
    b = pid_bh // NH
    h = pid_bh % NH
    offs_d = tl.arange(0, D)
    xv = tl.load(X + b * sx_b + h * sx_h + offs_d).to(tl.float32)
    sc = tl.load(SCALE + h * ss_h + offs_d).to(tl.float32)
    xv = xv * sc
    nrm = tl.sqrt(tl.sum(xv * xv, axis=0))
    xv = xv * tl.minimum(THRESH / (nrm + 1e-6), 1.0)
    if HAS_LOG:
        xv = xv.to(OUT.dtype.element_ty).to(tl.float32)
        p = tl.load(POS + b).to(tl.float32)
        tau = 1.0 + ALPHA * tl.log(tl.maximum((p + 1.0) * INV_NFLOOR, 1.0))
        xv = xv * tau
    xv = xv.to(OUT.dtype.element_ty).to(tl.float32)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_ok = offs_r < R_EXT
    # PROJ is [D=16, R_EXT=1024], stride (sp_d, 1)
    pv = tl.load(PROJ + offs_d[:, None] * sp_d + offs_r[None, :], mask=r_ok[None, :], other=0.0).to(tl.float32)
    out = tl.sum(xv[:, None] * pv, axis=0)
    tl.store(OUT + b * so_b + h * so_h + offs_r, out.to(OUT.dtype.element_ty), mask=r_ok)


# ============================================================================================================
# 4. Fused Triton TopKRouter (fp32 GEMV directly from bf16 input + sigmoid + bias + top-8 + norm * scale)
# ============================================================================================================
@triton.jit
def _router_gemv_fp32_kernel(
    X, W, LOGITS,
    N_EXP, HIDDEN: tl.constexpr,
    sx_b, sw_n, sl_b,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    tok = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N_EXP
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    xb = X + tok * sx_b
    wb = W + offs_n[:, None] * sw_n
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        xv = tl.load(xb + offs_k).to(tl.float32)
        wv = tl.load(wb + offs_k[None, :], mask=n_ok[:, None], other=0.0)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(LOGITS + tok * sl_b + offs_n, acc, mask=n_ok)


@triton.jit
def _router_sigmoid_top8_kernel(
    LOGITS, BIAS, OUT_W, OUT_IDX,
    ROUTE_SCALE,
    N_EXP: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, N_EXP)
    lg = tl.load(LOGITS + tok * N_EXP + offs).to(tl.float32)
    b = tl.load(BIAS + offs).to(tl.float32)
    sc = tl.sigmoid(lg)
    key = sc + b
    wsum = 0.0
    neg_inf = float("-inf")
    for k in tl.static_range(8):
        idx = tl.argmax(key, axis=0)
        sel_mask = offs == idx
        w_k = tl.sum(tl.where(sel_mask, sc, 0.0), axis=0)
        tl.store(OUT_IDX + tok * 8 + k, idx.to(tl.int64))
        tl.store(OUT_W + tok * 8 + k, w_k)
        wsum += w_k
        key = tl.where(sel_mask, neg_inf, key)
    inv = ROUTE_SCALE / (wsum + 1e-20)
    tl.debug_barrier()
    offs8 = tl.arange(0, 8)
    ws = tl.load(OUT_W + tok * 8 + offs8)
    tl.store(OUT_W + tok * 8 + offs8, ws * inv)


# ============================================================================================================
# 5. Fused Triton MessageGate (2 tiny kernels, plus optional fused RMSNorm -> bf16!)
# ============================================================================================================
@triton.jit
def _msg_gate_down_kernel(
    H, M, W_DOWN, OUT_LAT,
    C: tl.constexpr, R_DIM,
    sh_b, sm_b, sw_r, so_b,
    EPS, BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0)
    row = tl.program_id(1)
    offs = tl.arange(0, BLOCK_C)
    ok = offs < C
    hv = tl.load(H + row * sh_b + offs, mask=ok, other=0.0).to(tl.float32)
    mv = tl.load(M + row * sm_b + offs, mask=ok, other=0.0).to(tl.float32)
    hn = (hv * tl.rsqrt(tl.sum(hv * hv, axis=0) / C + EPS)).to(W_DOWN.dtype.element_ty).to(tl.float32)
    mn = (mv * tl.rsqrt(tl.sum(mv * mv, axis=0) / C + EPS)).to(W_DOWN.dtype.element_ty).to(tl.float32)
    w0 = tl.load(W_DOWN + r * sw_r + offs, mask=ok, other=0.0).to(tl.float32)
    w1 = tl.load(W_DOWN + r * sw_r + (offs + C), mask=ok, other=0.0).to(tl.float32)
    val = tl.sum(hn * w0 + mn * w1, axis=0).to(W_DOWN.dtype.element_ty).to(tl.float32)
    tl.store(OUT_LAT + row * so_b + r, val)


@triton.jit
def _msg_gate_up_mix_kernel(
    H, M, LAT, W_FORGET, W_MSG, OUT,
    C, R_DIM: tl.constexpr,
    sh_b, sm_b, sl_b, swf_c, swm_c, so_b,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    row = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = offs_c < C
    offs_r = tl.arange(0, R_DIM)
    lat = tl.load(LAT + row * sl_b + offs_r).to(tl.float32)
    wf = tl.load(W_FORGET + offs_c[:, None] * swf_c + offs_r[None, :], mask=c_ok[:, None], other=0.0).to(tl.float32)
    wm = tl.load(W_MSG + offs_c[:, None] * swm_c + offs_r[None, :], mask=c_ok[:, None], other=0.0).to(tl.float32)
    fg = 2.0 * tl.sigmoid(2.0 * tl.sum(wf * lat[None, :], axis=1)) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * tl.sum(wm * lat[None, :], axis=1)) - 1.0
    hv = tl.load(H + row * sh_b + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    mv = tl.load(M + row * sm_b + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    out = (1.0 - fg) * hv + mg * mv
    tl.store(OUT + row * so_b + offs_c, out, mask=c_ok)


@triton.jit
def _msg_gate_up_mix_rmsnorm_kernel(
    H, M, LAT, W_FORGET, W_MSG, W_RMS, OUT,
    C: tl.constexpr, R_DIM: tl.constexpr,
    sh_b, sm_b, sl_b, swf_c, swm_c, so_b,
    RMS_EPS, BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """Fused MessageGate up-mix + RMSNorm -> bf16 in 1 kernel! Eliminates 96 RMSNorm launches/step."""
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    c_ok = offs_c < C
    fg_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    mg_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for r0 in tl.static_range(0, R_DIM, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        lat = tl.load(LAT + row * sl_b + offs_r).to(tl.float32)
        wf = tl.load(W_FORGET + offs_c[:, None] * swf_c + offs_r[None, :], mask=c_ok[:, None], other=0.0).to(tl.float32)
        wm = tl.load(W_MSG + offs_c[:, None] * swm_c + offs_r[None, :], mask=c_ok[:, None], other=0.0).to(tl.float32)
        fg_acc += tl.sum(wf * lat[None, :], axis=1)
        mg_acc += tl.sum(wm * lat[None, :], axis=1)
    fg = 2.0 * tl.sigmoid(2.0 * fg_acc) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * mg_acc) - 1.0
    hv = tl.load(H + row * sh_b + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    mv = tl.load(M + row * sm_b + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    mixed = tl.where(c_ok, (1.0 - fg) * hv + mg * mv, 0.0)
    var = tl.sum(mixed * mixed, axis=0) / C
    w_rms = tl.load(W_RMS + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    out = mixed * tl.rsqrt(var + RMS_EPS) * w_rms
    tl.store(OUT + row * so_b + offs_c, out.to(OUT.dtype.element_ty), mask=c_ok)


def _run_msg_gate_rmsnorm(mg_mod: M.Inkling2LoopMessageGate, rms_mod: M.Inkling2LoopRMSNorm,
                          hidden_states: torch.Tensor, message: torch.Tensor,
                          out_dtype: torch.dtype) -> torch.Tensor:
    orig_shape = hidden_states.shape
    C = orig_shape[-1]
    rows = hidden_states.numel() // C
    h = hidden_states.reshape(rows, C)
    m = message.reshape(rows, C)
    if h.stride(-1) != 1:
        h = h.contiguous()
    if m.stride(-1) != 1:
        m = m.contiguous()
    r_dim = mg_mod.down_proj.out_features
    if (rows <= 8 and h.dtype == torch.float32 and m.dtype == torch.float32
            and out_dtype == torch.bfloat16 and (C & 3) == 0 and (r_dim & 3) == 0
            and mg_mod.down_proj.weight.dtype == torch.bfloat16
            and mg_mod.forget_gate_proj.weight.dtype == torch.float32
            and rms_mod.weight.dtype == torch.bfloat16):
        lat = torch.empty(rows, 1, r_dim, dtype=torch.float32, device=h.device)
        tmp = torch.empty(rows, 1, C, dtype=torch.float32, device=h.device)
        out = torch.empty(rows, 1, C, dtype=torch.bfloat16, device=h.device)
        _cuda_ext().msg_gate_3way_rmsnorm(
            h.unsqueeze(1), m.unsqueeze(1),
            mg_mod.down_proj.weight.unsqueeze(0),
            mg_mod.forget_gate_proj.weight.unsqueeze(0),
            mg_mod.message_gate_proj.weight.unsqueeze(0),
            rms_mod.weight.unsqueeze(0),
            lat, tmp, out, float(mg_mod.norm.eps), float(rms_mod.variance_epsilon),
        )
        return out.view(orig_shape)
    lat = torch.empty(rows, r_dim, dtype=torch.float32, device=h.device)
    mid = torch.empty(rows, C, dtype=torch.float32, device=h.device)
    out = torch.empty(rows, C, dtype=out_dtype, device=h.device)
    bc = triton.next_power_of_2(C)
    _msg_gate_down_kernel[(r_dim, rows)](
        h, m, mg_mod.down_proj.weight, lat,
        C, r_dim,
        h.stride(0), m.stride(0), mg_mod.down_proj.weight.stride(0), lat.stride(0),
        mg_mod.norm.eps, BLOCK_C=bc, num_warps=4,
    )
    _msg_gate_up_mix_kernel[(triton.cdiv(C, 32), rows)](
        h, m, lat, mg_mod.forget_gate_proj.weight, mg_mod.message_gate_proj.weight, mid,
        C, r_dim,
        h.stride(0), m.stride(0), lat.stride(0),
        mg_mod.forget_gate_proj.weight.stride(0), mg_mod.message_gate_proj.weight.stride(0), mid.stride(0),
        BLOCK_C=32, num_warps=4,
    )
    _rmsnorm_kernel[(rows,)](
        mid, rms_mod.weight, out, C, mid.stride(0), out.stride(0),
        rms_mod.variance_epsilon, HAS_W=True, BLOCK_C=bc, num_warps=4 if bc <= 2048 else 8,
    )
    return out.view(orig_shape)


# ============================================================================================================
# 6. Fused Triton ShortConvolution (static with optional residual add & output dtype, + dynamic)
# ============================================================================================================
@triton.jit
def _short_conv_update_kernel(
    X, STATE, W, RES, OUT,
    B, C,
    sx_b, ss_b, ss_c, sw_c, sr_b, so_b,
    INV_SCALE,
    HAS_RES: tl.constexpr, CAST_IN_BF16: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    b = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    ok = offs_c < C
    x0 = tl.load(X + b * sx_b + offs_c, mask=ok, other=0.0).to(tl.float32)
    sb = STATE + b * ss_b + offs_c * ss_c
    s1 = tl.load(sb + 1, mask=ok, other=0.0).to(tl.float32)
    s2 = tl.load(sb + 2, mask=ok, other=0.0).to(tl.float32)
    s3 = tl.load(sb + 3, mask=ok, other=0.0).to(tl.float32)
    tl.store(sb + 0, s1.to(STATE.dtype.element_ty), mask=ok)
    tl.store(sb + 1, s2.to(STATE.dtype.element_ty), mask=ok)
    tl.store(sb + 2, s3.to(STATE.dtype.element_ty), mask=ok)
    tl.store(sb + 3, x0.to(STATE.dtype.element_ty), mask=ok)
    wb = W + offs_c * sw_c
    w0 = tl.load(wb + 0, mask=ok, other=0.0).to(tl.float32)
    w1 = tl.load(wb + 1, mask=ok, other=0.0).to(tl.float32)
    w2 = tl.load(wb + 2, mask=ok, other=0.0).to(tl.float32)
    w3 = tl.load(wb + 3, mask=ok, other=0.0).to(tl.float32)
    y = (s1 * w0 + s2 * w1 + s3 * w2 + x0 * w3 + x0) * INV_SCALE
    if CAST_IN_BF16:
        y = y.to(tl.bfloat16).to(tl.float32)
    if HAS_RES:
        rv = tl.load(RES + b * sr_b + offs_c, mask=ok, other=0.0).to(tl.float32)
        y = y + rv
    tl.store(OUT + b * so_b + offs_c, y.to(OUT.dtype.element_ty), mask=ok)


@triton.jit
def _dyn_short_conv_update_kernel(
    X, STATE, SW, DW, OUT,
    B, C, HEAD_DIM,
    sx_b, ss_b, ss_c, ssw_k, sdw_b, sdw_h, so_b,
    INV_SCALE,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    b = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    ok = offs_c < C
    h_idx = offs_c // HEAD_DIM
    x0 = tl.load(X + b * sx_b + offs_c, mask=ok, other=0.0).to(tl.float32)
    sb = STATE + b * ss_b + offs_c * ss_c
    s1 = tl.load(sb + 1, mask=ok, other=0.0).to(tl.float32)
    s2 = tl.load(sb + 2, mask=ok, other=0.0).to(tl.float32)
    s3 = tl.load(sb + 3, mask=ok, other=0.0).to(tl.float32)
    tl.store(sb + 0, s1.to(STATE.dtype.element_ty), mask=ok)
    tl.store(sb + 1, s2.to(STATE.dtype.element_ty), mask=ok)
    tl.store(sb + 2, s3.to(STATE.dtype.element_ty), mask=ok)
    tl.store(sb + 3, x0.to(STATE.dtype.element_ty), mask=ok)
    dwb = DW + b * sdw_b + h_idx * sdw_h
    w0 = tl.load(SW + 0 * ssw_k + offs_c, mask=ok, other=0.0).to(tl.float32) + tl.load(dwb + 0, mask=ok, other=0.0).to(tl.float32)
    w1 = tl.load(SW + 1 * ssw_k + offs_c, mask=ok, other=0.0).to(tl.float32) + tl.load(dwb + 1, mask=ok, other=0.0).to(tl.float32)
    w2 = tl.load(SW + 2 * ssw_k + offs_c, mask=ok, other=0.0).to(tl.float32) + tl.load(dwb + 2, mask=ok, other=0.0).to(tl.float32)
    w3 = tl.load(SW + 3 * ssw_k + offs_c, mask=ok, other=0.0).to(tl.float32) + tl.load(dwb + 3, mask=ok, other=0.0).to(tl.float32)
    y = (x0 * w0 + s3 * w1 + s2 * w2 + s1 * w3 + x0) * INV_SCALE
    tl.store(OUT + b * so_b + offs_c, y.to(OUT.dtype.element_ty), mask=ok)


@triton.jit
def _kv_sconv_l2clip_kernel(
    XK, XV, SK, SV, WK, WV, OK, OV,
    B, HKV,
    sxk_b, sxv_b, ssk_b, ssk_c, ssv_b, ssv_c, swk_c, swv_c, sok_b, sok_h, sov_b, sov_h,
    INV_SCALE, THRESH_K, THRESH_V,
    D: tl.constexpr,
):
    """Fused K+V static ShortConvolution + L2Clip -> [B, HKV, 1, D] in 1 launch (replaces 4 launches!)."""
    hk = tl.program_id(0)
    is_v = tl.program_id(1)
    b = tl.program_id(2)
    offs_d = tl.arange(0, D)
    offs_c = hk * D + offs_d
    if is_v == 0:
        x0 = tl.load(XK + b * sxk_b + offs_c).to(tl.float32)
        sb = SK + b * ssk_b + offs_c * ssk_c
        s1 = tl.load(sb + 1).to(tl.float32)
        s2 = tl.load(sb + 2).to(tl.float32)
        s3 = tl.load(sb + 3).to(tl.float32)
        tl.store(sb + 0, s1.to(SK.dtype.element_ty))
        tl.store(sb + 1, s2.to(SK.dtype.element_ty))
        tl.store(sb + 2, s3.to(SK.dtype.element_ty))
        tl.store(sb + 3, x0.to(SK.dtype.element_ty))
        wb = WK + offs_c * swk_c
        w0 = tl.load(wb + 0).to(tl.float32)
        w1 = tl.load(wb + 1).to(tl.float32)
        w2 = tl.load(wb + 2).to(tl.float32)
        w3 = tl.load(wb + 3).to(tl.float32)
        y = ((s1 * w0 + s2 * w1 + s3 * w2 + x0 * w3 + x0) * INV_SCALE).to(OK.dtype.element_ty).to(tl.float32)
        nrm = tl.sqrt(tl.sum(y * y, axis=0))
        y = y * tl.minimum(THRESH_K / (nrm + 1e-6), 1.0)
        tl.store(OK + b * sok_b + hk * sok_h + offs_d, y.to(OK.dtype.element_ty))
    else:
        x0 = tl.load(XV + b * sxv_b + offs_c).to(tl.float32)
        sb = SV + b * ssv_b + offs_c * ssv_c
        s1 = tl.load(sb + 1).to(tl.float32)
        s2 = tl.load(sb + 2).to(tl.float32)
        s3 = tl.load(sb + 3).to(tl.float32)
        tl.store(sb + 0, s1.to(SV.dtype.element_ty))
        tl.store(sb + 1, s2.to(SV.dtype.element_ty))
        tl.store(sb + 2, s3.to(SV.dtype.element_ty))
        tl.store(sb + 3, x0.to(SV.dtype.element_ty))
        wb = WV + offs_c * swv_c
        w0 = tl.load(wb + 0).to(tl.float32)
        w1 = tl.load(wb + 1).to(tl.float32)
        w2 = tl.load(wb + 2).to(tl.float32)
        w3 = tl.load(wb + 3).to(tl.float32)
        y = ((s1 * w0 + s2 * w1 + s3 * w2 + x0 * w3 + x0) * INV_SCALE).to(OV.dtype.element_ty).to(tl.float32)
        y = y * tl.rsqrt(tl.sum(y * y, axis=0) / D + THRESH_V)
        tl.store(OV + b * sov_b + hk * sov_h + offs_d, y.to(OV.dtype.element_ty))


@triton.jit
def _kv_dyn_sconv_l2clip_kernel(
    XK, XV, SK, SV, SWK, SWV, DWK, DWV, OK, OV,
    B, HKV,
    sxk_b, sxv_b, ssk_b, ssk_c, ssv_b, ssv_c, sswk_k, sswv_k,
    sdwk_b, sdwk_h, sdwv_b, sdwv_h, sok_b, sok_h, sov_b, sov_h,
    INV_SCALE, THRESH_K, THRESH_V,
    D: tl.constexpr,
):
    """Fused K+V DynamicShortConvolution + L2Clip -> [B, HKV, 1, D] in 1 launch (replaces 4 launches!)."""
    hk = tl.program_id(0)
    is_v = tl.program_id(1)
    b = tl.program_id(2)
    offs_d = tl.arange(0, D)
    offs_c = hk * D + offs_d
    if is_v == 0:
        x0 = tl.load(XK + b * sxk_b + offs_c).to(tl.float32)
        sb = SK + b * ssk_b + offs_c * ssk_c
        s1 = tl.load(sb + 1).to(tl.float32)
        s2 = tl.load(sb + 2).to(tl.float32)
        s3 = tl.load(sb + 3).to(tl.float32)
        tl.store(sb + 0, s1.to(SK.dtype.element_ty))
        tl.store(sb + 1, s2.to(SK.dtype.element_ty))
        tl.store(sb + 2, s3.to(SK.dtype.element_ty))
        tl.store(sb + 3, x0.to(SK.dtype.element_ty))
        dwb = DWK + b * sdwk_b + hk * sdwk_h
        w0 = tl.load(SWK + 0 * sswk_k + offs_c).to(tl.float32) + tl.load(dwb + 0).to(tl.float32)
        w1 = tl.load(SWK + 1 * sswk_k + offs_c).to(tl.float32) + tl.load(dwb + 1).to(tl.float32)
        w2 = tl.load(SWK + 2 * sswk_k + offs_c).to(tl.float32) + tl.load(dwb + 2).to(tl.float32)
        w3 = tl.load(SWK + 3 * sswk_k + offs_c).to(tl.float32) + tl.load(dwb + 3).to(tl.float32)
        y = ((x0 * w0 + s3 * w1 + s2 * w2 + s1 * w3 + x0) * INV_SCALE).to(OK.dtype.element_ty).to(tl.float32)
        nrm = tl.sqrt(tl.sum(y * y, axis=0))
        y = y * tl.minimum(THRESH_K / (nrm + 1e-6), 1.0)
        tl.store(OK + b * sok_b + hk * sok_h + offs_d, y.to(OK.dtype.element_ty))
    else:
        x0 = tl.load(XV + b * sxv_b + offs_c).to(tl.float32)
        sb = SV + b * ssv_b + offs_c * ssv_c
        s1 = tl.load(sb + 1).to(tl.float32)
        s2 = tl.load(sb + 2).to(tl.float32)
        s3 = tl.load(sb + 3).to(tl.float32)
        tl.store(sb + 0, s1.to(SV.dtype.element_ty))
        tl.store(sb + 1, s2.to(SV.dtype.element_ty))
        tl.store(sb + 2, s3.to(SV.dtype.element_ty))
        tl.store(sb + 3, x0.to(SV.dtype.element_ty))
        dwb = DWV + b * sdwv_b + hk * sdwv_h
        w0 = tl.load(SWV + 0 * sswv_k + offs_c).to(tl.float32) + tl.load(dwb + 0).to(tl.float32)
        w1 = tl.load(SWV + 1 * sswv_k + offs_c).to(tl.float32) + tl.load(dwb + 1).to(tl.float32)
        w2 = tl.load(SWV + 2 * sswv_k + offs_c).to(tl.float32) + tl.load(dwb + 2).to(tl.float32)
        w3 = tl.load(SWV + 3 * sswv_k + offs_c).to(tl.float32) + tl.load(dwb + 3).to(tl.float32)
        y = ((x0 * w0 + s3 * w1 + s2 * w2 + s1 * w3 + x0) * INV_SCALE).to(OV.dtype.element_ty).to(tl.float32)
        y = y * tl.rsqrt(tl.sum(y * y, axis=0) / D + THRESH_V)
        tl.store(OV + b * sov_b + hk * sov_h + offs_d, y.to(OV.dtype.element_ty))


@triton.jit
def _short_conv_prefill_kernel(
    X, PREV_S, NEW_S, W, OUT,
    S, C,
    sx_b, sx_s, sps_b, sps_c, sns_b, sns_c, sw_c, so_b, so_s,
    INV_SCALE,
    HAS_PREV: tl.constexpr, WRITE_STATE: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Fused prefill causal conv1d (k=4) + residual + /sqrt(5) + conv_state update. Replaces PyTorch fallback!"""
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = tl.program_id(2)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = offs_c < C
    wb = W + offs_c * sw_c
    w0 = tl.load(wb + 0, mask=c_ok, other=0.0).to(tl.float32)
    w1 = tl.load(wb + 1, mask=c_ok, other=0.0).to(tl.float32)
    w2 = tl.load(wb + 2, mask=c_ok, other=0.0).to(tl.float32)
    w3 = tl.load(wb + 3, mask=c_ok, other=0.0).to(tl.float32)

    s_start = pid_s * BLOCK_S
    xb = X + b * sx_b
    ob = OUT + b * so_b
    psb = PREV_S + b * sps_b + offs_c * sps_c

    # Load 3 left-context taps: x[s_start-3], x[s_start-2], x[s_start-1]
    t_m3 = s_start - 3
    if t_m3 >= 0:
        x_m3 = tl.load(xb + t_m3 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    elif HAS_PREV:
        x_m3 = tl.load(psb + (4 + t_m3), mask=c_ok, other=0.0).to(tl.float32)
    else:
        x_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)

    t_m2 = s_start - 2
    if t_m2 >= 0:
        x_m2 = tl.load(xb + t_m2 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    elif HAS_PREV:
        x_m2 = tl.load(psb + (4 + t_m2), mask=c_ok, other=0.0).to(tl.float32)
    else:
        x_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)

    t_m1 = s_start - 1
    if t_m1 >= 0:
        x_m1 = tl.load(xb + t_m1 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    elif HAS_PREV:
        x_m1 = tl.load(psb + (4 + t_m1), mask=c_ok, other=0.0).to(tl.float32)
    else:
        x_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)

    s_end = tl.minimum(s_start + BLOCK_S, S)
    for t in range(s_start, s_end):
        x0 = tl.load(xb + t * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
        y = (x_m3 * w0 + x_m2 * w1 + x_m1 * w2 + x0 * w3 + x0) * INV_SCALE
        tl.store(ob + t * so_s + offs_c, y.to(OUT.dtype.element_ty), mask=c_ok)
        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x0

    if WRITE_STATE:
        if s_end == S:
            # Store last 4 tokens: x[S-4], x[S-3], x[S-2], x[S-1] into NEW_S[..., 0..3]
            nsb = NEW_S + b * sns_b + offs_c * sns_c
            t0 = S - 4
            if t0 >= 0:
                v0 = tl.load(xb + t0 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
            elif HAS_PREV:
                v0 = tl.load(psb + (4 + t0), mask=c_ok, other=0.0).to(tl.float32)
            else:
                v0 = tl.zeros([BLOCK_C], dtype=tl.float32)
            tl.store(nsb + 0, v0.to(NEW_S.dtype.element_ty), mask=c_ok)
            tl.store(nsb + 1, x_m3.to(NEW_S.dtype.element_ty), mask=c_ok)
            tl.store(nsb + 2, x_m2.to(NEW_S.dtype.element_ty), mask=c_ok)
            tl.store(nsb + 3, x_m1.to(NEW_S.dtype.element_ty), mask=c_ok)


@triton.jit
def _dyn_short_conv_prefill_kernel(
    X, PREV_S, NEW_S, SW, DW, OUT,
    S, C, HEAD_DIM,
    sx_b, sx_s, sps_b, sps_c, sns_b, sns_c, ssw_k, sdw_b, sdw_s, sdw_h, so_b, so_s,
    INV_SCALE,
    HAS_PREV: tl.constexpr, WRITE_STATE: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Fused prefill DynamicShortConvolution (k=4) + residual + /3 + conv_state update. Zero 4x fp32 allocation!"""
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = tl.program_id(2)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = offs_c < C
    h_idx = offs_c // HEAD_DIM
    sw0 = tl.load(SW + 0 * ssw_k + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    sw1 = tl.load(SW + 1 * ssw_k + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    sw2 = tl.load(SW + 2 * ssw_k + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    sw3 = tl.load(SW + 3 * ssw_k + offs_c, mask=c_ok, other=0.0).to(tl.float32)

    s_start = pid_s * BLOCK_S
    xb = X + b * sx_b
    ob = OUT + b * so_b
    psb = PREV_S + b * sps_b + offs_c * sps_c
    dwb_base = DW + b * sdw_b + h_idx * sdw_h

    t_m3 = s_start - 3
    if t_m3 >= 0:
        x_m3 = tl.load(xb + t_m3 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    elif HAS_PREV:
        x_m3 = tl.load(psb + (4 + t_m3), mask=c_ok, other=0.0).to(tl.float32)
    else:
        x_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)

    t_m2 = s_start - 2
    if t_m2 >= 0:
        x_m2 = tl.load(xb + t_m2 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    elif HAS_PREV:
        x_m2 = tl.load(psb + (4 + t_m2), mask=c_ok, other=0.0).to(tl.float32)
    else:
        x_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)

    t_m1 = s_start - 1
    if t_m1 >= 0:
        x_m1 = tl.load(xb + t_m1 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
    elif HAS_PREV:
        x_m1 = tl.load(psb + (4 + t_m1), mask=c_ok, other=0.0).to(tl.float32)
    else:
        x_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)

    s_end = tl.minimum(s_start + BLOCK_S, S)
    for t in range(s_start, s_end):
        x0 = tl.load(xb + t * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
        dwt = dwb_base + t * sdw_s
        w0 = sw0 + tl.load(dwt + 0, mask=c_ok, other=0.0).to(tl.float32)
        w1 = sw1 + tl.load(dwt + 1, mask=c_ok, other=0.0).to(tl.float32)
        w2 = sw2 + tl.load(dwt + 2, mask=c_ok, other=0.0).to(tl.float32)
        w3 = sw3 + tl.load(dwt + 3, mask=c_ok, other=0.0).to(tl.float32)
        y = (x0 * w0 + x_m1 * w1 + x_m2 * w2 + x_m3 * w3 + x0) * INV_SCALE
        tl.store(ob + t * so_s + offs_c, y.to(OUT.dtype.element_ty), mask=c_ok)
        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x0

    if WRITE_STATE:
        if s_end == S:
            nsb = NEW_S + b * sns_b + offs_c * sns_c
            t0 = S - 4
            if t0 >= 0:
                v0 = tl.load(xb + t0 * sx_s + offs_c, mask=c_ok, other=0.0).to(tl.float32)
            elif HAS_PREV:
                v0 = tl.load(psb + (4 + t0), mask=c_ok, other=0.0).to(tl.float32)
            else:
                v0 = tl.zeros([BLOCK_C], dtype=tl.float32)
            tl.store(nsb + 0, v0.to(NEW_S.dtype.element_ty), mask=c_ok)
            tl.store(nsb + 1, x_m3.to(NEW_S.dtype.element_ty), mask=c_ok)
            tl.store(nsb + 2, x_m2.to(NEW_S.dtype.element_ty), mask=c_ok)
            tl.store(nsb + 3, x_m1.to(NEW_S.dtype.element_ty), mask=c_ok)


# ============================================================================================================
# 7. Fused Triton RMSNorm (with direct output dtype), UnweightedRMSNorm, L2Clip variants
# ============================================================================================================
@triton.jit
def _rmsnorm_kernel(X, W, OUT, C, sx, so, EPS, HAS_W: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    ok = offs < C
    x = tl.load(X + row * sx + offs, mask=ok, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / C
    y = x * tl.rsqrt(var + EPS)
    if HAS_W:
        w = tl.load(W + offs, mask=ok, other=0.0).to(tl.float32)
        y = y * w
    tl.store(OUT + row * so + offs, y.to(OUT.dtype.element_ty), mask=ok)


def _run_rmsnorm(mod: M.Inkling2LoopRMSNorm, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    orig_shape = x.shape
    C = orig_shape[-1]
    xf = x.reshape(-1, C)
    if xf.stride(-1) != 1:
        xf = xf.contiguous()
    out = torch.empty(xf.shape, dtype=out_dtype, device=xf.device)
    bc = triton.next_power_of_2(C)
    _rmsnorm_kernel[(xf.shape[0],)](
        xf, mod.weight, out, C, xf.stride(0), out.stride(0),
        mod.variance_epsilon, HAS_W=True, BLOCK_C=bc, num_warps=4 if bc <= 2048 else 8,
    )
    return out.view(orig_shape)


def _run_sconv_fused(mod: M.Inkling2LoopShortConvolution, x: torch.Tensor, cache, cache_offset: int,
                     residual: torch.Tensor | None, out_dtype: torch.dtype) -> torch.Tensor:
    cache_layer_idx = mod.layer_idx + cache_offset
    conv_state = cache.get_conv_state(cache_layer_idx, state_idx=mod.conv_idx)
    B, _, C = x.shape
    out = torch.empty(B, 1, C, dtype=out_dtype, device=x.device)
    w = mod.conv1d.weight.squeeze(1)
    has_res = residual is not None
    res_t = residual if has_res else x
    _short_conv_update_kernel[(triton.cdiv(C, 256), B)](
        x, conv_state, w, res_t, out,
        B, C,
        x.stride(0), conv_state.stride(0), conv_state.stride(1),
        w.stride(0), res_t.stride(0), out.stride(0),
        INV_SQRT5, HAS_RES=has_res, CAST_IN_BF16=(x.dtype == torch.bfloat16),
        BLOCK_C=256, num_warps=4,
    )
    return out


@triton.jit
def _l2clip_kernel(
    X, SCALE, POS, OUT,
    NH, D, sx_r, ss_h, so_r,
    THRESH, ALPHA, INV_NFLOOR,
    HAS_SCALE: tl.constexpr, HAS_LOG: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    h = row % NH
    offs = tl.arange(0, BLOCK_D)
    ok = offs < D
    x = tl.load(X + row * sx_r + offs, mask=ok, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(SCALE + h * ss_h + offs, mask=ok, other=1.0).to(tl.float32)
        x = x * sc
    nrm = tl.sqrt(tl.sum(x * x, axis=0))
    fac = tl.minimum(THRESH / (nrm + 1e-6), 1.0)
    y = x * fac
    if HAS_LOG:
        y = y.to(OUT.dtype.element_ty).to(tl.float32)
        p = tl.load(POS + (row // NH)).to(tl.float32)
        tau = 1.0 + ALPHA * tl.log(tl.maximum((p + 1.0) * INV_NFLOOR, 1.0))
        y = y * tau
    tl.store(OUT + row * so_r + offs, y.to(OUT.dtype.element_ty), mask=ok)


# ============================================================================================================
# 8. Fused Triton BlockAttentionResidual (1 or 3 queries) & MessageAttentionResidual (4 queries)
# ============================================================================================================
@triton.jit
def _multi_q_attn_res_kernel(
    BLOCKS, PARTIAL, Q, OUT,
    N_BLK, C,
    sb_row, sb_k, sp_row, sq_m, so_row, so_m,
    INV_SQRT_C, EPS,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    m_idx = tl.program_id(1)
    offs_c = tl.arange(0, BLOCK_C)
    ok_c = offs_c < C
    qv = tl.load(Q + m_idx * sq_m + offs_c, mask=ok_c, other=0.0).to(tl.float32)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for k in range(0, N_BLK + 1):
        if k < N_BLK:
            v = tl.load(BLOCKS + row * sb_row + k * sb_k + offs_c, mask=ok_c, other=0.0).to(tl.float32)
        else:
            v = tl.load(PARTIAL + row * sp_row + offs_c, mask=ok_c, other=0.0).to(tl.float32)
        vn = v * tl.rsqrt(tl.sum(v * v, axis=0) / C + EPS)
        logit = tl.sum(qv * vn, axis=0) * INV_SQRT_C
        m_new = tl.maximum(m_i, logit)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(logit - m_new)
        l_i = l_i * alpha + p
        acc = acc * alpha + p * vn
        m_i = m_new

    out = acc / l_i
    tl.store(OUT + row * so_row + m_idx * so_m + offs_c, out, mask=ok_c)


@triton.jit
def _block_ar_rmsnorm_kernel(
    BLOCKS, PARTIAL, Q, W0, W1, W2, OUT,
    N_BLK, C: tl.constexpr,
    sb_row, sb_k, sp_row, sq_m, so_row, so_m,
    INV_SQRT_C, AR_EPS, RMS_EPS,
    THREE_W: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Fused BlockAttentionResidual (1q or 3q) + RMSNorm -> bf16 in 1 kernel!"""
    row = tl.program_id(0)
    m_idx = tl.program_id(1)
    offs_c = tl.arange(0, BLOCK_C)
    ok_c = offs_c < C
    qv = tl.load(Q + m_idx * sq_m + offs_c, mask=ok_c, other=0.0).to(tl.float32)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for k in range(0, N_BLK + 1):
        if k < N_BLK:
            v = tl.load(BLOCKS + row * sb_row + k * sb_k + offs_c, mask=ok_c, other=0.0).to(tl.float32)
        else:
            v = tl.load(PARTIAL + row * sp_row + offs_c, mask=ok_c, other=0.0).to(tl.float32)
        vn = v * tl.rsqrt(tl.sum(v * v, axis=0) / C + AR_EPS)
        logit = tl.sum(qv * vn, axis=0) * INV_SQRT_C
        m_new = tl.maximum(m_i, logit)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(logit - m_new)
        l_i = l_i * alpha + p
        acc = acc * alpha + p * vn
        m_i = m_new

    out = tl.where(ok_c, acc / l_i, 0.0)
    var = tl.sum(out * out, axis=0) / C
    if THREE_W:
        if m_idx == 0:
            w = tl.load(W0 + offs_c, mask=ok_c, other=0.0).to(tl.float32)
        elif m_idx == 1:
            w = tl.load(W1 + offs_c, mask=ok_c, other=0.0).to(tl.float32)
        else:
            w = tl.load(W2 + offs_c, mask=ok_c, other=0.0).to(tl.float32)
    else:
        w = tl.load(W0 + offs_c, mask=ok_c, other=0.0).to(tl.float32)
    y = out * tl.rsqrt(var + RMS_EPS) * w
    tl.store(OUT + row * so_row + m_idx * so_m + offs_c, y.to(OUT.dtype.element_ty), mask=ok_c)


def _run_block_ar_rmsnorm_1q(ar_mod: M.Inkling2LoopBlockAttentionResidual, rms_mod: M.Inkling2LoopRMSNorm,
                             block_states: torch.Tensor, partial_block_states: torch.Tensor,
                             out_dtype: torch.dtype) -> torch.Tensor:
    B, S, C = partial_block_states.shape
    n_blk = block_states.shape[-2]
    rows = B * S
    blk = block_states.reshape(rows, n_blk, C)
    part = partial_block_states.reshape(rows, C)
    if blk.stride(-1) != 1:
        blk = blk.contiguous()
    if part.stride(-1) != 1:
        part = part.contiguous()
    q = ar_mod.query.view(1, C)
    out = torch.empty(rows, 1, C, dtype=out_dtype, device=part.device)
    if (C <= 2304 and (C & 3) == 0 and out_dtype == torch.bfloat16
            and blk.dtype in (torch.bfloat16, torch.float32)
            and part.dtype in (torch.bfloat16, torch.float32)
            and q.dtype == torch.float32 and rms_mod.weight.dtype == torch.bfloat16):
        _cuda_ext().attn_res_par(
            blk, part, q, rms_mod.weight, rms_mod.weight, rms_mod.weight, out,
            True, False, float(ar_mod.norm.eps), float(rms_mod.variance_epsilon),
        )
        return out.view(B, S, C)
    bc = triton.next_power_of_2(C)
    _block_ar_rmsnorm_kernel[(rows, 1)](
        blk, part, q, rms_mod.weight, rms_mod.weight, rms_mod.weight, out,
        n_blk, C,
        blk.stride(0), blk.stride(1) if n_blk > 0 else 0,
        part.stride(0), q.stride(0), out.stride(0), out.stride(1),
        C ** -0.5, ar_mod.norm.eps, rms_mod.variance_epsilon,
        THREE_W=False, BLOCK_C=bc, num_warps=8,
    )
    return out.view(B, S, C)


def _run_block_ar_rmsnorm_3q(ar_mod: M.Inkling2LoopBlockAttentionResidual,
                             rms_q: M.Inkling2LoopRMSNorm, rms_k: M.Inkling2LoopRMSNorm, rms_v: M.Inkling2LoopRMSNorm,
                             block_states: torch.Tensor, partial_block_states: torch.Tensor,
                             out_dtype: torch.dtype):
    B, S, C = partial_block_states.shape
    n_blk = block_states.shape[-2]
    rows = B * S
    blk = block_states.reshape(rows, n_blk, C)
    part = partial_block_states.reshape(rows, C)
    if blk.stride(-1) != 1:
        blk = blk.contiguous()
    if part.stride(-1) != 1:
        part = part.contiguous()
    q = ar_mod.query.view(3, C)
    out = torch.empty(rows, 3, C, dtype=out_dtype, device=part.device)
    if (C <= 2304 and (C & 3) == 0 and out_dtype == torch.bfloat16
            and blk.dtype in (torch.bfloat16, torch.float32)
            and part.dtype in (torch.bfloat16, torch.float32)
            and q.dtype == torch.float32 and rms_q.weight.dtype == torch.bfloat16):
        _cuda_ext().attn_res_par(
            blk, part, q, rms_q.weight, rms_k.weight, rms_v.weight, out,
            True, True, float(ar_mod.norm.eps), float(rms_q.variance_epsilon),
        )
        return out.view(B, S, 3, C).unbind(-2)
    bc = triton.next_power_of_2(C)
    _block_ar_rmsnorm_kernel[(rows, 3)](
        blk, part, q, rms_q.weight, rms_k.weight, rms_v.weight, out,
        n_blk, C,
        blk.stride(0), blk.stride(1) if n_blk > 0 else 0,
        part.stride(0), q.stride(0), out.stride(0), out.stride(1),
        C ** -0.5, ar_mod.norm.eps, rms_q.variance_epsilon,
        THREE_W=True, BLOCK_C=bc, num_warps=8,
    )
    return out.view(B, S, 3, C).unbind(-2)


# ============================================================================================================
# 9. Split-K (n_split=16) Ring-Buffer Sliding-Window Decode Attention (~0.22 ms across 40 layers!)
# ============================================================================================================
@triton.jit
def _swa_ring_write_and_split_kernel(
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
def _swa_merge_kernel(OP, ML, SNK, O, ssb, ssh, sob, soh, HQ: tl.constexpr, N_SPLIT: tl.constexpr, D: tl.constexpr):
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


# ============================================================================================================
# 10. Lazy-Table FlashDecode & Fused SSARow.code_keys
# ============================================================================================================
@triton.jit
def _fa_decode_tb_split_kernel(
    Q, K, V, TB, LEN, ROWS, OP, ML,
    sqb, sqh, skb, skh, skn, svb, svh, svn, stb, sth,
    n_split, qk_scale,
    HQ: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, R: tl.constexpr,
    BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    hk = tl.program_id(0)
    sp = tl.program_id(1)
    ri = tl.program_id(2)
    b = tl.load(ROWS + ri)
    L = tl.load(LEN).to(tl.int32)
    per = tl.cdiv(tl.cdiv(L, n_split), BLOCK_N) * BLOCK_N
    start = sp * per
    end = tl.minimum(start + per, L)
    offs_g = tl.arange(0, GP)
    g_ok = offs_g < G
    offs_d = tl.arange(0, D)
    heads = hk * G + offs_g
    q = tl.load(Q + b * sqb + heads[:, None] * sqh + offs_d[None, :], mask=g_ok[:, None], other=0.0)
    band = L - R
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    kbase = K + b * skb + hk * skh
    vbase = V + b * svb + hk * svh
    for st in range(start, end, BLOCK_N):
        offs_n = st + tl.arange(0, BLOCK_N)
        n_ok = offs_n < end
        k = tl.load(kbase + offs_n[None, :] * skn + offs_d[:, None], mask=n_ok[None, :], other=0.0)
        s = tl.dot(q, k) * qk_scale
        if st + BLOCK_N > band:
            dist = (L - 1) - offs_n
            pm = g_ok[:, None] & n_ok[None, :] & (dist[None, :] >= 0) & (dist[None, :] < R)
            tb = tl.load(TB + b * stb + heads[:, None] * sth + dist[None, :], mask=pm, other=0.0)
            s = s + tb.to(tl.float32) * 1.4426950408889634
        s = tl.where(n_ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vbase + offs_n[:, None] * svn + offs_d[None, :], mask=n_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    base = (ri * HQ + heads) * n_split + sp
    tl.store(OP + base[:, None] * D + offs_d[None, :], acc, mask=g_ok[:, None])
    tl.store(ML + base * 2, m_i, mask=g_ok)
    tl.store(ML + base * 2 + 1, l_i, mask=g_ok)


@triton.jit
def _code_keys_single_kernel(
    KEYS, C, CODES, POS,
    sk_h, sk_n, sc_h, sc_s, sc_c, sco_h, sco_n,
    NCc: tl.constexpr, DS: tl.constexpr,
):
    hk = tl.program_id(0)
    s = tl.program_id(1)
    pos = tl.load(POS).to(tl.int64)
    offs_d = tl.arange(0, DS)
    offs_c = tl.arange(0, NCc)
    kv = tl.load(KEYS + hk * sk_h + pos * sk_n + s * DS + offs_d).to(tl.float32)
    cen = tl.load(C + hk * sc_h + s * sc_s + offs_c[:, None] * sc_c + offs_d[None, :]).to(tl.float32)
    diff = kv[None, :] - cen
    dist = tl.sum(diff * diff, axis=1)
    best = tl.argmin(dist, axis=0).to(tl.uint8)
    tl.store(CODES + hk * sco_h + pos * sco_n + s, best)


# ============================================================================================================
# Patching / Install Layer
# ============================================================================================================
_ORIG: Dict[str, Any] = {}
_INSTALLED = False
FAST_STATE: Dict[str, Any] = {
    "enabled": False,
    "decode_ring": False,
    "active_cache": None,
    "swa_op": None,
    "swa_ml": None,
    "nvfp4_scratch": None,
}
SWA_N_SPLIT = 16


def _prep_fused_attn_weights(model: torch.nn.Module) -> None:
    """Pack [q, gate, rel, sink, k, v] into one contiguous buffer and rebind originals as slices (+0 VRAM!)."""
    for m in model.modules():
        if isinstance(m, M.Inkling2LoopSlidingAttention):
            if hasattr(m, "_w_all"):
                continue
            wq = m.q_proj.linear.weight.data
            wg = m.o_proj.gate_proj.weight.data
            wr = m.relative_position_bias.linear.weight.data
            ws = m.sink_proj.weight.data
            wk = m.k_proj.linear.weight.data
            wv = m.v_proj.linear.weight.data
            dims = (wq.shape[0], wg.shape[0], wr.shape[0], ws.shape[0], wk.shape[0], wv.shape[0])
            buf = torch.cat([wq, wg, wr, ws, wk, wv], dim=0).contiguous()
            off = 0
            for mod, d in zip(
                (m.q_proj.linear, m.o_proj.gate_proj, m.relative_position_bias.linear,
                 m.sink_proj, m.k_proj.linear, m.v_proj.linear),
                dims,
            ):
                mod.weight = nn.Parameter(buf[off:off + d], requires_grad=False)
                off += d
            m._w_all = buf
            m._qgrs_dim = sum(dims[:4])
            m._splits_all = dims
            m._splits_qgrs = dims[:4]
        elif isinstance(m, M.Inkling2LoopFullAttention):
            if hasattr(m, "_w_qgrs"):
                continue
            wq = m.q_proj.linear.weight.data
            wg = m.o_proj.gate_proj.weight.data
            wr = m.relative_position_bias.linear.weight.data
            ws = m.sink_proj.weight.data
            dims = (wq.shape[0], wg.shape[0], wr.shape[0], ws.shape[0])
            buf = torch.cat([wq, wg, wr, ws], dim=0).contiguous()
            off = 0
            for mod, d in zip((m.q_proj.linear, m.o_proj.gate_proj, m.relative_position_bias.linear, m.sink_proj), dims):
                mod.weight = nn.Parameter(buf[off:off + d], requires_grad=False)
                off += d
            m._w_qgrs = buf
            m._splits_qgrs = dims

            wk = m.k_proj.linear.weight.data
            wkd = m.k_proj.sconv.weight_proj.weight.data
            bk = torch.cat([wk, wkd], dim=0).contiguous()
            m.k_proj.linear.weight = nn.Parameter(bk[:wk.shape[0]], requires_grad=False)
            m.k_proj.sconv.weight_proj.weight = nn.Parameter(bk[wk.shape[0]:], requires_grad=False)
            m._w_k_dyn = bk
            m._k_dim = wk.shape[0]

            wv = m.v_proj.linear.weight.data
            wvd = m.v_proj.sconv.weight_proj.weight.data
            bv = torch.cat([wv, wvd], dim=0).contiguous()
            m.v_proj.linear.weight = nn.Parameter(bv[:wv.shape[0]], requires_grad=False)
            m.v_proj.sconv.weight_proj.weight = nn.Parameter(bv[wv.shape[0]:], requires_grad=False)
            m._w_v_dyn = bv
            m._v_dim = wv.shape[0]
        elif isinstance(m, (M.Inkling2LoopSlidingLoopDecoderLayer, M.Inkling2LoopFullLoopDecoderLayer)):
            if hasattr(m, "_mg3_wd"):
                continue
            mgs = (m.q_message_gate, m.k_message_gate, m.v_message_gate)
            m._mg3_wd = torch.stack([g.down_proj.weight.data for g in mgs], dim=0).contiguous()
            m._mg3_wf = torch.stack([g.forget_gate_proj.weight.data for g in mgs], dim=0).contiguous()
            m._mg3_wm = torch.stack([g.message_gate_proj.weight.data for g in mgs], dim=0).contiguous()
            if isinstance(m, M.Inkling2LoopSlidingLoopDecoderLayer):
                wn = m.input_layernorm.weight.data
                m._mg3_wn = torch.stack([wn, wn, wn], dim=0).contiguous()
                m._mg3_rms_eps = float(m.input_layernorm.variance_epsilon)
            else:
                m._mg3_wn = torch.stack(
                    [m.q_input_layernorm.weight.data, m.k_input_layernorm.weight.data, m.v_input_layernorm.weight.data],
                    dim=0,
                ).contiguous()
                m._mg3_rms_eps = float(m.q_input_layernorm.variance_epsilon)
            m._mg3_eps = float(m.q_message_gate.norm.eps)
    torch.cuda.empty_cache()


def _run_block_ar_3q_packed(
    ar_mod: M.Inkling2LoopBlockAttentionResidual,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
) -> torch.Tensor:
    """Returns [B, 3, C] fp32 directly (no unbind/stack!) for 3-way MessageGate+RMSNorm."""
    B, S, C = partial_block_states.shape
    n_blk = block_states.shape[-2]
    rows = B * S
    blk = block_states.reshape(rows, n_blk, C)
    part = partial_block_states.reshape(rows, C)
    if blk.stride(-1) != 1:
        blk = blk.contiguous()
    if part.stride(-1) != 1:
        part = part.contiguous()
    q = ar_mod.query.view(-1, C)
    nq = q.shape[0]
    out = torch.empty(rows, nq, C, dtype=torch.float32, device=part.device)
    if (C <= 2304 and (C & 3) == 0
            and blk.dtype in (torch.bfloat16, torch.float32)
            and part.dtype in (torch.bfloat16, torch.float32)
            and q.dtype == torch.float32):
        _cuda_ext().attn_res_par(
            blk, part, q, q, q, q, out,
            False, False, float(ar_mod.norm.eps), 1e-6,
        )
        return out.view(B, nq, C)
    bc = triton.next_power_of_2(C)
    _multi_q_attn_res_kernel[(rows, nq)](
        blk, part, q, out,
        n_blk, C,
        blk.stride(0), blk.stride(1) if n_blk > 0 else 0,
        part.stride(0), q.stride(0), out.stride(0), out.stride(1),
        C ** -0.5, ar_mod.norm.eps,
        BLOCK_C=bc, num_warps=8,
    )
    return out.view(B, nq, C)


def _run_msg_gate_3way_rmsnorm(layer, h: torch.Tensor, m3: torch.Tensor):
    """Batched 3-way MessageGate + RMSNorm -> (qh, kh, vh) each [B, 1, C] bf16 in 3 CUDA launches!"""
    B, _, C = m3.shape
    R = layer._mg3_wd.shape[1]
    h_in = h if h.is_contiguous() else h.contiguous()
    m_in = m3 if m3.is_contiguous() else m3.contiguous()
    lat = torch.empty(B, 3, R, dtype=torch.float32, device=h.device)
    tmp = torch.empty(B, 3, C, dtype=torch.float32, device=h.device)
    out = torch.empty(B, 3, C, dtype=torch.bfloat16, device=h.device)
    _cuda_ext().msg_gate_3way_rmsnorm(
        h_in, m_in, layer._mg3_wd, layer._mg3_wf, layer._mg3_wm, layer._mg3_wn,
        lat, tmp, out, layer._mg3_eps, layer._mg3_rms_eps,
    )
    return out[:, 0:1, :], out[:, 1:2, :], out[:, 2:3, :]


def _run_rel_bias_fused(rel_mod: M.Inkling2LoopRelativePositionBias, rel_lin: torch.Tensor,
                        pos_ids: torch.Tensor) -> torch.Tensor:
    """Fuses rel_mod.norm + (rel_states @ rel_mod.proj) -> [B, HQ, 1, R_EXT] in 1 Triton launch."""
    B = rel_lin.shape[0]
    NH = rel_mod.num_heads
    R_EXT = rel_mod.rel_extent
    D = rel_mod.proj.shape[0]  # 16
    x = rel_lin.view(B, NH, D)
    out = torch.empty(B, NH, 1, R_EXT, dtype=rel_lin.dtype, device=rel_lin.device)
    has_log = isinstance(rel_mod.norm, M.Inkling2LoopLogScaledL2Clip)
    if has_log:
        thresh = float(rel_mod.norm.l2_clip.threshold)
        alpha = float(rel_mod.norm.log_scale.log_scaling_alpha)
        inv_nf = 1.0 / float(rel_mod.norm.log_scale.log_scaling_n_floor)
        pos_flat = pos_ids.expand(B, 1).reshape(B).contiguous()
    else:
        thresh = float(rel_mod.norm.threshold)
        alpha = 0.0
        inv_nf = 1.0
        pos_flat = pos_ids.view(-1)
    BLOCK_R = 256
    _rel_l2clip_proj_kernel[(B * NH, triton.cdiv(R_EXT, BLOCK_R))](
        x, rel_mod.norm.scale, pos_flat, rel_mod.proj, out,
        NH, R_EXT, x.stride(0), x.stride(1), rel_mod.norm.scale.stride(0),
        rel_mod.proj.stride(0), out.stride(0), out.stride(1),
        thresh, alpha, inv_nf,
        HAS_LOG=has_log, D=D, BLOCK_R=BLOCK_R, num_warps=4,
    )
    return out


def _run_qkv_post_prep_cuda(
    attn_mod, q_lin: torch.Tensor, k_lin: torch.Tensor, v_lin: torch.Tensor, rel_lin: torch.Tensor,
    pos_ids: torch.Tensor, k_cs: torch.Tensor, v_cs: torch.Tensor,
    wk: torch.Tensor, wv: torch.Tensor, dwk, dwv, is_dyn: bool, inv_scale: float,
    k_cache=None, v_cache=None, cache_pos=None,
):
    """Super-fused 1-launch CUDA kernel: q_proj.norm + kv_sconv_l2clip (+ optional direct KV cache write) + rel_l2clip_proj!"""
    B = q_lin.shape[0]
    NH = attn_mod.num_heads
    HKV = attn_mod.num_key_value_heads
    R_EXT = attn_mod.relative_position_bias.rel_extent
    q_in = q_lin.reshape(B, NH * 128)
    k_in = k_lin.reshape(B, HKV * 128)
    v_in = v_lin.reshape(B, HKV * 128)
    r_in = rel_lin.reshape(B, NH * 16)
    if q_in.stride(-1) != 1:
        q_in = q_in.contiguous()
    if k_in.stride(-1) != 1:
        k_in = k_in.contiguous()
    if v_in.stride(-1) != 1:
        v_in = v_in.contiguous()
    if r_in.stride(-1) != 1:
        r_in = r_in.contiguous()

    qn = attn_mod.q_proj.norm
    if isinstance(qn, M.Inkling2LoopLogScaledL2Clip):
        q_has_scale, q_has_log = True, True
        q_scale = qn.scale
        q_thresh = float(qn.l2_clip.threshold)
        q_alpha = float(qn.log_scale.log_scaling_alpha)
        q_inv_nf = 1.0 / float(qn.log_scale.log_scaling_n_floor)
    elif isinstance(qn, M.Inkling2LoopScaledL2Clip):
        q_has_scale, q_has_log = True, False
        q_scale = qn.scale
        q_thresh, q_alpha, q_inv_nf = float(qn.threshold), 0.0, 1.0
    else:
        q_has_scale, q_has_log = False, False
        q_scale = q_in
        q_thresh, q_alpha, q_inv_nf = float(qn.threshold), 0.0, 1.0

    rel_mod = attn_mod.relative_position_bias
    rel_has_log = isinstance(rel_mod.norm, M.Inkling2LoopLogScaledL2Clip)
    if rel_has_log:
        rel_thresh = float(rel_mod.norm.l2_clip.threshold)
        rel_alpha = float(rel_mod.norm.log_scale.log_scaling_alpha)
        rel_inv_nf = 1.0 / float(rel_mod.norm.log_scale.log_scaling_n_floor)
    else:
        rel_thresh, rel_alpha, rel_inv_nf = float(rel_mod.norm.threshold), 0.0, 1.0

    pos_flat = pos_ids.expand(B, 1).reshape(B).contiguous()
    q_out = torch.empty(B, NH, 1, 128, dtype=q_in.dtype, device=q_in.device)
    use_cp = cache_pos is not None
    if use_cp:
        k_out = k_cache
        v_out = v_cache
        cp_t = cache_pos
    else:
        k_out = torch.empty(B, HKV, 1, 128, dtype=k_in.dtype, device=k_in.device)
        v_out = torch.empty(B, HKV, 1, 128, dtype=v_in.dtype, device=v_in.device)
        cp_t = pos_flat
    tb_out = torch.empty(B, NH, 1, R_EXT, dtype=r_in.dtype, device=r_in.device)
    _cuda_ext().qkv_post_prep(
        q_in, q_scale, k_in, v_in, r_in, rel_mod.norm.scale, rel_mod.proj, pos_flat,
        cp_t, use_cp,
        k_cs, v_cs, wk, wv, dwk if is_dyn else q_in, dwv if is_dyn else q_in,
        q_out, k_out, v_out, tb_out,
        NH, HKV, R_EXT,
        q_thresh, q_alpha, q_inv_nf,
        rel_thresh, rel_alpha, rel_inv_nf,
        inv_scale, float(attn_mod.k_proj.norm.threshold), float(attn_mod.v_proj.norm.eps),
        q_has_scale, q_has_log, rel_has_log, is_dyn,
    )
    return q_out, k_out, v_out, tb_out


def _run_gated_o_proj(o_proj: M.Inkling2LoopGatedOutputProjection, attn_output: torch.Tensor,
                      gate_lin: torch.Tensor, fused_post_conv=None, cache=None, cache_offset: int = 0) -> torch.Tensor:
    B = gate_lin.shape[0]
    K = gate_lin.shape[-1]
    a = attn_output.reshape(B, K)
    g = gate_lin.reshape(B, K)
    if a.stride(-1) != 1:
        a = a.contiguous()
    if g.stride(-1) != 1:
        g = g.contiguous()
    w = o_proj.linear.weight
    if (B <= 4 and a.is_cuda and a.dtype == torch.bfloat16 and g.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16 and (w.shape[0] & 7) == 0 and (K & 7) == 0):
        if fused_post_conv is not None and cache is not None:
            post_conv, res = fused_post_conv
            cache_layer_idx = post_conv.layer_idx + cache_offset
            layer = cache.layers[cache_layer_idx]
            if (post_conv.conv_kernel_size == 4 and not layer.record_past
                    and layer.has_previous_state[post_conv.conv_idx]):
                conv_state = cache.get_conv_state(cache_layer_idx, state_idx=post_conv.conv_idx)
                w_conv = post_conv.conv1d.weight.squeeze(1)
                if conv_state.dtype == torch.float32 and w_conv.dtype == torch.float32:
                    out = torch.empty(B, w.shape[0], dtype=torch.float32, device=a.device)
                    if res is None:
                        res_mode, res_t = 0, a
                    else:
                        res_t = res.reshape(B, w.shape[0])
                        if res_t.stride(-1) != 1:
                            res_t = res_t.contiguous()
                        res_mode = 1 if res_t.dtype == torch.bfloat16 else 2
                    _cuda_ext().gated_o_proj_sconv(
                        a, g, w, conv_state, w_conv, res_t, out, res_mode, INV_SQRT5,
                    )
                    return out.unsqueeze(1)
            # Fallback if conv state not yet initialized
            out = torch.empty(B, w.shape[0], dtype=torch.bfloat16, device=a.device)
            _cuda_ext().gated_o_proj(a, g, w, out)
            return _run_sconv_fused(post_conv, out.unsqueeze(1), cache, cache_offset, res, torch.float32)
        out = torch.empty(B, w.shape[0], dtype=torch.bfloat16, device=a.device)
        _cuda_ext().gated_o_proj(a, g, w, out)
        return out.unsqueeze(1)
    a3 = a.unsqueeze(1)
    g3 = g.unsqueeze(1)
    gated = torch.empty_like(a3)
    N = gated.numel()
    _sigmoid_mul_kernel[(triton.cdiv(N, 256),)](a3, g3, gated, N, BLOCK=256, num_warps=4)
    h = F.linear(gated, w)
    if fused_post_conv is not None:
        post_conv, res = fused_post_conv
        return _run_sconv_fused(post_conv, h, cache, cache_offset, res, torch.float32)
    return h


def install_fast(model: torch.nn.Module) -> None:
    """Install all fused Hopper SM90 CUDA + Triton decode optimizations on Inkling 2 Mini."""
    global _INSTALLED
    import inkling_fa as FA
    import inkling_rows as RW
    import inkling_ssa as SS
    from transformers import cache_utils as CU
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    _prep_fused_attn_weights(model)
    install_nvfp4_experts(model)

    if not _INSTALLED:
        # 1. Register H100-tuned fused MoE experts implementation + NVFP4-safe wrappers for grouped_mm/batched_mm
        _ORIG["moe_grouped"] = ALL_EXPERTS_FUNCTIONS["grouped_mm"]
        _ORIG["moe_batched"] = ALL_EXPERTS_FUNCTIONS["batched_mm"]
        ALL_EXPERTS_FUNCTIONS.register("inkling_fused", fused_moe_experts_forward)

        def _nvfp4_aware_grouped(self, hidden_states, top_k_index, top_k_weights):
            if getattr(self, "_nvfp4", False):
                return fused_moe_experts_forward(self, hidden_states, top_k_index, top_k_weights)
            return _ORIG["moe_grouped"](self, hidden_states, top_k_index, top_k_weights)

        def _nvfp4_aware_batched(self, hidden_states, top_k_index, top_k_weights):
            if getattr(self, "_nvfp4", False):
                return fused_moe_experts_forward(self, hidden_states, top_k_index, top_k_weights)
            return _ORIG["moe_batched"](self, hidden_states, top_k_index, top_k_weights)

        ALL_EXPERTS_FUNCTIONS.register("grouped_mm", _nvfp4_aware_grouped)
        ALL_EXPERTS_FUNCTIONS.register("batched_mm", _nvfp4_aware_batched)

        # 2. Patch Inkling2LoopTopKRouter (Hopper CUDA direct-bf16 fp32 GEMV + fused sigmoid/bias/top8/norm)
        _ORIG["router_fwd"] = M.Inkling2LoopTopKRouter.forward

        def fast_router_fwd(self, hidden_states: torch.Tensor):
            if (FAST_STATE["enabled"] and hidden_states.is_cuda and self.num_experts == 128
                    and self.top_k == 8 and isinstance(self.score_fn, torch.nn.Sigmoid)):
                x2 = hidden_states.reshape(-1, self.hidden_dim)
                nt = x2.shape[0]
                if nt <= 8 and x2.dtype == torch.bfloat16 and self.weight.dtype == torch.float32:
                    if not x2.is_contiguous():
                        x2 = x2.contiguous()
                    logits = torch.empty(nt, 128, dtype=torch.float32, device=x2.device)
                    out_w = torch.empty(nt, 8, dtype=torch.float32, device=x2.device)
                    out_i = torch.empty(nt, 8, dtype=torch.int64, device=x2.device)
                    has_bias = self.e_score_correction_bias is not None
                    _cuda_ext().router_top8_fused(
                        x2, self.weight, self.e_score_correction_bias if has_bias else logits,
                        logits, _get_router_done(x2.device, nt), out_w, out_i, has_bias, float(self.routed_scaling_factor),
                    )
                    return logits, out_w, out_i
                flat = x2.float()
                logits = F.linear(flat, self.weight)
                out_w = torch.empty(nt, 8, dtype=torch.float32, device=logits.device)
                out_i = torch.empty(nt, 8, dtype=torch.int64, device=logits.device)
                _router_sigmoid_top8_kernel[(nt,)](
                    logits, self.e_score_correction_bias, out_w, out_i,
                    float(self.routed_scaling_factor), N_EXP=128, num_warps=4,
                )
                return logits, out_w, out_i
            return _ORIG["router_fwd"](self, hidden_states)

        M.Inkling2LoopTopKRouter.forward = fast_router_fwd

        # 3. Patch Inkling2LoopMessageGate (decode rows<=16 only; prefill uses cuBLAS TensorCores!)
        _ORIG["msg_gate_fwd"] = M.Inkling2LoopMessageGate.forward

        def fast_msg_gate_fwd(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
            if FAST_STATE["enabled"] and hidden_states.is_cuda and hidden_states.shape[-1] <= 4096:
                orig_shape = hidden_states.shape
                C = orig_shape[-1]
                rows = hidden_states.numel() // C
                if rows > 16:
                    return _ORIG["msg_gate_fwd"](self, hidden_states, message)
                h = hidden_states.reshape(rows, C)
                m = message.reshape(rows, C)
                if h.stride(-1) != 1:
                    h = h.contiguous()
                if m.stride(-1) != 1:
                    m = m.contiguous()
                r_dim = self.down_proj.out_features
                lat = torch.empty(rows, r_dim, dtype=torch.float32, device=h.device)
                out = torch.empty(rows, C, dtype=torch.float32, device=h.device)
                bc = triton.next_power_of_2(C)
                _msg_gate_down_kernel[(r_dim, rows)](
                    h, m, self.down_proj.weight, lat,
                    C, r_dim,
                    h.stride(0), m.stride(0), self.down_proj.weight.stride(0), lat.stride(0),
                    self.norm.eps, BLOCK_C=bc, num_warps=4,
                )
                _msg_gate_up_mix_kernel[(triton.cdiv(C, 32), rows)](
                    h, m, lat, self.forget_gate_proj.weight, self.message_gate_proj.weight, out,
                    C, r_dim,
                    h.stride(0), m.stride(0), lat.stride(0),
                    self.forget_gate_proj.weight.stride(0), self.message_gate_proj.weight.stride(0), out.stride(0),
                    BLOCK_C=32, num_warps=4,
                )
                return out.view(orig_shape)
            return _ORIG["msg_gate_fwd"](self, hidden_states, message)

        M.Inkling2LoopMessageGate.forward = fast_msg_gate_fwd

        # 4. Patch all 4 DecoderLayer forwards in decode_ring mode (fuses BlockAR+RMSNorm & MsgGate+RMSNorm!)
        _ORIG["dec_s"] = M.Inkling2LoopSlidingDecoderLayer.forward
        _ORIG["dec_sl"] = M.Inkling2LoopSlidingLoopDecoderLayer.forward
        _ORIG["dec_f"] = M.Inkling2LoopFullDecoderLayer.forward
        _ORIG["dec_fl"] = M.Inkling2LoopFullLoopDecoderLayer.forward

        def fast_dec_s(self, hidden_states, block_states, attention_mask=None, relative_distance=None,
                       conv_mask=None, cache=None, **kwargs):
            block_states_next = kwargs.pop("_block_states_next", None)
            if FAST_STATE["decode_ring"] and hidden_states.shape[1] == 1 and conv_mask is None:
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if self.attention_input is not None:
                    h = _run_block_ar_rmsnorm_1q(self.attention_input, self.input_layernorm, block_states, hidden_states, dtype)
                else:
                    h = _run_rmsnorm(self.input_layernorm, hidden_states, dtype)
                residual, _ = self.self_attn(
                    hidden_states=h, attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=None, cache=cache,
                    _fused_post_conv=(self.post_attention_convolution, None if self.is_block_boundary else block_residual),
                    **kwargs,
                )
                if self.is_block_boundary:
                    block_states = block_states_next if block_states_next is not None else torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                h = _run_block_ar_rmsnorm_1q(self.mlp_input, self.post_attention_layernorm, block_states, residual, dtype)
                return _run_mlp_sconv_add_fused(self.mlp, self.post_mlp_convolution, h, residual, cache, 0, dtype)
            return _ORIG["dec_s"](self, hidden_states, block_states, attention_mask=attention_mask,
                                  relative_distance=relative_distance, conv_mask=conv_mask, cache=cache, **kwargs)

        M.Inkling2LoopSlidingDecoderLayer.forward = fast_dec_s

        def fast_dec_sl(self, hidden_states, block_states, messages=None, attention_mask=None,
                        relative_distance=None, conv_mask=None, cache=None, cache_offset=0, **kwargs):
            block_states_next = kwargs.pop("_block_states_next", None)
            if FAST_STATE["decode_ring"] and hidden_states.shape[1] == 1 and conv_mask is None:
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if messages is None:
                    qkv_h = _run_block_ar_rmsnorm_1q(self.attention_input, self.input_layernorm, block_states, hidden_states, dtype)
                    qh = kh = vh = qkv_h  # SAME object -> hits 6-in-1 _w_all GEMV!
                else:
                    h = self.attention_input(block_states, hidden_states)[0]
                    if dtype == torch.bfloat16 and hasattr(self, "_mg3_wd") and hidden_states.shape[0] <= 8:
                        m3 = messages[:, 0, :3, :]
                        mm = messages[:, :, 3, :]
                        qh, kh, vh = _run_msg_gate_3way_rmsnorm(self, h, m3)
                    else:
                        qm, km, vm, mm = messages.unbind(-2)
                        qh = _run_msg_gate_rmsnorm(self.q_message_gate, self.input_layernorm, h, qm, dtype)
                        kh = _run_msg_gate_rmsnorm(self.k_message_gate, self.input_layernorm, h, km, dtype)
                        vh = _run_msg_gate_rmsnorm(self.v_message_gate, self.input_layernorm, h, vm, dtype)
                residual, _ = self.self_attn(
                    hidden_states=qh, key_hidden_states=kh, value_hidden_states=vh,
                    attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=None, cache=cache, cache_offset=cache_offset,
                    _fused_post_conv=(self.post_attention_convolution, None if self.is_block_boundary else block_residual),
                    **kwargs,
                )
                if self.is_block_boundary:
                    block_states = block_states_next if block_states_next is not None else torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                if messages is None:
                    h = _run_block_ar_rmsnorm_1q(self.mlp_input, self.post_attention_layernorm, block_states, residual, dtype)
                else:
                    h = self.mlp_input(block_states, residual)[0]
                    h = _run_msg_gate_rmsnorm(self.mlp_message_gate, self.post_attention_layernorm, h, mm, dtype)
                return _run_mlp_sconv_add_fused(self.mlp, self.post_mlp_convolution, h, residual, cache, cache_offset, dtype)
            return _ORIG["dec_sl"](self, hidden_states, block_states, messages=messages, attention_mask=attention_mask,
                                   relative_distance=relative_distance, conv_mask=conv_mask, cache=cache,
                                   cache_offset=cache_offset, **kwargs)

        M.Inkling2LoopSlidingLoopDecoderLayer.forward = fast_dec_sl

        def fast_dec_f(self, hidden_states, block_states, attention_mask=None, relative_distance=None,
                       conv_mask=None, cache=None, **kwargs):
            block_states_next = kwargs.pop("_block_states_next", None)
            if FAST_STATE["decode_ring"] and hidden_states.shape[1] == 1 and conv_mask is None:
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if self.attention_input is None:
                    qh = _run_rmsnorm(self.q_input_layernorm, hidden_states, dtype)
                    kh = _run_rmsnorm(self.k_input_layernorm, hidden_states, dtype)
                    vh = _run_rmsnorm(self.v_input_layernorm, hidden_states, dtype)
                else:
                    qh, kh, vh = _run_block_ar_rmsnorm_3q(
                        self.attention_input, self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                        block_states, hidden_states, dtype,
                    )
                residual, _ = self.self_attn(
                    hidden_states=qh, key_hidden_states=kh, value_hidden_states=vh,
                    attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=None, cache=cache,
                    _fused_post_conv=(self.post_attention_convolution, None if self.is_block_boundary else block_residual),
                    **kwargs,
                )
                if self.is_block_boundary:
                    block_states = block_states_next if block_states_next is not None else torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                h = _run_block_ar_rmsnorm_1q(self.mlp_input, self.post_attention_layernorm, block_states, residual, dtype)
                return _run_mlp_sconv_add_fused(self.mlp, self.post_mlp_convolution, h, residual, cache, 0, dtype)
            return _ORIG["dec_f"](self, hidden_states, block_states, attention_mask=attention_mask,
                                  relative_distance=relative_distance, conv_mask=conv_mask, cache=cache, **kwargs)

        M.Inkling2LoopFullDecoderLayer.forward = fast_dec_f

        def fast_dec_fl(self, hidden_states, block_states, messages=None, attention_mask=None,
                        relative_distance=None, conv_mask=None, cache=None, cache_offset=0, **kwargs):
            block_states_next = kwargs.pop("_block_states_next", None)
            if FAST_STATE["decode_ring"] and hidden_states.shape[1] == 1 and conv_mask is None:
                dtype = hidden_states.dtype
                block_residual = hidden_states
                if messages is None:
                    qh, kh, vh = _run_block_ar_rmsnorm_3q(
                        self.attention_input, self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                        block_states, hidden_states, dtype,
                    )
                else:
                    if dtype == torch.bfloat16 and hasattr(self, "_mg3_wd") and hidden_states.shape[0] <= 8:
                        h3 = _run_block_ar_3q_packed(self.attention_input, block_states, hidden_states)
                        m3 = messages[:, 0, :3, :]
                        mm = messages[:, :, 3, :]
                        qh, kh, vh = _run_msg_gate_3way_rmsnorm(self, h3, m3)
                    else:
                        qh, kh, vh = self.attention_input(block_states, hidden_states)
                        qm, km, vm, mm = messages.unbind(-2)
                        qh = _run_msg_gate_rmsnorm(self.q_message_gate, self.q_input_layernorm, qh, qm, dtype)
                        kh = _run_msg_gate_rmsnorm(self.k_message_gate, self.k_input_layernorm, kh, km, dtype)
                        vh = _run_msg_gate_rmsnorm(self.v_message_gate, self.v_input_layernorm, vh, vm, dtype)
                residual, _ = self.self_attn(
                    hidden_states=qh, key_hidden_states=kh, value_hidden_states=vh,
                    attention_mask=attention_mask, relative_distance=relative_distance,
                    conv_mask=None, cache=cache, cache_offset=cache_offset,
                    _fused_post_conv=(self.post_attention_convolution, None if self.is_block_boundary else block_residual),
                    **kwargs,
                )
                if self.is_block_boundary:
                    block_states = block_states_next if block_states_next is not None else torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                if messages is None:
                    h = _run_block_ar_rmsnorm_1q(self.mlp_input, self.post_attention_layernorm, block_states, residual, dtype)
                else:
                    h = self.mlp_input(block_states, residual)[0]
                    h = _run_msg_gate_rmsnorm(self.mlp_message_gate, self.post_attention_layernorm, h, mm, dtype)
                return _run_mlp_sconv_add_fused(self.mlp, self.post_mlp_convolution, h, residual, cache, cache_offset, dtype)
            return _ORIG["dec_fl"](self, hidden_states, block_states, messages=messages, attention_mask=attention_mask,
                                   relative_distance=relative_distance, conv_mask=conv_mask, cache=cache,
                                   cache_offset=cache_offset, **kwargs)

        M.Inkling2LoopFullLoopDecoderLayer.forward = fast_dec_fl

        # 5. Patch SlidingAttention & FullAttention decode forward (fused K+V sconv+L2Clip in 1 launch!)
        _ORIG["swa_attn_fwd"] = M.Inkling2LoopSlidingAttention.forward
        _ORIG["full_attn_fwd"] = M.Inkling2LoopFullAttention.forward

        def fast_swa_attn_fwd(self, hidden_states, attention_mask, relative_distance, conv_mask=None,
                              cache=None, key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs):
            fused_post_conv = kwargs.pop("_fused_post_conv", None)
            if (FAST_STATE["decode_ring"] and hidden_states.shape[1] == 1 and hasattr(self, "_w_all")
                    and conv_mask is None):
                cache_layer_idx = self.layer_idx + cache_offset
                B = hidden_states.shape[0]
                pos_ids = kwargs["position_ids"]
                if key_hidden_states is None or key_hidden_states is hidden_states:
                    proj = _fast_linear_m1(hidden_states, self._w_all)
                    q_lin, gate_lin, rel_lin, sink_lin, k_lin, v_lin = proj.split(self._splits_all, dim=-1)
                else:
                    proj, k_lin, v_lin = _fast_linear_3in_m1(
                        hidden_states, self._w_all[:self._qgrs_dim],
                        key_hidden_states, self.k_proj.linear.weight,
                        value_hidden_states, self.v_proj.linear.weight,
                    )
                    q_lin, gate_lin, rel_lin, sink_lin = proj.split(self._splits_qgrs, dim=-1)

                k_cs = cache.get_conv_state(cache_layer_idx, state_idx=self.k_proj.sconv.conv_idx)
                v_cs = cache.get_conv_state(cache_layer_idx, state_idx=self.v_proj.sconv.conv_idx)
                wk = self.k_proj.sconv.conv1d.weight.squeeze(1)
                wv = self.v_proj.sconv.conv1d.weight.squeeze(1)
                if (self.head_dim == 128 and q_lin.dtype == torch.bfloat16
                        and k_cs.dtype == torch.float32 and v_cs.dtype == torch.float32
                        and wk.dtype == torch.float32 and wv.dtype == torch.float32):
                    query_states, key_states, value_states, table = _run_qkv_post_prep_cuda(
                        self, q_lin, k_lin, v_lin, rel_lin, pos_ids,
                        k_cs, v_cs, wk, wv, None, None, False, INV_SQRT5,
                    )
                else:
                    query_states = self.q_proj.norm(q_lin.view(B, 1, self.num_heads, self.head_dim), pos_ids).transpose(1, 2)
                    key_states = torch.empty(B, self.num_key_value_heads, 1, self.head_dim, dtype=k_lin.dtype, device=k_lin.device)
                    value_states = torch.empty(B, self.num_key_value_heads, 1, self.head_dim, dtype=v_lin.dtype, device=v_lin.device)
                    _kv_sconv_l2clip_kernel[(self.num_key_value_heads, 2, B)](
                        k_lin, v_lin, k_cs, v_cs, wk, wv, key_states, value_states,
                        B, self.num_key_value_heads,
                        k_lin.stride(0), v_lin.stride(0),
                        k_cs.stride(0), k_cs.stride(1), v_cs.stride(0), v_cs.stride(1),
                        wk.stride(0), wv.stride(0),
                        key_states.stride(0), key_states.stride(1), value_states.stride(0), value_states.stride(1),
                        INV_SQRT5, float(self.k_proj.norm.threshold), float(self.v_proj.norm.eps),
                        D=self.head_dim, num_warps=4,
                    )
                    table = _run_rel_bias_fused(self.relative_position_bias, rel_lin, pos_ids)
                if cache is not None:
                    key_states, value_states = cache.update(key_states, value_states, cache_layer_idx, kwargs=kwargs)

                position_bias = FA.LazyBias(table, relative_distance)
                sinks = sink_lin.view(B, self.num_heads, 1, 1)
                attn_output, attn_weights = fast_attention_fn(
                    self, query_states, key_states, value_states, attention_mask,
                    dropout=0.0, scaling=self.scaling, sliding_window=self.sliding_window,
                    position_bias=position_bias, sinks=sinks, **kwargs,
                )
                return _run_gated_o_proj(self.o_proj, attn_output, gate_lin, fused_post_conv, cache, cache_offset), attn_weights
            out, w = _ORIG["swa_attn_fwd"](
                self, hidden_states, attention_mask, relative_distance, conv_mask=conv_mask,
                cache=cache, key_hidden_states=key_hidden_states, value_hidden_states=value_hidden_states,
                cache_offset=cache_offset, **kwargs,
            )
            if fused_post_conv is not None:
                post_conv, res = fused_post_conv
                out = _run_sconv_fused(post_conv, out, cache, cache_offset, res, torch.float32)
            return out, w

        M.Inkling2LoopSlidingAttention.forward = fast_swa_attn_fwd

        def fast_full_attn_fwd(self, hidden_states, key_hidden_states, value_hidden_states,
                               attention_mask, relative_distance, conv_mask=None,
                               cache=None, cache_offset=0, **kwargs):
            fused_post_conv = kwargs.pop("_fused_post_conv", None)
            if (FAST_STATE["decode_ring"] and hidden_states.shape[1] == 1 and hasattr(self, "_w_qgrs")
                    and conv_mask is None):
                cache_layer_idx = self.layer_idx + cache_offset
                B = hidden_states.shape[0]
                pos_ids = kwargs["position_ids"]
                proj, k_both, v_both = _fast_linear_3in_m1(
                    hidden_states, self._w_qgrs,
                    key_hidden_states, self._w_k_dyn,
                    value_hidden_states, self._w_v_dyn,
                )
                q_lin, gate_lin, rel_lin, sink_lin = proj.split(self._splits_qgrs, dim=-1)
                k_lin, k_dw = k_both[..., :self._k_dim], k_both[..., self._k_dim:]
                v_lin, v_dw = v_both[..., :self._v_dim], v_both[..., self._v_dim:]

                k_cs = cache.get_conv_state(cache_layer_idx, state_idx=self.k_proj.sconv.conv_idx)
                v_cs = cache.get_conv_state(cache_layer_idx, state_idx=self.v_proj.sconv.conv_idx)
                swk = self.k_proj.sconv.static_weight
                swv = self.v_proj.sconv.static_weight
                dwk = k_dw.view(B, self.num_key_value_heads, 4)
                dwv = v_dw.view(B, self.num_key_value_heads, 4)
                layer = cache.layers[cache_layer_idx] if cache is not None else None
                direct_kv = (
                    layer is not None and layer.is_initialized
                    and isinstance(layer, CU.StaticLayer)
                    and not isinstance(layer, CU.StaticSlidingWindowLayer)
                    and layer.keys.dtype == q_lin.dtype
                )
                if (self.head_dim == 128 and q_lin.dtype == torch.bfloat16
                        and k_cs.dtype == torch.float32 and v_cs.dtype == torch.float32
                        and swk.dtype in (torch.float32, torch.bfloat16)
                        and swv.dtype in (torch.float32, torch.bfloat16)):
                    if direct_kv:
                        query_states, key_states, value_states, table = _run_qkv_post_prep_cuda(
                            self, q_lin, k_lin, v_lin, rel_lin, pos_ids,
                            k_cs, v_cs, swk, swv, dwk, dwv, True, INV_SQRT9,
                            k_cache=layer.keys, v_cache=layer.values, cache_pos=layer.cumulative_length,
                        )
                        layer.cumulative_length.add_(1)
                    else:
                        query_states, key_states, value_states, table = _run_qkv_post_prep_cuda(
                            self, q_lin, k_lin, v_lin, rel_lin, pos_ids,
                            k_cs, v_cs, swk, swv, dwk, dwv, True, INV_SQRT9,
                        )
                        if cache is not None:
                            key_states, value_states = cache.update(key_states, value_states, cache_layer_idx, kwargs=kwargs)
                else:
                    query_states = self.q_proj.norm(q_lin.view(B, 1, self.num_heads, self.head_dim), pos_ids).transpose(1, 2)
                    key_states = torch.empty(B, self.num_key_value_heads, 1, self.head_dim, dtype=k_lin.dtype, device=k_lin.device)
                    value_states = torch.empty(B, self.num_key_value_heads, 1, self.head_dim, dtype=v_lin.dtype, device=v_lin.device)
                    _kv_dyn_sconv_l2clip_kernel[(self.num_key_value_heads, 2, B)](
                        k_lin, v_lin, k_cs, v_cs, swk, swv, dwk, dwv, key_states, value_states,
                        B, self.num_key_value_heads,
                        k_lin.stride(0), v_lin.stride(0),
                        k_cs.stride(0), k_cs.stride(1), v_cs.stride(0), v_cs.stride(1),
                        swk.stride(0), swv.stride(0),
                        dwk.stride(0), dwk.stride(1), dwv.stride(0), dwv.stride(1),
                        key_states.stride(0), key_states.stride(1), value_states.stride(0), value_states.stride(1),
                        INV_SQRT9, float(self.k_proj.norm.threshold), float(self.v_proj.norm.eps),
                        D=self.head_dim, num_warps=4,
                    )
                    table = _run_rel_bias_fused(self.relative_position_bias, rel_lin, pos_ids)
                    if cache is not None:
                        key_states, value_states = cache.update(key_states, value_states, cache_layer_idx, kwargs=kwargs)

                position_bias = FA.LazyBias(table, relative_distance)
                sinks = sink_lin.view(B, self.num_heads, 1, 1)
                attn_output, attn_weights = fast_attention_fn(
                    self, query_states, key_states, value_states, attention_mask,
                    dropout=0.0, scaling=self.scaling, sliding_window=self.sliding_window,
                    position_bias=position_bias, sinks=sinks, **kwargs,
                )
                return _run_gated_o_proj(self.o_proj, attn_output, gate_lin, fused_post_conv, cache, cache_offset), attn_weights
            out, w = _ORIG["full_attn_fwd"](
                self, hidden_states, key_hidden_states, value_hidden_states,
                attention_mask, relative_distance, conv_mask=conv_mask,
                cache=cache, cache_offset=cache_offset, **kwargs,
            )
            if fused_post_conv is not None:
                post_conv, res = fused_post_conv
                out = _run_sconv_fused(post_conv, out, cache, cache_offset, res, torch.float32)
            return out, w

        M.Inkling2LoopFullAttention.forward = fast_full_attn_fwd

        # Also re-wrap per-instance `module.forward` (which `inkling_sah.install_visit_tracking` bound earlier!)
        for mod in model.modules():
            if isinstance(mod, M.Inkling2LoopSlidingAttention) and not getattr(mod, "_fast_wrapped", False):
                orig_inst_fwd = mod.forward

                def _inst_swa_fwd(*args, _orig=orig_inst_fwd, _mod=mod, cache_offset=0, **kwargs):
                    _mod._sah_visit_idx = _mod.layer_idx + cache_offset
                    if FAST_STATE["decode_ring"]:
                        return fast_swa_attn_fwd(_mod, *args, cache_offset=cache_offset, **kwargs)
                    return _orig(*args, cache_offset=cache_offset, **kwargs)

                mod.forward = _inst_swa_fwd
                mod._fast_wrapped = True
            elif isinstance(mod, M.Inkling2LoopFullAttention) and not getattr(mod, "_fast_wrapped", False):
                orig_inst_fwd = mod.forward

                def _inst_full_fwd(*args, _orig=orig_inst_fwd, _mod=mod, cache_offset=0, **kwargs):
                    _mod._sah_visit_idx = _mod.layer_idx + cache_offset
                    if FAST_STATE["decode_ring"]:
                        return fast_full_attn_fwd(_mod, *args, cache_offset=cache_offset, **kwargs)
                    return _orig(*args, cache_offset=cache_offset, **kwargs)

                mod.forward = _inst_full_fwd
                mod._fast_wrapped = True

        # 6. Patch Inkling2LoopShortConvolution & DynamicShortConvolution (decode S=1 AND fused prefill S>1!)
        _ORIG["sconv_fwd"] = M.Inkling2LoopShortConvolution.forward

        def fast_sconv_fwd(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
            if (FAST_STATE["enabled"] and hidden_states.is_cuda and conv_mask is None
                    and cache is not None and self.conv_kernel_size == 4 and kwargs.get("seq_idx") is None):
                cache_layer_idx = self.layer_idx + cache_offset
                layer = cache.layers[cache_layer_idx]
                if not layer.record_past:
                    B, S, C = hidden_states.shape
                    if S == 1 and layer.has_previous_state[self.conv_idx]:
                        return _run_sconv_fused(self, hidden_states, cache, cache_offset, None, hidden_states.dtype)
                    # Prefill (S > 1) or first-token init (S == 1 without previous state)
                    if not layer.is_conv_states_initialized[self.conv_idx]:
                        layer.lazy_initialization(
                            conv_states=torch.empty(B, C, 1, dtype=torch.float32, device=hidden_states.device),
                            state_idx=self.conv_idx, conv_kernel_size=4,
                        )
                    conv_state = layer.conv_states[self.conv_idx]
                    has_prev = bool(layer.has_previous_state[self.conv_idx])
                    prev_s = conv_state.clone() if has_prev else conv_state
                    x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
                    out = torch.empty_like(x)
                    w = self.conv1d.weight.squeeze(1)
                    BLOCK_S, BLOCK_C = 32, 128
                    _short_conv_prefill_kernel[(triton.cdiv(C, BLOCK_C), triton.cdiv(S, BLOCK_S), B)](
                        x, prev_s, conv_state, w, out,
                        S, C,
                        x.stride(0), x.stride(1),
                        prev_s.stride(0), prev_s.stride(1),
                        conv_state.stride(0), conv_state.stride(1),
                        w.stride(0), out.stride(0), out.stride(1),
                        INV_SQRT5,
                        HAS_PREV=has_prev, WRITE_STATE=True,
                        BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
                    )
                    layer.has_previous_state[self.conv_idx] = True
                    return out
            return _ORIG["sconv_fwd"](self, hidden_states, dynamic_input, cache, conv_mask, cache_offset, **kwargs)

        M.Inkling2LoopShortConvolution.forward = fast_sconv_fwd

        _ORIG["dsconv_fwd"] = M.Inkling2LoopDynamicShortConvolution.forward

        def fast_dsconv_fwd(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
            if (FAST_STATE["enabled"] and hidden_states.is_cuda and conv_mask is None
                    and cache is not None and self.conv_kernel_size == 4 and kwargs.get("seq_idx") is None):
                cache_layer_idx = self.layer_idx + cache_offset
                layer = cache.layers[cache_layer_idx]
                if not layer.record_past:
                    B, S, C = hidden_states.shape
                    dw = self.weight_proj(dynamic_input)
                    if S == 1 and layer.has_previous_state[self.conv_idx]:
                        return _run_dyn_sconv_with_dw(self, hidden_states, dw, cache, cache_offset)
                    if not layer.is_conv_states_initialized[self.conv_idx]:
                        layer.lazy_initialization(
                            conv_states=torch.empty(B, C, 1, dtype=torch.float32, device=hidden_states.device),
                            state_idx=self.conv_idx, conv_kernel_size=4,
                        )
                    conv_state = layer.conv_states[self.conv_idx]
                    has_prev = bool(layer.has_previous_state[self.conv_idx])
                    prev_s = conv_state.clone() if has_prev else conv_state
                    x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
                    dw_v = dw.view(B, S, self.num_heads, 4)
                    out = torch.empty_like(x)
                    sw = self.static_weight
                    head_dim = C // self.num_heads
                    BLOCK_S, BLOCK_C = 32, 128
                    _dyn_short_conv_prefill_kernel[(triton.cdiv(C, BLOCK_C), triton.cdiv(S, BLOCK_S), B)](
                        x, prev_s, conv_state, sw, dw_v, out,
                        S, C, head_dim,
                        x.stride(0), x.stride(1),
                        prev_s.stride(0), prev_s.stride(1),
                        conv_state.stride(0), conv_state.stride(1),
                        sw.stride(0), dw_v.stride(0), dw_v.stride(1), dw_v.stride(2),
                        out.stride(0), out.stride(1),
                        INV_SQRT9,
                        HAS_PREV=has_prev, WRITE_STATE=True,
                        BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
                    )
                    layer.has_previous_state[self.conv_idx] = True
                    return out
            return _ORIG["dsconv_fwd"](self, hidden_states, dynamic_input, cache, conv_mask, cache_offset, **kwargs)

        M.Inkling2LoopDynamicShortConvolution.forward = fast_dsconv_fwd

        # 7. Patch RMSNorm & UnweightedRMSNorm
        _ORIG["rmsnorm_fwd"] = M.Inkling2LoopRMSNorm.forward

        def fast_rmsnorm_fwd(self, hidden_states):
            if FAST_STATE["enabled"] and hidden_states.is_cuda and hidden_states.shape[-1] <= 4096:
                return _run_rmsnorm(self, hidden_states, hidden_states.dtype)
            return _ORIG["rmsnorm_fwd"](self, hidden_states)

        M.Inkling2LoopRMSNorm.forward = fast_rmsnorm_fwd

        _ORIG["urmsnorm_fwd"] = M.Inkling2LoopUnweightedRMSNorm.forward

        def fast_urmsnorm_fwd(self, hidden_states):
            if FAST_STATE["enabled"] and hidden_states.is_cuda and hidden_states.shape[-1] <= 4096:
                orig_shape = hidden_states.shape
                C = orig_shape[-1]
                x = hidden_states.reshape(-1, C)
                if x.stride(-1) != 1:
                    x = x.contiguous()
                out = torch.empty_like(x)
                bc = triton.next_power_of_2(C)
                _rmsnorm_kernel[(x.shape[0],)](
                    x, x, out, C, x.stride(0), out.stride(0),
                    self.eps, HAS_W=False, BLOCK_C=bc, num_warps=4 if bc <= 2048 else 8,
                )
                return out.view(orig_shape)
            return _ORIG["urmsnorm_fwd"](self, hidden_states)

        M.Inkling2LoopUnweightedRMSNorm.forward = fast_urmsnorm_fwd

        # 8. Patch L2Clip / ScaledL2Clip / LogScaledL2Clip
        _ORIG["l2clip_fwd"] = M.Inkling2LoopL2Clip.forward

        def fast_l2clip_fwd(self, hidden_states):
            if FAST_STATE["enabled"] and hidden_states.is_cuda and hidden_states.shape[-1] <= 256:
                orig_shape = hidden_states.shape
                D = orig_shape[-1]
                x = hidden_states.reshape(-1, D)
                if x.stride(-1) != 1:
                    x = x.contiguous()
                out = torch.empty_like(x)
                bd = triton.next_power_of_2(D)
                _l2clip_kernel[(x.shape[0],)](
                    x, x, x, out, 1, D, x.stride(0), 0, out.stride(0),
                    float(self.threshold), 0.0, 1.0,
                    HAS_SCALE=False, HAS_LOG=False, BLOCK_D=bd, num_warps=2 if bd <= 128 else 4,
                )
                return out.view(orig_shape)
            return _ORIG["l2clip_fwd"](self, hidden_states)

        M.Inkling2LoopL2Clip.forward = fast_l2clip_fwd

        _ORIG["sl2clip_fwd"] = M.Inkling2LoopScaledL2Clip.forward

        def fast_sl2clip_fwd(self, hidden_states, position_ids=None):
            if FAST_STATE["enabled"] and hidden_states.is_cuda and hidden_states.shape[-1] <= 256:
                orig_shape = hidden_states.shape
                NH, D = orig_shape[-2], orig_shape[-1]
                x = hidden_states.reshape(-1, D)
                if x.stride(-1) != 1:
                    x = x.contiguous()
                out = torch.empty_like(x)
                bd = triton.next_power_of_2(D)
                _l2clip_kernel[(x.shape[0],)](
                    x, self.scale, x, out, NH, D, x.stride(0), self.scale.stride(0), out.stride(0),
                    float(self.threshold), 0.0, 1.0,
                    HAS_SCALE=True, HAS_LOG=False, BLOCK_D=bd, num_warps=2 if bd <= 128 else 4,
                )
                return out.view(orig_shape)
            return _ORIG["sl2clip_fwd"](self, hidden_states, position_ids)

        M.Inkling2LoopScaledL2Clip.forward = fast_sl2clip_fwd

        _ORIG["lsl2clip_fwd"] = M.Inkling2LoopLogScaledL2Clip.forward

        def fast_lsl2clip_fwd(self, hidden_states, position_ids):
            if FAST_STATE["enabled"] and hidden_states.is_cuda and hidden_states.shape[-1] <= 256:
                orig_shape = hidden_states.shape
                NH, D = orig_shape[-2], orig_shape[-1]
                x = hidden_states.reshape(-1, D)
                if x.stride(-1) != 1:
                    x = x.contiguous()
                pos_flat = position_ids.expand(orig_shape[:-2]).reshape(-1).contiguous()
                out = torch.empty_like(x)
                bd = triton.next_power_of_2(D)
                _l2clip_kernel[(x.shape[0],)](
                    x, self.scale, pos_flat, out, NH, D, x.stride(0), self.scale.stride(0), out.stride(0),
                    float(self.l2_clip.threshold), float(self.log_scale.log_scaling_alpha),
                    1.0 / float(self.log_scale.log_scaling_n_floor),
                    HAS_SCALE=True, HAS_LOG=True, BLOCK_D=bd, num_warps=2 if bd <= 128 else 4,
                )
                return out.view(orig_shape)
            return _ORIG["lsl2clip_fwd"](self, hidden_states, position_ids)

        M.Inkling2LoopLogScaledL2Clip.forward = fast_lsl2clip_fwd

        # 9. Patch BlockAttentionResidual & MessageAttentionResidual
        _ORIG["block_ar_fwd"] = M.Inkling2LoopBlockAttentionResidual.forward

        def fast_block_ar_fwd(self, block_states, partial_block_states):
            if FAST_STATE["enabled"] and partial_block_states.is_cuda and partial_block_states.shape[-1] <= 4096:
                B, S, C = partial_block_states.shape
                n_blk = block_states.shape[-2]
                rows = B * S
                blk = block_states.reshape(rows, n_blk, C)
                part = partial_block_states.reshape(rows, C)
                if blk.stride(-1) != 1:
                    blk = blk.contiguous()
                if part.stride(-1) != 1:
                    part = part.contiguous()
                q = self.query.view(-1, C)
                nq = q.shape[0]
                out = torch.empty(rows, nq, C, dtype=torch.float32, device=part.device)
                if (C <= 2304 and (C & 3) == 0
                        and blk.dtype in (torch.bfloat16, torch.float32)
                        and part.dtype in (torch.bfloat16, torch.float32)
                        and q.dtype == torch.float32):
                    _cuda_ext().attn_res_par(blk, part, q, q, q, q, out, False, False, float(self.norm.eps), 1e-6)
                    return out.view(B, S, nq, C).unbind(-2)
                bc = triton.next_power_of_2(C)
                _multi_q_attn_res_kernel[(rows, nq)](
                    blk, part, q, out,
                    n_blk, C,
                    blk.stride(0), blk.stride(1) if n_blk > 0 else 0,
                    part.stride(0), q.stride(0), out.stride(0), out.stride(1),
                    C ** -0.5, self.norm.eps,
                    BLOCK_C=bc, num_warps=8,
                )
                return out.view(B, S, nq, C).unbind(-2)
            return _ORIG["block_ar_fwd"](self, block_states, partial_block_states)

        M.Inkling2LoopBlockAttentionResidual.forward = fast_block_ar_fwd

        _ORIG["msg_ar_fwd"] = M.Inkling2LoopMessageAttentionResidual.forward

        def fast_msg_ar_fwd(self, block_states, partial_block_states, loop_layer_idx):
            if FAST_STATE["enabled"] and partial_block_states.is_cuda and partial_block_states.shape[-1] <= 4096:
                B, S, C = partial_block_states.shape
                n_blk = block_states.shape[-2]
                rows = B * S
                blk = block_states.reshape(rows, n_blk, C)
                part = partial_block_states.reshape(rows, C)
                if blk.stride(-1) != 1:
                    blk = blk.contiguous()
                if part.stride(-1) != 1:
                    part = part.contiguous()
                q = self.query[loop_layer_idx]
                out = torch.empty(rows, 4, C, dtype=torch.float32, device=part.device)
                if (C <= 2304 and (C & 3) == 0
                        and blk.dtype in (torch.bfloat16, torch.float32)
                        and part.dtype in (torch.bfloat16, torch.float32)
                        and q.dtype == torch.float32):
                    _cuda_ext().attn_res_par(blk, part, q, q, q, q, out, False, False, float(self.norm.eps), 1e-6)
                    return out.view(B, S, 4, C)
                bc = triton.next_power_of_2(C)
                _multi_q_attn_res_kernel[(rows, 4)](
                    blk, part, q, out,
                    n_blk, C,
                    blk.stride(0), blk.stride(1) if n_blk > 0 else 0,
                    part.stride(0), q.stride(0), out.stride(0), out.stride(1),
                    C ** -0.5, self.norm.eps,
                    BLOCK_C=bc, num_warps=8,
                )
                return out.view(B, S, 4, C)
            return _ORIG["msg_ar_fwd"](self, block_states, partial_block_states, loop_layer_idx)

        M.Inkling2LoopMessageAttentionResidual.forward = fast_msg_ar_fwd

        # 10. Patch SSARow.code_keys
        _ORIG["code_keys"] = SS.SSARow.code_keys

        def fast_code_keys(self, keys_row: torch.Tensor, pos: torch.Tensor) -> None:
            if FAST_STATE["enabled"] and pos.numel() == 1 and keys_row.is_cuda:
                c = self.ctx
                if keys_row.dtype == torch.bfloat16 and c.C.dtype == torch.float32 and c.dsub == 64 and SS.NC == 64:
                    _cuda_ext().ssa_code_keys_single(keys_row, c.C, self.codes, pos)
                    return
                _code_keys_single_kernel[(c.Hkv, 2)](
                    keys_row, c.C, self.codes, pos,
                    keys_row.stride(0), keys_row.stride(1),
                    c.C.stride(0), c.C.stride(1), c.C.stride(2),
                    self.codes.stride(0), self.codes.stride(1),
                    NCc=SS.NC, DS=c.dsub, num_warps=4,
                )
                return
            return _ORIG["code_keys"](self, keys_row, pos)

        SS.SSARow.code_keys = fast_code_keys

        # 11. Patch FlashDecode to accept LazyBias `table` directly
        _ORIG["fd_call"] = FA.FlashDecode.__call__

        def fast_fd_call(self, q, k, v, pb, length, sinks, out, scale: float, is_table: bool = False):
            if not is_table:
                return _ORIG["fd_call"](self, q, k, v, pb, length, sinks, out, scale)
            HKV = k.shape[1]
            G = self.HQ // HKV
            _fa_decode_tb_split_kernel[(HKV, self.n_split, self.n_rows)](
                q, k, v, pb, length, self.rows, self.op, self.ml,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2), pb.stride(0), pb.stride(1),
                self.n_split, float(scale) * LOG2E,
                HQ=self.HQ, G=G, GP=16, R=1024, BLOCK_N=64, D=self.D, num_warps=4, num_stages=2,
            )
            FA._fa_decode_merge_kernel[(self.n_rows * self.HQ,)](
                self.op, self.ml, sinks, self.rows, out, sinks.stride(0), sinks.stride(1),
                out.stride(0), out.stride(1), self.n_split,
                HQ=self.HQ, SPLIT_P=triton.next_power_of_2(self.n_split), D=self.D,
            )
            return out

        FA.FlashDecode.__call__ = fast_fd_call

        # 12. Patch StaticSlidingWindowLayer.update for O(1) ring buffer
        _ORIG["sw_update"] = CU.StaticSlidingWindowLayer.update

        def fast_sw_update(self, key_states, value_states, *args, **kwargs):
            if (FAST_STATE["decode_ring"] and self.is_initialized and key_states.shape[-2] == 1
                    and self.cumulative_length_int >= self.max_cache_len):
                if not hasattr(self, "_ring_l0"):
                    self._ring_l0 = int(self.cumulative_length_int)
                self._ring_k_new = key_states
                self._ring_v_new = value_states
                return self.keys, self.values
            if hasattr(self, "_ring_l0"):
                raise RuntimeError("Ring sliding cache must be linearized before non-decode prefill")
            return _ORIG["sw_update"](self, key_states, value_states, *args, **kwargs)

        CU.StaticSlidingWindowLayer.update = fast_sw_update

        # 13. Patch inkling_fa.attention_fn + _lazy_relative_distance + Rows.decode_hook
        _ORIG["fa_attn_fn"] = FA.attention_fn
        _ORIG["fa_lazy_rd"] = M.get_relative_distance
        _ORIG["rows_decode_hook"] = RW.Rows.decode_hook

        def fast_lazy_rd(inputs_embeds, cache, is_sliding):
            if FAST_STATE["decode_ring"] and inputs_embeds.shape[1] == 1:
                return FA.RelDist(1, 0, 0, 0)
            return _ORIG["fa_lazy_rd"](inputs_embeds, cache, is_sliding)

        M.get_relative_distance = fast_lazy_rd

        def fast_attention_fn(module, query, key, value, attention_mask, scaling, dropout=0.0,
                              position_bias=None, sinks=None, sliding_window=None, **kwargs):
            if FAST_STATE["decode_ring"] and isinstance(position_bias, FA.LazyBias) and query.shape[2] == 1:
                if isinstance(module, M.Inkling2LoopFullAttention):
                    hook = FA.STATE["decode_hook"]
                    if hook is not None:
                        res = hook(module, query, key, value, position_bias, sinks, scaling)
                        if res is not None:
                            return res, None
                elif isinstance(module, M.Inkling2LoopSlidingAttention):
                    v_idx = module._sah_visit_idx
                    cache = FAST_STATE.get("active_cache")
                    layer = cache.layers[v_idx]
                    if hasattr(layer, "_ring_l0"):
                        B, HQ, _, D = query.shape
                        HKV = key.shape[1]
                        pos = kwargs["position_ids"].view(-1)[0]
                        kn = layer._ring_k_new[:, :, 0]
                        vn = layer._ring_v_new[:, :, 0]
                        tb = position_bias.table[:, :, 0]
                        sk = sinks[:, :, 0, 0]
                        q0 = query[:, :, 0]
                        need = B * HQ * SWA_N_SPLIT
                        op = FAST_STATE["swa_op"]
                        ml = FAST_STATE["swa_ml"]
                        if op is None or op.shape[0] < need:
                            op = FAST_STATE["swa_op"] = torch.empty(need, D, dtype=torch.float32, device=query.device)
                            ml = FAST_STATE["swa_ml"] = torch.empty(need, 2, dtype=torch.float32, device=query.device)
                        out = torch.empty(B, HQ, D, dtype=query.dtype, device=query.device)
                        _swa_ring_write_and_split_kernel[(HKV, SWA_N_SPLIT, B)](
                            q0, kn, vn, key, value, tb, pos, op, ml,
                            q0.stride(0), q0.stride(1),
                            kn.stride(0), kn.stride(1),
                            key.stride(0), key.stride(1), key.stride(2),
                            value.stride(0), value.stride(1), value.stride(2),
                            tb.stride(0), tb.stride(1),
                            layer._ring_l0, float(scaling) * LOG2E,
                            N_SPLIT=SWA_N_SPLIT, HQ=HQ, G=HQ // HKV, GP=16, WIN=1024, BLOCK_N=64, D=D,
                            num_warps=4, num_stages=2,
                        )
                        _swa_merge_kernel[(B * HQ,)](
                            op, ml, sk, out,
                            sk.stride(0), sk.stride(1), out.stride(0), out.stride(1),
                            HQ=HQ, N_SPLIT=SWA_N_SPLIT, D=D, num_warps=4,
                        )
                        return out.unsqueeze(1), None
            return _ORIG["fa_attn_fn"](
                module, query, key, value, attention_mask, scaling, dropout=dropout,
                position_bias=position_bias, sinks=sinks, sliding_window=sliding_window, **kwargs,
            )

        FA.attention_fn = fast_attention_fn
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS.register("inkling_fa", fast_attention_fn)
        ALL_ATTENTION_FUNCTIONS.register("inkling_fa_eager", fast_attention_fn)

        def fast_rows_decode_hook(self, module, query, key, value, position_bias, sinks, scaling):
            if not isinstance(position_bias, FA.LazyBias):
                return _ORIG["rows_decode_hook"](self, module, query, key, value, position_bias, sinks, scaling)
            v = module._sah_visit_idx
            L = self.cache.layers[v].cumulative_length
            q = query[:, :, 0]
            tb = position_bias.table[:, :, 0]
            sk = sinks[:, :, 0, 0]
            out = self.out
            if self.n_dense:
                self.fd(q, key, value, tb, L, sk, out, scaling, is_table=True)
            if self.sparse:
                pos = (L - 1).view(1).long()
                for b, _ in self.sparse:
                    self.state[(v, b)].code_keys(key[b], pos)
                    tbb = tb[b][None]
                    if self.fast:
                        self.sel[(v, b)](q[b][None], pos, key, value, b, sk[b][None], tb=tbb, out=out[b][None])
                        continue
                    def bias_of(idx, pos=pos, tab=tbb):
                        d = pos[:, None, None] - idx
                        ok = (d >= 0) & (d < 1024)
                        return tab.gather(-1, d.clamp(0, 1023)).float().masked_fill(~ok, 0.0)
                    qb = q[b][None].contiguous()
                    idx, w = self.sel[(v, b)].select(qb, pos, bias_of)
                    out[b] = self.attn_dec[b].run(qb, key, value, idx, w, sk[b][None])[0]
            return out.unsqueeze(1)

        RW.Rows.decode_hook = fast_rows_decode_hook

        # 14. Patch Inkling2LoopTextModel.forward in decode_ring mode:
        #     - Pre-allocated block_states buffer (eliminates ALL 16 CatArray copies!)
        #     - Batched message_input per loop pass (1 attn_res_par launch for all 12x4=48 queries instead of 12 launches x 2 passes!)
        #     - Fused final_input + self.norm via _run_block_ar_rmsnorm_1q!
        _ORIG["text_model_fwd"] = M.Inkling2LoopTextModel.forward

        def fast_text_model_fwd(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            cache=None,
            inputs_embeds=None,
            use_cache=None,
            **kwargs,
        ):
            _cache = cache if cache is not None else kwargs.get("past_key_values", None)
            _S = inputs_embeds.shape[1] if inputs_embeds is not None else (input_ids.shape[1] if input_ids is not None else 0)
            if (FAST_STATE["decode_ring"] and _S == 1 and attention_mask is None
                    and _cache is not None and len(_cache.layers) > self.config.num_hidden_layers
                    and not kwargs.get("output_hidden_states", False)
                    and not kwargs.get("output_attentions", False)
                    and not kwargs.get("output_router_logits", False)):
                kwargs.pop("past_key_values", None)
                if inputs_embeds is None:
                    inputs_embeds = self.embed_tokens(input_ids)
                if position_ids is None:
                    past_seen_tokens = _cache.get_seq_length()
                    position_ids = (torch.arange(1, device=inputs_embeds.device) + past_seen_tokens).unsqueeze(0)

                B, _, C = inputs_embeds.shape
                rel_dist = FA.RelDist(1, 0, 0, 0)
                loop_start = self.config.loop_layer_index_start
                loop_end = self.config.loop_layer_index_end
                num_loop_layers = loop_end - loop_start

                # Pre-allocate single contiguous block_states buffer [B, 1, max_blk, C]
                max_blk = getattr(self, "_fast_max_blk", None)
                if max_blk is None:
                    max_blk = sum(1 for l in self.layers if l.is_block_boundary) + 2
                    self._fast_max_blk = max_blk
                blk_buf = torch.empty(B, 1, max_blk, C, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
                n_blk = 0
                hidden_states = inputs_embeds

                # Pre-loop layers
                for decoder_layer in self.layers[:loop_start]:
                    bs_cur = blk_buf[:, :, :n_blk, :]
                    if decoder_layer.is_block_boundary:
                        blk_buf[:, :, n_blk, :].copy_(hidden_states)
                        bs_next = blk_buf[:, :, :n_blk + 1, :]
                    else:
                        bs_next = None
                    hidden_states = decoder_layer(
                        hidden_states, bs_cur,
                        attention_mask=None, relative_distance=rel_dist, conv_mask=None,
                        cache=_cache, position_ids=position_ids, _block_states_next=bs_next, **kwargs,
                    )
                    if decoder_layer.is_block_boundary:
                        n_blk += 1

                pre_loop_hidden_states = hidden_states
                num_pre_loop_blocks = n_blk

                # First pass over loop layers
                for decoder_layer in self.layers[loop_start:loop_end]:
                    bs_cur = blk_buf[:, :, :n_blk, :]
                    if decoder_layer.is_block_boundary:
                        blk_buf[:, :, n_blk, :].copy_(hidden_states)
                        bs_next = blk_buf[:, :, :n_blk + 1, :]
                    else:
                        bs_next = None
                    hidden_states = decoder_layer(
                        hidden_states, bs_cur,
                        attention_mask=None, relative_distance=rel_dist, conv_mask=None,
                        cache=_cache, position_ids=position_ids, _block_states_next=bs_next, **kwargs,
                    )
                    if decoder_layer.is_block_boundary:
                        n_blk += 1

                # Remaining loop passes: batch ALL num_loop_layers * 4 message_input queries into 1 launch!
                msg_mod = self.message_input
                msg_q_all = msg_mod.query.view(num_loop_layers * 4, C)
                msg_eps = float(msg_mod.norm.eps)
                for loop_idx in range(1, self.config.loop_num_passes):
                    prev_blk = blk_buf[:, :, num_pre_loop_blocks + 1 : n_blk, :].view(B, max(n_blk - num_pre_loop_blocks - 1, 0), C)
                    prev_part = hidden_states.view(B, C)
                    if prev_part.stride(-1) != 1:
                        prev_part = prev_part.contiguous()
                    all_msg_flat = torch.empty(B, num_loop_layers * 4, C, dtype=torch.float32, device=inputs_embeds.device)
                    _cuda_ext().attn_res_par(
                        prev_blk, prev_part, msg_q_all, msg_q_all, msg_q_all, msg_q_all,
                        all_msg_flat, False, False, msg_eps, 1e-6,
                    )
                    all_msg = all_msg_flat.view(B, 1, num_loop_layers, 4, C)

                    hidden_states = pre_loop_hidden_states
                    n_blk = num_pre_loop_blocks
                    cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
                    for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
                        bs_cur = blk_buf[:, :, :n_blk, :]
                        if decoder_layer.is_block_boundary:
                            blk_buf[:, :, n_blk, :].copy_(hidden_states)
                            bs_next = blk_buf[:, :, :n_blk + 1, :]
                        else:
                            bs_next = None
                        hidden_states = decoder_layer(
                            hidden_states, bs_cur, all_msg[:, :, loop_layer_idx],
                            attention_mask=None, relative_distance=rel_dist, conv_mask=None,
                            cache=_cache, cache_offset=cache_offset, position_ids=position_ids,
                            _block_states_next=bs_next, **kwargs,
                        )
                        if decoder_layer.is_block_boundary:
                            n_blk += 1

                # Post-loop layers
                for decoder_layer in self.layers[loop_end:]:
                    bs_cur = blk_buf[:, :, :n_blk, :]
                    if decoder_layer.is_block_boundary:
                        blk_buf[:, :, n_blk, :].copy_(hidden_states)
                        bs_next = blk_buf[:, :, :n_blk + 1, :]
                    else:
                        bs_next = None
                    hidden_states = decoder_layer(
                        hidden_states, bs_cur,
                        attention_mask=None, relative_distance=rel_dist, conv_mask=None,
                        cache=_cache, position_ids=position_ids, _block_states_next=bs_next, **kwargs,
                    )
                    if decoder_layer.is_block_boundary:
                        n_blk += 1

                # Fused final_input + self.norm!
                hidden_states = _run_block_ar_rmsnorm_1q(
                    self.final_input, self.norm, blk_buf[:, :, :n_blk, :], hidden_states, inputs_embeds.dtype,
                )
                return M.MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=_cache)

            return _ORIG["text_model_fwd"](
                self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs,
            )

        M.Inkling2LoopTextModel.forward = fast_text_model_fwd

        _INSTALLED = True

    # 13. Patch lm_head (supports both model.lm_head and model.llm.lm_head!) to use Hopper SM90 bf16_gemv_ldcs<1> (3.15 TB/s!)
    for _nm, _mod in model.named_modules():
        if _nm.endswith("lm_head") and isinstance(_mod, nn.Linear) and _mod.bias is None and not getattr(_mod, "_fast_lm_wrapped", False):
            orig_lm_fwd = _mod.forward

            def _fast_lm_fwd(x, _orig=orig_lm_fwd, _m=_mod):
                if FAST_STATE["enabled"] and x.is_cuda and x.dtype == torch.bfloat16 and x.numel() == _m.in_features:
                    return _fast_linear_m1(x, _m.weight)
                return _orig(x)

            _mod.forward = _fast_lm_fwd
            _mod._fast_lm_wrapped = True

    FAST_STATE["enabled"] = True


def _run_dyn_sconv_with_dw(self, hidden_states, dw_flat, cache, cache_offset):
    cache_layer_idx = self.layer_idx + cache_offset
    conv_state = cache.get_conv_state(cache_layer_idx, state_idx=self.conv_idx)
    B, _, C = hidden_states.shape
    head_dim = C // self.num_heads
    dw = dw_flat.view(B, self.num_heads, 4)
    out = torch.empty_like(hidden_states)
    sw = self.static_weight
    _dyn_short_conv_update_kernel[(triton.cdiv(C, 256), B)](
        hidden_states, conv_state, sw, dw, out,
        B, C, head_dim,
        hidden_states.stride(0), conv_state.stride(0), conv_state.stride(1),
        sw.stride(0), dw.stride(0), dw.stride(1), out.stride(0),
        INV_SQRT9, BLOCK_C=256, num_warps=4,
    )
    return out


def set_fast_decode(model: torch.nn.Module, cache: Any, enabled: bool = True) -> None:
    """Enable/disable lazy ring-buffer decode mode + fused MoE experts."""
    import inkling_fa as FA
    import inkling_static as ist

    FAST_STATE["enabled"] = True
    FAST_STATE["decode_ring"] = enabled
    FAST_STATE["active_cache"] = cache if enabled else None
    if enabled:
        if FAST_STATE.get("nvfp4_scratch") is not None:
            FAST_STATE["nvfp4_scratch"] = None
            torch.cuda.empty_cache()
        FA.set_mode(model, "prefill")
        ist.set_experts(model, "inkling_fused")
    else:
        FA.set_mode(model, "prefill")
        ist.set_experts(model, "grouped_mm")


def linearize_ring_cache(cache: Any, final_pos: int) -> None:
    """Restore ring-buffered sliding-window layers back to chronological order."""
    for layer in cache.layers:
        if hasattr(layer, "_ring_l0"):
            l0 = layer._ring_l0
            win = layer.max_cache_len
            next_slot = (final_pos - l0) % win
            if next_slot != 0:
                layer.keys.copy_(layer.keys.roll(-next_slot, dims=-2))
                layer.values.copy_(layer.values.roll(-next_slot, dims=-2))
            layer.cumulative_length_int = final_pos
            delattr(layer, "_ring_l0")
            if hasattr(layer, "_ring_k_new"):
                delattr(layer, "_ring_k_new")
                delattr(layer, "_ring_v_new")
