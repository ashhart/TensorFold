#!/usr/bin/env python3
"""Helper utilities for sequential Metal EXL3 conversion of Qwen3.5/3.8 dense models."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from safetensors import safe_open

from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tools.exl3_quant.bridge import CODEBOOK_MARKERS, Exl3MetalQuantizer, dequantize_exl3
from tools.exl3_quant.budget import LayerSpec, format_plan_summary, plan_weighted_mixed_bpw
from tools.exl3_quant.quant_helpers import compute_qep_target_weight, quantize_best

NORM_SHIFT_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def codebook_marker_tensor(codebook: str) -> Optional[Tuple[str, torch.Tensor]]:
    info = CODEBOOK_MARKERS[codebook.lower()]
    if info is None:
        return None
    suffix, u32_val = info
    return suffix, torch.tensor(struct.unpack("<i", struct.pack("<I", u32_val))[0], dtype=torch.int32)


def load_hf_tensor(bf16_dir: Path, wm: Dict[str, str], key: str) -> torch.Tensor:
    with safe_open(bf16_dir / wm[key], framework="pt") as f:
        return f.get_tensor(key)


def torch_bf16_to_mx(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.uint16).contiguous().numpy()).view(mx.bfloat16)
    return mx.array(t.float().numpy(), dtype=mx.bfloat16)


def load_layer_into_mlx(
    layer: DecoderLayer,
    layer_idx: int,
    bf16_dir: Path,
    wm: Dict[str, str],
) -> Dict[str, torch.Tensor]:
    """Load one HF BF16 layer into an MLX DecoderLayer (applying +1 norm shift & conv1d transpose)."""
    pfx = f"model.language_model.layers.{layer_idx}."
    raw: Dict[str, torch.Tensor] = {}
    by_shard: Dict[str, List[str]] = {}
    for k, sh in wm.items():
        if k.startswith(pfx):
            by_shard.setdefault(sh, []).append(k)
    for sh, ks in by_shard.items():
        with safe_open(bf16_dir / sh, framework="pt") as f:
            for k in ks:
                raw[k] = f.get_tensor(k)
    mx_weights: List[Tuple[str, mx.array]] = []
    for k, t in raw.items():
        rel = k[len(pfx) :]
        arr = torch_bf16_to_mx(t)
        if rel.endswith("conv1d.weight") and arr.shape[-1] != 1:
            arr = arr.moveaxis(2, 1)
        elif any(k.endswith(s) for s in NORM_SHIFT_SUFFIXES) and arr.ndim == 1:
            arr = arr + 1.0
        mx_weights.append((rel, arr))
    layer.load_weights(mx_weights, strict=True)
    layer.eval()
    mx.eval(layer.parameters())
    return raw


def accum_h_and_dc(
    h_sum: np.ndarray,
    dc_sum: Optional[np.ndarray],
    x_q: mx.array,
    x_bf: Optional[mx.array] = None,
) -> int:
    """Accumulate H_q = X_q^T X_q and optional QEP cross-covariance dC = (X_bf - X_q)^T X_q on GPU."""
    q2 = x_q.reshape(-1, x_q.shape[-1]).astype(mx.float32)
    gram = mx.matmul(q2.T, q2)
    if dc_sum is not None and x_bf is not None:
        b2 = x_bf.reshape(-1, x_bf.shape[-1]).astype(mx.float32)
        cross = mx.matmul((b2 - q2).T, q2)
        mx.eval(gram, cross)
        dc_sum += np.asarray(cross, dtype=np.float64)
    else:
        mx.eval(gram)
    h_sum += np.asarray(gram, dtype=np.float64)
    return int(q2.shape[0])


def gdn_pre_out(gdn, x: mx.array, mask: Optional[mx.array]) -> mx.array:
    """Run GatedDeltaNet up to (but not including) out_proj, returning [B, S, value_dim]."""
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

    B, S, _ = x.shape
    qkv = gdn.in_proj_qkv(x)
    z = gdn.in_proj_z(x).reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
    b, a = gdn.in_proj_b(x), gdn.in_proj_a(x)
    conv_state = mx.zeros((B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=x.dtype)
    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_out = nn.silu(gdn.conv1d(mx.concatenate([conv_state, qkv], axis=1)))
    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]
    q, k = normalize_qk(q, k, inv_scale=gdn.head_k_dim**-0.5, eps=1e-6)
    out, _ = gated_delta_update(q, k, v, a, b, gdn.A_log, gdn.dt_bias, None, mask, use_kernel=True)
    return gdn.norm(out, z).reshape(B, S, -1)


def attn_pre_o(attn, x: mx.array, mask: Optional[mx.array]) -> mx.array:
    """Run Qwen3NextAttention up to (but not including) o_proj, returning [B, S, attn_width]."""
    from mlx_lm.models.base import scaled_dot_product_attention

    B, L, _ = x.shape
    q_out = attn.q_proj(x)
    queries, gate = mx.split(q_out.reshape(B, L, attn.num_attention_heads, -1), 2, axis=-1)
    gate = gate.reshape(B, L, -1)
    keys, values = attn.k_proj(x), attn.v_proj(x)
    queries = attn.rope(attn.q_norm(queries).transpose(0, 2, 1, 3))
    keys = attn.rope(attn.k_norm(keys.reshape(B, L, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3))
    values = values.reshape(B, L, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)
    output = scaled_dot_product_attention(queries, keys, values, cache=None, scale=attn.scale, mask=mask)
    return output.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate)


def finalize_h_dc(
    h_sum: np.ndarray,
    dc_sum: Optional[np.ndarray],
    n_tok: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    inv = 1.0 / float(max(n_tok, 1))
    h = h_sum * inv
    return 0.5 * (h + h.T), ((dc_sum * inv) if dc_sum is not None else None)


def quant_store(
    quantizer: Exl3MetalQuantizer,
    tensors_out: Dict[str, torch.Tensor],
    name_base: str,
    w_bf16: torch.Tensor,
    hessian: Optional[np.ndarray],
    delta_c: Optional[np.ndarray],
    bits: float,
    seed: int,
    codebooks: Sequence[str] = ("mul1",),
    qep_alpha: float = 0.0,
    qep_damp: float = 0.05,
    suh_alpha: float = 0.0,
    svh_gamma: float = 0.0,
    fisher_s_out: Optional[Dict[str, np.ndarray]] = None,
    refine_pass: bool = False,
    damp: float = 0.01,
    fast_sram: bool = True,
    need_dequant: bool = True,
) -> Tuple[Optional[mx.array], float, float]:
    w_np = np.ascontiguousarray(w_bf16.float().numpy(), dtype=np.float32)
    if qep_alpha > 0.0 and delta_c is not None and hessian is not None:
        w_target = compute_qep_target_weight(w_np, delta_c, hessian, qep_alpha=qep_alpha, qep_damp=qep_damp)
    else:
        w_target = w_np
    h_pass = hessian.astype(np.float32) if (hessian is not None and hessian.shape[0] >= 4096) else hessian
    s_out = fisher_s_out.get(name_base) if (fisher_s_out and svh_gamma > 0.0) else None
    qt = quantize_best(
        quantizer,
        w_target,
        h_pass,
        bits=bits,
        codebooks=codebooks,
        seeds=(seed,),
        transpose_nk=True,
        out_scales=True,
        refit_svh=True,
        fast_sram=fast_sram,
        damp=damp,
        suh_alpha=suh_alpha,
        out_sens=s_out,
        svh_gamma=svh_gamma,
        refine_pass=refine_pass,
        return_weight_q=need_dequant,
    )
    tensors_out[f"{name_base}.trellis"] = torch.from_numpy(np.ascontiguousarray(qt.trellis, dtype=np.int16))
    tensors_out[f"{name_base}.suh"] = torch.from_numpy(np.ascontiguousarray(qt.suh, dtype=np.float16))
    tensors_out[f"{name_base}.svh"] = torch.from_numpy(np.ascontiguousarray(qt.svh, dtype=np.float16))
    mk = codebook_marker_tensor(qt.codebook)
    if mk is not None:
        tensors_out[f"{name_base}.{mk[0]}"] = mk[1].clone()
    w_mx = mx.array(qt.weight_q, dtype=mx.bfloat16) if (need_dequant and qt.weight_q is not None) else None
    return w_mx, float(qt.stats.snr_db), float(qt.stats.proxy_err)


def load_dequant_shard_into_mlx(
    layer: DecoderLayer,
    layer_idx: int,
    shard_path: Path,
    bf16_dir: Path,
    wm: Dict[str, str],
) -> None:
    """When resuming a completed layer shard, load its dequantized EXL3 weights into MLX."""
    load_layer_into_mlx(layer, layer_idx, bf16_dir, wm)
    pfx = f"model.language_model.layers.{layer_idx}."
    with safe_open(shard_path, framework="pt") as f:
        keys = set(f.keys())
        bases = sorted({k[: -len(".trellis")] for k in keys if k.endswith(".trellis")})
        for base in bases:
            tr = f.get_tensor(f"{base}.trellis").numpy()
            su = f.get_tensor(f"{base}.suh").numpy()
            sv = f.get_tensor(f"{base}.svh").numpy()
            cb = "mcg" if f"{base}.mcg" in keys else ("mul1" if f"{base}.mul1" in keys else "inst3")
            w_q = dequantize_exl3(
                tr.tobytes(),
                su.tobytes(),
                sv.tobytes(),
                k_pad=tr.shape[0] * 16,
                n_pad=tr.shape[1] * 16,
                bits=tr.shape[2] / 16.0,
                codebook=cb,
                transpose_nk=True,
            )
            mod = layer
            for part in base[len(pfx) :].split("."):
                mod = getattr(mod, part)
            mod.weight = mx.array(w_q, dtype=mx.bfloat16)
    mx.eval(layer.parameters())


def build_bit_plan(
    tcfg: TextModelArgs,
    n_layers: int,
    bits: float,
    target_bpw: Optional[float],
    codebook: str,
    min_bpw: float,
    max_bpw: float,
    sensitivities: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Build uniform or sensitivity-weighted mixed-BPW bit assignment for all decoder linear projections."""
    specs: List[LayerSpec] = []
    h_sz, inter = int(tcfg.hidden_size), int(tcfg.intermediate_size)
    v_dim = int(tcfg.linear_num_value_heads * tcfg.linear_value_head_dim)
    k_dim = int(tcfg.linear_num_key_heads * tcfg.linear_key_head_dim)
    qkv_dim = 2 * k_dim + v_dim
    attn_q = int(tcfg.num_attention_heads * tcfg.head_dim * 2)
    attn_kv = int(tcfg.num_key_value_heads * tcfg.head_dim)
    attn_o = int(tcfg.num_attention_heads * tcfg.head_dim)
    for li in range(n_layers):
        pfx = f"model.language_model.layers.{li}."
        is_lin = ((li + 1) % int(tcfg.full_attention_interval)) != 0
        if is_lin:
            specs.append(LayerSpec(pfx + "linear_attn.in_proj_qkv", h_sz, qkv_dim, "attn"))
            specs.append(LayerSpec(pfx + "linear_attn.in_proj_z", h_sz, v_dim, "attn"))
            specs.append(LayerSpec(pfx + "linear_attn.out_proj", v_dim, h_sz, "attn"))
        else:
            specs.append(LayerSpec(pfx + "self_attn.q_proj", h_sz, attn_q, "attn"))
            specs.append(LayerSpec(pfx + "self_attn.k_proj", h_sz, attn_kv, "attn"))
            specs.append(LayerSpec(pfx + "self_attn.v_proj", h_sz, attn_kv, "attn"))
            specs.append(LayerSpec(pfx + "self_attn.o_proj", attn_o, h_sz, "attn"))
        specs.append(LayerSpec(pfx + "mlp.gate_proj", h_sz, inter, "mlp"))
        specs.append(LayerSpec(pfx + "mlp.up_proj", h_sz, inter, "mlp"))
        specs.append(LayerSpec(pfx + "mlp.down_proj", inter, h_sz, "mlp"))
    if target_bpw is None:
        return {s.name: bits for s in specs}
    plan = plan_weighted_mixed_bpw(
        specs,
        target_bpw=target_bpw,
        sensitivities=sensitivities,
        codebook=codebook,
        min_bpw=min_bpw,
        max_bpw=max_bpw,
        num_layers=n_layers,
    )
    print(f"[plan] {format_plan_summary(specs, plan)}", flush=True)
    return plan
