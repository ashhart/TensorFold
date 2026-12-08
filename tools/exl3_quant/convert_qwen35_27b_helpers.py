#!/usr/bin/env python3
"""Sequential Hessian-calibrated Metal EXL3 converter for Qwen3.8-27B (qwen3_5 dense).

Matches turboderp/Qwen3.8-27B-exl3 layout and bit allocation 1-to-1:
  - 64 decoder layers (48 GDN + 16 Full Attention): all linear projections at 4.0 bpw (mul1),
    except small linear_attn.in_proj_a / in_proj_b stored verbatim in FP16.
  - lm_head: 6.0 bpw (mul1).
  - mtp.fc + mtp.layers.0.*: 4.0 bpw (mul1).
  - embed_tokens, model.visual.*, norms, conv1d, A_log, dt_bias: verbatim BF16.
  - Sequential error-propagated Hessian calibration (H = X^T X in FP64) using ExLlamaV3's
    standard 250x2048 calibration corpus on Apple Silicon MLX + Metal EXL3 solver.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tools.exl3_quant.bridge import Exl3MetalQuantizer

MUL1_I32 = struct.unpack("<i", struct.pack("<I", 0x83DCD12D))[0]

NORM_SHIFT_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def build_calibration_ids(model_dir: Path, cal_dir: Path, rows: int, cols: int) -> np.ndarray:
    """Build the exact ExLlamaV3 standard calibration token matrix [rows, cols] (int32)."""
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    vocab_size = int(tok.vocab_size)
    eos_id = tok.eos_token_id
    bos_id = tok.bos_token_id

    def encode_piece(text: str, add_special: bool) -> List[int]:
        ids = tok.encode(text, add_special_tokens=False)
        if add_special:
            if bos_id is not None:
                ids = [bos_id] + ids
            if eos_id is not None:
                ids = ids + [eos_id]
        return ids

    def split_art(articles: List[str], n_rows: int) -> List[List[int]]:
        out: List[List[int]] = []
        idx = 0
        cur: List[int] = []
        while len(out) < n_rows:
            add_sp = (len(out) % 2 == 0)
            cur.extend(encode_piece(articles[idx % len(articles)], add_sp))
            if len(cur) >= cols:
                out.append(cur[:cols])
                cur = []
            idx += 1
        return out

    def split_wiki(text: str, n_rows: int) -> List[List[int]]:
        arts = [a[a.find("\n") + 1 :] for a in text.split("</doc>\n")]
        arts = [a for a in arts if len(a) > 50]
        return split_art(arts, n_rows)

    def split_tiny(text: str, n_rows: int) -> List[List[int]]:
        arts = [a.strip() for a in text.split("<|endoftext|>") if a.strip()]
        return split_art(arts, n_rows)

    def shuffle_lines(text: str, n_rows: int) -> List[List[int]]:
        arts = [a for a in text.split("\n") if a and not a.isspace()]
        random.seed(0)
        random.shuffle(arts)
        return split_art(arts, n_rows)

    def split_raw(text: str, n_rows: int) -> List[List[int]]:
        ids = tok.encode(text, add_special_tokens=False)
        return [ids[i * cols : (i + 1) * cols] for i in range(n_rows)]

    def random_data(_text: Optional[str], n_rows: int) -> List[List[int]]:
        torch.manual_seed(0)
        return torch.randint(0, vocab_size, (n_rows, cols), dtype=torch.long).tolist()

    specs = [
        ("c4.utf8", 20, shuffle_lines),
        ("code.utf8", 20, split_raw),
        ("multilingual.utf8", 10, shuffle_lines),
        ("technical.utf8", 10, split_raw),
        ("wiki.utf8", 50, split_wiki),
        ("tiny.utf8", 5, split_tiny),
        (None, 20, random_data),
    ]
    dist_sum = sum(w for _, w, _ in specs)
    cal_rows: List[List[int]] = []
    for fname, weight, proc in specs:
        target = max(1, int(weight / dist_sum * rows)) if fname else max(1, rows - len(cal_rows))
        if fname:
            text = (cal_dir / fname).read_text(encoding="utf-8")
            cal_rows.extend(proc(text, target))
        else:
            cal_rows.extend(proc(None, target))
    return np.asarray(cal_rows[:rows], dtype=np.int32)


def load_hf_tensor(bf16_dir: Path, wm: Dict[str, str], key: str) -> torch.Tensor:
    with safe_open(bf16_dir / wm[key], framework="pt") as f:
        return f.get_tensor(key)


def torch_bf16_to_mx(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        u16 = t.view(torch.uint16).contiguous().numpy()
        return mx.array(u16).view(mx.bfloat16)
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


def accum_hessian(h_sum: np.ndarray, x: mx.array) -> int:
    """Accumulate X^T X in FP32 on Metal GPU into FP64 numpy matrix h_sum."""
    x2 = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    gram = mx.matmul(x2.T, x2)
    mx.eval(gram)
    h_sum += np.asarray(gram, dtype=np.float64)
    return int(x2.shape[0])


def gdn_pre_out(gdn, x: mx.array, mask: Optional[mx.array]) -> mx.array:
    """Run GatedDeltaNet up to (but not including) out_proj, returning [B, S, value_dim]."""
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

    B, S, _ = x.shape
    qkv = gdn.in_proj_qkv(x)
    z = gdn.in_proj_z(x).reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
    b = gdn.in_proj_b(x)
    a = gdn.in_proj_a(x)
    conv_state = mx.zeros((B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=x.dtype)
    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    conv_out = nn.silu(gdn.conv1d(conv_input))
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
    out = gdn.norm(out, z)
    return out.reshape(B, S, -1)


def attn_pre_o(attn, x: mx.array, mask: Optional[mx.array]) -> mx.array:
    """Run Qwen3NextAttention up to (but not including) o_proj, returning [B, S, attn_width]."""
    from mlx_lm.models.base import scaled_dot_product_attention

    B, L, _ = x.shape
    q_out = attn.q_proj(x)
    queries, gate = mx.split(q_out.reshape(B, L, attn.num_attention_heads, -1), 2, axis=-1)
    gate = gate.reshape(B, L, -1)
    keys, values = attn.k_proj(x), attn.v_proj(x)
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    keys = attn.k_norm(keys.reshape(B, L, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)
    queries = attn.rope(queries)
    keys = attn.rope(keys)
    output = scaled_dot_product_attention(queries, keys, values, cache=None, scale=attn.scale, mask=mask)
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return output * mx.sigmoid(gate)


def finalize_h(h_sum: np.ndarray, n_tok: int) -> np.ndarray:
    h = h_sum * (1.0 / float(n_tok))
    return 0.5 * (h + h.T)


def quant_store(
    quantizer: Exl3MetalQuantizer,
    tensors_out: Dict[str, torch.Tensor],
    name_base: str,
    w_bf16: torch.Tensor,
    hessian: Optional[np.ndarray],
    bits: float,
    seed: int,
    need_dequant: bool = True,
) -> Tuple[Optional[mx.array], float, float]:
    w_np = np.ascontiguousarray(w_bf16.float().numpy(), dtype=np.float32)
    qt = quantizer.quantize_layer(
        w_np,
        hessian=hessian,
        bits=bits,
        codebook="mul1",
        transpose_nk=True,
        out_scales=True,
        refit_svh=True,
        fast_sram=True,
        seed=seed,
    )
    tensors_out[f"{name_base}.trellis"] = torch.from_numpy(np.ascontiguousarray(qt.trellis, dtype=np.int16))
    tensors_out[f"{name_base}.suh"] = torch.from_numpy(np.ascontiguousarray(qt.suh, dtype=np.float16))
    tensors_out[f"{name_base}.svh"] = torch.from_numpy(np.ascontiguousarray(qt.svh, dtype=np.float16))
    tensors_out[f"{name_base}.mul1"] = torch.tensor(MUL1_I32, dtype=torch.int32)
    w_mx = None
    if need_dequant:
        w_q = qt.dequantize(transpose_nk=True, crop=True)
        w_mx = mx.array(w_q, dtype=mx.bfloat16)
    return w_mx, float(qt.stats.snr_db), float(qt.stats.proxy_err)


def load_dequant_shard_into_mlx(
    layer: DecoderLayer,
    layer_idx: int,
    shard_path: Path,
    bf16_dir: Path,
    wm: Dict[str, str],
) -> None:
    """When resuming a completed layer shard, load its dequantized EXL3 weights into MLX to propagate states."""
    from tools.exl3_quant.bridge import dequantize_exl3

    load_layer_into_mlx(layer, layer_idx, bf16_dir, wm)
    pfx = f"model.language_model.layers.{layer_idx}."
    with safe_open(shard_path, framework="pt") as f:
        keys = set(f.keys())
        bases = sorted({k[: -len(".trellis")] for k in keys if k.endswith(".trellis")})
        for base in bases:
            tr = f.get_tensor(f"{base}.trellis").numpy()
            su = f.get_tensor(f"{base}.suh").numpy()
            sv = f.get_tensor(f"{base}.svh").numpy()
            k_pad, n_pad = tr.shape[0] * 16, tr.shape[1] * 16
            bits = tr.shape[2] / 16.0
            w_q = dequantize_exl3(
                tr.tobytes(), su.tobytes(), sv.tobytes(),
                k_pad=k_pad, n_pad=n_pad, bits=bits, codebook="mul1", transpose_nk=True,
            )
            rel = base[len(pfx) :]
            mod = layer
            for part in rel.split("."):
                mod = getattr(mod, part)
            mod.weight = mx.array(w_q, dtype=mx.bfloat16)
    mx.eval(layer.parameters())
