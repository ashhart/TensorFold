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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--cal-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=250)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--bits", type=float, default=4.0)
    ap.add_argument("--head-bits", type=float, default=6.0)
    ap.add_argument("--mtp-bits", type=float, default=4.0)
    ap.add_argument("--max-layers", type=int, default=0, help="0 = all 64 layers (debug override)")
    args = ap.parse_args()

    t_start = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.out_dir / "_layers"
    work_dir.mkdir(exist_ok=True)

    cfg = json.loads((args.bf16_dir / "config.json").read_text())
    tcfg = TextModelArgs.from_dict(cfg["text_config"])
    wm: Dict[str, str] = json.loads((args.bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    n_layers = tcfg.num_hidden_layers if args.max_layers <= 0 else min(args.max_layers, tcfg.num_hidden_layers)

    cal_cache = work_dir / f"cal_ids_{args.rows}x{args.cols}.npy"
    if cal_cache.is_file():
        cal_ids = np.load(cal_cache)
    else:
        print(f"[cal] tokenizing ExLlamaV3 standard corpus ({args.rows}x{args.cols})...", flush=True)
        cal_ids = build_calibration_ids(args.bf16_dir, args.cal_dir, args.rows, args.cols)
        np.save(cal_cache, cal_ids)
    print(f"[cal] ready: shape={cal_ids.shape} min={cal_ids.min()} max={cal_ids.max()}", flush=True)

    # Initial hidden states X [rows, cols, hidden] in host BF16 uint16 (5.24 GB for 250x2048x5120)
    print("[embed] computing initial hidden states...", flush=True)
    embed_w = load_hf_tensor(args.bf16_dir, wm, "model.language_model.embed_tokens.weight")
    embed_u16 = embed_w.view(torch.uint16).numpy()
    X_u16 = np.empty((args.rows, args.cols, tcfg.hidden_size), dtype=np.uint16)
    for r in range(args.rows):
        X_u16[r] = embed_u16[cal_ids[r]]
    del embed_w, embed_u16
    gc.collect()

    quantizer = Exl3MetalQuantizer()
    fa_mask = create_attention_mask(mx.zeros((1, args.cols, 1), dtype=mx.bfloat16), None)
    ssm_mask = create_ssm_mask(mx.zeros((1, args.cols, 1), dtype=mx.bfloat16), None)
    base_seed = 0x5446_3338_3237_0001

    layer_stats: List[Dict[str, float]] = []

    for li in range(n_layers):
        t0 = time.monotonic()
        shard_path = work_dir / f"layer_{li:02d}.safetensors"
        layer = DecoderLayer(tcfg, li)
        is_linear = layer.is_linear

        if shard_path.is_file():
            print(f"[L{li:02d}/{n_layers-1}] resuming from {shard_path.name}; propagating states...", flush=True)
            load_dequant_shard_into_mlx(layer, li, shard_path, args.bf16_dir, wm)
            mask = ssm_mask if is_linear else fa_mask
            for b0 in range(0, args.rows, args.batch):
                b1 = min(args.rows, b0 + args.batch)
                xb = mx.array(X_u16[b0:b1]).view(mx.bfloat16)
                yb = layer(xb, mask=mask, cache=None)
                mx.eval(yb)
                X_u16[b0:b1] = np.asarray(yb.view(mx.uint16))
            del layer
            mx.clear_cache()
            continue

        raw = load_layer_into_mlx(layer, li, args.bf16_dir, wm)
        pfx = f"model.language_model.layers.{li}."
        out_tensors: Dict[str, torch.Tensor] = {}

        # Preserve norms & non-linear params verbatim; cast in_proj_a / in_proj_b to FP16 for CUDA EXL3 compatibility.
        for k, t in raw.items():
            rel = k[len(pfx) :]
            if rel in ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"):
                out_tensors[k] = t.float().to(torch.float16).contiguous()
            elif not any(
                rel.endswith(s)
                for s in (
                    "in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight",
                    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
                )
            ):
                out_tensors[k] = t.contiguous()

        # --- Stage A: Mixer input & output Hessians ---
        t_h1 = time.monotonic()
        H_in = np.zeros((tcfg.hidden_size, tcfg.hidden_size), dtype=np.float64)
        out_dim = tcfg.linear_num_value_heads * tcfg.linear_value_head_dim if is_linear else tcfg.num_attention_heads * tcfg.head_dim
        H_out = np.zeros((out_dim, out_dim), dtype=np.float64)
        n_tok = 0
        mask = ssm_mask if is_linear else fa_mask
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            xb = mx.array(X_u16[b0:b1]).view(mx.bfloat16)
            xn = layer.input_layernorm(xb)
            n_tok += accum_hessian(H_in, xn)
            pre = gdn_pre_out(layer.linear_attn, xn, mask) if is_linear else attn_pre_o(layer.self_attn, xn, mask)
            accum_hessian(H_out, pre)
            del xb, xn, pre
        H_in = finalize_h(H_in, n_tok)
        H_out = finalize_h(H_out, n_tok)
        dt_h1 = time.monotonic() - t_h1

        # Quantize mixer projections and swap dequantized weights into MLX layer
        t_q1 = time.monotonic()
        snrs: List[float] = []
        if is_linear:
            for j, name in enumerate(("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")):
                wq, snr, _ = quant_store(quantizer, out_tensors, pfx + name, raw[f"{pfx}{name}.weight"], H_in, args.bits, base_seed + li * 31 + j)
                getattr(layer.linear_attn, name.split(".")[1]).weight = wq
                snrs.append(snr)
            wq, snr, _ = quant_store(quantizer, out_tensors, pfx + "linear_attn.out_proj", raw[f"{pfx}linear_attn.out_proj.weight"], H_out, args.bits, base_seed + li * 31 + 2)
            layer.linear_attn.out_proj.weight = wq
            snrs.append(snr)
        else:
            for j, name in enumerate(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")):
                wq, snr, _ = quant_store(quantizer, out_tensors, pfx + name, raw[f"{pfx}{name}.weight"], H_in, args.bits, base_seed + li * 31 + j)
                getattr(layer.self_attn, name.split(".")[1]).weight = wq
                snrs.append(snr)
            wq, snr, _ = quant_store(quantizer, out_tensors, pfx + "self_attn.o_proj", raw[f"{pfx}self_attn.o_proj.weight"], H_out, args.bits, base_seed + li * 31 + 3)
            layer.self_attn.o_proj.weight = wq
            snrs.append(snr)
        mx.eval(layer.parameters())
        del H_in, H_out
        dt_q1 = time.monotonic() - t_q1

        # --- Stage B: Propagate quantized mixer -> accumulate MLP Hessians ---
        t_h2 = time.monotonic()
        H_mlp_in = np.zeros((tcfg.hidden_size, tcfg.hidden_size), dtype=np.float64)
        H_mlp_dn = np.zeros((tcfg.intermediate_size, tcfg.intermediate_size), dtype=np.float64)
        n_tok2 = 0
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            xb = mx.array(X_u16[b0:b1]).view(mx.bfloat16)
            xn = layer.input_layernorm(xb)
            r = layer.linear_attn(xn, mask=mask, cache=None) if is_linear else layer.self_attn(xn, mask=mask, cache=None)
            h_mid = xb + r
            mx.eval(h_mid)
            X_u16[b0:b1] = np.asarray(h_mid.view(mx.uint16))
            mn = layer.post_attention_layernorm(h_mid)
            n_tok2 += accum_hessian(H_mlp_in, mn)
            act = nn.silu(layer.mlp.gate_proj(mn)) * layer.mlp.up_proj(mn)
            accum_hessian(H_mlp_dn, act)
            del xb, xn, r, h_mid, mn, act
        H_mlp_in = finalize_h(H_mlp_in, n_tok2)
        H_mlp_dn = finalize_h(H_mlp_dn, n_tok2)
        dt_h2 = time.monotonic() - t_h2

        # Quantize MLP projections & propagate quantized MLP -> X_u16 becomes layer li+1 input
        t_q2 = time.monotonic()
        for j, name in enumerate(("mlp.gate_proj", "mlp.up_proj")):
            wq, snr, _ = quant_store(quantizer, out_tensors, pfx + name, raw[f"{pfx}{name}.weight"], H_mlp_in, args.bits, base_seed + li * 31 + 10 + j)
            getattr(layer.mlp, name.split(".")[1]).weight = wq
            snrs.append(snr)
        wq, snr, _ = quant_store(quantizer, out_tensors, pfx + "mlp.down_proj", raw[f"{pfx}mlp.down_proj.weight"], H_mlp_dn, args.bits, base_seed + li * 31 + 12)
        layer.mlp.down_proj.weight = wq
        snrs.append(snr)
        mx.eval(layer.parameters())
        del H_mlp_in, H_mlp_dn
        dt_q2 = time.monotonic() - t_q2

        # Final error-propagated output of layer li
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            h_mid = mx.array(X_u16[b0:b1]).view(mx.bfloat16)
            yb = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
            mx.eval(yb)
            X_u16[b0:b1] = np.asarray(yb.view(mx.uint16))
            del h_mid, yb

        tmp_sh = shard_path.with_suffix(".safetensors.tmp")
        save_file(out_tensors, tmp_sh)
        os.replace(tmp_sh, shard_path)

        dt = time.monotonic() - t0
        kind = "GDN" if is_linear else "ATT"
        mean_snr = float(np.mean(snrs))
        layer_stats.append({"layer": li, "sec": round(dt, 2), "snr": round(mean_snr, 2)})
        print(
            f"[L{li:02d}/{n_layers-1} {kind}] {dt:.1f}s (h1={dt_h1:.1f}s q1={dt_q1:.1f}s h2={dt_h2:.1f}s q2={dt_q2:.1f}s) "
            f"mean_snr={mean_snr:.2f}dB min_snr={min(snrs):.2f}dB",
            flush=True,
        )
        del layer, raw, out_tensors
        mx.clear_cache()
        gc.collect()

    if args.max_layers > 0:
        print(f"[debug] stopped after {n_layers} layers in {time.monotonic()-t_start:.1f}s", flush=True)
        return

    # --- Final norm + lm_head (6.0 bpw mul1) ---
    head_shard = work_dir / "head_and_misc.safetensors"
    if not head_shard.is_file():
        print("[head] computing final norm Hessian and quantizing lm_head (6.0 bpw mul1)...", flush=True)
        t_h = time.monotonic()
        norm_w = load_hf_tensor(args.bf16_dir, wm, "model.language_model.norm.weight")
        norm_mx = torch_bf16_to_mx(norm_w) + 1.0
        final_norm = nn.RMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps)
        final_norm.weight = norm_mx
        mx.eval(final_norm.parameters())

        H_head = np.zeros((tcfg.hidden_size, tcfg.hidden_size), dtype=np.float64)
        n_tok_h = 0
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            xb = mx.array(X_u16[b0:b1]).view(mx.bfloat16)
            xn = final_norm(xb)
            n_tok_h += accum_hessian(H_head, xn)
            del xb, xn
        H_head = finalize_h(H_head, n_tok_h)

        misc_out: Dict[str, torch.Tensor] = {}
        lm_w = load_hf_tensor(args.bf16_dir, wm, "lm_head.weight")
        _, snr_h, px_h = quant_store(quantizer, misc_out, "lm_head", lm_w, H_head, args.head_bits, base_seed + 9999, need_dequant=False)
        print(f"[head] lm_head {args.head_bits}bpw: {time.monotonic()-t_h:.1f}s snr={snr_h:.2f}dB px={px_h:.5f}", flush=True)

        # Verbatim embed_tokens, final norm, and all visual.* tensors
        misc_out["model.language_model.embed_tokens.weight"] = load_hf_tensor(args.bf16_dir, wm, "model.language_model.embed_tokens.weight").contiguous()
        misc_out["model.language_model.norm.weight"] = norm_w.contiguous()
        vis_keys = sorted(k for k in wm if k.startswith("model.visual."))
        by_sh: Dict[str, List[str]] = {}
        for k in vis_keys:
            by_sh.setdefault(wm[k], []).append(k)
        for sh, ks in sorted(by_sh.items()):
            with safe_open(args.bf16_dir / sh, framework="pt") as f:
                for k in ks:
                    misc_out[k] = f.get_tensor(k).contiguous()

        # MTP head tensors (quantize 2D linear projections at mtp_bits mul1, keep norms BF16)
        mtp_keys = sorted(k for k in wm if k.startswith("mtp."))
        for k in mtp_keys:
            t = load_hf_tensor(args.bf16_dir, wm, k)
            if t.ndim == 2 and t.shape[0] % 128 == 0 and t.shape[1] % 128 == 0 and k.endswith(".weight"):
                base = k[: -len(".weight")]
                _, snr_m, _ = quant_store(quantizer, misc_out, base, t, None, args.mtp_bits, base_seed + 11000 + len(misc_out), need_dequant=False)
                print(f"[mtp] {base} ({list(t.shape)}) {args.mtp_bits}bpw snr={snr_m:.2f}dB", flush=True)
            else:
                misc_out[k] = t.contiguous()

        tmp_h = head_shard.with_suffix(".safetensors.tmp")
        save_file(misc_out, tmp_h)
        os.replace(tmp_h, head_shard)
        del misc_out, H_head
        gc.collect()

    # --- Repack into clean ~8 GB safetensors shards + index + config ---
    print("[pack] assembling final safetensors shards...", flush=True)
    out_wm: Dict[str, str] = {}
    shard_sources = [work_dir / f"layer_{li:02d}.safetensors" for li in range(n_layers)] + [head_shard]
    max_shard_bytes = 8 * (1 << 30)
    cur_tensors: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 0
    shard_files: List[Tuple[str, List[str]]] = []

    def flush_shard() -> None:
        nonlocal cur_tensors, cur_bytes, shard_idx
        if not cur_tensors:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}.safetensors"
        tmp = args.out_dir / (fname + ".tmp")
        save_file(cur_tensors, tmp)
        os.replace(tmp, args.out_dir / fname)
        shard_files.append((fname, list(cur_tensors.keys())))
        cur_tensors = {}
        cur_bytes = 0

    for src in shard_sources:
        with safe_open(src, framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                nb = t.numel() * t.element_size()
                if cur_bytes + nb > max_shard_bytes and cur_tensors:
                    flush_shard()
                cur_tensors[k] = t
                cur_bytes += nb
    flush_shard()

    # Rename shards to model-00001-of-0000N.safetensors
    total_shards = len(shard_files)
    total_bytes = 0
    for i, (old_name, keys) in enumerate(shard_files, 1):
        new_name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        os.replace(args.out_dir / old_name, args.out_dir / new_name)
        total_bytes += (args.out_dir / new_name).stat().st_size
        for k in keys:
            out_wm[k] = new_name

    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_wm}, indent=2) + "\n"
    )

    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "version": "1.4.2-tf-metal",
        "bits": args.bits,
        "head_bits": args.head_bits,
        "calibration": {"rows": args.rows, "cols": args.cols},
        "out_scales": "always",
        "codebook": "mul1",
        "mtp_bits": args.mtp_bits,
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for aux in (
        "chat_template.jinja", "generation_config.json", "LICENSE", "merges.txt",
        "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
        "video_preprocessor_config.json", "vocab.json", "special_tokens_map.json", "added_tokens.json",
    ):
        src = args.bf16_dir / aux
        if src.is_file():
            shutil.copy2(src, args.out_dir / aux)

    print(
        f"[done] {len(out_wm)} tensors across {total_shards} shards ({total_bytes / (1<<30):.2f} GiB) "
        f"in {(time.monotonic()-t_start)/60:.1f} min -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
