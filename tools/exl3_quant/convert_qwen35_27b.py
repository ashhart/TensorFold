#!/usr/bin/env python3
"""Sequential Metal EXL3 converter for Qwen3.5/3.8 dense models with exact sub-layer Hessians and Fisher guidance."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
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

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tools.exl3_quant.bridge import Exl3MetalQuantizer
from tools.exl3_quant.convert_qwen35_27b_helpers import (
    accum_h_and_dc,
    attn_pre_o,
    build_bit_plan,
    finalize_h_dc,
    gdn_pre_out,
    load_dequant_shard_into_mlx,
    load_hf_tensor,
    load_layer_into_mlx,
    quant_store,
    torch_bf16_to_mx,
)
from tools.exl3_quant.quant_helpers import build_exl3_calibration_ids, load_fisher_sensitivities


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--cal-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=250)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--calib-mix", choices=("standard", "agentic"), default="standard")
    ap.add_argument("--bits", type=float, default=4.0)
    ap.add_argument("--target-bpw", type=float, default=None, help="Sensitivity-weighted mixed-BPW target.")
    ap.add_argument("--min-bpw", type=float, default=3.0)
    ap.add_argument("--max-bpw", type=float, default=6.0)
    ap.add_argument("--head-bits", type=float, default=6.0)
    ap.add_argument("--mtp-bits", type=float, default=4.0)
    ap.add_argument("--codebook", choices=("mul1", "mcg"), default="mul1")
    ap.add_argument("--auto-codebook", action="store_true")
    ap.add_argument("--qep-alpha", type=float, default=0.0, help="QEP/GPTAQ error cancellation strength (0 = off).")
    ap.add_argument("--qep-damp", type=float, default=0.05)
    ap.add_argument("--suh-alpha", type=float, default=0.0, help="Salience suh exponent for RMSNorm inputs.")
    ap.add_argument("--post-suh-alpha", type=float, default=0.0, help="Salience suh for down_proj/out_proj/o_proj.")
    ap.add_argument("--fisher-safetensors", type=Path, default=None, help="Per-channel Fisher s_out safetensors.")
    ap.add_argument("--fisher-json", type=Path, default=None, help="Per-layer Fisher sensitivity JSON for mixed-BPW.")
    ap.add_argument("--fisher-power", type=float, default=0.65, help="Damping exponent on per-layer Fisher scores.")
    ap.add_argument("--svh-gamma", type=float, default=0.0, help="Fisher output sensitivity svh exponent (0.05..0.35).")
    ap.add_argument("--exact", action="store_true", help="Use exact 16-bit Viterbi instead of 12-bit fast SRAM.")
    ap.add_argument("--refine-pass", action="store_true")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--max-layers", type=int, default=0)
    args = ap.parse_args()
    fixed = (args.head_bits, args.mtp_bits) + ((args.bits,) if args.target_bpw is None else ())
    if args.codebook != "mul1" and not args.auto_codebook and any(b % 1 for b in fixed):
        ap.error(f"--codebook {args.codebook} has no half-bit widths: use whole --bits/--head-bits/--mtp-bits")

    t_start = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.out_dir / "_layers"
    work_dir.mkdir(exist_ok=True)

    cfg = json.loads((args.bf16_dir / "config.json").read_text())
    tcfg = TextModelArgs.from_dict(cfg["text_config"])
    wm: Dict[str, str] = json.loads((args.bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    n_layers = tcfg.num_hidden_layers if args.max_layers <= 0 else min(args.max_layers, tcfg.num_hidden_layers)
    fisher_sens = load_fisher_sensitivities(args.fisher_json, power=args.fisher_power) if args.fisher_json else None
    fisher_s_out: Optional[Dict[str, np.ndarray]] = None
    if args.fisher_safetensors and args.svh_gamma > 0.0:
        with safe_open(args.fisher_safetensors, framework="pt") as ff:
            fisher_s_out = {k[: -len(".s_out")]: ff.get_tensor(k).float().numpy() for k in ff.keys() if k.endswith(".s_out")}
        print(f"[fisher] loaded {len(fisher_s_out)} s_out vectors (svh_gamma={args.svh_gamma:g})", flush=True)
    bit_plan = build_bit_plan(tcfg, n_layers, args.bits, args.target_bpw, args.codebook, args.min_bpw, args.max_bpw, fisher_sens)
    cbs = ("mul1", "mcg") if args.auto_codebook else (args.codebook,)
    use_qep = args.qep_alpha > 0.0

    cal_cache = work_dir / f"cal_ids_{args.calib_mix}_{args.rows}x{args.cols}.npy"
    if cal_cache.is_file():
        cal_ids = np.load(cal_cache)
    else:
        print(f"[cal] tokenizing {args.calib_mix} corpus ({args.rows}x{args.cols})...", flush=True)
        cal_ids = build_exl3_calibration_ids(args.bf16_dir, args.cal_dir, args.rows, args.cols, mix=args.calib_mix)
        np.save(cal_cache, cal_ids)

    print("[embed] computing initial hidden states...", flush=True)
    embed_u16 = load_hf_tensor(args.bf16_dir, wm, "model.language_model.embed_tokens.weight").view(torch.uint16).numpy()
    X_q_u16 = np.empty((args.rows, args.cols, tcfg.hidden_size), dtype=np.uint16)
    for r in range(args.rows):
        X_q_u16[r] = embed_u16[cal_ids[r]]
    X_bf_u16 = X_q_u16.copy() if use_qep else None
    del embed_u16
    gc.collect()

    quantizer = Exl3MetalQuantizer(workspace_mib=1024)
    fa_mask = create_attention_mask(mx.zeros((1, args.cols, 1), dtype=mx.bfloat16), None)
    ssm_mask = create_ssm_mask(mx.zeros((1, args.cols, 1), dtype=mx.bfloat16), None)
    base_seed = 0x5446_3338_3237_0001
    q_kw = dict(
        codebooks=cbs,
        qep_alpha=args.qep_alpha,
        qep_damp=args.qep_damp,
        suh_alpha=args.suh_alpha,
        svh_gamma=args.svh_gamma,
        fisher_s_out=fisher_s_out,
        refine_pass=args.refine_pass,
        damp=args.damp,
        fast_sram=not args.exact,
    )
    q_kw_post = dict(q_kw, suh_alpha=args.post_suh_alpha)

    for li in range(n_layers):
        t0 = time.monotonic()
        shard_path = work_dir / f"layer_{li:02d}.safetensors"
        layer = DecoderLayer(tcfg, li)
        is_linear = layer.is_linear
        mask = ssm_mask if is_linear else fa_mask

        if shard_path.is_file():
            print(f"[L{li:02d}/{n_layers-1}] resuming {shard_path.name}; propagating states...", flush=True)
            if use_qep:
                layer_bf = DecoderLayer(tcfg, li)
                load_layer_into_mlx(layer_bf, li, args.bf16_dir, wm)
                for b0 in range(0, args.rows, args.batch):
                    b1 = min(args.rows, b0 + args.batch)
                    yb = layer_bf(mx.array(X_bf_u16[b0:b1]).view(mx.bfloat16), mask=mask, cache=None)
                    mx.eval(yb)
                    X_bf_u16[b0:b1] = np.asarray(yb.view(mx.uint16))
                del layer_bf
            load_dequant_shard_into_mlx(layer, li, shard_path, args.bf16_dir, wm)
            for b0 in range(0, args.rows, args.batch):
                b1 = min(args.rows, b0 + args.batch)
                yq = layer(mx.array(X_q_u16[b0:b1]).view(mx.bfloat16), mask=mask, cache=None)
                mx.eval(yq)
                X_q_u16[b0:b1] = np.asarray(yq.view(mx.uint16))
            del layer
            mx.clear_cache()
            continue

        raw = load_layer_into_mlx(layer, li, args.bf16_dir, wm)
        layer_bf = DecoderLayer(tcfg, li) if use_qep else None
        if layer_bf is not None:
            load_layer_into_mlx(layer_bf, li, args.bf16_dir, wm)

        pfx = f"model.language_model.layers.{li}."
        out_tensors: Dict[str, torch.Tensor] = {}
        quant_suffixes = (
            "in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight",
            "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
            "gate_proj.weight", "up_proj.weight", "down_proj.weight",
        )
        for k, t in raw.items():
            rel = k[len(pfx) :]
            if rel in ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"):
                out_tensors[k] = t.float().to(torch.float16).contiguous()
            elif not any(rel.endswith(s) for s in quant_suffixes):
                out_tensors[k] = t.contiguous()

        snrs: List[float] = []
        # --- Stage A1: Mixer input projections (qkv/z or q/k/v) ---
        H_in = np.zeros((tcfg.hidden_size, tcfg.hidden_size), dtype=np.float64)
        dC_in = np.zeros_like(H_in) if use_qep else None
        n_tok = 0
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            xnq = layer.input_layernorm(mx.array(X_q_u16[b0:b1]).view(mx.bfloat16))
            xnb = layer_bf.input_layernorm(mx.array(X_bf_u16[b0:b1]).view(mx.bfloat16)) if use_qep else None
            n_tok += accum_h_and_dc(H_in, dC_in, xnq, xnb)
        H_in, dC_in = finalize_h_dc(H_in, dC_in, n_tok)

        in_names = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z") if is_linear else ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
        sub_mod = layer.linear_attn if is_linear else layer.self_attn
        for j, name in enumerate(in_names):
            full = pfx + name
            wq, snr, _ = quant_store(quantizer, out_tensors, full, raw[f"{full}.weight"], H_in, dC_in, bit_plan[full], base_seed + li * 31 + j, **q_kw)
            getattr(sub_mod, name.split(".")[1]).weight = wq
            snrs.append(snr)
        mx.eval(layer.parameters())
        del H_in, dC_in

        # --- Stage A2: Re-propagate quantized qkv/z -> exact H_out & dC_out for out_proj/o_proj ---
        out_dim = tcfg.linear_num_value_heads * tcfg.linear_value_head_dim if is_linear else tcfg.num_attention_heads * tcfg.head_dim
        H_out = np.zeros((out_dim, out_dim), dtype=np.float64)
        dC_out = np.zeros_like(H_out) if use_qep else None
        n_tok = 0
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            xnq = layer.input_layernorm(mx.array(X_q_u16[b0:b1]).view(mx.bfloat16))
            pre_q = gdn_pre_out(layer.linear_attn, xnq, mask) if is_linear else attn_pre_o(layer.self_attn, xnq, mask)
            if use_qep:
                xnb = layer_bf.input_layernorm(mx.array(X_bf_u16[b0:b1]).view(mx.bfloat16))
                pre_b = gdn_pre_out(layer_bf.linear_attn, xnb, mask) if is_linear else attn_pre_o(layer_bf.self_attn, xnb, mask)
            else:
                pre_b = None
            n_tok += accum_h_and_dc(H_out, dC_out, pre_q, pre_b)
        H_out, dC_out = finalize_h_dc(H_out, dC_out, n_tok)

        out_name = pfx + ("linear_attn.out_proj" if is_linear else "self_attn.o_proj")
        wq, snr, _ = quant_store(quantizer, out_tensors, out_name, raw[f"{out_name}.weight"], H_out, dC_out, bit_plan[out_name], base_seed + li * 31 + 3, **q_kw_post)
        (layer.linear_attn.out_proj if is_linear else layer.self_attn.o_proj).weight = wq
        snrs.append(snr)
        mx.eval(layer.parameters())
        del H_out, dC_out

        # --- Stage B1: Propagate quantized mixer -> accumulate MLP gate/up H_mlp_in & dC_mlp_in ---
        H_mlp_in = np.zeros((tcfg.hidden_size, tcfg.hidden_size), dtype=np.float64)
        dC_mlp_in = np.zeros_like(H_mlp_in) if use_qep else None
        n_tok = 0
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            xq = mx.array(X_q_u16[b0:b1]).view(mx.bfloat16)
            xnq = layer.input_layernorm(xq)
            rq = layer.linear_attn(xnq, mask=mask, cache=None) if is_linear else layer.self_attn(xnq, mask=mask, cache=None)
            h_mid_q = xq + rq
            mx.eval(h_mid_q)
            X_q_u16[b0:b1] = np.asarray(h_mid_q.view(mx.uint16))
            mn_q = layer.post_attention_layernorm(h_mid_q)
            if use_qep:
                xb = mx.array(X_bf_u16[b0:b1]).view(mx.bfloat16)
                xnb = layer_bf.input_layernorm(xb)
                rb = layer_bf.linear_attn(xnb, mask=mask, cache=None) if is_linear else layer_bf.self_attn(xnb, mask=mask, cache=None)
                h_mid_b = xb + rb
                mx.eval(h_mid_b)
                X_bf_u16[b0:b1] = np.asarray(h_mid_b.view(mx.uint16))
                mn_b = layer_bf.post_attention_layernorm(h_mid_b)
            else:
                mn_b = None
            n_tok += accum_h_and_dc(H_mlp_in, dC_mlp_in, mn_q, mn_b)
        H_mlp_in, dC_mlp_in = finalize_h_dc(H_mlp_in, dC_mlp_in, n_tok)

        for j, name in enumerate(("mlp.gate_proj", "mlp.up_proj")):
            full = pfx + name
            wq, snr, _ = quant_store(quantizer, out_tensors, full, raw[f"{full}.weight"], H_mlp_in, dC_mlp_in, bit_plan[full], base_seed + li * 31 + 10 + j, **q_kw)
            getattr(layer.mlp, name.split(".")[1]).weight = wq
            snrs.append(snr)
        mx.eval(layer.parameters())
        del H_mlp_in, dC_mlp_in

        # --- Stage B2: Re-propagate quantized gate/up -> exact H_mlp_dn & dC_mlp_dn for down_proj ---
        H_mlp_dn = np.zeros((tcfg.intermediate_size, tcfg.intermediate_size), dtype=np.float64)
        dC_mlp_dn = np.zeros_like(H_mlp_dn) if use_qep else None
        n_tok = 0
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            mn_q = layer.post_attention_layernorm(mx.array(X_q_u16[b0:b1]).view(mx.bfloat16))
            act_q = nn.silu(layer.mlp.gate_proj(mn_q)) * layer.mlp.up_proj(mn_q)
            if use_qep:
                mn_b = layer_bf.post_attention_layernorm(mx.array(X_bf_u16[b0:b1]).view(mx.bfloat16))
                act_b = nn.silu(layer_bf.mlp.gate_proj(mn_b)) * layer_bf.mlp.up_proj(mn_b)
            else:
                act_b = None
            n_tok += accum_h_and_dc(H_mlp_dn, dC_mlp_dn, act_q, act_b)
        H_mlp_dn, dC_mlp_dn = finalize_h_dc(H_mlp_dn, dC_mlp_dn, n_tok)

        dn_full = pfx + "mlp.down_proj"
        wq, snr, _ = quant_store(quantizer, out_tensors, dn_full, raw[f"{dn_full}.weight"], H_mlp_dn, dC_mlp_dn, bit_plan[dn_full], base_seed + li * 31 + 12, **q_kw_post)
        layer.mlp.down_proj.weight = wq
        snrs.append(snr)
        mx.eval(layer.parameters())
        del H_mlp_dn, dC_mlp_dn

        # Propagate both streams through layer li MLP
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            hq = mx.array(X_q_u16[b0:b1]).view(mx.bfloat16)
            yq = hq + layer.mlp(layer.post_attention_layernorm(hq))
            mx.eval(yq)
            X_q_u16[b0:b1] = np.asarray(yq.view(mx.uint16))
            if use_qep:
                hb = mx.array(X_bf_u16[b0:b1]).view(mx.bfloat16)
                yb = hb + layer_bf.mlp(layer_bf.post_attention_layernorm(hb))
                mx.eval(yb)
                X_bf_u16[b0:b1] = np.asarray(yb.view(mx.uint16))

        tmp_sh = shard_path.with_suffix(".safetensors.tmp")
        save_file(out_tensors, tmp_sh)
        os.replace(tmp_sh, shard_path)
        kind = "GDN" if is_linear else "ATT"
        print(f"[L{li:02d}/{n_layers-1} {kind}] {time.monotonic()-t0:.1f}s mean_snr={np.mean(snrs):.2f}dB min_snr={min(snrs):.2f}dB", flush=True)
        del layer, layer_bf, raw, out_tensors
        mx.clear_cache()
        gc.collect()

    if args.max_layers > 0:
        print(f"[debug] stopped after {n_layers} layers in {time.monotonic()-t_start:.1f}s", flush=True)
        return

    head_shard = work_dir / "head_and_misc.safetensors"
    if not head_shard.is_file():
        print(f"[head] computing final norm Hessian and quantizing lm_head ({args.head_bits:g} bpw)...", flush=True)
        t_h = time.monotonic()
        norm_w = load_hf_tensor(args.bf16_dir, wm, "model.language_model.norm.weight")
        final_norm = nn.RMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps)
        final_norm.weight = torch_bf16_to_mx(norm_w) + 1.0
        mx.eval(final_norm.parameters())
        H_head = np.zeros((tcfg.hidden_size, tcfg.hidden_size), dtype=np.float64)
        dC_head = np.zeros_like(H_head) if use_qep else None
        n_tok_h = 0
        for b0 in range(0, args.rows, args.batch):
            b1 = min(args.rows, b0 + args.batch)
            xnq = final_norm(mx.array(X_q_u16[b0:b1]).view(mx.bfloat16))
            xnb = final_norm(mx.array(X_bf_u16[b0:b1]).view(mx.bfloat16)) if use_qep else None
            n_tok_h += accum_h_and_dc(H_head, dC_head, xnq, xnb)
        H_head, dC_head = finalize_h_dc(H_head, dC_head, n_tok_h)
        misc_out: Dict[str, torch.Tensor] = {}
        lm_w = load_hf_tensor(args.bf16_dir, wm, "lm_head.weight")
        q_kw_head = dict(q_kw, svh_gamma=0.0, fisher_s_out=None)
        _, snr_h, px_h = quant_store(quantizer, misc_out, "lm_head", lm_w, H_head, None, args.head_bits, base_seed + 9999, need_dequant=False, **q_kw_head)
        print(f"[head] lm_head {args.head_bits}bpw: {time.monotonic()-t_h:.1f}s snr={snr_h:.2f}dB px={px_h:.5f}", flush=True)

        misc_out["model.language_model.embed_tokens.weight"] = load_hf_tensor(args.bf16_dir, wm, "model.language_model.embed_tokens.weight").contiguous()
        misc_out["model.language_model.norm.weight"] = norm_w.contiguous()
        by_sh: Dict[str, List[str]] = {}
        for k in sorted(k for k in wm if k.startswith("model.visual.")):
            by_sh.setdefault(wm[k], []).append(k)
        for sh, ks in sorted(by_sh.items()):
            with safe_open(args.bf16_dir / sh, framework="pt") as f:
                for k in ks:
                    misc_out[k] = f.get_tensor(k).contiguous()
        for k in sorted(k for k in wm if k.startswith("mtp.")):
            t = load_hf_tensor(args.bf16_dir, wm, k)
            if t.ndim == 2 and t.shape[0] % 128 == 0 and t.shape[1] % 128 == 0 and k.endswith(".weight"):
                base = k[: -len(".weight")]
                quant_store(quantizer, misc_out, base, t, None, None, args.mtp_bits, base_seed + 11000 + len(misc_out), need_dequant=False, codebooks=cbs)
            else:
                misc_out[k] = t.contiguous()
        tmp_h = head_shard.with_suffix(".safetensors.tmp")
        save_file(misc_out, tmp_h)
        os.replace(tmp_h, head_shard)
        del misc_out, H_head, dC_head
        gc.collect()

    print("[pack] assembling final safetensors shards...", flush=True)
    out_wm: Dict[str, str] = {}
    shard_sources = [work_dir / f"layer_{li:02d}.safetensors" for li in range(n_layers)] + [head_shard]
    max_shard_bytes = 8 * (1 << 30)
    cur_tensors: Dict[str, torch.Tensor] = {}
    cur_bytes, shard_idx = 0, 0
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
        cur_tensors, cur_bytes = {}, 0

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

    total_shards, total_bytes = len(shard_files), 0
    for i, (old_name, keys) in enumerate(shard_files, 1):
        new_name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        os.replace(args.out_dir / old_name, args.out_dir / new_name)
        total_bytes += (args.out_dir / new_name).stat().st_size
        for k in keys:
            out_wm[k] = new_name

    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_wm}, indent=2) + "\n"
    )
    eff_bits = round(float(args.target_bpw if args.target_bpw is not None else args.bits), 3)
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "version": "1.5.0-tf-metal-qep",
        "bits": eff_bits,
        "head_bits": args.head_bits,
        "calibration": {"rows": args.rows, "cols": args.cols, "mix": args.calib_mix},
        "out_scales": "always",
        "codebook": args.codebook,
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
    print(f"[done] {len(out_wm)} tensors across {total_shards} shards ({total_bytes/(1<<30):.2f} GiB) in {(time.monotonic()-t_start)/60:.1f} min -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
