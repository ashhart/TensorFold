#!/usr/bin/env python3
"""Native Metal EXL3 converter for Qwen4-35B-A3B (stock EXL3 format, Metal 4 NAX ready).

Supports:
  - Standard uniform or sensitivity-weighted mixed-BPW per-layer/per-expert allocation (`--target-bpw`).
  - Effective-rank adaptive Empirical Bayes shrinkage on per-expert H_down (`--adaptive-eb`), rescuing
    starved experts without smearing hot specialized coding experts.
  - Optimal trace-scaled ridge on H_gate_up (`--lam-gu-eye`), BF16-invariant SwiGLU channel balancing
    (`--swiglu-balance`), Hessian-salience suh balancing (`--suh-alpha`), 2-pass monotonic svh+LDLQ
    refinement (`--refine-pass`), and per-tensor codebook auto-selection (`--auto-codebook`).
  - Verbatim BF16 PLE (`--ple bf16`) or per-tensor FP8 E4M3 PLE (`--ple fp8`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.block_finetune import finetune_linear_scales
from tools.exl3_quant.bridge import CODEBOOK_MARKERS, Exl3MetalQuantizer
from tools.exl3_quant.budget import LayerSpec, plan_weighted_mixed_bpw
from tools.exl3_quant.moe_shrink import shrink_moe_down_hessians
from tools.exl3_quant.quant_helpers import (
    adaptive_eb_shrink_hessians,
    compute_swiglu_scales,
    quantize_best,
)


def codebook_marker(codebook: str) -> Optional[Tuple[str, torch.Tensor]]:
    """Return (suffix, i32_tensor) for safetensors codebook identification, or None for inst3."""
    cb = codebook.lower()
    if cb not in CODEBOOK_MARKERS:
        raise ValueError(f"Unsupported codebook {codebook!r}; expected one of {tuple(CODEBOOK_MARKERS)}")
    info = CODEBOOK_MARKERS[cb]
    if info is None:
        return None
    suffix, u32_val = info
    i32_val = struct.unpack("<i", struct.pack("<I", u32_val))[0]
    return suffix, torch.tensor(i32_val, dtype=torch.int32)


def shard_matches_codebook(keys: Sequence[str], codebook: str, expected_projs: int) -> bool:
    """Validate an existing resumed expert shard has exact tensor count and matching codebook markers."""
    cb = codebook.lower()
    trel = sum(1 for k in keys if k.endswith(".trellis"))
    if trel != expected_projs:
        return False
    if cb == "inst3":
        return not any(k.endswith(".mul1") or k.endswith(".mcg") for k in keys)
    if cb == "auto":
        return sum(1 for k in keys if k.endswith(".mul1") or k.endswith(".mcg")) == expected_projs
    return sum(1 for k in keys if k.endswith(f".{cb}")) == expected_projs


def load_gate_up_hessian(hess_dir: Path, layer: int) -> np.ndarray:
    path = hess_dir / f"layer_{layer:02d}_gate_up.h.bin"
    raw = path.read_bytes()
    magic, k, _n = struct.unpack_from("<8sIQ", raw, 0)
    if magic != b"TFEXL3H1":
        raise ValueError(f"Bad Hessian magic in {path}: {magic!r}")
    return np.frombuffer(raw, dtype=np.float64, offset=20).reshape(k, k).copy()


def load_down_hessians(hess_dir: Path, layer: int, num_experts: int, inter: int) -> np.ndarray:
    path = hess_dir / f"layer_{layer:02d}_down.bin"
    return np.fromfile(path, dtype=np.float64).reshape(num_experts, inter, inter)


def _emit_marker(tensors: Dict[str, torch.Tensor], pfx: str, codebook: str) -> None:
    mk = codebook_marker(codebook)
    if mk is not None:
        tensors[f"{pfx}.{mk[0]}"] = mk[1].clone()


def _load_optional_act(path: Path, k: int) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.ascontiguousarray(np.load(path), dtype=np.float32)
    if arr.ndim < 1 or int(arr.shape[-1]) != int(k) or arr.size == 0:
        return None
    return arr.reshape(-1, int(k))


def plan_layer_bits(
    hess_dir: Path,
    start_layer: int,
    end_layer: int,
    target_bpw: float,
    codebook: str = "mul1",
    min_bpw: float = 3.0,
    max_bpw: float = 5.0,
) -> Dict[int, Tuple[float, float]]:
    """Plan per-layer (gu_bits, dn_bits) hitting target_bpw using Hessian trace energy + layer depth."""
    specs: List[LayerSpec] = []
    sens: Dict[str, float] = {}
    n_layers = end_layer - start_layer
    for li in range(start_layer, end_layer):
        h_gu = load_gate_up_hessian(hess_dir, li)
        tr_gu = max(float(np.trace(h_gu)) / float(h_gu.shape[0]), 1e-6)
        depth_w = 1.85 if (li <= 2 or li >= end_layer - 3) else (1.35 if (li <= 5 or li >= end_layer - 6) else 1.0)
        gu_name = f"layers.{li}.gate_up"
        dn_name = f"layers.{li}.down"
        # 256 experts x (2*512 x 2048) for gate_up, 256 x (2048 x 512) for down.
        specs.append(LayerSpec(name=gu_name, k=2048, n=256 * 1024, role="expert"))
        specs.append(LayerSpec(name=dn_name, k=512, n=256 * 2048, role="expert"))
        sens[gu_name] = depth_w * (tr_gu ** 0.15) * 0.90
        sens[dn_name] = depth_w * (tr_gu ** 0.15) * 1.40
    plan = plan_weighted_mixed_bpw(
        specs, target_bpw=target_bpw, sensitivities=sens, codebook=codebook,
        min_bpw=min_bpw, max_bpw=max_bpw, num_layers=n_layers,
    )
    return {li: (plan[f"layers.{li}.gate_up"], plan[f"layers.{li}.down"]) for li in range(start_layer, end_layer)}


def quantize_layer_experts(
    quantizer: Exl3MetalQuantizer,
    bf16_dir: Path,
    bf_wm: Dict[str, str],
    hess_dir: Path,
    out_dir: Path,
    layer: int,
    gu_bits: float = 4.0,
    dn_bits: float = 4.0,
    bits: Optional[float] = None,
    codebook: str = "mul1",
    auto_codebook: bool = False,
    adaptive_eb: bool = False,
    reff_pivot: float = 24.0,
    min_lam_mean: float = 0.08,
    max_lam_mean: float = 0.80,
    lam_eye_base: float = 0.08,
    lam_eye_scale: float = 0.18,
    lam_gu_eye: float = 0.0,
    swiglu_balance: bool = False,
    gu_suh_alpha: float = 0.0,
    dn_suh_alpha: float = 0.0,
    refine_pass: bool = False,
    per_group_g: bool = False,
    intra_tile_weights: bool = False,
    block_actorder: bool = False,
    batch_experts: int = 16,
    batch_down: int = 16,
    fast_sram: bool = True,
    seed: int = 0x5446_4558_4C33_0001,
    finetune_scales: bool = False,
    finetune_steps: int = 30,
    moe_shrink_tau: float = 0.0,
    moe_shrink_sigma_reg: float = 0.025,
) -> Tuple[str, List[str], Dict[str, float]]:
    if bits is not None:
        gu_bits = float(bits)
        dn_bits = float(bits)
    cb = codebook.lower()
    shard_name = f"experts-L{layer:02d}.safetensors"
    shard_path = out_dir / shard_name
    base_prefix = f"model.language_model.layers.{layer}.mlp.experts"
    gu_key = f"{base_prefix}.gate_up_proj"
    dn_key = f"{base_prefix}.down_proj"

    if shard_path.is_file():
        with safe_open(bf16_dir / bf_wm[gu_key], framework="pt") as bf:
            expected_experts = int(bf.get_slice(gu_key).get_shape()[0])
        with safe_open(shard_path, framework="pt") as f:
            keys = list(f.keys())
            other_bits = any(f.get_slice(k).get_shape()[-1] != round(16 * (dn_bits if ".down_proj." in k else gu_bits))
                             for k in keys if k.endswith(".trellis"))
        if not other_bits and shard_matches_codebook(keys, "auto" if auto_codebook else cb, expected_experts * 3):
            print(f"[L{layer:02d}] resuming from existing {shard_name} ({len(keys)} tensors)", flush=True)
            return shard_name, keys, {"resumed": 1.0}

    t0 = time.monotonic()
    with safe_open(bf16_dir / bf_wm[gu_key], framework="pt") as f:
        gu_all = f.get_tensor(gu_key).float().numpy()
    with safe_open(bf16_dir / bf_wm[dn_key], framework="pt") as f:
        dn_all = f.get_tensor(dn_key).float().numpy()

    num_experts, two_inter, hidden = gu_all.shape
    inter = two_inter // 2
    assert dn_all.shape == (num_experts, hidden, inter)
    assert inter % 128 == 0 and hidden % 128 == 0

    h_gu = load_gate_up_hessian(hess_dir, layer)
    if lam_gu_eye > 0.0:
        tr_gu = max(float(np.trace(h_gu)) / float(hidden), 1e-12)
        h_gu = h_gu + lam_gu_eye * tr_gu * np.eye(hidden, dtype=np.float64)

    h_dn_all = load_down_hessians(hess_dir, layer, num_experts, inter)
    eb_stats: Dict[str, float] = {}
    if moe_shrink_tau > 0.0:
        cnt_path = hess_dir / f"layer_{layer:02d}_down_counts.npy"
        dn_counts = np.load(cnt_path).astype(int).tolist() if cnt_path.is_file() else None
        h_dn_all, eb_stats = shrink_moe_down_hessians(
            h_dn_all, n_samples=dn_counts, tau=moe_shrink_tau, sigma_reg=moe_shrink_sigma_reg,
        )
    elif adaptive_eb:
        h_dn_all, eb_stats = adaptive_eb_shrink_hessians(
            h_dn_all, reff_pivot=reff_pivot, min_lam_mean=min_lam_mean,
            max_lam_mean=max_lam_mean, lam_eye_base=lam_eye_base, lam_eye_scale=lam_eye_scale,
        )

    if swiglu_balance:
        for e in range(num_experts):
            s = compute_swiglu_scales(dn_all[e], h_dn_all[e])
            gu_all[e, inter:, :] = (gu_all[e, inter:, :].astype(np.float64) * s[:, None]).astype(np.float32)
            dn_all[e] = (dn_all[e].astype(np.float64) / s[None, :]).astype(np.float32)
            h_dn_all[e] = (s[:, None] * h_dn_all[e]) * s[None, :]

    cbs = ("mul1", "mcg") if auto_codebook else (cb,)
    tensors: Dict[str, torch.Tensor] = {}
    gu_snrs: List[float] = []
    gu_proxies: List[float] = []
    dn_snrs: List[float] = []
    dn_proxies: List[float] = []

    tiles_inter = inter // 16
    gu_ref = np.ascontiguousarray(gu_all[0].reshape(two_inter, hidden), dtype=np.float32)
    h_gu_f32 = np.ascontiguousarray(h_gu, dtype=np.float32)
    x_gu = (
        _load_optional_act(hess_dir / f"layer_{layer:02d}_gate_up.x.npy", hidden)
        if (finetune_scales and finetune_steps > 0) else None
    )
    need_gu_wq = x_gu is not None
    with quantizer.prepare_hessian(
        h_gu_f32, hidden, ref_weight=gu_ref, bits=gu_bits, codebook=cb, transpose_nk=True,
        out_scales=True, seed=seed + layer * 1009, suh_alpha=gu_suh_alpha,
        intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
    ) as prep_gu:
        for e0 in range(0, num_experts, batch_experts):
            e1 = min(num_experts, e0 + batch_experts)
            cnt = e1 - e0
            w_batch = np.ascontiguousarray(gu_all[e0:e1].reshape(cnt * two_inter, hidden), dtype=np.float32)
            if not auto_codebook:
                qt = quantizer.quantize_prepared(
                    prep_gu, w_batch, bits=gu_bits, codebook=cb, transpose_nk=True, out_scales=True,
                    refit_svh=True, seed=seed + layer * 1009 + e0, fast_sram=fast_sram,
                    return_weight_q=need_gu_wq, refine_pass=refine_pass, per_group_g=per_group_g,
                    intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
                )
            else:
                qt = quantize_best(
                    quantizer, w_batch, h_gu_f32, bits=gu_bits, codebooks=cbs, seeds=(seed + layer * 1009 + e0,),
                    transpose_nk=True, out_scales=True, refit_svh=True, fast_sram=fast_sram,
                    return_weight_q=need_gu_wq, suh_alpha=gu_suh_alpha, refine_pass=refine_pass,
                    per_group_g=per_group_g, intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
                )
            gu_snrs.append(qt.stats.snr_db)
            gu_proxies.append(qt.stats.proxy_err)
            suh_base = np.ascontiguousarray(qt.suh, dtype=np.float16)
            for i in range(cnt):
                e = e0 + i
                for part_idx, part_name in ((0, "gate_proj"), (1, "up_proj")):
                    slot = 2 * i + part_idx
                    t_slice = np.ascontiguousarray(qt.trellis[:, slot * tiles_inter : (slot + 1) * tiles_inter, :], dtype=np.int16)
                    svh_slice = np.ascontiguousarray(qt.svh[slot * inter : (slot + 1) * inter], dtype=np.float16)
                    suh_out = suh_base
                    if x_gu is not None and qt.weight_q is not None:
                        w_orig_part = gu_all[e, part_idx * inter : (part_idx + 1) * inter, :]
                        w_hat_part = qt.weight_q[slot * inter : (slot + 1) * inter, :]
                        suh_ft, svh_ft, _, rep = finetune_linear_scales(
                            w_hat_part, suh_base, svh_slice, x_gu, x_gu @ w_orig_part.T, steps=finetune_steps
                        )
                        if rep.accepted:
                            suh_out = np.ascontiguousarray(suh_ft, dtype=np.float16)
                            svh_slice = np.ascontiguousarray(svh_ft, dtype=np.float16)
                    pfx = f"{base_prefix}.{e}.{part_name}"
                    tensors[f"{pfx}.trellis"] = torch.from_numpy(t_slice)
                    tensors[f"{pfx}.suh"] = torch.from_numpy(suh_out.copy())
                    tensors[f"{pfx}.svh"] = torch.from_numpy(svh_slice)
                    _emit_marker(tensors, pfx, qt.codebook)

    t_gu = time.monotonic() - t0
    t_dn0 = time.monotonic()
    if batch_down > 1 and not auto_codebook:
        for e0 in range(0, num_experts, batch_down):
            e1 = min(num_experts, e0 + batch_down)
            ws = [np.ascontiguousarray(dn_all[e], dtype=np.float32) for e in range(e0, e1)]
            hs = [np.ascontiguousarray(h_dn_all[e], dtype=np.float32) for e in range(e0, e1)]
            x_dns = [
                _load_optional_act(hess_dir / f"layer_{layer:02d}_down_{e}.x.npy", inter)
                if (finetune_scales and finetune_steps > 0) else None
                for e in range(e0, e1)
            ]
            need_dn_wq = any(x is not None for x in x_dns)
            qts = quantizer.quantize_batch(
                ws, hessians=hs, bits=dn_bits, codebook=cb, transpose_nk=True, out_scales=True,
                refit_svh=True, seed=seed + layer * 1009 + 500 + e0, fast_sram=fast_sram,
                return_weight_q=need_dn_wq, refine_pass=refine_pass,
                suh_alpha=dn_suh_alpha, per_group_g=per_group_g,
                intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
            )
            for e, qt, x_dn in zip(range(e0, e1), qts, x_dns):
                suh_out = np.ascontiguousarray(qt.suh, dtype=np.float16)
                svh_out = np.ascontiguousarray(qt.svh, dtype=np.float16)
                if x_dn is not None and qt.weight_q is not None:
                    suh_ft, svh_ft, _, rep = finetune_linear_scales(
                        qt.weight_q, suh_out, svh_out, x_dn, x_dn @ dn_all[e].T, steps=finetune_steps
                    )
                    if rep.accepted:
                        suh_out = np.ascontiguousarray(suh_ft, dtype=np.float16)
                        svh_out = np.ascontiguousarray(svh_ft, dtype=np.float16)
                dn_snrs.append(qt.stats.snr_db)
                dn_proxies.append(qt.stats.proxy_err)
                pfx = f"{base_prefix}.{e}.down_proj"
                tensors[f"{pfx}.trellis"] = torch.from_numpy(np.ascontiguousarray(qt.trellis, dtype=np.int16))
                tensors[f"{pfx}.suh"] = torch.from_numpy(suh_out)
                tensors[f"{pfx}.svh"] = torch.from_numpy(svh_out)
                _emit_marker(tensors, pfx, qt.codebook)
    else:
        for e in range(num_experts):
            w_dn = np.ascontiguousarray(dn_all[e], dtype=np.float32)
            h_dn_f32 = np.ascontiguousarray(h_dn_all[e], dtype=np.float32)
            x_dn = (
                _load_optional_act(hess_dir / f"layer_{layer:02d}_down_{e}.x.npy", inter)
                if (finetune_scales and finetune_steps > 0) else None
            )
            qt = quantize_best(
                quantizer, w_dn, h_dn_f32, bits=dn_bits, codebooks=cbs, seeds=(seed + layer * 1009 + 500 + e,),
                transpose_nk=True, out_scales=True, refit_svh=True, fast_sram=fast_sram,
                return_weight_q=(x_dn is not None), suh_alpha=dn_suh_alpha, refine_pass=refine_pass,
                per_group_g=per_group_g, intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
            )
            suh_out = np.ascontiguousarray(qt.suh, dtype=np.float16)
            svh_out = np.ascontiguousarray(qt.svh, dtype=np.float16)
            if x_dn is not None and qt.weight_q is not None:
                suh_ft, svh_ft, _, rep = finetune_linear_scales(
                    qt.weight_q, suh_out, svh_out, x_dn, x_dn @ dn_all[e].T, steps=finetune_steps
                )
                if rep.accepted:
                    suh_out = np.ascontiguousarray(suh_ft, dtype=np.float16)
                    svh_out = np.ascontiguousarray(svh_ft, dtype=np.float16)
            dn_snrs.append(qt.stats.snr_db)
            dn_proxies.append(qt.stats.proxy_err)
            pfx = f"{base_prefix}.{e}.down_proj"
            tensors[f"{pfx}.trellis"] = torch.from_numpy(np.ascontiguousarray(qt.trellis, dtype=np.int16))
            tensors[f"{pfx}.suh"] = torch.from_numpy(suh_out)
            tensors[f"{pfx}.svh"] = torch.from_numpy(svh_out)
            _emit_marker(tensors, pfx, qt.codebook)
    t_dn = time.monotonic() - t_dn0

    tmp_path = out_dir / (shard_name + ".tmp")
    save_file(tensors, tmp_path)
    os.replace(tmp_path, shard_path)
    dt = time.monotonic() - t0
    stats: Dict[str, float] = {
        "sec": round(dt, 2), "gu_sec": round(t_gu, 2), "dn_sec": round(t_dn, 2),
        "gu_bits": gu_bits, "dn_bits": dn_bits,
        "gu_snr": round(float(np.mean(gu_snrs)), 2), "gu_proxy": round(float(np.mean(gu_proxies)), 5),
        "dn_snr": round(float(np.mean(dn_snrs)), 2), "dn_proxy": round(float(np.mean(dn_proxies)), 5),
    }
    stats.update({k: round(v, 4) for k, v in eb_stats.items()})
    eb_str = (
        f" shrink_w={eb_stats['moe_shrink_w_avg']:.2f}" if "moe_shrink_w_avg" in eb_stats
        else (f" eb_lam={eb_stats['lam_mean_avg']:.2f}" if eb_stats else "")
    )
    print(
        f"[L{layer:02d}/39] {dt:.1f}s ({gu_bits:g}/{dn_bits:g}b{eb_str} "
        f"gu={t_gu:.1f}s snr={stats['gu_snr']:.2f}dB px={stats['gu_proxy']:.5f}, "
        f"dn={t_dn:.1f}s snr={stats['dn_snr']:.2f}dB px={stats['dn_proxy']:.5f}) -> {shard_name}",
        flush=True,
    )
    return shard_name, list(tensors.keys()), stats


def write_backbone_bf16(bf16_dir: Path, bf_wm: Dict[str, str], out_dir: Path) -> Dict[str, str]:
    out_name = "backbone-bf16.safetensors"
    out_path = out_dir / out_name
    backbone_keys = [
        k for k in sorted(bf_wm)
        if not (k.startswith("model.language_model.layers.") and ".mlp.experts." in k) and "ngram_embedding" not in k
    ]
    if out_path.is_file():
        with safe_open(out_path, framework="pt") as f:
            if len(f.keys()) == len(backbone_keys):
                print(f"[backbone] reusing existing {out_name} ({len(backbone_keys)} tensors)", flush=True)
                return {k: out_name for k in backbone_keys}
    t0 = time.monotonic()
    by_shard: Dict[str, List[str]] = {}
    for k in backbone_keys:
        by_shard.setdefault(bf_wm[k], []).append(k)
    bb: Dict[str, torch.Tensor] = {}
    for sh, keys in sorted(by_shard.items()):
        with safe_open(bf16_dir / sh, framework="pt") as f:
            for k in keys:
                bb[k] = f.get_tensor(k)
    tmp = out_dir / (out_name + ".tmp")
    save_file(bb, tmp)
    os.replace(tmp, out_path)
    print(f"[backbone] wrote {len(bb)} verbatim tensors to {out_name} in {time.monotonic()-t0:.1f}s", flush=True)
    return {k: out_name for k in backbone_keys}


def write_ple_bf16(bf16_dir: Path, bf_wm: Dict[str, str], out_dir: Path) -> Dict[str, str]:
    """Link or copy verbatim BF16 PLE ngram_embedding shards for zero-quantization PLE quality."""
    ng_keys = sorted(k for k in bf_wm if "ngram_embedding.shard_" in k)
    groups = [ng_keys[i : i + 26] for i in range(0, len(ng_keys), 26)]
    if all((out_dir / f"ple-bf16-{gi:02d}.safetensors").is_file() for gi in range(1, len(groups) + 1)):
        wm: Dict[str, str] = {}
        for gi in range(1, len(groups) + 1):
            fn = f"ple-bf16-{gi:02d}.safetensors"
            with safe_open(out_dir / fn, framework="pt") as f:
                for k in f.keys():
                    wm[k] = fn
        if len(wm) == len(ng_keys):
            print(f"[ple-bf16] reusing existing {len(groups)} BF16 PLE shards ({len(wm)} tensors)", flush=True)
            return wm
    t0 = time.monotonic()
    wm_ple: Dict[str, str] = {}
    for gi, grp in enumerate(groups, 1):
        out_name = f"ple-bf16-{gi:02d}.safetensors"
        tensors: Dict[str, torch.Tensor] = {}
        for k in grp:
            with safe_open(bf16_dir / bf_wm[k], framework="pt") as f:
                tensors[k] = f.get_tensor(k)
            wm_ple[k] = out_name
        tmp = out_dir / (out_name + ".tmp")
        save_file(tensors, tmp)
        os.replace(tmp, out_dir / out_name)
    print(f"[ple-bf16] wrote {len(ng_keys)} verbatim BF16 PLE shards in {time.monotonic()-t0:.1f}s", flush=True)
    return wm_ple


def quantize_ple_fp8(bf16_dir: Path, bf_wm: Dict[str, str], out_dir: Path) -> Dict[str, str]:
    ng_keys = sorted(k for k in bf_wm if "ngram_embedding.shard_" in k)
    assert len(ng_keys) == 128, f"expected 128 ngram shards, got {len(ng_keys)}"
    scale_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    groups = [ng_keys[i : i + 26] for i in range(0, len(ng_keys), 26)]
    if all((out_dir / f"ple-fp8-{gi:02d}.safetensors").is_file() for gi in range(1, len(groups) + 1)):
        wm: Dict[str, str] = {}
        for gi in range(1, len(groups) + 1):
            fn = f"ple-fp8-{gi:02d}.safetensors"
            with safe_open(out_dir / fn, framework="pt") as f:
                for k in f.keys():
                    wm[k] = fn
        if len(wm) == 129:
            print(f"[ple-fp8] reusing existing 5 FP8 PLE shards ({len(wm)} tensors)", flush=True)
            return wm
    t0 = time.monotonic()
    amax = 0.0
    by_shard: Dict[str, List[str]] = {}
    for k in ng_keys:
        by_shard.setdefault(bf_wm[k], []).append(k)
    for sh, keys in sorted(by_shard.items()):
        with safe_open(bf16_dir / sh, framework="pt") as f:
            for k in keys:
                m = float(f.get_tensor(k).abs().max().item())
                if m > amax:
                    amax = m
    scale = torch.tensor(amax / 448.0, dtype=torch.float32)
    inv_scale = 1.0 / float(scale.item())
    wm_ple: Dict[str, str] = {}
    for gi, grp in enumerate(groups, 1):
        out_name = f"ple-fp8-{gi:02d}.safetensors"
        tensors: Dict[str, torch.Tensor] = {}
        if gi == 1:
            tensors[scale_key] = scale
            wm_ple[scale_key] = out_name
        for k in grp:
            with safe_open(bf16_dir / bf_wm[k], framework="pt") as f:
                tensors[k] = (f.get_tensor(k).float() * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            wm_ple[k] = out_name
        tmp = out_dir / (out_name + ".tmp")
        save_file(tensors, tmp)
        os.replace(tmp, out_dir / out_name)
    print(f"[ple-fp8] quantized 128 PLE shards (amax={amax:.4f}) in {time.monotonic()-t0:.1f}s", flush=True)
    return wm_ple


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--hessian-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bits", type=float, default=4.0)
    ap.add_argument("--target-bpw", type=float, default=None, help="Sensitivity-weighted mixed-BPW target.")
    ap.add_argument("--min-bpw", type=float, default=3.0)
    ap.add_argument("--max-bpw", type=float, default=5.0)
    ap.add_argument("--codebook", choices=tuple(CODEBOOK_MARKERS.keys()), default="mul1")
    ap.add_argument("--auto-codebook", action="store_true", help="Pick lower proxy_err of mul1 vs mcg per tensor.")
    ap.add_argument("--adaptive-eb", action="store_true", help="Effective-rank adaptive EB shrinkage on H_down.")
    ap.add_argument("--moe-shrink-tau", type=float, default=0.0, help="Diagonal shrinkage prior tau on H_down (e.g. 8000).")
    ap.add_argument("--moe-shrink-sigma-reg", type=float, default=0.025, help="Trace ridge for --moe-shrink-tau.")
    ap.add_argument("--reff-pivot", type=float, default=24.0)
    ap.add_argument("--min-lam-mean", type=float, default=0.08)
    ap.add_argument("--max-lam-mean", type=float, default=0.80)
    ap.add_argument("--lam-eye-base", type=float, default=0.08)
    ap.add_argument("--lam-eye-scale", type=float, default=0.18)
    ap.add_argument("--lam-gu-eye", type=float, default=0.0)
    ap.add_argument("--swiglu-balance", action="store_true")
    ap.add_argument("--gu-suh-alpha", type=float, default=0.0, help="Hessian-salience suh exponent for gate/up.")
    ap.add_argument("--dn-suh-alpha", type=float, default=0.10, help="Hessian-salience suh exponent for down_proj.")
    ap.add_argument("--exact", action="store_true", help="Use exact 16-bit Viterbi instead of 12-bit fast SRAM.")
    ap.add_argument("--refine-pass", action="store_true")
    ap.add_argument("--per-group-g", action="store_true", help="Per-128-col-group g-scale search.")
    ap.add_argument("--intra-tile-weights", action="store_true", help="Cholesky diagonal intra-tile row weighting.")
    ap.add_argument("--block-actorder", action="store_true", help="128-row Hadamard-block actorder.")
    ap.add_argument("--finetune-scales", action="store_true", help="Post-quant Adam scale refinement when .x.npy exists.")
    ap.add_argument("--finetune-steps", type=int, default=30, help="Adam steps for --finetune-scales (default: 30).")
    ap.add_argument("--ple", choices=("fp8", "bf16"), default="fp8")
    ap.add_argument("--batch-experts", type=int, default=16)
    ap.add_argument("--batch-down", type=int, default=16, help="Concurrent batch size for down_proj experts.")
    ap.add_argument("--workspace-mib", type=int, default=2048)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=40)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bf_wm = json.loads((args.bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    bit_plan = (
        plan_layer_bits(args.hessian_dir, args.start_layer, args.end_layer, args.target_bpw, args.codebook, args.min_bpw, args.max_bpw)
        if args.target_bpw is not None else None
    )
    if bit_plan is not None:
        avg_b = float(np.mean([(2.0 * gu + dn) / 3.0 for gu, dn in bit_plan.values()]))
        print(f"[plan] mixed-bpw target={args.target_bpw:.2f} -> effective={avg_b:.3f} bpw", flush=True)

    new_wm: Dict[str, str] = {}
    all_stats: Dict[str, Dict[str, float]] = {}
    t_total = time.monotonic()

    with Exl3MetalQuantizer(workspace_mib=args.workspace_mib) as quantizer:
        for layer in range(args.start_layer, args.end_layer):
            gu_b, dn_b = bit_plan[layer] if bit_plan is not None else (args.bits, args.bits)
            sh, keys, st = quantize_layer_experts(
                quantizer, args.bf16_dir, bf_wm, args.hessian_dir, args.out_dir, layer,
                gu_bits=gu_b, dn_bits=dn_b, codebook=args.codebook, auto_codebook=args.auto_codebook,
                adaptive_eb=args.adaptive_eb, reff_pivot=args.reff_pivot, min_lam_mean=args.min_lam_mean,
                max_lam_mean=args.max_lam_mean, lam_eye_base=args.lam_eye_base, lam_eye_scale=args.lam_eye_scale,
                lam_gu_eye=args.lam_gu_eye, swiglu_balance=args.swiglu_balance,
                gu_suh_alpha=args.gu_suh_alpha, dn_suh_alpha=args.dn_suh_alpha,
                refine_pass=args.refine_pass, per_group_g=args.per_group_g,
                intra_tile_weights=args.intra_tile_weights, block_actorder=args.block_actorder,
                fast_sram=not args.exact, batch_experts=args.batch_experts, batch_down=args.batch_down,
                finetune_scales=args.finetune_scales, finetune_steps=args.finetune_steps,
                moe_shrink_tau=args.moe_shrink_tau, moe_shrink_sigma_reg=args.moe_shrink_sigma_reg,
            )
            for k in keys:
                new_wm[k] = sh
            all_stats[f"L{layer:02d}"] = st

    new_wm.update(write_backbone_bf16(args.bf16_dir, bf_wm, args.out_dir))
    new_wm.update(write_ple_bf16(args.bf16_dir, bf_wm, args.out_dir) if args.ple == "bf16" else quantize_ple_fp8(args.bf16_dir, bf_wm, args.out_dir))

    total_size = 0
    for fn in sorted(set(new_wm.values())):
        with open(args.out_dir / fn, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k, v in hdr.items():
            if k != "__metadata__":
                total_size += v["data_offsets"][1] - v["data_offsets"][0]

    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_wm}, indent=2, sort_keys=True) + "\n"
    )
    eff_bits = round(float(np.mean([(2.0 * gu + dn) / 3.0 for gu, dn in bit_plan.values()])), 3) if bit_plan else args.bits
    cfg = json.loads((args.bf16_dir / "config.json").read_text())
    cfg["quantization_config"] = {
        "quant_method": "exl3", "bits": eff_bits, "head_bits": 16,
        "out_scales": True, "codebook": args.codebook, "version": "0.2.0-tf-metal",
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    tok_compat = args.bf16_dir / "tokenizer-compat"
    if (tok_compat / "tokenizer.json").is_file():
        shutil.copy2(tok_compat / "tokenizer.json", args.out_dir / "tokenizer.json")
    for aux in (
        "chat_template.jinja", "tokenizer_config.json", "generation_config.json",
        "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
    ):
        src_aux = args.bf16_dir / aux
        if not src_aux.is_file() and (tok_compat / aux).is_file():
            src_aux = tok_compat / aux
        if src_aux.is_file():
            shutil.copy2(src_aux, args.out_dir / aux)

    (args.out_dir / "conversion_stats.json").write_text(json.dumps(all_stats, indent=2) + "\n")
    print(f"[DONE] {len(new_wm)} tensors, {total_size / 1e9:.2f} GB written to {args.out_dir} in {(time.monotonic()-t_total)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
