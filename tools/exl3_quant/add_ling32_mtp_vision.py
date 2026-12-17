#!/usr/bin/env python3
"""Append Ling-3.2-flash Layer 72 (MTP) EXL3 4.00 bpw (mul1) + BF16 vision tower shards to an existing EXL3 checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.bridge import Exl3MetalQuantizer
from tools.exl3_quant.convert_ling32_streaming import DEFAULT_EXL3_LIB, ShardedReader


def atomic_save(tensors: Dict[str, torch.Tensor], dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--exl3-lib", default=str(DEFAULT_EXL3_LIB))
    ap.add_argument("--bits", type=float, default=4.0)
    ap.add_argument("--codebook", default="mul1", choices=["mul1", "mcg"])
    ap.add_argument("--batch-experts", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0x5446_4558_4C33_0001)
    args = ap.parse_args()

    src_dir = Path(args.source)
    out_dir = Path(args.output)
    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg["text_config"]
    hidden = int(tc["hidden_size"])
    moe_inter = int(tc["moe_intermediate_size"])
    num_experts = int(tc["num_experts"])

    reader = ShardedReader(src_dir, max_open=4)

    # 1. Copy BF16 vision tower + projector into vision.safetensors
    vis_dst = out_dir / "vision.safetensors"
    if not vis_dst.is_file():
        t0 = time.monotonic()
        vis_keys = sorted(
            k for k in reader.weight_map
            if (k.startswith("model.visual.") or k.startswith("linear_proj.")) and not k.endswith(".weight_scale_inv")
        )
        vis_tensors: Dict[str, torch.Tensor] = {}
        for k in vis_keys:
            if k.endswith(".weight") and reader.contains(k[:-7] + ".weight_scale_inv"):
                vis_tensors[k] = reader.get_linear_bf16(k[:-7]).contiguous()
            else:
                t = reader.get_raw(k)
                vis_tensors[k] = (t.to(torch.bfloat16) if t.dtype == torch.float32 and t.ndim >= 2 else t).contiguous()
        atomic_save(vis_tensors, vis_dst)
        print(f"[vision] wrote {len(vis_tensors)} tensors ({vis_dst.stat().st_size / (1<<20):.1f} MiB) in {time.monotonic()-t0:.1f}s", flush=True)
        del vis_tensors
    else:
        print(f"[vision] already exists: {vis_dst.name}", flush=True)

    # 2. Emit Layer 72 (MTP) BF16/FP32 backbone
    li = 72
    p = f"model.layers.{li}."
    bb_dst = out_dir / f"backbone-L{li:02d}.safetensors"
    if not bb_dst.is_file():
        t0 = time.monotonic()
        bb_tensors: Dict[str, torch.Tensor] = {
            p + "enorm.weight": reader.get_raw(p + "enorm.weight").to(torch.bfloat16).contiguous(),
            p + "hnorm.weight": reader.get_raw(p + "hnorm.weight").to(torch.bfloat16).contiguous(),
            p + "eh_proj.weight": reader.get_linear_bf16(p + "eh_proj").contiguous(),
            p + "input_layernorm.weight": reader.get_raw(p + "input_layernorm.weight").to(torch.bfloat16).contiguous(),
            p + "post_attention_layernorm.weight": reader.get_raw(p + "post_attention_layernorm.weight").to(torch.bfloat16).contiguous(),
            p + "final_layernorm.weight": reader.get_raw(p + "final_layernorm.weight").to(torch.bfloat16).contiguous(),
            p + "attention.q_a_layernorm.weight": reader.get_raw(p + "attention.q_a_layernorm.weight").to(torch.bfloat16).contiguous(),
            p + "attention.kv_a_layernorm.weight": reader.get_raw(p + "attention.kv_a_layernorm.weight").to(torch.bfloat16).contiguous(),
            p + "attention.q_a_proj.weight": reader.get_linear_bf16(p + "attention.q_a_proj").contiguous(),
            p + "attention.q_b_proj.weight": reader.get_linear_bf16(p + "attention.q_b_proj").contiguous(),
            p + "attention.kv_a_proj_with_mqa.weight": reader.get_linear_bf16(p + "attention.kv_a_proj_with_mqa").contiguous(),
            p + "attention.kv_b_proj.weight": reader.get_linear_bf16(p + "attention.kv_b_proj").contiguous(),
            p + "attention.g_proj.weight": reader.get_linear_bf16(p + "attention.g_proj").contiguous(),
            p + "attention.dense.weight": reader.get_linear_bf16(p + "attention.dense").contiguous(),
            p + "mlp.gate.weight": reader.get_linear_bf16(p + "mlp.gate").contiguous(),
            p + "mlp.gate.expert_bias": reader.get_raw(p + "mlp.gate.expert_bias").to(torch.float32).contiguous(),
            p + "mlp.shared_experts.gate_proj.weight": reader.get_linear_bf16(p + "mlp.shared_experts.gate_proj").contiguous(),
            p + "mlp.shared_experts.up_proj.weight": reader.get_linear_bf16(p + "mlp.shared_experts.up_proj").contiguous(),
            p + "mlp.shared_experts.down_proj.weight": reader.get_linear_bf16(p + "mlp.shared_experts.down_proj").contiguous(),
        }
        atomic_save(bb_tensors, bb_dst)
        print(f"[L72 backbone] wrote {len(bb_tensors)} tensors ({bb_dst.stat().st_size / (1<<20):.1f} MiB) in {time.monotonic()-t0:.1f}s", flush=True)
        del bb_tensors
    else:
        print(f"[L72 backbone] already exists: {bb_dst.name}", flush=True)

    # 3. Quantize Layer 72's 512 routed experts to EXL3 4.00 bpw (mul1) on Metal
    ex_dst = out_dir / f"experts-L{li:02d}.safetensors"
    if not ex_dst.is_file():
        t0 = time.monotonic()
        quantizer = Exl3MetalQuantizer(lib_path=Path(args.exl3_lib))
        mul1_val = struct.unpack("<i", struct.pack("<I", 0x83DCD12D))[0]
        mcg_val = struct.unpack("<i", struct.pack("<I", 0xCBAC1FED))[0]
        marker_name = "mul1" if args.codebook == "mul1" else "mcg"
        marker_val = mul1_val if args.codebook == "mul1" else mcg_val

        mp = p + "mlp."
        tiles_inter = moe_inter // 16
        exp_tensors: Dict[str, torch.Tensor] = {}
        gu_snrs = []
        dn_snrs = []

        for e0 in range(0, num_experts, args.batch_experts):
            e1 = min(num_experts, e0 + args.batch_experts)
            cnt_e = e1 - e0
            w_batch = np.empty((cnt_e * 2 * moe_inter, hidden), dtype=np.float32)
            for j, e in enumerate(range(e0, e1)):
                ep = f"{mp}experts.{e}."
                w_batch[(2 * j) * moe_inter : (2 * j + 1) * moe_inter] = reader.get_linear_f32_cpu(ep + "gate_proj")
                w_batch[(2 * j + 1) * moe_inter : (2 * j + 2) * moe_inter] = reader.get_linear_f32_cpu(ep + "up_proj")

            qt_gu = quantizer.quantize_layer(
                w_batch,
                hessian=None,
                bits=args.bits,
                codebook=args.codebook,
                transpose_nk=True,
                out_scales=True,
                refit_svh=True,
                fast_sram=True,
                seed=args.seed + li * 1009 + e0,
                return_weight_q=False,
            )
            del w_batch
            gu_snrs.append(qt_gu.stats.snr_db)
            trellis_all = np.frombuffer(qt_gu.trellis_bytes, dtype=np.int16).reshape(qt_gu.trellis_shape)
            suh_t = torch.from_numpy(np.frombuffer(qt_gu.suh_bytes, dtype=np.float16).copy())
            svh_all = np.frombuffer(qt_gu.svh_bytes, dtype=np.float16)

            for j, e in enumerate(range(e0, e1)):
                ep = f"{mp}experts.{e}."
                for p_idx, pname in enumerate(("gate_proj", "up_proj")):
                    slot = 2 * j + p_idx
                    t_lo, t_hi = slot * tiles_inter, (slot + 1) * tiles_inter
                    c_lo, c_hi = slot * moe_inter, (slot + 1) * moe_inter
                    stem = ep + pname
                    exp_tensors[stem + ".trellis"] = torch.from_numpy(np.array(trellis_all[:, t_lo:t_hi, :], copy=True))
                    exp_tensors[stem + ".suh"] = suh_t.clone()
                    exp_tensors[stem + ".svh"] = torch.from_numpy(np.array(svh_all[c_lo:c_hi], copy=True))
                    exp_tensors[stem + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)

                # Batch down_proj per expert (or stack batch_experts down_projs too!)
            del qt_gu, trellis_all, suh_t, svh_all

            # Also batch down_proj [cnt_e * hidden, moe_inter] in 1 single Metal dispatch (16x faster!)
            w_dn_batch = np.empty((cnt_e * hidden, moe_inter), dtype=np.float32)
            for j, e in enumerate(range(e0, e1)):
                ep = f"{mp}experts.{e}."
                w_dn_batch[j * hidden : (j + 1) * hidden] = reader.get_linear_f32_cpu(ep + "down_proj")
            qt_dn = quantizer.quantize_layer(
                w_dn_batch,
                hessian=None,
                bits=args.bits,
                codebook=args.codebook,
                transpose_nk=True,
                out_scales=True,
                refit_svh=True,
                fast_sram=True,
                seed=args.seed + li * 1009 + 500 + e0,
                return_weight_q=False,
            )
            del w_dn_batch
            dn_snrs.append(qt_dn.stats.snr_db)
            trellis_d = np.frombuffer(qt_dn.trellis_bytes, dtype=np.int16).reshape(qt_dn.trellis_shape)
            suh_d = torch.from_numpy(np.frombuffer(qt_dn.suh_bytes, dtype=np.float16).copy())
            svh_d = np.frombuffer(qt_dn.svh_bytes, dtype=np.float16)
            tiles_h = hidden // 16
            for j, e in enumerate(range(e0, e1)):
                stem_d = f"{mp}experts.{e}.down_proj"
                t_lo, t_hi = j * tiles_h, (j + 1) * tiles_h
                c_lo, c_hi = j * hidden, (j + 1) * hidden
                exp_tensors[stem_d + ".trellis"] = torch.from_numpy(np.array(trellis_d[:, t_lo:t_hi, :], copy=True))
                exp_tensors[stem_d + ".suh"] = suh_d.clone()
                exp_tensors[stem_d + ".svh"] = torch.from_numpy(np.array(svh_d[c_lo:c_hi], copy=True))
                exp_tensors[stem_d + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)
            del qt_dn, trellis_d, suh_d, svh_d
            if (e1 % 128) == 0 or e1 == num_experts:
                print(f"[L72 experts] {e1}/{num_experts} | gu={np.mean(gu_snrs):.2f}dB dn={np.mean(dn_snrs):.2f}dB | {time.monotonic()-t0:.1f}s", flush=True)

        atomic_save(exp_tensors, ex_dst)
        quantizer.close()
        print(f"[L72 experts] wrote {len(exp_tensors)} tensors ({ex_dst.stat().st_size / (1<<30):.2f} GiB) in {time.monotonic()-t0:.1f}s", flush=True)
        del exp_tensors
    else:
        print(f"[L72 experts] already exists: {ex_dst.name}", flush=True)

    # 4. Rebuild model.safetensors.index.json cleanly
    weight_map: Dict[str, str] = {}
    total_bytes = 0
    shard_files = sorted(p for p in out_dir.glob("*.safetensors") if not p.name.endswith(".tmp"))
    for sf in shard_files:
        total_bytes += sf.stat().st_size
        with safe_open(sf, framework="pt") as f:
            for k in f.keys():
                if k in weight_map:
                    raise RuntimeError(f"Duplicate tensor key {k} across shards")
                weight_map[k] = sf.name
    idx_tmp = out_dir / "model.safetensors.index.json.tmp"
    idx_tmp.write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n")
    os.replace(idx_tmp, out_dir / "model.safetensors.index.json")
    reader.close()
    print(f"DONE! {len(shard_files)} shards, {len(weight_map):,} tensors, {total_bytes / (1<<30):.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
