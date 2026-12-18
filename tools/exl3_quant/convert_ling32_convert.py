"""Layer-by-layer streaming Hessian-calibrated EXL3 conversion loop for Ling-3.2-flash."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from tools.exl3_quant.convert_ling32_helpers import (
    ShardedReader,
    atomic_save_safetensors,
    build_calibration_tokens,
    clamped_swiglu,
    forward_kda_mps,
    forward_mla_mps,
    rms_norm,
    route_ling,
)

def convert(args: argparse.Namespace) -> None:
    src_dir = Path(args.source)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir = out_dir / "_cal_state"
    state_dir.mkdir(exist_ok=True)

    cfg = json.loads((src_dir / "config.json").read_text())
    is_vl = "text_config" in cfg
    tc = cfg["text_config"] if is_vl else cfg
    num_layers = tc["num_hidden_layers"]
    hidden = tc["hidden_size"]
    dense_layers = tc["first_k_dense_replace"]
    group = tc["layer_group_size"]
    num_experts = tc["num_experts"]
    moe_inter = tc["moe_intermediate_size"]
    shared_n = tc.get("num_shared_experts")
    if shared_n is None:
        shared_n = 1 if tc.get("moe_shared_expert_intermediate_size") else 0
    shared_inter = shared_n * tc.get("moe_shared_expert_intermediate_size", moe_inter)
    vocab_size = tc["vocab_size"]
    eps = float(tc["rms_norm_eps"])
    exp_limits = tc.get("expert_swiglu_limit_list") or [0] * num_layers
    sh_limits = tc.get("share_expert_swiglu_limit_list") or [0] * num_layers

    device = torch.device("mps" if torch.backends.mps.is_available() and not args.cpu_cal else "cpu")
    print(f"Ling-3.2-flash streaming EXL3 converter: {num_layers}L H={hidden} E={num_experts} inter={moe_inter}", flush=True)
    print(f"  source={src_dir}\n  output={out_dir}\n  device={device} bits={args.bits} high_bits={args.high_bits} (L>={args.high_start}) codebook={args.codebook} batch_experts={args.batch_experts} tool_cal_frac={args.tool_cal_frac}", flush=True)

    reader = ShardedReader(src_dir, max_open=4)
    # Prefer bridge.py from the repo owning --exl3-lib (so v3 dylib loads v3 bridge_v3.py).
    lib_root = Path(args.exl3_lib).resolve().parents[2]
    if (lib_root / "tools" / "exl3_quant" / "bridge.py").is_file() and str(lib_root) not in sys.path:
        sys.path.insert(0, str(lib_root))
    from tools.exl3_quant.bridge import Exl3MetalQuantizer

    quantizer = Exl3MetalQuantizer(lib_path=args.exl3_lib, workspace_mib=args.workspace_mib)
    has_v3_batch = hasattr(quantizer, "prepare_hessian") and hasattr(quantizer, "quantize_batch_prepared") and hasattr(quantizer, "quantize_batch")
    print(
        f"  exl3_lib={quantizer.lib_path} v3_batch={has_v3_batch} fast_sram={args.fast_sram} "
        f"per_group_g={args.per_group_g} intra_tile={args.intra_tile_weights} "
        f"block_actorder={args.block_actorder} refine={args.refine_pass} ws={args.workspace_mib}MiB",
        flush=True,
    )

    # Copy tokenizer / chat / generation assets immediately
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json", "tokenization_bailing.py", "configuration_bailing_moe_v3_vl.py"):
        src_f = src_dir / fname
        if src_f.is_file() and not (out_dir / fname).exists():
            shutil.copy2(src_f, out_dir / fname)

    # Build or resume calibration input_ids
    cal_ids_path = state_dir / "cal_ids.pt"
    if cal_ids_path.is_file():
        cal_ids = torch.load(cal_ids_path, weights_only=True)
    else:
        cal_ids = build_calibration_tokens(src_dir, Path(args.cal_dir), args.cal_rows, args.cal_cols, vocab_size, tool_cal_frac=args.tool_cal_frac)
        torch.save(cal_ids, cal_ids_path)
    B, T = cal_ids.shape
    N_toks = B * T
    print(f"  calibration tokens: {B} x {T} = {N_toks:,} (avg {N_toks * tc['num_experts_per_tok'] / num_experts:.1f} toks/expert)", flush=True)

    # Save globals shard (embeddings + final norm + lm_head)
    globals_shard = out_dir / "backbone-globals.safetensors"
    if not globals_shard.is_file():
        print("[globals] writing word_embeddings, norm, lm_head...", flush=True)
        g_tensors = {
            "model.word_embeddings.weight": reader.get_raw("model.word_embeddings.weight").to(torch.bfloat16).contiguous(),
            "model.norm.weight": reader.get_raw("model.norm.weight").to(torch.bfloat16).contiguous(),
            "lm_head.weight": reader.get_linear_bf16("lm_head").contiguous(),
        }
        atomic_save_safetensors(g_tensors, globals_shard)
        del g_tensors

    # Find resume layer (highest completed layer that has saved hidden state)
    start_layer = 0
    x_cpu: Optional[torch.Tensor] = None
    for li in range(num_layers - 1, -1, -1):
        bb_ok = (out_dir / f"backbone-L{li:02d}.safetensors").is_file()
        ex_ok = (li < dense_layers) or (out_dir / f"experts-L{li:02d}.safetensors").is_file()
        st_path = state_dir / f"X_after_L{li:02d}.pt"
        if bb_ok and ex_ok and st_path.is_file():
            start_layer = li + 1
            x_cpu = torch.load(st_path, weights_only=True)
            print(f"[resume] resuming at layer {start_layer}/{num_layers} from {st_path.name}", flush=True)
            break

    if x_cpu is None:
        embed_w = reader.get_raw("model.word_embeddings.weight").to(torch.bfloat16)
        x_cpu = embed_w[cal_ids].contiguous()  # [B, T, H] bf16 (~512 MiB)
        del embed_w
        gc.collect()

    full_groups = (num_layers // group) * group
    mul1_val = struct.unpack("<i", struct.pack("<I", 0x83DCD12D))[0]
    mcg_val = struct.unpack("<i", struct.pack("<I", 0xCBAC1FED))[0]
    marker_name = "mul1" if args.codebook == "mul1" else ("mcg" if args.codebook == "mcg" else None)
    marker_val = mul1_val if args.codebook == "mul1" else mcg_val
    stats_path = out_dir / "quant_stats.jsonl"
    t_total = time.monotonic()

    end_layer = num_layers if args.end_layer <= 0 else min(num_layers, args.end_layer)
    for li in range(start_layer, end_layer):
        t0 = time.monotonic()
        is_mla = ((li + 1) % group == 0) or (li >= full_groups)
        is_moe = li >= dense_layers
        p = f"model.layers.{li}."

        # 1. Pre-attention norm + Attention (KDA or MLA)
        in_norm = reader.get_raw(p + "input_layernorm.weight").to(torch.bfloat16).contiguous()
        post_norm = reader.get_raw(p + "post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
        h_attn = rms_norm(x_cpu, in_norm, eps)
        if is_mla:
            delta_attn, attn_bb = forward_mla_mps(h_attn, reader, li, tc, device, micro_batch=args.micro_batch)
        else:
            delta_attn, attn_bb = forward_kda_mps(h_attn, reader, li, tc, device, micro_batch=args.micro_batch)
        x_cpu = (x_cpu.float() + delta_attn.float()).to(torch.bfloat16)
        del h_attn, delta_attn

        # 2. Post-attention norm + MLP / MoE
        h_mlp = rms_norm(x_cpu, post_norm, eps)
        h_flat = h_mlp.view(N_toks, hidden)  # [N_toks, H] bf16
        bb_tensors: Dict[str, torch.Tensor] = {
            p + "input_layernorm.weight": in_norm,
            p + "post_attention_layernorm.weight": post_norm,
        }
        bb_tensors.update(attn_bb)

        t_attn = time.monotonic() - t0

        if not is_moe:
            mp = p + "mlp."
            wg = reader.get_linear_bf16(mp + "gate_proj", device)
            wu = reader.get_linear_bf16(mp + "up_proj", device)
            wd = reader.get_linear_bf16(mp + "down_proj", device)
            y_flat = torch.empty_like(h_flat)
            chunk = 4096
            for r0 in range(0, N_toks, chunk):
                r1 = min(N_toks, r0 + chunk)
                hb = h_flat[r0:r1].to(device)
                act = clamped_swiglu(F.linear(hb, wg), F.linear(hb, wu), 0.0)
                y_flat[r0:r1] = F.linear(act, wd).cpu()
            x_cpu = (x_cpu.float() + y_flat.view(B, T, hidden).float()).to(torch.bfloat16)
            bb_tensors[mp + "gate_proj.weight"] = wg.cpu()
            bb_tensors[mp + "up_proj.weight"] = wu.cpu()
            bb_tensors[mp + "down_proj.weight"] = wd.cpu()
            atomic_save_safetensors(bb_tensors, out_dir / f"backbone-L{li:02d}.safetensors")
            del wg, wu, wd, y_flat, bb_tensors, h_mlp, h_flat
            print(f"[L{li:02d}/{num_layers-1}] {'MLA' if is_mla else 'KDA'} + Dense | {time.monotonic()-t0:.1f}s", flush=True)
        else:
            mp = p + "mlp."
            gate_w = reader.get_raw(mp + "gate.weight").to(torch.bfloat16).contiguous()
            bias = reader.get_raw(mp + "gate.expert_bias").float().contiguous() if tc.get("moe_router_enable_expert_bias", True) else None
            bb_tensors[mp + "gate.weight"] = gate_w
            if bias is not None:
                bb_tensors[mp + "gate.expert_bias"] = bias

            # Shared expert forward (exact BF16)
            y_out = torch.zeros((N_toks, hidden), dtype=torch.float32)
            if shared_inter > 0:
                sp = mp + "shared_experts."
                wsg = reader.get_linear_bf16(sp + "gate_proj", device)
                wsu = reader.get_linear_bf16(sp + "up_proj", device)
                wsd = reader.get_linear_bf16(sp + "down_proj", device)
                sh_lim = float(sh_limits[li])
                chunk = 4096
                for r0 in range(0, N_toks, chunk):
                    r1 = min(N_toks, r0 + chunk)
                    hb = h_flat[r0:r1].to(device)
                    act = clamped_swiglu(F.linear(hb, wsg), F.linear(hb, wsu), sh_lim)
                    y_out[r0:r1] = F.linear(act, wsd).float().cpu()
                bb_tensors[sp + "gate_proj.weight"] = wsg.cpu()
                bb_tensors[sp + "up_proj.weight"] = wsu.cpu()
                bb_tensors[sp + "down_proj.weight"] = wsd.cpu()
                del wsg, wsu, wsd

            # Save backbone shard for layer li
            atomic_save_safetensors(bb_tensors, out_dir / f"backbone-L{li:02d}.safetensors")
            del bb_tensors

            # Exact Ling routing on calibration hidden states
            picks, rweights = route_ling(h_flat, gate_w, bias, tc)  # [N_toks, topk]
            flat_e = picks.view(-1)
            flat_w = rweights.view(-1)
            flat_tok = torch.arange(N_toks, dtype=torch.long).repeat_interleave(tc["num_experts_per_tok"])
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            sorted_tok = flat_tok[order]
            sorted_w = flat_w[order]
            counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
            offsets = [0]
            for cnt in counts:
                offsets.append(offsets[-1] + cnt)

            # Exact layer-level H_gu = (h_flat^T h_flat) / N_toks on MPS (takes ~0.04s!)
            h_f32_dev = torch.zeros((hidden, hidden), device=device, dtype=torch.float32)
            for r0 in range(0, N_toks, 4096):
                hb = h_flat[r0 : min(N_toks, r0 + 4096)].to(device=device, dtype=torch.float32)
                h_f32_dev.addmm_(hb.T, hb)
            h_gu = (h_f32_dev.cpu().double() / float(N_toks)).contiguous().numpy()
            del h_f32_dev
            if device.type == "mps":
                torch.mps.empty_cache()

            layer_bits = args.high_bits if (args.high_bits > 0 and li >= args.high_start) else args.bits
            routed_lim = float(exp_limits[li])
            exp_tensors: Dict[str, torch.Tensor] = {}
            gu_snrs: List[float] = []
            dn_snrs: List[float] = []
            tiles_inter = moe_inter // 16
            routed_acc = torch.zeros((N_toks, hidden), dtype=torch.float32)

            prep_gu = (
                quantizer.prepare_hessian(
                    h_gu,
                    k_orig=hidden,
                    bits=layer_bits,
                    codebook=args.codebook,
                    transpose_nk=True,
                    out_scales=True,
                    seed=args.seed + li * 1009,
                    suh_alpha=args.suh_alpha,
                    intra_tile_weights=args.intra_tile_weights,
                    block_actorder=args.block_actorder,
                    workspace_mib=args.workspace_mib,
                )
                if (has_v3_batch and args.use_v3_batch)
                else None
            )
            eye_dn = np.eye(moe_inter, dtype=np.float32)

            try:
                for e0 in range(0, num_experts, args.batch_experts):
                    e1 = min(num_experts, e0 + args.batch_experts)
                    cnt_e = e1 - e0
                    if prep_gu is not None:
                        w_gu_list: List[np.ndarray] = []
                        for e in range(e0, e1):
                            ep = f"{mp}experts.{e}."
                            w_gu_list.append(reader.get_linear_f32_cpu(ep + "gate_proj"))
                            w_gu_list.append(reader.get_linear_f32_cpu(ep + "up_proj"))
                        qt_gus = quantizer.quantize_batch_prepared(
                            prep_gu,
                            w_gu_list,
                            bits=layer_bits,
                            codebook=args.codebook,
                            transpose_nk=True,
                            out_scales=True,
                            refit_svh=True,
                            fast_sram=args.fast_sram,
                            refine_pass=args.refine_pass,
                            per_group_g=args.per_group_g,
                            intra_tile_weights=args.intra_tile_weights,
                            block_actorder=args.block_actorder,
                            workspace_mib=args.workspace_mib,
                            seed=args.seed + li * 1009 + e0,
                            return_weight_q=True,
                        )
                        del w_gu_list

                        # Save gate_proj + up_proj tensors and build per-expert SwiGLU activations + H_down[e]
                        act_list: List[Optional[torch.Tensor]] = []
                        tok_list: List[Optional[torch.Tensor]] = []
                        wt_list: List[Optional[torch.Tensor]] = []
                        w_dn_list: List[np.ndarray] = []
                        h_dn_list: List[np.ndarray] = []
                        for j, e in enumerate(range(e0, e1)):
                            ep = f"{mp}experts.{e}."
                            qt_g = qt_gus[2 * j]
                            qt_u = qt_gus[2 * j + 1]
                            gu_snrs.append(qt_g.stats.snr_db)
                            gu_snrs.append(qt_u.stats.snr_db)
                            for pname, qt_p in (("gate_proj", qt_g), ("up_proj", qt_u)):
                                stem = ep + pname
                                exp_tensors[stem + ".trellis"] = torch.from_numpy(
                                    np.frombuffer(qt_p.trellis_bytes, dtype=np.int16).reshape(qt_p.trellis_shape).copy()
                                )
                                exp_tensors[stem + ".suh"] = torch.from_numpy(
                                    np.frombuffer(qt_p.suh_bytes, dtype=np.float16).copy()
                                )
                                exp_tensors[stem + ".svh"] = torch.from_numpy(
                                    np.frombuffer(qt_p.svh_bytes, dtype=np.float16).copy()
                                )
                                if marker_name is not None:
                                    exp_tensors[stem + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)

                            s0, s1 = offsets[e], offsets[e + 1]
                            m_e = s1 - s0
                            if m_e > 0:
                                tok_ids = sorted_tok[s0:s1]
                                wt_e = sorted_w[s0:s1]
                                x_e = h_flat[tok_ids].to(device)
                                g_e = F.linear(x_e, torch.from_numpy(qt_g.weight_q).to(device=device, dtype=torch.bfloat16))
                                u_e = F.linear(x_e, torch.from_numpy(qt_u.weight_q).to(device=device, dtype=torch.bfloat16))
                                act_e = clamped_swiglu(g_e, u_e, routed_lim)
                                if m_e >= 8:
                                    af = act_e.float()
                                    h_dn = ((af.T @ af).cpu() / float(m_e)).contiguous().numpy()
                                    del af
                                else:
                                    h_dn = eye_dn
                                del x_e, g_e, u_e
                                act_list.append(act_e)
                                tok_list.append(tok_ids)
                                wt_list.append(wt_e)
                            else:
                                h_dn = eye_dn
                                act_list.append(None)
                                tok_list.append(None)
                                wt_list.append(None)
                            h_dn_list.append(h_dn)
                            w_dn_list.append(reader.get_linear_f32_cpu(ep + "down_proj"))
                        del qt_gus

                        # Batch-quantize all cnt_e experts' down_proj concurrently with their exact per-expert H_down[e]
                        qt_dns = quantizer.quantize_batch(
                            w_dn_list,
                            hessians=h_dn_list,
                            bits=layer_bits,
                            codebook=args.codebook,
                            transpose_nk=True,
                            out_scales=True,
                            refit_svh=True,
                            fast_sram=args.fast_sram,
                            refine_pass=args.refine_pass,
                            suh_alpha=args.suh_alpha,
                            per_group_g=args.per_group_g,
                            intra_tile_weights=args.intra_tile_weights,
                            block_actorder=args.block_actorder,
                            workspace_mib=args.workspace_mib,
                            seed=args.seed + li * 1009 + 500 + e0,
                            return_weight_q=True,
                        )
                        del w_dn_list, h_dn_list
                        for j, e in enumerate(range(e0, e1)):
                            ep = f"{mp}experts.{e}."
                            qt_dn = qt_dns[j]
                            dn_snrs.append(qt_dn.stats.snr_db)
                            stem_d = ep + "down_proj"
                            exp_tensors[stem_d + ".trellis"] = torch.from_numpy(
                                np.frombuffer(qt_dn.trellis_bytes, dtype=np.int16).reshape(qt_dn.trellis_shape).copy()
                            )
                            exp_tensors[stem_d + ".suh"] = torch.from_numpy(
                                np.frombuffer(qt_dn.suh_bytes, dtype=np.float16).copy()
                            )
                            exp_tensors[stem_d + ".svh"] = torch.from_numpy(
                                np.frombuffer(qt_dn.svh_bytes, dtype=np.float16).copy()
                            )
                            if marker_name is not None:
                                exp_tensors[stem_d + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)
                            act_e = act_list[j]
                            if act_e is not None:
                                w_dq = torch.from_numpy(qt_dn.weight_q).to(device=device, dtype=torch.bfloat16)
                                y_e = F.linear(act_e, w_dq).float().cpu() * wt_list[j].unsqueeze(-1)
                                routed_acc.index_add_(0, tok_list[j], y_e)
                                del w_dq, y_e, act_e
                        del qt_dns, act_list, tok_list, wt_list
                    else:
                        # Legacy v2 fallback: pack [cnt_e * 2 * moe_inter, hidden] for gate+up and quantize down serially
                        w_batch = np.empty((cnt_e * 2 * moe_inter, hidden), dtype=np.float32)
                        for j, e in enumerate(range(e0, e1)):
                            ep = f"{mp}experts.{e}."
                            w_batch[(2 * j) * moe_inter : (2 * j + 1) * moe_inter] = reader.get_linear_f32_cpu(ep + "gate_proj")
                            w_batch[(2 * j + 1) * moe_inter : (2 * j + 2) * moe_inter] = reader.get_linear_f32_cpu(ep + "up_proj")

                        qt_gu = quantizer.quantize_layer(
                            w_batch,
                            hessian=h_gu,
                            bits=layer_bits,
                            codebook=args.codebook,
                            transpose_nk=True,
                            out_scales=True,
                            refit_svh=True,
                            fast_sram=args.fast_sram,
                            seed=args.seed + li * 1009 + e0,
                            return_weight_q=True,
                        )
                        del w_batch
                        gu_snrs.append(qt_gu.stats.snr_db)
                        trellis_all = np.frombuffer(qt_gu.trellis_bytes, dtype=np.int16).reshape(qt_gu.trellis_shape)
                        suh_t = torch.from_numpy(np.frombuffer(qt_gu.suh_bytes, dtype=np.float16).copy())
                        svh_all = np.frombuffer(qt_gu.svh_bytes, dtype=np.float16)
                        wq_all = qt_gu.weight_q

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
                                if marker_name is not None:
                                    exp_tensors[stem + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)

                            s0, s1 = offsets[e], offsets[e + 1]
                            m_e = s1 - s0
                            w_gq = torch.from_numpy(wq_all[(2 * j) * moe_inter : (2 * j + 1) * moe_inter])
                            w_uq = torch.from_numpy(wq_all[(2 * j + 1) * moe_inter : (2 * j + 2) * moe_inter])

                            if m_e > 0:
                                tok_ids = sorted_tok[s0:s1]
                                wt_e = sorted_w[s0:s1]
                                x_e = h_flat[tok_ids].to(device)
                                g_e = F.linear(x_e, w_gq.to(device=device, dtype=torch.bfloat16))
                                u_e = F.linear(x_e, w_uq.to(device=device, dtype=torch.bfloat16))
                                act_e = clamped_swiglu(g_e, u_e, routed_lim)
                                if m_e >= 8:
                                    af = act_e.float()
                                    h_dn = ((af.T @ af).cpu().double() / float(m_e)).contiguous().numpy()
                                else:
                                    h_dn = None
                            else:
                                act_e = None
                                h_dn = None

                            w_dn = reader.get_linear_f32_cpu(ep + "down_proj")
                            qt_dn = quantizer.quantize_layer(
                                w_dn,
                                hessian=h_dn,
                                bits=layer_bits,
                                codebook=args.codebook,
                                transpose_nk=True,
                                out_scales=True,
                                refit_svh=True,
                                fast_sram=args.fast_sram,
                                seed=args.seed + li * 1009 + 500 + e,
                                return_weight_q=(m_e > 0),
                            )
                            dn_snrs.append(qt_dn.stats.snr_db)
                            stem_d = ep + "down_proj"
                            exp_tensors[stem_d + ".trellis"] = torch.from_numpy(np.frombuffer(qt_dn.trellis_bytes, dtype=np.int16).reshape(qt_dn.trellis_shape).copy())
                            exp_tensors[stem_d + ".suh"] = torch.from_numpy(np.frombuffer(qt_dn.suh_bytes, dtype=np.float16).copy())
                            exp_tensors[stem_d + ".svh"] = torch.from_numpy(np.frombuffer(qt_dn.svh_bytes, dtype=np.float16).copy())
                            if marker_name is not None:
                                exp_tensors[stem_d + "." + marker_name] = torch.tensor(marker_val, dtype=torch.int32)

                            if m_e > 0 and act_e is not None:
                                w_dq = torch.from_numpy(qt_dn.weight_q).to(device=device, dtype=torch.bfloat16)
                                y_e = F.linear(act_e, w_dq).float().cpu() * wt_e.unsqueeze(-1)
                                routed_acc.index_add_(0, tok_ids, y_e)
                                del w_dq, y_e, act_e, x_e, g_e, u_e
                            del w_dn, qt_dn

                        del qt_gu, trellis_all, suh_t, svh_all, wq_all
            finally:
                if prep_gu is not None:
                    prep_gu.close()

            # Combine routed (bf16 rounded) + shared -> residual add
            y_layer = (routed_acc.to(torch.bfloat16).float() + y_out).to(torch.bfloat16)
            x_cpu = (x_cpu.float() + y_layer.view(B, T, hidden).float()).to(torch.bfloat16)

            atomic_save_safetensors(exp_tensors, out_dir / f"experts-L{li:02d}.safetensors")
            dt = time.monotonic() - t0
            mean_gu = float(np.mean(gu_snrs))
            mean_dn = float(np.mean(dn_snrs))
            rec = {
                "layer": li,
                "kind": "mla" if is_mla else "kda",
                "bits": layer_bits,
                "attn_s": round(t_attn, 2),
                "total_s": round(dt, 2),
                "gu_snr_db": round(mean_gu, 3),
                "dn_snr_db": round(mean_dn, 3),
                "min_expert_toks": int(min(counts)),
                "max_expert_toks": int(max(counts)),
            }
            with stats_path.open("a") as sf:
                sf.write(json.dumps(rec) + "\n")
            rem_layers = num_layers - 1 - li
            eta_min = rem_layers * dt / 60.0
            print(
                f"[L{li:02d}/{num_layers-1}] {'MLA' if is_mla else 'KDA'}+EXL3({layer_bits:g}b) | {dt:.1f}s (attn {t_attn:.1f}s) | "
                f"gu={mean_gu:.2f}dB dn={mean_dn:.2f}dB | toks/E=[{min(counts)},{max(counts)}] | ETA {eta_min:.1f}m",
                flush=True,
            )
            del exp_tensors, routed_acc, y_out, y_layer, h_mlp, h_flat, h_gu

        # Persist calibration hidden state for crash-safe resume (and prune previous layer's state file)
        st_cur = state_dir / f"X_after_L{li:02d}.pt"
        st_tmp = state_dir / f"X_after_L{li:02d}.pt.tmp"
        torch.save(x_cpu, st_tmp)
        os.replace(st_tmp, st_cur)
        if li > 0:
            prev = state_dir / f"X_after_L{li-1:02d}.pt"
            if prev.is_file():
                prev.unlink()
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Build final model.safetensors.index.json and config.json
    print("[finalize] building model.safetensors.index.json and config.json...", flush=True)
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

    index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")

    out_cfg = json.loads(json.dumps(cfg))
    out_cfg["quantization_config"] = {
        "quant_method": "exl3",
        "bits": args.bits,
        "codebook": args.codebook,
        "version": "0.2.0",
        "modules_to_not_convert": ["lm_head", "model.word_embeddings"],
    }
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")

    # Clean up temporary calibration hidden state unless --keep-cal-state
    if not args.keep_cal_state:
        shutil.rmtree(state_dir, ignore_errors=True)

    reader.close()
    quantizer.close()
    print(
        f"DONE! {len(shard_files)} shards, {len(weight_map):,} tensors, "
        f"{total_bytes / (1 << 30):.2f} GiB in {(time.monotonic() - t_total) / 60:.1f} min -> {out_dir}",
        flush=True,
    )
