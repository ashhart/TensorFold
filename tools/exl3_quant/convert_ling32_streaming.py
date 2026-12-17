#!/usr/bin/env python3
"""Streaming layer-by-layer Hessian-calibrated FP8 -> EXL3 4.00 bpw (mul1) Metal converter for Ling-3.2-flash.

Memory-bounded (<15 GiB peak RAM) on Apple Silicon unified memory:
  - Streams 1 layer at a time from the 535 GiB block-128 FP8 checkpoint.
  - Propagates 65,536 multi-domain calibration tokens (128 x 512) through KDA/MLA/Dense/quantized-MoE on MPS,
    collecting exact layer-level H_gu = X^T X [4096, 4096] and exact per-expert H_down = act_e^T act_e [1280, 1280]
    using the already-quantized gate_q/up_q weights (sequential error compensation into Layer L+1).
  - Batches 16 experts (32 gate+up matrices) per Metal EXL3 dispatch with fast_sram + svh refit.
  - Emits a standalone TensorFold-ready EXL3 checkpoint (~292 GiB):
      * BF16/FP32 text backbone shards (embed, norms, KDA, MLA, L0-L3 dense MLPs, routers, shared experts, lm_head)
      * 68 per-layer EXL3 4.00 bpw (mul1) routed expert shards (experts-L04.safetensors .. experts-L71.safetensors)
      * config.json (quant_method: "exl3"), model.safetensors.index.json, and tokenizer assets.
  - Crash-safe & layer-resumable via atomic shard writes and saved calibration hidden state.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

DEFAULT_EXL3_LIB = _ROOT / "zig-out/lib/libtf_exl3_quant.dylib"
DEFAULT_CAL_DIR = Path("standard_cal_data")


class ShardedReader:
    """Bounded open-handle reader over a sharded (or single-file) safetensors checkpoint."""

    def __init__(self, model_dir: Path, max_open: int = 4):
        self.model_dir = model_dir
        self.max_open = max_open
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            with safe_open(single, framework="pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: Dict[str, object] = {}
        self._order: List[str] = []

    def contains(self, key: str) -> bool:
        return key in self.weight_map

    def _open(self, fname: str):
        if fname in self._handles:
            return self._handles[fname]
        while len(self._order) >= self.max_open:
            evict = self._order.pop(0)
            self._handles.pop(evict, None)
        h = safe_open(self.model_dir / fname, framework="pt")
        self._handles[fname] = h
        self._order.append(fname)
        return h

    def get_raw(self, key: str) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_tensor(key)

    def get_linear_bf16(self, module: str, device: Optional[torch.device] = None) -> torch.Tensor:
        w = self.get_raw(module + ".weight")
        skey = module + ".weight_scale_inv"
        if w.dtype == torch.float8_e4m3fn or self.contains(skey):
            s = self.get_raw(skey)
            if device is not None:
                w = w.to(device=device, dtype=torch.float32)
                s = s.to(device=device, dtype=torch.float32)
            else:
                w = w.float()
                s = s.float()
            n, k = w.shape
            # Exact 128x128 block dequantization
            s_exp = s.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
            out = (w * s_exp).to(torch.bfloat16)
            return out
        out = w.to(torch.bfloat16)
        return out.to(device) if device is not None else out

    def get_linear_f32_cpu(self, module: str) -> np.ndarray:
        w = self.get_raw(module + ".weight")
        skey = module + ".weight_scale_inv"
        if w.dtype == torch.float8_e4m3fn or self.contains(skey):
            s = self.get_raw(skey).float()
            wf = w.float()
            n, k = wf.shape
            s_exp = s.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
            return (wf * s_exp).contiguous().numpy()
        return w.float().contiguous().numpy()

    def close(self):
        self._handles.clear()
        self._order.clear()


def _build_ling_tool_cal_rows(tok, n_rows: int, cal_cols: int) -> List[List[int]]:
    """Synthesize diverse multi-turn Ling XML tool-calling & thinking trajectories so specialized
    <tool_call>/<arg_key>/</tool_call>/<|role_end|> experts receive rich Hessian calibration."""
    if n_rows <= 0:
        return []
    rng = random.Random(20261210)
    dirs = ("app", "core", "services", "jobs", "storage", "api", "net", "legacy", "cli", "pkg")
    nouns = ("worker", "cursor", "socket", "handle", "packet", "queue", "session", "buffer", "signal", "cache",
             "shard", "ledger", "router", "config", "schema", "stream", "token", "index", "client", "window")
    tool_defs = (
        '{"type":"function","function":{"name":"read_file","description":"Read a file by relative path.",'
        '"parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}\n'
        '{"type":"function","function":{"name":"list_files","description":"List repository files.",'
        '"parameters":{"type":"object","properties":{}}}}\n'
        '{"type":"function","function":{"name":"run_shell","description":"Run a shell command.",'
        '"parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}}\n'
        '{"type":"function","function":{"name":"submit_answer","description":"Submit the verified integer.",'
        '"parameters":{"type":"object","properties":{"value":{"type":"integer"}},"required":["value"]}}}'
    )
    tool_header = (
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        + tool_defs
        + "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters "
        "required by the function, also point it out.\nIf you need to use a function, for each function call, output the "
        "function name and arguments within the following XML format:\n"
        "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n"
        "<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n"
    )
    rows: List[List[int]] = []
    buf: List[int] = []
    ep = 0
    while len(rows) < n_rows:
        ep += 1
        think_on = (ep % 2 == 0)
        mode_line = "detailed thinking on" if think_on else "detailed thinking off"
        p0 = "app/main.py"
        p1 = f"{rng.choice(dirs)}/{rng.choice(nouns)}_{rng.choice(nouns)}.py"
        p2 = f"{rng.choice(dirs)}/{rng.choice(nouns)}_{rng.choice(nouns)}.py"
        p3 = f"{rng.choice(dirs)}/{rng.choice(nouns)}_{rng.choice(nouns)}.py"
        v1, v2, v3 = rng.randint(10, 999), rng.randint(10, 999), rng.randint(10, 999)
        flist = "\n".join(sorted({p0, p1, p2, p3, f"{rng.choice(dirs)}/{rng.choice(nouns)}.py"}))
        thk0 = "Start by reading app/main.py and listing the workspace files." if think_on else ""
        thk1 = f"app/main.py redirects to {p1}. Read {p1} and stop after this single call." if think_on else ""
        thk2 = f"{p1} has superseded value {v1} pointing to {p2}. Follow the pointer to {p2}." if think_on else ""
        thk3 = f"{p2} points to {p3}. Inspect {p3} for the live value." if think_on else ""
        thk4 = f"{p3} defines the live constant {v3}. Submit {v3} now." if think_on else ""
        conv_text = (
            f"<role>SYSTEM</role>You are a concise coding agent. Call only the tools you need and stop cleanly.\n"
            f"{tool_header}{mode_line}<|role_end|>"
            f"<role>HUMAN</role>Find the live value of RETRY_LIMIT starting at {p0} and submit it.<|role_end|>"
            f"<role>ASSISTANT</role>\n<think>{thk0}</think>"
            f"<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>{p0}</arg_value>\n</tool_call>\n"
            f"<tool_call>list_files\n</tool_call><|role_end|>"
            f"<role>OBSERVATION</role>\n<tool_response>\n# RETRY_LIMIT moved to {p1}\ndef main(): return run(RETRY_LIMIT)\n</tool_response>"
            f"\n<tool_response>\n{flist}\n</tool_response><|role_end|>"
            f"<role>ASSISTANT</role>\n<think>{thk1}</think>"
            f"<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>{p1}</arg_value>\n</tool_call><|role_end|>"
            f"<role>OBSERVATION</role>\n<tool_response>\nRETRY_LIMIT = {v1}  # superseded: moved to {p2}\n</tool_response><|role_end|>"
            f"<role>ASSISTANT</role>\n<think>{thk2}</think>"
            f"<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>{p2}</arg_value>\n</tool_call><|role_end|>"
            f"<role>OBSERVATION</role>\n<tool_response>\nRETRY_LIMIT = {v2}  # superseded: moved to {p3}\n</tool_response><|role_end|>"
            f"<role>ASSISTANT</role>\n<think>{thk3}</think>"
            f"<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>{p3}</arg_value>\n</tool_call><|role_end|>"
            f"<role>OBSERVATION</role>\n<tool_response>\nRETRY_LIMIT = {v3}  # live value\n</tool_response><|role_end|>"
            f"<role>ASSISTANT</role>\n<think>{thk4}</think>"
            f"<tool_call>submit_answer\n<arg_key>value</arg_key>\n<arg_value>{v3}</arg_value>\n</tool_call><|role_end|>"
            f"<role>OBSERVATION</role>\n<tool_response>\nsubmitted\n</tool_response><|role_end|>"
            f"<role>ASSISTANT</role>\n<think></think>Submitted {v3}.<|role_end|>"
        )
        ids = tok.encode(conv_text, add_special_tokens=False).ids
        buf.extend(ids)
        while len(buf) >= cal_cols and len(rows) < n_rows:
            rows.append(buf[:cal_cols])
            buf = buf[cal_cols:]
    return rows[:n_rows]


def build_calibration_tokens(model_dir: Path, cal_dir: Path, cal_rows: int, cal_cols: int, vocab_size: int, tool_cal_frac: float = 0.0) -> torch.Tensor:
    """Build [cal_rows, cal_cols] int64 calibration matrix from ExLlamaV3's multi-domain corpus."""
    from tokenizers import Tokenizer

    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file() or not cal_dir.is_dir():
        g = torch.Generator().manual_seed(0)
        return torch.randint(0, vocab_size - 2, (cal_rows, cal_cols), generator=g, dtype=torch.long)

    tok = Tokenizer.from_file(str(tok_path))

    def encode_text(text: str) -> List[int]:
        return tok.encode(text, add_special_tokens=False).ids

    def split_articles(articles: List[str], n_rows: int) -> List[List[int]]:
        rows: List[List[int]] = []
        buf: List[int] = []
        idx = 0
        while len(rows) < n_rows and idx < len(articles):
            ids = encode_text(articles[idx])
            buf.extend(ids)
            while len(buf) >= cal_cols and len(rows) < n_rows:
                rows.append(buf[:cal_cols])
                buf = buf[cal_cols:]
            idx += 1
        return rows

    def split_wiki(text: str, n_rows: int):
        arts = [a[a.find("\n") + 1 :] for a in text.split("</doc>\n")]
        arts = [a for a in arts if len(a) > 50]
        return split_articles(arts, n_rows)

    def split_tiny(text: str, n_rows: int):
        arts = [a.strip() for a in text.split("<|endoftext|>") if len(a.strip()) > 20]
        return split_articles(arts, n_rows)

    def shuffle_lines(text: str, n_rows: int):
        arts = [a for a in text.split("\n") if a.strip()]
        rng = random.Random(0)
        rng.shuffle(arts)
        return split_articles(arts, n_rows)

    def split_raw(text: str, n_rows: int):
        ids = encode_text(text)
        return [ids[i * cal_cols : (i + 1) * cal_cols] for i in range(n_rows) if (i + 1) * cal_cols <= len(ids)]

    tool_rows_n = max(0, min(cal_rows // 2, int(round(cal_rows * tool_cal_frac))))
    base_rows = cal_rows - tool_rows_n
    sources = [
        ("c4.utf8", 20, shuffle_lines),
        ("code.utf8", 20, split_raw),
        ("multilingual.utf8", 10, shuffle_lines),
        ("technical.utf8", 10, split_raw),
        ("wiki.utf8", 50, split_wiki),
        ("tiny.utf8", 5, split_tiny),
    ]
    dist_sum = sum(w for _, w, _ in sources) + 20  # +20 for random token rows
    out_rows: List[List[int]] = []
    if tool_rows_n > 0:
        out_rows.extend(_build_ling_tool_cal_rows(tok, tool_rows_n, cal_cols))
    for fname, weight, fn in sources:
        target = max(1, int(weight / dist_sum * base_rows))
        p = cal_dir / fname
        if p.is_file():
            got = fn(p.read_text(encoding="utf-8"), target)
            out_rows.extend(got[:target])
    # Fill remainder with uniform random tokens (covers rare vocab / expert paths)
    g = torch.Generator().manual_seed(0)
    rem = max(0, cal_rows - len(out_rows))
    if rem > 0:
        rand = torch.randint(0, min(vocab_size, tok.get_vocab_size()), (rem, cal_cols), generator=g, dtype=torch.long)
        out_rows.extend(rand.tolist())
    return torch.tensor(out_rows[:cal_rows], dtype=torch.long)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * r).to(torch.bfloat16).float() * w.float()).to(torch.bfloat16)


def clamped_swiglu(g: torch.Tensor, u: torch.Tensor, limit: float) -> torch.Tensor:
    gf = g.float()
    s = (gf * torch.sigmoid(gf)).to(torch.bfloat16).float()
    uf = u.float()
    if limit > 0:
        s = s.clamp(max=limit)
        uf = uf.clamp(-limit, limit)
    return (s * uf).to(torch.bfloat16)


@torch.no_grad()
def forward_kda_mps(
    x_cpu: torch.Tensor,  # [B, T, H] bf16 on CPU
    reader: ShardedReader,
    layer: int,
    tc: dict,
    device: torch.device,
    micro_batch: int = 16,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Run one KDA layer on MPS and return (delta_cpu [B, T, H] bf16, dequantized bf16/f32 backbone tensors)."""
    p = f"model.layers.{layer}.attention."
    H_heads = tc["num_attention_heads"]
    D = tc["head_dim"]
    eps = float(tc["rms_norm_eps"])
    lb = float(tc["kda_lower_bound"])
    B, T, H = x_cpu.shape
    W = H_heads * D

    # Load weights once on device and also keep CPU copies for backbone emission
    wq = reader.get_linear_bf16(p + "q_proj", device)
    wk = reader.get_linear_bf16(p + "k_proj", device)
    wv = reader.get_linear_bf16(p + "v_proj", device)
    wf = reader.get_linear_bf16(p + "f_proj", device)
    wb = reader.get_linear_bf16(p + "b_proj", device)
    wg = reader.get_linear_bf16(p + "g_proj", device)
    wo = reader.get_linear_bf16(p + "o_proj", device)

    cq = reader.get_raw(p + "q_conv1d.weight").to(device=device, dtype=torch.float32)[:, 0, :]  # [W, 4]
    ck = reader.get_raw(p + "k_conv1d.weight").to(device=device, dtype=torch.float32)[:, 0, :]
    cv = reader.get_raw(p + "v_conv1d.weight").to(device=device, dtype=torch.float32)[:, 0, :]
    cw = torch.cat([cq, ck, cv], dim=0)  # [3W, 4]
    a_log_raw = reader.get_raw(p + "A_log").float()
    rate = torch.exp(a_log_raw.to(device))  # [H_heads]
    dt_bias_raw = reader.get_raw(p + "dt_bias").float()
    dt_bias = dt_bias_raw.to(device).view(1, 1, H_heads, D)
    o_norm_raw = reader.get_raw(p + "o_norm.weight").to(torch.bfloat16)
    o_norm = o_norm_raw.to(device=device, dtype=torch.float32)

    out_cpu = torch.empty((B, T, H), dtype=torch.bfloat16)
    inv_sqrt_d = 1.0 / math.sqrt(D)

    for b0 in range(0, B, micro_batch):
        b1 = min(B, b0 + micro_batch)
        mb = b1 - b0
        xb = x_cpu[b0:b1].to(device)  # [mb, T, H] bf16
        qkv = torch.cat([F.linear(xb, wq), F.linear(xb, wk), F.linear(xb, wv)], dim=-1).float()  # [mb, T, 3W]
        # Causal 4-tap depthwise conv1d + SiLU
        xp = F.pad(qkv, (0, 0, 3, 0))  # [mb, T+3, 3W]
        acc = (
            xp[:, 0:T, :] * cw[:, 0]
            + xp[:, 1 : T + 1, :] * cw[:, 1]
            + xp[:, 2 : T + 2, :] * cw[:, 2]
            + xp[:, 3 : T + 3, :] * cw[:, 3]
        )
        qkv_act = (acc * torch.sigmoid(acc)).to(torch.bfloat16).float().view(mb, T, 3, H_heads, D)
        q = qkv_act[:, :, 0]
        k = qkv_act[:, :, 1]
        v = qkv_act[:, :, 2]
        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * inv_sqrt_d
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

        f = F.linear(xb, wf).float().view(mb, T, H_heads, D) + dt_bias
        g = torch.exp(lb * torch.sigmoid(rate.view(1, 1, H_heads, 1) * f))  # [mb, T, H, D]
        beta = torch.sigmoid(F.linear(xb, wb).float()).to(torch.bfloat16).float()  # [mb, T, H]
        gate = F.linear(xb, wg).float().view(mb, T, H_heads, D)

        s = torch.zeros((mb, H_heads, D, D), device=device, dtype=torch.float32)
        y = torch.empty((mb, T, H_heads, D), device=device, dtype=torch.float32)
        for t in range(T):
            s.mul_(g[:, t, :, None, :])
            sk = torch.einsum("bhji,bhi->bhj", s, k[:, t])
            u = beta[:, t, :, None] * (v[:, t] - sk)
            s.add_(u.unsqueeze(-1) * k[:, t].unsqueeze(-2))
            y[:, t] = torch.einsum("bhji,bhi->bhj", s, q[:, t]).to(torch.bfloat16).float()

        y_norm = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps) * o_norm * torch.sigmoid(gate)
        y_bf = y_norm.to(torch.bfloat16).reshape(mb, T, W)
        out_cpu[b0:b1] = F.linear(y_bf, wo).cpu()
        del xb, qkv, xp, acc, qkv_act, q, k, v, f, g, beta, gate, s, y, y_norm, y_bf

    backbone = {
        p + "q_proj.weight": wq.cpu(),
        p + "k_proj.weight": wk.cpu(),
        p + "v_proj.weight": wv.cpu(),
        p + "f_proj.weight": wf.cpu(),
        p + "b_proj.weight": wb.cpu(),
        p + "g_proj.weight": wg.cpu(),
        p + "o_proj.weight": wo.cpu(),
        p + "q_conv1d.weight": reader.get_raw(p + "q_conv1d.weight").to(torch.bfloat16).contiguous(),
        p + "k_conv1d.weight": reader.get_raw(p + "k_conv1d.weight").to(torch.bfloat16).contiguous(),
        p + "v_conv1d.weight": reader.get_raw(p + "v_conv1d.weight").to(torch.bfloat16).contiguous(),
        p + "A_log": a_log_raw.contiguous(),
        p + "dt_bias": dt_bias_raw.contiguous(),
        p + "o_norm.weight": o_norm_raw.contiguous(),
    }
    del wq, wk, wv, wf, wb, wg, wo, cq, ck, cv, cw, rate, dt_bias, o_norm
    return out_cpu, backbone


@torch.no_grad()
def forward_mla_mps(
    x_cpu: torch.Tensor,  # [B, T, H] bf16 on CPU
    reader: ShardedReader,
    layer: int,
    tc: dict,
    device: torch.device,
    micro_batch: int = 16,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Run one MLA layer (GPT-J interleaved RoPE + head-wise gate) on MPS."""
    p = f"model.layers.{layer}.attention."
    H_heads = tc["num_attention_heads"]
    q_lora = tc.get("q_lora_rank") or 0
    kv_lora = tc["kv_lora_rank"]
    nope = tc["qk_nope_head_dim"]
    rope = tc["qk_rope_head_dim"]
    v_dim = tc["v_head_dim"]
    theta = float(tc["rope_theta"])
    eps = float(tc["rms_norm_eps"])
    B, T, H = x_cpu.shape

    backbone: Dict[str, torch.Tensor] = {}
    if q_lora > 0:
        wqa = reader.get_linear_bf16(p + "q_a_proj", device)
        wqa_n = reader.get_raw(p + "q_a_layernorm.weight").to(device=device, dtype=torch.bfloat16)
        wqb = reader.get_linear_bf16(p + "q_b_proj", device)
        backbone[p + "q_a_proj.weight"] = wqa.cpu()
        backbone[p + "q_a_layernorm.weight"] = wqa_n.cpu()
        backbone[p + "q_b_proj.weight"] = wqb.cpu()
    else:
        wqa = wqa_n = None
        wqb = reader.get_linear_bf16(p + "q_proj", device)
        backbone[p + "q_proj.weight"] = wqb.cpu()

    wkva = reader.get_linear_bf16(p + "kv_a_proj_with_mqa", device)
    wkva_n = reader.get_raw(p + "kv_a_layernorm.weight").to(device=device, dtype=torch.bfloat16)
    wkvb = reader.get_linear_bf16(p + "kv_b_proj", device)
    wg = reader.get_linear_bf16(p + "g_proj", device)
    wo = reader.get_linear_bf16(p + "dense", device)

    backbone[p + "kv_a_proj_with_mqa.weight"] = wkva.cpu()
    backbone[p + "kv_a_layernorm.weight"] = wkva_n.cpu()
    backbone[p + "kv_b_proj.weight"] = wkvb.cpu()
    backbone[p + "g_proj.weight"] = wg.cpu()
    backbone[p + "dense.weight"] = wo.cpu()

    inv = 1.0 / (theta ** (torch.arange(0, rope, 2, dtype=torch.float64) / rope))
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv
    cos = torch.cos(ang).float().to(device)  # [T, rope/2]
    sin = torch.sin(ang).float().to(device)

    def rot_gptj(z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        a, b = zf[..., 0::2], zf[..., 1::2]
        if z.ndim == 4:  # [mb, T, H, rope]
            cs, sn = cos[None, :, None, :], sin[None, :, None, :]
        else:  # [mb, T, rope]
            cs, sn = cos[None, :, :], sin[None, :, :]
        return torch.cat([a * cs - b * sn, b * cs + a * sn], dim=-1).to(torch.bfloat16)

    scale = (nope + rope) ** -0.5
    out_cpu = torch.empty((B, T, H), dtype=torch.bfloat16)

    for b0 in range(0, B, micro_batch):
        b1 = min(B, b0 + micro_batch)
        mb = b1 - b0
        xb = x_cpu[b0:b1].to(device)
        if q_lora > 0:
            q = F.linear(rms_norm(F.linear(xb, wqa), wqa_n, eps), wqb).view(mb, T, H_heads, nope + rope)
        else:
            q = F.linear(xb, wqb).view(mb, T, H_heads, nope + rope)
        kv = F.linear(xb, wkva)  # [mb, T, kv_lora + rope]
        lat = rms_norm(kv[:, :, :kv_lora], wkva_n, eps)
        kvb = F.linear(lat, wkvb).view(mb, T, H_heads, nope + v_dim)
        qr = rot_gptj(q[:, :, :, nope:])
        kr = rot_gptj(kv[:, :, kv_lora:]).unsqueeze(2).expand(mb, T, H_heads, rope)
        q_full = torch.cat([q[:, :, :, :nope], qr], dim=-1).transpose(1, 2)  # [mb, H, T, nope+rope]
        k_full = torch.cat([kvb[:, :, :, :nope], kr], dim=-1).transpose(1, 2)
        v_full = kvb[:, :, :, nope:].transpose(1, 2)  # [mb, H, T, v_dim]
        o = F.scaled_dot_product_attention(q_full, k_full, v_full, is_causal=True, scale=scale)
        o = o.transpose(1, 2).to(torch.bfloat16)  # [mb, T, H, v_dim]
        gate = torch.sigmoid(F.linear(xb, wg).float()).to(torch.bfloat16).unsqueeze(-1)  # [mb, T, H, 1]
        o = (o.float() * gate.float()).to(torch.bfloat16).reshape(mb, T, H_heads * v_dim)
        out_cpu[b0:b1] = F.linear(o, wo).cpu()
        del xb, q, kv, lat, kvb, qr, kr, q_full, k_full, v_full, o, gate

    return out_cpu, backbone


@torch.no_grad()
def route_ling(h_flat: torch.Tensor, gate_w: torch.Tensor, bias: Optional[torch.Tensor], tc: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Ling group-limited top-k sigmoid router -> (picks [N, topk] i64, weights [N, topk] f32)."""
    ne = tc["num_experts"]
    topk = tc["num_experts_per_tok"]
    ng = tc["n_group"]
    kg = tc["topk_group"]
    scale = float(tc["routed_scaling_factor"])
    logits = F.linear(h_flat.float(), gate_w.float())
    scores = torch.sigmoid(logits)
    choice = scores + bias.float() if bias is not None else scores
    gs = choice.view(-1, ng, ne // ng).topk(2, dim=-1)[0].sum(dim=-1)
    keep = torch.zeros_like(gs).scatter_(1, gs.topk(kg, dim=-1)[1], 1.0).repeat_interleave(ne // ng, dim=1)
    masked = choice.masked_fill(keep == 0, float("-inf"))
    picks = masked.topk(topk, dim=-1)[1]
    w = scores.gather(1, picks)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * scale
    return picks, w


def atomic_save_safetensors(tensors: Dict[str, torch.Tensor], dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, dst)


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="Source FP8/BF16 Ling checkpoint dir")
    ap.add_argument("--output", required=True, help="Destination standalone EXL3 checkpoint dir")
    ap.add_argument("--exl3-lib", default=str(DEFAULT_EXL3_LIB), help="Path to libtf_exl3_quant.dylib")
    ap.add_argument("--cal-dir", default=str(DEFAULT_CAL_DIR), help="Directory with ExLlamaV3 standard_cal_data")
    ap.add_argument("--cal-rows", type=int, default=128, help="Calibration sequences (default: 128)")
    ap.add_argument("--cal-cols", type=int, default=512, help="Tokens per calibration sequence (default: 512)")
    ap.add_argument("--micro-batch", type=int, default=16, help="MPS micro-batch size for KDA/MLA")
    ap.add_argument("--batch-experts", type=int, default=16, help="Experts batched per Metal EXL3 gate+up call")
    ap.add_argument("--bits", type=float, default=4.0, help="EXL3 bits per weight (default: 4.0)")
    ap.add_argument("--high-bits", type=float, default=0.0, help="Higher EXL3 bits for layers >= --high-start (0 = uniform)")
    ap.add_argument("--high-start", type=int, default=64, help="First layer index for --high-bits (default: 64)")
    ap.add_argument("--tool-cal-frac", type=float, default=0.0, help="Fraction of calibration rows for Ling XML tool-calling trajectories (e.g. 0.25)")
    ap.add_argument("--codebook", default="mul1", choices=["mul1", "mcg", "inst3"], help="EXL3 codebook")
    ap.add_argument("--fast-sram", action="store_true", default=False, help="Use fast approximate SRAM Viterbi (default: exact TG-SRAM in v3)")
    ap.add_argument("--no-fast-sram", dest="fast_sram", action="store_false")
    ap.add_argument("--use-v3-batch", action="store_true", default=True, help="Use v3 PreparedHessian + concurrent batched MoE quantization")
    ap.add_argument("--no-v3-batch", dest="use_v3_batch", action="store_false")
    ap.add_argument("--per-group-g", action="store_true", default=False, help="Enable v3 per-group scale search")
    ap.add_argument("--intra-tile-weights", action="store_true", default=False, help="Enable v3 intra-tile Hessian weighting")
    ap.add_argument("--block-actorder", action="store_true", default=False, help="Enable v3 block activation ordering")
    ap.add_argument("--refine-pass", action="store_true", default=False, help="Enable v3 second-pass Viterbi refinement")
    ap.add_argument("--suh-alpha", type=float, default=0.0, help="Input scale damping exponent (0.0..0.5)")
    ap.add_argument("--workspace-mib", type=int, default=2048, help="Metal EXL3 quantizer workspace MiB (default: 2048)")
    ap.add_argument("--end-layer", type=int, default=0, help="Stop after layer < end_layer (0 = all layers)")
    ap.add_argument("--seed", type=int, default=0x5446_4558_4C33_0001)
    ap.add_argument("--cpu-cal", action="store_true", help="Force CPU calibration instead of MPS")
    ap.add_argument("--keep-cal-state", action="store_true", help="Keep _cal_state directory after completion")
    args = ap.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
