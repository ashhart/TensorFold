"""Reader, calibration token, MPS forward, routing, and shard-save helpers for Ling-3.2-flash EXL3 conversion."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import struct
import sys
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
