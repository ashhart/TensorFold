#!/usr/bin/env python3
"""Independent numpy reference for the Looped Qwen3.8-Flash-Next overlay (no torch, no safetensors package).

The overlay's semantics follow alesha-pro's Strata fork (https://github.com/alesha-pro/Strata, branch
feat/looped-qwen4exp): vllm_looped_qwen38/layers.py (HCPreFoldedWorkspaceEntry, HCPreFoldedCrossPassMixer,
fold_lora_pair with fp32 LoRA eval) and modeling_looped_qwen4_exp.py (p_idx = p - 1, rem_idx = T - 1 - p, coda
without pass gates), under the MIT license.

Copyright (c) 2026 Niko1221 and the Strata contributors

This file is our own numpy rewrite of that reference. It checks the fp32 files written by
`flashnext-loop-adapter-check`.

    python3 tools/looped/loop_adapter_reference.py <ckpt_final.safetensors> <out dir>
"""
import json, struct, sys
from pathlib import Path
import numpy as np

H, S = 2560, 4
W = H * S
ROWS = 3
DT = {"F32": np.float32, "F16": np.float16}


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        raw = np.asarray(mm[base + a: base + b])
        if v["dtype"] == "BF16":
            arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            arr = raw.view(DT[v["dtype"]]).astype(np.float32)
        out[k] = arr.reshape(v["shape"])
    return out


def clamp(idx, n, max_slot):
    cap = n - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def grouped_rms(x, w, eps=1e-6):
    g = x.reshape(x.shape[0], -1, H)
    n = g / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps)  # torch.rsqrt; fp32 throughout
    return n.reshape(x.shape) * w


def rms_per_stream(x, eps=1e-6):
    g = x.reshape(x.shape[0], -1, H)
    r = np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps)
    return np.broadcast_to(r, g.shape).reshape(x.shape)


def entry(t, p, T, anchor, s_prev, max_slot=None):
    pi, ri = p - 1, T - 1 - p
    gs = t["workspace_entry.g_state_base"].copy()
    gm = t["workspace_entry.g_mix_base"].copy()
    ns_ = t["workspace_entry.g_state_pass"].shape[0]
    pi, ri = clamp(pi, ns_, max_slot), clamp(ri, ns_, max_slot)
    gs = gs + (t["workspace_entry.g_state_pass"][pi] + t["workspace_entry.g_state_rem"][ri])
    gm = gm + (t["workspace_entry.g_mix_pass"][pi] + t["workspace_entry.g_mix_rem"][ri])
    gs = np.tanh(gs)
    ns = grouped_rms(s_prev, t["workspace_entry.norm_s.weight"])
    na = grouped_rms(anchor, t["workspace_entry.norm_a.weight"])
    s_hat = ns * rms_per_stream(anchor)
    cat = np.concatenate([ns, na], axis=-1)
    delta = (cat @ t["workspace_entry.entry_a"].T) @ t["workspace_entry.entry_b"].T
    return anchor + gs * (s_hat - anchor) + gm * delta


def mixer(t, step, p, T, x, m_prev, max_slot=None):
    pfx = f"core_steps.{step}.mixer."
    pi, ri = p - 1, T - 1 - p
    n = t[pfx + "gamma_pass"].shape[0]
    pi, ri = clamp(pi, n, max_slot), clamp(ri, n, max_slot)
    g = t[pfx + "gamma"] + (t[pfx + "gamma_pass"][pi] + t[pfx + "gamma_rem"][ri])
    dk = t[pfx + "delta_kappa"] + (t[pfx + "dkappa_pass"][pi] + t[pfx + "dkappa_rem"][ri])
    u = grouped_rms(m_prev, t[pfx + "norm.weight"])
    delta = (u @ t[pfx + "mix_a"].T) @ t[pfx + "mix_b"].T
    return x + dk * x + g * delta


# The checker's target tags -> the checkpoint's module suffixes (Strata loop_adapter.cu / vLLM _plan_qwen4_layer_loras).
SUFFIX = {
    "gdn_qkv": "linear_attn.in_proj_qkv", "gdn_out": "linear_attn.out_proj", "gdn_a": "linear_attn.in_proj_a",
    "qsa_q": "self_attn.q_proj", "qsa_o": "self_attn.o_proj", "moe_gate": "mlp.gate",
    "sh_down": "mlp.shared_expert.down_proj", "sh_up": "mlp.shared_expert.up_proj",
}


def lora(t, key, p, T, xin, alpha, max_slot=None):
    a, b = t[key + ".lora_a"], t[key + ".lora_b"]
    rank = a.shape[0]
    gate = np.ones(rank, np.float32)
    if p is not None and key + ".pass_delta" in t:
        n = t[key + ".pass_delta"].shape[0]
        pi, ri = clamp(p - 1, n, max_slot), clamp(T - 1 - p, n, max_slot)
        gate = gate + (t[key + ".pass_delta"][pi] + t[key + ".rem_delta"][ri])
    b_eff = b * (gate * (alpha / rank))[None, :]
    x = xin[:, : a.shape[1]]
    return (x @ a.T) @ b_eff.T


def check_f32(name, raw, want):
    expected = np.ascontiguousarray(want, dtype="<f4").reshape(-1).view("<u4")
    partial = len(raw) % 4 != 0
    actual = np.frombuffer(raw, dtype="<u4", count=len(raw) // 4)
    common = min(actual.size, expected.size)
    different = np.flatnonzero(actual[:common] != expected[:common])
    if different.size:
        index = int(different[0])
    elif actual.size != expected.size or partial:
        index = common
    else:
        print(f"ok  {name}: {expected.size} F32 words exact")
        return True
    tail = "<partial F32 word>" if partial else "<missing>"
    got = f"0x{int(actual[index]):08x}" if index < actual.size else tail
    wanted = f"0x{int(expected[index]):08x}" if index < expected.size else "<missing>"
    print(f"BAD {name}: first differing index {index}: got {got}, want {wanted}; "
          f"{actual.size} / {expected.size} F32 words")
    return False


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    t = load(ckpt)
    side = json.load(open(ckpt[: -len(".safetensors")] + ".json"))
    lc = side.get("loop_config", side)
    alpha, cs = float(lc["lora_alpha"]), int(lc["core_start"])
    rd = lambda n, cols: np.fromfile(f"{out}/{n}", np.float32).reshape(ROWS, cols)
    anchor, m_prev, x, xin = rd("anchor.f32", W), rd("m_prev.f32", W), rd("x.f32", W), rd("xin.f32", 6144)
    fails = 0

    def check(name, want):
        nonlocal fails
        fails += not check_f32(name, Path(out, name).read_bytes(), want)

    for T in (2, 3):
        for p in range(1, T):
            check(f"entry_T{T}_p{p}.f32", entry(t, p, T, anchor, m_prev))
            for s in (0, 5, 15):
                check(f"mixer_T{T}_p{p}_s{s}.f32", mixer(t, s, p, T, x, m_prev))
            for L, tag in ((16, "gdn_qkv"), (19, "qsa_q"), (25, "moe_gate"), (30, "gdn_out"), (31, "sh_down"), (18, "gdn_a")):
                check(f"lora_T{T}_p{p}_L{L}_{tag}.f32", lora(t, f"core_steps.{L - cs}.layer.{SUFFIX[tag]}", p, T, xin, alpha))
    for L, tag in ((32, "gdn_qkv"), (35, "qsa_o"), (39, "sh_up")):
        check(f"coda_L{L}_{tag}.f32", lora(t, f"coda.{L - 32}.{SUFFIX[tag]}", None, 2, xin, alpha))
    print(f"{fails} files differ in F32 words")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
