#!/usr/bin/env python3
"""Collect exact Monte-Carlo KL-Fisher per-output-channel (H_out diag) and per-layer sensitivities for Qwen3.5/3.8."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import gated_delta
from mlx_lm.models.qwen3_5 import Model, ModelArgs
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

NORM_SHIFT_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def _torch_to_mx_bf16(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.uint16).contiguous().numpy()).view(mx.bfloat16)
    return mx.array(t.float().numpy(), dtype=mx.bfloat16)


def _to_mlx_key(hf_key: str) -> str:
    if hf_key == "lm_head.weight":
        return "language_model.lm_head.weight"
    if hf_key.startswith("model.language_model."):
        return "language_model.model." + hf_key[len("model.language_model.") :]
    return hf_key


def load_qwen35_bf16_mlx(model_dir: Path) -> Model:
    """Load a Qwen3.5/3.8 BF16 safetensors checkpoint into an MLX qwen3_5.Model."""
    t0 = time.monotonic()
    cfg = json.loads((model_dir / "config.json").read_text())
    model = Model(ModelArgs.from_dict(cfg))
    wm: Dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: Dict[str, List[str]] = {}
    for k, sh in wm.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        by_shard.setdefault(sh, []).append(k)
    mx_weights: List[Tuple[str, mx.array]] = []
    for sh, keys in sorted(by_shard.items()):
        with safe_open(model_dir / sh, framework="pt") as f:
            for k in keys:
                arr = _torch_to_mx_bf16(f.get_tensor(k))
                if k.endswith("conv1d.weight") and arr.shape[-1] != 1:
                    arr = arr.moveaxis(2, 1)
                elif any(k.endswith(s) for s in NORM_SHIFT_SUFFIXES) and arr.ndim == 1:
                    arr = arr + 1.0
                mx_weights.append((_to_mlx_key(k), arr))
    model.load_weights(mx_weights, strict=False)
    model.eval()
    mx.eval(model.parameters())
    print(f"[load] {model_dir.name} ({len(mx_weights)} tensors) in {time.monotonic()-t0:.1f}s", flush=True)
    return model


def build_fisher_chunks(bf16_dir: Path, cal_dir: Path, chunks_per_domain: int, seq_len: int) -> List[np.ndarray]:
    """Build disjoint calibration chunks balanced across c4, wiki, code, technical, and multilingual."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(bf16_dir), local_files_only=True, trust_remote_code=False)
    domains = ("c4.utf8", "wiki.utf8", "code.utf8", "technical.utf8", "multilingual.utf8")
    chunks: List[np.ndarray] = []
    need_per_dom = chunks_per_domain * seq_len
    for fname in domains:
        text = (cal_dir / fname).read_text(encoding="utf-8", errors="ignore")
        # Use prefix calibration region (strictly before held-out eval tail offset 0.75 * len).
        cal_text = text[: int(len(text) * 0.5)]
        ids = tok.encode(cal_text, add_special_tokens=False)
        if len(ids) < need_per_dom:
            raise ValueError(f"{fname} has only {len(ids)} tokens, need {need_per_dom}")
        stride = max(seq_len, (len(ids) - seq_len) // max(chunks_per_domain, 1))
        for i in range(chunks_per_domain):
            off = i * stride
            chunks.append(np.asarray(ids[off : off + seq_len], dtype=np.int32))
    return chunks


def mlx_key_to_hf_base(k: str) -> str:
    """Map mlx-lm Qwen3.5 parameter key to HuggingFace base name without .weight."""
    if not k.endswith(".weight"):
        return ""
    stem = k[: -len(".weight")]
    if stem == "language_model.lm_head":
        return "lm_head"
    if stem.startswith("language_model.model."):
        return "model.language_model." + stem[len("language_model.model.") :]
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--cal-dir", type=Path, required=True)
    ap.add_argument("--out-safetensors", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--chunks-per-domain", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.monotonic()
    # Force pure-MLX gated_delta_ops so MLX autograd VJP works across all 48 GDN layers.
    gated_delta.gated_delta_kernel = gated_delta.gated_delta_ops
    mx.set_cache_limit(8 * (1 << 30))
    mx.random.seed(args.seed)

    chunks = build_fisher_chunks(args.bf16_dir, args.cal_dir, args.chunks_per_domain, args.seq_len)
    print(f"[cal] prepared {len(chunks)} chunks x {args.seq_len} tokens ({len(chunks) * args.seq_len} total)", flush=True)

    model = load_qwen35_bf16_mlx(args.bf16_dir)
    params_flat = dict(tree_flatten(model.parameters()))
    target_keys: Dict[str, str] = {}
    for mk, arr in params_flat.items():
        if arr.ndim != 2:
            continue
        base = mlx_key_to_hf_base(mk)
        if not base or base.endswith("embed_tokens"):
            continue
        if arr.shape[0] % 128 == 0 and arr.shape[1] % 128 == 0:
            target_keys[mk] = base
    print(f"[model] tracking {len(target_keys)} 2D linear layers (active={mx.get_active_memory()/(1<<30):.1f} GiB)", flush=True)

    s_out_acc: Dict[str, np.ndarray] = {
        base: np.zeros((params_flat[mk].shape[0],), dtype=np.float64) for mk, base in target_keys.items()
    }
    f_layer_acc: Dict[str, float] = {base: 0.0 for base in target_keys.values()}
    f_g2_acc: Dict[str, float] = {base: 0.0 for base in target_keys.values()}

    def kl_fisher_loss(m, inp, y_tgt):
        logits = m(inp).astype(mx.float32)
        return nn.losses.cross_entropy(logits, y_tgt, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, kl_fisher_loss)

    for ci, tok_arr in enumerate(chunks):
        tc = time.monotonic()
        x = mx.array(tok_arr[None, :], dtype=mx.int32)
        # Sample target y_mc ~ p_BF16(. | x) for unbiased Fisher of D_KL(p_BF16 || p_Q).
        logits_ref = model(x)
        log_probs = logits_ref.astype(mx.float32) - mx.logsumexp(logits_ref.astype(mx.float32), axis=-1, keepdims=True)
        y_mc = mx.random.categorical(log_probs)
        mx.eval(y_mc)
        del logits_ref, log_probs

        loss, grads = loss_and_grad(model, x, y_mc)
        mx.eval(loss, grads)
        flat_g = dict(tree_flatten(grads))
        # Evaluate per-layer Fisher stats one layer at a time so FP32 temporaries stay < 1 GiB.
        for mk, base in target_keys.items():
            g = flat_g[mk].astype(mx.float32)
            w = params_flat[mk].astype(mx.float32)
            g2 = g * g
            rsq_mx = mx.sum(g2, axis=-1)
            fl_mx = mx.sum(g2 * (w * w))
            mx.eval(rsq_mx, fl_mx)
            rsq = np.asarray(rsq_mx, dtype=np.float64)
            s_out_acc[base] += rsq
            f_g2_acc[base] += float(rsq.sum())
            f_layer_acc[base] += float(fl_mx)
            del g, w, g2, rsq_mx, fl_mx
        del grads, flat_g
        mx.clear_cache()
        if (ci + 1) % 4 == 0 or ci == 0 or ci + 1 == len(chunks):
            print(
                f"[chunk {ci+1:02d}/{len(chunks)}] {time.monotonic()-tc:.1f}s loss={float(loss):.3f} "
                f"peak={mx.get_peak_memory()/(1<<30):.1f}GiB",
                flush=True,
            )

    inv_m = 1.0 / len(chunks)
    out_tensors: Dict[str, torch.Tensor] = {}
    summary: Dict[str, Dict[str, object]] = {}
    for mk, base in sorted(target_keys.items(), key=lambda kv: kv[1]):
        so = (s_out_acc[base] * inv_m).astype(np.float32)
        out_tensors[f"{base}.s_out"] = torch.from_numpy(np.ascontiguousarray(so))
        med = float(np.median(so[so > 0])) if np.any(so > 0) else 1.0
        p95 = float(np.percentile(so, 95))
        p05 = float(np.percentile(so, 5))
        summary[base] = {
            "shape": [int(params_flat[mk].shape[0]), int(params_flat[mk].shape[1])],
            "f_layer": float(f_layer_acc[base] * inv_m),
            "f_g2": float(f_g2_acc[base] * inv_m),
            "s_out_p95_p05": float(p95 / max(p05, 1e-30)),
            "s_out_med": med,
        }

    args.out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(args.out_safetensors))
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")

    ranked = sorted((v["f_layer"] / (v["shape"][0] * v["shape"][1]), k, v) for k, v in summary.items() if k != "lm_head")
    print(f"[done] saved {len(out_tensors)} s_out vectors in {(time.monotonic()-t0)/60:.1f} min -> {args.out_safetensors}")
    print("--- TOP 10 MOST SENSITIVE (f_layer / params) ---")
    for score, k, v in ranked[-10:][::-1]:
        print(f"  {k.replace('model.language_model.', ''):45s} f/p={score:.3e} s_p95/p05={v['s_out_p95_p05']:.1f}x")
    print("--- BOTTOM 10 LEAST SENSITIVE (f_layer / params) ---")
    for score, k, v in ranked[:10]:
        print(f"  {k.replace('model.language_model.', ''):45s} f/p={score:.3e} s_p95/p05={v['s_out_p95_p05']:.1f}x")
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
