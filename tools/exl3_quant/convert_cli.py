"""CLI parser, config/resume helpers, and Fisher/empirical planner glue for tools/exl3_quant/convert.py."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np
except ImportError:
    _np = None

if __package__ in (None, ""):
    from block_finetune import finetune_linear_scales  # type: ignore
    from bridge import CODEBOOK_MARKERS, QuantStats, QuantizedTensor  # type: ignore
    from budget import LayerSpec, moe_group_key, plan_empirical_mixed_bpw, valid_bpw_for_codebook  # type: ignore
    from calibrate import _safe_cache_stem  # type: ignore
    from quant_helpers import (  # type: ignore
        absorb_bias_dc, compute_qep_target_weight, load_fisher_sensitivities,
    )
else:
    from .block_finetune import finetune_linear_scales
    from .bridge import CODEBOOK_MARKERS, QuantStats, QuantizedTensor
    from .budget import LayerSpec, moe_group_key, plan_empirical_mixed_bpw, valid_bpw_for_codebook
    from .calibrate import _safe_cache_stem
    from .quant_helpers import absorb_bias_dc, compute_qep_target_weight, load_fisher_sensitivities


def build_quantization_config(
    bits: float,
    codebook: str,
    out_scales: bool = True,
    head_bits: Optional[float] = None,
) -> Dict[str, Any]:
    """Build Hugging Face config.json quantization_config block for EXL3 checkpoints."""
    cfg: Dict[str, Any] = {
        "quant_method": "exl3",
        "bits": round(float(bits), 4),
        "out_scales": bool(out_scales),
        "codebook": codebook.lower(),
    }
    if head_bits is not None:
        cfg["head_bits"] = round(float(head_bits), 4)
    return cfg


def write_updated_config(model_dir: Path, out_dir: Path, quant_cfg: Dict[str, Any]) -> Path:
    """Copy or initialize config.json with quantization_config attached atomically."""
    src = model_dir / "config.json"
    cfg: Dict[str, Any] = json.loads(src.read_text(encoding="utf-8")) if src.is_file() else {}
    cfg["quantization_config"] = quant_cfg
    dst = out_dir / "config.json"
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def _resume_key(prefix: str) -> str:
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:24]


def save_resume_entry(resume_dir: Path, prefix: str, qt: QuantizedTensor) -> None:
    """Atomically write one quantized projection to the resume staging cache."""
    resume_dir.mkdir(parents=True, exist_ok=True)
    key = _resume_key(prefix)
    meta = {
        "prefix": prefix,
        "k": qt.k,
        "n": qt.n,
        "halves": qt.halves,
        "codebook": qt.codebook,
        "trellis_len": len(qt.trellis_bytes),
        "suh_len": len(qt.suh_bytes),
        "svh_len": len(qt.svh_bytes),
    }
    header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    dst = resume_dir / f"{key}.exl3tmp"
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        f.write(qt.trellis_bytes)
        f.write(qt.suh_bytes)
        f.write(qt.svh_bytes)
    os.replace(tmp, dst)


def load_resume_entry(resume_dir: Path, prefix: str, expected_halves: int, codebook: str) -> Optional[QuantizedTensor]:
    """Load a previously quantized projection from the resume cache if metadata matches."""
    path = resume_dir / f"{_resume_key(prefix)}.exl3tmp"
    if not path.is_file():
        return None
    data = path.read_bytes()
    if len(data) < 4:
        return None
    hlen = struct.unpack_from("<I", data, 0)[0]
    meta = json.loads(data[4 : 4 + hlen].decode("utf-8"))
    if meta.get("prefix") != prefix or meta.get("halves") != expected_halves or meta.get("codebook") != codebook:
        return None
    at = 4 + hlen
    t_bytes = data[at : at + meta["trellis_len"]]
    at += meta["trellis_len"]
    su_bytes = data[at : at + meta["suh_len"]]
    at += meta["suh_len"]
    sv_bytes = data[at : at + meta["svh_len"]]
    stats = QuantStats(int(meta["k"]), int(meta["n"]), int(meta["k"]), int(meta["n"]), 0.0, 0.0, 0.0, 0.0, True)
    return QuantizedTensor(
        trellis=t_bytes, suh=su_bytes, svh=sv_bytes, k=int(meta["k"]), n=int(meta["n"]),
        codebook=str(meta["codebook"]), stats=stats, halves=int(meta["halves"]),
        trellis_bytes=t_bytes, suh_bytes=su_bytes, svh_bytes=sv_bytes,
    )


def find_tensorfold_bin() -> Optional[Path]:
    """Locate the native tensorfold binary in zig-out/bin or PATH."""
    repo_bin = Path(__file__).resolve().parents[2] / "zig-out/bin/tensorfold"
    if repo_bin.is_file():
        return repo_bin
    found = shutil.which("tensorfold")
    return Path(found) if found else None


def run_post_check(out_dir: Path) -> Dict[str, Any]:
    """Run `tensorfold exl3 inspect` and `tensorfold info` when the tensorfold binary is available."""
    tf_bin = find_tensorfold_bin()
    if tf_bin is None:
        return {"ran": False, "reason": "tensorfold binary not found"}
    results: Dict[str, Any] = {"ran": True, "binary": str(tf_bin), "commands": {}}
    for sub in (["exl3", "inspect", str(out_dir)], ["info", str(out_dir)]):
        proc = subprocess.run([str(tf_bin), *sub], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        results["commands"][" ".join(sub[:2])] = {
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    return results


def load_channel_fisher_map(path: Optional[str]) -> Dict[str, Any]:
    """Load optional per-output-channel Fisher sensitivity vectors from a safetensors file."""
    if not path or _np is None:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Fisher safetensors file not found: {p}")
    with open(p, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: Dict[str, Any] = {}
        for name, entry in hdr.items():
            if name == "__metadata__":
                continue
            b0, b1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            f.seek(base + b0)
            raw = f.read(b1 - b0)
            dt = str(entry["dtype"]).upper()
            if dt == "F32":
                arr = _np.frombuffer(raw, dtype="<f4").copy()
            elif dt == "F64":
                arr = _np.frombuffer(raw, dtype="<f8").astype(_np.float32)
            elif dt == "F16":
                arr = _np.frombuffer(raw, dtype="<f2").astype(_np.float32)
            else:
                continue
            out[name] = arr
            if name.endswith(".out_sens"):
                out[name[:-9]] = arr
    return out


def probe_and_plan_empirical(
    quantizer: Any,
    reader: Any,
    layers: Sequence[LayerSpec],
    stacked_specs: Dict[str, List[LayerSpec]],
    cache: Any,
    target_bpw: float,
    codebook: str,
    fisher_json: Optional[str],
    out_scales: bool,
    fast_sram: bool,
    suh_alpha: float,
    seed: int,
    homogeneous_moe: bool,
    fixed_overrides: Optional[Dict[str, float]] = None,
    probe_experts: int = 8,
) -> Dict[str, float]:
    """Probe empirical distortion curves on GPU and allocate mixed bit widths hitting target_bpw."""
    allowed = tuple(w for w in valid_bpw_for_codebook(codebook) if 2.0 <= w <= 6.0)
    curves: Dict[str, Dict[float, float]] = {}
    stacked_lookup: Dict[str, Tuple[str, int, LayerSpec]] = {}
    for sname, specs in stacked_specs.items():
        for idx, sp in enumerate(specs):
            stacked_lookup[sp.name] = (sname, idx, sp)

    # For homogeneous MoE groups, probe up to `probe_experts` evenly spaced experts and average the curve.
    moe_groups: Dict[str, List[LayerSpec]] = {}
    probe_list: List[LayerSpec] = []
    if homogeneous_moe and probe_experts > 0:
        for spec in layers:
            gk = moe_group_key(spec.name)
            if gk is None:
                probe_list.append(spec)
            else:
                moe_groups.setdefault(gk, []).append(spec)
        for members in moe_groups.values():
            if len(members) <= probe_experts:
                probe_list.extend(members)
            else:
                step = float(len(members) - 1) / float(max(probe_experts - 1, 1))
                picked = sorted({int(round(i * step)) for i in range(probe_experts)})
                probe_list.extend(members[i] for i in picked)
    else:
        probe_list = list(layers)

    for spec in probe_list:
        if spec.name in stacked_lookup:
            sname, idx, sp = stacked_lookup[spec.name]
            cnt = sp.n * sp.k
            shp = (sp.n, sp.k) if sp.transpose_nk else (sp.k, sp.n)
            w_raw = reader.read_slice_f32_bytes(sname, idx * cnt, cnt)
        else:
            meta = reader.tensors[spec.name]
            shp = (meta.shape[0], meta.shape[1])
            w_raw = reader.read_f32_bytes(spec.name)
        loaded = cache.load(spec.prefix) if cache is not None else None
        proxies, _ = quantizer.probe_distortion(
            w_raw, hessian=(loaded[0] if loaded is not None else None), widths=allowed,
            codebook=codebook, transpose_nk=spec.transpose_nk, out_scales=out_scales,
            fast_sram=fast_sram, suh_alpha=suh_alpha, seed=seed, shape=shp,
        )
        curves[spec.name] = proxies

    for members in moe_groups.values():
        measured = [curves[m.name] for m in members if m.name in curves]
        if not measured:
            continue
        avg_curve = {w: sum(c[w] for c in measured) / float(len(measured)) for w in allowed}
        for m in members:
            curves.setdefault(m.name, avg_curve)

    fisher_sens = load_fisher_sensitivities(fisher_json) if fisher_json else None
    return plan_empirical_mixed_bpw(
        layers, measured_curves=curves, target_bpw=target_bpw, fisher_sensitivities=fisher_sens,
        codebook=codebook, min_bpw=allowed[0], max_bpw=allowed[-1],
        fixed_overrides=fixed_overrides, group_homogeneous_moe=homogeneous_moe,
    )


def sibling_group_key(name: str, k: int) -> Optional[Tuple[str, str, int]]:
    """Return a shared-input sibling group key (parent, kind, k) for 2D linear projections."""
    if not name.endswith(".weight"):
        return None
    prefix = name[:-7]
    if "." in prefix:
        parent, proj = prefix.rsplit(".", 1)
    else:
        parent, proj = "", prefix
    if proj in ("q_proj", "k_proj", "v_proj"):
        return (parent, "qkv", int(k))
    if proj in ("gate_proj", "up_proj"):
        return (parent, "gate_up", int(k))
    if proj in ("w1", "w3"):
        return (parent, "w13", int(k))
    return None


def shared_group_candidates(parent: str, kind: str) -> Tuple[str, ...]:
    """Return candidate shared-Hessian cache keys for a sibling projection group."""
    tails: Tuple[str, ...]
    if kind == "qkv":
        tails = ("qkv_proj", "qkv")
    elif kind == "gate_up":
        tails = ("gate_up_proj", "gate_up")
    elif kind == "w13":
        tails = ("w13", "w1_w3")
    else:
        return ()
    return tuple(f"{parent}.{t}" if parent else t for t in tails)


def hessians_match(h0: Any, h1: Any) -> bool:
    """Return True when two Hessian arrays have identical shape and matching entries."""
    if _np is None or h0 is None or h1 is None:
        return False
    a0 = _np.asarray(h0)
    a1 = _np.asarray(h1)
    if a0.shape != a1.shape:
        return False
    return bool(_np.allclose(a0, a1, rtol=1e-5, atol=1e-6))


def resolve_shared_hessian(
    cache: Any,
    parent: str,
    kind: str,
    prefixes: Sequence[str],
    k: int,
) -> Optional[Any]:
    """Resolve one shared FP64 Hessian for a sibling group when all siblings share an identical H."""
    if cache is None or _np is None or len(prefixes) < 2:
        return None
    loaded = [cache.load(pfx) for pfx in prefixes]
    if all(item is not None for item in loaded):
        if any(int(item[1]) != int(k) for item in loaded):
            return None
        h0 = loaded[0][0]
        if all(hessians_match(h0, item[0]) for item in loaded[1:]):
            return h0
        return None
    for cand in shared_group_candidates(parent, kind):
        sh = cache.load(cand)
        if sh is None or int(sh[1]) != int(k):
            continue
        if all(item is None or (int(item[1]) == int(k) and hessians_match(sh[0], item[0])) for item in loaded):
            return sh[0]
    return None


def resolve_stacked_gate_up_hessian(
    cache: Any,
    tensor_name: str,
    specs: Sequence[LayerSpec],
) -> Optional[Any]:
    """Resolve a shared input Hessian for a stacked MoE gate_up_proj tensor when available."""
    if cache is None or _np is None or not specs:
        return None
    clean = tensor_name[:-7] if tensor_name.endswith(".weight") else tensor_name
    if not clean.endswith(".gate_up_proj"):
        return None
    k = int(specs[0].k)
    sh = cache.load(clean)
    if sh is not None and int(sh[1]) == k:
        return sh[0]
    h0 = cache.load(specs[0].prefix)
    if h0 is None or int(h0[1]) != k:
        return None
    # Verify per-expert entries do not provide distinct Hessians before sharing 0.gate_proj.
    for check_idx in (1, 2):
        if check_idx < len(specs):
            ho = cache.load(specs[check_idx].prefix)
            if ho is not None and (int(ho[1]) != k or not hessians_match(h0[0], ho[0])):
                return None
    return h0[0]


def load_cache_aux_npy(
    cache: Any,
    prefix: str,
    suffix: str,
    fallback_prefixes: Sequence[str] = (),
) -> Optional[Any]:
    """Load an optional auxiliary .npy array (.dc.npy, .mx.npy, .x.npy) from a HessianCache."""
    if cache is None or _np is None:
        return None
    method_map = {
        ".dc.npy": "load_delta_c",
        ".mx.npy": "load_mean_x",
        ".x.npy": "load_activations",
    }
    names = (prefix, *fallback_prefixes)
    mname = method_map.get(suffix)
    if mname and callable(getattr(cache, mname, None)):
        fn = getattr(cache, mname)
        for name in names:
            val = fn(name)
            if val is not None:
                return _np.asarray(val)
    root = getattr(cache, "root", None)
    if root is None:
        return None
    root_p = Path(root)
    for name in names:
        clean = name[:-7] if name.endswith(".weight") else name
        for cand in (
            root_p / f"{clean}{suffix}",
            root_p / f"{clean.replace('/', '_')}{suffix}",
            root_p / f"{_safe_cache_stem(clean)}{suffix}",
        ):
            if cand.is_file():
                return _np.load(cand)
    return None


def apply_qep_weight(
    w_arr: Any,
    transpose_nk: bool,
    hessian: Any,
    cache: Any,
    prefix: str,
    qep_alpha: float,
    qep_damp: float,
    fallback_prefixes: Sequence[str] = (),
) -> Any:
    """Apply optional QEP/GPTAQ target-weight shift using cached delta_C when available."""
    if qep_alpha <= 0.0 or _np is None or hessian is None or cache is None:
        return w_arr
    dc = load_cache_aux_npy(cache, prefix, ".dc.npy", fallback_prefixes)
    if dc is None:
        return w_arr
    w_np = _np.ascontiguousarray(w_arr, dtype=_np.float32)
    w_nk = w_np if transpose_nk else _np.ascontiguousarray(w_np.T, dtype=_np.float32)
    k = int(w_nk.shape[1])
    if dc.ndim != 2 or tuple(int(d) for d in dc.shape) != (k, k):
        return w_arr
    w_tgt_nk = compute_qep_target_weight(
        w_nk, dc, _np.asarray(hessian), qep_alpha=qep_alpha, qep_damp=qep_damp
    )
    return w_tgt_nk if transpose_nk else _np.ascontiguousarray(w_tgt_nk.T, dtype=_np.float32)


def postprocess_quantized_layer(
    qt: QuantizedTensor,
    w_orig_arr: Any,
    transpose_nk: bool,
    bias_orig_f32: Optional[Any],
    mean_x: Optional[Any],
    x_act: Optional[Any],
    absorb_bias: bool,
    finetune_scales: bool,
    finetune_steps: int,
) -> Tuple[Optional[Any], Dict[str, Any]]:
    """Apply optional DC bias absorption and monotonic post-quant scale fine-tuning to qt."""
    extra: Dict[str, Any] = {}
    b_cur = bias_orig_f32.copy() if bias_orig_f32 is not None else None
    if _np is None or qt.weight_q is None:
        return b_cur, extra
    w_orig_nk = _np.ascontiguousarray(w_orig_arr, dtype=_np.float32)
    if not transpose_nk:
        w_orig_nk = _np.ascontiguousarray(w_orig_nk.T, dtype=_np.float32)
    w_hat_nk = _np.ascontiguousarray(qt.weight_q, dtype=_np.float32)
    if not transpose_nk:
        w_hat_nk = _np.ascontiguousarray(w_hat_nk.T, dtype=_np.float32)
    n_orig, k_orig = int(w_orig_nk.shape[0]), int(w_orig_nk.shape[1])
    if absorb_bias and b_cur is not None and mean_x is not None:
        mx = _np.asarray(mean_x, dtype=_np.float32).reshape(-1)
        if mx.shape == (k_orig,):
            b_cur = absorb_bias_dc(b_cur, w_orig_nk, w_hat_nk, mx)
            extra["bias_absorbed"] = True
    if finetune_scales and finetune_steps > 0 and x_act is not None:
        x = _np.ascontiguousarray(x_act, dtype=_np.float32)
        if x.ndim >= 1 and int(x.shape[-1]) == k_orig and x.size > 0:
            x2 = x.reshape(-1, k_orig)
            y_target = x2 @ w_orig_nk.T
            if bias_orig_f32 is not None:
                y_target = y_target + bias_orig_f32[None, :]
            suh_ft, svh_ft, b_ft, rep = finetune_linear_scales(
                w_hat_nk, qt.suh, qt.svh, x2, y_target, bias=b_cur, steps=int(finetune_steps)
            )
            if rep.accepted:
                qt.suh = suh_ft
                qt.svh = svh_ft
                qt.suh_bytes = _np.ascontiguousarray(suh_ft, dtype="<f2").tobytes()
                qt.svh_bytes = _np.ascontiguousarray(svh_ft, dtype="<f2").tobytes()
                if b_ft is not None:
                    b_cur = b_ft
                extra["finetuned"] = True
                extra["finetune_mse_before"] = rep.mse_before
                extra["finetune_mse_after"] = rep.mse_after
            else:
                extra["finetuned"] = False
    return b_cur, extra


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for tools/exl3_quant/convert.py."""
    p = argparse.ArgumentParser(description="Convert a Hugging Face checkpoint to EXL3 using native Metal/CUDA.")
    p.add_argument("model", help="Path to source Hugging Face checkpoint directory.")
    p.add_argument("--out", required=True, help="Destination directory for the EXL3 checkpoint.")
    p.add_argument("--bpw", type=float, default=4.0, help="Default bits per weight (default: 4.0).")
    p.add_argument("--target-bpw", type=float, default=None, help="Optimize mixed bit widths to hit target bpw.")
    p.add_argument("--codebook", choices=tuple(CODEBOOK_MARKERS.keys()), default="mul1", help="EXL3 codebook.")
    p.add_argument("--auto-codebook", action="store_true", help="Pick lower proxy_err of mul1 vs mcg per tensor.")
    p.add_argument("--backend", choices=("auto", "mlx", "torch", "none"), default="auto", help="Calibration backend.")
    p.add_argument("--calib-file", default=None, help="Local calibration file (.txt, .jsonl, .json, .bin).")
    p.add_argument("--calib-samples", type=int, default=32, help="Number of calibration sequences.")
    p.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length.")
    p.add_argument("--hessian-cache", default=None, help="Directory for resumable on-disk Hessian cache.")
    p.add_argument("--fisher-json", default=None, help="Optional Fisher JSON summary for KL-weighted mixed-BPW.")
    p.add_argument("--fisher-safetensors", default=None, help="Optional per-channel Fisher safetensors for svh_gamma.")
    p.add_argument("--empirical-bpw", action="store_true", help="Probe GPU distortion curves for target-bpw planning.")
    p.add_argument("--homogeneous-moe", action="store_true", help="Keep MoE experts in each layer/proj uniform-width.")
    p.add_argument("--probe-experts", type=int, default=8, help="Sampled experts per MoE group for --empirical-bpw (0=all).")
    p.add_argument("--head-bits", type=float, default=None, help="Bit width override for lm_head/output.")
    p.add_argument("--attn-bits", type=float, default=None, help="Bit width override for attention projections.")
    p.add_argument("--mamba-bits", type=float, default=None, help="Bit width override for Mamba in_proj/out_proj.")
    p.add_argument("--mlp-bits", type=float, default=None, help="Bit width override for dense MLP projections.")
    p.add_argument("--expert-bits", type=float, default=None, help="Bit width override for MoE expert projections.")
    p.add_argument("--rule", action="append", default=[], help="Regex width override REGEX=BITS (repeatable).")
    p.add_argument("--no-out-scales", action="store_true", help="Disable per-column RMS folding into svh.")
    p.add_argument("--no-refit", action="store_true", help="Disable post-quantization svh least-squares refit.")
    p.add_argument("--no-quantize-head", action="store_true", help="Leave lm_head unquantized.")
    p.add_argument("--max-experts", type=int, default=None, help="Limit unpacked experts per stacked 3D MoE tensor.")
    p.add_argument("--batch-experts", type=int, default=1, help="Concurrent MoE expert batch size (default: 1).")
    p.add_argument("--fast", action="store_true", help="Use fast threadgroup-SRAM / beam Viterbi mode.")
    p.add_argument("--suh-alpha", type=float, default=0.0, help="Hessian-salience suh exponent (0.0-0.5).")
    p.add_argument("--svh-gamma", type=float, default=0.0, help="Output-channel Fisher svh exponent (0.0-0.5).")
    p.add_argument("--refine-pass", action="store_true", help="Monotonic 2-pass svh refit + re-LDLQ.")
    p.add_argument("--per-group-g", action="store_true", help="Per-128-col-group Hessian-weighted g-scale search.")
    p.add_argument("--intra-tile-weights", action="store_true", help="Cholesky diagonal intra-tile row weighting.")
    p.add_argument("--block-actorder", action="store_true", help="Format-transparent 16-row tile-strip actorder.")
    p.add_argument("--sequential-qep", action="store_true", help="Layer-by-layer PyTorch quantized-state QEP calibration.")
    p.add_argument("--qep-alpha", type=float, default=0.0, help="QEP/GPTAQ error-cancelling weight shift alpha (default: 0.0).")
    p.add_argument("--qep-damp", type=float, default=0.05, help="QEP/GPTAQ Hessian solve relative damping (default: 0.05).")
    p.add_argument("--block-finetune", action="store_true", help="Joint PyTorch block (suh/svh/norm/bias) fine-tuning with --sequential-qep.")
    p.add_argument("--block-finetune-steps", type=int, default=30, help="Adam steps per block for --block-finetune (default: 30).")
    p.add_argument("--absorb-bias", action="store_true", help="Absorb quantization DC shift into bias using cached .mx.npy.")
    p.add_argument("--finetune-scales", action="store_true", help="Post-quantization Adam scale refinement using cached .x.npy.")
    p.add_argument("--finetune-steps", type=int, default=30, help="Adam steps for --finetune-scales (default: 30).")
    p.add_argument("--damp", type=float, default=0.01, help="Initial Hessian Cholesky relative damping.")
    p.add_argument("--moe-shrink-tau", type=float, default=0.0, help="Sparse-MoE Hessian shrinkage token prior tau (e.g. 8000; 0=off).")
    p.add_argument("--moe-shrink-sigma-reg", type=float, default=0.025, help="Trace-scaled ridge for sparse-MoE Hessian shrinkage.")
    p.add_argument("--moe-shrink-min-rank", type=float, default=None, help="Spectral entropy-rank specialist guard (default: min(200, 0.25*d)).")
    p.add_argument("--seed", type=int, default=0, help="Deterministic sign-flip RNG seed (0 = engine default).")
    p.add_argument("--workspace-mib", type=int, default=512, help="Soft GPU workspace budget in MiB.")
    p.add_argument("--shard-gib", type=float, default=4.0, help="Maximum output safetensors shard size in GiB.")
    p.add_argument("--resume", action="store_true", help="Resume interrupted conversion using staging cache.")
    p.add_argument("--lib", default=None, help="Explicit path to libtf_exl3_quant shared library.")
    p.add_argument("--post-check", action="store_true", help="Run tensorfold exl3 inspect/info after writing.")
    p.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return p
