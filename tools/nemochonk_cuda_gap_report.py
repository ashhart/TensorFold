#!/usr/bin/env python3
"""Analytical HBM roofline and gap report for NemoChonk, DGX Spark (sm_121), and Blackwell (sm_100/sm_120) CUDA receipts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re

SCHEMA = 1
SHA64 = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_TARGET_UTIL_PCT = 75.0

# Default peak per-GPU memory bandwidth in decimal GB/s (1e9 bytes/s) by CUDA SM target.
ARCH_PEAK_BW_GBS: dict[str, float] = {
    "sm_100": 8000.0,
    "sm_120": 1792.0,
    "sm_121": 273.0,
}

# Chip-tier peak per-GPU memory bandwidth overrides in decimal GB/s (1e9 bytes/s).
CHIP_PEAK_BW_GBS: tuple[tuple[tuple[str, ...], float], ...] = (
    (("rtx-pro-5000", "rtx pro 5000", "pro-5000", "pro 5000"), 1344.0),
    (("rtx-pro-6000", "rtx pro 6000", "pro-6000", "pro 6000", "5090"), 1792.0),
    (("gb200", "b200"), 8000.0),
    (("gb10", "dgx-spark", "dgx spark", "rtx spark", "spark"), 273.0),
)

# Refused runtime KV and activation quantization patterns under the Zero-Lossy Pledge.
REFUSED_KV_ARG_RE = re.compile(
    r"(?:--kv-cache(?:=|\s+)(?:fp8|int8|q4|q8|q4_0|q8_0|4bit|8bit|nf4)\b"
    r"|--prompt-precision(?:=|\s+)(?:int8|fp8|q4|q8)\b)",
    re.IGNORECASE,
)

ALLOWED_EXACT_KV = frozenset({"", "bf16", "fp16", "bfloat16", "float16", "verbatim", "verbatim_bf16"})


@dataclass(frozen=True)
class ModelByteBudget:
    pattern: str
    family: str
    label: str
    active_bytes_gb: float
    kv_format: str = "bf16"


# Analytical active weight bytes read per single-token decode step (decimal GB = 1e9 bytes).
MODEL_BUDGETS: tuple[ModelByteBudget, ...] = (
    ModelByteBudget(r"nemochonk-nano-95b-a7b", "nemochonk", "NemoChonk-Nano-95B-A7B (BF16+MXFP4)", 6.00),
    ModelByteBudget(r"ernie-5\.5-flash-preview.*uniform4", "ernie5_5", "ERNIE-5.5-Flash-Preview (4-bit routed)", 20.50),
    ModelByteBudget(r"ernie-5\.5-flash-preview", "ernie5_5", "ERNIE-5.5-Flash-Preview (FP8+MXFP4)", 21.50),
    ModelByteBudget(r"glm-5\.3-flash-(?:xsfp4|nvfp4|fp4|jammed)", "glm", "GLM-5.3-Flash (FP4/XSFP4)", 18.00),
    ModelByteBudget(r"qwen4-35b-a3b.*utq", "qwen4", "Qwen4-35B-A3B (UTQ-3.92bpw)", 2.25),
    ModelByteBudget(r"qwen4-35b-a3b.*nvfp4", "qwen4", "Qwen4-35B-A3B (NVFP4)", 2.45),
    ModelByteBudget(r"qwen4-35b-a3b.*fp8", "qwen4", "Qwen4-35B-A3B (FP8)", 3.60),
    ModelByteBudget(r"qwen3\.8-flash-next-nvfp4", "flashnext", "Qwen3.8-Flash-Next (NVFP4)", 4.60),
    ModelByteBudget(r"muse-glimmer-1\.5-30b-nvfp4", "muse", "Muse-Glimmer-1.5-30B (NVFP4)", 2.60),
    ModelByteBudget(r"edama-petit-0\.1-31b-a3b-nvfp4|nemotron-3\.5-lightning-30b-a3b", "nemotron", "Nemotron-3.5 / 31B-A3B (NVFP4)", 2.50),
    ModelByteBudget(r"nanbeige4\.3-3b", "nanbeige", "Nanbeige4.3-3B (BF16)", 6.00),
)


@dataclass(frozen=True)
class GapRow:
    path: str
    family: str
    arch: str
    chip: str
    checkpoint_id: str
    model_label: str
    world_size: int
    draft: bool
    concurrency: str
    measured_tok_s: float
    measured_ms_tok: float
    peak_bw_gbs: float
    active_bytes_gb: float | None
    roofline_ms_tok: float | None
    roofline_tok_s: float | None
    achieved_bw_gbs: float | None
    bw_util_pct: float | None
    gap_roofline_ms_tok: float | None
    gap_roofline_tok_s: float | None
    target_tok_s: float | None
    gap_target_ms_tok: float | None
    gap_target_tok_s: float | None
    kv_verified: bool
    exactness_ok: bool
    errors: tuple[str, ...]


def _refuse_nonfinite(token: str) -> None:
    raise ValueError(f"non-finite JSON constant: {token}")


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exactness_digest(prompts: dict) -> str:
    rows = [
        [pid, entry["head"]["token_sha256"]]
        for pid, entry in sorted(prompts.items())
        if isinstance(entry, dict) and isinstance(entry.get("head"), dict)
        and "skipped" not in entry["head"] and "token_sha256" in entry["head"]
    ]
    return sha256_bytes(canonical_json(rows))


def receipt_digest(receipt: dict) -> str:
    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "attestation")}
    return sha256_bytes(canonical_json(body))


def classify_arch(chip: str) -> str | None:
    low = chip.strip().lower()
    if any(t in low for t in ("gb200", "b200", "sm_100", "sm100")):
        return "sm_100"
    if any(t in low for t in ("gb10", "dgx-spark", "dgx spark", "rtx spark", "spark", "sm_121", "sm121")):
        return "sm_121"
    if any(t in low for t in ("5090", "blackwell", "rtx-pro-6000", "rtx-pro-5000", "rtx pro 6000", "rtx pro 5000", "sm_120", "sm120")):
        return "sm_120"
    return None


def peak_bw_for_chip(chip: str, arch: str) -> float:
    low = chip.strip().lower()
    for tokens, bw_gbs in CHIP_PEAK_BW_GBS:
        if any(t in low for t in tokens):
            return bw_gbs
    return ARCH_PEAK_BW_GBS[arch]


def match_budget(checkpoint_id: str, extra: tuple[ModelByteBudget, ...] = ()) -> ModelByteBudget | None:
    low = checkpoint_id.lower()
    for item in (*extra, *MODEL_BUDGETS):
        if re.search(item.pattern, low):
            return item
    return None


def check_zero_lossy_and_kv(receipt: dict) -> list[str]:
    """Refuse any lossy KV/runtime flags or non-BF16/FP16 KV fields in a receipt."""
    errors: list[str] = []
    env = receipt.get("environment") if isinstance(receipt.get("environment"), dict) else {}
    for scope in (env, receipt):
        for k, v in scope.items():
            kl = str(k).lower()
            if v is True and ("lossy" in kl or "approx" in kl) and "zero" not in kl and not kl.startswith("no_"):
                errors.append(f"receipt enables refused lossy flag: {k!r}")
    for key in ("kv_cache", "kv_dtype", "kv_precision"):
        raw = env.get(key) if key in env else receipt.get(key)
        if raw is not None and str(raw).strip().lower() not in ALLOWED_EXACT_KV:
            errors.append(f"non-verbatim KV precision refused: {key}={raw!r}")
    for key in ("prompt_precision", "activation_precision"):
        raw = env.get(key) if key in env else receipt.get(key)
        if raw is not None and str(raw).strip().lower() not in ("", "bf16", "fp16", "fp32"):
            errors.append(f"lossy activation precision refused: {key}={raw!r}")
    def _flatten_args(val: object) -> str:
        if isinstance(val, list):
            return " ".join(str(x) for x in val)
        return str(val or "")

    text_fields = [
        str(receipt.get("claim", "")),
        _flatten_args(env.get("serve_args")),
        _flatten_args(receipt.get("serve_args")),
        _flatten_args(env.get("flags")),
    ]
    for blob in text_fields:
        if m := REFUSED_KV_ARG_RE.search(blob):
            errors.append(f"refused lossy KV/activation flag detected: {m.group(0)!r}")
        for tok in re.split(r"[\s=,;()\[\]\"']+", blob.lower()):
            if (tok in ("--layer-skip", "--early-exit", "--fast-math", "--use-fast-math",
                        "--use_fast_math", "--expert-drop", "--kv-evict",
                        "manifoldkv", "turboquant", "polarquant", "kivi")
                    or (tok.startswith("--") and ("lossy" in tok or "approx" in tok)
                        and "zero-lossy" not in tok and not tok.startswith("--no-"))):
                errors.append(f"refused lossy runtime flag detected: {tok!r}")
    return errors


def verify_schema1_exactness(receipt: dict) -> list[str]:
    """Verify exactness_sha256, receipt_sha256, prompt token parity, negative control, and draft_check."""
    errors = check_zero_lossy_and_kv(receipt)
    rsha = receipt.get("receipt_sha256")
    if not isinstance(rsha, str) or not SHA64.fullmatch(rsha) or rsha != receipt_digest(receipt):
        errors.append("missing or mismatched receipt_sha256")
    ctrl = receipt.get("control")
    if not isinstance(ctrl, dict):
        errors.append("missing negative control section")
    else:
        ca, cb = str(ctrl.get("base_token_sha256", "")), str(ctrl.get("alt_token_sha256", ""))
        if not (ctrl.get("diverged") is True and SHA64.fullmatch(ca) and SHA64.fullmatch(cb) and ca != cb):
            errors.append("negative control failed to prove distinct token hashes")
    prompts = receipt.get("prompts")
    if not isinstance(prompts, dict) or not prompts:
        errors.append("missing or empty prompts map")
    else:
        active = 0
        for pid, entry in sorted(prompts.items()):
            if not isinstance(entry, dict):
                errors.append(f"prompt {pid!r} is not an object")
                continue
            b, h = entry.get("base") or {}, entry.get("head") or {}
            if "skipped" in b or "skipped" in h:
                if not ("skipped" in b and "skipped" in h):
                    errors.append(f"prompt {pid!r} skipped on one arm only")
                continue
            active += 1
            bsha, hsha = str(b.get("token_sha256", "")), str(h.get("token_sha256", ""))
            if not (b.get("complete") is True and h.get("complete") is True):
                errors.append(f"prompt {pid!r} incomplete")
            if not (SHA64.fullmatch(bsha) and SHA64.fullmatch(hsha) and bsha == hsha):
                errors.append(f"prompt {pid!r} token_sha256 mismatch")
            if entry.get("token_equal") is False:
                errors.append(f"prompt {pid!r} marked token_equal=false")
        if active == 0:
            errors.append("no active non-skipped prompts")
        ex_sha = str(receipt.get("exactness_sha256", ""))
        if not SHA64.fullmatch(ex_sha) or ex_sha != exactness_digest(prompts):
            errors.append("missing or mismatched exactness_sha256")
    dc = receipt.get("draft_check")
    if dc is not None:
        if not isinstance(dc, dict):
            errors.append("draft_check must be an object")
        else:
            psha, dsha = str(dc.get("plain_token_sha256", "")), str(dc.get("draft_token_sha256", ""))
            if not (dc.get("equal") is True and SHA64.fullmatch(psha) and psha == dsha):
                errors.append("draft_check failed: drafted output differed from plain")
    return errors


def _concurrency_tag(path: Path, receipt: dict) -> str:
    if m := re.search(r"[-_](c\d+)\.json$", path.name.lower()):
        return m.group(1)
    claim = str(receipt.get("claim", "")).lower()
    return "c4" if ("four streams" in claim or "four-chats" in path.name.lower()) else "c1"


def _compute_row(
    *, rel: str, arch: str, chip: str, ckpt: str, world_size: int, draft: bool, concurrency: str,
    head_tps: float, errors: list[str], target_util_pct: float,
    bw_override_gbs: float | None, active_override_gb: float | None,
) -> GapRow:
    if not math.isfinite(head_tps) or head_tps <= 0.0:
        errors.append(f"invalid measured tok/s: {head_tps}")
    per_gpu_bw = float(bw_override_gbs) if bw_override_gbs is not None else peak_bw_for_chip(chip, arch)
    peak_bw = per_gpu_bw * world_size
    budget = match_budget(ckpt)
    active_gb = float(active_override_gb) if active_override_gb is not None else (budget.active_bytes_gb if budget else None)
    family = budget.family if budget else ("nemochonk" if "nemochonk" in ckpt.lower() else "other")
    label = budget.label if budget else ckpt[:48]
    meas_ms = round(1000.0 / head_tps, 3) if head_tps > 0.0 else 0.0

    roof_ms = roof_tps = ach_bw = util = gap_roof_ms = gap_roof_tps = tgt_tps = gap_tgt_ms = gap_tgt_tps = None
    if active_gb is not None and active_gb > 0.0 and head_tps > 0.0:
        roof_ms = round((active_gb / peak_bw) * 1000.0, 3)
        roof_tps = round(peak_bw / active_gb, 3)
        ach_bw = round(head_tps * active_gb, 3)
        util = round((ach_bw / peak_bw) * 100.0, 2)
        gap_roof_ms = round(max(0.0, meas_ms - roof_ms), 3)
        gap_roof_tps = round(max(0.0, roof_tps - head_tps), 3)
        tgt_tps = round(roof_tps * (target_util_pct / 100.0), 3)
        tgt_ms = (1000.0 / tgt_tps) if tgt_tps > 0.0 else 0.0
        gap_tgt_ms = round(max(0.0, meas_ms - tgt_ms), 3)
        gap_tgt_tps = round(max(0.0, tgt_tps - head_tps), 3)

    kv_ok = not any("KV" in e or "lossy" in e.lower() for e in errors)
    return GapRow(
        rel, family, arch, chip, ckpt, label, world_size, draft, concurrency,
        round(head_tps, 3), meas_ms, round(peak_bw, 2),
        round(active_gb, 3) if active_gb is not None else None,
        roof_ms, roof_tps, ach_bw, util, gap_roof_ms, gap_roof_tps,
        tgt_tps, gap_tgt_ms, gap_tgt_tps, kv_ok, len(errors) == 0, tuple(errors),
    )


def analyze_file(
    path: Path, *, arch_filter: str = "all", focus: str = "all", plain_only: bool = False,
    target_util_pct: float = DEFAULT_TARGET_UTIL_PCT, bw_override_gbs: float | None = None,
    active_override_gb: float | None = None, base_dir: Path | None = None,
) -> GapRow | None:
    rel = str(path.relative_to(base_dir)) if base_dir and path.is_relative_to(base_dir) else str(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse_nonfinite)
    except (OSError, ValueError) as exc:
        return GapRow(rel, "unknown", "unknown", "", "", "unreadable", 1, False, "c1", 0.0, 0.0, 0.0,
                      None, None, None, None, None, None, None, None, None, None, False, False, (f"JSON parse error: {exc}",))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    if not isinstance(data.get("summary"), dict) or not isinstance(data.get("prompts"), dict):
        return None

    env = data.get("environment") or {}
    chip = str(env.get("chip", ""))
    arch = classify_arch(chip)
    if arch is None or (arch_filter != "all" and arch != arch_filter):
        return None
    draft = bool(env.get("draft", False))
    if plain_only and draft:
        return None
    ckpt = str(env.get("checkpoint_id", ""))
    if focus == "nemochonk" and "nemochonk" not in ckpt.lower():
        return None

    world_size = max(1, int(env.get("world_size") or 1))
    head_tps = float(data["summary"].get("mean_head_tok_s") or 0.0)
    errors = verify_schema1_exactness(data)
    return _compute_row(
        rel=rel, arch=arch, chip=chip, ckpt=ckpt, world_size=world_size, draft=draft,
        concurrency=_concurrency_tag(path, data), head_tps=head_tps, errors=errors,
        target_util_pct=target_util_pct, bw_override_gbs=bw_override_gbs, active_override_gb=active_override_gb,
    )


def discover_receipts(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(p.rglob("*.json")))
    return sorted(set(found))


def summarize_best(rows: list[GapRow]) -> list[dict]:
    best: dict[tuple[str, float, str, int, bool, str], GapRow] = {}
    for row in rows:
        if not row.exactness_ok:
            continue
        key = (row.arch, row.peak_bw_gbs, row.model_label, row.world_size, row.draft, row.concurrency)
        if key not in best or row.measured_tok_s > best[key].measured_tok_s:
            best[key] = row
    return [asdict(best[k]) for k in sorted(best)]


def format_report(rows: list[GapRow], summary: list[dict], *, target_util_pct: float, markdown: bool = False) -> str:
    hdr = ["Arch", "TP", "Mode", "Model", "Tok/s", "ms/tok", "Roof tok/s", "Roof ms", "BW%", "Gap tok/s", "Gap ms", f"Tgt({target_util_pct:.0f}%) Gap ms"]
    body = [
        [
            r["arch"], str(r["world_size"]), ("draft/" if r["draft"] else "plain/") + r["concurrency"],
            r["model_label"], f"{r['measured_tok_s']:.2f}", f"{r['measured_ms_tok']:.2f}",
            f"{r['roofline_tok_s']:.1f}" if r["roofline_tok_s"] is not None else "n/a",
            f"{r['roofline_ms_tok']:.2f}" if r["roofline_ms_tok"] is not None else "n/a",
            f"{r['bw_util_pct']:.1f}%" if r["bw_util_pct"] is not None else "n/a",
            f"{r['gap_roofline_tok_s']:.1f}" if r["gap_roofline_tok_s"] is not None else "n/a",
            f"{r['gap_roofline_ms_tok']:.2f}" if r["gap_roofline_ms_tok"] is not None else "n/a",
            f"{r['gap_target_ms_tok']:.2f}" if r["gap_target_ms_tok"] is not None else "n/a",
        ]
        for r in summary
    ]
    failed = [r for r in rows if not r.exactness_ok]
    if markdown:
        lines = ["| " + " | ".join(hdr) + " |", "| " + " | ".join(["---"] * len(hdr)) + " |"]
        lines.extend("| " + " | ".join(b) + " |" for b in body)
    else:
        w = [max(len(h), *(len(b[i]) for b in body)) if body else len(h) for i, h in enumerate(hdr)]
        fmt = "  ".join(f"{{:<{n}}}" for n in w)
        lines = [
            f"NemoChonk & Blackwell CUDA Roofline Gap Report ({len(rows)} receipt(s), {len(failed)} failure(s))",
            fmt.format(*hdr), "  ".join("-" * n for n in w),
        ]
        lines.extend(fmt.format(*b) for b in body)
    if failed:
        lines.extend(["", "EXACTNESS / ZERO-LOSSY FAILURES:"] + [f"  - {r.path}: {'; '.join(r.errors)}" for r in failed])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analytical HBM bandwidth roofline and gap report for NemoChonk/Spark/Blackwell CUDA receipts.")
    p.add_argument("paths", nargs="*", type=Path, help="Receipt JSON files or directories (default: docs/receipts and docs/baselines).")
    p.add_argument("--arch", choices=("all", "sm_100", "sm_120", "sm_121"), default="all", help="Filter by CUDA SM target.")
    p.add_argument("--focus", choices=("all", "nemochonk"), default="all", help="Include all Blackwell/Spark models or NemoChonk only.")
    p.add_argument("--plain-only", action="store_true", help="Exclude drafted speculative receipts.")
    p.add_argument("--target-util-pct", type=float, default=DEFAULT_TARGET_UTIL_PCT, help="Target bandwidth utilization budget percent (default: 75).")
    p.add_argument("--bandwidth-gbs", type=float, default=None, help="Override per-GPU peak memory bandwidth in GB/s.")
    p.add_argument("--active-bytes-gb", type=float, default=None, help="Override active weight bytes per token in GB.")
    p.add_argument("--format", choices=("table", "markdown", "json"), default="table")
    p.add_argument("--strict", action="store_true", help="Fail if any matched receipt is uncataloged or zero receipts match.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.target_util_pct) or not (0.0 < args.target_util_pct <= 100.0):
        parser.error("--target-util-pct must be in (0, 100]")
    if args.bandwidth_gbs is not None and (not math.isfinite(args.bandwidth_gbs) or args.bandwidth_gbs <= 0.0):
        parser.error("--bandwidth-gbs must be positive and finite")
    if args.active_bytes_gb is not None and (not math.isfinite(args.active_bytes_gb) or args.active_bytes_gb <= 0.0):
        parser.error("--active-bytes-gb must be positive and finite")

    repo_dir = Path(__file__).resolve().parents[1]
    default_dirs = [d for d in (repo_dir / "docs" / "receipts", repo_dir / "docs" / "baselines") if d.exists()]
    targets = args.paths if args.paths else default_dirs
    rows = [
        res for p in discover_receipts(targets)
        if (res := analyze_file(
            p, arch_filter=args.arch, focus=args.focus, plain_only=args.plain_only,
            target_util_pct=args.target_util_pct, bw_override_gbs=args.bandwidth_gbs,
            active_override_gb=args.active_bytes_gb, base_dir=repo_dir,
        )) is not None
    ]
    summary = summarize_best(rows)
    failures = [r for r in rows if not r.exactness_ok]
    uncataloged = [r for r in rows if r.active_bytes_gb is None]
    exit_code = 1 if (failures or (args.strict and (not rows or uncataloged))) else 0

    if args.format == "json":
        print(json.dumps({
            "schema": SCHEMA,
            "arch_peak_bw_gbs": ARCH_PEAK_BW_GBS,
            "target_util_pct": args.target_util_pct,
            "receipt_count": len(rows),
            "failure_count": len(failures),
            "uncataloged_count": len(uncataloged),
            "exit_code": exit_code,
            "summary": summary,
            "receipts": [asdict(r) for r in rows],
        }, indent=2, sort_keys=True))
    else:
        print(format_report(rows, summary, target_util_pct=args.target_util_pct, markdown=(args.format == "markdown")))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
