#!/usr/bin/env python3
"""Verify exactness hashes and compute sm_120 / sm_121 bandwidth roofline gaps for TensorFold receipts."""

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

# Peak memory bandwidth per GPU (GB/s, decimal 1e9 bytes/s) by architecture and chip SKU.
ARCH_BANDWIDTH_GBS: dict[str, float] = {"sm_120": 1792.0, "sm_121": 273.0}
CHIP_BANDWIDTH_PATTERNS: tuple[tuple[str, float], ...] = (
    (r"rtx[- ]pro[- ]5000", 1344.0),
    (r"5090[- ]?(?:laptop|mobile)", 896.0),
    (r"rtx[- ]pro[- ]6000|rtx[- ]?5090", 1792.0),
    (r"gb10|dgx[- ]?spark|rtx[- ]?spark|spark", 273.0),
)


@dataclass(frozen=True)
class CheckpointProfile:
    pattern: str
    label: str
    active_bytes_gb: float
    notes: str


# Active weight bytes read per single-token decode step (GB/token, decimal 1e9 bytes).
# Strictly TensorFold's own documented checkpoints and native bit-exact disk formats.
CHECKPOINT_PROFILES: tuple[CheckpointProfile, ...] = (
    CheckpointProfile(r"nemochonk-nano-95b-a7b", "NemoChonk-Nano-95B-A7B (BF16+MXFP4)", 6.00, "~7B active MXFP4+BF16"),
    CheckpointProfile(r"ernie-5\.5-flash-preview.*tfq6-uniform4", "ERNIE-5.5-Flash-Preview (TFQ6-Uniform4-A8)", 20.50, "TFQ6 4-bit routed + FP8 dense"),
    CheckpointProfile(r"ernie-5\.5-flash-preview", "ERNIE-5.5-Flash-Preview (FP8+MXFP4)", 21.50, "FP8 dense + MXFP4 routed"),
    CheckpointProfile(r"glm-5\.3-flash-(?:xsfp4|nvfp4|fp4|jammed)", "GLM-5.3-Flash (FP4/XSFP4)", 18.00, "~32B active FP4+BF16"),
    CheckpointProfile(r"qwen4-35b-a3b.*utq-3\.92bpw", "Qwen4-35B-A3B (UTQ-3.92bpw)", 2.25, "~3B active UTQ 3.92bpw + BF16"),
    CheckpointProfile(r"qwen4-35b-a3b.*utq", "Qwen4-35B-A3B (UTQ)", 2.25, "~3B active UTQ + BF16"),
    CheckpointProfile(r"qwen4-35b-a3b.*nvfp4", "Qwen4-35B-A3B (NVFP4)", 2.45, "~3B active NVFP4 + BF16"),
    CheckpointProfile(r"qwen4-35b-a3b.*fp8", "Qwen4-35B-A3B (FP8)", 3.60, "~3B active FP8 + BF16"),
    CheckpointProfile(r"qwen3\.8-flash-next-nvfp4", "Qwen3.8-Flash-Next (NVFP4)", 4.60, "Active NVFP4 MoE + BF16"),
    CheckpointProfile(r"qwen3\.8-27b-(?:mlx-4bit|gptq-int4)", "Qwen3.8-27B (4-bit)", 15.20, "Dense 27B 4-bit + BF16"),
    CheckpointProfile(r"muse-glimmer-1\.5-30b-nvfp4", "Muse-Glimmer-1.5-30B (NVFP4)", 2.60, "Active NVFP4 MoE + BF16"),
    CheckpointProfile(r"edama-petit-0\.1-31b-a3b-nvfp4|nemotron-3\.5-lightning-30b-a3b", "Nemotron-3.5 / 31B-A3B (NVFP4)", 2.50, "~3.2B active NVFP4 + BF16"),
    CheckpointProfile(r"nanbeige4\.3-3b", "Nanbeige4.3-3B (BF16)", 6.00, "Dense 3B BF16"),
)


@dataclass(frozen=True)
class ReceiptAnalysis:
    path: str
    arch: str
    chip: str
    checkpoint_id: str
    profile_label: str
    world_size: int
    draft: bool
    concurrent_tag: str
    mean_head_tok_s: float
    mean_base_tok_s: float | None
    chip_bw_gbs: float
    effective_bw_gbs: float
    active_bytes_gb: float | None
    plain_roofline_tok_s: float | None
    achieved_bw_gbs: float | None
    utilization_pct: float | None
    remaining_gap_tok_s: float | None
    remaining_gap_pct: float | None
    exactness_ok: bool
    exactness_errors: tuple[str, ...]
    exactness_sha256: str


def _refuse_constant(name: str) -> None:
    raise ValueError(f"non-finite JSON constant: {name}")


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exactness_digest(prompts_map: dict) -> str:
    rows = [
        [pid, entry["head"]["token_sha256"]]
        for pid, entry in sorted(prompts_map.items())
        if isinstance(entry, dict) and isinstance(entry.get("head"), dict)
        and "skipped" not in entry["head"] and "token_sha256" in entry["head"]
    ]
    return sha256_bytes(canonical_json(rows))


def receipt_digest(receipt: dict) -> str:
    return sha256_bytes(canonical_json({k: v for k, v in receipt.items() if k not in ("receipt_sha256", "attestation")}))


def classify_chip(chip: str) -> str | None:
    low = chip.strip().lower()
    if any(t in low for t in ("gb10", "dgx-spark", "dgx spark", "rtx-spark", "rtx spark", "spark", "sm_121", "sm121")):
        return "sm_121"
    if any(t in low for t in ("5090", "blackwell", "rtx-pro-6000", "rtx-pro-5000", "rtx pro 6000", "rtx pro 5000", "sm_120", "sm120")):
        return "sm_120"
    return None


def chip_bandwidth_gbs(chip: str, arch: str) -> float:
    low = chip.strip().lower()
    for pattern, bw in CHIP_BANDWIDTH_PATTERNS:
        if re.search(pattern, low):
            return bw
    return ARCH_BANDWIDTH_GBS[arch]


def match_checkpoint_profile(
    checkpoint_id: str,
    profiles: tuple[CheckpointProfile, ...] = CHECKPOINT_PROFILES,
) -> CheckpointProfile | None:
    low = checkpoint_id.lower()
    return next((p for p in profiles if re.search(p.pattern, low)), None)


def load_custom_profiles(path: Path) -> tuple[CheckpointProfile, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse_constant)
    if not isinstance(raw, list):
        raise ValueError("catalog JSON must be a list of profile objects")
    out: list[CheckpointProfile] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each catalog profile must be an object")
        gb = float(item["active_bytes_gb"])
        if not math.isfinite(gb) or gb <= 0.0:
            raise ValueError(f"invalid active_bytes_gb: {gb}")
        out.append(CheckpointProfile(str(item["pattern"]), str(item.get("label") or item["pattern"]), gb, str(item.get("notes", ""))))
    return tuple(out)


def verify_receipt_exactness(receipt: dict) -> list[str]:
    errors: list[str] = []
    if receipt.get("schema") != SCHEMA:
        errors.append(f"unsupported schema {receipt.get('schema')!r}")
    rsha = receipt.get("receipt_sha256")
    if isinstance(rsha, str) and (not SHA64.fullmatch(rsha) or rsha != receipt_digest(receipt)):
        errors.append("receipt_sha256 mismatch")

    ctrl = receipt.get("control")
    if not isinstance(ctrl, dict):
        errors.append("missing control section")
    else:
        ca, cb = str(ctrl.get("base_token_sha256", "")), str(ctrl.get("alt_token_sha256", ""))
        if not (ctrl.get("diverged") is True and SHA64.fullmatch(ca) and SHA64.fullmatch(cb) and ca != cb):
            errors.append("planted negative control did not prove distinct token_sha256")

    prompts = receipt.get("prompts")
    if not isinstance(prompts, dict) or not prompts:
        errors.append("missing or empty prompts map")
    else:
        active_count = 0
        for pid, entry in sorted(prompts.items()):
            if not isinstance(entry, dict):
                errors.append(f"prompt {pid!r} is not an object")
                continue
            b, h = entry.get("base") or {}, entry.get("head") or {}
            if "skipped" in b or "skipped" in h:
                if not ("skipped" in b and "skipped" in h):
                    errors.append(f"prompt {pid!r} skipped on one arm only")
                continue
            active_count += 1
            bsha, hsha = str(b.get("token_sha256", "")), str(h.get("token_sha256", ""))
            if not (b.get("complete") is True and h.get("complete") is True):
                errors.append(f"prompt {pid!r} incomplete")
            if not (SHA64.fullmatch(bsha) and SHA64.fullmatch(hsha) and bsha == hsha):
                errors.append(f"prompt {pid!r} base/head token_sha256 mismatch")
            if entry.get("token_equal") is False:
                errors.append(f"prompt {pid!r} marked token_equal=false")
        if active_count == 0:
            errors.append("no active (non-skipped) prompts in receipt")
        ex_sha = str(receipt.get("exactness_sha256", ""))
        if not SHA64.fullmatch(ex_sha) or ex_sha != exactness_digest(prompts):
            errors.append("exactness_sha256 mismatch against prompt token hashes")

    dc = receipt.get("draft_check")
    if dc is not None:
        if not isinstance(dc, dict):
            errors.append("draft_check is not an object")
        else:
            psha, dsha = str(dc.get("plain_token_sha256", "")), str(dc.get("draft_token_sha256", ""))
            if not (dc.get("equal") is True and SHA64.fullmatch(psha) and psha == dsha):
                errors.append("draft_check failed: drafted tokens differed from plain")
    return errors


def _detect_concurrent_tag(path: Path, receipt: dict) -> str:
    if m := re.search(r"[-_](c\d+)\.json$", path.name.lower()):
        return m.group(1)
    claim = str(receipt.get("claim", "")).lower()
    return "c4" if ("four streams" in claim or "four-chats" in path.name.lower()) else "c1"


def analyze_receipt(
    path: Path, *, arch_filter: str = "all", plain_only: bool = False,
    bandwidth_override_gbs: float | None = None, active_bytes_override_gb: float | None = None,
    profiles: tuple[CheckpointProfile, ...] = CHECKPOINT_PROFILES, display_root: Path | None = None,
) -> ReceiptAnalysis | None:
    rel = str(path.relative_to(display_root)) if display_root and path.is_relative_to(display_root) else str(path)
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse_constant)
    except (OSError, ValueError) as exc:
        return ReceiptAnalysis(
            rel, "unknown", "", "", "unreadable", 1, False, "c1", 0.0, None, 0.0, 0.0,
            None, None, None, None, None, None, False, (f"failed to parse JSON: {exc}",), "",
        )
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        return None
    if not isinstance(receipt.get("summary"), dict) or not isinstance(receipt.get("prompts"), dict):
        return None

    env = receipt.get("environment") or {}
    chip = str(env.get("chip", ""))
    arch = classify_chip(chip)
    if arch is None or (arch_filter != "all" and arch != arch_filter):
        return None
    draft = bool(env.get("draft", False))
    if plain_only and draft:
        return None

    world_size = max(1, int(env.get("world_size") or 1))
    summ = receipt["summary"]
    head_tps = float(summ.get("mean_head_tok_s") or 0.0)
    base_raw = summ.get("mean_base_tok_s")
    base_tps = float(base_raw) if isinstance(base_raw, (int, float)) else None
    ckpt = str(env.get("checkpoint_id", ""))
    errors = verify_receipt_exactness(receipt)
    if not math.isfinite(head_tps) or head_tps <= 0.0:
        errors.append(f"invalid mean_head_tok_s: {head_tps}")

    chip_bw = float(bandwidth_override_gbs) if bandwidth_override_gbs is not None else chip_bandwidth_gbs(chip, arch)
    eff_bw = chip_bw * world_size
    prof = match_checkpoint_profile(ckpt, profiles)
    active_gb = float(active_bytes_override_gb) if active_bytes_override_gb is not None else (prof.active_bytes_gb if prof else None)
    label = prof.label if prof else ("override" if active_bytes_override_gb is not None else "uncataloged")

    roofline_tps = achieved_bw = util_pct = gap_tps = gap_pct = None
    if active_gb is not None and active_gb > 0.0:
        roofline_tps = round(eff_bw / active_gb, 3)
        achieved_bw = round(head_tps * active_gb, 3)
        util_pct = round((achieved_bw / eff_bw) * 100.0, 2)
        gap_tps = round(max(0.0, roofline_tps - head_tps), 3)
        gap_pct = round(max(0.0, 100.0 - util_pct), 2)

    return ReceiptAnalysis(
        rel, arch, chip, ckpt, label, world_size, draft, _detect_concurrent_tag(path, receipt),
        round(head_tps, 3), round(base_tps, 3) if base_tps is not None else None,
        round(chip_bw, 2), round(eff_bw, 2), round(active_gb, 3) if active_gb is not None else None,
        roofline_tps, achieved_bw, util_pct, gap_tps, gap_pct,
        len(errors) == 0, tuple(errors), str(receipt.get("exactness_sha256", "")),
    )


def discover_json_files(targets: list[Path]) -> list[Path]:
    found: list[Path] = []
    for target in targets:
        if target.is_file():
            found.append(target)
        elif target.is_dir():
            found.extend(sorted(target.rglob("*.json")))
    return sorted(set(found))


def summarize_best(rows: list[ReceiptAnalysis]) -> list[dict]:
    best: dict[tuple[str, str, int, bool, str], ReceiptAnalysis] = {}
    for row in rows:
        if not row.exactness_ok:
            continue
        key = (row.arch, row.chip_bw_gbs, row.profile_label, row.world_size, row.draft, row.concurrent_tag)
        if key not in best or row.mean_head_tok_s > best[key].mean_head_tok_s:
            best[key] = row
    return [asdict(best[k]) for k in sorted(best)]


def format_table(rows: list[ReceiptAnalysis], summary_rows: list[dict], markdown: bool = False) -> str:
    headers = ["Arch", "TP", "Mode", "BW GB/s", "Model", "Head tok/s", "Roofline", "BW Util", "Gap tok/s", "Exact"]
    body = [
        [
            r["arch"], str(r["world_size"]), ("draft/" if r["draft"] else "plain/") + r["concurrent_tag"],
            f"{r['chip_bw_gbs']:.0f}",
            r["profile_label"], f"{r['mean_head_tok_s']:.2f}",
            f"{r['plain_roofline_tok_s']:.1f}" if r["plain_roofline_tok_s"] is not None else "n/a",
            f"{r['utilization_pct']:.1f}%" if r["utilization_pct"] is not None else "n/a",
            f"{r['remaining_gap_tok_s']:.1f}" if r["remaining_gap_tok_s"] is not None else "n/a",
            "OK" if r["exactness_ok"] else "FAIL",
        ]
        for r in summary_rows
    ]
    failed = [r for r in rows if not r.exactness_ok]
    if markdown:
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        lines.extend("| " + " | ".join(b) + " |" for b in body)
    else:
        widths = [max(len(h), *(len(b[i]) for b in body)) if body else len(h) for i, h in enumerate(headers)]
        fmt = "  ".join(f"{{:<{w}}}" for w in widths)
        lines = [
            f"TensorFold CUDA Roofline Gap Check ({len(rows)} receipt(s), {len(failed)} exactness failure(s))",
            fmt.format(*headers), "  ".join("-" * w for w in widths),
        ]
        lines.extend(fmt.format(*b) for b in body)
    if failed:
        lines.extend(["", "EXACTNESS FAILURES:"] + [f"  - {r.path}: {'; '.join(r.exactness_errors)}" for r in failed])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verify TensorFold sm_120/sm_121 receipt exactness hashes and roofline gaps.")
    p.add_argument("paths", nargs="*", type=Path, help="Receipt JSON files or directories (default: docs/receipts).")
    p.add_argument("--arch", choices=("all", "sm_120", "sm_121"), default="all", help="Filter by target SM.")
    p.add_argument("--plain-only", action="store_true", help="Exclude drafted receipts.")
    p.add_argument("--bandwidth-gbs", type=float, default=None, help="Override per-GPU memory bandwidth (GB/s).")
    p.add_argument("--active-bytes-gb", type=float, default=None, help="Override active bytes per token (GB).")
    p.add_argument("--catalog-json", type=Path, default=None, help="Prepend custom checkpoint profiles from JSON.")
    p.add_argument("--format", choices=("table", "markdown", "json"), default="table")
    p.add_argument("--strict", action="store_true", help="Fail if any matched receipt is uncataloged or 0 matched.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bandwidth_gbs is not None and (not math.isfinite(args.bandwidth_gbs) or args.bandwidth_gbs <= 0):
        parser.error("--bandwidth-gbs must be a positive finite number")
    if args.active_bytes_gb is not None and (not math.isfinite(args.active_bytes_gb) or args.active_bytes_gb <= 0):
        parser.error("--active-bytes-gb must be a positive finite number")

    profiles = load_custom_profiles(args.catalog_json) + CHECKPOINT_PROFILES if args.catalog_json else CHECKPOINT_PROFILES
    repo_root = Path(__file__).resolve().parents[1]
    files = discover_json_files(args.paths if args.paths else [repo_root / "docs" / "receipts"])
    rows = [
        res for path in files
        if (res := analyze_receipt(
            path, arch_filter=args.arch, plain_only=args.plain_only,
            bandwidth_override_gbs=args.bandwidth_gbs, active_bytes_override_gb=args.active_bytes_gb,
            profiles=profiles, display_root=repo_root,
        )) is not None
    ]
    summary_rows = summarize_best(rows)
    exact_failures = [r for r in rows if not r.exactness_ok]
    uncataloged = [r for r in rows if r.active_bytes_gb is None]
    exit_code = 1 if (exact_failures or (args.strict and (not rows or uncataloged))) else 0

    if args.format == "json":
        print(json.dumps({
            "schema": SCHEMA, "arch_bandwidth_gbs": ARCH_BANDWIDTH_GBS,
            "receipt_count": len(rows), "exactness_failures": len(exact_failures),
            "uncataloged_count": len(uncataloged), "exit_code": exit_code,
            "summary": summary_rows, "receipts": [asdict(r) for r in rows],
        }, indent=2, sort_keys=True))
    else:
        print(format_table(rows, summary_rows, markdown=(args.format == "markdown")))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
