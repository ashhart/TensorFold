#!/usr/bin/env python3
"""Audit CUDA SM-count and launch-geometry gates across zig/src/ (issue #4951)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
MIN_PHYSICAL_SM_LITERAL = 8

# Documented physical-SM literal gates verified on main (repo-relative path -> SM set + card class).
ALLOWED_PHYSICAL_SM_GATES: dict[str, tuple[frozenset[int], str]] = {
    "zig/src/cuda/affine4_kernels.zig": (
        frozenset({82}),
        "SM120 82-SM RTX 5090 Mobile mlp128 override dispatch",
    ),
    "zig/src/cuda/kernels.zig": (
        frozenset({96}),
        "SM120 wide-SM (>= 96 SMs) concurrent-stream kernel threshold",
    ),
    "zig/src/cuda/nvfp4.zig": (
        frozenset({48, 82}),
        "SM120 82-SM RTX 5090 Mobile and SM121 48-SM DGX Spark GB10 prompt16 small-M gates (excludes 170-SM desktop)",
    ),
    "zig/src/cuda/nvfp4_thor.zig": (
        frozenset({20}),
        "SM110 20-SM Jetson Thor NVFP4 prefill capacity gate",
    ),
    "zig/src/cuda/qmmf.zig": (
        frozenset({96}),
        "SM120 wide-SM (>= 96 SMs) half_below / quarter_below tile threshold",
    ),
    "zig/src/families/ernie5_5/qmmf_bulk.zig": (
        frozenset({48}),
        "SM121 48-SM DGX Spark GB10 bulk QMMF path guard",
    ),
    "zig/src/families/qwen3_5/cuda_mt2.zig": (
        frozenset({170}),
        "SM120 170-SM RTX 5090 Desktop MT2 decode row bound",
    ),
    "zig/src/families/qwen3_5/cuda_prompt_coop.zig": (
        frozenset({170}),
        "SM120 170-SM RTX 5090 Desktop cooperative FP8 prompt attention",
    ),
}

# Retired lossy files pending removal under the Zero-Lossy Pledge: tolerated if still present, never stale if absent.
RETIRED_SM_GATE_NAMES = frozenset({
    "zig/src/cuda/w4a8.zig",
})
RETIRED_SM_GATE_VALUES = frozenset({170})

PAT_DYNAMIC_MP = re.compile(r"\.multiprocessor_count\b")
PAT_SM_LITERAL = re.compile(
    r"\b(?:physical_sms|tuned_sms|p\.sms|dev\.sms|sms|sm_count|mp_count)\b"
    r"\s*(?:==|!=|>=|<=|>|<)\s*([1-9]\d*|tuned_sms)\b"
    r"|\btuned_sms\b\s*=\s*([1-9]\d*)\b"
    r"|attribute\(\.multiprocessor_count\)\s*(?:==|!=|>=|<=|>|<)\s*([1-9]\d*)\b"
)
PAT_TUNED_DEF = re.compile(r"\btuned_sms\b\s*=\s*([1-9]\d*)\b")
PAT_LATER_PENDING = re.compile(r'\.name\s*=\s*"([^"]+)".*?\.later_pending\s*=\s*true')


@dataclass(frozen=True)
class SmGateHit:
    path: str
    line: int
    sms: int
    allowed: bool
    snippet: str


def is_runtime_zig_source(rel: str) -> bool:
    if not rel.endswith(".zig"):
        return False
    if rel.endswith("_test.zig") or "/test" in rel:
        return False
    if "fake_driver" in rel or "mock" in rel:
        return False
    return True


def strip_line_comment(line: str) -> str:
    return line.split("//", 1)[0]


def scan_repo(root: Path = ROOT) -> dict:
    src_root = root / "zig/src"
    dynamic_mp_files: list[str] = []
    sm_hits: list[SmGateHit] = []
    pending_contracts: list[dict[str, object]] = []

    if src_root.is_dir():
        for path in sorted(src_root.rglob("*.zig")):
            rel = path.relative_to(root).as_posix()
            if not is_runtime_zig_source(rel):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if PAT_DYNAMIC_MP.search(text) and rel != "zig/src/cuda/abi.zig":
                if not rel.startswith("zig/src/hip/"):
                    dynamic_mp_files.append(rel)

            tuned_match = PAT_TUNED_DEF.search(text)
            tuned_val = int(tuned_match.group(1)) if tuned_match else None
            if rel in ALLOWED_PHYSICAL_SM_GATES:
                allowed_set = ALLOWED_PHYSICAL_SM_GATES[rel][0]
            elif rel in RETIRED_SM_GATE_NAMES:
                allowed_set = RETIRED_SM_GATE_VALUES
            else:
                allowed_set = frozenset()

            for idx, raw_line in enumerate(text.splitlines(), 1):
                code = strip_line_comment(raw_line)
                for m in PAT_SM_LITERAL.finditer(code):
                    token = m.group(1) or m.group(2) or m.group(3)
                    if token == "tuned_sms":
                        if tuned_val is None:
                            continue
                        sms_val = tuned_val
                    else:
                        sms_val = int(token)
                    if sms_val < MIN_PHYSICAL_SM_LITERAL:
                        continue
                    sm_hits.append(
                        SmGateHit(
                            path=rel,
                            line=idx,
                            sms=sms_val,
                            allowed=sms_val in allowed_set,
                            snippet=code.strip(),
                        )
                    )

    registry = root / "zig/src/core/contract/registry.zig"
    if registry.is_file():
        for idx, line in enumerate(registry.read_text(encoding="utf-8").splitlines(), 1):
            m = PAT_LATER_PENDING.search(line)
            if m:
                pending_contracts.append(
                    {"path": "zig/src/core/contract/registry.zig", "line": idx, "name": m.group(1)}
                )

    unallowlisted = [h for h in sm_hits if not h.allowed]
    seen_allowed_paths = {h.path for h in sm_hits if h.allowed}
    stale_allowlist = sorted(set(ALLOWED_PHYSICAL_SM_GATES) - seen_allowed_paths)

    return {
        "dynamic_mp_file_count": len(dynamic_mp_files),
        "dynamic_mp_files": dynamic_mp_files,
        "physical_sm_gates": [asdict(h) for h in sm_hits],
        "unallowlisted_gates": [asdict(h) for h in unallowlisted],
        "stale_allowlist_entries": stale_allowlist,
        "registry_later_pending": pending_contracts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to scan")
    parser.add_argument("--check", action="store_true", help="Exit non-zero on unallowlisted SM gates")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    report = scan_repo(args.root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Dynamic multiprocessor_count CUDA files: {report['dynamic_mp_file_count']}")
        print(f"Documented physical-SM gate hits:        {len(report['physical_sm_gates'])}")
        print(f"Unallowlisted physical-SM gate hits:     {len(report['unallowlisted_gates'])}")
        print(f"Stale allowlist entries:                 {len(report['stale_allowlist_entries'])}")
        for hit in report["unallowlisted_gates"]:
            print(f"  ERROR unallowlisted SM={hit['sms']} at {hit['path']}:{hit['line']}: {hit['snippet']}")
        for stale in report["stale_allowlist_entries"]:
            print(f"  ERROR stale allowlist entry: {stale}")
        if report["registry_later_pending"]:
            print("Pending registry.zig later_pending receipts:")
            for item in report["registry_later_pending"]:
                print(f"  {item['path']}:{item['line']} {item['name']}")

    if args.check:
        if report["unallowlisted_gates"] or report["stale_allowlist_entries"]:
            return 1
        if report["dynamic_mp_file_count"] == 0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
