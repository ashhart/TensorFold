#!/usr/bin/env python3
"""Static code-marker audit of grouped MoE expert dispatch across zig/src/families/ (issue #3622)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]

PAT_MOE_DECL = re.compile(
    r"\b(?:num_experts|n_routed_experts|expert_count|num_local_experts"
    r"|top_k_experts|moe_intermediate|experts_per_tok)\b"
)

# Directories with MoE schemas/helpers/tests and no full GPU MoE serve loop yet.
HOST_OR_HELPER_MOE_DIRS: dict[str, str] = {
    "ergo": "Config, MXFP4 layout validation, and uneven expert-split math (no GPU serve loop yet)",
    "gigachat4": "Config, weight map, and standalone GatedNorm CUDA kernel (no GPU MoE forward yet)",
    "glm_ax": "MLX pack config, tensor map, and packing fixtures for GLM-5.3",
    "gpt_oss": "Host-only router and MXFP4 reference tests",
    "qwen_shared": "Shared EXLR8 layout/reader helper imported by Qwen families",
    "river1": "Host config and safetensors layout admission for River-1-Base (no engine yet)",
}

# Explicit opt-in / shared-helper caveats tracked per GPU MoE family.
FAMILY_NOTES: dict[str, str] = {
    "glm_dsa": "Metal forward delegates grouped expert jobs to shared moe.zig (Plan.build)",
    "uocr": "Prompt experts group via shared prompt_plan.zig; Metal ud_grouped_prompt gated by TF_UOCR_GROUPED_PROMPT",
}

# Word-boundary grouped-dispatch code markers (comments/strings stripped; excludes generic Router/offsets).
PAT_GROUPED_MARKER = re.compile(
    r"\b(?:"
    r"grouped[A-Za-z0-9_]*|group_proj[A-Za-z0-9_]*|encodeGrouped[A-Za-z0-9_]*|encodeTwinGroup[A-Za-z0-9_]*|"
    r"expertsByExpert|bucket|buckets|bucketOf|bucketStart[A-Za-z0-9_]*|bucketRows[A-Za-z0-9_]*|"
    r"bucketEnd[A-Za-z0-9_]*|scatter[A-Za-z0-9_]*|experts_plan|Plan\.build|exl3_moe|moe_gpu|"
    r"Fp8Experts|block_moe|layer_moe|expert_choice|moe_local|rdma_moe|tf_uocr_route|"
    r"ud_grouped_prompt|batch_moe|callIndexed|gatherGlu|gatherTo"
    r")\b|\b(?:affine_mm|am)\.gather\b|\bk\.plan\b"
)

BACKEND_CHECKS = (
    ("cuda", "cuda", '@import("cuda")'),
    ("metal", "metal", '@import("metal")'),
    ("hip", "hip", '@import("hip")'),
    ("xpu", "xpu", '@import("xpu")'),
    ("vulkan", "vulkan", '@import("vulkan")'),
)


@dataclass(frozen=True)
class FamilyAudit:
    family: str
    status: str  # "gpu_grouped_markers", "host_or_helper", "gpu_ungrouped"
    backends: list[str]
    grouped_markers: list[str]
    backend_markers: dict[str, list[str]]
    backends_without_direct_markers: list[str]
    note: str


def strip_comments_and_strings(text: str) -> str:
    """Strip Zig // line comments and double-quoted string literals before code-marker matching."""
    cleaned: list[str] = []
    for line in text.splitlines():
        no_comment = line.split("//", 1)[0]
        cleaned.append(re.sub(r'"(?:\\.|[^"\\])*"', '""', no_comment))
    return "\n".join(cleaned)


def find_grouped_markers(texts: list[str]) -> list[str]:
    found: set[str] = set()
    for txt in texts:
        code = strip_comments_and_strings(txt)
        for m in PAT_GROUPED_MARKER.finditer(code):
            found.add(m.group(0))
    return sorted(found)


def audit_backends(src_files: list[Path], contents: list[str]) -> tuple[list[str], dict[str, list[str]], list[str]]:
    backends: list[str] = []
    per_be: dict[str, list[str]] = {}
    without_direct: list[str] = []
    for name, path_tok, import_tok in BACKEND_CHECKS:
        matched_texts = [
            txt
            for f, txt in zip(src_files, contents)
            if path_tok in f.as_posix().lower() or import_tok in txt
        ]
        if matched_texts:
            backends.append(name)
            markers = find_grouped_markers(matched_texts)
            per_be[name] = markers[:6]
            if not markers:
                without_direct.append(name)
    return backends, per_be, without_direct


def scan_repo(root: Path = ROOT) -> dict:
    fam_root = root / "zig/src/families"
    audits: list[FamilyAudit] = []
    total_dirs = 0

    if fam_root.is_dir():
        for d in sorted(p for p in fam_root.iterdir() if p.is_dir()):
            total_dirs += 1
            all_zig = sorted(d.rglob("*.zig"))
            all_text = [f.read_text(encoding="utf-8", errors="replace") for f in all_zig]
            if not any(PAT_MOE_DECL.search(t) for t in all_text):
                continue

            src_files = [f for f in all_zig if not f.name.endswith("_test.zig")]
            src_text = [f.read_text(encoding="utf-8", errors="replace") for f in src_files]
            backends, backend_markers, without_direct = audit_backends(src_files, src_text)
            markers = find_grouped_markers(src_text)

            if d.name in HOST_OR_HELPER_MOE_DIRS:
                status = "host_or_helper"
                note = HOST_OR_HELPER_MOE_DIRS[d.name]
            elif backends and markers:
                status = "gpu_grouped_markers"
                note = FAMILY_NOTES.get(d.name, "")
            elif not backends:
                status = "host_or_helper"
                note = "Host-only MoE family (unlisted in catalog)"
            else:
                status = "gpu_ungrouped"
                note = "GPU MoE family missing static grouped-dispatch code markers"

            audits.append(
                FamilyAudit(
                    family=d.name,
                    status=status,
                    backends=backends,
                    grouped_markers=markers[:6],
                    backend_markers=backend_markers,
                    backends_without_direct_markers=without_direct,
                    note=note,
                )
            )

    ungrouped = [a for a in audits if a.status == "gpu_ungrouped"]
    unlisted_host = [
        a for a in audits if a.status == "host_or_helper" and a.family not in HOST_OR_HELPER_MOE_DIRS
    ]
    seen_names = {a.family for a in audits}
    stale_host = sorted(set(HOST_OR_HELPER_MOE_DIRS) - seen_names)
    partial_backend_families = [
        {"family": a.family, "backends_without_direct_markers": a.backends_without_direct_markers}
        for a in audits
        if a.status == "gpu_grouped_markers" and a.backends_without_direct_markers
    ]

    return {
        "total_family_dirs": total_dirs,
        "moe_family_count": len(audits),
        "gpu_grouped_count": sum(1 for a in audits if a.status == "gpu_grouped_markers"),
        "host_or_helper_count": sum(1 for a in audits if a.status == "host_or_helper"),
        "gpu_ungrouped_families": [asdict(a) for a in ungrouped],
        "unlisted_host_families": [asdict(a) for a in unlisted_host],
        "stale_host_catalog": stale_host,
        "partial_backend_families": partial_backend_families,
        "families": [asdict(a) for a in audits],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to scan")
    parser.add_argument("--check", action="store_true", help="Exit non-zero on ungrouped GPU MoE families")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    report = scan_repo(args.root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Total family dirs scanned:             {report['total_family_dirs']}")
        print(f"MoE family dirs detected:              {report['moe_family_count']}")
        print(f"GPU families with grouped markers:     {report['gpu_grouped_count']}")
        print(f"Host/helper MoE directories:           {report['host_or_helper_count']}")
        print(f"GPU families missing grouped markers:  {len(report['gpu_ungrouped_families'])}")
        print(f"Families with indirect/partial backends: {len(report['partial_backend_families'])}")
        for bad in report["gpu_ungrouped_families"]:
            print(f"  ERROR ungrouped GPU MoE family: {bad['family']} ({','.join(bad['backends'])})")
        for extra in report["unlisted_host_families"]:
            print(f"  ERROR unlisted host MoE family: {extra['family']}")
        for stale in report["stale_host_catalog"]:
            print(f"  ERROR stale host catalog entry: {stale}")

    if args.check:
        if (
            report["gpu_ungrouped_families"]
            or report["unlisted_host_families"]
            or report["stale_host_catalog"]
            or report["gpu_grouped_count"] == 0
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
