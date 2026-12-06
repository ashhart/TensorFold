"""Which chip, backend and live dispatch a Myelin Hive genome is for: partition keys and the exact-geometry match."""

from __future__ import annotations

from typing import Any


def normalize_chip(raw: str) -> str:
    """Canonical Hive partition key for any Apple, NVIDIA, or AMD silicon (e.g. 'apple-m5-max')."""
    out: list[str] = []
    prev_dash = True
    for ch in raw.strip().lower():
        if ch.isalnum():
            out.append(ch)
            prev_dash = False
        elif not prev_dash:
            out.append("-")
            prev_dash = True
    return "".join(out).strip("-") or "unknown-chip"


def normalize_backend(raw: str | None) -> str:
    """Canonical backend family ('metal', 'cuda', 'rocm') for multi-vendor Hive partitioning."""
    val = (raw or "").strip().lower()
    if val.startswith("metal"):
        return "metal"
    if val.startswith("cuda"):
        return "cuda"
    if val.startswith(("rocm", "hip")):
        return "rocm"
    return val


def target_matches_live(pckg: dict[str, Any], status: dict[str, Any]) -> tuple[str, int] | None:
    """Matches a genome's chip, backend and exact tensor signature against the live running model."""
    hw = pckg.get("hardware") or {}
    live_chip = normalize_chip(str(status.get("chip") or ""))
    if hw.get("chip_norm") and live_chip and normalize_chip(str(hw["chip_norm"])) != live_chip:
        return None
    pckg_backend = normalize_backend(str(hw.get("backend") or ""))
    inferred = (
        "metal" if "apple" in live_chip else
        "cuda" if "nvidia" in live_chip else
        "rocm" if any(k in live_chip for k in ("amd", "radeon", "rocm", "instinct", "mi300")) else
        ""
    )
    live_backend = normalize_backend(str(status.get("backend") or inferred))
    if not pckg_backend or not live_backend or pckg_backend != live_backend:
        return None
    tgt = pckg.get("target") or {}
    kind = tgt.get("kind")
    if kind == "open":
        for o in status.get("open_kernels") or []:
            if (
                o.get("kind") == tgt.get("role")
                and int(o.get("k", 0)) == int(tgt.get("k", 0))
                and int(o.get("n", 0)) == int(tgt.get("n", 0))
                and bool(o.get("xs", True)) == bool(tgt.get("xs", True))
            ):
                return ("open", int(o["id"]))
        return None
    if kind == "matmul":
        for s in status.get("shapes") or []:
            if (
                int(s.get("n", 0)) == int(tgt.get("n", 0))
                and int(s.get("k", 0)) == int(tgt.get("k", 0))
                and int(s.get("bits", 0)) == int(tgt.get("bits", 0))
                and int(s.get("group", 0)) == int(tgt.get("group", 0))
                and str(s.get("phase", "")) == str(tgt.get("phase", ""))
                and bool(s.get("external_sums", False)) == bool(tgt.get("external_sums", False))
            ):
                return ("matmul", int(s["id"]))
    return None
