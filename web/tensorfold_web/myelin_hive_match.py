"""Which chip, backend and live dispatch a Myelin Hive genome is for: partition keys and the exact-geometry match."""

from __future__ import annotations

import re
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


def hardware_named(pckg: dict[str, Any]) -> bool:
    """A genome names its chip and its backend: `hardware.chip_norm` and `hardware.backend` are non-empty strings."""
    hw = pckg.get("hardware")
    if not isinstance(hw, dict):
        return False
    chip, backend = hw.get("chip_norm"), hw.get("backend")
    if not (isinstance(chip, str) and isinstance(backend, str)):
        return False
    return normalize_chip(chip) != "unknown-chip" and bool(normalize_backend(backend))


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _same(a: Any, b: Any) -> bool:
    """Two sizes that both read as whole numbers and are equal; a null or text size matches nothing."""
    x = _int(a)
    return x is not None and x == _int(b)


def _same_bool(a: Any, b: Any, default: bool = False) -> bool:
    va = default if a is None else a
    vb = default if b is None else b
    return isinstance(va, bool) and isinstance(vb, bool) and va is vb


_HF_CLASS_SUFFIX = re.compile(r"For[A-Z][A-Za-z0-9]*$")
_ARCH_VARIANT_TOKENS = frozenset({"moe", "vl", "vision", "audio", "encoder", "decoder", "next", "omni"})


def _norm_arch(raw: str) -> str:
    text = _HF_CLASS_SUFFIX.sub("", raw.strip())
    text = re.sub(r"([a-z0-9])([A-Z][a-z0-9])", r"\1_\2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _arch_matches(tgt: dict[str, Any], status: dict[str, Any]) -> bool:
    """Matches target.arch against live arch/model_type or model class/name, failing closed on mismatch."""
    has_tgt = "arch" in tgt and tgt["arch"] is not None
    if has_tgt and not isinstance(tgt["arch"], str):
        return False
    tgt_arch = _norm_arch(tgt["arch"]) if has_tgt else ""
    if has_tgt and (not tgt_arch or tgt_arch == "unknown"):
        return False

    live_key = next(
        (k for k in ("arch", "model_type", "model")
         if k in status and status[k] is not None and not (isinstance(status[k], str) and not status[k].strip())),
        None,
    )
    if live_key is None:
        return not has_tgt
    live_raw = status[live_key]
    if not isinstance(live_raw, str):
        return False
    live_text = live_raw.rsplit("/", 1)[-1] if live_key == "model" else live_raw
    is_hf_class = bool(_HF_CLASS_SUFFIX.search(live_text.strip()))
    live_arch = _norm_arch(live_text)
    if not live_arch or live_arch == "unknown" or not tgt_arch:
        return False
    if live_key != "model" or is_hf_class:
        return live_arch == tgt_arch
    if live_arch == tgt_arch:
        return True
    if not live_arch.startswith(tgt_arch + "_"):
        return False
    nxt = live_arch[len(tgt_arch) + 1:].split("_", 1)[0]
    return bool(nxt) and not nxt.isdigit() and not re.fullmatch(r"v\d+", nxt) and nxt not in _ARCH_VARIANT_TOKENS


def _role_matches(live_role: Any, tgt_role: Any) -> bool:
    if (live_role is not None and not isinstance(live_role, str)) or (tgt_role is not None and not isinstance(tgt_role, str)):
        return False
    lr = (live_role or "").strip().lower()
    tr = (tgt_role or "").strip().lower()
    return lr == tr if (lr or tr) else True


def _rows(status: dict[str, Any], key: str) -> list[dict[str, Any]]:
    rows = status.get(key)
    return [r for r in rows if isinstance(r, dict) and _int(r.get("id")) is not None] if isinstance(rows, list) else []


def target_matches_live(pckg: dict[str, Any], status: dict[str, Any]) -> tuple[str, int] | None:
    """Matches a genome's chip, backend, arch and exact tensor signature against the live running model."""
    live_raw = status.get("chip")
    if not hardware_named(pckg) or not isinstance(live_raw, str) or normalize_chip(live_raw) == "unknown-chip":
        return None  # a genome or an engine that names no chip matches nothing
    hw = pckg["hardware"]
    live_chip = normalize_chip(live_raw)
    if normalize_chip(hw["chip_norm"]) != live_chip:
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
    if not isinstance(tgt, dict) or not _arch_matches(tgt, status):
        return None
    kind = tgt.get("kind")
    if kind == "open":
        for o in _rows(status, "open_kernels"):
            if (
                o.get("kind") == tgt.get("role")
                and _same(o.get("k", 0), tgt.get("k", 0))
                and _same(o.get("n", 0), tgt.get("n", 0))
                and bool(o.get("xs", True)) == bool(tgt.get("xs", True))
            ):
                return ("open", int(o["id"]))
        return None
    if kind == "matmul":
        for s in _rows(status, "shapes"):
            if (
                _role_matches(s.get("role"), tgt.get("role"))
                and _same(s.get("n", 0), tgt.get("n", 0))
                and _same(s.get("k", 0), tgt.get("k", 0))
                and _same(s.get("bits", 0), tgt.get("bits", 0))
                and _same(s.get("group", 0), tgt.get("group", 0))
                and _same(s.get("sk", 1), tgt.get("sk", 1))
                and str(s.get("phase", "")) == str(tgt.get("phase", ""))
                and _same_bool(s.get("external_sums"), tgt.get("external_sums"), False)
                and _same_bool(s.get("output_f32"), tgt.get("output_f32"), False)
            ):
                return ("matmul", int(s["id"]))
    return None
