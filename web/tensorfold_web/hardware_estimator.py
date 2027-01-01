"""Interactive hardware capacity estimator aligned with TensorFold native backend matrices and policies."""

from __future__ import annotations

import html
import json
import math
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .fit import CudaAdmission, classify_cuda_sm, cuda_sm_notices, validate_cuda_sm

GIB, METAL_MARGIN_GB, CPU_SHARE_PERCENT, CPU_MARGIN_GB = 1024**3, 2.0, 70, 2.0
COMFORT_ROOM_GB, MAC_RAISED_RESERVE_GB = 4.0, 8.0
DEFAULT_CONTEXT_TOKENS, VULKAN_MAX_CONTEXT, MAX_CONTEXT_TOKENS = 8192, 8192, 1_048_576
MAX_MEMORY_GB, MAX_GPU_COUNT, MAX_JSON_BYTES = 1_048_576.0, 64, 1_048_576
MAX_NESTING_DEPTH, MAX_CONTAINER_NODES, MAX_INT_DIGITS = 16, 10_000, 24
MAX_INT_VALUE, MAX_CATALOG_ENTRIES, MAX_CAPABILITY_RANK, MAX_STRING_LEN = (1 << 63) - 1, 128, 100, 256

# Exact Qwen3.5-2B CPU/Vulkan cache bytes and allowlisted pinned checkpoint from native config/state sources.
QWEN35_2B_KV_BYTES_PER_TOKEN = (24 // 4) * 2 * 2 * 256 * 2
QWEN35_2B_CPU_FIXED_STATE_BYTES = 248_320 * 2 + 18 * (16 * 128 * 128 * 4 + (4 - 1) * 6144 * 2)
QWEN35_2B_VULKAN_FIXED_STATE_BYTES = 2 * 18 * (16 * 128 * 128 * 4) + 2 * (3 * (3 * 6144 * 4) + 15 * (3 * 6144 * 2))
VERIFIED_QWEN35_2B_CHECKPOINTS: dict[tuple[str, str], float] = {
    ("mlx-community/Qwen3.5-2B-MLX-4bit", "93760be4f1f69842a46bc13dbdc0f19e291392a3"): 1.60,
}

SUPPORTED_BACKENDS, BACKEND_ALIASES = frozenset({"metal", "cuda", "hip", "vulkan", "cpu"}), {"mlx": "metal", "rocm": "hip"}
SINGLE_DEVICE_BACKENDS, BACKEND_MAX_CONTEXT = frozenset({"metal", "vulkan", "cpu"}), {"vulkan": VULKAN_MAX_CONTEXT}
HIP_TP_SIZES = frozenset({1, 2, 4, 8})
FIT_TIER_WEIGHT = {"fits_easily": 4, "tight": 3, "raise_limit": 2, "needs_more_memory": 1, "incompatible": 0}
SPEED_ORDER = {"fastest": 4, "fast": 3, "medium": 2, "slow": 1}
CALLER_COST_BASES = frozenset({"catalog_calibrated", "conservative_estimate"})
SAFE_REVISION_RE, CTRL_RE = re.compile(r"^[0-9a-fA-F]{7,40}$"), re.compile(r"[\x00-\x1f\x7f]+")

NATIVE_BACKEND_FAMILIES: dict[str, frozenset[str]] = {
    "metal": frozenset({"qwen3_5", "lfm2_moe", "nemotron_h", "gemma4", "gemma4_unified", "qwen4_exp", "glm5_next", "minimax_m3_vl", "inkling2_loop", "qwen3", "llama", "mistral"}),
    "cuda": frozenset({"qwen3_5", "qwen3_5_moe", "lfm2_moe", "nemotron_h", "gemma4", "qwen4", "qwen4_text", "qwen4_exp", "glm5_next", "glm_moe_dsa", "kolibri1", "inkling2_loop", "muse_spark", "muse_glimmer", "qwen3"}),
    "hip": frozenset({"qwen3_5", "qwen3_5_moe", "qwen4_exp", "nemotron_h", "qwen3"}),
    "vulkan": frozenset({"qwen3_5"}), "cpu": frozenset({"qwen3_5"}),
}
NATIVE_TP_WORLDS: dict[tuple[str, str], tuple[int, ...]] = {
    ("cuda", "muse_spark"): (2,),
    ("cuda", "nemotron_h"): (1, 2, 4, 8), ("cuda", "qwen4_exp"): (1, 2, 4), ("cuda", "glm5_next"): (1, 2, 4, 8),
    ("hip", "qwen3_5"): (1, 2, 4, 8), ("hip", "qwen3_5_moe"): (1, 2, 4, 8), ("hip", "nemotron_h"): (1, 2, 4, 8), ("hip", "qwen4_exp"): (1, 2, 4, 8),
}


@dataclass(frozen=True)
class _AsDictMixin:
    """Shared dataclass JSON-dictionary serializer."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this dataclass as a JSON-ready dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class HardwarePreset(_AsDictMixin):
    """Real-world hardware preset grounded in TensorFold's measured machine profiles."""

    id: str
    label: str
    backend: str
    memory_gb: float
    gpu_count: int
    unified_memory: bool
    bandwidth_gbs: int
    notes: str
    cuda_sm: int | None = None


HARDWARE_PRESETS: tuple[HardwarePreset, ...] = (
    HardwarePreset("apple-laptop-16gb", "16 GB MacBook Air", "metal", 16.0, 1, True, 120, "Apple Silicon unified RAM."),
    HardwarePreset("mac-mini-m6-24gb", "24 GB M6 Mac mini", "metal", 24.0, 1, True, 180, "Compact unified desktop."),
    HardwarePreset("mac-m5-max-64gb", "64 GB M5 Max", "metal", 64.0, 1, True, 614, "High-bandwidth unified laptop."),
    HardwarePreset("mac-m5-max-128gb", "128 GB M5 Max", "metal", 128.0, 1, True, 614, "Unified workstation memory."),
    HardwarePreset("mac-m5-ultra-256gb", "256 GB M5 Ultra", "metal", 256.0, 1, True, 1200, "Flagship unified Ultra."),
    HardwarePreset("mac-m3-ultra-512gb", "512 GB M3 Ultra", "metal", 512.0, 1, True, 819, "Maximum single-Mac RAM."),
    HardwarePreset("rtx-4090-24gb", "RTX 4090 24 GB", "cuda", 24.0, 1, False, 1008, "Discrete 24 GB CUDA GPU.", 89),
    HardwarePreset("rtx-5090-32gb", "RTX 5090 32 GB", "cuda", 32.0, 1, False, 1792, "Discrete 32 GB Blackwell sm_120 GPU.", 120),
    HardwarePreset("rtx-pro-6000-blackwell-96gb", "RTX PRO 6000 Blackwell 96 GB", "cuda", 96.0, 1, False, 1792, "Discrete 96 GB Blackwell sm_120 workstation GPU.", 120),
    HardwarePreset("rtx-a6000-48gb", "RTX A6000 48 GB (Ampere)", "cuda", 48.0, 1, False, 768, "Discrete 48 GB Ampere sm_86 workstation GPU.", 86),
    HardwarePreset("dgx-spark-1x-128gb", "1x DGX Spark / RTX Spark 128 GB", "cuda", 128.0, 1, True, 273, "GB10 sm_121 unified CUDA node (273 GB/s LPDDR5X).", 121),
    HardwarePreset("dgx-spark-2x-256gb", "2x DGX Spark / RTX Spark 256 GB", "cuda", 128.0, 2, True, 273, "Paired GB10 sm_121 TP-2 nodes (ConnectX-7 RoCE).", 121),
    HardwarePreset("dgx-spark-4x-512gb", "4x DGX Spark / RTX Spark 512 GB", "cuda", 128.0, 4, True, 273, "Four GB10 sm_121 TP-4 nodes (ConnectX-7 ring/switch).", 121),
    HardwarePreset("radeon-32gb-rocm", "Radeon 32 GB ROCm", "hip", 32.0, 1, False, 896, "Discrete 32 GB HIP GPU."),
)
PRESETS_BY_ID: dict[str, HardwarePreset] = {preset.id: preset for preset in HARDWARE_PRESETS}


@dataclass(frozen=True)
class ModelSpec:
    """Catalog checkpoint entry aligned with TensorFold native backend families."""

    model_id: str
    revision: str | None
    name: str
    family: str
    quant_label: str
    resident_gb: float
    bytes_per_token: int
    max_context: int
    backends: tuple[str, ...]
    min_gpus: int
    capability_rank: int
    speed_hint: str
    tags: tuple[str, ...]
    fixed_state_bytes: int = 0
    has_drafter: bool = False
    cost_basis: str = "conservative_estimate"


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("mlx-community/Qwen3.5-2B-MLX-4bit", "93760be4f1f69842a46bc13dbdc0f19e291392a3", "Qwen3.5-2B", "qwen3_5",
              "TFQ 4-bit", 1.60, QWEN35_2B_KV_BYTES_PER_TOKEN, 32_768, ("metal", "cuda", "hip", "vulkan", "cpu"),
              1, 1, "fastest", ("chat", "code", "fast")),
    ModelSpec("LiquidAI/LFM2.5-24B-A2B-MLX-4bit", "667408d494bde191c2cb9dd4f4549827816b9275", "LFM2.5-24B-A2B",
              "lfm2_moe", "TFQ 4-bit", 12.64, 16_384, 131_072, ("metal", "cuda"), 1, 2, "fast", ("chat", "fast")),
    ModelSpec("TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit", None, "Nemotron 3.5 Lightning 30B-A3B",
              "nemotron_h", "TFQ 4-bit + MTP", 17.25, 13_500, 262_144, ("metal", "cuda", "hip"), 1, 4, "fastest",
              ("code", "tools", "fast"), 0, False, "catalog_calibrated"),
    ModelSpec("TensorFold/Qwen3.8-27B-MLX-4bit", None, "Qwen3.8-27B", "qwen3_5", "TFQ 4-bit + DFlash2", 18.54, 64_000,
              262_144, ("metal", "cuda", "hip"), 1, 5, "medium", ("chat", "code", "vision", "tools"), 0, True, "catalog_calibrated"),
    ModelSpec("TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP", "81169a9bc511a27c1b4eedb77a2cd98ced431847", "Qwen3.6-35B-A3B",
              "qwen3_5_moe", "TFQ 4-bit + MTP", 19.44, 40_000, 262_144, ("cuda", "hip"), 1, 6, "fast", ("chat", "code", "fast"), 0, False, "catalog_calibrated"),
    ModelSpec("mlx-community/gemma-4-31B-it-4bit", "696d436c404745a59f30e4939a658162b0a9e57f", "Gemma 4 31B", "gemma4",
              "TFQ 4-bit + DFlash", 20.01, 65_536, 131_072, ("metal", "cuda"), 1, 7, "medium", ("chat", "code", "vision"), 0, True),
    ModelSpec("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", "82d93699acd3be9e4617c53360fe5b3f5dbeb1b3",
              "Nemotron 3.5 Super VL 120B-A12B", "nemotron_h", "NVFP4", 69.86, 27_000, 262_144, ("cuda",), 1, 8, "fast", ("chat", "code", "vision", "agents")),
    ModelSpec("TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", None, "Qwen3.8 Flash Next (4-bit)", "qwen4_exp",
              "TFQ 4-bit + MTP", 73.30, 65_536, 262_144, ("metal", "cuda", "hip"), 1, 9, "medium", ("agents", "code", "vision", "long context")),
    ModelSpec("TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP", None, "Qwen3.8 Flash Next (6-bit)", "qwen4_exp",
              "TFQ 6-bit + MTP", 147.22, 65_536, 262_144, ("metal",), 1, 10, "medium", ("agents", "code", "vision", "long context")),
    ModelSpec("nvidia/GLM-5.3-Flash-NVFP4", "423acf37583782c51c142d145aef733d72943d93", "GLM-5.3-Flash", "glm5_next",
              "NVFP4", 190.40, 65_536, 131_072, ("cuda",), 2, 11, "medium", ("agents", "code", "long context")),
    ModelSpec("BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34", "9524999057e0d277d26438606e033e2191fb465c",
              "MiniMax-M3.1-Flash", "minimax_m3_vl", "TFQ 3/4-bit", 203.71, 49_152, 32_768, ("metal",), 1, 12, "medium", ("agents", "code", "vision")),
)


@dataclass(frozen=True)
class EstimatedHardware(_AsDictMixin):
    """Normalized hardware capacity specification and per-backend admission budgets."""

    preset_id: str | None
    label: str
    backend: str
    memory_per_gpu_gb: float
    gpu_count: int
    effective_gpu_count: int
    total_memory_gb: float
    per_device_reserve_gb: float
    per_device_usable_gb: float
    gpu_limit_gb: float
    raised_limit_gb: float
    unified_memory: bool
    context_tokens: int
    estimation_basis: str = "capacity_estimate"
    cuda_sm: int | None = None


@dataclass(frozen=True)
class ModelEstimate(_AsDictMixin):
    """Capacity estimate, memory breakdown, topology, and shipped CLI commands for one model."""

    model_id: str
    revision: str | None
    name: str
    family: str
    quant_label: str
    fit_level: str
    fit_badge: str
    fit_reason: str
    resident_gb: float
    context_kv_gb: float
    fixed_state_gb: float
    required_memory_gb: float
    applicable_budget_gb: float
    headroom_gb: float
    effective_context_tokens: int
    context_capped: bool
    model_tp: int
    launch_mode: str
    launch_note: str
    cost_basis: str
    supported_backends: list[str]
    pull_command: str
    chat_command: str
    serve_command: str
    speed_hint: str
    tags: list[str]
    score: int
    cuda_sm_status: str | None = None


@dataclass(frozen=True)
class EstimateReport:
    """Full hardware estimator response with ranked models and strict JSON export."""

    hardware: EstimatedHardware
    recommended: ModelEstimate | None
    fitting: list[ModelEstimate]
    ranked: list[ModelEstimate]
    notices: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete hardware estimate report."""
        return {
            "hardware": self.hardware.to_dict(), "notices": list(self.notices),
            "recommended": self.recommended.to_dict() if self.recommended else None,
            "fitting": [i.to_dict() for i in self.fitting], "ranked": [i.to_dict() for i in self.ranked],
        }

    def to_json(self) -> str:
        """Serialize the report strictly with allow_nan=False."""
        return json.dumps(self.to_dict(), allow_nan=False, indent=2)


def check_raw_json_depth(raw_text: str, *, max_depth: int = MAX_NESTING_DEPTH) -> None:
    """Iteratively validate JSON bracket nesting depth before parsing for Python 3.14 safety."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")
    depth, in_string, escaped = 0, False, False
    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum allowed ({max_depth})")
        elif ch in "}]":
            depth = max(0, depth - 1)


def check_nesting_depth(value: Any, *, max_depth: int = MAX_NESTING_DEPTH, max_nodes: int = MAX_CONTAINER_NODES) -> None:
    """Iteratively validate container nesting depth, node count, and acyclicity."""
    stack: list[tuple[Any, int, frozenset[int]]] = [(value, 0, frozenset())]
    visited = 0
    while stack:
        current, depth, ancestors = stack.pop()
        is_map = isinstance(current, Mapping)
        is_seq = isinstance(current, (Sequence, set, frozenset)) and not isinstance(current, (str, bytes, bytearray))
        if not is_map and not is_seq:
            continue
        visited += 1
        if visited > max_nodes:
            raise ValueError(f"Input exceeds maximum allowed container nodes ({max_nodes})")
        obj_id = id(current)
        if obj_id in ancestors:
            raise ValueError("Input contains a cyclic container reference")
        if depth >= max_depth:
            raise ValueError(f"Input nesting depth exceeds maximum allowed ({max_depth})")
        next_anc, next_d = ancestors | {obj_id}, depth + 1
        for pair in current.items() if is_map else ((None, item) for item in current):
            if is_map:
                stack.append((pair[0], next_d, next_anc))
            stack.append((pair[1], next_d, next_anc))


def _checked_int(token: str) -> int:
    """Parse a bounded JSON integer without triggering arbitrary-precision overflow."""
    if len(token.removeprefix("-")) > MAX_INT_DIGITS or not (-MAX_INT_VALUE <= (val := int(token)) <= MAX_INT_VALUE):
        raise ValueError("Oversized or out-of-range integer literal in hardware query")
    return val


def _checked_float(token: str) -> float:
    """Parse a finite JSON float while guarding against overflow."""
    if len(token) > 64 or not math.isfinite(val := float(token)):
        raise ValueError("Oversized or non-finite float literal in hardware query")
    return val


def _reject_constant(token: str) -> Any:
    """Reject JSON NaN and Infinity constants explicitly."""
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _to_bounded_float(value: Any, name: str, *, min_value: float, max_value: float) -> float:
    """Convert int or float to a bounded finite float, guarding int-to-float OverflowError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    if isinstance(value, int) and abs(value) > int(max_value):
        raise ValueError(f"{name} exceeds allowed range ({min_value}..{max_value})")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range") from exc
    if not math.isfinite(numeric) or not (min_value <= numeric <= max_value):
        raise ValueError(f"{name} must be finite and within {min_value}..{max_value}")
    return numeric


def _to_bounded_int(value: Any, name: str, *, min_value: int, max_value: int) -> int:
    """Validate a strict non-boolean integer within inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not (min_value <= value <= max_value):
        raise ValueError(f"{name} must be within {min_value}..{max_value}")
    return value


def _clean_text(value: Any, default: str = "") -> str:
    """Strip control characters and bound string length for display safety."""
    cleaned = CTRL_RE.sub(" ", value).strip() if isinstance(value, str) else ""
    return cleaned[:MAX_STRING_LEN] if cleaned else default


def default_unified_gpu_limit_gb(memory_gb: float) -> float:
    """Replicate zig/src/sys/machine.zig defaultGpuLimit for Apple Silicon unified memory."""
    mem = round(memory_gb * GIB)
    return round(max((mem // 3) * 2, max(0, (mem // 10) * 9 - (768 * GIB) // 100)) / GIB, 2)


def normalize_backend(backend: Any) -> str:
    """Normalize a backend name or alias into TensorFold's canonical backend set."""
    if not isinstance(backend, str) or not backend.strip():
        raise TypeError("backend must be a non-empty string")
    canonical = BACKEND_ALIASES.get(backend.strip().lower(), backend.strip().lower())
    if canonical not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of: {', '.join(sorted(SUPPORTED_BACKENDS))}")
    return canonical


def _is_verified_qwen35_2b(model_id: str, revision: str | None, family: str, has_drafter: bool) -> bool:
    """Admit CPU/Vulkan only for allowlisted pinned checkpoints verified against native rules."""
    return (
        family == "qwen3_5"
        and not has_drafter
        and revision is not None
        and (model_id, revision) in VERIFIED_QWEN35_2B_CHECKPOINTS
    )


def native_backend_admits(
    backend: str, family: str, has_drafter: bool, *, model_id: str = "", revision: str | None = None
) -> bool:
    """Enforce TensorFold's receiving native backend family and allowlisted CPU/Vulkan matrix."""
    if family not in NATIVE_BACKEND_FAMILIES.get(backend, frozenset()):
        return False
    return _is_verified_qwen35_2b(model_id, revision, family, has_drafter) if backend in {"cpu", "vulkan"} else True


def supported_tp_worlds(backend: str, family: str, has_drafter: bool) -> tuple[int, ...]:
    """Return tensor-parallel world sizes supported by the receiving native family opener."""
    return (1,) if (backend == "hip" and family == "qwen3_5" and has_drafter) else NATIVE_TP_WORLDS.get((backend, family), (1,))


def _backend_memory_cost(spec: ModelSpec, backend: str) -> tuple[float, int, int, str]:
    """Derive resident size, KV slope, fixed state bytes, and cost_basis for the target backend."""
    if _is_verified_qwen35_2b(spec.model_id, spec.revision, spec.family, spec.has_drafter):
        pinned_resident = VERIFIED_QWEN35_2B_CHECKPOINTS[(spec.model_id, spec.revision or "")]
        if backend == "cpu":
            return pinned_resident, QWEN35_2B_KV_BYTES_PER_TOKEN, QWEN35_2B_CPU_FIXED_STATE_BYTES, "native_formula"
        if backend == "vulkan":
            return pinned_resident, QWEN35_2B_KV_BYTES_PER_TOKEN, QWEN35_2B_VULKAN_FIXED_STATE_BYTES, "native_state_lower_bound"
        return spec.resident_gb, spec.bytes_per_token, 0, "conservative_estimate"
    return spec.resident_gb, spec.bytes_per_token, spec.fixed_state_bytes, spec.cost_basis


def _coerce_model_spec(entry: Any) -> ModelSpec:
    """Validate both ModelSpec instances and mappings through one strict numeric and matrix path."""
    raw = asdict(entry) if isinstance(entry, ModelSpec) else entry
    if not isinstance(raw, Mapping):
        raise TypeError("Catalog entries must be ModelSpec instances or mappings")
    model_id = _clean_text(raw.get("model_id"))
    if not model_id:
        raise ValueError("Catalog entry requires a non-empty model_id")
    raw_rev, raw_backends = raw.get("revision"), raw.get("backends")
    revision = raw_rev if isinstance(raw_rev, str) and SAFE_REVISION_RE.fullmatch(raw_rev) else None
    if isinstance(raw_backends, (str, bytes)) or not isinstance(raw_backends, Sequence) or not raw_backends:
        raise ValueError(f"Catalog entry {model_id!r} must list supported backends")
    resident_gb = _to_bounded_float(raw.get("resident_gb"), "resident_gb", min_value=0.1, max_value=MAX_MEMORY_GB)
    family, has_drafter = _clean_text(raw.get("family"), ""), bool(raw.get("has_drafter", False))
    verified = tuple(
        b for b in dict.fromkeys(normalize_backend(b) for b in raw_backends)
        if native_backend_admits(b, family, has_drafter, model_id=model_id, revision=revision)
    )
    speed, raw_tags = _clean_text(raw.get("speed_hint"), "medium").lower(), raw.get("tags", ())
    tags = tuple(_clean_text(t) for t in raw_tags if _clean_text(t)) if isinstance(raw_tags, Sequence) else ()
    cost_basis = _clean_text(raw.get("cost_basis"), "conservative_estimate")
    return ModelSpec(
        model_id=model_id, revision=revision, name=_clean_text(raw.get("name"), model_id), family=family,
        quant_label=_clean_text(raw.get("quant_label"), "TFQ 4-bit"), resident_gb=resident_gb,
        bytes_per_token=_to_bounded_int(raw.get("bytes_per_token", 32_768), "bytes_per_token", min_value=1, max_value=16_777_216),
        max_context=_to_bounded_int(raw.get("max_context", 131_072), "max_context", min_value=1024, max_value=MAX_CONTEXT_TOKENS),
        backends=verified, min_gpus=_to_bounded_int(raw.get("min_gpus", 1), "min_gpus", min_value=1, max_value=MAX_GPU_COUNT),
        capability_rank=_to_bounded_int(raw.get("capability_rank", 1), "capability_rank", min_value=1, max_value=MAX_CAPABILITY_RANK),
        speed_hint=speed if speed in SPEED_ORDER else "medium", tags=tags, has_drafter=has_drafter,
        fixed_state_bytes=_to_bounded_int(raw.get("fixed_state_bytes", 0), "fixed_state_bytes", min_value=0, max_value=GIB * 16),
        cost_basis=cost_basis if cost_basis in CALLER_COST_BASES else "conservative_estimate",
    )


def _evaluate_model(spec: ModelSpec, hw: EstimatedHardware) -> tuple[ModelEstimate, int]:
    """Compute capacity verdict, backend memory cost, native TP topology, and explicit serve command."""
    effective_ctx = min(hw.context_tokens, spec.max_context, BACKEND_MAX_CONTEXT.get(hw.backend, MAX_CONTEXT_TOKENS))
    context_capped = effective_ctx < hw.context_tokens
    resident_gb, kv_bytes_per_token, fixed_bytes, cost_basis = _backend_memory_cost(spec, hw.backend)
    context_kv_gb = round((effective_ctx * kv_bytes_per_token) / GIB, 4)
    fixed_state_gb = round(fixed_bytes / GIB, 4)
    required_gb = round(resident_gb + context_kv_gb + fixed_state_gb, 2)
    worlds = (1,) if hw.cuda_sm == 110 else supported_tp_worlds(hw.backend, spec.family, spec.has_drafter)
    model_tp = max((w for w in worlds if w <= hw.effective_gpu_count), default=1)
    budget_gb, headroom_gb = round(hw.per_device_usable_gb * model_tp, 2), round(hw.per_device_usable_gb * model_tp - required_gb, 2)
    cap_note = f" (capped from {hw.context_tokens:,} to {hw.backend.upper()} {effective_ctx:,} limit)" if context_capped else ""
    tp_note = f" Single-GPU on {hw.backend.upper()} (--tp unsupported for {spec.family})." if (hw.effective_gpu_count > 1 and model_tp == 1) else ""
    vk_note = " Vulkan state excludes logits, arena, and staging overhead." if cost_basis == "native_state_lower_bound" else ""

    admission = classify_cuda_sm(hw.cuda_sm, spec.family, spec.quant_label, spec.model_id, spec.has_drafter) if hw.backend == "cuda" else CudaAdmission()
    sm_status, sm_note = admission.status, admission.note
    if hw.backend not in spec.backends:
        supported = ", ".join(b.upper() for b in spec.backends) if spec.backends else "none verified"
        fit_level, fit_badge, sm_status = "incompatible", "Backend unsupported", None
        fit_reason = f"{spec.name} ({spec.family or 'unverified'}) is not admitted on {hw.backend.upper()} (supported: {supported})."
    elif admission.refusal:
        fit_level, fit_badge, fit_reason = "incompatible", "CUDA unsupported", admission.refusal
    elif model_tp not in worlds:
        fit_level, fit_badge, fit_reason = "needs_more_memory", "Needs 2 GPUs", "Muse Spark requires two sm_121 GB10 ranks."
    elif model_tp < spec.min_gpus:
        fit_level, fit_badge = "needs_more_memory", f"Needs {spec.min_gpus} GPUs"
        fit_reason = f"{spec.name} requires {spec.min_gpus} GPUs/nodes (~{required_gb:.1f} GB at {effective_ctx:,} ctx).{sm_note}"
    elif required_gb + COMFORT_ROOM_GB <= budget_gb:
        fit_level, fit_badge = "fits_easily", "Fits easily"
        fit_reason = f"Needs ~{required_gb:.1f} GB ({spec.quant_label}) within {budget_gb:.1f} GB usable capacity{cap_note}.{tp_note}{vk_note}{sm_note}"
    elif required_gb <= budget_gb:
        fit_level, fit_badge = "tight", "Tight fit"
        fit_reason = f"Needs ~{required_gb:.1f} GB within {budget_gb:.1f} GB at {effective_ctx:,} ctx{cap_note}.{tp_note}{vk_note}{sm_note}"
    elif hw.backend == "metal" and required_gb <= hw.raised_limit_gb:
        fit_level, fit_badge = "raise_limit", "Raise GPU limit"
        fit_reason = f"Needs ~{required_gb:.1f} GB; fits on macOS with raised GPU limit (up to {hw.raised_limit_gb:.1f} GB){cap_note}."
    else:
        fit_level, fit_badge = "needs_more_memory", "Needs more memory"
        fit_reason = f"Needs ~{required_gb:.1f} GB at {effective_ctx:,} ctx, above {budget_gb:.1f} GB usable capacity.{tp_note}{sm_note}"

    pull_target = f"{spec.model_id}@{spec.revision}" if spec.revision else spec.model_id
    serve_parts = ["tensorfold", "serve", shlex.quote(spec.model_id)]
    if spec.family == "muse_spark" and hw.backend == "cuda":
        serve_parts = ["TF_TP_WORLD=2", "TF_TP_RANK=0", "tensorfold", "serve", "--model", shlex.quote(spec.model_id)]
        launch_mode, launch_note = "multi_rank_template", "Set TF_TP_MASTER, TF_TP_PORT and TF_RANK_SECRET_FILE on both ranks. Start tf-muse follow on rank 1 first."
    elif model_tp > 1:
        serve_parts.extend(["--tp", str(model_tp), "--rank", "0", *(["--master", "RANK0_HOST"] if hw.backend == "hip" else [])])
        launch_mode = "multi_rank_template"
        launch_note = f"Template for rank 0 of {model_tp}; launch follower ranks (--rank 1..{model_tp - 1}) with matching --master."
    else:
        launch_mode, launch_note = "direct", "Single-device launch command carrying explicit priced --context."
    if hw.cuda_sm == 110 and spec.family == "qwen3_5" and not admission.refusal:
        serve_parts.extend(["--drafter", "z-lab/Qwen3.8-27B-DFlash2", "--drafter-bits", "4"])
    serve_parts.extend(["--context", str(effective_ctx)])

    tier = FIT_TIER_WEIGHT[fit_level]
    # Keep fit tier strictly dominant over capability rank so better fit always ranks first.
    within = spec.capability_rank * 5 if tier >= 3 else max(0, 500 - min(500, int(required_gb * 2)))
    return ModelEstimate(
        model_id=spec.model_id, revision=spec.revision, name=spec.name, family=spec.family, quant_label=spec.quant_label,
        fit_level=fit_level, fit_badge=fit_badge, fit_reason=fit_reason, resident_gb=round(resident_gb, 2),
        context_kv_gb=context_kv_gb, fixed_state_gb=fixed_state_gb, required_memory_gb=required_gb,
        applicable_budget_gb=budget_gb, headroom_gb=headroom_gb, effective_context_tokens=effective_ctx,
        context_capped=context_capped, model_tp=model_tp, launch_mode=launch_mode, launch_note=launch_note,
        cost_basis=cost_basis, supported_backends=list(spec.backends), pull_command=f"tensorfold pull {shlex.quote(pull_target)}",
        chat_command=f"tensorfold chat {shlex.quote(spec.model_id)}", serve_command=" ".join(serve_parts),
        speed_hint=spec.speed_hint, tags=list(spec.tags), score=tier * 10_000 + within, cuda_sm_status=sm_status,
    ), spec.capability_rank


def _backend_budgets(backend: str, mem: float, gpus: int, unified: bool) -> tuple[float, float, float, float]:
    """Compute per-device reserve, per-device usable budget, aggregate usable budget, and raised limit."""
    if backend == "cpu":
        u = round(max(0.0, mem * (CPU_SHARE_PERCENT / 100.0) - CPU_MARGIN_GB), 2)
        return CPU_MARGIN_GB, u, u, u
    if backend == "metal":
        u = round(max(0.0, default_unified_gpu_limit_gb(mem) - METAL_MARGIN_GB), 2)
        return METAL_MARGIN_GB, u, u, round(max(u, max(0.0, mem - MAC_RAISED_RESERVE_GB - METAL_MARGIN_GB)), 2)
    r = round(max(4.0, mem / 10.0) if (backend in {"cuda", "hip"} and unified) else max(1.0, mem / 32.0), 2)
    u = round(max(0.0, mem - r), 2)
    agg = round(u * gpus, 2) if backend in {"cuda", "hip"} else u
    return r, u, agg, agg


def estimate_hardware(
    *, backend: str, memory_gb: float, gpu_count: int = 1, context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    unified_memory: bool | None = None, label: str | None = None, preset_id: str | None = None,
    catalog: Sequence[Any] | None = None, cuda_sm: int | None = None,
) -> EstimateReport:
    """Evaluate checkpoints for custom or preset hardware using per-backend native admission policies."""
    canonical = normalize_backend(backend)
    sm = validate_cuda_sm(cuda_sm, backend=canonical)
    mem = _to_bounded_float(memory_gb, "memory_gb", min_value=1.0, max_value=MAX_MEMORY_GB)
    gpus = _to_bounded_int(gpu_count, "gpu_count", min_value=1, max_value=MAX_GPU_COUNT)
    ctx = _to_bounded_int(context_tokens, "context_tokens", min_value=512, max_value=MAX_CONTEXT_TOKENS)
    if unified_memory is not None and not isinstance(unified_memory, bool):
        raise TypeError("unified_memory must be a boolean or None")
    is_unified = (canonical == "metal") if unified_memory is None else unified_memory

    notices = ["Capacity estimate assumes idle memory; live admission subtracts held bytes and user caps."]
    notices.extend(cuda_sm_notices(sm))
    eff_gpus = gpus
    if canonical in SINGLE_DEVICE_BACKENDS and gpus > 1:
        eff_gpus = 1
        notices.append(f"Ordinary {canonical.upper()} serving sizes one device only; not pooling {gpus} devices.")
    elif canonical == "hip" and gpus not in HIP_TP_SIZES:
        eff_gpus = max(s for s in HIP_TP_SIZES if s <= gpus)
        notices.append(f"ROCm HIP tensor-parallel world size must be 1, 2, 4, or 8; sizing for {eff_gpus}.")
    if canonical == "vulkan" and ctx > VULKAN_MAX_CONTEXT:
        notices.append(f"Vulkan SDPA attention admits at most {VULKAN_MAX_CONTEXT:,} visible keys; capping context to {VULKAN_MAX_CONTEXT:,}.")

    res_gb, use_gb, lim_gb, raised_gb = _backend_budgets(canonical, mem, eff_gpus, is_unified)
    hw = EstimatedHardware(
        preset_id=preset_id, label=_clean_text(label) or f"{eff_gpus}x {mem:g} GB {canonical.upper()}", backend=canonical,
        memory_per_gpu_gb=round(mem, 2), gpu_count=gpus, effective_gpu_count=eff_gpus, total_memory_gb=round(mem * eff_gpus, 2),
        per_device_reserve_gb=res_gb, per_device_usable_gb=use_gb, gpu_limit_gb=lim_gb, raised_limit_gb=raised_gb,
        unified_memory=is_unified, context_tokens=ctx, cuda_sm=sm,
    )
    specs = DEFAULT_MODELS
    if catalog is not None:
        if isinstance(catalog, (str, bytes)) or not isinstance(catalog, Sequence):
            raise TypeError("catalog must be a sequence of model definitions")
        if len(catalog) > MAX_CATALOG_ENTRIES:
            raise ValueError(f"catalog exceeds maximum allowed entries ({MAX_CATALOG_ENTRIES})")
        check_nesting_depth(catalog)
        specs = tuple(_coerce_model_spec(entry) for entry in catalog)

    evaluated = sorted(
        (_evaluate_model(spec, hw) for spec in specs),
        key=lambda p: (-FIT_TIER_WEIGHT[p[0].fit_level], -p[1] if FIT_TIER_WEIGHT[p[0].fit_level] >= 3 else p[0].required_memory_gb, p[0].required_memory_gb, p[0].model_id),
    )
    ranked = [p[0] for p in evaluated]
    fitting = [i for i in ranked if i.fit_level in {"fits_easily", "tight"}]
    recommended = fitting[0] if fitting else None
    if recommended is None:
        notices.append("No checkpoint fits the selected hardware, backend and context.")
    return EstimateReport(hardware=hw, recommended=recommended, fitting=fitting, ranked=ranked, notices=notices)


def estimate_preset(preset_id: str, *, context_tokens: int = DEFAULT_CONTEXT_TOKENS, catalog: Sequence[Any] | None = None) -> EstimateReport:
    """Run the hardware estimator for a named real-world hardware preset."""
    if not isinstance(preset_id, str) or preset_id not in PRESETS_BY_ID:
        raise ValueError(f"Unknown hardware preset: {preset_id!r}")
    p = PRESETS_BY_ID[preset_id]
    return estimate_hardware(backend=p.backend, memory_gb=p.memory_gb, gpu_count=p.gpu_count, context_tokens=context_tokens,
                             unified_memory=p.unified_memory, label=p.label, preset_id=p.id, catalog=catalog, cuda_sm=p.cuda_sm)


def estimate_from_payload(payload: Mapping[str, Any]) -> EstimateReport:
    """Evaluate a validated preset or custom hardware query dictionary."""
    if not isinstance(payload, Mapping):
        raise TypeError("Hardware query payload must be a JSON object")
    check_nesting_depth(payload)
    ctx, catalog = payload.get("context_tokens", DEFAULT_CONTEXT_TOKENS), payload.get("catalog")
    if payload.get("preset_id") is not None:
        if any(payload.get(key) is not None for key in ("backend", "memory_gb", "gpu_count", "unified_memory", "cuda_sm")):
            raise ValueError("Specify either preset_id or custom hardware parameters, not both")
        return estimate_preset(payload["preset_id"], context_tokens=ctx, catalog=catalog)
    return estimate_hardware(backend=payload.get("backend"), memory_gb=payload.get("memory_gb"), gpu_count=payload.get("gpu_count", 1),
                             context_tokens=ctx, unified_memory=payload.get("unified_memory"), label=payload.get("label"), catalog=catalog,
                             cuda_sm=payload.get("cuda_sm"))


def estimate_from_json(raw_json: str) -> EstimateReport:
    """Parse a JSON query safely with iterative depth and integer bounds, then estimate."""
    if not isinstance(raw_json, str):
        raise TypeError("raw_json must be a string")
    if len(raw_json.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"Hardware query exceeds maximum size ({MAX_JSON_BYTES} bytes)")
    check_raw_json_depth(raw_json)
    try:
        parsed = json.loads(raw_json, parse_int=_checked_int, parse_float=_checked_float, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid hardware query JSON: {exc.msg}") from exc
    if not isinstance(parsed, Mapping):
        raise TypeError("Hardware query JSON root must be an object")
    return estimate_from_payload(parsed)


def render_estimator_html(report: EstimateReport) -> str:
    """Render an escaped, accessible HTML summary fragment for the interactive hardware estimator."""
    e = html.escape
    rows = "".join(
        f"<li class=\"tf-est-row\" data-fit=\"{e(i.fit_level)}\"><strong>{e(i.name)}</strong> "
        f"<span class=\"tf-est-quant\">{e(i.quant_label)}</span> <span class=\"tf-est-badge\">{e(i.fit_badge)}</span> "
        f"<p>{e(i.fit_reason)}</p><code>{e(i.serve_command)}</code></li>" for i in report.ranked
    )
    notices = "".join(f"<p role=\"status\" class=\"tf-est-notice\">{e(n)}</p>" for n in report.notices)
    backend_lbl = f"{report.hardware.backend.upper()} sm_{report.hardware.cuda_sm}" if report.hardware.cuda_sm is not None else report.hardware.backend.upper()
    return (f"<section class=\"tf-hardware-estimator\" aria-label=\"What Runs on My Hardware\"><header><h2>{e(report.hardware.label)}</h2>"
            f"<p>Usable capacity: {report.hardware.gpu_limit_gb:.1f} GB ({e(backend_lbl)})</p>{notices}</header><ol class=\"tf-est-list\">{rows}</ol></section>")
