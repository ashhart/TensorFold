"""The memory verdict: TensorFold's budget rules applied to a checkpoint's size, before anything downloads."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

GIB = 1024**3
DEFAULT_FRACTION = 0.70       # TensorFold's default process allowance on Macs
RAISED_FRACTION = 0.85        # what a Mac used mostly for TensorFold can give it (TENSORFOLD_MEMORY_LIMIT_GB)
PROCESS_RESERVE = 3 * GIB     # kept outside the MLX allocator
DEFAULT_WORKSPACE = 3 * GIB   # one prompt chunk, caches and draft rows when a model does not say otherwise
COMFORT_TOKENS = 16_384       # context at the default budget that counts as "fits"
MIN_TOKENS = 2_048            # context at the raised budget that still counts as "fits, tight"
RETAINED_COPIES = 2           # TensorFold sizes the window so a request's prompt can also be kept for the next turn
# Native admission uses the GPU limit plus measured runtime overhead, without doubling a retained prompt.
NATIVE_OVERHEAD = int(4.2 * GIB)
NATIVE_COPIES = 1
RAM_CLASSES_GB = (16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)


@dataclass
class Capacity:
    """The memory a backend can give the engine, and the rules that shape its budget."""

    bytes: int                 # RAM on unified machines, VRAM on a discrete card
    fraction: float            # default share of it
    raised: float              # the most the user can ask for
    reserve_bytes: int         # kept outside the model's allocator
    ceiling_bytes: int | None  # a platform limit below the fractions (macOS's GPU working set)
    basis: str                 # "mlx-calibrated", "gb10-floor-measured", "cuda-unverified", "native-measured",
                               # "native-unverified" (macOS's GPU limit unread, guessed), "none"


def mlx_capacity(ram_bytes: int, ceiling_bytes: int | None) -> Capacity:
    return Capacity(ram_bytes, DEFAULT_FRACTION, RAISED_FRACTION, PROCESS_RESERVE, ceiling_bytes, "mlx-calibrated")


def native_capacity(ram_bytes: int, ceiling_bytes: int | None) -> Capacity:
    """The native engine on a Mac: macOS's GPU working-set limit is the budget; nothing is kept back for it."""

    if ceiling_bytes and ram_bytes:
        share = ceiling_bytes / ram_bytes
        return Capacity(ram_bytes, share, share, 0, ceiling_bytes, "native-measured")
    # the limit could not be read (no MLX to ask): a guess, and the verdicts say so
    return Capacity(ram_bytes, RAISED_FRACTION, RAISED_FRACTION, 0, None, "native-unverified")


def cuda_capacity(memory_bytes: int, *, unified: bool) -> Capacity:
    """TensorFold grants a card its memory less a floor of a tenth, at least 4 GiB; unified hosts the same on RAM."""

    floor = max(4 * GIB, memory_bytes // 10)
    share = max(0.1, (memory_bytes - floor) / memory_bytes) if memory_bytes else 0.1
    # The GB10 memory floor is measured; conversation reserves use Mac estimates and discrete cards remain unchecked.
    return Capacity(memory_bytes, share, share, 1 * GIB if not unified else PROCESS_RESERVE, None,
                    "gb10-floor-measured" if unified else "cuda-unverified")


@dataclass
class Verdict:
    level: str                 # "fits", "tight", "no"
    label: str                 # "Fits", "Fits, tight", "Needs 64 GB"
    budget_bytes: int          # the budget the level assumes
    budget_fraction: float
    headroom_bytes: int        # what is left for context at that budget
    context_tokens: int        # estimate at that budget
    left_for_apps_bytes: int   # capacity - budget
    needs_ram_gb: int | None   # for "no": the smallest class that would fit
    reason: str
    weights_bytes: int = 0     # what the estimate counted as resident: model plus the drafter's resident share
    basis: str = "mlx-calibrated"

    def to_dict(self) -> dict:
        return asdict(self)


def budget(capacity_bytes: int, fraction: float, ceiling: int | None = None) -> int:
    b = int(capacity_bytes * fraction)
    return min(b, int(ceiling)) if ceiling else b


def context_estimate(head: int, bytes_per_token: int, max_context: int, copies: int = RETAINED_COPIES) -> int:
    if head <= 0 or bytes_per_token <= 0:
        return 0
    return max(0, min(int(head // (copies * bytes_per_token)), max_context)) // 1024 * 1024


def smallest_class(weights: int, workspace: int, bytes_per_token: int, reserve: int, fraction: float,
                   copies: int = RETAINED_COPIES) -> int | None:
    need = (weights + reserve + workspace + copies * COMFORT_TOKENS * bytes_per_token) / fraction
    return next((gb for gb in RAM_CLASSES_GB if gb * GIB >= need), None)


def verdict(cap: Capacity, weights_bytes: int, *, bytes_per_token: int, max_context: int,
            workspace_bytes: int = DEFAULT_WORKSPACE, model_fraction: float | None = None,
            requested_fraction: float | None = None, strict: bool = False, copies: int = RETAINED_COPIES) -> Verdict:
    """Three levels for ``cap``. ``requested_fraction`` is the budget the user set."""

    if weights_bytes <= 0 or cap.bytes <= 0:
        raise ValueError("weights and capacity must be positive")
    default = model_fraction or cap.fraction
    raised = max(default, cap.raised)

    def at(f: float) -> tuple[int, int]:
        head = budget(cap.bytes, f, cap.ceiling_bytes) - cap.reserve_bytes - weights_bytes - workspace_bytes
        return head, context_estimate(head, bytes_per_token, max_context, copies)

    def pack(level: str, label: str, f: float, reason: str) -> Verdict:
        head, tokens = at(f)
        b = budget(cap.bytes, f, cap.ceiling_bytes)
        need = (smallest_class(weights_bytes, workspace_bytes, bytes_per_token, cap.reserve_bytes, default, copies)
                if level == "no" else None)
        if cap.basis == "native-unverified" and level != "no":
            label += ", probably"                 # sized on a guessed GPU limit
            reason += " macOS's GPU memory limit could not be read, so this assumes 85% of memory."
        return Verdict(level, label, b, round(f, 2), head, tokens, cap.bytes - b, need, reason, weights_bytes,
                       cap.basis)

    if strict and requested_fraction:
        head, tokens = at(requested_fraction)
        if head >= 0 and tokens >= COMFORT_TOKENS:
            return pack("fits", "Fits", requested_fraction, "Fits at this budget with room for context.")
        if head >= 0 and tokens >= MIN_TOKENS:
            return pack("tight", "Fits, tight", requested_fraction, "Runs at this budget with a short context.")
        return pack("no", "Does not fit at this budget", requested_fraction,
                    "At this budget the weights and one prompt chunk leave no usable context.")

    chosen = requested_fraction or default
    head_default, tokens_default = at(default)
    if head_default >= 0 and tokens_default >= COMFORT_TOKENS:
        if chosen != default and MIN_TOKENS <= at(chosen)[1] < COMFORT_TOKENS:
            # the budget set in Settings is the one a start uses: there it is tight, whatever the default would give
            return pack("tight", "Fits, tight", chosen, "At the memory budget set in Settings it runs with a short "
                        "context; the default budget gives it room.")
        f = chosen if at(chosen)[1] >= MIN_TOKENS else default
        return pack("fits", "Fits", f, "Fits at the default memory budget, with room for context and for your apps.")
    head_raised, tokens_raised = at(raised)
    if head_raised >= 0 and tokens_raised >= MIN_TOKENS:
        f = chosen if at(chosen)[1] >= MIN_TOKENS else raised
        gb = math.ceil(budget(cap.bytes, f, cap.ceiling_bytes) / GIB)
        return pack("tight", "Fits, tight", f,
                    f"Fits when the engine may use {gb} GB; context is limited and other apps should stay light.")
    need = smallest_class(weights_bytes, workspace_bytes, bytes_per_token, cap.reserve_bytes, default, copies)
    return pack("no", f"Needs {need} GB" if need else "Needs more memory", raised,
                f"Its weights are {weights_bytes / GIB:.0f} GB; this machine cannot hold them beside a prompt.")


CUDA_RELEASE_SMS = frozenset({80, 86, 110, 120, 121})
CUDA_RELEASE_LABEL = ", ".join(f"sm_{sm}" for sm in sorted(CUDA_RELEASE_SMS))
MIN_CUDA_SM, MAX_CUDA_SM = 70, 199


def validate_cuda_sm(value: object, *, backend: str) -> int | None:
    """Validate an optional CUDA SM compute capability integer and restrict it to the cuda backend."""
    if value is None:
        return None
    if backend != "cuda":
        raise ValueError("cuda_sm is only valid for the cuda backend")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("cuda_sm must be an integer")
    if not (MIN_CUDA_SM <= value <= MAX_CUDA_SM):
        raise ValueError(f"cuda_sm must be within {MIN_CUDA_SM}..{MAX_CUDA_SM}")
    return value


# Match the family format lists in zig/src/families and the extra formats in native/cuda_families.zig.
CUDA_FORMATS = {"muse_spark": ("exl3",), "muse_glimmer": ("bf16", "fp16"), "glm_moe_dsa": ("exl3",)}
NVFP4_FAMILIES = {"nemotron_h", "qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_text", "qwen4_exp", "glm5_next"}
FP8_FAMILIES = {"kolibri1", "qwen4", "qwen4_text", "qwen4_exp"}


def cuda_image(sm: int) -> int | None:
    """Match the 8.x same-major SASS rule in zig/src/cuda/kernels.zig covers()."""
    if sm in CUDA_RELEASE_SMS:
        return sm
    if 80 <= sm < 90:
        return max((target for target in CUDA_RELEASE_SMS if 80 <= target < sm), default=None)
    return None


def cuda_sm_notices(sm: int | None) -> list[str]:
    if sm is None:
        return []
    image = cuda_image(sm)
    if image is None:
        return [f"No compatible CUDA kernels for sm_{sm} in the release binary ({CUDA_RELEASE_LABEL})."]
    if sm == 110:
        return ["Thor sm_110 includes release kernels but admits only specific single-GPU Qwen text configurations."]
    if 80 <= sm < 90:
        return [f"CUDA sm_{sm} can use sm_{image} release kernels. No NVFP4/FP8 serving run is recorded on sm_80 to sm_89."]
    return []


@dataclass(frozen=True)
class CudaAdmission:
    status: str | None = None
    note: str = ""
    refusal: str = ""


def classify_cuda_sm(sm: int | None, family: str, quant_label: str, model_id: str, has_drafter: bool) -> CudaAdmission:
    """Distinguish kernel coverage, documented fallback paths and native model refusals."""
    q = quant_label.casefold()
    if sm is not None and cuda_image(sm) is None:
        return CudaAdmission("sm_not_in_release_binary", refusal=cuda_sm_notices(sm)[0])
    formats = CUDA_FORMATS.get(family)
    if formats and q not in formats:
        return CudaAdmission(refusal=f"CUDA {family} requires {' or '.join(formats)} weights, received {quant_label}.")
    if ("nvfp4" in q and family not in NVFP4_FAMILIES) or ("fp8" in q and family not in FP8_FAMILIES):
        return CudaAdmission(refusal=f"No verified CUDA {quant_label} format for {family}.")
    if family == "muse_spark" and sm != 121:
        return CudaAdmission(refusal="Muse Spark requires two GB10 ranks with confirmed sm_121.")
    if sm is None:
        return CudaAdmission()
    if sm == 110:
        if (family == "qwen3_5" and model_id == "TensorFold/Qwen3.8-27B-MLX-4bit"
                and has_drafter and q in {"tfq 4-bit + dflash2", "mlx-q4g64"}):
            return CudaAdmission("release_sm_restricted", " Thor sm_110 requires single-GPU text with 4-bit DFlash2.")
        if family == "qwen4_exp":
            return CudaAdmission("release_sm_restricted", refusal="Cannot verify Qwen4-35B-A3B geometry for sm_110 from catalog metadata.")
        return CudaAdmission("release_sm_restricted", refusal="Unverified sm_110 configuration. Check the Thor Qwen recipe.")
    if 80 <= sm < 90:
        image = cuda_image(sm)
        if "nvfp4" in q and family in {"nemotron_h", "qwen3_5"}:
            return CudaAdmission("sm80_89_fallback_unqualified",
                                 f" sm_{sm} has NVFP4 fallback code without a recorded serving run.")
        if "fp8" in q or "nvfp4" in q:
            return CudaAdmission("sm80_89_unqualified", f" {family} {quant_label} serving is unverified on sm_{sm}.")
        if image != sm:
            return CudaAdmission("release_sm_compatible", f" sm_{sm} can use compatible sm_{image} release kernels.")
        return CudaAdmission("release_sm_unmeasured", f" Release kernels include sm_{sm}. Check the specific GPU and model.")
    return CudaAdmission("release_sm_supported")
