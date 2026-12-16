"""Hardware-ranked quick-start model picker and JSON/HTML view model for TensorFold Web."""

from __future__ import annotations

import html
import math
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

GIB = 1024**3
MAX_NESTING_DEPTH = 16
MAX_CONTAINER_NODES = 10_000
MAX_CATALOG_ENTRIES = 256
MAX_MEMORY_GB = 1_048_576.0
MAX_CAPABILITY_RANK = 100
MAX_STRING_LEN = 256
MAX_TAGS = 32
DEFAULT_UNIFIED_FRACTION = 0.70
RAISED_UNIFIED_FRACTION = 0.85
DEFAULT_CPU_FRACTION = 0.65
TIGHT_RAM_GB = 16.0
RAM_CLASSES_GB = (8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
SPEED_ORDER = {"fastest": 4, "fast": 3, "medium": 2, "slow": 1}
FIT_WEIGHT = {"fits_easily": 4, "tight": 3, "unknown": 2, "needs_more_ram": 1, "incompatible": 0}
CODING_TAGS = frozenset({"code", "coding", "tools", "agents"})
UNIFIED_BACKENDS = frozenset({"mlx", "metal"})
DISCRETE_BACKENDS = frozenset({"cuda", "hip", "rocm", "vulkan"})
SAFE_ALIAS_RE = re.compile(r"[^a-z0-9._-]+")
SAFE_REVISION_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


@dataclass(frozen=True)
class AgentSetup:
    """One-line CLI setup command for a supported coding agent."""

    slug: str
    label: str
    command: str
    description: str

    def to_dict(self) -> dict[str, str]:
        """Serialize the agent setup item as a JSON-ready dictionary."""
        return asdict(self)


CODING_AGENTS: tuple[AgentSetup, ...] = (
    AgentSetup("claude-code", "Claude Code", "tensorfold setup claude-code", "Anthropic Messages API setup."),
    AgentSetup("codex", "Codex", "tensorfold setup codex", "OpenAI Responses API config for Codex."),
    AgentSetup("cursor", "Cursor", "tensorfold setup cursor", "Custom OpenAI-compatible model for Cursor."),
    AgentSetup("opencode", "OpenCode", "tensorfold setup opencode", "Local provider setup for OpenCode."),
)


@dataclass(frozen=True)
class HardwareProfile:
    """Caller-supplied hardware telemetry before validation and normalization."""

    ram_gb: float | None = None
    vram_gb: float | None = None
    backend: str | None = None
    chip: str | None = None
    unified_memory: bool | None = None
    memory_budget_fraction: float | None = None


@dataclass(frozen=True)
class HardwareSummary:
    """Validated, finite hardware summary used for fit verdicts and display."""

    chip: str
    backend: str
    ram_gb: float | None
    vram_gb: float | None
    effective_memory_gb: float | None
    budget_gb: float | None
    unified_memory: bool
    tight_ram: bool
    known_memory: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the hardware summary as a JSON-ready dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ModelPick:
    """Evaluated catalog candidate with fit verdict and shipped CLI commands."""

    category: str
    model_id: str
    revision: str | None
    alias: str
    name: str
    fit_level: str
    fit_badge: str
    fit_reason: str
    estimated_memory_gb: float
    needs_ram_gb: int | None
    pull_command: str
    chat_command: str
    serve_command: str
    run_command: str
    agent_commands: dict[str, str]
    speed_hint: str
    tags: list[str]
    backends: list[str]
    installed: bool
    score: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize the model pick as a JSON-ready dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class QuickStartPlan:
    """Ranked quick-start recommendations, coding-agent strip, and advisories."""

    hardware: HardwareSummary
    best_overall: ModelPick | None
    best_coding: ModelPick | None
    fastest: ModelPick | None
    ranked: list[ModelPick]
    coding_agents: list[AgentSetup] = field(default_factory=lambda: list(CODING_AGENTS))
    notices: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full quick-start plan as a JSON-ready dictionary."""
        return {
            "hardware": self.hardware.to_dict(), "notices": list(self.notices),
            "best_overall": self.best_overall.to_dict() if self.best_overall else None,
            "best_coding": self.best_coding.to_dict() if self.best_coding else None,
            "fastest": self.fastest.to_dict() if self.fastest else None,
            "ranked": [item.to_dict() for item in self.ranked],
            "coding_agents": [agent.to_dict() for agent in self.coding_agents],
        }


DEFAULT_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "mlx-community/Qwen3.5-2B-MLX-4bit", "revision": "93760be4f1f69842a46bc13dbdc0f19e291392a3",
     "alias": "qwen3.5-2b", "name": "Qwen3.5-2B", "tags": ["chat", "code", "fast"],
     "backends": ["mlx", "cuda"], "estimated_memory_gb": 2.8, "speed_hint": "fastest", "capability_rank": 1},
    {"id": "LiquidAI/LFM2.5-24B-A2B-MLX-4bit", "revision": "667408d494bde191c2cb9dd4f4549827816b9275",
     "alias": "lfm2.5-24b", "name": "LFM2.5-24B-A2B", "tags": ["chat", "fast"],
     "backends": ["mlx", "cuda"], "estimated_memory_gb": 16.5, "speed_hint": "fast", "capability_rank": 2},
    {"id": "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit", "revision": None,
     "alias": "nemotron-3.5-lightning", "name": "Nemotron 3.5 Lightning 30B-A3B",
     "tags": ["code", "tools", "fast"], "backends": ["mlx", "cuda"], "estimated_memory_gb": 20.5,
     "speed_hint": "fastest", "capability_rank": 3},
    {"id": "TensorFold/Qwen3.8-27B-MLX-4bit", "revision": None, "alias": "qwen3.8-27b", "name": "Qwen3.8-27B",
     "tags": ["chat", "code", "vision", "tools"], "backends": ["mlx", "cuda"], "estimated_memory_gb": 23.0,
     "speed_hint": "medium", "capability_rank": 4},
    {"id": "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", "revision": None, "alias": "qwen3.8-flash-next",
     "name": "Qwen3.8 Flash Next (4-bit)", "tags": ["agents", "code", "vision", "long context"],
     "backends": ["mlx", "cuda"], "estimated_memory_gb": 78.0, "speed_hint": "medium", "capability_rank": 5},
    {"id": "TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP", "revision": None, "alias": "qwen3.8-flash-next-6bit",
     "name": "Qwen3.8 Flash Next (6-bit)", "tags": ["agents", "code", "vision", "long context"],
     "backends": ["mlx"], "estimated_memory_gb": 158.0, "speed_hint": "medium", "capability_rank": 6},
)

KNOWN_META: dict[str, tuple[str, float, int, str | None]] = {
    e["id"]: (e["alias"], float(e["estimated_memory_gb"]), int(e["capability_rank"]), e["revision"])
    for e in DEFAULT_CATALOG
}


def check_nesting_depth(
    value: Any, *, max_depth: int = MAX_NESTING_DEPTH, max_nodes: int = MAX_CONTAINER_NODES,
) -> None:
    """Iteratively validate container nesting depth, cycles, and node count without RecursionError."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (max_depth, max_nodes)):
        raise ValueError("max_depth and max_nodes must be positive integers")
    stack: list[tuple[Any, int, frozenset[int]]] = [(value, 0, frozenset())]
    visited = 0
    while stack:
        current, depth, ancestors = stack.pop()
        is_mapping = isinstance(current, Mapping)
        is_seq = isinstance(current, (Sequence, set, frozenset)) and not isinstance(current, (str, bytes, bytearray))
        if not is_mapping and not is_seq:
            continue
        visited += 1
        if visited > max_nodes:
            raise ValueError(f"Input exceeds maximum allowed container nodes ({max_nodes})")
        obj_id = id(current)
        if obj_id in ancestors:
            raise ValueError("Input contains a cyclic container reference")
        if depth >= max_depth:
            raise ValueError(f"Input nesting exceeds maximum allowed depth ({max_depth})")
        next_ancestors = ancestors | {obj_id}
        next_depth = depth + 1
        if is_mapping:
            for key, item in current.items():
                stack.append((key, next_depth, next_ancestors))
                stack.append((item, next_depth, next_ancestors))
        else:
            for item in current:
                stack.append((item, next_depth, next_ancestors))


def sanitize_finite_float(
    value: Any,
    *,
    min_value: float = 0.0,
    max_value: float = MAX_MEMORY_GB,
    allow_zero: bool = False,
) -> float | None:
    """Return a bounded finite float or None, rejecting oversized ints before float conversion."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, int):
        in_range = (min_value <= value <= max_value) if allow_zero else (min_value < value <= max_value)
        if value.bit_length() > 1024 or not in_range:
            return None
        try:
            numeric = float(value)
        except OverflowError:
            return None
    else:
        numeric = float(value)
    if not math.isfinite(numeric):
        return None
    if allow_zero:
        return numeric if min_value <= numeric <= max_value else None
    return numeric if min_value < numeric <= max_value else None


def _sanitize_capability_rank(raw: Any, fallback: int) -> int:
    val = fallback if (isinstance(raw, bool) or not isinstance(raw, int)) else raw
    return max(0, min(val, MAX_CAPABILITY_RANK))


def _clean_text(value: Any, fallback: str, *, max_len: int = MAX_STRING_LEN) -> str:
    if not isinstance(value, str):
        return fallback
    cleaned = " ".join(CTRL_RE.sub(" ", value).split())
    return cleaned[:max_len] if cleaned else fallback


def _normalize_backend(raw: Any) -> str:
    text = _clean_text(raw, "auto", max_len=32).lower()
    if text in {"metal", "apple", "apple-silicon"}:
        return "mlx"
    return text if text in {"mlx", "cuda", "hip", "rocm", "vulkan", "cpu", "none", "auto"} else "auto"


def _sanitize_alias(raw: Any, model_id: str) -> str:
    known = KNOWN_META.get(model_id)
    if known and not isinstance(raw, str):
        return known[0]
    candidate = raw if isinstance(raw, str) and raw.strip() else model_id.rsplit("/", 1)[-1]
    slug = SAFE_ALIAS_RE.sub("-", candidate.lower()).strip("-._")[:64].rstrip("-._")
    return slug or "default"


def _sanitize_revision(raw: Any, model_id: str) -> str | None:
    if isinstance(raw, str):
        trimmed = raw.strip()
        return trimmed if SAFE_REVISION_RE.fullmatch(trimmed) else None
    if raw is None:
        known = KNOWN_META.get(model_id)
        return known[3] if known else None
    return None


def _safe_cli_model_ref(model_id: str) -> str:
    cleaned = _clean_text(model_id, "tensorfold/default", max_len=160)
    # Prevent positional CLI option smuggling if a caller supplies a leading-dash model identifier.
    if cleaned.startswith("-"):
        stripped = cleaned.lstrip("-")
        cleaned = f"./{cleaned}" if "/" in cleaned else (stripped or "tensorfold/default")
    return cleaned


def _entry_field(entry: Any, key: str, default: Any = None) -> Any:
    return entry.get(key, default) if isinstance(entry, Mapping) else getattr(entry, key, default)


def _estimate_memory_gb(entry: Any, model_id: str) -> float:
    direct = sanitize_finite_float(_entry_field(entry, "estimated_memory_gb"))
    if direct is not None:
        return round(direct, 1)
    max_bytes = float(MAX_MEMORY_GB * GIB)
    size_bytes = sanitize_finite_float(_entry_field(entry, "size_bytes"), max_value=max_bytes)
    if size_bytes is not None:
        workspace = sanitize_finite_float(_entry_field(entry, "workspace_bytes"), max_value=max_bytes, allow_zero=True)
        drafter_size = sanitize_finite_float(_entry_field(entry, "drafter_size_bytes"), max_value=max_bytes, allow_zero=True)
        drafter_frac = sanitize_finite_float(_entry_field(entry, "drafter_fraction"), max_value=1.0) or 1.0
        total_bytes = size_bytes + (workspace if workspace is not None else 3.0 * GIB) + (drafter_size or 0.0) * drafter_frac
        return round(max(1.0, total_bytes / GIB), 1)
    known = KNOWN_META.get(model_id)
    return known[1] if known else 8.0


def _smallest_ram_class(estimated_gb: float, fraction: float) -> int | None:
    required = (estimated_gb + 2.0) / max(0.25, fraction)
    return next((tier for tier in RAM_CLASSES_GB if tier >= required), None)


def _normalize_hardware(profile: HardwareProfile, notices: list[str]) -> tuple[HardwareSummary, float, float]:
    backend = _normalize_backend(profile.backend)
    chip = _clean_text(profile.chip, "This machine", max_len=120)
    ram_gb = sanitize_finite_float(profile.ram_gb)
    vram_gb = sanitize_finite_float(profile.vram_gb)
    if profile.ram_gb is not None and ram_gb is None:
        notices.append("Ignored invalid or non-finite system RAM reading.")
    if profile.vram_gb is not None and vram_gb is None:
        notices.append("Ignored invalid or non-finite GPU VRAM reading.")

    unified = profile.unified_memory if isinstance(profile.unified_memory, bool) else (backend in UNIFIED_BACKENDS)
    custom_frac = sanitize_finite_float(profile.memory_budget_fraction, min_value=0.1, max_value=0.95)
    if profile.memory_budget_fraction is not None and custom_frac is None:
        notices.append("Ignored out-of-range memory budget fraction; using backend default.")

    effective_gb: float | None = None
    budget_gb: float | None = None
    raised_gb = 0.0
    default_fraction = DEFAULT_UNIFIED_FRACTION

    if unified:
        effective_gb = ram_gb if ram_gb is not None else vram_gb
        if backend == "cuda" and effective_gb is not None:
            default_fraction = max(0.10, (effective_gb - max(4.0, effective_gb * 0.10)) / effective_gb)
        frac = custom_frac or default_fraction
        if effective_gb is not None:
            budget_gb = round(effective_gb * frac, 1)
            raised_gb = round(effective_gb * max(frac, RAISED_UNIFIED_FRACTION), 1)
    elif backend in DISCRETE_BACKENDS:
        effective_gb = vram_gb
        if effective_gb is None:
            notices.append("Discrete GPU VRAM was not reported; avoiding system RAM fallback for fit verdicts.")
        else:
            default_fraction = max(0.10, (effective_gb - max(1.0, effective_gb * 0.10)) / effective_gb)
            frac = custom_frac or default_fraction
            budget_gb = round(effective_gb * frac, 1)
            raised_gb = round(effective_gb * max(frac, 0.90), 1)
    else:
        effective_gb = ram_gb if ram_gb is not None else vram_gb
        default_fraction = DEFAULT_CPU_FRACTION
        frac = custom_frac or default_fraction
        if effective_gb is not None:
            budget_gb = round(effective_gb * frac, 1)
            raised_gb = round(effective_gb * max(frac, 0.78), 1)
        if backend in {"cpu", "none"}:
            notices.append("No GPU backend reported; estimates assume CPU memory limits.")

    known_memory = effective_gb is not None and budget_gb is not None
    tight_ram = effective_gb is not None and effective_gb < TIGHT_RAM_GB
    if tight_ram:
        notices.append("Under 16 GB memory detected: prioritizing compact 4-bit checkpoints for smooth chat.")
    if not known_memory and not any("VRAM" in msg for msg in notices):
        notices.append("Hardware memory was not reported; defaulting to compact checkpoints.")

    pool_label = "unified RAM" if unified else ("VRAM" if backend in DISCRETE_BACKENDS else "RAM")
    summary = (
        f"{chip} ({backend.upper()}, {effective_gb:.0f} GB {pool_label})"
        if effective_gb is not None
        else f"{chip} ({backend.upper()}, memory unknown)"
    )
    hw = HardwareSummary(
        chip=chip, backend=backend,
        ram_gb=round(ram_gb, 1) if ram_gb is not None else None,
        vram_gb=round(vram_gb, 1) if vram_gb is not None else None,
        effective_memory_gb=round(effective_gb, 1) if effective_gb is not None else None,
        budget_gb=budget_gb, unified_memory=unified, tight_ram=tight_ram,
        known_memory=known_memory, summary=summary,
    )
    return hw, raised_gb, default_fraction


def _evaluate_candidate(
    entry: Any, hw: HardwareSummary, raised_gb: float, default_fraction: float,
) -> tuple[ModelPick, int]:
    model_id = _clean_text(_entry_field(entry, "id"), "tensorfold/default", max_len=160)
    cli_ref = _safe_cli_model_ref(model_id)
    revision = _sanitize_revision(_entry_field(entry, "revision"), model_id)
    name = _clean_text(_entry_field(entry, "name"), model_id, max_len=120)
    alias = _sanitize_alias(_entry_field(entry, "alias"), model_id)
    est_gb = _estimate_memory_gb(entry, model_id)
    raw_tags = _entry_field(entry, "tags", [])
    tags = [
        _clean_text(tag, "", max_len=32).lower()
        for tag in (raw_tags if isinstance(raw_tags, (list, tuple)) else [])[:MAX_TAGS]
        if isinstance(tag, str) and _clean_text(tag, "", max_len=32)
    ]
    raw_backends = _entry_field(entry, "backends", ["mlx", "cuda"])
    backends = [
        item for item in dict.fromkeys(
            _normalize_backend(b) for b in (raw_backends if isinstance(raw_backends, (list, tuple)) else ["mlx", "cuda"])[:8]
        ) if item != "auto"
    ] or ["mlx", "cuda"]
    speed_raw = _clean_text(_entry_field(entry, "speed_hint"), "medium", max_len=16).lower()
    speed_hint = speed_raw if speed_raw in SPEED_ORDER else "medium"
    installed = bool(_entry_field(entry, "installed", False))
    default_cap = KNOWN_META.get(model_id, (alias, est_gb, 2, None))[2]
    capability = _sanitize_capability_rank(_entry_field(entry, "capability_rank"), default_cap)

    compatible = hw.backend in {"auto", "cpu", "none"} or hw.backend in backends
    needs_ram_gb: int | None = None
    if not compatible:
        fit_level, fit_badge = "incompatible", "Incompatible backend"
        supported = ", ".join(b.upper() for b in backends)
        fit_reason = f"Requires {supported}; detected backend is {hw.backend.upper()}."
    elif not hw.known_memory or hw.budget_gb is None:
        fit_level, fit_badge = "unknown", "Check RAM"
        fit_reason = f"Estimated ~{est_gb:.1f} GB memory use; hardware memory was not reported."
    else:
        headroom = hw.budget_gb - est_gb
        easy = est_gb <= hw.budget_gb and (
            (headroom >= 2.0 and est_gb <= hw.budget_gb * 0.90)
            or (headroom >= 1.0 and est_gb <= hw.budget_gb * 0.78)
        )
        if easy:
            fit_level, fit_badge = "fits_easily", "Fits easily"
            fit_reason = f"Uses ~{est_gb:.1f} GB within your {hw.budget_gb:.1f} GB budget with room for context."
        elif est_gb <= max(hw.budget_gb, raised_gb):
            fit_level, fit_badge = "tight", "Tight fit"
            fit_reason = f"Uses ~{est_gb:.1f} GB; fits on {hw.summary} with shorter context."
        else:
            fit_level, fit_badge = "needs_more_ram", "Needs more RAM"
            needs_ram_gb = _smallest_ram_class(est_gb, default_fraction)
            tier_text = f" (recommended {needs_ram_gb} GB+)" if needs_ram_gb else ""
            fit_reason = f"Needs ~{est_gb:.1f} GB, above your {hw.budget_gb:.1f} GB budget{tier_text}."

    pull_target = f"{cli_ref}@{revision}" if revision else cli_ref
    quoted_pull = shlex.quote(pull_target)
    quoted_model = shlex.quote(cli_ref)
    pull_command = f"tensorfold pull {quoted_pull}"
    chat_command = f"tensorfold chat {quoted_model}"
    serve_command = f"tensorfold serve {quoted_model}"
    run_command = chat_command if installed else f"{pull_command} && {chat_command}"
    agent_commands = {agent.slug: f"tensorfold setup {agent.slug} --model {quoted_model}" for agent in CODING_AGENTS}

    fw = FIT_WEIGHT[fit_level]
    inst = 1 if (installed and fw >= 3) else 0
    # Keep score strictly bounded and monotonic by fit tier so capability cannot override fit.
    within = capability * 5 if fw >= 3 else max(0, 500 - min(500, int(est_gb * 2)))
    score = fw * 10_000 + inst * 1_000 + within
    pick = ModelPick(
        category="candidate", model_id=model_id, revision=revision, alias=alias, name=name,
        fit_level=fit_level, fit_badge=fit_badge, fit_reason=fit_reason,
        estimated_memory_gb=est_gb, needs_ram_gb=needs_ram_gb,
        pull_command=pull_command, chat_command=chat_command, serve_command=serve_command,
        run_command=run_command, agent_commands=agent_commands,
        speed_hint=speed_hint, tags=tags, backends=backends, installed=installed, score=score,
    )
    return pick, capability


def _as_category(pick: ModelPick | None, category: str) -> ModelPick | None:
    if pick is None:
        return None
    data = asdict(pick)
    data["category"] = category
    return ModelPick(**data)


def _overall_rank_key(pair: tuple[ModelPick, int]) -> tuple[int, int, float, float, str]:
    pick, cap = pair
    fw = FIT_WEIGHT[pick.fit_level]
    inst = 1 if (pick.installed and fw >= 3) else 0
    within = -float(cap) if fw >= 3 else pick.estimated_memory_gb
    return (-fw, -inst, within, pick.estimated_memory_gb, pick.model_id)


def _select_best_coding(evaluated: list[tuple[ModelPick, int]]) -> ModelPick | None:
    coding = [
        pair for pair in evaluated
        if pair[0].fit_level != "incompatible" and (CODING_TAGS.intersection(pair[0].tags) or "code" in pair[0].name.lower())
    ]
    if not coding:
        return evaluated[0][0] if evaluated else None
    coding.sort(
        key=lambda pair: (
            -FIT_WEIGHT[pair[0].fit_level],
            0 if (pair[0].installed and FIT_WEIGHT[pair[0].fit_level] >= 3) else 1,
            0 if "tools" in pair[0].tags else 1,
            0 if "fast" in pair[0].tags else 1,
            -pair[1] if FIT_WEIGHT[pair[0].fit_level] >= 3 else pair[0].estimated_memory_gb,
            pair[0].estimated_memory_gb,
            pair[0].model_id,
        ),
    )
    return coding[0][0]


def _select_fastest(evaluated: list[tuple[ModelPick, int]]) -> ModelPick | None:
    compatible = [pick for pick, _ in evaluated if pick.fit_level != "incompatible"]
    if not compatible:
        return evaluated[0][0] if evaluated else None
    compatible.sort(
        key=lambda pick: (
            -FIT_WEIGHT[pick.fit_level],
            -SPEED_ORDER.get(pick.speed_hint, 1),
            pick.estimated_memory_gb,
            0 if pick.installed else 1,
            pick.model_id,
        ),
    )
    return compatible[0]


def build_quickstart_plan(
    *, ram_gb: float | None = None, vram_gb: float | None = None, backend: str | None = None,
    chip: str | None = None, unified_memory: bool | None = None, memory_budget_fraction: float | None = None,
    hardware: HardwareProfile | Mapping[str, Any] | None = None, catalog: Sequence[Any] | None = None,
) -> QuickStartPlan:
    """Build hardware-ranked quick-start recommendations and shipped CLI setup commands."""
    if hardware is not None:
        check_nesting_depth(hardware)
        if isinstance(hardware, HardwareProfile):
            profile = hardware
        elif isinstance(hardware, Mapping):
            profile = HardwareProfile(
                ram_gb=hardware.get("ram_gb"), vram_gb=hardware.get("vram_gb"),
                backend=hardware.get("backend"), chip=hardware.get("chip"),
                unified_memory=hardware.get("unified_memory"),
                memory_budget_fraction=hardware.get("memory_budget_fraction"),
            )
        else:
            raise TypeError("hardware must be a HardwareProfile or mapping")
    else:
        profile = HardwareProfile(
            ram_gb=ram_gb, vram_gb=vram_gb, backend=backend, chip=chip,
            unified_memory=unified_memory, memory_budget_fraction=memory_budget_fraction,
        )

    notices: list[str] = []
    hw, raised_gb, default_fraction = _normalize_hardware(profile, notices)

    if catalog is None:
        entries: Sequence[Any] = DEFAULT_CATALOG
    else:
        if isinstance(catalog, (str, bytes)) or not isinstance(catalog, Sequence):
            raise TypeError("catalog must be a sequence of model entries")
        if len(catalog) > MAX_CATALOG_ENTRIES:
            raise ValueError(f"catalog exceeds maximum allowed entries ({MAX_CATALOG_ENTRIES})")
        check_nesting_depth(catalog)
        entries = catalog

    if not entries:
        notices.append("No catalog entries provided; unable to compute quick-start recommendations.")
        return QuickStartPlan(hardware=hw, best_overall=None, best_coding=None, fastest=None, ranked=[], notices=notices)

    evaluated = [_evaluate_candidate(entry, hw, raised_gb, default_fraction) for entry in entries]
    evaluated.sort(key=_overall_rank_key)
    ranked = [pair[0] for pair in evaluated]
    return QuickStartPlan(
        hardware=hw,
        best_overall=_as_category(ranked[0], "best_overall"),
        best_coding=_as_category(_select_best_coding(evaluated), "best_coding"),
        fastest=_as_category(_select_fastest(evaluated), "fastest"),
        ranked=ranked,
        coding_agents=list(CODING_AGENTS),
        notices=notices,
    )


def render_quickstart_html(plan: QuickStartPlan) -> str:
    """Render an escaped, self-contained HTML fragment for the quick-start picker."""
    e = html.escape
    cards: list[str] = []
    for title, pick in (("Best Overall", plan.best_overall), ("Best Coding", plan.best_coding), ("Fastest", plan.fastest)):
        if pick is None:
            continue
        cards.append(
            f"<article class=\"tf-qs-card\" data-category=\"{e(pick.category)}\" data-fit=\"{e(pick.fit_level)}\">"
            f"<div class=\"tf-qs-kicker\">{e(title)}</div><h3>{e(pick.name)}</h3>"
            f"<span class=\"tf-qs-badge\">{e(pick.fit_badge)}</span><p>{e(pick.fit_reason)}</p>"
            f"<code>{e(pick.run_command)}</code></article>"
        )
    cards_html = "".join(cards)
    agents_html = "".join(
        f"<li data-agent=\"{e(a.slug)}\"><strong>{e(a.label)}</strong> <code>{e(a.command)}</code></li>"
        for a in plan.coding_agents
    )
    notices_html = "".join(f"<p role=\"status\" class=\"tf-qs-notice\">{e(msg)}</p>" for msg in plan.notices)
    return (
        f"<section class=\"tf-quickstart\" aria-label=\"Quick Start Recommendations\">"
        f"<header><h2>Recommended for {e(plan.hardware.summary)}</h2>{notices_html}</header>"
        f"<div class=\"tf-qs-grid\">{cards_html}</div>"
        f"<ul class=\"tf-qs-agents\" aria-label=\"Coding agent setup commands\">{agents_html}</ul></section>"
    )
