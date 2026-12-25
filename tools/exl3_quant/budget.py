"""Mixed-bit budget planner for EXL3 quantization (uniform, rule-based, and proxy-error optimizer)."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

VALID_BPW: Tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
INTEGER_BPW: Tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)

# Role-based default sensitivity weights when measured proxy errors are not provided.
ROLE_SENSITIVITY: Dict[str, float] = {
    "head": 4.0,
    "attn": 1.8,
    "mamba": 1.6,
    "mlp": 1.1,
    "expert": 0.65,
    "other": 1.0,
}

_SKIP_SUBSTRINGS = (
    "norm", "ln_", "layernorm", "rmsnorm", "embed_tokens", "tok_embeddings", "backbone.embeddings",
    "wte", "wpe", "rotary_emb", "inv_freq", "vision_model", "vision_tower", "visual.",
    "multi_modal_projector", "mm_projector", "ngram_embedding", "ple_embedding", "shared_expert_gate",
    "hyper_connection", "block_inject_weight", "input_mix_weight", "in_proj_a", "in_proj_b", "indexer.",
    "patch_embed", "pos_embed", "gate_kernel", "router_bias", "mtp.",
)

_ROUTER_RE = re.compile(r"(?:^|\.)(?:router|gate|block_sparse_moe\.gate|mlp\.gate)\.weight$")
_STACKED_EXPERT_RE = re.compile(
    r"^(?P<base>.*\.(?:experts|switch_mlp))\.(?P<proj>gate_up_proj|down_proj|gate_proj|up_proj|fc1|fc2|w1|w2|w3)(?:\.weight)?$"
)
_ERGO_EXPERT_RE = re.compile(r"^(?P<base>.*layers\.\d+\.feed_forward\.(?:up_proj|down_proj))$")
_HEAD_RE = re.compile(r"(?:^|\.)(?:lm_head|embed_out|output)(?:\.weight)?$")
_EXPERT_RE = re.compile(
    r"(?:\.experts\.|\.switch_mlp\.|block_sparse_moe\.experts|feed_forward\.(?:up_proj|down_proj)\.\d+)"
)
_MOE_GROUP_EXPERTS_RE = re.compile(r"^(?P<head>.*\.experts)\.\d+\.(?P<proj>[^.]+)(?:\.weight)?$")
_MOE_GROUP_ERGO_RE = re.compile(r"^(?P<head>.*feed_forward\.(?:up_proj|down_proj))\.\d+(?:\.weight)?$")


def moe_group_key(name: str) -> Optional[str]:
    """Return a shared MoE projection group key so homogeneous experts get identical widths (uniform_k2)."""
    m = _MOE_GROUP_EXPERTS_RE.match(name)
    if m is not None:
        return f"{m.group('head')}.{m.group('proj')}"
    m2 = _MOE_GROUP_ERGO_RE.match(name)
    if m2 is not None:
        return m2.group("head")
    return None
_ATTN_RE = re.compile(
    r"(?:self_attn|attn\.|attention\.(?:wqkv|wo)|(?:^|\.)(?:q|k|v|o|qkv|wq|wk|wv|wo|q_a|q_b|kv_a|kv_b)_proj)"
)
_MAMBA_RE = re.compile(r"(?:^|\.)mixer\.(?:in_proj|out_proj)$")
_MLP_RE = re.compile(
    r"(?:mlp\.|feed_forward\.|shared_experts\.|(?:^|\.)(?:gate|up|down|gate_up|fc1|fc2|w1|w2|w3)_proj)"
)


def pad128(dim: int) -> int:
    """Round a positive dimension up to a multiple of 128."""
    if dim <= 0:
        raise ValueError(f"Dimension must be positive, got {dim}")
    rem = dim % 128
    return dim if rem == 0 else dim + (128 - rem)


def valid_bpw_for_codebook(codebook: str) -> Tuple[float, ...]:
    """Return allowed bit widths for the requested EXL3 codebook."""
    cb = codebook.lower()
    if cb == "mul1":
        return VALID_BPW
    if cb in ("mcg", "inst3"):
        return INTEGER_BPW
    raise ValueError(f"Unsupported codebook {codebook!r}; expected mul1, mcg, or inst3")


def snap_bpw(bits: float, codebook: str = "mul1") -> float:
    """Validate or snap a bit width to the closest valid width for the codebook."""
    allowed = valid_bpw_for_codebook(codebook)
    for w in allowed:
        if abs(bits - w) < 1e-6:
            return w
    raise ValueError(f"Bit width {bits} is invalid for codebook {codebook!r}; allowed: {allowed}")


def classify_layer(name: str) -> str:
    """Classify a linear layer name into head, expert, attn, mamba, mlp, or other."""
    clean = name[:-7] if name.endswith(".weight") else name
    if _HEAD_RE.search(clean):
        return "head"
    if _EXPERT_RE.search(clean):
        return "expert"
    if _ATTN_RE.search(clean):
        return "attn"
    if _MAMBA_RE.search(clean):
        return "mamba"
    if _MLP_RE.search(clean):
        return "mlp"
    return "other"


def is_quantizable_tensor(
    name: str, shape: Sequence[int], include_head: bool = True, min_dim: int = 64
) -> bool:
    """Return True if a checkpoint tensor is a 2D linear projection eligible for EXL3 quantization."""
    if not name.endswith(".weight") or len(shape) != 2:
        return False
    low = name.lower()
    if any(tok in low for tok in _SKIP_SUBSTRINGS):
        return False
    if _ROUTER_RE.search(low):
        return False
    if not include_head and classify_layer(name) == "head":
        return False
    return min(int(shape[0]), int(shape[1])) >= int(min_dim)


def is_stacked_expert_tensor(name: str, shape: Sequence[int], min_dim: int = 64) -> bool:
    """Return True if a rank-3 tensor holds stacked MoE expert weights eligible for unpacking."""
    if len(shape) != 3:
        return False
    m = _STACKED_EXPERT_RE.match(name)
    ergo_m = _ERGO_EXPERT_RE.match(name) if m is None else None
    if m is None and ergo_m is None:
        return False
    low = name.lower()
    if any(tok in low for tok in ("vision_model", "vision_tower", "visual.", "mtp.")):
        return False
    num_e, d1, d2 = int(shape[0]), int(shape[1]), int(shape[2])
    if num_e <= 0 or d1 <= 0 or d2 <= 0:
        return False
    if m is not None and m.group("proj") == "gate_up_proj":
        return (d1 % 2 == 0) and (min(d1 // 2, d2) >= int(min_dim))
    return min(d1, d2) >= int(min_dim)


def unpack_stacked_expert_specs(
    name: str, shape: Sequence[int], max_experts: Optional[int] = None, min_dim: int = 64
) -> List[LayerSpec]:
    """Expand a rank-3 stacked expert tensor into per-expert LayerSpecs with role='expert'."""
    if not is_stacked_expert_tensor(name, shape, min_dim=min_dim):
        return []
    num_e, d1, d2 = int(shape[0]), int(shape[1]), int(shape[2])
    limit = min(num_e, int(max_experts)) if max_experts is not None and max_experts > 0 else num_e
    specs: List[LayerSpec] = []
    ergo_m = _ERGO_EXPERT_RE.match(name)
    if ergo_m is not None:
        base = ergo_m.group("base")
        for e in range(limit):
            specs.append(LayerSpec(name=f"{base}.{e}.weight", k=d1, n=d2, role="expert", transpose_nk=False))
        return specs
    m = _STACKED_EXPERT_RE.match(name)
    assert m is not None
    base, proj = m.group("base"), m.group("proj")
    if proj == "gate_up_proj":
        inter = d1 // 2
        for e in range(limit):
            specs.append(LayerSpec(name=f"{base}.{e}.gate_proj.weight", k=d2, n=inter, role="expert"))
            specs.append(LayerSpec(name=f"{base}.{e}.up_proj.weight", k=d2, n=inter, role="expert"))
    else:
        for e in range(limit):
            specs.append(LayerSpec(name=f"{base}.{e}.{proj}.weight", k=d2, n=d1, role="expert"))
    return specs


@dataclass(frozen=True)
class LayerSpec:
    """Metadata and optional measured proxy-error curve for one quantizable linear layer."""

    name: str
    k: int
    n: int
    role: str = ""
    proxy_errors: Optional[Dict[float, float]] = None
    transpose_nk: bool = True

    def __post_init__(self) -> None:
        if not self.role:
            object.__setattr__(self, "role", classify_layer(self.name))

    @property
    def prefix(self) -> str:
        """Tensor prefix without trailing .weight."""
        return self.name[:-7] if self.name.endswith(".weight") else self.name

    @property
    def numel(self) -> int:
        """Original parameter count K * N."""
        return self.k * self.n

    @property
    def padded_numel(self) -> int:
        """128-aligned parameter count used in EXL3 trellis storage."""
        return pad128(self.k) * pad128(self.n)


def parse_rule_spec(spec: str) -> Tuple[str, float]:
    """Parse a CLI 'REGEX=BITS' rule string into (pattern, bits)."""
    if "=" not in spec:
        raise ValueError(f"Invalid rule {spec!r}; expected REGEX=BITS")
    pattern, bits_str = spec.rsplit("=", 1)
    if not pattern:
        raise ValueError(f"Empty regex in rule {spec!r}")
    re.compile(pattern)
    return pattern, float(bits_str)


def _layer_distortion(layer: LayerSpec, bits: float) -> float:
    """Squared relative distortion proxy for a layer at a given bit width."""
    if layer.proxy_errors:
        if bits in layer.proxy_errors:
            err = max(float(layer.proxy_errors[bits]), 0.0)
            return err * err
        # Interpolate log-error linearly between nearest measured widths if bits is missing.
        keys = sorted(layer.proxy_errors.keys())
        if bits <= keys[0]:
            err = max(float(layer.proxy_errors[keys[0]]), 0.0) * (2.0 ** (0.9 * (keys[0] - bits)))
            return err * err
        if bits >= keys[-1]:
            err = max(float(layer.proxy_errors[keys[-1]]), 0.0) * (2.0 ** (-0.9 * (bits - keys[-1])))
            return err * err
        for lo, hi in zip(keys, keys[1:]):
            if lo <= bits <= hi:
                t = (bits - lo) / (hi - lo)
                e_lo = max(float(layer.proxy_errors[lo]), 1e-12)
                e_hi = max(float(layer.proxy_errors[hi]), 1e-12)
                err = e_lo * ((e_hi / e_lo) ** t)
                return err * err
    sens = ROLE_SENSITIVITY.get(layer.role, 1.0)
    # Rate-distortion proxy D(b) ~ sens * 2^(-1.85 * b) captures EXL3 quantization noise decay.
    return sens * (2.0 ** (-1.85 * bits))


class BitBudgetPlanner:
    """Assigns EXL3 bit widths across model layers via uniform, pattern, or target-bpw optimization."""

    def __init__(
        self,
        default_bpw: float = 4.0,
        codebook: str = "mul1",
        head_bits: Optional[float] = None,
        attn_bits: Optional[float] = None,
        mamba_bits: Optional[float] = None,
        mlp_bits: Optional[float] = None,
        expert_bits: Optional[float] = None,
        rules: Sequence[Tuple[str, float]] = (),
        target_bpw: Optional[float] = None,
        group_homogeneous_moe: bool = False,
    ) -> None:
        self.codebook = codebook.lower()
        self.allowed = valid_bpw_for_codebook(self.codebook)
        self.default_bpw = snap_bpw(default_bpw, self.codebook)
        self.role_overrides: Dict[str, float] = {}
        for role, val in (
            ("head", head_bits),
            ("attn", attn_bits),
            ("mamba", mamba_bits),
            ("mlp", mlp_bits),
            ("expert", expert_bits),
        ):
            if val is not None:
                self.role_overrides[role] = snap_bpw(val, self.codebook)
        self.compiled_rules: List[Tuple[re.Pattern, float]] = [
            (re.compile(pat), snap_bpw(bits, self.codebook)) for pat, bits in rules
        ]
        self.target_bpw = target_bpw
        self.group_homogeneous_moe = bool(group_homogeneous_moe)

    def fixed_bits_for(self, layer: LayerSpec) -> Optional[float]:
        """Return an explicit rule or role-override width for a layer, or None if free."""
        matched: Optional[float] = None
        for rx, bits in self.compiled_rules:
            if rx.search(layer.name) or rx.search(layer.prefix):
                matched = bits
        if matched is not None:
            return matched
        return self.role_overrides.get(layer.role)

    def plan(self, layers: Sequence[LayerSpec]) -> Dict[str, float]:
        """Produce a mapping from layer.name to EXL3 bit width."""
        if not layers:
            return {}
        if self.target_bpw is not None:
            return self.optimize_target_bpw(layers, self.target_bpw)
        assignment: Dict[str, float] = {}
        for layer in layers:
            fixed = self.fixed_bits_for(layer)
            assignment[layer.name] = fixed if fixed is not None else self.default_bpw
        return assignment

    def optimize_target_bpw(self, layers: Sequence[LayerSpec], target_bpw: float) -> Dict[str, float]:
        """Allocate valid bit widths to minimize total distortion while hitting target_bpw."""
        if not layers:
            return {}
        min_w, max_w = self.allowed[0], self.allowed[-1]
        if target_bpw < min_w - 1e-6 or target_bpw > max_w + 1e-6:
            raise ValueError(f"target_bpw {target_bpw} outside valid range [{min_w}, {max_w}]")
        assignment: Dict[str, float] = {}
        free_idx: List[int] = []
        total_params = sum(layer.padded_numel for layer in layers)
        target_total_bits = target_bpw * total_params
        used_bits = 0.0
        for i, layer in enumerate(layers):
            fixed = self.fixed_bits_for(layer)
            if fixed is not None:
                assignment[layer.name] = fixed
                used_bits += fixed * layer.padded_numel
            else:
                assignment[layer.name] = min_w
                used_bits += min_w * layer.padded_numel
                free_idx.append(i)
        if not free_idx or used_bits >= target_total_bits:
            return assignment
        # Group free MoE experts sharing (layer, proj) into atomic units when hardware uniformity is enabled.
        units: List[List[int]] = []
        if self.group_homogeneous_moe:
            grp_map: Dict[str, List[int]] = {}
            for i in free_idx:
                gk = moe_group_key(layers[i].name)
                if gk is None:
                    units.append([i])
                else:
                    if gk not in grp_map:
                        grp_map[gk] = []
                        units.append(grp_map[gk])
                    grp_map[gk].append(i)
        else:
            units = [[i] for i in free_idx]
        # Greedily upgrade the free unit with largest marginal distortion drop per extra bit.
        step_index = [0] * len(units)
        num_widths = len(self.allowed)
        bit_tol = 1e-9 * max(1.0, target_total_bits)
        while True:
            best_u = -1
            best_next_idx = -1
            best_score = -1.0
            best_delta_bits = 0.0
            remaining = target_total_bits - used_bits
            for u, members in enumerate(units):
                cur_idx = step_index[u]
                if cur_idx + 1 >= num_widths:
                    continue
                cur_w = self.allowed[cur_idx]
                unit_params = sum(layers[i].padded_numel for i in members)
                cur_cost = sum(_layer_distortion(layers[i], cur_w) * layers[i].padded_numel for i in members)
                for nxt_idx in range(cur_idx + 1, num_widths):
                    nxt_w = self.allowed[nxt_idx]
                    delta_bits = (nxt_w - cur_w) * unit_params
                    if delta_bits > remaining + bit_tol:
                        continue
                    nxt_cost = sum(_layer_distortion(layers[i], nxt_w) * layers[i].padded_numel for i in members)
                    gain = max(cur_cost - nxt_cost, 0.0)
                    score = gain / delta_bits
                    if score > best_score:
                        best_score = score
                        best_u = u
                        best_next_idx = nxt_idx
                        best_delta_bits = delta_bits
            if best_u < 0:
                break
            step_index[best_u] = best_next_idx
            new_w = self.allowed[best_next_idx]
            for i in units[best_u]:
                assignment[layers[i].name] = new_w
            used_bits += best_delta_bits
        return assignment


def effective_bpw(layers: Sequence[LayerSpec], plan: Dict[str, float]) -> float:
    """Compute parameter-weighted average bpw across layers."""
    total_params = sum(layer.padded_numel for layer in layers)
    if total_params == 0:
        return 0.0
    total_bits = sum(plan[layer.name] * layer.padded_numel for layer in layers)
    return total_bits / total_params


def bit_histogram(plan: Dict[str, float]) -> Dict[float, int]:
    """Count layers assigned to each bit width, sorted ascending."""
    counts: Dict[float, int] = {}
    for bits in plan.values():
        counts[bits] = counts.get(bits, 0) + 1
    return dict(sorted(counts.items()))


def format_plan_summary(layers: Iterable[LayerSpec], plan: Dict[str, float]) -> str:
    """Return a compact one-line summary of effective bpw and width counts."""
    layer_list = list(layers)
    avg = effective_bpw(layer_list, plan)
    hist = ", ".join(f"{b:g}b:{c}" for b, c in bit_histogram(plan).items())
    return f"{len(layer_list)} layers, effective {avg:.3f} bpw ({hist})"


_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")


def layer_sensitivity_weight(name: str, num_layers: int = 0) -> float:
    """Structural sensitivity multiplier capturing early/late layer and projection criticality."""
    base = ROLE_SENSITIVITY.get(classify_layer(name), 1.0)
    low = name.lower()
    if "down_proj" in low or ".w2" in low:
        base *= 1.35
    elif "o_proj" in low or "out_proj" in low or "v_proj" in low:
        base *= 1.25
    elif "gate_proj" in low or "up_proj" in low:
        base *= 0.90
    m = _LAYER_IDX_RE.search(name)
    if m is not None and num_layers >= 8:
        idx = int(m.group(1))
        if idx <= 1 or idx >= num_layers - 2:
            base *= 1.85
        elif idx <= 3 or idx >= num_layers - 4:
            base *= 1.35
    return base


def plan_weighted_mixed_bpw(
    layers: Sequence[LayerSpec],
    target_bpw: float,
    sensitivities: Optional[Dict[str, float]] = None,
    codebook: str = "mul1",
    min_bpw: float = 3.0,
    max_bpw: float = 6.0,
    num_layers: int = 0,
    fixed_overrides: Optional[Dict[str, float]] = None,
    group_homogeneous_moe: bool = False,
) -> Dict[str, float]:
    """Allocate mixed bit widths within [min_bpw, max_bpw] using measured or structural sensitivities."""
    allowed = tuple(w for w in valid_bpw_for_codebook(codebook) if min_bpw - 1e-6 <= w <= max_bpw + 1e-6)
    if not allowed:
        raise ValueError(f"No valid bit widths in [{min_bpw}, {max_bpw}] for codebook {codebook!r}")
    weighted: List[LayerSpec] = []
    for spec in layers:
        w_sens = float(sensitivities[spec.name]) if (sensitivities and spec.name in sensitivities) else (
            float(sensitivities[spec.prefix]) if (sensitivities and spec.prefix in sensitivities) else None
        )
        if spec.proxy_errors:
            if w_sens is not None:
                mult = max(w_sens, 1e-12) ** 0.5
                errs = {b: float(e) * mult for b, e in spec.proxy_errors.items()}
                weighted.append(LayerSpec(name=spec.name, k=spec.k, n=spec.n, role=spec.role, proxy_errors=errs, transpose_nk=spec.transpose_nk))
            else:
                weighted.append(spec)
            continue
        sens_val = w_sens if w_sens is not None else layer_sensitivity_weight(spec.name, num_layers)
        # Map scalar sensitivity into a synthetic proxy_error curve matching D(b) ~ sens_val * 2^(-1.95*b).
        errs = {b: (max(sens_val, 1e-12) ** 0.5) * (2.0 ** (-0.975 * b)) for b in allowed}
        weighted.append(LayerSpec(name=spec.name, k=spec.k, n=spec.n, role=spec.role, proxy_errors=errs, transpose_nk=spec.transpose_nk))
    rules = [(f"^{re.escape(k)}$", v) for k, v in (fixed_overrides or {}).items()]
    planner = BitBudgetPlanner(
        default_bpw=allowed[0], codebook=codebook, rules=rules, target_bpw=target_bpw,
        group_homogeneous_moe=group_homogeneous_moe,
    )
    planner.allowed = allowed
    return planner.optimize_target_bpw(weighted, target_bpw)


def plan_empirical_mixed_bpw(
    layers: Sequence[LayerSpec],
    measured_curves: Dict[str, Dict[float, float]],
    target_bpw: float,
    fisher_sensitivities: Optional[Dict[str, float]] = None,
    codebook: str = "mul1",
    min_bpw: float = 2.0,
    max_bpw: float = 6.0,
    num_layers: int = 0,
    fixed_overrides: Optional[Dict[str, float]] = None,
    group_homogeneous_moe: bool = True,
) -> Dict[str, float]:
    """Allocate mixed bit widths combining GPU-probed empirical proxy curves with Fisher weights."""
    enriched: List[LayerSpec] = []
    for spec in layers:
        curve = measured_curves.get(spec.name) or measured_curves.get(spec.prefix) or spec.proxy_errors
        enriched.append(LayerSpec(name=spec.name, k=spec.k, n=spec.n, role=spec.role, proxy_errors=curve, transpose_nk=spec.transpose_nk))
    return plan_weighted_mixed_bpw(
        enriched, target_bpw=target_bpw, sensitivities=fisher_sensitivities, codebook=codebook,
        min_bpw=min_bpw, max_bpw=max_bpw, num_layers=num_layers, fixed_overrides=fixed_overrides,
        group_homogeneous_moe=group_homogeneous_moe,
    )
