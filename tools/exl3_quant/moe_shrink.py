"""Sparse-MoE Bayesian Hessian shrinkage with spectral entropy-rank specialist guard.

For sparse Mixture-of-Experts layers, rarely routed experts produce noisy or rank-deficient
sample Hessians. This module shrinks:
  - gate/up Hessians toward the layer-wide mlp_in Hessian:
      H_gu' = (n * H_gu + tau * H_mlp_in) / (n + tau)
  - down Hessians toward their own diagonal (independent per-expert intermediate neurons):
      H_down' = (n * H_down + tau * diag(H_down)) / (n + tau)
followed by trace-normalized ridge damping sigma_reg. Experts whose damped H_gu has spectral
entropy rank below min_entropy_rank skip cross-expert mixing and instead take adaptive ridge
damping (scaled by low_tok_pivot / n below low_tok_pivot, or identity below min_tok_identity).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_MOE_STD_RE = re.compile(
    r"^(?P<parent>.+?)\.(?P<box>experts|switch_mlp)\.(?P<idx>\d+)\.(?P<proj>[^.]+)$"
)
_MOE_ERGO_RE = re.compile(
    r"^(?P<parent>.+?\.feed_forward)\.(?P<proj>up_proj|down_proj)\.(?P<idx>\d+)$"
)
_GATE_UP_PROJS = frozenset({"gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "fc1"})
_DOWN_PROJS = frozenset({"down_proj", "w2", "fc2"})


def parse_moe_expert_prefix(prefix: str) -> Optional[Tuple[str, str, int, str]]:
    """Parse a MoE expert tensor prefix into (scope_key, mlp_parent, expert_idx, proj_kind)."""
    clean = prefix[:-7] if prefix.endswith(".weight") else prefix
    m = _MOE_STD_RE.match(clean)
    if m is not None:
        proj = m.group("proj")
        kind = "gate_up" if proj in _GATE_UP_PROJS else ("down" if proj in _DOWN_PROJS else "")
        if not kind:
            return None
        parent = m.group("parent")
        return (f"{parent}.{m.group('box')}", parent, int(m.group("idx")), kind)
    m2 = _MOE_ERGO_RE.match(clean)
    if m2 is not None:
        proj = m2.group("proj")
        kind = "gate_up" if proj == "up_proj" else "down"
        parent = m2.group("parent")
        return (parent, parent, int(m2.group("idx")), kind)
    return None


def _sym_f64(h: Any) -> Any:
    arr = np.asarray(h, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty square 2D Hessian, got shape {arr.shape}")
    return 0.5 * (arr + arr.T)


def apply_trace_ridge(h: Any, sigma_reg: float = 0.025) -> Any:
    """Symmetrize H and add trace-normalized ridge sigma_reg * (tr(H)/d) * I (identity if dead)."""
    h_sym = _sym_f64(h)
    d = h_sym.shape[0]
    tr = float(np.trace(h_sym)) / float(d)
    if not np.isfinite(tr) or tr <= 1e-12:
        return np.eye(d, dtype=np.float64)
    if sigma_reg <= 0.0:
        return h_sym
    out = h_sym.copy()
    out[np.diag_indices(d)] += float(sigma_reg) * tr
    return out


def spectral_entropy_rank(h: Any, sigma_reg: float = 0.025) -> float:
    """Return effective spectral entropy rank exp(-sum p_i log p_i) of ridge-damped H."""
    h_sym = _sym_f64(h)
    d = h_sym.shape[0]
    tr = float(np.trace(h_sym)) / float(d)
    if not np.isfinite(tr) or tr <= 1e-12:
        return 0.0
    h_d = h_sym.copy()
    if sigma_reg > 0.0:
        h_d[np.diag_indices(d)] += float(sigma_reg) * tr
    evals = np.linalg.eigvalsh(h_d)
    evals = np.maximum(evals, 0.0)
    total = float(evals.sum())
    if not np.isfinite(total) or total <= 1e-30:
        return 0.0
    p = evals / total
    mask = p > 0.0
    entropy = float(-np.sum(p[mask] * np.log(p[mask])))
    return float(np.exp(entropy))


def _unknown_n_prior_weight(h_sym: Any, reff_pivot: float = 24.0) -> float:
    """Fallback prior weight when token count n is unavailable (e.g. legacy .npy cache)."""
    tr_sum = float(np.trace(h_sym))
    frob2 = float(np.sum(h_sym * h_sym))
    reff = (tr_sum * tr_sum) / max(frob2, 1e-30) if tr_sum > 1e-12 else 0.0
    return float(np.clip(float(reff_pivot) / (reff + float(reff_pivot)), 0.10, 0.85))


def _specialist_regularize(
    h_sym: Any,
    n_tokens: Optional[int],
    sigma_reg: float,
    low_tok_pivot: float,
    min_tok_identity: int,
    r_ent: float,
    max_specialist_reg: float = 0.25,
) -> Tuple[Any, Dict[str, Any]]:
    d = h_sym.shape[0]
    n = int(n_tokens) if n_tokens is not None else 0
    if n > 0 and n < int(min_tok_identity):
        return np.eye(d, dtype=np.float64), {
            "mode": "specialist_identity", "shrunk": False, "specialist": True,
            "entropy_rank": r_ent, "weight_prior": 0.0,
        }
    eff_reg = float(sigma_reg)
    if n > 0 and float(n) < float(low_tok_pivot):
        eff_reg = min(float(sigma_reg) * (float(low_tok_pivot) / float(n)), float(max_specialist_reg))
    return apply_trace_ridge(h_sym, eff_reg), {
        "mode": "specialist_ridge", "shrunk": False, "specialist": True,
        "entropy_rank": r_ent, "sigma_reg": eff_reg, "weight_prior": 0.0,
    }


def shrink_moe_gate_up_hessian(
    h_gu: Any,
    n_tokens: Optional[int] = None,
    h_mlp_in: Optional[Any] = None,
    tau: float = 8000.0,
    sigma_reg: float = 0.025,
    min_entropy_rank: Optional[float] = None,
    low_tok_pivot: float = 2000.0,
    min_tok_identity: int = 32,
    prior_entropy_rank: Optional[float] = None,
    min_specialist_tokens: int = 64,
    specialist_rank_ratio: float = 0.35,
    max_specialist_reg: float = 0.25,
) -> Tuple[Any, Dict[str, Any]]:
    """Shrink one MoE expert gate/up Hessian toward layer-wide H_mlp_in with specialist guard."""
    h_sym = _sym_f64(h_gu)
    d = h_sym.shape[0]
    if tau <= 0.0:
        return apply_trace_ridge(h_sym, sigma_reg), {
            "mode": "raw", "shrunk": False, "specialist": False, "weight_prior": 0.0,
        }
    tr = float(np.trace(h_sym)) / float(d)
    prior_sym = None
    if h_mlp_in is not None:
        cand = _sym_f64(h_mlp_in)
        if cand.shape == (d, d):
            tr_p = float(np.trace(cand)) / float(d)
            if np.isfinite(tr_p) and tr_p > 1e-12:
                prior_sym = cand
    if not np.isfinite(tr) or tr <= 1e-12:
        if prior_sym is not None:
            return apply_trace_ridge(prior_sym, sigma_reg), {
                "mode": "prior_dead", "shrunk": True, "specialist": False,
                "entropy_rank": 0.0, "weight_prior": 1.0,
            }
        return np.eye(d, dtype=np.float64), {
            "mode": "identity_dead", "shrunk": False, "specialist": False,
            "entropy_rank": 0.0, "weight_prior": 0.0,
        }
    n = int(n_tokens) if n_tokens is not None else 0
    if min_entropy_rank is None:
        eff_min_rank = min(200.0, 0.25 * float(d))
        if prior_sym is not None:
            r_in = (
                float(prior_entropy_rank)
                if prior_entropy_rank is not None
                else spectral_entropy_rank(prior_sym, sigma_reg)
            )
            eff_min_rank = min(eff_min_rank, float(specialist_rank_ratio) * r_in)
        if n > 0:
            if prior_sym is not None and n < int(min_specialist_tokens):
                eff_min_rank = 0.0
            else:
                eff_min_rank = min(eff_min_rank, float(specialist_rank_ratio) * float(n))
    else:
        eff_min_rank = float(min_entropy_rank)
    r_ent = spectral_entropy_rank(h_sym, sigma_reg) if eff_min_rank > 0.0 else float(d)
    if eff_min_rank > 0.0 and r_ent < eff_min_rank:
        return _specialist_regularize(
            h_sym, n_tokens, sigma_reg, low_tok_pivot, min_tok_identity, r_ent, max_specialist_reg,
        )
    if n > 0:
        w_p = float(tau) / (float(n) + float(tau))
    else:
        w_p = _unknown_n_prior_weight(h_sym)
    w_e = 1.0 - w_p
    if prior_sym is not None:
        h_blend = w_e * h_sym + w_p * prior_sym
        mode = "shrink_mlp_in"
    else:
        diag_h = np.diag(np.maximum(np.diag(h_sym), 0.0))
        h_blend = w_e * h_sym + w_p * diag_h
        mode = "shrink_diag_fallback"
    return apply_trace_ridge(h_blend, sigma_reg), {
        "mode": mode, "shrunk": True, "specialist": False,
        "entropy_rank": r_ent, "weight_prior": w_p,
    }


def shrink_moe_down_hessian(
    h_down: Any,
    n_tokens: Optional[int] = None,
    tau: float = 8000.0,
    sigma_reg: float = 0.025,
    specialist: bool = False,
    low_tok_pivot: float = 2000.0,
    min_tok_identity: int = 32,
) -> Tuple[Any, Dict[str, Any]]:
    """Shrink one MoE expert down_proj Hessian toward its own diagonal + trace-scaled ridge."""
    h_sym = _sym_f64(h_down)
    d = h_sym.shape[0]
    if tau <= 0.0:
        return apply_trace_ridge(h_sym, sigma_reg), {
            "mode": "raw", "shrunk": False, "specialist": False, "weight_prior": 0.0,
        }
    tr = float(np.trace(h_sym)) / float(d)
    if not np.isfinite(tr) or tr <= 1e-12:
        return np.eye(d, dtype=np.float64), {
            "mode": "identity_dead", "shrunk": False, "specialist": specialist, "weight_prior": 0.0,
        }
    if specialist:
        return _specialist_regularize(h_sym, n_tokens, sigma_reg, low_tok_pivot, min_tok_identity, 0.0)
    n = int(n_tokens) if n_tokens is not None else 0
    if n > 0:
        w_d = float(tau) / (float(n) + float(tau))
    else:
        w_d = _unknown_n_prior_weight(h_sym)
    w_e = 1.0 - w_d
    diag_h = np.diag(np.maximum(np.diag(h_sym), 0.0))
    h_blend = w_e * h_sym + w_d * diag_h
    return apply_trace_ridge(h_blend, sigma_reg), {
        "mode": "shrink_diag", "shrunk": True, "specialist": False, "weight_prior": w_d,
    }


def shrink_moe_down_hessians(
    h_all: Any,
    n_samples: Optional[Sequence[int]] = None,
    tau: float = 8000.0,
    sigma_reg: float = 0.025,
    specialist_mask: Optional[Sequence[bool]] = None,
    low_tok_pivot: float = 2000.0,
    min_tok_identity: int = 32,
) -> Tuple[Any, Dict[str, float]]:
    """Batch diagonal shrinkage over [E, d, d] per-expert down_proj Hessians."""
    arr = np.asarray(h_all, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"Expected [E, d, d] Hessian stack, got shape {arr.shape}")
    n_exp = arr.shape[0]
    out = np.empty_like(arr)
    weights = np.empty(n_exp, dtype=np.float64)
    n_spec = 0
    n_ident = 0
    for e in range(n_exp):
        toks = int(n_samples[e]) if n_samples is not None else None
        spec = bool(specialist_mask[e]) if specialist_mask is not None else False
        out[e], info = shrink_moe_down_hessian(
            arr[e], n_tokens=toks, tau=tau, sigma_reg=sigma_reg, specialist=spec,
            low_tok_pivot=low_tok_pivot, min_tok_identity=min_tok_identity,
        )
        weights[e] = float(info.get("weight_prior", 0.0))
        if info.get("specialist"):
            n_spec += 1
        if str(info.get("mode", "")).endswith("identity") or info.get("mode") == "identity_dead":
            n_ident += 1
    stats = {
        "moe_shrink_w_avg": float(weights.mean()) if n_exp > 0 else 0.0,
        "moe_shrink_w_min": float(weights.min()) if n_exp > 0 else 0.0,
        "moe_shrink_w_max": float(weights.max()) if n_exp > 0 else 0.0,
        "moe_shrink_specialists": float(n_spec),
        "moe_shrink_identity": float(n_ident),
    }
    return out, stats


class MoeShrinkCache:
    """Streaming O(1)-memory sparse-MoE Hessian shrinkage adapter over HessianCache."""

    def __init__(
        self,
        cache: Any,
        layer_prefixes: Sequence[str],
        tau: float = 8000.0,
        sigma_reg: float = 0.025,
        min_entropy_rank: Optional[float] = None,
        low_tok_pivot: float = 2000.0,
        min_tok_identity: int = 32,
    ) -> None:
        self.cache = cache
        self.tau = float(tau)
        self.sigma_reg = float(sigma_reg)
        self.min_entropy_rank = min_entropy_rank
        self.low_tok_pivot = float(low_tok_pivot)
        self.min_tok_identity = int(min_tok_identity)
        self._gu_by_scope: Dict[str, List[str]] = {}
        self._dn_by_scope: Dict[str, List[str]] = {}
        self._mlp_parent: Dict[str, str] = {}
        for pfx in layer_prefixes:
            parsed = parse_moe_expert_prefix(pfx)
            if parsed is None:
                continue
            scope, parent, _, kind = parsed
            self._mlp_parent[scope] = parent
            bucket = self._gu_by_scope if kind == "gate_up" else self._dn_by_scope
            bucket.setdefault(scope, []).append(pfx)
        # Keep only the active layer's single [d, d] mlp_in prior and its entropy rank in memory.
        self._active_scope: Optional[str] = None
        self._active_prior: Optional[Any] = None
        self._active_prior_rank: Optional[float] = None
        self._scope_has_dn: Dict[str, bool] = {}
        self._specialists: Dict[Tuple[str, int], bool] = {}

    def _resolve_mlp_in(self, scope: str, dim_hint: Optional[int] = None) -> Tuple[Optional[Any], Optional[float]]:
        if self.cache is None or np is None:
            return None, None
        if self._active_scope == scope:
            return self._active_prior, self._active_prior_rank
        parent = self._mlp_parent.get(scope, "")
        prior = None
        if parent:
            for cand in (f"{parent}.mlp_in", f"{scope}.gate_up_proj"):
                loaded = self.cache.load(cand)
                if loaded is not None and (dim_hint is None or int(loaded[1]) == int(dim_hint)):
                    prior = _sym_f64(loaded[0])
                    break
        if prior is None:
            h_sum = None
            w_total = 0.0
            seen_experts: set[int] = set()
            for pfx in self._gu_by_scope.get(scope, ()):
                parsed = parse_moe_expert_prefix(pfx)
                if parsed is None or parsed[2] in seen_experts:
                    continue
                loaded = self.cache.load(pfx)
                if loaded is None:
                    continue
                h_e, k_e, n_e = loaded
                if dim_hint is not None and int(k_e) != int(dim_hint):
                    continue
                h_arr = np.asarray(h_e, dtype=np.float64)
                tr_e = float(np.trace(h_arr)) / float(k_e)
                if not np.isfinite(tr_e) or tr_e <= 1e-12:
                    continue
                seen_experts.add(parsed[2])
                w = float(n_e) if int(n_e) > 0 else 1.0
                if h_sum is None:
                    h_sum = np.zeros((int(k_e), int(k_e)), dtype=np.float64)
                h_sum += w * h_arr
                w_total += w
            if h_sum is not None and w_total > 0.0:
                prior = _sym_f64(h_sum * (1.0 / w_total))
        self._active_scope = scope
        self._active_prior = prior
        self._active_prior_rank = (
            spectral_entropy_rank(prior, self.sigma_reg) if prior is not None else None
        )
        return prior, self._active_prior_rank

    def _scope_has_down_cache(self, scope: str) -> bool:
        if scope not in self._scope_has_dn:
            self._scope_has_dn[scope] = any(
                self.cache.has(pfx) for pfx in self._dn_by_scope.get(scope, ())
            )
        return self._scope_has_dn[scope]

    def load_hessian(self, prefix: str, k_hint: Optional[int] = None) -> Tuple[Optional[Any], Dict[str, Any]]:
        """Load and shrink the Hessian for prefix if it is a MoE expert; else return raw cached H."""
        if self.cache is None or np is None:
            return None, {}
        loaded = self.cache.load(prefix)
        if self.tau <= 0.0:
            return (loaded[0] if loaded is not None else None), {}
        parsed = parse_moe_expert_prefix(prefix)
        if parsed is None:
            return (loaded[0] if loaded is not None else None), {}
        scope, _, expert_idx, kind = parsed
        if kind == "gate_up":
            dim = int(loaded[1]) if loaded is not None else k_hint
            prior, prior_rank = self._resolve_mlp_in(scope, dim_hint=dim)
            if loaded is None:
                if prior is None:
                    return None, {}
                return apply_trace_ridge(prior, self.sigma_reg), {
                    "mode": "prior_missing", "shrunk": True, "specialist": False, "weight_prior": 1.0,
                }
            h_out, info = shrink_moe_gate_up_hessian(
                loaded[0], n_tokens=int(loaded[2]), h_mlp_in=prior, tau=self.tau,
                sigma_reg=self.sigma_reg, min_entropy_rank=self.min_entropy_rank,
                low_tok_pivot=self.low_tok_pivot, min_tok_identity=self.min_tok_identity,
                prior_entropy_rank=prior_rank,
            )
            self._specialists[(scope, expert_idx)] = bool(info.get("specialist", False))
            return h_out, info
        if loaded is None:
            if k_hint is not None and self._scope_has_down_cache(scope):
                return np.eye(int(k_hint), dtype=np.float64), {
                    "mode": "identity_missing", "shrunk": False, "specialist": False, "weight_prior": 0.0,
                }
            return None, {}
        spec = self._specialists.get((scope, expert_idx), False)
        return shrink_moe_down_hessian(
            loaded[0], n_tokens=int(loaded[2]), tau=self.tau, sigma_reg=self.sigma_reg,
            specialist=spec, low_tok_pivot=self.low_tok_pivot, min_tok_identity=self.min_tok_identity,
        )

    def shrink_shared(self, prefix: str, h_shared: Any, n_tokens: int = 0) -> Tuple[Any, Dict[str, Any]]:
        """Apply gate/up MoE shrinkage to a sibling-shared expert Hessian (e.g. expert e gate+up)."""
        if self.tau <= 0.0 or np is None:
            return h_shared, {}
        parsed = parse_moe_expert_prefix(prefix)
        if parsed is None or parsed[3] != "gate_up":
            return h_shared, {}
        scope, _, expert_idx, _ = parsed
        d = int(np.asarray(h_shared).shape[0])
        prior, prior_rank = self._resolve_mlp_in(scope, dim_hint=d)
        h_out, info = shrink_moe_gate_up_hessian(
            h_shared, n_tokens=int(n_tokens), h_mlp_in=prior, tau=self.tau,
            sigma_reg=self.sigma_reg, min_entropy_rank=self.min_entropy_rank,
            low_tok_pivot=self.low_tok_pivot, min_tok_identity=self.min_tok_identity,
            prior_entropy_rank=prior_rank,
        )
        self._specialists[(scope, expert_idx)] = bool(info.get("specialist", False))
        return h_out, info
