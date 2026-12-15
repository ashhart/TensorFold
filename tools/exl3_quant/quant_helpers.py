"""High-leverage EXL3 quantization math helpers: QEP/GPTAQ, adaptive EB shrinkage, SwiGLU balancing, best-of search."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


class QepAccumulator:
    """Streams H_q = (X_q^T X_q)/N, cross-covariance dC = ((X_bf - X_q)^T X_q)/N, and mean(X_q) in FP64."""

    def __init__(self, k: int) -> None:
        self.k = int(k)
        self.h_q = np.zeros((self.k, self.k), dtype=np.float64)
        self.delta_c = np.zeros((self.k, self.k), dtype=np.float64)
        self.sum_x = np.zeros((self.k,), dtype=np.float64)
        self.n_samples = 0

    def update(self, x_q: np.ndarray, x_bf: Optional[np.ndarray] = None) -> int:
        """Accumulate one batch [..., K] of quantized activations and optional BF16 reference activations."""
        q2 = np.ascontiguousarray(x_q, dtype=np.float32).reshape(-1, self.k)
        n = int(q2.shape[0])
        if n == 0:
            return 0
        self.h_q += (q2.T @ q2).astype(np.float64, copy=False)
        self.sum_x += q2.sum(axis=0, dtype=np.float64)
        if x_bf is not None:
            b2 = np.ascontiguousarray(x_bf, dtype=np.float32).reshape(-1, self.k)
            diff = b2 - q2
            self.delta_c += (diff.T @ q2).astype(np.float64, copy=False)
        self.n_samples += n
        return n

    def finalize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (H_q, delta_C, mean_x) normalized by n_samples."""
        inv = 1.0 / float(max(self.n_samples, 1))
        h = self.h_q * inv
        h = 0.5 * (h + h.T)
        dc = self.delta_c * inv
        mx = self.sum_x * inv
        return h, dc, mx


def compute_qep_target_weight(
    w_nk: np.ndarray,
    delta_c: np.ndarray,
    h_q: np.ndarray,
    qep_alpha: float = 0.5,
    qep_damp: float = 0.05,
    max_rel_shift: float = 0.20,
) -> np.ndarray:
    """Compute GPTAQ/QEP error-cancelling target W_target = W + alpha * W @ dC @ (H_q + lam*I)^-1.

    Associates (W @ dC) first so the linear solve has N right-hand sides instead of K, and uses
    SPD Cholesky in FP32 (for large K >= 4096) or FP64.
    """
    if qep_alpha <= 0.0 or delta_c is None:
        return np.ascontiguousarray(w_nk, dtype=np.float32)
    k = h_q.shape[0]
    tr = float(np.trace(h_q)) / float(max(k, 1))
    if not np.isfinite(tr) or tr <= 1e-12:
        return np.ascontiguousarray(w_nk, dtype=np.float32)
    dt = np.float32 if k >= 4096 else np.float64
    h_reg = (0.5 * (h_q + h_q.T)).astype(dt, copy=True)
    h_reg[np.diag_indices(k)] += dt(float(qep_damp) * tr)
    w_d = np.asarray(w_nk, dtype=dt)
    rhs_t = (w_d @ np.asarray(delta_c, dtype=dt)).T  # [K, N]
    try:
        try:
            import scipy.linalg as _sla  # type: ignore

            c_fac = _sla.cho_factor(h_reg, lower=True, overwrite_a=True, check_finite=False)
            dw = (float(qep_alpha) * _sla.cho_solve(c_fac, rhs_t, check_finite=False).T)
        except Exception:
            dw = float(qep_alpha) * np.linalg.solve(h_reg, rhs_t).T
    except np.linalg.LinAlgError:
        return np.ascontiguousarray(w_nk, dtype=np.float32)
    w_norm = float(np.linalg.norm(w_d))
    dw_norm = float(np.linalg.norm(dw))
    if not np.isfinite(dw_norm) or w_norm <= 1e-12:
        return np.ascontiguousarray(w_nk, dtype=np.float32)
    if dw_norm > max_rel_shift * w_norm:
        dw = dw * dt((max_rel_shift * w_norm) / dw_norm)
    return np.ascontiguousarray(w_d + dw, dtype=np.float32)


def adaptive_eb_shrink_hessians(
    h_all: np.ndarray,
    reff_pivot: float = 24.0,
    min_lam_mean: float = 0.08,
    max_lam_mean: float = 0.80,
    lam_eye_base: float = 0.08,
    lam_eye_scale: float = 0.18,
    n_samples: Optional[Sequence[int]] = None,
    n_pivot: float = 256.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Effective-rank / sample-count adaptive Empirical Bayes shrinkage for per-expert MoE Hessians.

    Starved or rank-deficient experts (low participation ratio reff = tr(H)^2 / ||H||_F^2) shrink
    strongly toward the trace-matched layer mean + ridge, while hot full-rank specialized experts
    (e.g. coding experts) retain ~85-92% of their own Hessian subspace.
    """
    n_exp, dim, _ = h_all.shape
    h_mean = h_all.mean(axis=0)
    tr_mean = max(float(np.trace(h_mean)) / float(dim), 1e-12)
    eye = np.eye(dim, dtype=np.float64)
    out = np.empty_like(h_all)
    lams = np.empty(n_exp, dtype=np.float64)
    reffs = np.empty(n_exp, dtype=np.float64)
    for e in range(n_exp):
        h_e = h_all[e]
        tr_sum = float(np.trace(h_e))
        tr_e = max(tr_sum / float(dim), 1e-12)
        frob2 = float(np.sum(h_e * h_e))
        reff = (tr_sum * tr_sum) / max(frob2, 1e-30) if tr_sum > 1e-12 else 0.0
        reffs[e] = reff
        lam_r = float(reff_pivot) / (reff + float(reff_pivot))
        if n_samples is not None:
            lam_n = float(n_pivot) / (float(max(n_samples[e], 0)) + float(n_pivot))
            lam = max(lam_r, lam_n)
        else:
            lam = lam_r
        lam = float(np.clip(lam, min_lam_mean, max_lam_mean))
        lams[e] = lam
        lam_eye = float(lam_eye_base) + float(lam_eye_scale) * lam
        if tr_sum <= 1e-12:
            out[e] = h_mean + lam_eye * tr_mean * eye
        else:
            h_m_scaled = h_mean * (tr_e / tr_mean)
            out[e] = (1.0 - lam) * h_e + lam * h_m_scaled + lam_eye * tr_e * eye
    stats = {
        "lam_mean_avg": float(lams.mean()),
        "lam_mean_min": float(lams.min()),
        "lam_mean_max": float(lams.max()),
        "reff_med": float(np.median(reffs)),
    }
    return out, stats


def compute_swiglu_scales(
    w_dn_nk: np.ndarray,
    h_dn: np.ndarray,
    alpha_h: float = -0.15,
    alpha_w: float = 0.5,
) -> np.ndarray:
    """Exact BF16-invariant SwiGLU channel scaling s_j (W_up[j] *= s_j, W_down[:, j] /= s_j)."""
    diag = np.maximum(np.diag(h_dn), 1e-12)
    med_d = float(np.median(diag))
    crms = np.maximum(np.sqrt(np.mean(w_dn_nk.astype(np.float64) ** 2, axis=0)), 1e-8)
    med_r = float(np.median(crms))
    s = ((crms / med_r) ** alpha_w) * ((diag / med_d) ** alpha_h)
    s = np.clip(s, 0.1, 10.0)
    s = s / np.exp(np.mean(np.log(s)))
    return s.astype(np.float64)


def absorb_bias_dc(
    bias: np.ndarray,
    w_orig_nk: np.ndarray,
    w_hat_nk: np.ndarray,
    mean_x: np.ndarray,
) -> np.ndarray:
    """Cancel DC activation mean shift via exact bias absorption: b' = b + (W - W_hat) @ mean_x."""
    dw = np.asarray(w_orig_nk, dtype=np.float64) - np.asarray(w_hat_nk, dtype=np.float64)
    shift = dw @ np.asarray(mean_x, dtype=np.float64)
    return (np.asarray(bias, dtype=np.float64) + shift).astype(np.float32)


def quantize_best(
    quantizer: Any,
    weight: Any,
    hessian: Any,
    bits: float,
    codebooks: Sequence[str] = ("mul1",),
    seeds: Sequence[int] = (0,),
    **kwargs: Any,
) -> Any:
    """Try candidate (codebook, seed) pairs and monotonically keep the lowest proxy_err QuantizedTensor."""
    is_half = (int(round(bits * 2.0)) % 2) == 1
    valid_cbs = [cb for cb in codebooks if not (is_half and cb.lower() != "mul1")]
    if not valid_cbs:
        valid_cbs = ["mul1"]
    best = None
    for cb in valid_cbs:
        for sd in seeds:
            qt = quantizer.quantize_layer(
                weight, hessian=hessian, bits=bits, codebook=cb, seed=int(sd), **kwargs
            )
            if best is None or qt.stats.proxy_err < best.stats.proxy_err:
                best = qt
    assert best is not None
    return best


def load_fisher_sensitivities(fisher_json: Any, power: float = 1.0) -> Dict[str, float]:
    """Load median-normalized per-parameter KL-Fisher sensitivity ((f_layer / params) ** power) from Fisher JSON."""
    import json
    from pathlib import Path

    raw = json.loads(Path(fisher_json).read_text())
    vals: Dict[str, float] = {}
    for base, info in raw.items():
        sh = info.get("shape") or [1, 1]
        numel = max(int(sh[0]) * int(sh[1]), 1)
        vals[base] = max(float(info.get("f_layer", 0.0)) / numel, 1e-30)
    pos = sorted(v for k, v in vals.items() if k != "lm_head" and v > 0.0)
    med = pos[len(pos) // 2] if pos else 1.0
    return {k: (v / max(med, 1e-30)) ** float(power) for k, v in vals.items()}


def hessian_energy(w_nk: np.ndarray, h_kk: Optional[np.ndarray]) -> float:
    """Compute tr(W H W^T) / N as a fast proxy for layer output signal energy."""
    w = np.asarray(w_nk, dtype=np.float32)
    if h_kk is None:
        return float(np.mean(w * w))
    h = np.asarray(h_kk, dtype=np.float32)
    wh = w @ h
    return float(np.sum(wh * w) / max(w.shape[0], 1))


def build_exl3_calibration_ids(
    model_dir: Any,
    cal_dir: Any,
    rows: int,
    cols: int,
    mix: str = "standard",
) -> np.ndarray:
    """Build tokenized calibration matrix [rows, cols] (int32) in standard ExLlamaV3 or agentic/code-heavy mix."""
    from pathlib import Path
    import random
    import torch
    from transformers import AutoTokenizer

    cal_path = Path(cal_dir)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    vocab_size = int(tok.vocab_size)
    eos_id, bos_id = tok.eos_token_id, tok.bos_token_id

    def encode_piece(text: str, add_special: bool) -> List[int]:
        ids = tok.encode(text, add_special_tokens=False)
        if add_special:
            if bos_id is not None:
                ids = [bos_id] + ids
            if eos_id is not None:
                ids = ids + [eos_id]
        return ids

    def split_art(articles: List[str], n_rows: int) -> List[List[int]]:
        out: List[List[int]] = []
        idx, cur = 0, []
        while len(out) < n_rows:
            cur.extend(encode_piece(articles[idx % len(articles)], len(out) % 2 == 0))
            if len(cur) >= cols:
                out.append(cur[:cols])
                cur = []
            idx += 1
        return out

    def split_wiki(text: str, n_rows: int) -> List[List[int]]:
        arts = [a[a.find("\n") + 1 :] for a in text.split("</doc>\n")]
        return split_art([a for a in arts if len(a) > 50], n_rows)

    def split_tiny(text: str, n_rows: int) -> List[List[int]]:
        return split_art([a.strip() for a in text.split("<|endoftext|>") if a.strip()], n_rows)

    def shuffle_lines(text: str, n_rows: int) -> List[List[int]]:
        arts = [a for a in text.split("\n") if a and not a.isspace()]
        random.Random(0).shuffle(arts)
        return split_art(arts, n_rows)

    def split_raw(text: str, n_rows: int) -> List[List[int]]:
        ids = tok.encode(text, add_special_tokens=False)
        return [ids[i * cols : (i + 1) * cols] for i in range(n_rows)]

    def random_data(_text: Optional[str], n_rows: int) -> List[List[int]]:
        torch.manual_seed(0)
        return torch.randint(0, vocab_size, (n_rows, cols), dtype=torch.long).tolist()

    if mix == "agentic":
        specs = [
            ("c4.utf8", 15, shuffle_lines), ("code.utf8", 35, split_raw),
            ("multilingual.utf8", 10, shuffle_lines), ("technical.utf8", 20, split_raw),
            ("wiki.utf8", 40, split_wiki), ("tiny.utf8", 5, split_tiny), (None, 10, random_data),
        ]
    else:
        specs = [
            ("c4.utf8", 20, shuffle_lines), ("code.utf8", 20, split_raw),
            ("multilingual.utf8", 10, shuffle_lines), ("technical.utf8", 10, split_raw),
            ("wiki.utf8", 50, split_wiki), ("tiny.utf8", 5, split_tiny), (None, 20, random_data),
        ]
    dist_sum = sum(w for _, w, _ in specs)
    cal_rows: List[List[int]] = []
    for fname, weight, proc in specs:
        target = max(1, int(weight / dist_sum * rows)) if fname else max(1, rows - len(cal_rows))
        cal_rows.extend(proc((cal_path / fname).read_text(encoding="utf-8"), target) if fname else proc(None, target))
    return np.asarray(cal_rows[:rows], dtype=np.int32)
