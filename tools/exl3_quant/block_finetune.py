"""Stock-EXL3 format-compatible post-quantization block fine-tuning (suh, svh, biases, norms).

In EXL3, W_hat = diag(suh) @ (H_128 @ Q @ H_128) @ diag(svh) (in [K, N] layout), so multiplying
suh by m_u and svh by m_v scales W_hat by outer(m_u, m_v) WITHOUT altering the quantized trellis.
This module optimizes smooth scale multipliers (m_u, m_v), linear biases, and RMSNorm weights via
short Adam steps against BF16 layer outputs, folding the learned scales back into FP16 suh/svh with
strict monotonic rollback if FP16-rounded loss does not improve.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np
except ImportError:
    _np = None


@dataclass
class FinetuneReport:
    """Before/after reconstruction telemetry for one fine-tuned layer or block."""

    mse_before: float
    mse_after: float
    accepted: bool
    steps: int


def _apply_f16_scale_update(
    suh: Any,
    svh: Any,
    m_u: Any,
    m_v: Any,
    k_orig: int,
    n_orig: int,
) -> Tuple[Any, Any, Any, Any]:
    """Fold multipliers into FP16 suh/svh and return (suh_new_f16, svh_new_f16, eff_mu, eff_mv)."""
    suh_f64 = _np.asarray(suh, dtype=_np.float64).copy()
    svh_f64 = _np.asarray(svh, dtype=_np.float64).copy()
    suh_new = suh_f64.copy()
    svh_new = svh_f64.copy()
    suh_new[:k_orig] *= m_u[:k_orig]
    svh_new[:n_orig] *= m_v[:n_orig]
    suh_f16 = suh_new.astype(_np.float16)
    svh_f16 = svh_new.astype(_np.float16)
    # Effective multipliers after FP16 rounding for exact monotonic validation.
    eff_mu = _np.where(_np.abs(suh_f64[:k_orig]) > 1e-12, suh_f16[:k_orig].astype(_np.float64) / suh_f64[:k_orig], 1.0)
    eff_mv = _np.where(_np.abs(svh_f64[:n_orig]) > 1e-12, svh_f16[:n_orig].astype(_np.float64) / svh_f64[:n_orig], 1.0)
    return suh_f16, svh_f16, eff_mu.astype(_np.float32), eff_mv.astype(_np.float32)


def finetune_linear_scales(
    w_hat_nk: Any,
    suh: Any,
    svh: Any,
    x_calib: Any,
    y_target: Any,
    bias: Optional[Any] = None,
    steps: int = 35,
    lr: float = 2e-2,
    weight_decay: float = 1e-4,
    clamp_range: Tuple[float, float] = (0.75, 1.33),
) -> Tuple[Any, Any, Optional[Any], FinetuneReport]:
    """Optimize continuous suh/svh multipliers (+ optional bias) for one EXL3 linear projection.

    Uses PyTorch autograd (GPU/MPS/CPU) when torch is installed, or analytical NumPy Adam fallback.
    Evaluates exact FP16-rounded suh/svh before committing; rolls back strictly if MSE worsens.
    """
    if _np is None:
        raise RuntimeError("numpy is required for finetune_linear_scales")
    w0 = _np.ascontiguousarray(w_hat_nk, dtype=_np.float32)
    n_orig, k_orig = w0.shape
    x = _np.ascontiguousarray(x_calib, dtype=_np.float32).reshape(-1, k_orig)
    y = _np.ascontiguousarray(y_target, dtype=_np.float32).reshape(-1, n_orig)
    b0 = _np.ascontiguousarray(bias, dtype=_np.float32).reshape(n_orig) if bias is not None else None
    y0 = x @ w0.T + (b0[None, :] if b0 is not None else 0.0)
    mse_before = float(_np.mean((y0 - y) ** 2))
    if not _np.isfinite(mse_before) or mse_before <= 1e-18 or steps <= 0:
        return _np.asarray(suh, dtype=_np.float16).copy(), _np.asarray(svh, dtype=_np.float16).copy(), (b0.copy() if b0 is not None else None), FinetuneReport(mse_before, mse_before, False, 0)

    # Analytical Adam in NumPy (zero framework overhead, exact gradients for diag(m_v) W0 diag(m_u)).
    mu = _np.ones((k_orig,), dtype=_np.float32)
    mv = _np.ones((n_orig,), dtype=_np.float32)
    b = b0.copy() if b0 is not None else None
    m_mu = _np.zeros_like(mu)
    v_mu = _np.zeros_like(mu)
    m_mv = _np.zeros_like(mv)
    v_mv = _np.zeros_like(mv)
    m_b = _np.zeros_like(b) if b is not None else None
    v_b = _np.zeros_like(b) if b is not None else None
    b1, b2, eps = 0.9, 0.999, 1e-8
    inv_el = 2.0 / float(y.size)
    lo, hi = float(clamp_range[0]), float(clamp_range[1])

    for step in range(1, int(steps) + 1):
        xm = x * mu[None, :]
        z = xm @ w0.T
        pred = z * mv[None, :] + (b[None, :] if b is not None else 0.0)
        err = (pred - y) * inv_el  # [T, N]
        g_mv = _np.sum(err * z, axis=0) + weight_decay * (mv - 1.0)
        emv = err * mv[None, :]  # [T, N]
        g_xm = emv @ w0  # [T, K]
        g_mu = _np.sum(g_xm * x, axis=0) + weight_decay * (mu - 1.0)

        bc1 = 1.0 - (b1 ** step)
        bc2 = 1.0 - (b2 ** step)
        m_mu = b1 * m_mu + (1.0 - b1) * g_mu
        v_mu = b2 * v_mu + (1.0 - b2) * (g_mu * g_mu)
        mu = _np.clip(mu - lr * (m_mu / bc1) / (_np.sqrt(v_mu / bc2) + eps), lo, hi)

        m_mv = b1 * m_mv + (1.0 - b1) * g_mv
        v_mv = b2 * v_mv + (1.0 - b2) * (g_mv * g_mv)
        mv = _np.clip(mv - lr * (m_mv / bc1) / (_np.sqrt(v_mv / bc2) + eps), lo, hi)

        if b is not None and m_b is not None and v_b is not None:
            g_b = _np.sum(err, axis=0)
            m_b = b1 * m_b + (1.0 - b1) * g_b
            v_b = b2 * v_b + (1.0 - b2) * (g_b * g_b)
            b = b - lr * (m_b / bc1) / (_np.sqrt(v_b / bc2) + eps)

    suh_f16, svh_f16, eff_mu, eff_mv = _apply_f16_scale_update(suh, svh, mu, mv, k_orig, n_orig)
    b_f16 = b.astype(_np.float16).astype(_np.float32) if b is not None else None
    y_after = ((x * eff_mu[None, :]) @ w0.T) * eff_mv[None, :] + (b_f16[None, :] if b_f16 is not None else 0.0)
    mse_after = float(_np.mean((y_after - y) ** 2))
    if _np.isfinite(mse_after) and mse_after < mse_before:
        return suh_f16, svh_f16, b_f16, FinetuneReport(mse_before, mse_after, True, int(steps))
    return (
        _np.asarray(suh, dtype=_np.float16).copy(),
        _np.asarray(svh, dtype=_np.float16).copy(),
        (b0.copy() if b0 is not None else None),
        FinetuneReport(mse_before, mse_before, False, int(steps)),
    )


def finetune_torch_block(
    block: Any,
    exl3_specs: Dict[str, Tuple[Any, Any, int, int]],
    inputs: Sequence[Tuple[Tuple[Any, ...], Dict[str, Any]]],
    targets: Sequence[Any],
    steps: int = 30,
    lr: float = 1e-3,
    train_norms: bool = True,
    train_biases: bool = True,
    clamp_range: Tuple[float, float] = (0.75, 1.33),
) -> Tuple[Dict[str, Tuple[Any, Any]], FinetuneReport]:
    """Jointly fine-tune continuous (suh, svh, biases, RMSNorm weights) of a PyTorch decoder block.

    `exl3_specs` maps linear module name -> (suh_f16_np, svh_f16_np, k_orig, n_orig).
    Wraps those modules with differentiable outer scale multipliers (m_u, m_v), runs `steps` Adam
    updates minimizing block output MSE against BF16 `targets`, verifies FP16-rounded scales, and
    rolls back all modified parameters strictly if post-rounding MSE does not decrease.
    """
    import torch  # type: ignore

    modules_map = dict(block.named_modules())
    device = next(block.parameters()).device
    dtype = next(block.parameters()).dtype
    saved_params: Dict[str, Any] = {}
    opt_params: List[Any] = []
    scale_params: Dict[str, Tuple[Any, Any, Any, Any]] = {}
    orig_forwards: List[Tuple[Any, Any]] = []

    for p in block.parameters():
        p.requires_grad_(False)
    for name, mod in modules_map.items():
        cls_low = type(mod).__name__.lower()
        if train_norms and ("norm" in cls_low) and hasattr(mod, "weight") and mod.weight is not None:
            saved_params[f"{name}.weight"] = mod.weight.detach().clone()
            mod.weight.requires_grad_(True)
            opt_params.append(mod.weight)
        if train_biases and isinstance(mod, torch.nn.Linear) and mod.bias is not None:
            saved_params[f"{name}.bias"] = mod.bias.detach().clone()
            mod.bias.requires_grad_(True)
            opt_params.append(mod.bias)
        if name in exl3_specs and isinstance(mod, torch.nn.Linear):
            suh_np, svh_np, k_orig, n_orig = exl3_specs[name]
            mu = torch.nn.Parameter(torch.ones((k_orig,), device=device, dtype=torch.float32))
            mv = torch.nn.Parameter(torch.ones((n_orig,), device=device, dtype=torch.float32))
            scale_params[name] = (mu, mv, suh_np, svh_np)
            opt_params.extend([mu, mv])
            orig_fwd = mod.forward
            orig_forwards.append((mod, orig_fwd))

            def _make_fwd(fn: Callable[..., Any], p_mu: Any, p_mv: Any) -> Callable[..., Any]:
                def _fwd(x: Any) -> Any:
                    y_out = fn(x * p_mu.to(dtype=x.dtype))
                    return y_out * p_mv.to(dtype=y_out.dtype)

                return _fwd

            mod.forward = _make_fwd(orig_fwd, mu, mv)  # type: ignore[method-assign]

    def _eval_mse() -> float:
        total = 0.0
        with torch.no_grad():
            for (args, kwargs), tgt in zip(inputs, targets):
                out = block(*args, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
                total += float(torch.mean((h.float() - tgt.to(device=device).float()) ** 2).item())
        return total / float(max(len(inputs), 1))

    mse_before = _eval_mse()
    if opt_params and steps > 0 and mse_before > 1e-18:
        opt = torch.optim.Adam(opt_params, lr=lr)
        lo, hi = float(clamp_range[0]), float(clamp_range[1])
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            loss_sum = None
            for (args, kwargs), tgt in zip(inputs, targets):
                out = block(*args, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
                l_i = torch.mean((h.float() - tgt.to(device=device).float()) ** 2)
                loss_sum = l_i if loss_sum is None else (loss_sum + l_i)
            assert loss_sum is not None
            (loss_sum / float(max(len(inputs), 1))).backward()
            opt.step()
            with torch.no_grad():
                for mu, mv, _, _ in scale_params.values():
                    mu.clamp_(lo, hi)
                    mv.clamp_(lo, hi)

    # Fold into exact FP16 suh/svh and validate post-rounding MSE before accepting.
    updated_scales: Dict[str, Tuple[Any, Any]] = {}
    with torch.no_grad():
        for name, (mu, mv, suh_np, svh_np) in scale_params.items():
            _, _, k_orig, n_orig = exl3_specs[name]
            suh_f16, svh_f16, eff_mu, eff_mv = _apply_f16_scale_update(
                suh_np, svh_np, mu.detach().cpu().numpy(), mv.detach().cpu().numpy(), k_orig, n_orig
            )
            updated_scales[name] = (suh_f16, svh_f16)
            mu.copy_(torch.from_numpy(eff_mu).to(device=device))
            mv.copy_(torch.from_numpy(eff_mv).to(device=device))
    mse_after = _eval_mse()

    for mod, orig_fwd in orig_forwards:
        mod.forward = orig_fwd  # type: ignore[method-assign]
    for p in block.parameters():
        p.requires_grad_(False)

    if _np is not None and _np.isfinite(mse_after) and mse_after < mse_before:
        with torch.no_grad():
            for name, (_, _, suh_np, svh_np) in scale_params.items():
                mod = modules_map[name]
                suh_f16, svh_f16 = updated_scales[name]
                _, _, k_orig, n_orig = exl3_specs[name]
                eff_mu = _np.where(_np.abs(suh_np[:k_orig]) > 1e-12, suh_f16[:k_orig].astype(_np.float64) / suh_np[:k_orig].astype(_np.float64), 1.0)
                eff_mv = _np.where(_np.abs(svh_np[:n_orig]) > 1e-12, svh_f16[:n_orig].astype(_np.float64) / svh_np[:n_orig].astype(_np.float64), 1.0)
                w_new = mod.weight.detach().float() * torch.from_numpy(eff_mv.astype(_np.float32)).to(device)[:, None] * torch.from_numpy(eff_mu.astype(_np.float32)).to(device)[None, :]
                mod.weight.copy_(w_new.to(dtype=dtype))
        return updated_scales, FinetuneReport(mse_before, mse_after, True, int(steps))

    # Strict monotonic rollback: restore every norm/bias and return original suh/svh untouched.
    with torch.no_grad():
        for full_key, orig_t in saved_params.items():
            mod_name, attr = full_key.rsplit(".", 1)
            getattr(modules_map[mod_name], attr).copy_(orig_t)
    orig_scales = {n: (_np.asarray(s[0], dtype=_np.float16).copy(), _np.asarray(s[1], dtype=_np.float16).copy()) for n, s in exl3_specs.items()}
    return orig_scales, FinetuneReport(mse_before, mse_before, False, int(steps))
