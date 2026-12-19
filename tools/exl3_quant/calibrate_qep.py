"""GPU-accelerated Gram accumulation (MLX / PyTorch CUDA & MPS) and sequential QEP calibration."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

try:
    import numpy as _np
except ImportError:
    _np = None

if __package__ in (None, ""):
    from quant_helpers import QepAccumulator  # type: ignore
else:
    from .quant_helpers import QepAccumulator


def gpu_gram_f64(activations: Any, k: int) -> Tuple[Any, int]:
    """Compute (X^T X in FP64 ndarray, n_rows) on GPU for MLX/PyTorch or CPU NumPy fallback."""
    if _np is None:
        raise RuntimeError("numpy is required for gpu_gram_f64")
    mod = type(activations).__module__
    if mod.startswith("torch"):
        import torch  # type: ignore

        t = activations.detach()
        if t.ndim < 1 or int(t.shape[-1]) != k:
            raise ValueError(f"Expected activations with last dim {k}, got shape {tuple(t.shape)}")
        t2 = t.reshape(-1, k)
        n_rows = int(t2.shape[0])
        if n_rows == 0:
            return _np.zeros((k, k), dtype=_np.float64), 0
        with torch.no_grad():
            if t2.device.type in ("cuda", "mps"):
                x_f32 = t2.float()
                gram = torch.mm(x_f32.t(), x_f32).to(device="cpu", dtype=torch.float64).numpy()
                return gram, n_rows
            x_f64 = t2.to(dtype=torch.float64)
            gram = torch.mm(x_f64.t(), x_f64).numpy()
            return gram, n_rows
    if mod.startswith("mlx"):
        import mlx.core as mx  # type: ignore

        if len(activations.shape) < 1 or int(activations.shape[-1]) != k:
            raise ValueError(f"Expected activations with last dim {k}, got shape {tuple(activations.shape)}")
        x2 = activations.reshape((-1, k)).astype(mx.float32)
        n_rows = int(x2.shape[0])
        if n_rows == 0:
            return _np.zeros((k, k), dtype=_np.float64), 0
        gram_mx = mx.matmul(mx.transpose(x2), x2)
        mx.eval(gram_mx)
        return _np.asarray(gram_mx, dtype=_np.float64), n_rows
    arr = _np.asarray(activations)
    if arr.ndim < 1 or int(arr.shape[-1]) != k:
        raise ValueError(f"Expected activations with last dim {k}, got shape {arr.shape}")
    arr2 = _np.ascontiguousarray(arr.reshape(-1, k), dtype=_np.float64)
    n_rows = int(arr2.shape[0])
    if n_rows == 0:
        return _np.zeros((k, k), dtype=_np.float64), 0
    return arr2.T @ arr2, n_rows


def gpu_cross_cov_f64(x_q: Any, x_bf: Any, k: int) -> Tuple[Any, Any, Any, int]:
    """Compute (H_q_sum, dC_sum, sum_x_q, n_rows) on GPU for MLX/PyTorch or CPU NumPy fallback."""
    if _np is None:
        raise RuntimeError("numpy is required for gpu_cross_cov_f64")
    mod = type(x_q).__module__
    if mod.startswith("torch"):
        import torch  # type: ignore

        q2 = x_q.detach().reshape(-1, k).float()
        b2 = x_bf.detach().to(device=q2.device).reshape(-1, k).float()
        n_rows = int(q2.shape[0])
        if n_rows == 0:
            return _np.zeros((k, k)), _np.zeros((k, k)), _np.zeros((k,)), 0
        with torch.no_grad():
            hq = torch.mm(q2.t(), q2).to(device="cpu", dtype=torch.float64).numpy()
            dc = torch.mm((b2 - q2).t(), q2).to(device="cpu", dtype=torch.float64).numpy()
            sx = q2.sum(dim=0, dtype=torch.float64).to(device="cpu").numpy()
        return hq, dc, sx, n_rows
    if mod.startswith("mlx"):
        import mlx.core as mx  # type: ignore

        q2 = x_q.reshape((-1, k)).astype(mx.float32)
        b2 = x_bf.reshape((-1, k)).astype(mx.float32)
        n_rows = int(q2.shape[0])
        if n_rows == 0:
            return _np.zeros((k, k)), _np.zeros((k, k)), _np.zeros((k,)), 0
        hq_m = mx.matmul(mx.transpose(q2), q2)
        dc_m = mx.matmul(mx.transpose(b2 - q2), q2)
        sx_m = mx.sum(q2, axis=0)
        mx.eval(hq_m, dc_m, sx_m)
        return (
            _np.asarray(hq_m, dtype=_np.float64),
            _np.asarray(dc_m, dtype=_np.float64),
            _np.asarray(sx_m, dtype=_np.float64),
            n_rows,
        )
    q2_np = _np.ascontiguousarray(x_q, dtype=_np.float64).reshape(-1, k)
    b2_np = _np.ascontiguousarray(x_bf, dtype=_np.float64).reshape(-1, k)
    n_rows = int(q2_np.shape[0])
    if n_rows == 0:
        return _np.zeros((k, k)), _np.zeros((k, k)), _np.zeros((k,)), 0
    return q2_np.T @ q2_np, (b2_np - q2_np).T @ q2_np, q2_np.sum(axis=0), n_rows


class SequentialQepCalibrator:
    """Layer-by-layer quantized-state + QEP (GPTAQ) calibrator tracking paired (X_q, X_bf) streams.

    For each block i, records exact (H_q, delta_C, mean_x) from quantized inputs X_q and BF16
    reference inputs X_bf, quantizes the block via `quantize_block_fn`, and advances both streams
    so downstream layers see true quantized activation drift rather than unquantized BF16 states.
    """

    def __init__(self, qep_alpha: float = 0.5, qep_damp: float = 0.05) -> None:
        self.qep_alpha = float(qep_alpha)
        self.qep_damp = float(qep_damp)

    def collect_projection_stats(
        self,
        k: int,
        x_q_batches: Sequence[Any],
        x_bf_batches: Optional[Sequence[Any]] = None,
    ) -> Tuple[Any, Any, Any]:
        """Accumulate (H_q, delta_C, mean_x) across paired activation batches on GPU when available."""
        acc = QepAccumulator(k)
        if x_bf_batches is None:
            for xq in x_q_batches:
                gram, n = gpu_gram_f64(xq, k)
                if n > 0:
                    acc.h_q += gram
                    arr = _np.asarray(xq.detach().cpu().float().numpy() if type(xq).__module__.startswith("torch") else xq, dtype=_np.float64).reshape(-1, k)
                    acc.sum_x += arr.sum(axis=0)
                    acc.n_samples += n
        else:
            if len(x_q_batches) != len(x_bf_batches):
                raise ValueError(f"Mismatched batch counts: {len(x_q_batches)} vs {len(x_bf_batches)}")
            for xq, xb in zip(x_q_batches, x_bf_batches):
                hq, dc, sx, n = gpu_cross_cov_f64(xq, xb, k)
                if n > 0:
                    acc.h_q += hq
                    acc.delta_c += dc
                    acc.sum_x += sx
                    acc.n_samples += n
        return acc.finalize()

    def run_blocks(
        self,
        num_blocks: int,
        init_states: Sequence[Any],
        forward_bf_fn: Callable[[int, Sequence[Any]], Sequence[Any]],
        quantize_and_forward_q_fn: Callable[[int, Sequence[Any], Sequence[Any]], Sequence[Any]],
    ) -> Tuple[Sequence[Any], Sequence[Any]]:
        """Stream paired (states_q, states_bf) across `num_blocks` transformer blocks."""
        states_bf = list(init_states)
        states_q = list(init_states)
        for idx in range(num_blocks):
            next_bf = list(forward_bf_fn(idx, states_bf))
            next_q = list(quantize_and_forward_q_fn(idx, states_q, states_bf))
            states_bf = next_bf
            states_q = next_q
        return states_q, states_bf
