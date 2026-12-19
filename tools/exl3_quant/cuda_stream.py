"""CUDA async pinned-host-to-VRAM streaming, cuBLAS TF32/FP32 Hessian/QEP accumulation, and 32GB VRAM management."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class VramPolicy:
    """Residency policy chosen from free/total CUDA VRAM vs estimated model byte footprint."""

    device: str
    free_bytes: int
    total_bytes: int
    model_bytes: int
    resident: bool
    prefetch_layers: int


def estimate_module_bytes(module: Any) -> int:
    """Estimate total parameter + buffer bytes of a PyTorch module."""
    total = 0
    for p in module.parameters():
        total += int(p.numel()) * int(p.element_size())
    for b in module.buffers():
        total += int(b.numel()) * int(b.element_size())
    return total


def select_vram_policy(
    model_bytes: int,
    device: str = "cuda:0",
    safety_factor: float = 1.30,
    reserve_bytes: int = 3 * 1024 * 1024 * 1024,
) -> VramPolicy:
    """Keep model resident when VRAM permits (e.g. 128GB GB10); stream via pinned host RAM on 32GB cards."""
    import torch  # type: ignore

    dev = torch.device(device)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    usable = max(0, int(free_b) - int(reserve_bytes))
    resident = int(model_bytes * safety_factor) <= usable
    # Double-buffer 1 lookahead layer when streaming (2 layers resident max: current + next).
    prefetch = 0 if resident else 1
    return VramPolicy(
        device=str(dev),
        free_bytes=int(free_b),
        total_bytes=int(total_b),
        model_bytes=int(model_bytes),
        resident=resident,
        prefetch_layers=prefetch,
    )


class CudaHessianAccumulator:
    """Accumulates H = (X^T X) / N on CUDA using cuBLAS Tensor Core TF32/FP32 accumulation."""

    def __init__(self, k: int, device: str = "cuda:0", use_tf32: bool = True) -> None:
        import torch  # type: ignore

        if k <= 0:
            raise ValueError(f"Input feature width k must be positive, got {k}")
        self.k = int(k)
        self.device = torch.device(device)
        self.use_tf32 = bool(use_tf32)
        self.n_samples = 0
        self._sum_gpu = torch.zeros((self.k, self.k), dtype=torch.float32, device=self.device)

    def update(self, activations: Any) -> int:
        """Add one activation batch shaped [..., K] via cuBLAS matmul on GPU."""
        import torch  # type: ignore

        if isinstance(activations, torch.Tensor):
            x = activations.detach()
            if x.device != self.device:
                x = x.to(device=self.device, non_blocking=True)
            x2 = x.reshape(-1, self.k).to(dtype=torch.float32)
        else:
            arr = np.ascontiguousarray(activations, dtype=np.float32).reshape(-1, self.k)
            x2 = torch.from_numpy(arr).to(device=self.device, non_blocking=True)
        n = int(x2.shape[0])
        if n == 0:
            return 0
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = self.use_tf32
            self._sum_gpu.addmm_(x2.T, x2)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        self.n_samples += n
        return n

    def finalize(self) -> np.ndarray:
        """Return symmetric [K, K] FP64 Hessian ndarray and free GPU accumulator."""
        if self.n_samples <= 0:
            raise ValueError("Cannot finalize CudaHessianAccumulator with zero samples")
        inv = 1.0 / float(self.n_samples)
        h_cpu = self._sum_gpu.detach().to(device="cpu", dtype=self._sum_gpu.dtype).numpy().astype(np.float64)
        h_cpu *= inv
        return 0.5 * (h_cpu + h_cpu.T)

    def finalize_bytes(self) -> bytes:
        """Return little-endian raw FP64 bytes of the finalized [K, K] Hessian."""
        return np.ascontiguousarray(self.finalize(), dtype="<f8").tobytes()


class CudaQepAccumulator:
    """GPU cuBLAS TF32/FP32 streaming QEP accumulator for H_q, cross-covariance dC, and mean(X_q)."""

    def __init__(self, k: int, device: str = "cuda:0", use_tf32: bool = True) -> None:
        import torch  # type: ignore

        self.k = int(k)
        self.device = torch.device(device)
        self.use_tf32 = bool(use_tf32)
        self.n_samples = 0
        self._hq_gpu = torch.zeros((self.k, self.k), dtype=torch.float32, device=self.device)
        self._dc_gpu = torch.zeros((self.k, self.k), dtype=torch.float32, device=self.device)
        self._sum_gpu = torch.zeros((self.k,), dtype=torch.float64, device=self.device)

    def update(self, x_q: Any, x_bf: Optional[Any] = None) -> int:
        """Accumulate quantized activations and optional BF16 reference activations on GPU."""
        import torch  # type: ignore

        def _to_gpu_2d(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                t = obj.detach()
                if t.device != self.device:
                    t = t.to(device=self.device, non_blocking=True)
                return t.reshape(-1, self.k).to(dtype=torch.float32)
            return torch.from_numpy(np.ascontiguousarray(obj, dtype=np.float32).reshape(-1, self.k)).to(self.device)

        q2 = _to_gpu_2d(x_q)
        n = int(q2.shape[0])
        if n == 0:
            return 0
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = self.use_tf32
            self._hq_gpu.addmm_(q2.T, q2)
            self._sum_gpu.add_(q2.sum(dim=0, dtype=torch.float64))
            if x_bf is not None:
                b2 = _to_gpu_2d(x_bf)
                diff = b2 - q2
                self._dc_gpu.addmm_(diff.T, q2)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        self.n_samples += n
        return n

    def finalize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (H_q, delta_C, mean_x) as FP64 ndarrays normalized by n_samples."""
        inv = 1.0 / float(max(self.n_samples, 1))
        hq = self._hq_gpu.detach().cpu().numpy().astype(np.float64) * inv
        hq = 0.5 * (hq + hq.T)
        dc = self._dc_gpu.detach().cpu().numpy().astype(np.float64) * inv
        mx = self._sum_gpu.detach().cpu().numpy() * inv
        return hq, dc, mx


class PinnedLayerStreamer:
    """Streams decoder layers asynchronously between pinned host RAM (cudaMallocHost) and VRAM."""

    def __init__(self, layers: Sequence[Any], policy: VramPolicy) -> None:
        import torch  # type: ignore

        self.layers = layers
        self.policy = policy
        self.device = torch.device(policy.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self._ready: Dict[int, Any] = {}
        self._on_gpu: Dict[int, bool] = {}

    def _pin_module_cpu(self, mod: Any) -> None:
        for p in mod.parameters():
            if not p.is_cuda and not p.is_pinned():
                p.data = p.data.pin_memory()
        for b in mod.buffers():
            if not b.is_cuda and not b.is_pinned():
                b.data = b.data.pin_memory()

    def _move_module_async(self, mod: Any, target: Any) -> None:
        for p in mod.parameters():
            p.data = p.data.to(device=target, non_blocking=True)
        for b in mod.buffers():
            b.data = b.data.to(device=target, non_blocking=True)

    def prefetch(self, idx: int) -> None:
        """Asynchronously stage layer `idx` from pinned host RAM into VRAM on the copy stream."""
        import torch  # type: ignore

        if idx < 0 or idx >= len(self.layers) or self._on_gpu.get(idx, False):
            return
        layer = self.layers[idx]
        if not self.policy.resident:
            self._pin_module_cpu(layer)
        evt = torch.cuda.Event()
        with torch.cuda.stream(self.copy_stream):
            self._move_module_async(layer, self.device)
            evt.record(self.copy_stream)
        self._ready[idx] = evt
        self._on_gpu[idx] = True

    def acquire(self, idx: int) -> Any:
        """Ensure layer `idx` is ready on compute stream and asynchronously prefetch `idx + 1`."""
        import torch  # type: ignore

        if not self._on_gpu.get(idx, False):
            self.prefetch(idx)
        evt = self._ready.pop(idx, None)
        if evt is not None:
            torch.cuda.current_stream(self.device).wait_event(evt)
        if not self.policy.resident and self.policy.prefetch_layers > 0 and (idx + 1) < len(self.layers):
            self.prefetch(idx + 1)
        return self.layers[idx]

    def release(self, idx: int) -> None:
        """Evict layer `idx` back to CPU when streaming on 32GB VRAM; keep resident on 128GB GB10."""
        import torch  # type: ignore

        if self.policy.resident or not self._on_gpu.get(idx, False):
            return
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(self.device))
        layer = self.layers[idx]
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(done)
            self._move_module_async(layer, torch.device("cpu"))
        self.copy_stream.synchronize()
        self._on_gpu[idx] = False
        torch.cuda.empty_cache()


def calibrate_torch_cuda(
    model: Any,
    layers: Sequence[Any],
    prefix: str,
    seqs: Sequence[Sequence[int]],
    cache: Any,
    device: str = "cuda:0",
    overwrite: bool = False,
    target_layers: Optional[Sequence[str]] = None,
    use_tf32: bool = True,
) -> int:
    """Layer-streaming CUDA calibration using pinned host RAM, async prefetch stream, and cuBLAS X^T X."""
    import torch  # type: ignore

    dev = torch.device(device)
    model_bytes = estimate_module_bytes(model)
    policy = select_vram_policy(model_bytes, device=device)

    # Capture hidden states entering layer 0 without keeping the full model in VRAM.
    captured_in: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    class _CatchExit(Exception):
        pass

    def _catcher(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        c_args = tuple(a.detach().to("cpu", non_blocking=False) if isinstance(a, torch.Tensor) else a for a in args)
        c_kwargs = {k: (v.detach().to("cpu", non_blocking=False) if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        captured_in.append((c_args, c_kwargs))
        raise _CatchExit()

    handle0 = layers[0].register_forward_pre_hook(_catcher, with_kwargs=True)
    with torch.no_grad():
        for seq in seqs:
            inp = torch.tensor([seq], dtype=torch.long)
            try:
                model(inp, use_cache=False)
            except _CatchExit:
                pass
    handle0.remove()

    streamer = PinnedLayerStreamer(layers, policy)
    if policy.resident:
        for idx in range(len(layers)):
            streamer.prefetch(idx)
    elif len(layers) > 0:
        streamer.prefetch(0)

    computed = 0
    target_set = set(target_layers) if target_layers is not None else None
    for idx in range(len(layers)):
        layer = streamer.acquire(idx)
        layer_prefix = f"{prefix}.{idx}"
        accs: Dict[str, CudaHessianAccumulator] = {}
        hooks = []
        for sub_name, sub_mod in layer.named_modules():
            if not isinstance(sub_mod, torch.nn.Linear):
                continue
            full_name = f"{layer_prefix}.{sub_name}" if sub_name else layer_prefix
            if target_set is not None and full_name not in target_set and f"{full_name}.weight" not in target_set:
                continue
            if not overwrite and cache.has(full_name):
                continue
            acc = CudaHessianAccumulator(int(sub_mod.in_features), device=str(dev), use_tf32=use_tf32)
            accs[full_name] = acc

            def _make_hook(a: CudaHessianAccumulator) -> Callable[..., None]:
                def _hook(_m: Any, inp_t: Tuple[Any, ...], _out: Any) -> None:
                    if inp_t:
                        a.update(inp_t[0])

                return _hook

            hooks.append(sub_mod.register_forward_hook(_make_hook(acc)))

        next_in: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
        with torch.no_grad():
            for args, kwargs in captured_in:
                d_args = tuple(a.pin_memory().to(dev, non_blocking=True) if isinstance(a, torch.Tensor) else a for a in args)
                d_kwargs = {
                    k: (v.pin_memory().to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in kwargs.items()
                }
                out = layer(*d_args, **d_kwargs)
                hidden = out[0] if isinstance(out, tuple) else out
                h_cpu = hidden.detach().to("cpu")
                next_in.append(((h_cpu,) + args[1:], kwargs))

        for h in hooks:
            h.remove()
        for name, acc in accs.items():
            if acc.n_samples > 0:
                cache.save(name, acc.finalize_bytes(), acc.k, acc.n_samples)
                computed += 1
        accs.clear()
        streamer.release(idx)
        captured_in = next_in
    return computed
