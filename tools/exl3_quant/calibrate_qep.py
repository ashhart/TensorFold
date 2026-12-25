"""GPU-accelerated Gram accumulation (MLX / PyTorch CUDA & MPS) and sequential QEP calibration."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
                scale = float(x_f32.abs().max().item())
                if not (scale > 0.0) or not _np.isfinite(scale):
                    return _np.zeros((k, k), dtype=_np.float64), n_rows
                x_s = x_f32 * (1.0 / scale)
                gram = torch.mm(x_s.t(), x_s).to(device="cpu", dtype=torch.float64).numpy() * (scale * scale)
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
        s_mx = mx.max(mx.abs(x2))
        mx.eval(s_mx)
        scale = float(s_mx.item())
        if not (scale > 0.0) or not _np.isfinite(scale):
            return _np.zeros((k, k), dtype=_np.float64), n_rows
        x_s = x2 * (1.0 / scale)
        gram_mx = mx.matmul(mx.transpose(x_s), x_s)
        mx.eval(gram_mx)
        return _np.asarray(gram_mx, dtype=_np.float64) * (scale * scale), n_rows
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
            sq = float(q2.abs().max().item())
            diff = b2 - q2
            sd = float(diff.abs().max().item())
            if sq > 0.0 and _np.isfinite(sq):
                qs = q2 * (1.0 / sq)
                hq = torch.mm(qs.t(), qs).to(device="cpu", dtype=torch.float64).numpy() * (sq * sq)
                if sd > 0.0 and _np.isfinite(sd):
                    ds = diff * (1.0 / sd)
                    dc = torch.mm(ds.t(), qs).to(device="cpu", dtype=torch.float64).numpy() * (sd * sq)
                else:
                    dc = _np.zeros((k, k), dtype=_np.float64)
            else:
                hq = _np.zeros((k, k), dtype=_np.float64)
                dc = _np.zeros((k, k), dtype=_np.float64)
            sx = q2.sum(dim=0, dtype=torch.float64).to(device="cpu").numpy()
        return hq, dc, sx, n_rows
    if mod.startswith("mlx"):
        import mlx.core as mx  # type: ignore

        q2 = x_q.reshape((-1, k)).astype(mx.float32)
        b2 = x_bf.reshape((-1, k)).astype(mx.float32)
        n_rows = int(q2.shape[0])
        if n_rows == 0:
            return _np.zeros((k, k)), _np.zeros((k, k)), _np.zeros((k,)), 0
        diff = b2 - q2
        sq_m, sd_m, sx_m = mx.max(mx.abs(q2)), mx.max(mx.abs(diff)), mx.sum(q2, axis=0)
        mx.eval(sq_m, sd_m, sx_m)
        sq, sd = float(sq_m.item()), float(sd_m.item())
        if sq > 0.0 and _np.isfinite(sq):
            qs = q2 * (1.0 / sq)
            hq_m = mx.matmul(mx.transpose(qs), qs)
            if sd > 0.0 and _np.isfinite(sd):
                ds = diff * (1.0 / sd)
                dc_m = mx.matmul(mx.transpose(ds), qs)
                mx.eval(hq_m, dc_m)
                dc_np = _np.asarray(dc_m, dtype=_np.float64) * (sd * sq)
            else:
                mx.eval(hq_m)
                dc_np = _np.zeros((k, k), dtype=_np.float64)
            hq_np = _np.asarray(hq_m, dtype=_np.float64) * (sq * sq)
        else:
            hq_np = _np.zeros((k, k), dtype=_np.float64)
            dc_np = _np.zeros((k, k), dtype=_np.float64)
        return hq_np, dc_np, _np.asarray(sx_m, dtype=_np.float64), n_rows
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


def save_qep_cache_aux(
    cache: Any,
    prefix: str,
    h_q: Any,
    delta_c: Any,
    mean_x: Any,
    n_samples: int = 0,
    x_sample: Optional[Any] = None,
) -> None:
    """Persist sequential QEP (H_q, .dc.npy, .mx.npy, optional .x.npy) into HessianCache."""
    import os
    from pathlib import Path

    if _np is None or cache is None:
        return
    h_arr = _np.ascontiguousarray(h_q, dtype=_np.float64)
    k = int(h_arr.shape[0])
    cache.save(prefix, h_arr, k, n_samples=n_samples)
    root = Path(cache.root)
    clean = prefix[:-7] if prefix.endswith(".weight") else prefix
    safe = clean.replace("/", "_")
    for suffix, arr, dt in (
        (".dc.npy", delta_c, _np.float64),
        (".mx.npy", mean_x, _np.float32),
        (".x.npy", x_sample, _np.float32),
    ):
        if arr is None:
            continue
        dst = root / f"{safe}{suffix}"
        tmp = root / f"{safe}{suffix}.tmp.npy"
        _np.save(tmp, _np.ascontiguousarray(arr, dtype=dt))
        os.replace(tmp, dst)


def run_sequential_qep_torch(
    model_dir: Any,
    cache: Any,
    quantizer: Any,
    plan: Dict[str, float],
    sequences: Sequence[Sequence[int]],
    codebook: str = "mul1",
    qep_alpha: float = 0.5,
    qep_damp: float = 0.05,
    out_scales: bool = True,
    refit_svh: bool = True,
    damp: float = 0.01,
    seed: int = 0,
    fast_sram: bool = False,
    suh_alpha: float = 0.0,
    refine_pass: bool = False,
    per_group_g: bool = False,
    intra_tile_weights: bool = False,
    block_actorder: bool = False,
    block_finetune: bool = False,
    block_finetune_steps: int = 30,
    device: str = "auto",
) -> Dict[str, Any]:
    """Run layer-by-layer PyTorch sequential QEP calibration (+ optional block fine-tuning).

    Loads the checkpoint strictly from local files (never trust_remote_code), streams paired
    (X_q, X_bf) states across decoder blocks, saves exact (H_q, .dc.npy, .mx.npy) into `cache`,
    and returns optional block-finetuned parameter overrides (suh/svh/norms/biases).
    """
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM  # type: ignore

    if __package__ in (None, ""):
        from block_finetune import finetune_torch_block  # type: ignore
        from quant_helpers import compute_qep_target_weight  # type: ignore
    else:
        from .block_finetune import finetune_torch_block
        from .quant_helpers import compute_qep_target_weight

    dev = device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True,
    )
    model.eval()
    backbone = getattr(model, "model", None) or getattr(model, "backbone", None) or getattr(model, "transformer", None)
    blocks = getattr(backbone, "layers", None) or getattr(backbone, "h", None)
    if blocks is None:
        raise RuntimeError("Could not locate decoder block list on PyTorch model for sequential QEP")
    blocks_prefix = "model.layers" if hasattr(model, "model") else ("backbone.layers" if hasattr(model, "backbone") else "transformer.h")

    # Capture initial inputs to block 0 from BF16 embedding pass.
    captured_in: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    class _Catch(Exception):
        pass

    def _catch_hook(_mod: Any, args: Any, kwargs: Any) -> None:
        a_cpu = tuple(t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in args)
        kw_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        captured_in.append((a_cpu, kw_cpu))
        raise _Catch()

    handle = blocks[0].register_forward_pre_hook(_catch_hook, with_kwargs=True)
    with torch.no_grad():
        for seq in sequences:
            inp = torch.tensor([list(seq)], dtype=torch.long)
            try:
                model(input_ids=inp, use_cache=False)
            except _Catch:
                pass
    handle.remove()

    def _to_dev(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.to(device=dev)
        if isinstance(obj, tuple):
            return tuple(_to_dev(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _to_dev(v) for k, v in obj.items()}
        return obj

    def _replace_hidden(state: Tuple[Tuple[Any, ...], Dict[str, Any]], h_new: Any) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        args, kwargs = state
        if args:
            return (h_new,) + args[1:], kwargs
        kw = dict(kwargs)
        kw["hidden_states"] = h_new
        return args, kw

    states_bf = list(captured_in)
    states_q = list(captured_in)
    overrides: Dict[str, Any] = {"scales": {}, "params": {}, "block_reports": []}
    cal = SequentialQepCalibrator(qep_alpha=qep_alpha, qep_damp=qep_damp)

    for b_idx, block in enumerate(blocks):
        block.to(device=dev)
        linears = {
            name: mod for name, mod in block.named_modules()
            if isinstance(mod, torch.nn.Linear) and f"{blocks_prefix}.{b_idx}.{name}.weight" in plan
        }
        bf_in: Dict[str, List[Any]] = {n: [] for n in linears}
        q_in: Dict[str, List[Any]] = {n: [] for n in linears}
        bf_outs: List[Any] = []

        def _rec_into(store: Dict[str, List[Any]]) -> List[Any]:
            hs = []
            for lname, lmod in linears.items():
                def _mk(bucket: List[Any]) -> Callable[..., Any]:
                    def _hk(_m: Any, inp_t: Any) -> None:
                        if inp_t and isinstance(inp_t[0], torch.Tensor):
                            bucket.append(inp_t[0].detach().cpu())
                    return _hk
                hs.append(lmod.register_forward_pre_hook(_mk(store[lname])))
            return hs

        hs_bf = _rec_into(bf_in)
        next_bf: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
        with torch.no_grad():
            for st in states_bf:
                a_d, kw_d = _to_dev(st[0]), _to_dev(st[1])
                out = block(*a_d, **kw_d)
                h = (out[0] if isinstance(out, tuple) else out).detach().cpu()
                bf_outs.append(h)
                next_bf.append(_replace_hidden(st, h))
        for h in hs_bf:
            h.remove()

        hs_q = _rec_into(q_in)
        with torch.no_grad():
            for st in states_q:
                a_d, kw_d = _to_dev(st[0]), _to_dev(st[1])
                block(*a_d, **kw_d)
        for h in hs_q:
            h.remove()

        exl3_specs: Dict[str, Tuple[Any, Any, int, int]] = {}
        for lname, lmod in linears.items():
            full_name = f"{blocks_prefix}.{b_idx}.{lname}.weight"
            pfx = full_name[:-7]
            k_in = int(lmod.in_features)
            n_out = int(lmod.out_features)
            if not q_in[lname]:
                continue
            hq, dc, mx_vec = cal.collect_projection_stats(k_in, q_in[lname], bf_in[lname] if bf_in[lname] else None)
            n_toks = sum(int(t.numel() // k_in) for t in q_in[lname])
            save_qep_cache_aux(cache, pfx, hq, dc, mx_vec, n_samples=n_toks)
            w_np = lmod.weight.detach().cpu().float().numpy()
            w_tgt = compute_qep_target_weight(w_np, dc, hq, qep_alpha=qep_alpha, qep_damp=qep_damp) if qep_alpha > 0.0 else w_np
            qt = quantizer.quantize_layer(
                w_tgt, hessian=_np.ascontiguousarray(hq, dtype=_np.float32), bits=plan[full_name],
                codebook=codebook, transpose_nk=True, out_scales=out_scales, refit_svh=refit_svh,
                damp=damp, seed=seed, fast_sram=fast_sram, return_weight_q=True,
                suh_alpha=suh_alpha, refine_pass=refine_pass, per_group_g=per_group_g,
                intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
            )
            if qt.weight_q is not None:
                with torch.no_grad():
                    lmod.weight.copy_(torch.from_numpy(qt.weight_q).to(device=dev, dtype=lmod.weight.dtype))
                exl3_specs[lname] = (qt.suh, qt.svh, k_in, n_out)

        if block_finetune and exl3_specs and block_finetune_steps > 0:
            dev_inputs = [(_to_dev(st[0]), _to_dev(st[1])) for st in states_q]
            upd_scales, rep = finetune_torch_block(
                block, exl3_specs, dev_inputs, bf_outs, steps=int(block_finetune_steps),
            )
            overrides["block_reports"].append({
                "block": b_idx, "accepted": rep.accepted,
                "mse_before": rep.mse_before, "mse_after": rep.mse_after,
            })
            if rep.accepted:
                for lname, (suh_ft, svh_ft) in upd_scales.items():
                    overrides["scales"][f"{blocks_prefix}.{b_idx}.{lname}"] = (suh_ft, svh_ft)
                for pname, param in block.named_parameters():
                    full_p = f"{blocks_prefix}.{b_idx}.{pname}"
                    if ("norm" in pname.lower() or pname.endswith(".bias")) and full_p not in plan:
                        overrides["params"][full_p] = param.detach().cpu().float().numpy()

        next_q: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
        with torch.no_grad():
            for st in states_q:
                a_d, kw_d = _to_dev(st[0]), _to_dev(st[1])
                out = block(*a_d, **kw_d)
                h = (out[0] if isinstance(out, tuple) else out).detach().cpu()
                next_q.append(_replace_hidden(st, h))
        block.to(device="cpu")
        states_bf = next_bf
        states_q = next_q

    del model
    return overrides
