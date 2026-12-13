"""Versioned v3 C-ABI ctypes wrappers: continuous options, PreparedHessian, batched MoE, distortion probe."""
from __future__ import annotations

import array
import ctypes
from typing import Any, List, Optional, Sequence, Tuple

try:
    import numpy as _np
except ImportError:
    _np = None


class TfExl3OptionsV3(ctypes.Structure):
    """C-ABI v3 options struct matching zig/src/core/exl3_quant/c_api_v3.zig (64 bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("halves", ctypes.c_uint16),
        ("codebook", ctypes.c_uint8),
        ("transpose_nk", ctypes.c_uint8),
        ("out_scales", ctypes.c_uint8),
        ("refit_svh", ctypes.c_uint8),
        ("fast_sram", ctypes.c_uint8),
        ("refine_pass", ctypes.c_uint8),
        ("per_group_g", ctypes.c_uint8),
        ("intra_tile_weights", ctypes.c_uint8),
        ("block_actorder", ctypes.c_uint8),
        ("pad0", ctypes.c_uint8),
        ("tile_batch", ctypes.c_uint32),
        ("workspace_mib", ctypes.c_uint32),
        ("suh_alpha", ctypes.c_float),
        ("svh_gamma", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("damp", ctypes.c_double),
        ("reserved", ctypes.c_uint64 * 2),
    ]


assert ctypes.sizeof(TfExl3OptionsV3) == 64


def bind_v3_symbols(lib: ctypes.CDLL, result_cls: Any) -> None:
    """Bind optional v3 C-ABI symbols when exported by libtf_exl3_quant."""
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_o3_p = ctypes.POINTER(TfExl3OptionsV3)
    c_res_p = ctypes.POINTER(result_cls)
    if hasattr(lib, "tf_exl3_quantize_layer_v3"):
        lib.tf_exl3_quantize_layer_v3.argtypes = [
            ctypes.c_void_p, c_f32_p, ctypes.c_uint64, ctypes.c_uint64,
            c_f64_p, c_f32_p, c_f32_p, c_o3_p, c_res_p, c_f32_p,
        ]
        lib.tf_exl3_quantize_layer_v3.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_prepare_hessian"):
        lib.tf_exl3_prepare_hessian.argtypes = [
            ctypes.c_void_p, c_f64_p, c_f32_p, ctypes.c_uint64,
            c_f32_p, ctypes.c_uint64, c_o3_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tf_exl3_prepare_hessian.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_free_hessian"):
        lib.tf_exl3_free_hessian.argtypes = [ctypes.c_void_p]
        lib.tf_exl3_free_hessian.restype = None
    if hasattr(lib, "tf_exl3_quantize_prepared_v3"):
        lib.tf_exl3_quantize_prepared_v3.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, c_f32_p, ctypes.c_uint64,
            c_f32_p, c_o3_p, c_res_p, c_f32_p,
        ]
        lib.tf_exl3_quantize_prepared_v3.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_quantize_batch_v3"):
        lib.tf_exl3_quantize_batch_v3.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint64, ctypes.c_uint64, c_o3_p, c_res_p, ctypes.c_void_p,
        ]
        lib.tf_exl3_quantize_batch_v3.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_quantize_batch_prepared_v3"):
        lib.tf_exl3_quantize_batch_prepared_v3.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_uint64, c_o3_p, c_res_p, ctypes.c_void_p,
        ]
        lib.tf_exl3_quantize_batch_prepared_v3.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_probe_distortion"):
        lib.tf_exl3_probe_distortion.argtypes = [
            ctypes.c_void_p, c_f32_p, ctypes.c_uint64, ctypes.c_uint64,
            c_f64_p, c_f32_p, c_u16_p, ctypes.c_uint64, c_o3_p, c_f64_p, c_f64_p,
        ]
        lib.tf_exl3_probe_distortion.restype = ctypes.c_int32


def make_options_v3(
    halves: int,
    codebook_id: int,
    transpose_nk: bool = True,
    out_scales: bool = True,
    refit_svh: bool = True,
    fast_sram: bool = False,
    refine_pass: bool = False,
    per_group_g: bool = False,
    intra_tile_weights: bool = False,
    block_actorder: bool = False,
    tile_batch: int = 0,
    workspace_mib: int = 0,
    suh_alpha: float = 0.0,
    svh_gamma: float = 0.0,
    seed: int = 0,
    damp: float = 0.01,
) -> TfExl3OptionsV3:
    """Build a validated 64-byte TfExl3OptionsV3 C struct."""
    return TfExl3OptionsV3(
        struct_size=ctypes.sizeof(TfExl3OptionsV3),
        halves=int(halves),
        codebook=int(codebook_id),
        transpose_nk=1 if transpose_nk else 0,
        out_scales=1 if out_scales else 0,
        refit_svh=1 if refit_svh else 0,
        fast_sram=1 if fast_sram else 0,
        refine_pass=1 if refine_pass else 0,
        per_group_g=1 if per_group_g else 0,
        intra_tile_weights=1 if intra_tile_weights else 0,
        block_actorder=1 if block_actorder else 0,
        pad0=0,
        tile_batch=int(tile_batch),
        workspace_mib=int(workspace_mib),
        suh_alpha=float(suh_alpha),
        svh_gamma=float(svh_gamma),
        seed=int(seed),
        damp=float(damp),
    )


def alloc_w_hat(k_orig: int, n_orig: int, transpose_nk: bool) -> Tuple[Any, Any]:
    """Allocate a contiguous FP32 output buffer for dequantized w_hat and return (obj, c_ptr)."""
    if _np is not None:
        arr = _np.empty((n_orig, k_orig) if transpose_nk else (k_orig, n_orig), dtype=_np.float32)
        return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    arr_py = array.array("f", [0.0]) * (k_orig * n_orig)
    addr, _ = arr_py.buffer_info()
    return arr_py, ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))


def extract_sens_ptr(out_sens: Optional[Any], n_orig: int) -> Tuple[Any, Any]:
    """Convert optional 1D output-channel Fisher sensitivity vector into an FP32 C pointer."""
    if out_sens is None:
        return ctypes.POINTER(ctypes.c_float)(), None
    if _np is not None:
        arr = _np.ascontiguousarray(out_sens, dtype=_np.float32).reshape(-1)
        if len(arr) != n_orig:
            raise ValueError(f"out_sens length {len(arr)} != n_orig {n_orig}")
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr
    arr_py = array.array("f", (float(v) for v in out_sens))
    if len(arr_py) != n_orig:
        raise ValueError(f"out_sens length {len(arr_py)} != n_orig {n_orig}")
    addr, _ = arr_py.buffer_info()
    return ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), arr_py


class PreparedHessianHandle:
    """RAII handle wrapping a pre-rotated, pre-factored Hessian reusable across projections."""

    def __init__(self, quantizer: Any, handle: int, k_orig: int) -> None:
        self._q = quantizer
        self._handle: Optional[int] = handle
        self.k_orig = int(k_orig)

    @property
    def handle(self) -> int:
        if not self._handle:
            raise RuntimeError("PreparedHessianHandle is closed")
        return self._handle

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._handle = None
            self._q._lib.tf_exl3_free_hessian(ctypes.c_void_p(h))

    def __enter__(self) -> "PreparedHessianHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def is_f32_hessian(hessian: Any) -> bool:
    """Return True if hessian is already FP32 (NumPy or PyTorch) for direct GPU rotation."""
    if hessian is None:
        return False
    if _np is not None and isinstance(hessian, _np.ndarray) and hessian.dtype == _np.float32:
        return True
    if type(hessian).__module__.startswith("torch") and str(getattr(hessian, "dtype", "")).endswith("float32"):
        return True
    return False


def unpack_result_obj(
    lib: ctypes.CDLL,
    res: Any,
    fallback_cb: str,
    cb_names: dict,
    stats_cls: Any,
    tensor_cls: Any,
    free_res: bool = True,
) -> Any:
    """Copy owned buffers out of TfExl3Result and free C memory."""
    try:
        k_pad = int(res.k_pad)
        n_pad = int(res.n_pad)
        trellis_bytes = ctypes.string_at(res.trellis, int(res.trellis_len) * 2)
        suh_bytes = ctypes.string_at(res.suh, k_pad * 2)
        svh_bytes = ctypes.string_at(res.svh, n_pad * 2)
        res_halves = int(res.halves)
        res_cb = cb_names.get(int(res.codebook), fallback_cb)
        stats = stats_cls(
            k_orig=int(res.k_orig),
            n_orig=int(res.n_orig),
            k_pad=k_pad,
            n_pad=n_pad,
            rel_err=float(res.rel_err),
            proxy_err=float(res.proxy_err),
            snr_db=float(res.snr_db),
            damp_used=float(res.damp_used),
            data_free=bool(res.data_free),
        )
    finally:
        if free_res:
            lib.tf_exl3_free_result(ctypes.byref(res))
    if _np is not None:
        trellis_obj: Any = _np.frombuffer(trellis_bytes, dtype=_np.int16).reshape(
            (k_pad // 16, n_pad // 16, res_halves * 8)
        ).copy()
        suh_obj: Any = _np.frombuffer(suh_bytes, dtype=_np.float16).copy()
        svh_obj: Any = _np.frombuffer(svh_bytes, dtype=_np.float16).copy()
    else:
        trellis_obj = array.array("h")
        trellis_obj.frombytes(trellis_bytes)
        suh_obj = array.array("H")
        suh_obj.frombytes(suh_bytes)
        svh_obj = array.array("H")
        svh_obj.frombytes(svh_bytes)
    return tensor_cls(
        trellis=trellis_obj,
        suh=suh_obj,
        svh=svh_obj,
        k=k_pad,
        n=n_pad,
        codebook=res_cb,
        stats=stats,
        halves=res_halves,
        trellis_bytes=trellis_bytes,
        suh_bytes=suh_bytes,
        svh_bytes=svh_bytes,
    )


def prepare_hessian_v3(
    q: Any,
    hessian: Any,
    k_orig: int,
    ref_weight: Any,
    bits: float,
    codebook: str,
    transpose_nk: bool,
    out_scales: bool,
    damp: float,
    seed: int,
    suh_alpha: float,
    intra_tile_weights: bool,
    block_actorder: bool,
    workspace_mib: int,
    extract_2d: Any,
    bits_to_halves: Any,
    codebooks: dict,
) -> PreparedHessianHandle:
    """Create a PreparedHessianHandle via tf_exl3_prepare_hessian."""
    if not hasattr(q._lib, "tf_exl3_prepare_hessian"):
        raise RuntimeError("Loaded libtf_exl3_quant lacks tf_exl3_prepare_hessian; rebuild with `zig build exl3-quant-lib`")
    cb = codebook.lower()
    halves = bits_to_halves(bits, cb)
    use_f32 = is_f32_hessian(hessian)
    h64_p = ctypes.POINTER(ctypes.c_double)()
    h32_p = ctypes.POINTER(ctypes.c_float)()
    _h_keep = None
    if hessian is not None:
        hp, h_shape, _h_keep = extract_2d(hessian, "f" if use_f32 else "d", (k_orig, k_orig))
        if h_shape != (k_orig, k_orig):
            raise ValueError(f"Hessian shape {h_shape} != ({k_orig}, {k_orig})")
        if use_f32:
            h32_p = hp
        else:
            h64_p = hp
    ref_p = ctypes.POINTER(ctypes.c_float)()
    ref_n = 0
    _rw_keep = None
    if ref_weight is not None:
        ref_p, rw_shape, _rw_keep = extract_2d(ref_weight, "f", None)
        ref_n = rw_shape[0] if transpose_nk else rw_shape[1]
        rw_k = rw_shape[1] if transpose_nk else rw_shape[0]
        if rw_k != k_orig:
            raise ValueError(f"ref_weight K={rw_k} does not match k_orig={k_orig}")
    opts = make_options_v3(
        halves=halves, codebook_id=codebooks[cb], transpose_nk=transpose_nk, out_scales=out_scales,
        intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
        workspace_mib=workspace_mib, suh_alpha=suh_alpha, seed=seed, damp=damp,
    )
    out_h = ctypes.c_void_p()
    rc = q._lib.tf_exl3_prepare_hessian(
        ctypes.c_void_p(q._ctx), h64_p, h32_p, ctypes.c_uint64(k_orig),
        ref_p, ctypes.c_uint64(ref_n), ctypes.byref(opts), ctypes.byref(out_h),
    )
    if rc != 0 or not out_h.value:
        raise RuntimeError(f"tf_exl3_prepare_hessian failed (code {rc}): {q._last_error(q._ctx)}")
    return PreparedHessianHandle(q, int(out_h.value), k_orig)


def quantize_prepared_v3(
    q: Any,
    prep: PreparedHessianHandle,
    weight: Any,
    bits: float,
    codebook: str,
    transpose_nk: bool,
    out_scales: bool,
    refit_svh: bool,
    damp: float,
    seed: int,
    tile_batch: int,
    workspace_mib: int,
    shape: Optional[Tuple[int, int]],
    fast_sram: bool,
    return_weight_q: bool,
    refine_pass: bool,
    out_sens: Optional[Any],
    svh_gamma: float,
    per_group_g: bool,
    intra_tile_weights: bool,
    block_actorder: bool,
    extract_2d: Any,
    bits_to_halves: Any,
    codebooks: dict,
    cb_names: dict,
    result_cls: Any,
    stats_cls: Any,
    tensor_cls: Any,
) -> Any:
    """Quantize one matrix reusing a PreparedHessianHandle."""
    cb = codebook.lower()
    halves = bits_to_halves(bits, cb)
    w_ptr, w_shape, _w_keep = extract_2d(weight, "f", shape)
    n_orig, k_orig = (w_shape[0], w_shape[1]) if transpose_nk else (w_shape[1], w_shape[0])
    if k_orig != prep.k_orig:
        raise ValueError(f"Weight K={k_orig} does not match PreparedHessian k_orig={prep.k_orig}")
    s_ptr, _s_keep = extract_sens_ptr(out_sens, n_orig)
    opts = make_options_v3(
        halves=halves, codebook_id=codebooks[cb], transpose_nk=transpose_nk, out_scales=out_scales,
        refit_svh=refit_svh, fast_sram=fast_sram, refine_pass=refine_pass,
        per_group_g=per_group_g, intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
        tile_batch=tile_batch, workspace_mib=workspace_mib, svh_gamma=svh_gamma if out_sens is not None else 0.0,
        seed=seed, damp=damp,
    )
    res = result_cls()
    w_hat_out, w_hat_ptr = alloc_w_hat(k_orig, n_orig, transpose_nk) if return_weight_q else (None, ctypes.POINTER(ctypes.c_float)())
    rc = q._lib.tf_exl3_quantize_prepared_v3(
        ctypes.c_void_p(q._ctx), ctypes.c_void_p(prep.handle), w_ptr, ctypes.c_uint64(n_orig),
        s_ptr, ctypes.byref(opts), ctypes.byref(res), w_hat_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"tf_exl3_quantize_prepared_v3 failed (code {rc}): {q._last_error(q._ctx)}")
    qt = unpack_result_obj(q._lib, res, cb, cb_names, stats_cls, tensor_cls)
    if return_weight_q:
        qt.weight_q = w_hat_out
    return qt


def quantize_batch_v3(
    q: Any,
    weights: Sequence[Any],
    hessians: Optional[Sequence[Any]],
    prep: Optional[PreparedHessianHandle],
    bits: float,
    codebook: str,
    transpose_nk: bool,
    out_scales: bool,
    refit_svh: bool,
    damp: float,
    seed: int,
    workspace_mib: int,
    fast_sram: bool,
    return_weight_q: bool,
    refine_pass: bool,
    suh_alpha: float,
    per_group_g: bool,
    intra_tile_weights: bool,
    block_actorder: bool,
    extract_2d: Any,
    bits_to_halves: Any,
    codebooks: dict,
    cb_names: dict,
    result_cls: Any,
    stats_cls: Any,
    tensor_cls: Any,
) -> List[Any]:
    """Quantize a homogeneous batch of matrices concurrently with per-expert Hessians or one PreparedHessian."""
    count = len(weights)
    if count == 0:
        return []
    if hessians is not None and prep is not None:
        raise ValueError("Pass either hessians or prep, not both")
    if hessians is not None and len(hessians) != count:
        raise ValueError(f"hessians length {len(hessians)} != weights length {count}")
    cb = codebook.lower()
    halves = bits_to_halves(bits, cb)
    w_ptrs = (ctypes.c_void_p * count)()
    keeps: List[Any] = []
    k_orig = n_orig = 0
    for i, w in enumerate(weights):
        wp, shp, wk = extract_2d(w, "f", None)
        n_i, k_i = (shp[0], shp[1]) if transpose_nk else (shp[1], shp[0])
        if i == 0:
            k_orig, n_orig = k_i, n_i
        elif (k_i, n_i) != (k_orig, n_orig):
            raise ValueError(f"Batch shape mismatch at index {i}: {(k_i, n_i)} != {(k_orig, n_orig)}")
        w_ptrs[i] = ctypes.cast(wp, ctypes.c_void_p).value
        keeps.append(wk)
    h_ptrs: Any = ctypes.c_void_p(0)
    if hessians is not None:
        hp_arr = (ctypes.c_void_p * count)()
        for i, h in enumerate(hessians):
            hp, h_shp, hk = extract_2d(h, "f", (k_orig, k_orig))
            if h_shp != (k_orig, k_orig):
                raise ValueError(f"Hessian shape {h_shp} != ({k_orig}, {k_orig}) at index {i}")
            hp_arr[i] = ctypes.cast(hp, ctypes.c_void_p).value
            keeps.append(hk)
        h_ptrs = hp_arr
    wh_objs: List[Any] = []
    wh_ptrs: Any = ctypes.c_void_p(0)
    if return_weight_q:
        wp_arr = (ctypes.c_void_p * count)()
        for i in range(count):
            obj, ptr = alloc_w_hat(k_orig, n_orig, transpose_nk)
            wh_objs.append(obj)
            wp_arr[i] = ctypes.cast(ptr, ctypes.c_void_p).value
        wh_ptrs = wp_arr
    opts = make_options_v3(
        halves=halves, codebook_id=codebooks[cb], transpose_nk=transpose_nk, out_scales=out_scales,
        refit_svh=refit_svh, fast_sram=fast_sram, refine_pass=refine_pass,
        per_group_g=per_group_g, intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
        workspace_mib=workspace_mib, suh_alpha=suh_alpha, seed=seed, damp=damp,
    )
    res_arr = (result_cls * count)()
    if prep is not None:
        if k_orig != prep.k_orig:
            raise ValueError(f"Batch K={k_orig} != PreparedHessian k_orig={prep.k_orig}")
        rc = q._lib.tf_exl3_quantize_batch_prepared_v3(
            ctypes.c_void_p(q._ctx), ctypes.c_void_p(prep.handle), ctypes.c_uint64(count),
            w_ptrs, ctypes.c_uint64(n_orig), ctypes.byref(opts), res_arr, wh_ptrs,
        )
    else:
        rc = q._lib.tf_exl3_quantize_batch_v3(
            ctypes.c_void_p(q._ctx), ctypes.c_uint64(count), w_ptrs, h_ptrs,
            ctypes.c_uint64(k_orig), ctypes.c_uint64(n_orig), ctypes.byref(opts), res_arr, wh_ptrs,
        )
    if rc != 0:
        raise RuntimeError(f"tf_exl3_quantize_batch_v3 failed (code {rc}): {q._last_error(q._ctx)}")
    out: List[Any] = []
    for i in range(count):
        qt = unpack_result_obj(q._lib, res_arr[i], cb, cb_names, stats_cls, tensor_cls)
        if return_weight_q:
            qt.weight_q = wh_objs[i]
        out.append(qt)
    return out


def probe_distortion_v3(
    q: Any,
    weight: Any,
    hessian: Any,
    widths: Sequence[float],
    codebook: str,
    transpose_nk: bool,
    out_scales: bool,
    fast_sram: bool,
    suh_alpha: float,
    seed: int,
    shape: Optional[Tuple[int, int]],
    extract_2d: Any,
    bits_to_halves: Any,
    codebooks: dict,
) -> Tuple[dict, dict]:
    """Measure sampled-tile proxy_err and snr_db across candidate bit widths in milliseconds."""
    if not hasattr(q._lib, "tf_exl3_probe_distortion"):
        raise RuntimeError("Loaded libtf_exl3_quant lacks tf_exl3_probe_distortion; rebuild with `zig build exl3-quant-lib`")
    cb = codebook.lower()
    halves_list = [bits_to_halves(b, cb) for b in widths]
    w_ptr, w_shape, _w_keep = extract_2d(weight, "f", shape)
    n_orig, k_orig = (w_shape[0], w_shape[1]) if transpose_nk else (w_shape[1], w_shape[0])
    use_f32 = is_f32_hessian(hessian)
    h64_p = ctypes.POINTER(ctypes.c_double)()
    h32_p = ctypes.POINTER(ctypes.c_float)()
    _h_keep = None
    if hessian is not None:
        hp, h_shape, _h_keep = extract_2d(hessian, "f" if use_f32 else "d", (k_orig, k_orig))
        if h_shape != (k_orig, k_orig):
            raise ValueError(f"Hessian shape {h_shape} != ({k_orig}, {k_orig})")
        if use_f32:
            h32_p = hp
        else:
            h64_p = hp
    n_w = len(halves_list)
    h_arr = (ctypes.c_uint16 * n_w)(*halves_list)
    p_arr = (ctypes.c_double * n_w)()
    s_arr = (ctypes.c_double * n_w)()
    opts = make_options_v3(
        halves=halves_list[0], codebook_id=codebooks[cb], transpose_nk=transpose_nk,
        out_scales=out_scales, fast_sram=fast_sram, suh_alpha=suh_alpha, seed=seed,
    )
    rc = q._lib.tf_exl3_probe_distortion(
        ctypes.c_void_p(q._ctx), w_ptr, ctypes.c_uint64(k_orig), ctypes.c_uint64(n_orig),
        h64_p, h32_p, h_arr, ctypes.c_uint64(n_w), ctypes.byref(opts), p_arr, s_arr,
    )
    if rc != 0:
        raise RuntimeError(f"tf_exl3_probe_distortion failed (code {rc}): {q._last_error(q._ctx)}")
    proxies = {float(b): float(p_arr[i]) for i, b in enumerate(widths)}
    snrs = {float(b): float(s_arr[i]) for i, b in enumerate(widths)}
    return proxies, snrs


def quantize_layer_v2_fallback(
    q: Any, w_ptr: Any, k_orig: int, n_orig: int, h_ptr: Any, use_f32_h: bool,
    out_sens: Optional[Any], suh_alpha: float, svh_gamma: float, fast_sram: bool, refine_pass: bool,
    halves: int, cb_id: int, transpose_nk: bool, out_scales: bool, refit_svh: bool,
    tile_batch: int, workspace_mib: int, seed: int, damp: float, return_weight_q: bool,
    w_hat_ptr: Any, opts_cls: Any, res: Any,
) -> int:
    """Backward-compatible fallback for older libtf_exl3_quant builds lacking v3 C-ABI."""
    alpha_step = max(0, min(7, int(round(float(suh_alpha) / 0.05))))
    gamma_step = max(0, min(7, int(round(float(svh_gamma) / 0.05)))) if out_sens is not None else 0
    flags = (1 if fast_sram else 0) | (2 if refine_pass else 0) | (alpha_step << 2) | (gamma_step << 5)
    opts = opts_cls(
        halves=halves, codebook=cb_id, transpose_nk=1 if transpose_nk else 0,
        out_scales=1 if out_scales else 0, refit_svh=1 if refit_svh else 0, reserved=flags,
        tile_batch=int(tile_batch), workspace_mib=int(workspace_mib), seed=int(seed), damp=float(damp),
    )
    if out_sens is not None and gamma_step > 0:
        if not hasattr(q._lib, "tf_exl3_quantize_layer_sens"):
            raise RuntimeError("Loaded libtf_exl3_quant lacks tf_exl3_quantize_layer_sens")
        s_ptr, _s_keep = extract_sens_ptr(out_sens, n_orig)
        h64_p = ctypes.POINTER(ctypes.c_double)() if use_f32_h else h_ptr
        h32_p = h_ptr if use_f32_h else ctypes.POINTER(ctypes.c_float)()
        return int(q._lib.tf_exl3_quantize_layer_sens(
            ctypes.c_void_p(q._ctx), w_ptr, ctypes.c_uint64(k_orig), ctypes.c_uint64(n_orig),
            h64_p, h32_p, s_ptr, ctypes.byref(opts), ctypes.byref(res), w_hat_ptr,
        ))
    base = (ctypes.c_void_p(q._ctx), w_ptr, ctypes.c_uint64(k_orig), ctypes.c_uint64(n_orig), h_ptr, ctypes.byref(opts), ctypes.byref(res))
    if use_f32_h:
        return int(q._lib.tf_exl3_quantize_layer_f32(*base, w_hat_ptr))
    if return_weight_q and hasattr(q._lib, "tf_exl3_quantize_layer_ex"):
        return int(q._lib.tf_exl3_quantize_layer_ex(*base, w_hat_ptr))
    return int(q._lib.tf_exl3_quantize_layer(*base))


