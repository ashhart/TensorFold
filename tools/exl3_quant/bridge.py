"""Zero-dependency ctypes bridge to the native Metal/CUDA EXL3 quantizer library (libtf_exl3_quant)."""
from __future__ import annotations

import array
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import sys
from typing import Any, Dict, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:
    _np = None

if __package__ in (None, ""):
    from bridge_v3 import (  # type: ignore
        PreparedHessianHandle, TfExl3OptionsV3, alloc_w_hat, bind_v3_symbols, extract_sens_ptr,
        is_f32_hessian, make_options_v3, prepare_hessian_v3, probe_distortion_v3,
        quantize_batch_v3, quantize_layer_v2_fallback, quantize_prepared_v3, unpack_result_obj,
    )
else:
    from .bridge_v3 import (
        PreparedHessianHandle, TfExl3OptionsV3, alloc_w_hat, bind_v3_symbols, extract_sens_ptr,
        is_f32_hessian, make_options_v3, prepare_hessian_v3, probe_distortion_v3,
        quantize_batch_v3, quantize_layer_v2_fallback, quantize_prepared_v3, unpack_result_obj,
    )

CODEBOOKS: Dict[str, int] = {"inst3": 0, "mcg": 1, "mul1": 2}
CODEBOOK_NAMES: Dict[int, str] = {v: k for k, v in CODEBOOKS.items()}
CODEBOOK_MARKERS: Dict[str, Optional[Tuple[str, int]]] = {
    "inst3": None,
    "mcg": ("mcg", 0xCBAC1FED),
    "mul1": ("mul1", 0x83DCD12D),
}


class TfExl3Options(ctypes.Structure):
    """C-ABI options struct matching zig/src/core/exl3_quant/c_api.zig (32 bytes)."""

    _fields_ = [
        ("halves", ctypes.c_uint16),
        ("codebook", ctypes.c_uint8),
        ("transpose_nk", ctypes.c_uint8),
        ("out_scales", ctypes.c_uint8),
        ("refit_svh", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
        ("tile_batch", ctypes.c_uint32),
        ("workspace_mib", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("damp", ctypes.c_double),
    ]


class TfExl3Result(ctypes.Structure):
    """C-ABI result struct matching zig/src/core/exl3_quant/c_api.zig (104 bytes)."""

    _fields_ = [
        ("trellis", ctypes.POINTER(ctypes.c_int16)),
        ("suh", ctypes.POINTER(ctypes.c_uint16)),
        ("svh", ctypes.POINTER(ctypes.c_uint16)),
        ("trellis_len", ctypes.c_uint64),
        ("k_orig", ctypes.c_uint64),
        ("n_orig", ctypes.c_uint64),
        ("k_pad", ctypes.c_uint64),
        ("n_pad", ctypes.c_uint64),
        ("rel_err", ctypes.c_double),
        ("proxy_err", ctypes.c_double),
        ("snr_db", ctypes.c_double),
        ("damp_used", ctypes.c_double),
        ("halves", ctypes.c_uint16),
        ("codebook", ctypes.c_uint8),
        ("data_free", ctypes.c_uint8),
        ("reserved", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class QuantStats:
    """Quality and solver telemetry returned for one quantized linear projection."""

    k_orig: int
    n_orig: int
    k_pad: int
    n_pad: int
    rel_err: float
    proxy_err: float
    snr_db: float
    damp_used: float
    data_free: bool


@dataclass
class QuantizedTensor:
    """Owned EXL3 quantized layer outputs ready for safetensors emission or inspection."""

    trellis: Any
    suh: Any
    svh: Any
    k: int
    n: int
    codebook: str
    stats: QuantStats
    halves: int
    trellis_bytes: bytes
    suh_bytes: bytes
    svh_bytes: bytes
    weight_q: Any = None

    @property
    def bits(self) -> float:
        """Effective bit width represented by halves / 2."""
        return self.halves / 2.0

    @property
    def trellis_shape(self) -> Tuple[int, int, int]:
        """Exact safetensors shape [K/16, N/16, 8 * halves] for trellis I16 tensor."""
        return (self.k // 16, self.n // 16, self.halves * 8)

    def marker(self) -> Optional[Tuple[str, bytes]]:
        """Return (suffix, little_endian_i32_bytes) for codebook marker, or None for inst3."""
        info = CODEBOOK_MARKERS[self.codebook]
        if info is None:
            return None
        return info[0], struct.pack("<I", info[1])

    def dequantize(
        self,
        transpose_nk: bool = False,
        crop: bool = True,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Pure-CPU exact EXL3 dequantization into FP32 [K, N] (or [N, K] if transpose_nk)."""
        w_q = dequantize_exl3(
            self.trellis_bytes,
            self.suh_bytes,
            self.svh_bytes,
            k_pad=self.k,
            n_pad=self.n,
            bits=self.bits,
            codebook=self.codebook,
            transpose_nk=transpose_nk,
            lib_path=lib_path,
        )
        if crop and _np is not None:
            if transpose_nk:
                return _np.ascontiguousarray(w_q[: self.stats.n_orig, : self.stats.k_orig])
            return _np.ascontiguousarray(w_q[: self.stats.k_orig, : self.stats.n_orig])
        return w_q


def bits_to_halves(bits: float, codebook: str) -> int:
    """Convert EXL3 bit width to halves (2 * bits) and validate against codebook rules."""
    cb = codebook.lower()
    if cb not in CODEBOOKS:
        raise ValueError(f"Unsupported codebook {codebook!r}; expected one of {tuple(CODEBOOKS)}")
    halves = int(round(bits * 2.0))
    if abs(bits * 2.0 - halves) > 1e-6:
        raise ValueError(f"Bit width {bits} must be a whole or half-integer")
    if halves < 2 or halves > 16:
        raise ValueError(f"Bit width {bits} out of supported range [1.0, 8.0]")
    if (halves % 2 == 1) and (cb != "mul1" or halves > 7):
        raise ValueError(f"Half-bit width {bits} is only supported for mul1 (1.5, 2.5, 3.5)")
    return halves


def find_library(lib_path: Optional[Union[str, Path]] = None) -> Path:
    """Locate libtf_exl3_quant shared library via explicit path, env var, or repo build output."""
    if lib_path is not None:
        p = Path(lib_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"EXL3 quantizer library not found at {p}")
    env_override = os.environ.get("TF_EXL3_QUANT_LIB")
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p
        raise FileNotFoundError(f"TF_EXL3_QUANT_LIB points to missing file: {p}")
    lib_names = ("libtf_exl3_quant.dylib", "libtf_exl3_quant.so")
    if sys.platform != "darwin":
        lib_names = ("libtf_exl3_quant.so", "libtf_exl3_quant.dylib")
    roots = [Path(__file__).resolve().parents[2], Path.cwd()]
    for root in roots:
        for rel in ("zig-out/lib", "zig-out/bin", "."):
            for name in lib_names:
                cand = root / rel / name
                if cand.is_file():
                    return cand
    raise FileNotFoundError(
        "Could not locate libtf_exl3_quant (.dylib/.so); build it with `zig build exl3-quant-lib` "
        "(pass `-Dnvcc=...` on CUDA) or set TF_EXL3_QUANT_LIB"
    )


def _extract_array_2d(
    obj: Any,
    typecode: str,
    shape: Optional[Tuple[int, int]],
) -> Tuple[Any, Tuple[int, int], Any]:
    """Convert NumPy, PyTorch, MLX, array.array, bytes, or nested list into a contiguous C buffer."""
    ctype = ctypes.c_float if typecode == "f" else ctypes.c_double
    itemsize = 4 if typecode == "f" else 8
    # PyTorch tensor detection without importing torch.
    mod = type(obj).__module__
    if mod.startswith("torch"):
        import torch  # type: ignore

        target_dt = torch.float32 if typecode == "f" else torch.float64
        t = obj.detach().cpu().to(dtype=target_dt).contiguous()
        if t.ndim != 2:
            raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
        ptr = ctypes.cast(t.data_ptr(), ctypes.POINTER(ctype))
        return ptr, (int(t.shape[0]), int(t.shape[1])), t
    # MLX array detection without importing mlx.
    if mod.startswith("mlx"):
        import mlx.core as mx  # type: ignore

        casted = obj.astype(mx.float32)
        mx.eval(casted)
        if len(casted.shape) != 2:
            raise ValueError(f"Expected 2D MLX array, got shape {tuple(casted.shape)}")
        shp = (int(casted.shape[0]), int(casted.shape[1]))
        if _np is not None:
            dt = _np.float32 if typecode == "f" else _np.float64
            arr = _np.ascontiguousarray(_np.asarray(casted), dtype=dt)
            return arr.ctypes.data_as(ctypes.POINTER(ctype)), shp, arr
        raw = array.array(typecode, (float(v) for row in casted.tolist() for v in row))
        addr, _ = raw.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctype)), shp, raw
    # NumPy ndarray path.
    if _np is not None and isinstance(obj, _np.ndarray):
        if obj.ndim != 2:
            raise ValueError(f"Expected 2D ndarray, got shape {obj.shape}")
        dt = _np.float32 if typecode == "f" else _np.float64
        arr = _np.ascontiguousarray(obj, dtype=dt)
        return arr.ctypes.data_as(ctypes.POINTER(ctype)), (int(arr.shape[0]), int(arr.shape[1])), arr
    # Raw bytes / bytearray / memoryview with explicit shape (zero-copy for bytes and bytearray).
    if isinstance(obj, (bytes, bytearray, memoryview)):
        if shape is None or len(shape) != 2:
            raise ValueError("shape=(rows, cols) is required when passing raw buffer bytes")
        expected = int(shape[0]) * int(shape[1]) * itemsize
        if len(obj) != expected:
            raise ValueError(f"Buffer length {len(obj)} != expected {expected} bytes")
        if isinstance(obj, bytes):
            return ctypes.cast(ctypes.c_char_p(obj), ctypes.POINTER(ctype)), (int(shape[0]), int(shape[1])), obj
        if isinstance(obj, bytearray):
            buf = (ctypes.c_char * len(obj)).from_buffer(obj)
            return ctypes.cast(buf, ctypes.POINTER(ctype)), (int(shape[0]), int(shape[1])), (obj, buf)
        raw_bytes = bytes(obj)
        return ctypes.cast(ctypes.c_char_p(raw_bytes), ctypes.POINTER(ctype)), (int(shape[0]), int(shape[1])), raw_bytes
    # Python stdlib array.array with explicit shape.
    if isinstance(obj, array.array):
        if shape is None or len(shape) != 2:
            raise ValueError("shape=(rows, cols) is required when passing array.array")
        arr_py = obj if obj.typecode == typecode else array.array(typecode, obj)
        expected = int(shape[0]) * int(shape[1])
        if len(arr_py) != expected:
            raise ValueError(f"Array length {len(arr_py)} != expected {expected} elements")
        addr, _ = arr_py.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctype)), (int(shape[0]), int(shape[1])), arr_py
    # Nested Python sequences (list/tuple of rows).
    if isinstance(obj, Sequence):
        rows = len(obj)
        if rows == 0:
            raise ValueError("Empty sequence cannot be quantized")
        first = obj[0]
        if isinstance(first, Sequence):
            cols = len(first)
            flat = array.array(typecode)
            for row in obj:
                if len(row) != cols:
                    raise ValueError("Ragged 2D sequence passed to quantize_layer")
                flat.extend(float(v) for v in row)
            addr, _ = flat.buffer_info()
            return ctypes.cast(addr, ctypes.POINTER(ctype)), (rows, cols), flat
        if shape is None or len(shape) != 2:
            raise ValueError("shape=(rows, cols) is required for flat 1D sequences")
        flat = array.array(typecode, (float(v) for v in obj))
        if len(flat) != int(shape[0]) * int(shape[1]):
            raise ValueError(f"Sequence length {len(flat)} != {shape[0]} * {shape[1]}")
        addr, _ = flat.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctype)), (int(shape[0]), int(shape[1])), flat
    raise TypeError(f"Unsupported matrix input type: {type(obj).__name__}")


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind exact C-ABI argtypes and restypes on the loaded shared library."""
    lib.tf_exl3_ctx_create.argtypes = [ctypes.c_uint32]
    lib.tf_exl3_ctx_create.restype = ctypes.c_void_p
    lib.tf_exl3_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.tf_exl3_ctx_destroy.restype = None
    lib.tf_exl3_quantize_layer.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(TfExl3Options), ctypes.POINTER(TfExl3Result),
    ]
    lib.tf_exl3_quantize_layer.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_quantize_layer_ex"):
        lib.tf_exl3_quantize_layer_ex.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(TfExl3Options), ctypes.POINTER(TfExl3Result),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.tf_exl3_quantize_layer_ex.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_quantize_layer_f32"):
        lib.tf_exl3_quantize_layer_f32.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(TfExl3Options), ctypes.POINTER(TfExl3Result),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.tf_exl3_quantize_layer_f32.restype = ctypes.c_int32
    if hasattr(lib, "tf_exl3_quantize_layer_sens"):
        lib.tf_exl3_quantize_layer_sens.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(TfExl3Options), ctypes.POINTER(TfExl3Result), ctypes.POINTER(ctypes.c_float),
        ]
        lib.tf_exl3_quantize_layer_sens.restype = ctypes.c_int32
    lib.tf_exl3_free_result.argtypes = [ctypes.POINTER(TfExl3Result)]
    lib.tf_exl3_free_result.restype = None
    if hasattr(lib, "tf_exl3_dequantize_f32"):
        lib.tf_exl3_dequantize_f32.argtypes = [
            ctypes.POINTER(ctypes.c_int16), ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint16, ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_float),
        ]
        lib.tf_exl3_dequantize_f32.restype = ctypes.c_int32
    lib.tf_exl3_last_error.argtypes = [ctypes.c_void_p]
    lib.tf_exl3_last_error.restype = ctypes.c_char_p
    bind_v3_symbols(lib, TfExl3Result)
    return lib


_LIB_CACHE: Dict[Path, ctypes.CDLL] = {}


def _load_shared_lib(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    resolved = find_library(lib_path).resolve()
    lib = _LIB_CACHE.get(resolved)
    if lib is None:
        lib = _configure_library(ctypes.CDLL(str(resolved)))
        _LIB_CACHE[resolved] = lib
    return lib


def _to_raw_bytes(obj: Any, dtype_np: Any, raw_f16: bool = False) -> bytes:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return bytes(obj)
    if isinstance(obj, array.array):
        return obj.tobytes()
    mod = type(obj).__module__
    if mod.startswith("torch"):
        t = obj.detach().to(device="cpu").contiguous()
        arr = t.numpy()
        if raw_f16:
            if arr.dtype == _np.uint16:
                return arr.tobytes()
            return _np.ascontiguousarray(arr, dtype=_np.float16).tobytes()
        return _np.ascontiguousarray(arr, dtype=dtype_np).tobytes()
    if _np is not None:
        arr = _np.asarray(obj)
        if raw_f16:
            if arr.dtype == _np.uint16:
                return _np.ascontiguousarray(arr).tobytes()
            return _np.ascontiguousarray(arr, dtype=_np.float16).tobytes()
        return _np.ascontiguousarray(arr, dtype=dtype_np).tobytes()
    raise TypeError(f"Unsupported EXL3 buffer type: {type(obj).__name__}")


def dequantize_exl3(
    trellis: Any,
    suh: Any,
    svh: Any,
    k_pad: int,
    n_pad: int,
    bits: float,
    codebook: str = "mul1",
    transpose_nk: bool = False,
    lib_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Pure-CPU EXL3 dequantization via libtf_exl3_quant (does not initialize Metal)."""
    cb = codebook.lower()
    halves = bits_to_halves(bits, cb)
    lib = _load_shared_lib(lib_path)
    if not hasattr(lib, "tf_exl3_dequantize_f32"):
        raise RuntimeError("Loaded libtf_exl3_quant lacks tf_exl3_dequantize_f32; rebuild with `zig build exl3-quant-lib`")
    t_bytes = _to_raw_bytes(trellis, _np.int16 if _np is not None else None)
    u_bytes = _to_raw_bytes(suh, _np.float16 if _np is not None else None, raw_f16=True)
    v_bytes = _to_raw_bytes(svh, _np.float16 if _np is not None else None, raw_f16=True)
    t_len = len(t_bytes) // 2
    elems = int(k_pad) * int(n_pad)
    if _np is not None:
        out_arr: Any = _np.empty((n_pad, k_pad) if transpose_nk else (k_pad, n_pad), dtype=_np.float32)
        out_ptr = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        out_arr = array.array("f", [0.0]) * elems
        addr, _ = out_arr.buffer_info()
        out_ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))
    rc = lib.tf_exl3_dequantize_f32(
        ctypes.cast(ctypes.c_char_p(t_bytes), ctypes.POINTER(ctypes.c_int16)),
        ctypes.c_uint64(t_len),
        ctypes.cast(ctypes.c_char_p(u_bytes), ctypes.POINTER(ctypes.c_uint16)),
        ctypes.cast(ctypes.c_char_p(v_bytes), ctypes.POINTER(ctypes.c_uint16)),
        ctypes.c_uint64(k_pad),
        ctypes.c_uint64(n_pad),
        ctypes.c_uint16(halves),
        ctypes.c_uint8(CODEBOOKS[cb]),
        ctypes.c_uint8(1 if transpose_nk else 0),
        out_ptr,
    )
    if rc != 0:
        raw = lib.tf_exl3_last_error(ctypes.c_void_p(0))
        msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
        raise RuntimeError(f"tf_exl3_dequantize_f32 failed (code {rc}): {msg}")
    return out_arr


class Exl3MetalQuantizer:
    """Context manager owning a Metal EXL3 quantization context via ctypes."""

    def __init__(
        self,
        lib_path: Optional[Union[str, Path]] = None,
        workspace_mib: int = 512,
    ) -> None:
        self.lib_path = find_library(lib_path)
        self.workspace_mib = int(workspace_mib)
        self._lib = _configure_library(ctypes.CDLL(str(self.lib_path)))
        self._ctx: Optional[int] = self._lib.tf_exl3_ctx_create(ctypes.c_uint32(self.workspace_mib))
        if not self._ctx:
            raise RuntimeError(f"tf_exl3_ctx_create failed: {self._last_error(None)}")

    def _last_error(self, ctx: Optional[int]) -> str:
        raw = self._lib.tf_exl3_last_error(ctypes.c_void_p(ctx or 0))
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"

    def close(self) -> None:
        """Destroy the underlying Metal context (safe to call multiple times)."""
        ctx = getattr(self, "_ctx", None)
        if ctx:
            self._ctx = None
            self._lib.tf_exl3_ctx_destroy(ctypes.c_void_p(ctx))

    def __enter__(self) -> "Exl3MetalQuantizer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def quantize_layer(
        self, weight: Any, hessian: Any = None, bits: float = 4.0, codebook: str = "mul1",
        transpose_nk: bool = True, out_scales: bool = True, refit_svh: bool = True, damp: float = 0.01,
        seed: int = 0, tile_batch: int = 0, workspace_mib: int = 0, shape: Optional[Tuple[int, int]] = None,
        fast_sram: bool = False, return_weight_q: bool = False, refine_pass: bool = False,
        suh_alpha: float = 0.0, out_sens: Optional[Any] = None, svh_gamma: float = 0.0,
        per_group_g: bool = False, intra_tile_weights: bool = False, block_actorder: bool = False,
    ) -> QuantizedTensor:
        """Quantize a single linear weight matrix on Metal/CUDA and return owned EXL3 buffers."""
        if not self._ctx:
            raise RuntimeError("Exl3MetalQuantizer context is closed")
        cb = codebook.lower()
        halves = bits_to_halves(bits, cb)
        w_ptr, w_shape, _w_keep = _extract_array_2d(weight, "f", shape)
        n_orig, k_orig = (w_shape[0], w_shape[1]) if transpose_nk else (w_shape[1], w_shape[0])
        if not (0.0 <= float(suh_alpha) <= 0.5) or not (0.0 <= float(svh_gamma) <= 0.5):
            raise ValueError(f"suh_alpha ({suh_alpha}) and svh_gamma ({svh_gamma}) must be in [0.0, 0.5]")
        has_v3 = hasattr(self._lib, "tf_exl3_quantize_layer_v3")
        use_f32_h = is_f32_hessian(hessian) and (has_v3 or hasattr(self._lib, "tf_exl3_quantize_layer_f32"))
        h_ptr: Any = ctypes.POINTER(ctypes.c_float)() if use_f32_h else ctypes.POINTER(ctypes.c_double)()
        _h_keep: Any = None
        if hessian is not None:
            h_ptr, h_shape, _h_keep = _extract_array_2d(hessian, "f" if use_f32_h else "d", (k_orig, k_orig))
            if h_shape != (k_orig, k_orig):
                raise ValueError(f"Hessian shape {h_shape} does not match ({k_orig}, {k_orig})")
        res = TfExl3Result()
        weight_q_out, w_hat_ptr = (
            alloc_w_hat(k_orig, n_orig, transpose_nk)
            if return_weight_q and (has_v3 or use_f32_h or hasattr(self._lib, "tf_exl3_quantize_layer_ex"))
            else (None, ctypes.POINTER(ctypes.c_float)())
        )
        if has_v3:
            s_ptr, _s_keep = extract_sens_ptr(out_sens, n_orig)
            h64_p = ctypes.POINTER(ctypes.c_double)() if use_f32_h else h_ptr
            h32_p = h_ptr if use_f32_h else ctypes.POINTER(ctypes.c_float)()
            opts_v3 = make_options_v3(
                halves=halves, codebook_id=CODEBOOKS[cb], transpose_nk=transpose_nk, out_scales=out_scales,
                refit_svh=refit_svh, fast_sram=fast_sram, refine_pass=refine_pass,
                per_group_g=per_group_g, intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
                tile_batch=tile_batch, workspace_mib=workspace_mib, suh_alpha=suh_alpha,
                svh_gamma=svh_gamma if out_sens is not None else 0.0, seed=seed, damp=damp,
            )
            rc = self._lib.tf_exl3_quantize_layer_v3(
                ctypes.c_void_p(self._ctx), w_ptr, ctypes.c_uint64(k_orig), ctypes.c_uint64(n_orig),
                h64_p, h32_p, s_ptr, ctypes.byref(opts_v3), ctypes.byref(res), w_hat_ptr,
            )
        else:
            if per_group_g or intra_tile_weights or block_actorder:
                raise RuntimeError("Loaded libtf_exl3_quant lacks v3 C-ABI; rebuild with `zig build exl3-quant-lib`")
            rc = quantize_layer_v2_fallback(
                self, w_ptr, k_orig, n_orig, h_ptr, use_f32_h, out_sens, suh_alpha, svh_gamma, fast_sram,
                refine_pass, halves, CODEBOOKS[cb], transpose_nk, out_scales, refit_svh, tile_batch,
                workspace_mib, seed, damp, return_weight_q, w_hat_ptr, TfExl3Options, res,
            )
        if rc != 0:
            raise RuntimeError(f"tf_exl3_quantize_layer failed (code {rc}): {self._last_error(self._ctx)}")
        qt = unpack_result_obj(self._lib, res, cb, CODEBOOK_NAMES, QuantStats, QuantizedTensor)
        if return_weight_q:
            qt.weight_q = weight_q_out if weight_q_out is not None else qt.dequantize(
                transpose_nk=transpose_nk, crop=True, lib_path=self.lib_path
            )
        return qt

    def prepare_hessian(
        self, hessian: Any, k_orig: int, ref_weight: Any = None, bits: float = 4.0, codebook: str = "mul1",
        transpose_nk: bool = True, out_scales: bool = True, damp: float = 0.01, seed: int = 0,
        suh_alpha: float = 0.0, intra_tile_weights: bool = False, block_actorder: bool = False, workspace_mib: int = 0,
    ) -> PreparedHessianHandle:
        """Pre-rotate and factor a Hessian once for reuse across projections sharing the same input space."""
        if not self._ctx:
            raise RuntimeError("Exl3MetalQuantizer context is closed")
        return prepare_hessian_v3(
            self, hessian, k_orig, ref_weight, bits, codebook, transpose_nk, out_scales, damp, seed,
            suh_alpha, intra_tile_weights, block_actorder, workspace_mib, _extract_array_2d, bits_to_halves, CODEBOOKS,
        )

    def quantize_prepared(
        self, prep: PreparedHessianHandle, weight: Any, bits: float = 4.0, codebook: str = "mul1",
        transpose_nk: bool = True, out_scales: bool = True, refit_svh: bool = True, damp: float = 0.01,
        seed: int = 0, tile_batch: int = 0, workspace_mib: int = 0, shape: Optional[Tuple[int, int]] = None,
        fast_sram: bool = False, return_weight_q: bool = False, refine_pass: bool = False,
        out_sens: Optional[Any] = None, svh_gamma: float = 0.0, per_group_g: bool = False,
        intra_tile_weights: bool = False, block_actorder: bool = False,
    ) -> QuantizedTensor:
        """Quantize one linear weight matrix reusing a PreparedHessianHandle."""
        if not self._ctx:
            raise RuntimeError("Exl3MetalQuantizer context is closed")
        return quantize_prepared_v3(
            self, prep, weight, bits, codebook, transpose_nk, out_scales, refit_svh, damp, seed, tile_batch,
            workspace_mib, shape, fast_sram, return_weight_q, refine_pass, out_sens, svh_gamma, per_group_g,
            intra_tile_weights, block_actorder, _extract_array_2d, bits_to_halves, CODEBOOKS, CODEBOOK_NAMES,
            TfExl3Result, QuantStats, QuantizedTensor,
        )

    def quantize_batch(
        self, weights: Sequence[Any], hessians: Optional[Sequence[Any]] = None, bits: float = 4.0,
        codebook: str = "mul1", transpose_nk: bool = True, out_scales: bool = True, refit_svh: bool = True,
        damp: float = 0.01, seed: int = 0, workspace_mib: int = 0, fast_sram: bool = False,
        return_weight_q: bool = False, refine_pass: bool = False, suh_alpha: float = 0.0,
        per_group_g: bool = False, intra_tile_weights: bool = False, block_actorder: bool = False,
    ) -> list[QuantizedTensor]:
        """Quantize a homogeneous batch of matrices concurrently with optional per-expert Hessians."""
        if not self._ctx:
            raise RuntimeError("Exl3MetalQuantizer context is closed")
        return quantize_batch_v3(
            self, weights, hessians, None, bits, codebook, transpose_nk, out_scales, refit_svh, damp, seed,
            workspace_mib, fast_sram, return_weight_q, refine_pass, suh_alpha, per_group_g, intra_tile_weights,
            block_actorder, _extract_array_2d, bits_to_halves, CODEBOOKS, CODEBOOK_NAMES, TfExl3Result, QuantStats, QuantizedTensor,
        )

    def quantize_batch_prepared(
        self, prep: PreparedHessianHandle, weights: Sequence[Any], bits: float = 4.0, codebook: str = "mul1",
        transpose_nk: bool = True, out_scales: bool = True, refit_svh: bool = True, damp: float = 0.01,
        seed: int = 0, workspace_mib: int = 0, fast_sram: bool = False, return_weight_q: bool = False,
        refine_pass: bool = False, per_group_g: bool = False, intra_tile_weights: bool = False,
        block_actorder: bool = False,
    ) -> list[QuantizedTensor]:
        """Quantize a homogeneous batch of matrices concurrently sharing one PreparedHessianHandle."""
        if not self._ctx:
            raise RuntimeError("Exl3MetalQuantizer context is closed")
        return quantize_batch_v3(
            self, weights, None, prep, bits, codebook, transpose_nk, out_scales, refit_svh, damp, seed,
            workspace_mib, fast_sram, return_weight_q, refine_pass, 0.0, per_group_g, intra_tile_weights,
            block_actorder, _extract_array_2d, bits_to_halves, CODEBOOKS, CODEBOOK_NAMES, TfExl3Result, QuantStats, QuantizedTensor,
        )

    def probe_distortion(
        self, weight: Any, hessian: Any = None, widths: Sequence[float] = (2.0, 3.0, 3.5, 4.0, 5.0),
        codebook: str = "mul1", transpose_nk: bool = True, out_scales: bool = True, fast_sram: bool = True,
        suh_alpha: float = 0.0, seed: int = 0, shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Dict[float, float], Dict[float, float]]:
        """Measure sampled-tile (proxy_err, snr_db) maps across candidate bit widths in milliseconds."""
        if not self._ctx:
            raise RuntimeError("Exl3MetalQuantizer context is closed")
        return probe_distortion_v3(
            self, weight, hessian, widths, codebook, transpose_nk, out_scales, fast_sram, suh_alpha, seed,
            shape, _extract_array_2d, bits_to_halves, CODEBOOKS,
        )


Exl3Quantizer = Exl3MetalQuantizer
