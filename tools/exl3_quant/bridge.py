"""Zero-dependency ctypes bridge to the native Metal EXL3 quantizer library (libtf_exl3_quant)."""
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
        "Could not locate libtf_exl3_quant.dylib; build it with `zig build exl3-quant-lib` "
        "or set TF_EXL3_QUANT_LIB"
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
    if hasattr(lib, "tf_exl3_hessian_outer_f32"):
        lib.tf_exl3_hessian_outer_f32.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_float, ctypes.c_uint8,
        ]
        lib.tf_exl3_hessian_outer_f32.restype = ctypes.c_int32
    lib.tf_exl3_last_error.argtypes = [ctypes.c_void_p]
    lib.tf_exl3_last_error.restype = ctypes.c_char_p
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
        arr = obj.detach().to(device="cpu").contiguous().numpy()
    elif _np is not None:
        arr = _np.asarray(obj)
    else:
        raise TypeError(f"Unsupported EXL3 buffer type: {type(obj).__name__}")
    if raw_f16:
        return (_np.ascontiguousarray(arr) if arr.dtype == _np.uint16 else _np.ascontiguousarray(arr, dtype=_np.float16)).tobytes()
    return _np.ascontiguousarray(arr, dtype=dtype_np).tobytes()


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
        ctypes.cast(ctypes.c_char_p(t_bytes), ctypes.POINTER(ctypes.c_int16)), ctypes.c_uint64(t_len),
        ctypes.cast(ctypes.c_char_p(u_bytes), ctypes.POINTER(ctypes.c_uint16)),
        ctypes.cast(ctypes.c_char_p(v_bytes), ctypes.POINTER(ctypes.c_uint16)),
        ctypes.c_uint64(k_pad), ctypes.c_uint64(n_pad), ctypes.c_uint16(halves),
        ctypes.c_uint8(CODEBOOKS[cb]), ctypes.c_uint8(1 if transpose_nk else 0), out_ptr,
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

    def hessian_outer_f32(
        self, activations: Any, h_out: Any = None, alpha: float = 1.0, beta: float = 0.0, use_tf32: bool = True
    ) -> Any:
        """Compute H[K, K] = alpha * (X^T X) + beta * H via CUDA cuBLAS TF32/FP32 Tensor Cores."""
        if not self._ctx or not hasattr(self._lib, "tf_exl3_hessian_outer_f32"):
            raise RuntimeError("tf_exl3_hessian_outer_f32 requires a CUDA libtf_exl3_quant build")
        x_ptr, (m, k), _x_keep = _extract_array_2d(activations, "f", None)
        arr = _np.zeros((k, k), dtype=_np.float32) if h_out is None else _np.ascontiguousarray(h_out, dtype=_np.float32)
        rc = self._lib.tf_exl3_hessian_outer_f32(
            ctypes.c_void_p(self._ctx), x_ptr, ctypes.c_uint64(m), ctypes.c_uint64(k),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(alpha), ctypes.c_float(beta), ctypes.c_uint8(1 if use_tf32 else 0),
        )
        if rc != 0:
            raise RuntimeError(f"tf_exl3_hessian_outer_f32 failed (code {rc}): {self._last_error(self._ctx)}")
        return arr

    def quantize_layer(
        self,
        weight: Any,
        hessian: Any = None,
        bits: float = 4.0,
        codebook: str = "mul1",
        transpose_nk: bool = True,
        out_scales: bool = True,
        refit_svh: bool = True,
        damp: float = 0.01,
        seed: int = 0,
        tile_batch: int = 0,
        workspace_mib: int = 0,
        shape: Optional[Tuple[int, int]] = None,
        fast_sram: bool = False,
        return_weight_q: bool = False,
        refine_pass: bool = False,
        suh_alpha: float = 0.0,
        out_sens: Optional[Any] = None,
        svh_gamma: float = 0.0,
    ) -> QuantizedTensor:
        """Quantize a single linear weight matrix on Metal and return owned EXL3 buffers."""
        if not self._ctx:
            raise RuntimeError("Exl3MetalQuantizer context is closed")
        cb = codebook.lower()
        halves = bits_to_halves(bits, cb)
        w_ptr, w_shape, _w_keep = _extract_array_2d(weight, "f", shape)
        if transpose_nk:
            n_orig, k_orig = w_shape
        else:
            k_orig, n_orig = w_shape
        use_f32_h = False
        if hessian is not None and hasattr(self._lib, "tf_exl3_quantize_layer_f32"):
            if _np is not None and isinstance(hessian, _np.ndarray) and hessian.dtype == _np.float32:
                use_f32_h = True
            elif type(hessian).__module__.startswith("torch") and str(getattr(hessian, "dtype", "")).endswith("float32"):
                use_f32_h = True
        h_ptr: Any = ctypes.POINTER(ctypes.c_float)() if use_f32_h else ctypes.POINTER(ctypes.c_double)()
        _h_keep: Any = None
        if hessian is not None:
            h_ptr, h_shape, _h_keep = _extract_array_2d(hessian, "f" if use_f32_h else "d", (k_orig, k_orig))
            if h_shape != (k_orig, k_orig):
                raise ValueError(f"Hessian shape {h_shape} does not match ({k_orig}, {k_orig})")
        if not (0.0 <= float(suh_alpha) <= 0.5) or not (0.0 <= float(svh_gamma) <= 0.5):
            raise ValueError(f"suh_alpha ({suh_alpha}) and svh_gamma ({svh_gamma}) must be in [0.0, 0.5]")
        alpha_step = max(0, min(7, int(round(float(suh_alpha) / 0.05))))
        gamma_step = max(0, min(7, int(round(float(svh_gamma) / 0.05)))) if out_sens is not None else 0
        flags = (1 if fast_sram else 0) | (2 if refine_pass else 0) | (alpha_step << 2) | (gamma_step << 5)
        opts = TfExl3Options(
            halves=halves, codebook=CODEBOOKS[cb], transpose_nk=1 if transpose_nk else 0,
            out_scales=1 if out_scales else 0, refit_svh=1 if refit_svh else 0, reserved=flags,
            tile_batch=int(tile_batch), workspace_mib=int(workspace_mib), seed=int(seed), damp=float(damp),
        )
        res = TfExl3Result()
        weight_q_out: Any = None
        w_hat_ptr: Any = ctypes.POINTER(ctypes.c_float)()
        if return_weight_q and (use_f32_h or hasattr(self._lib, "tf_exl3_quantize_layer_ex")):
            out_shape = (n_orig, k_orig) if transpose_nk else (k_orig, n_orig)
            if _np is not None:
                weight_q_out = _np.empty(out_shape, dtype=_np.float32)
                w_hat_ptr = weight_q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                weight_q_out = array.array("f", [0.0]) * (k_orig * n_orig)
                addr, _ = weight_q_out.buffer_info()
                w_hat_ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))
        if out_sens is not None and gamma_step > 0:
            if not hasattr(self._lib, "tf_exl3_quantize_layer_sens"):
                raise RuntimeError(
                    "Loaded libtf_exl3_quant lacks tf_exl3_quantize_layer_sens; rebuild with `zig build exl3-quant-lib`"
                )
            s_arr = _np.ascontiguousarray(out_sens, dtype=_np.float32) if _np is not None else array.array("f", out_sens)
            if len(s_arr) != n_orig:
                raise ValueError(f"out_sens length {len(s_arr)} != n_orig {n_orig}")
            s_ptr = s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if _np is not None else ctypes.cast(s_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
            h64_p = ctypes.POINTER(ctypes.c_double)() if use_f32_h else h_ptr
            h32_p = h_ptr if use_f32_h else ctypes.POINTER(ctypes.c_float)()
            rc = self._lib.tf_exl3_quantize_layer_sens(
                ctypes.c_void_p(self._ctx), w_ptr, ctypes.c_uint64(k_orig), ctypes.c_uint64(n_orig),
                h64_p, h32_p, s_ptr, ctypes.byref(opts), ctypes.byref(res), w_hat_ptr,
            )
        else:
            base_args = (
                ctypes.c_void_p(self._ctx), w_ptr, ctypes.c_uint64(k_orig), ctypes.c_uint64(n_orig),
                h_ptr, ctypes.byref(opts), ctypes.byref(res),
            )
            if use_f32_h:
                rc = self._lib.tf_exl3_quantize_layer_f32(*base_args, w_hat_ptr)
            elif return_weight_q and hasattr(self._lib, "tf_exl3_quantize_layer_ex"):
                rc = self._lib.tf_exl3_quantize_layer_ex(*base_args, w_hat_ptr)
            else:
                rc = self._lib.tf_exl3_quantize_layer(*base_args)
        if rc != 0:
            raise RuntimeError(f"tf_exl3_quantize_layer failed (code {rc}): {self._last_error(self._ctx)}")
        try:
            k_pad = int(res.k_pad)
            n_pad = int(res.n_pad)
            trellis_nbytes = int(res.trellis_len) * 2
            suh_nbytes = k_pad * 2
            svh_nbytes = n_pad * 2
            trellis_bytes = ctypes.string_at(res.trellis, trellis_nbytes)
            suh_bytes = ctypes.string_at(res.suh, suh_nbytes)
            svh_bytes = ctypes.string_at(res.svh, svh_nbytes)
            res_halves = int(res.halves)
            res_cb = CODEBOOK_NAMES.get(int(res.codebook), cb)
            stats = QuantStats(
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
            self._lib.tf_exl3_free_result(ctypes.byref(res))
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
        qt = QuantizedTensor(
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
        if return_weight_q:
            qt.weight_q = weight_q_out if weight_q_out is not None else qt.dequantize(
                transpose_nk=transpose_nk, crop=True, lib_path=self.lib_path
            )
        return qt
