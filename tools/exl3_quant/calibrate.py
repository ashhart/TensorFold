"""Model-agnostic calibration forward-pass runner with pluggable PyTorch and MLX backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
import array
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import struct
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:
    _np = None

_HESSIAN_MAGIC = b"TFEXL3H1"
_HESSIAN_HEADER = struct.Struct("<8sIQ")


@dataclass
class CalibrationConfig:
    """Configuration for calibration forward passes and on-disk Hessian caching."""

    backend: str = "auto"
    calib_file: Optional[str] = None
    hessian_cache: Optional[str] = None
    num_samples: int = 32
    seq_len: int = 512
    seed: int = 42
    overwrite: bool = False
    device: str = "auto"


class HessianAccumulator:
    """Accumulates H = (X^T X) / N in FP64 across calibration batches for one linear input width."""

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError(f"Input feature width k must be positive, got {k}")
        self.k = int(k)
        self.n_samples = 0
        if _np is not None:
            self._sum_np: Any = _np.zeros((self.k, self.k), dtype=_np.float64)
            self._sum_py: Optional[array.array] = None
        else:
            self._sum_np = None
            self._sum_py = array.array("d", [0.0]) * (self.k * self.k)

    def update(self, activations: Any) -> None:
        """Add one activation batch shaped [..., K] to the FP64 outer-product sum."""
        if _np is not None:
            arr = _to_numpy_2d_f64(activations, self.k)
            if arr.shape[0] == 0:
                return
            self._sum_np += arr.T @ arr
            self.n_samples += int(arr.shape[0])
            return
        rows = _to_python_rows(activations, self.k)
        if not rows:
            return
        acc = self._sum_py
        assert acc is not None
        k = self.k
        for row in rows:
            for i in range(k):
                xi = row[i]
                base = i * k
                for j in range(i, k):
                    acc[base + j] += xi * row[j]
        self.n_samples += len(rows)

    def finalize(self) -> Any:
        """Return symmetric [K, K] FP64 Hessian matrix (ndarray if NumPy installed, else array('d'))."""
        if self.n_samples <= 0:
            raise ValueError("Cannot finalize HessianAccumulator with zero samples")
        inv = 1.0 / float(self.n_samples)
        if _np is not None:
            h = self._sum_np * inv
            return 0.5 * (h + h.T)
        acc = self._sum_py
        assert acc is not None
        k = self.k
        out = array.array("d", [0.0]) * (k * k)
        for i in range(k):
            base = i * k
            for j in range(i, k):
                val = acc[base + j] * inv
                out[base + j] = val
                out[j * k + i] = val
        return out

    def finalize_bytes(self) -> bytes:
        """Return little-endian raw FP64 bytes of the finalized [K, K] Hessian."""
        h = self.finalize()
        if _np is not None:
            return _np.ascontiguousarray(h, dtype="<f8").tobytes()
        return h.tobytes()


def _to_numpy_2d_f64(obj: Any, k: int) -> Any:
    """Convert torch/mlx/numpy/sequence activations shaped [..., K] into [N, K] FP64 ndarray."""
    mod = type(obj).__module__
    if mod.startswith("torch"):
        arr = obj.detach().to(device="cpu").float().numpy()
    elif mod.startswith("mlx"):
        import mlx.core as mx  # type: ignore

        casted = obj.astype(mx.float32)
        mx.eval(casted)
        arr = _np.asarray(casted)
    else:
        arr = _np.asarray(obj)
    if arr.ndim < 1 or arr.shape[-1] != k:
        raise ValueError(f"Expected activations with last dim {k}, got shape {arr.shape}")
    return _np.ascontiguousarray(arr.reshape(-1, k), dtype=_np.float64)


def _to_python_rows(obj: Any, k: int) -> List[List[float]]:
    """Flatten nested Python sequences shaped [..., K] into a list of K-element float rows."""
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes, bytearray)):
        raise TypeError(f"Unsupported activation batch type without NumPy: {type(obj).__name__}")
    if len(obj) == 0:
        return []
    first = obj[0]
    if not isinstance(first, Sequence):
        if len(obj) != k:
            raise ValueError(f"Expected row of length {k}, got {len(obj)}")
        return [[float(v) for v in obj]]
    out: List[List[float]] = []
    for item in obj:
        out.extend(_to_python_rows(item, k))
    return out


def _safe_cache_stem(layer_name: str) -> str:
    """Map a tensor prefix to a collision-free filesystem filename stem."""
    clean = layer_name[:-7] if layer_name.endswith(".weight") else layer_name
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in clean)
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]
    if len(safe) > 120:
        safe = safe[:120]
    return f"{safe}__{digest}"


class HessianCache:
    """Resumable on-disk store for per-projection FP64 Hessians."""

    def __init__(self, cache_dir: Union[str, Path]) -> None:
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _bin_path(self, layer_name: str) -> Path:
        return self.root / f"{_safe_cache_stem(layer_name)}.hessian.bin"

    def _legacy_paths(self, layer_name: str) -> List[Path]:
        clean = layer_name[:-7] if layer_name.endswith(".weight") else layer_name
        return [
            self._bin_path(layer_name),
            self.root / f"{clean}.hessian.bin",
            self.root / f"{clean}.npy",
            self.root / f"{clean.replace('/', '_')}.npy",
        ]

    def has(self, layer_name: str) -> bool:
        """Return True if a cached Hessian exists on disk for layer_name."""
        return any(p.is_file() for p in self._legacy_paths(layer_name))

    def save(self, layer_name: str, hessian: Any, k: int, n_samples: int = 0) -> Path:
        """Atomically persist a [K, K] FP64 Hessian to the cache directory."""
        if isinstance(hessian, (bytes, bytearray, memoryview)):
            raw = bytes(hessian)
        elif _np is not None and isinstance(hessian, _np.ndarray):
            raw = _np.ascontiguousarray(hessian, dtype="<f8").tobytes()
        elif isinstance(hessian, array.array):
            arr = hessian if hessian.typecode == "d" else array.array("d", hessian)
            raw = arr.tobytes()
        else:
            flat = array.array("d", (float(v) for row in hessian for v in row))
            raw = flat.tobytes()
        expected = int(k) * int(k) * 8
        if len(raw) != expected:
            raise ValueError(f"Hessian byte size {len(raw)} != expected {expected} for k={k}")
        dst = self._bin_path(layer_name)
        tmp = dst.with_suffix(".bin.tmp")
        header = _HESSIAN_HEADER.pack(_HESSIAN_MAGIC, int(k), int(n_samples))
        with open(tmp, "wb") as f:
            f.write(header)
            f.write(raw)
        os.replace(tmp, dst)
        return dst

    def load(self, layer_name: str) -> Optional[Tuple[Any, int, int]]:
        """Load cached Hessian as (matrix_or_bytes, k, n_samples), or None if absent."""
        for cand in self._legacy_paths(layer_name):
            if not cand.is_file():
                continue
            if cand.suffix == ".npy":
                if _np is not None:
                    arr = _np.ascontiguousarray(_np.load(cand), dtype=_np.float64)
                    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                        raise ValueError(f"Invalid cached .npy Hessian shape {arr.shape} in {cand}")
                    return arr, int(arr.shape[0]), 0
                import ast

                with open(cand, "rb") as f:
                    if f.read(6) != b"\x93NUMPY":
                        raise ValueError(f"Bad .npy magic in {cand}")
                    major, _ = struct.unpack("<BB", f.read(2))
                    hlen = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
                    hdr = ast.literal_eval(f.read(hlen).decode("latin1").strip())
                    shp = hdr["shape"]
                    if hdr["descr"] != "<f8" or len(shp) != 2 or shp[0] != shp[1]:
                        raise ValueError(f"Unsupported .npy Hessian {hdr} in {cand}")
                    return f.read(), int(shp[0]), 0
            data = cand.read_bytes()
            if len(data) < _HESSIAN_HEADER.size:
                raise ValueError(f"Corrupt Hessian cache file {cand}")
            magic, k, n_samples = _HESSIAN_HEADER.unpack_from(data, 0)
            if magic != _HESSIAN_MAGIC:
                raise ValueError(f"Bad Hessian cache magic in {cand}")
            payload = data[_HESSIAN_HEADER.size :]
            if len(payload) != k * k * 8:
                raise ValueError(f"Truncated Hessian payload in {cand}")
            if _np is not None:
                arr = _np.frombuffer(payload, dtype="<f8").reshape((k, k)).copy()
                return arr, int(k), int(n_samples)
            return payload, int(k), int(n_samples)
        return None


def _text_to_ids(text: str, vocab_size: int, tokenizer: Any = None) -> List[int]:
    """Encode a string into token IDs using tokenizer when available or deterministic UTF-8 fallback."""
    if tokenizer is not None:
        encoded = tokenizer.encode(text)
        if hasattr(encoded, "ids"):
            encoded = encoded.ids
        return [int(t) % vocab_size for t in encoded]
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return []
    # Pair consecutive bytes into deterministic token IDs within vocab_size for offline fallback.
    out: List[int] = []
    for i in range(0, len(raw), 2):
        val = raw[i] if i + 1 >= len(raw) else (raw[i] | (raw[i + 1] << 8))
        out.append((val + 17) % vocab_size)
    return out


def _chunk_token_stream(stream: Sequence[int], num_samples: int, seq_len: int) -> List[List[int]]:
    """Slice a flat token ID stream into fixed-length calibration sequences."""
    if not stream:
        return []
    chunks: List[List[int]] = []
    pos = 0
    total = len(stream)
    while len(chunks) < num_samples:
        seq: List[int] = []
        while len(seq) < seq_len:
            take = min(seq_len - len(seq), total - pos)
            seq.extend(stream[pos : pos + take])
            pos = (pos + take) % total
        chunks.append(seq)
        if pos == 0 and len(chunks) * seq_len >= total:
            break
    return chunks[:num_samples]


def load_calibration_tokens(
    calib_file: Optional[Union[str, Path]] = None,
    num_samples: int = 32,
    seq_len: int = 512,
    vocab_size: int = 32000,
    tokenizer: Any = None,
    seed: int = 42,
) -> List[List[int]]:
    """Load local .txt/.jsonl/.json/.bin calibration tokens or synthesize deterministic token IDs."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if calib_file is None:
        rng = random.Random(seed)
        top_k = min(vocab_size, 4096)
        samples: List[List[int]] = []
        for _ in range(num_samples):
            seq = [
                rng.randrange(0, top_k) if rng.random() < 0.7 else rng.randrange(0, vocab_size)
                for _ in range(seq_len)
            ]
            samples.append(seq)
        return samples
    path = Path(calib_file)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".bin", ".tok"):
        raw = path.read_bytes()
        count = len(raw) // 4
        ids = list(struct.unpack(f"<{count}I", raw[: count * 4]))
        ids = [i % vocab_size for i in ids]
        return _chunk_token_stream(ids, num_samples, seq_len)
    if suffix in (".jsonl", ".json"):
        text = path.read_text(encoding="utf-8")
        records: List[Any] = (
            [json.loads(line) for line in text.splitlines() if line.strip()]
            if suffix == ".jsonl"
            else json.loads(text)
        )
        if isinstance(records, dict):
            records = [records]
        direct_seqs: List[List[int]] = []
        flat_ids: List[int] = []
        for rec in records:
            if isinstance(rec, list) and rec and isinstance(rec[0], int):
                direct_seqs.append([int(t) % vocab_size for t in rec[:seq_len]])
            elif isinstance(rec, dict):
                if "input_ids" in rec or "tokens" in rec:
                    toks = rec.get("input_ids", rec.get("tokens", []))
                    direct_seqs.append([int(t) % vocab_size for t in toks[:seq_len]])
                elif "text" in rec:
                    flat_ids.extend(_text_to_ids(str(rec["text"]), vocab_size, tokenizer))
            elif isinstance(rec, str):
                flat_ids.extend(_text_to_ids(rec, vocab_size, tokenizer))
        if direct_seqs:
            return [s for s in direct_seqs if s][:num_samples]
        return _chunk_token_stream(flat_ids, num_samples, seq_len)
    text = path.read_text(encoding="utf-8")
    flat_ids = _text_to_ids(text, vocab_size, tokenizer)
    return _chunk_token_stream(flat_ids, num_samples, seq_len)


def _has_module(name: str) -> bool:
    """Return True if a Python package is importable without importing it."""
    return importlib.util.find_spec(name) is not None


def detect_backend(requested: str = "auto") -> str:
    """Resolve requested calibration backend ('auto', 'mlx', 'torch', or 'none')."""
    req = requested.lower()
    if req == "none":
        return "none"
    has_mlx = _has_module("mlx") and _has_module("mlx_lm")
    has_torch = _has_module("torch") and _has_module("transformers")
    if req == "auto":
        if has_mlx:
            return "mlx"
        if has_torch:
            return "torch"
        return "none"
    if req == "mlx":
        if not has_mlx:
            raise RuntimeError("MLX calibration backend requested but mlx/mlx_lm is not installed")
        return "mlx"
    if req == "torch":
        if not has_torch:
            raise RuntimeError("PyTorch calibration backend requested but torch/transformers is not installed")
        return "torch"
    raise ValueError(f"Unsupported backend {requested!r}; expected auto, mlx, torch, or none")


def _find_decoder_layers(model: Any) -> Tuple[str, Sequence[Any]]:
    """Locate the transformer decoder layer list across common Hugging Face model layouts."""
    candidates = (
        ("model.layers", ("model", "layers")),
        ("language_model.model.layers", ("language_model", "model", "layers")),
        ("transformer.h", ("transformer", "h")),
        ("transformer.blocks", ("transformer", "blocks")),
        ("gpt_neox.layers", ("gpt_neox", "layers")),
        ("layers", ("layers",)),
    )
    for prefix, attrs in candidates:
        cur = model
        ok = True
        for attr in attrs:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok and isinstance(cur, Sequence) and len(cur) > 0:
            return prefix, cur
    raise RuntimeError("Could not locate decoder layer list on model for streaming calibration")


class CalibrationBackend(ABC):
    """Pluggable interface for streaming layer-by-layer Hessian calibration."""

    name: str = "base"

    @abstractmethod
    def calibrate(
        self, model_dir: Path, config: CalibrationConfig, cache: HessianCache, target_layers: Optional[Sequence[str]] = None
    ) -> int:
        """Compute and cache per-projection Hessians; return count of layers newly computed."""


class NoOpCalibrationBackend(CalibrationBackend):
    """Data-free backend that performs no forward passes."""

    name = "none"

    def calibrate(
        self, model_dir: Path, config: CalibrationConfig, cache: HessianCache, target_layers: Optional[Sequence[str]] = None
    ) -> int:
        return 0


class TorchCalibrationBackend(CalibrationBackend):
    """Layer-streaming PyTorch calibration backend supporting MPS and CPU execution."""

    name = "torch"

    def calibrate(
        self, model_dir: Path, config: CalibrationConfig, cache: HessianCache, target_layers: Optional[Sequence[str]] = None
    ) -> int:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        device = config.device
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda:0"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else (torch.float16 if device == "mps" else torch.float32)
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        except Exception:
            tokenizer = None
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=dtype, local_files_only=True, low_cpu_mem_usage=True)
        model.eval()
        vocab_size = int(getattr(model.config, "vocab_size", 32000))
        seqs = load_calibration_tokens(config.calib_file, config.num_samples, config.seq_len, vocab_size, tokenizer, config.seed)
        prefix, layers = _find_decoder_layers(model)
        if device.startswith("cuda"):
            from .cuda_stream import calibrate_torch_cuda
            return calibrate_torch_cuda(model, layers, prefix, seqs, cache, device=device, overwrite=config.overwrite, target_layers=target_layers)
        # Capture hidden inputs entering decoder layer 0 via an early-exit hook.
        captured_in: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
        class _CatchExit(Exception):
            pass
        def _catcher(mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            captured_in.append((tuple(a.detach().cpu() if hasattr(a, "detach") else a for a in args), dict(kwargs)))
            raise _CatchExit()
        handle0 = layers[0].register_forward_pre_hook(_catcher, with_kwargs=True)
        with torch.no_grad():
            for seq in seqs:
                try:
                    model(torch.tensor([seq], dtype=torch.long), use_cache=False)
                except _CatchExit:
                    pass
        handle0.remove()
        computed = 0
        target_set = set(target_layers) if target_layers is not None else None
        for idx, layer in enumerate(layers):
            layer_prefix = f"{prefix}.{idx}"
            accs: Dict[str, HessianAccumulator] = {}
            hooks = []
            for sub_name, sub_mod in layer.named_modules():
                if not isinstance(sub_mod, torch.nn.Linear):
                    continue
                full_name = f"{layer_prefix}.{sub_name}" if sub_name else layer_prefix
                if target_set is not None and full_name not in target_set and f"{full_name}.weight" not in target_set:
                    continue
                if not config.overwrite and cache.has(full_name):
                    continue
                acc = HessianAccumulator(int(sub_mod.in_features))
                accs[full_name] = acc
                def _make_hook(a: HessianAccumulator) -> Callable[..., None]:
                    return lambda _m, inp_t, _out: a.update(inp_t[0]) if inp_t else None
                hooks.append(sub_mod.register_forward_hook(_make_hook(acc)))
            layer.to(device)
            next_in: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
            with torch.no_grad():
                for args, kwargs in captured_in:
                    d_args = tuple(a.to(device) if hasattr(a, "to") else a for a in args)
                    d_kwargs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in kwargs.items()}
                    out = layer(*d_args, **d_kwargs)
                    hidden = out[0] if isinstance(out, tuple) else out
                    next_in.append(((hidden.detach().cpu(),) + args[1:], kwargs))
            for h in hooks:
                h.remove()
            layer.to("cpu")
            for name, acc in accs.items():
                if acc.n_samples > 0:
                    cache.save(name, acc.finalize_bytes(), acc.k, acc.n_samples)
                    computed += 1
            captured_in = next_in
        return computed


class MlxCalibrationBackend(CalibrationBackend):
    """Layer-streaming MLX calibration backend accumulating FP64 Hessians on CPU."""

    name = "mlx"

    def calibrate(
        self, model_dir: Path, config: CalibrationConfig, cache: HessianCache, target_layers: Optional[Sequence[str]] = None
    ) -> int:
        import mlx.core as mx  # type: ignore
        import mlx.nn as nn  # type: ignore
        from mlx_lm import load as mlx_load  # type: ignore

        model, tokenizer = mlx_load(str(model_dir))
        vocab_size = int(getattr(getattr(model, "args", None), "vocab_size", 32000))
        seqs = load_calibration_tokens(
            config.calib_file, config.num_samples, config.seq_len, vocab_size, tokenizer, config.seed
        )
        prefix, layers = _find_decoder_layers(model)
        if device.startswith("cuda"):
            from .cuda_stream import calibrate_torch_cuda

            return calibrate_torch_cuda(
                model, layers, prefix, seqs, cache,
                device=device, overwrite=config.overwrite, target_layers=target_layers,
            )
        embed = getattr(getattr(model, "model", model), "embed_tokens", None)
        if embed is None:
            raise RuntimeError("MLX model does not expose embed_tokens for layer streaming")
        states = [embed(mx.array([seq], dtype=mx.int32)) for seq in seqs]
        for s in states:
            mx.eval(s)
        target_set = set(target_layers) if target_layers is not None else None
        computed = 0
        for idx, layer in enumerate(layers):
            layer_prefix = f"{prefix}.{idx}"
            accs: Dict[str, HessianAccumulator] = {}
            originals: List[Tuple[Any, Any]] = []
            for sub_name, sub_mod in layer.named_modules():
                if not isinstance(sub_mod, nn.Linear):
                    continue
                full_name = f"{layer_prefix}.{sub_name}" if sub_name else layer_prefix
                if target_set is not None and full_name not in target_set and f"{full_name}.weight" not in target_set:
                    continue
                if not config.overwrite and cache.has(full_name):
                    continue
                in_dim = int(sub_mod.weight.shape[1])
                acc = HessianAccumulator(in_dim)
                accs[full_name] = acc
                orig_call = sub_mod.__call__
                originals.append((sub_mod, orig_call))

                def _wrap(fn: Callable[..., Any], a: HessianAccumulator) -> Callable[..., Any]:
                    def _wrapped(x: Any, *args: Any, **kwargs: Any) -> Any:
                        a.update(x)
                        return fn(x, *args, **kwargs)

                    return _wrapped

                sub_mod.__call__ = _wrap(orig_call, acc)
            next_states: List[Any] = []
            for h in states:
                out = layer(h, mask="causal", cache=None)
                mx.eval(out)
                next_states.append(out)
            for mod, orig_call in originals:
                mod.__call__ = orig_call
            for name, acc in accs.items():
                if acc.n_samples > 0:
                    cache.save(name, acc.finalize_bytes(), acc.k, acc.n_samples)
                    computed += 1
            states = next_states
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        return computed


class CalibrationRunner:
    """High-level entry point selecting a backend and managing cached per-layer Hessians."""

    def __init__(self, config: CalibrationConfig) -> None:
        self.config = config
        self.backend_name = detect_backend(config.backend)
        self.backend: CalibrationBackend = self._make_backend(self.backend_name)

    @staticmethod
    def _make_backend(name: str) -> CalibrationBackend:
        if name == "mlx":
            return MlxCalibrationBackend()
        if name == "torch":
            return TorchCalibrationBackend()
        return NoOpCalibrationBackend()

    def run(
        self, model_dir: Union[str, Path], cache_dir: Optional[Union[str, Path]] = None,
        target_layers: Optional[Sequence[str]] = None,
    ) -> Optional[HessianCache]:
        """Run calibration forward passes if enabled and return the populated HessianCache."""
        resolved_cache = cache_dir or self.config.hessian_cache
        if self.backend_name == "none":
            return HessianCache(resolved_cache) if resolved_cache else None
        cache = HessianCache(resolved_cache or (Path(model_dir) / ".exl3_hessian_cache"))
        self.backend.calibrate(Path(model_dir), self.config, cache, target_layers=target_layers)
        return cache
