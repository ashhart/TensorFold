"""Model-agnostic CLI and sharded safetensors converter for native Metal EXL3 quantization."""
from __future__ import annotations

import argparse
import array
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:
    _np = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bridge import CODEBOOK_MARKERS, Exl3MetalQuantizer, QuantStats, QuantizedTensor  # type: ignore
    from budget import (  # type: ignore
        BitBudgetPlanner, LayerSpec, effective_bpw, format_plan_summary,
        is_quantizable_tensor, is_stacked_expert_tensor, parse_rule_spec, unpack_stacked_expert_specs,
    )
    from calibrate import CalibrationConfig, CalibrationRunner, HessianCache  # type: ignore
else:
    from .bridge import CODEBOOK_MARKERS, Exl3MetalQuantizer, QuantStats, QuantizedTensor
    from .budget import (
        BitBudgetPlanner, LayerSpec, effective_bpw, format_plan_summary,
        is_quantizable_tensor, is_stacked_expert_tensor, parse_rule_spec, unpack_stacked_expert_specs,
    )
    from .calibrate import CalibrationConfig, CalibrationRunner, HessianCache

_AUXILIARY_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
    "vocab.json", "merges.txt", "tokenizer.model", "added_tokens.json", "chat_template.jinja", "tiktoken.model",
)
_DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8,
}


@dataclass(frozen=True)
class TensorMeta:
    """Safetensors tensor header descriptor and byte location within its shard."""

    name: str
    shard_path: Path
    dtype: str
    shape: Tuple[int, ...]
    data_start: int
    nbytes: int


def decode_to_f32_bytes(raw: bytes, dtype: str) -> bytes:
    """Convert raw little-endian F32, F16, BF16, or F64 bytes into contiguous F32 bytes."""
    dt = dtype.upper()
    if dt == "F32":
        return raw
    if dt == "BF16":
        if len(raw) % 2 != 0:
            raise ValueError("BF16 buffer length must be even")
        n = len(raw) // 2
        if _np is not None:
            u32 = _np.frombuffer(raw, dtype="<u2").astype(_np.uint32) << 16
            return u32.view("<f4").tobytes()
        out = bytearray(n * 4)
        out[2::4] = raw[0::2]
        out[3::4] = raw[1::2]
        return bytes(out)
    if dt == "F16":
        if len(raw) % 2 != 0:
            raise ValueError("F16 buffer length must be even")
        if _np is not None:
            return _np.frombuffer(raw, dtype="<f2").astype("<f4").tobytes()
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        return array.array("f", vals).tobytes()
    if dt == "F64":
        if len(raw) % 8 != 0:
            raise ValueError("F64 buffer length must be a multiple of 8")
        if _np is not None:
            return _np.frombuffer(raw, dtype="<f8").astype("<f4").tobytes()
        n = len(raw) // 8
        vals = struct.unpack(f"<{n}d", raw)
        return array.array("f", vals).tobytes()
    raise ValueError(f"Unsupported floating dtype for quantization: {dtype}")


def encode_to_f16_bytes(raw: bytes, dtype: str, pad_len: Optional[int] = None) -> bytes:
    """Convert F16/BF16/F32/F64 bytes into little-endian F16 bytes, optionally zero-padding."""
    dt = dtype.upper()
    if dt == "F16":
        f16 = raw
    else:
        f32 = decode_to_f32_bytes(raw, dt)
        if _np is not None:
            f16 = _np.frombuffer(f32, dtype="<f4").astype("<f2").tobytes()
        else:
            n = len(f32) // 4
            vals = struct.unpack(f"<{n}f", f32)
            f16 = struct.pack(f"<{n}e", *vals)
    if pad_len is not None:
        want_bytes = int(pad_len) * 2
        if len(f16) > want_bytes:
            raise ValueError(f"F16 tensor byte size {len(f16)} exceeds target pad length {want_bytes}")
        if len(f16) < want_bytes:
            f16 = f16 + (b"\x00" * (want_bytes - len(f16)))
    return f16


class SafetensorsReader:
    """Zero-dependency streaming reader for single-file and sharded safetensors checkpoints."""

    def __init__(self, model_dir: Union[str, Path]) -> None:
        self.root = Path(model_dir)
        self.tensors: Dict[str, TensorMeta] = {}
        self.order: List[str] = []
        for shard in self._discover_shards():
            self._index_shard(shard)
        if not self.tensors:
            raise FileNotFoundError(f"No safetensors weights found in {self.root}")

    def _discover_shards(self) -> List[Path]:
        if self.root.is_file() and self.root.suffix == ".safetensors":
            return [self.root]
        index_path = self.root / "model.safetensors.index.json"
        if index_path.is_file():
            data = json.loads(index_path.read_text(encoding="utf-8"))
            wmap = data.get("weight_map", {})
            seen: Dict[str, None] = {}
            for shard_name in sorted(set(wmap.values())):
                seen[shard_name] = None
            return [self.root / name for name in seen]
        single = self.root / "model.safetensors"
        if single.is_file():
            return [single]
        return sorted(p for p in self.root.glob("model*.safetensors") if p.is_file())

    def _index_shard(self, shard: Path) -> None:
        with open(shard, "rb") as f:
            hdr_len_raw = f.read(8)
            if len(hdr_len_raw) != 8:
                raise ValueError(f"Invalid safetensors file (too short): {shard}")
            hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            begin, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            meta = TensorMeta(
                name=name,
                shard_path=shard,
                dtype=str(entry["dtype"]),
                shape=tuple(int(d) for d in entry["shape"]),
                data_start=base + begin,
                nbytes=end - begin,
            )
            self.tensors[name] = meta
            self.order.append(name)

    def read_bytes(self, name: str) -> bytes:
        """Read the raw byte payload of one tensor from its shard."""
        meta = self.tensors[name]
        with open(meta.shard_path, "rb") as f:
            f.seek(meta.data_start)
            data = f.read(meta.nbytes)
        if len(data) != meta.nbytes:
            raise IOError(f"Short read for tensor {name}: got {len(data)}, expected {meta.nbytes}")
        return data

    def read_f32_bytes(self, name: str) -> bytes:
        """Read a floating tensor and decode it into contiguous little-endian F32 bytes."""
        meta = self.tensors[name]
        return decode_to_f32_bytes(self.read_bytes(name), meta.dtype)

    def read_slice_f32_bytes(self, name: str, elem_offset: int, elem_count: int) -> bytes:
        """Read a contiguous element slice of a floating tensor and decode to F32 bytes."""
        meta = self.tensors[name]
        elem = _DTYPE_SIZES[meta.dtype.upper()]
        byte_off, byte_len = int(elem_offset) * elem, int(elem_count) * elem
        if byte_off < 0 or byte_off + byte_len > meta.nbytes:
            raise ValueError(f"Slice [{byte_off}:{byte_off + byte_len}] out of bounds for {name}")
        with open(meta.shard_path, "rb") as f:
            f.seek(meta.data_start + byte_off)
            raw = f.read(byte_len)
        if len(raw) != byte_len:
            raise IOError(f"Short slice read for {name}: got {len(raw)}, expected {byte_len}")
        return decode_to_f32_bytes(raw, meta.dtype)


class ShardedSafetensorsWriter:
    """Atomic sharded safetensors writer emitting model.safetensors or indexed shards."""

    def __init__(
        self,
        out_dir: Union[str, Path],
        shard_gib: float = 4.0,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max(int(shard_gib * (1024**3)), 1024)
        self.metadata = dict(metadata or {"format": "pt"})
        self._staging: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
        self._staging_bytes = 0
        self._shard_paths: List[Path] = []
        self._shard_tensors: List[List[str]] = []
        self.total_size = 0

    def add_tensor(self, name: str, dtype: str, shape: Sequence[int], data: bytes) -> None:
        """Stage one tensor and flush a shard whenever max_shard_bytes would be exceeded."""
        shp = tuple(int(d) for d in shape)
        elem = _DTYPE_SIZES.get(dtype.upper())
        if elem is None:
            raise ValueError(f"Unsupported safetensors dtype: {dtype}")
        expected = elem
        for d in shp:
            expected *= d
        if len(data) != expected:
            raise ValueError(f"Tensor {name} byte size {len(data)} != expected {expected} for {dtype}{shp}")
        if self._staging and (self._staging_bytes + len(data) > self.max_shard_bytes):
            self._flush_shard()
        self._staging.append((name, dtype.upper(), shp, data))
        self._staging_bytes += len(data)
        self.total_size += len(data)

    def _flush_shard(self) -> None:
        if not self._staging:
            return
        idx = len(self._shard_paths) + 1
        tmp_path = self.out_dir / f".shard-{idx:05d}.safetensors.tmp"
        header: Dict[str, Any] = {}
        if self.metadata:
            header["__metadata__"] = self.metadata
        offset = 0
        names: List[str] = []
        for name, dtype, shape, data in self._staging:
            end = offset + len(data)
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
            offset = end
            names.append(name)
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Pad header with spaces to 8-byte alignment for fast mmap tensor access.
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad
        with open(tmp_path, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for _, _, _, data in self._staging:
                f.write(data)
        self._shard_paths.append(tmp_path)
        self._shard_tensors.append(names)
        self._staging.clear()
        self._staging_bytes = 0

    def finalize(self) -> List[Path]:
        """Atomically rename staged shards, emit index JSON if multi-shard, drop an earlier run's other shards."""
        self._flush_shard()
        if not self._shard_paths:
            raise RuntimeError("No tensors were written before finalize()")
        index_path = self.out_dir / "model.safetensors.index.json"
        total = len(self._shard_paths)
        finals: List[Path] = []
        weight_map: Dict[str, str] = {}
        for i, (tmp_path, names) in enumerate(zip(self._shard_paths, self._shard_tensors), 1):
            fname = "model.safetensors" if total == 1 else f"model-{i:05d}-of-{total:05d}.safetensors"
            dst = self.out_dir / fname
            os.replace(tmp_path, dst)
            finals.append(dst)
            for name in names:
                weight_map[name] = fname
        if total > 1:
            index_obj = {"metadata": {"total_size": self.total_size}, "weight_map": weight_map}
            tmp_idx = index_path.with_suffix(".json.tmp")
            tmp_idx.write_text(json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_idx, index_path)
        keep = finals + ([index_path] if total > 1 else [])
        stale = [index_path, self.out_dir / "model.safetensors",
                 *self.out_dir.glob("model-?????-of-?????.safetensors")]
        for path in [p for p in stale if p not in keep and p.is_file()]:
            path.unlink()
        return finals


def emit_exl3_layer(
    writer: ShardedSafetensorsWriter,
    prefix: str,
    qt: QuantizedTensor,
    bias_f16: Optional[bytes] = None,
) -> None:
    """Write all EXL3 tensors for one quantized projection into the safetensors writer."""
    writer.add_tensor(f"{prefix}.trellis", "I16", qt.trellis_shape, qt.trellis_bytes)
    writer.add_tensor(f"{prefix}.suh", "F16", (qt.k,), qt.suh_bytes)
    writer.add_tensor(f"{prefix}.svh", "F16", (qt.n,), qt.svh_bytes)
    if bias_f16 is not None:
        writer.add_tensor(f"{prefix}.bias", "F16", (qt.n,), bias_f16)
    marker = qt.marker()
    if marker is not None:
        suffix, payload = marker
        writer.add_tensor(f"{prefix}.{suffix}", "I32", (1,), payload)


def build_quantization_config(
    bits: float,
    codebook: str,
    out_scales: bool = True,
    head_bits: Optional[float] = None,
) -> Dict[str, Any]:
    """Build Hugging Face config.json quantization_config block for EXL3 checkpoints."""
    cfg: Dict[str, Any] = {
        "quant_method": "exl3",
        "bits": round(float(bits), 4),
        "out_scales": bool(out_scales),
        "codebook": codebook.lower(),
    }
    if head_bits is not None:
        cfg["head_bits"] = round(float(head_bits), 4)
    return cfg


def write_updated_config(
    model_dir: Path,
    out_dir: Path,
    quant_cfg: Dict[str, Any],
) -> Path:
    """Copy or initialize config.json with quantization_config attached atomically."""
    src = model_dir / "config.json"
    cfg: Dict[str, Any] = json.loads(src.read_text(encoding="utf-8")) if src.is_file() else {}
    cfg["quantization_config"] = quant_cfg
    dst = out_dir / "config.json"
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def _resume_key(prefix: str) -> str:
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:24]


def _save_resume_entry(resume_dir: Path, prefix: str, qt: QuantizedTensor) -> None:
    resume_dir.mkdir(parents=True, exist_ok=True)
    key = _resume_key(prefix)
    meta = {
        "prefix": prefix,
        "k": qt.k,
        "n": qt.n,
        "halves": qt.halves,
        "codebook": qt.codebook,
        "trellis_len": len(qt.trellis_bytes),
        "suh_len": len(qt.suh_bytes),
        "svh_len": len(qt.svh_bytes),
    }
    header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    dst = resume_dir / f"{key}.exl3tmp"
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        f.write(qt.trellis_bytes)
        f.write(qt.suh_bytes)
        f.write(qt.svh_bytes)
    os.replace(tmp, dst)


def _load_resume_entry(resume_dir: Path, prefix: str, expected_halves: int, codebook: str) -> Optional[QuantizedTensor]:
    path = resume_dir / f"{_resume_key(prefix)}.exl3tmp"
    if not path.is_file():
        return None
    data = path.read_bytes()
    if len(data) < 4:
        return None
    hlen = struct.unpack_from("<I", data, 0)[0]
    meta = json.loads(data[4 : 4 + hlen].decode("utf-8"))
    if meta.get("prefix") != prefix or meta.get("halves") != expected_halves or meta.get("codebook") != codebook:
        return None
    at = 4 + hlen
    t_bytes = data[at : at + meta["trellis_len"]]
    at += meta["trellis_len"]
    su_bytes = data[at : at + meta["suh_len"]]
    at += meta["suh_len"]
    sv_bytes = data[at : at + meta["svh_len"]]
    stats = QuantStats(int(meta["k"]), int(meta["n"]), int(meta["k"]), int(meta["n"]), 0.0, 0.0, 0.0, 0.0, True)
    return QuantizedTensor(
        trellis=t_bytes, suh=su_bytes, svh=sv_bytes, k=int(meta["k"]), n=int(meta["n"]),
        codebook=str(meta["codebook"]), stats=stats, halves=int(meta["halves"]),
        trellis_bytes=t_bytes, suh_bytes=su_bytes, svh_bytes=sv_bytes,
    )


def _find_tensorfold_bin() -> Optional[Path]:
    repo_bin = Path(__file__).resolve().parents[2] / "zig-out/bin/tensorfold"
    if repo_bin.is_file():
        return repo_bin
    found = shutil.which("tensorfold")
    return Path(found) if found else None


def run_post_check(out_dir: Path) -> Dict[str, Any]:
    """Run `tensorfold exl3 inspect` and `tensorfold info` when the tensorfold binary is available."""
    tf_bin = _find_tensorfold_bin()
    if tf_bin is None:
        return {"ran": False, "reason": "tensorfold binary not found"}
    results: Dict[str, Any] = {"ran": True, "binary": str(tf_bin), "commands": {}}
    for sub in (["exl3", "inspect", str(out_dir)], ["info", str(out_dir)]):
        proc = subprocess.run([str(tf_bin), *sub], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        results["commands"][" ".join(sub[:2])] = {
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    return results


def convert_model(
    model_dir: Union[str, Path], out_dir: Union[str, Path], bpw: float = 4.0, codebook: str = "mul1",
    backend: str = "auto", calib_file: Optional[str] = None, hessian_cache: Optional[str] = None,
    calib_samples: int = 32, calib_seq_len: int = 512, head_bits: Optional[float] = None,
    attn_bits: Optional[float] = None, mlp_bits: Optional[float] = None, expert_bits: Optional[float] = None,
    rules: Sequence[Tuple[str, float]] = (), target_bpw: Optional[float] = None, out_scales: bool = True,
    refit_svh: bool = True, damp: float = 0.01, seed: int = 0, workspace_mib: int = 512,
    shard_gib: float = 4.0, resume: bool = False, quantize_head: bool = True, max_experts: Optional[int] = None,
    fast_sram: bool = False, suh_alpha: float = 0.0, refine_pass: bool = False,
    lib_path: Optional[Union[str, Path]] = None, post_check: bool = False, verbose: bool = True,
) -> Dict[str, Any]:
    """Convert a Hugging Face safetensors checkpoint into a sharded EXL3 checkpoint on Metal."""
    src_dir, dst_dir = Path(model_dir), Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    reader = SafetensorsReader(src_dir)
    layers: List[LayerSpec] = []
    stacked_specs: Dict[str, List[LayerSpec]] = {}
    for name in reader.order:
        meta = reader.tensors[name]
        if is_quantizable_tensor(name, meta.shape, include_head=quantize_head):
            # HF Linear weights are stored as [out_features (N), in_features (K)].
            layers.append(LayerSpec(name=name, k=meta.shape[1], n=meta.shape[0]))
        elif is_stacked_expert_tensor(name, meta.shape):
            specs = unpack_stacked_expert_specs(name, meta.shape, max_experts=max_experts)
            stacked_specs[name] = specs
            layers.extend(specs)
    planner = BitBudgetPlanner(
        default_bpw=bpw, codebook=codebook, head_bits=head_bits, attn_bits=attn_bits,
        mlp_bits=mlp_bits, expert_bits=expert_bits, rules=rules, target_bpw=target_bpw,
    )
    plan = planner.plan(layers)
    if verbose:
        print(f"[exl3] plan: {format_plan_summary(layers, plan)} (codebook={codebook})")
    calib_cfg = CalibrationConfig(
        backend=backend, calib_file=calib_file, hessian_cache=hessian_cache,
        num_samples=calib_samples, seq_len=calib_seq_len,
    )
    runner = CalibrationRunner(calib_cfg)
    cache: Optional[HessianCache] = runner.run(src_dir, cache_dir=hessian_cache, target_layers=[l.prefix for l in layers])
    consumed_biases = {f"{l.prefix}.bias" for l in layers if f"{l.prefix}.bias" in reader.tensors}
    resume_dir = dst_dir / ".exl3_resume"
    writer = ShardedSafetensorsWriter(dst_dir, shard_gib=shard_gib)
    layer_reports: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    def _quant_and_emit(
        quantizer: Exl3MetalQuantizer, prefix: str, bits: float, shape_2d: Tuple[int, int], w_loader: Any,
        transpose_nk: bool = True,
    ) -> None:
        halves = int(round(bits * 2.0))
        qt = _load_resume_entry(resume_dir, prefix, halves, codebook.lower()) if resume else None
        if qt is None:
            loaded = cache.load(prefix) if cache is not None else None
            qt = quantizer.quantize_layer(
                w_loader(), hessian=(loaded[0] if loaded is not None else None), bits=bits,
                codebook=codebook, transpose_nk=transpose_nk, out_scales=out_scales, refit_svh=refit_svh,
                damp=damp, seed=seed, shape=shape_2d, fast_sram=fast_sram, suh_alpha=suh_alpha, refine_pass=refine_pass,
            )
            if resume:
                _save_resume_entry(resume_dir, prefix, qt)
            layer_reports.append({
                "name": prefix, "bits": bits, "k": qt.k, "n": qt.n, "snr_db": qt.stats.snr_db,
                "rel_err": qt.stats.rel_err, "proxy_err": qt.stats.proxy_err, "data_free": qt.stats.data_free,
            })
            if verbose:
                mode = "data-free" if qt.stats.data_free else "ldlq"
                print(f"  [{len(layer_reports)}/{len(layers)}] {prefix} ({qt.k}x{qt.n}, {bits:.1f}bpw) snr={qt.stats.snr_db:.2f} dB ({mode})", flush=True)
        bias_name = f"{prefix}.bias"
        bias_f16 = (
            encode_to_f16_bytes(reader.read_bytes(bias_name), reader.tensors[bias_name].dtype, pad_len=qt.n)
            if bias_name in reader.tensors else None
        )
        emit_exl3_layer(writer, prefix, qt, bias_f16=bias_f16)

    with Exl3MetalQuantizer(lib_path=lib_path, workspace_mib=workspace_mib) as quantizer:
        for name in reader.order:
            if name in consumed_biases:
                continue
            meta = reader.tensors[name]
            if name in stacked_specs:
                for idx, spec in enumerate(stacked_specs[name]):
                    count = spec.n * spec.k
                    shp = (spec.n, spec.k) if spec.transpose_nk else (spec.k, spec.n)
                    _quant_and_emit(
                        quantizer, spec.prefix, plan[spec.name], shp,
                        lambda n=name, off=idx * count, cnt=count: reader.read_slice_f32_bytes(n, off, cnt),
                        transpose_nk=spec.transpose_nk,
                    )
                continue
            if name not in plan:
                writer.add_tensor(name, meta.dtype, meta.shape, reader.read_bytes(name))
                continue
            _quant_and_emit(
                quantizer, name[:-7], plan[name], (meta.shape[0], meta.shape[1]),
                lambda n=name: reader.read_f32_bytes(n),
            )
    shards = writer.finalize()
    if resume_dir.is_dir():
        shutil.rmtree(resume_dir, ignore_errors=True)
    avg_bpw = effective_bpw(layers, plan) if layers else bpw
    head_layers = [plan[l.name] for l in layers if l.role == "head"]
    resolved_head = head_layers[0] if head_layers else head_bits
    write_updated_config(src_dir, dst_dir, build_quantization_config(avg_bpw, codebook, out_scales, resolved_head))
    for aux in _AUXILIARY_FILES:
        if (src_dir / aux).is_file():
            shutil.copy2(src_dir / aux, dst_dir / aux)
    if (compat_src := src_dir / "tokenizer-compat").is_dir():
        (dst_dir / "tokenizer-compat").mkdir(parents=True, exist_ok=True)
        for aux in [f for f in _AUXILIARY_FILES if (compat_src / f).is_file()]:
            shutil.copy2(compat_src / aux, dst_dir / "tokenizer-compat" / aux)
            if not (dst_dir / aux).exists():
                shutil.copy2(compat_src / aux, dst_dir / aux)
    summary: Dict[str, Any] = {
        "out_dir": str(dst_dir), "shards": [p.name for p in shards], "quantized_layers": len(layers),
        "effective_bpw": avg_bpw, "codebook": codebook.lower(), "backend": runner.backend_name,
        "elapsed_sec": round(time.monotonic() - t0, 3), "layers": layer_reports,
    }
    if post_check:
        summary["post_check"] = run_post_check(dst_dir)
    if verbose:
        print(f"[exl3] wrote {len(shards)} shard(s) to {dst_dir} in {summary['elapsed_sec']}s")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for tools/exl3_quant/convert.py."""
    p = argparse.ArgumentParser(description="Convert a Hugging Face checkpoint to EXL3 using native Metal.")
    p.add_argument("model", help="Path to source Hugging Face checkpoint directory.")
    p.add_argument("--out", required=True, help="Destination directory for the EXL3 checkpoint.")
    p.add_argument("--bpw", type=float, default=4.0, help="Default bits per weight (default: 4.0).")
    p.add_argument("--target-bpw", type=float, default=None, help="Optimize mixed bit widths to hit target bpw.")
    p.add_argument("--codebook", choices=tuple(CODEBOOK_MARKERS.keys()), default="mul1", help="EXL3 codebook.")
    p.add_argument("--backend", choices=("auto", "mlx", "torch", "none"), default="auto", help="Calibration backend.")
    p.add_argument("--calib-file", default=None, help="Local calibration file (.txt, .jsonl, .json, .bin).")
    p.add_argument("--calib-samples", type=int, default=32, help="Number of calibration sequences.")
    p.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length.")
    p.add_argument("--hessian-cache", default=None, help="Directory for resumable on-disk Hessian cache.")
    p.add_argument("--head-bits", type=float, default=None, help="Bit width override for lm_head/output.")
    p.add_argument("--attn-bits", type=float, default=None, help="Bit width override for attention projections.")
    p.add_argument("--mlp-bits", type=float, default=None, help="Bit width override for dense MLP projections.")
    p.add_argument("--expert-bits", type=float, default=None, help="Bit width override for MoE expert projections.")
    p.add_argument("--rule", action="append", default=[], help="Regex width override REGEX=BITS (repeatable).")
    p.add_argument("--no-out-scales", action="store_true", help="Disable per-column RMS folding into svh.")
    p.add_argument("--no-refit", action="store_true", help="Disable post-quantization svh least-squares refit.")
    p.add_argument("--no-quantize-head", action="store_true", help="Leave lm_head unquantized.")
    p.add_argument("--max-experts", type=int, default=None, help="Limit unpacked experts per stacked 3D MoE tensor.")
    p.add_argument("--fast", action="store_true", help="Use 12-bit threadgroup-SRAM DDFSE Viterbi mode.")
    p.add_argument("--suh-alpha", type=float, default=0.0, help="Hessian-salience suh exponent (0.0-0.35).")
    p.add_argument("--refine-pass", action="store_true", help="Monotonic 2-pass svh refit + re-LDLQ.")
    p.add_argument("--damp", type=float, default=0.01, help="Initial Hessian Cholesky relative damping.")
    p.add_argument("--seed", type=int, default=0, help="Deterministic sign-flip RNG seed (0 = engine default).")
    p.add_argument("--workspace-mib", type=int, default=512, help="Soft Metal workspace budget in MiB.")
    p.add_argument("--shard-gib", type=float, default=4.0, help="Maximum output safetensors shard size in GiB.")
    p.add_argument("--resume", action="store_true", help="Resume interrupted conversion using staging cache.")
    p.add_argument("--lib", default=None, help="Explicit path to libtf_exl3_quant.dylib.")
    p.add_argument("--post-check", action="store_true", help="Run tensorfold exl3 inspect/info after writing.")
    p.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for model conversion."""
    args = build_arg_parser().parse_args(argv)
    convert_model(
        model_dir=args.model, out_dir=args.out, bpw=args.bpw, codebook=args.codebook, backend=args.backend,
        calib_file=args.calib_file, hessian_cache=args.hessian_cache, calib_samples=args.calib_samples,
        calib_seq_len=args.calib_seq_len, head_bits=args.head_bits, attn_bits=args.attn_bits,
        mlp_bits=args.mlp_bits, expert_bits=args.expert_bits, rules=[parse_rule_spec(r) for r in args.rule],
        target_bpw=args.target_bpw, out_scales=not args.no_out_scales, refit_svh=not args.no_refit,
        damp=args.damp, seed=args.seed, workspace_mib=args.workspace_mib, shard_gib=args.shard_gib,
        resume=args.resume, quantize_head=not args.no_quantize_head, max_experts=args.max_experts,
        fast_sram=args.fast, suh_alpha=args.suh_alpha, refine_pass=args.refine_pass, lib_path=args.lib,
        post_check=args.post_check, verbose=not args.quiet,
    )
    return 0
if __name__ == "__main__":
    sys.exit(main())
