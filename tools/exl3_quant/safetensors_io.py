"""Safetensors streaming reader, sharded writer, and FP16/BF16/FP32 byte codecs for EXL3 conversion."""
from __future__ import annotations

import array
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:
    _np = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bridge import QuantizedTensor  # type: ignore
else:
    from .bridge import QuantizedTensor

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


