"""Model-agnostic CLI and sharded safetensors converter for native Metal EXL3 quantization."""
from __future__ import annotations

import array
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import struct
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
        is_quantizable_tensor, is_stacked_expert_tensor, parse_rule_spec,
        plan_weighted_mixed_bpw, unpack_stacked_expert_specs,
    )
    from calibrate import CalibrationConfig, CalibrationRunner, HessianCache, load_calibration_tokens  # type: ignore
    from calibrate_qep import run_sequential_qep_torch  # type: ignore
    from convert_cli import (  # type: ignore
        apply_qep_weight, build_arg_parser, build_quantization_config,
        find_tensorfold_bin as _find_tensorfold_bin, load_cache_aux_npy, load_channel_fisher_map,
        load_resume_entry as _load_resume_entry, postprocess_quantized_layer, probe_and_plan_empirical,
        resolve_shared_hessian, resolve_stacked_gate_up_hessian, run_post_check,
        save_resume_entry as _save_resume_entry, shared_group_candidates, sibling_group_key,
        write_updated_config,
    )
    from quant_helpers import load_fisher_sensitivities, quantize_best  # type: ignore
else:
    from .bridge import CODEBOOK_MARKERS, Exl3MetalQuantizer, QuantStats, QuantizedTensor
    from .budget import (
        BitBudgetPlanner, LayerSpec, effective_bpw, format_plan_summary,
        is_quantizable_tensor, is_stacked_expert_tensor, parse_rule_spec,
        plan_weighted_mixed_bpw, unpack_stacked_expert_specs,
    )
    from .calibrate import CalibrationConfig, CalibrationRunner, HessianCache, load_calibration_tokens
    from .calibrate_qep import run_sequential_qep_torch
    from .convert_cli import (
        apply_qep_weight, build_arg_parser, build_quantization_config,
        find_tensorfold_bin as _find_tensorfold_bin, load_cache_aux_npy, load_channel_fisher_map,
        load_resume_entry as _load_resume_entry, postprocess_quantized_layer, probe_and_plan_empirical,
        resolve_shared_hessian, resolve_stacked_gate_up_hessian, run_post_check,
        save_resume_entry as _save_resume_entry, shared_group_candidates, sibling_group_key,
        write_updated_config,
    )
    from .quant_helpers import load_fisher_sensitivities, quantize_best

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


def convert_model(
    model_dir: Union[str, Path], out_dir: Union[str, Path], bpw: float = 4.0, codebook: str = "mul1",
    backend: str = "auto", calib_file: Optional[str] = None, hessian_cache: Optional[str] = None,
    calib_samples: int = 32, calib_seq_len: int = 512, head_bits: Optional[float] = None,
    attn_bits: Optional[float] = None, mamba_bits: Optional[float] = None,
    mlp_bits: Optional[float] = None, expert_bits: Optional[float] = None,
    rules: Sequence[Tuple[str, float]] = (), target_bpw: Optional[float] = None, out_scales: bool = True,
    refit_svh: bool = True, damp: float = 0.01, seed: int = 0, workspace_mib: int = 512,
    shard_gib: float = 4.0, resume: bool = False, quantize_head: bool = True, max_experts: Optional[int] = None,
    fast_sram: bool = False, suh_alpha: float = 0.0, svh_gamma: float = 0.0, refine_pass: bool = False,
    per_group_g: bool = False, intra_tile_weights: bool = False, block_actorder: bool = False,
    auto_codebook: bool = False, fisher_json: Optional[str] = None, fisher_safetensors: Optional[str] = None,
    empirical_bpw: bool = False, homogeneous_moe: bool = False, probe_experts: int = 8,
    batch_experts: int = 1, lib_path: Optional[Union[str, Path]] = None, post_check: bool = False,
    verbose: bool = True, sequential_qep: bool = False, qep_alpha: float = 0.0, qep_damp: float = 0.05,
    absorb_bias: bool = False, finetune_scales: bool = False, finetune_steps: int = 30,
    block_finetune: bool = False, block_finetune_steps: int = 30,
) -> Dict[str, Any]:
    """Convert a Hugging Face safetensors checkpoint into a sharded EXL3 checkpoint on Metal/CUDA."""
    src_dir, dst_dir = Path(model_dir), Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    reader = SafetensorsReader(src_dir)
    layers: List[LayerSpec] = []
    stacked_specs: Dict[str, List[LayerSpec]] = {}
    for name in reader.order:
        meta = reader.tensors[name]
        if is_quantizable_tensor(name, meta.shape, include_head=quantize_head):
            layers.append(LayerSpec(name=name, k=meta.shape[1], n=meta.shape[0]))
        elif is_stacked_expert_tensor(name, meta.shape):
            specs = unpack_stacked_expert_specs(name, meta.shape, max_experts=max_experts)
            stacked_specs[name] = specs
            layers.extend(specs)
    calib_cfg = CalibrationConfig(
        backend=("none" if sequential_qep else backend), calib_file=calib_file, hessian_cache=hessian_cache,
        num_samples=calib_samples, seq_len=calib_seq_len,
    )
    runner = CalibrationRunner(calib_cfg)
    cache: Optional[HessianCache] = (
        HessianCache(hessian_cache or (dst_dir / ".exl3_qep_cache"))
        if sequential_qep
        else runner.run(src_dir, cache_dir=hessian_cache, target_layers=[l.prefix for l in layers])
    )
    fisher_sens = load_fisher_sensitivities(fisher_json) if fisher_json else None
    chan_sens = load_channel_fisher_map(fisher_safetensors)
    planner = BitBudgetPlanner(
        default_bpw=bpw, codebook=codebook, head_bits=head_bits, attn_bits=attn_bits,
        mamba_bits=mamba_bits, mlp_bits=mlp_bits, expert_bits=expert_bits, rules=rules,
        target_bpw=target_bpw, group_homogeneous_moe=homogeneous_moe,
    )
    plan: Dict[str, float] = {}
    if target_bpw is not None and not empirical_bpw and fisher_sens is not None:
        fixed = {l.name: fb for l in layers if (fb := planner.fixed_bits_for(l)) is not None}
        plan = plan_weighted_mixed_bpw(
            layers, target_bpw=target_bpw, sensitivities=fisher_sens, codebook=codebook,
            min_bpw=2.0, max_bpw=6.0, fixed_overrides=fixed, group_homogeneous_moe=homogeneous_moe,
        )
    elif not (target_bpw is not None and empirical_bpw):
        plan = planner.plan(layers)
    consumed_biases = {f"{l.prefix}.bias" for l in layers if f"{l.prefix}.bias" in reader.tensors}
    resume_dir = dst_dir / ".exl3_resume"
    writer = ShardedSafetensorsWriter(dst_dir, shard_gib=shard_gib)
    layer_reports: List[Dict[str, Any]] = []
    cbs = ("mul1", "mcg") if auto_codebook else (codebook,)
    t0 = time.monotonic()

    def _read_bias_f32(prefix: str) -> Optional[Any]:
        bias_name = f"{prefix}.bias"
        if _np is None or bias_name not in reader.tensors:
            return None
        b_raw = decode_to_f32_bytes(reader.read_bytes(bias_name), reader.tensors[bias_name].dtype)
        return _np.frombuffer(b_raw, dtype="<f4").copy()

    def _load_postproc_aux(
        prefix: str, has_bias: bool, fallback_prefixes: Sequence[str] = ()
    ) -> Tuple[Optional[Any], Optional[Any], bool]:
        mean_x = (
            load_cache_aux_npy(cache, prefix, ".mx.npy", fallback_prefixes)
            if (absorb_bias and has_bias and _np is not None) else None
        )
        x_act = (
            load_cache_aux_npy(cache, prefix, ".x.npy", fallback_prefixes)
            if (finetune_scales and finetune_steps > 0 and _np is not None) else None
        )
        return mean_x, x_act, (mean_x is not None or x_act is not None)

    def _to_f32_hessian(h: Any) -> Any:
        if h is not None and _np is not None and isinstance(h, _np.ndarray):
            return _np.ascontiguousarray(h, dtype=_np.float32)
        return h

    def _record_and_emit(
        prefix: str, bits: float, qt: QuantizedTensor, from_resume: bool = False,
        bias_override_f32: Optional[Any] = None, extra_report: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not from_resume:
            if resume:
                _save_resume_entry(resume_dir, prefix, qt)
            rep: Dict[str, Any] = {
                "name": prefix, "bits": bits, "k": qt.k, "n": qt.n, "snr_db": qt.stats.snr_db,
                "rel_err": qt.stats.rel_err, "proxy_err": qt.stats.proxy_err, "data_free": qt.stats.data_free,
            }
            if extra_report:
                rep.update(extra_report)
            layer_reports.append(rep)
            if verbose:
                mode = "data-free" if qt.stats.data_free else "ldlq"
                print(f"  [{len(layer_reports)}/{len(layers)}] {prefix} ({qt.k}x{qt.n}, {bits:.1f}bpw) snr={qt.stats.snr_db:.2f} dB ({mode})", flush=True)
        if prefix in block_ft_overrides["scales"] and _np is not None:
            suh_ft, svh_ft = block_ft_overrides["scales"][prefix]
            qt.suh = suh_ft
            qt.svh = svh_ft
            qt.suh_bytes = _np.ascontiguousarray(suh_ft, dtype="<f2").tobytes()
            qt.svh_bytes = _np.ascontiguousarray(svh_ft, dtype="<f2").tobytes()
        bias_name = f"{prefix}.bias"
        if bias_override_f32 is not None and _np is not None:
            bias_f16 = encode_to_f16_bytes(
                _np.ascontiguousarray(bias_override_f32, dtype="<f4").tobytes(), "F32", pad_len=qt.n
            )
        elif bias_name in block_ft_overrides["params"] and _np is not None:
            bias_f16 = encode_to_f16_bytes(
                _np.ascontiguousarray(block_ft_overrides["params"][bias_name], dtype="<f4").tobytes(),
                "F32", pad_len=qt.n,
            )
        elif bias_name in reader.tensors:
            bias_f16 = encode_to_f16_bytes(
                reader.read_bytes(bias_name), reader.tensors[bias_name].dtype, pad_len=qt.n
            )
        else:
            bias_f16 = None
        emit_exl3_layer(writer, prefix, qt, bias_f16=bias_f16)

    def _quant_and_emit(
        quantizer: Exl3MetalQuantizer, prefix: str, bits: float, shape_2d: Tuple[int, int], w_loader: Any,
        transpose_nk: bool = True, fallback_prefixes: Sequence[str] = (),
    ) -> None:
        halves = int(round(bits * 2.0))
        qt = _load_resume_entry(resume_dir, prefix, halves, codebook.lower()) if (resume and not auto_codebook) else None
        if qt is not None:
            _record_and_emit(prefix, bits, qt, from_resume=True)
            return
        loaded = cache.load(prefix) if cache is not None else None
        h_raw = loaded[0] if loaded is not None else None
        out_sens = chan_sens.get(prefix)
        has_bias = f"{prefix}.bias" in reader.tensors
        mean_x, x_act, need_wq = _load_postproc_aux(prefix, has_bias, fallback_prefixes)
        w_raw = w_loader()
        w_orig_arr: Any = None
        w_in: Any = w_raw
        if _np is not None and (qep_alpha > 0.0 or need_wq):
            if isinstance(w_raw, (bytes, bytearray, memoryview)):
                w_orig_arr = _np.frombuffer(w_raw, dtype="<f4").reshape(shape_2d).copy()
            else:
                w_orig_arr = _np.ascontiguousarray(w_raw, dtype=_np.float32).reshape(shape_2d)
            w_in = apply_qep_weight(
                w_orig_arr, transpose_nk, h_raw, cache, prefix, qep_alpha, qep_damp, fallback_prefixes
            )
        qt = quantize_best(
            quantizer, w_in, hessian=_to_f32_hessian(h_raw), bits=bits,
            codebooks=cbs, seeds=(seed,), transpose_nk=transpose_nk, out_scales=out_scales, refit_svh=refit_svh,
            damp=damp, shape=shape_2d, fast_sram=fast_sram, suh_alpha=suh_alpha,
            out_sens=out_sens, svh_gamma=svh_gamma if out_sens is not None else 0.0,
            refine_pass=refine_pass, per_group_g=per_group_g, intra_tile_weights=intra_tile_weights,
            block_actorder=block_actorder, return_weight_q=need_wq,
        )
        bias_override, extra = (
            postprocess_quantized_layer(
                qt, w_orig_arr, transpose_nk, _read_bias_f32(prefix), mean_x, x_act,
                absorb_bias, finetune_scales, finetune_steps,
            )
            if need_wq else (None, {})
        )
        _record_and_emit(prefix, bits, qt, bias_override_f32=bias_override, extra_report=extra)

    def _try_quant_sibling_group(
        quantizer: Exl3MetalQuantizer, gk: Tuple[str, str, int], group_names: Sequence[str],
        processed_names: set[str],
    ) -> bool:
        if auto_codebook or _np is None or not hasattr(quantizer._lib, "tf_exl3_prepare_hessian"):
            return False
        parent, kind, k = gk
        cached_entries: List[Tuple[str, QuantizedTensor]] = []
        pending: List[str] = []
        if resume:
            for gname in group_names:
                pfx = gname[:-7]
                halves = int(round(plan[gname] * 2.0))
                resumed_qt = _load_resume_entry(resume_dir, pfx, halves, codebook.lower())
                if resumed_qt is not None:
                    cached_entries.append((gname, resumed_qt))
                else:
                    pending.append(gname)
            if len(pending) < 2:
                return False
        else:
            pending = list(group_names)
        prefixes = [n[:-7] for n in pending]
        h_shared = resolve_shared_hessian(cache, parent, kind, prefixes, k)
        if h_shared is None:
            return False
        for gname, resumed_qt in cached_entries:
            _record_and_emit(gname[:-7], plan[gname], resumed_qt, from_resume=True)
            processed_names.add(gname)
        fb = shared_group_candidates(parent, kind)
        ws_orig: List[Any] = []
        ws_quant: List[Any] = []
        aux_list: List[Tuple[Optional[Any], Optional[Any], bool]] = []
        bits_list: List[float] = []
        ns_list: List[int] = []
        out_senses: List[Optional[Any]] = []
        for gname, pfx in zip(pending, prefixes):
            gmeta = reader.tensors[gname]
            shp = (gmeta.shape[0], gmeta.shape[1])
            w_arr = _np.frombuffer(reader.read_f32_bytes(gname), dtype="<f4").reshape(shp).copy()
            ws_orig.append(w_arr)
            ws_quant.append(apply_qep_weight(w_arr, True, h_shared, cache, pfx, qep_alpha, qep_damp, fb))
            aux_list.append(_load_postproc_aux(pfx, f"{pfx}.bias" in reader.tensors, fb))
            bits_list.append(plan[gname])
            ns_list.append(int(gmeta.shape[0]))
            out_senses.append(chan_sens.get(pfx))
        h_shared_f32 = _np.ascontiguousarray(h_shared, dtype=_np.float32)
        can_batch_prep = (
            len(set(ns_list)) == 1 and len(set(bits_list)) == 1
            and all(s is None for s in out_senses)
            and hasattr(quantizer._lib, "tf_exl3_quantize_batch_prepared_v3")
        )
        any_need_wq = any(a[2] for a in aux_list)
        with quantizer.prepare_hessian(
            h_shared_f32, k, ref_weight=ws_quant[0], bits=bits_list[0], codebook=codebook,
            transpose_nk=True, out_scales=out_scales, damp=damp, seed=seed, suh_alpha=suh_alpha,
            intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
        ) as prep:
            if can_batch_prep:
                qts = quantizer.quantize_batch_prepared(
                    prep, ws_quant, bits=bits_list[0], codebook=codebook, transpose_nk=True,
                    out_scales=out_scales, refit_svh=refit_svh, damp=damp, seed=seed,
                    fast_sram=fast_sram, return_weight_q=any_need_wq, refine_pass=refine_pass,
                    per_group_g=per_group_g, intra_tile_weights=intra_tile_weights,
                    block_actorder=block_actorder,
                )
            else:
                qts = [
                    quantizer.quantize_prepared(
                        prep, ws_quant[i], bits=bits_list[i], codebook=codebook, transpose_nk=True,
                        out_scales=out_scales, refit_svh=refit_svh, damp=damp, seed=seed + i,
                        fast_sram=fast_sram, return_weight_q=aux_list[i][2], refine_pass=refine_pass,
                        out_sens=out_senses[i], svh_gamma=svh_gamma if out_senses[i] is not None else 0.0,
                        per_group_g=per_group_g, intra_tile_weights=intra_tile_weights,
                        block_actorder=block_actorder,
                    )
                    for i in range(len(pending))
                ]
        for i, (gname, pfx, qt) in enumerate(zip(pending, prefixes, qts)):
            mean_x, x_act, need_wq = aux_list[i]
            bias_override, extra = (
                postprocess_quantized_layer(
                    qt, ws_orig[i], True, _read_bias_f32(pfx), mean_x, x_act,
                    absorb_bias, finetune_scales, finetune_steps,
                )
                if need_wq else (None, {})
            )
            extra["shared_hessian"] = True
            extra["prepared_batch"] = can_batch_prep
            _record_and_emit(pfx, bits_list[i], qt, bias_override_f32=bias_override, extra_report=extra)
            processed_names.add(gname)
        return True

    block_ft_overrides: Dict[str, Any] = {"scales": {}, "params": {}, "block_reports": []}
    with Exl3MetalQuantizer(lib_path=lib_path, workspace_mib=workspace_mib) as quantizer:
        if not plan and target_bpw is not None and empirical_bpw:
            fixed = {l.name: fb for l in layers if (fb := planner.fixed_bits_for(l)) is not None}
            plan = probe_and_plan_empirical(
                quantizer, reader, layers, stacked_specs, cache, target_bpw, codebook, fisher_json,
                out_scales, fast_sram, suh_alpha, seed, homogeneous_moe, fixed, probe_experts=probe_experts,
            )
        if sequential_qep:
            seqs = load_calibration_tokens(src_dir, calib_file=calib_file, num_samples=calib_samples, seq_len=calib_seq_len)
            eff_qep_alpha = qep_alpha if qep_alpha > 0.0 else 0.5
            block_ft_overrides = run_sequential_qep_torch(
                src_dir, cache, quantizer, plan, seqs, codebook=codebook,
                qep_alpha=eff_qep_alpha, qep_damp=qep_damp, out_scales=out_scales,
                refit_svh=refit_svh, damp=damp, seed=seed, fast_sram=fast_sram,
                suh_alpha=suh_alpha, refine_pass=refine_pass, per_group_g=per_group_g,
                intra_tile_weights=intra_tile_weights, block_actorder=block_actorder,
                block_finetune=block_finetune, block_finetune_steps=block_finetune_steps,
            )
            if qep_alpha <= 0.0:
                qep_alpha = eff_qep_alpha
        sibling_groups: Dict[Tuple[str, str, int], List[str]] = {}
        for name in reader.order:
            if name in plan and name not in stacked_specs:
                gk = sibling_group_key(name, reader.tensors[name].shape[1])
                if gk is not None:
                    sibling_groups.setdefault(gk, []).append(name)
        processed_names: set[str] = set()
        if verbose:
            print(f"[exl3] plan: {format_plan_summary(layers, plan)} (codebook={codebook})")
        for name in reader.order:
            if name in consumed_biases or name in processed_names:
                continue
            meta = reader.tensors[name]
            if name in stacked_specs:
                specs = stacked_specs[name]
                can_batch = (
                    batch_experts > 1 and not auto_codebook and not resume and _np is not None
                    and len(specs) > 1 and len({(s.k, s.n, s.transpose_nk, plan[s.name]) for s in specs}) == 1
                )
                if can_batch:
                    s0 = specs[0]
                    cnt = s0.n * s0.k
                    shp = (s0.n, s0.k) if s0.transpose_nk else (s0.k, s0.n)
                    clean_st = name[:-7] if name.endswith(".weight") else name
                    fb_st = (clean_st,)
                    h_shared_gu = (
                        resolve_stacked_gate_up_hessian(cache, name, specs)
                        if hasattr(quantizer._lib, "tf_exl3_prepare_hessian")
                        and hasattr(quantizer._lib, "tf_exl3_quantize_batch_prepared_v3")
                        else None
                    )
                    if h_shared_gu is not None:
                        ref_w0 = _np.frombuffer(reader.read_slice_f32_bytes(name, 0, cnt), dtype="<f4").reshape(shp).copy()
                        h_gu_f32 = _np.ascontiguousarray(h_shared_gu, dtype=_np.float32)
                        with quantizer.prepare_hessian(
                            h_gu_f32, s0.k, ref_weight=ref_w0, bits=plan[s0.name], codebook=codebook,
                            transpose_nk=s0.transpose_nk, out_scales=out_scales, damp=damp, seed=seed,
                            suh_alpha=suh_alpha, intra_tile_weights=intra_tile_weights,
                            block_actorder=block_actorder,
                        ) as prep_gu:
                            for b0 in range(0, len(specs), batch_experts):
                                chunk = specs[b0 : b0 + batch_experts]
                                ws_orig = [
                                    _np.frombuffer(reader.read_slice_f32_bytes(name, (b0 + i) * cnt, cnt), dtype="<f4").reshape(shp).copy()
                                    for i in range(len(chunk))
                                ]
                                ws_q = [
                                    apply_qep_weight(w, s0.transpose_nk, h_shared_gu, cache, sp.prefix, qep_alpha, qep_damp, fb_st)
                                    for w, sp in zip(ws_orig, chunk)
                                ]
                                auxs = [_load_postproc_aux(sp.prefix, f"{sp.prefix}.bias" in reader.tensors, fb_st) for sp in chunk]
                                qts = quantizer.quantize_batch_prepared(
                                    prep_gu, ws_q, bits=plan[s0.name], codebook=codebook,
                                    transpose_nk=s0.transpose_nk, out_scales=out_scales, refit_svh=refit_svh,
                                    damp=damp, seed=seed + b0, fast_sram=fast_sram,
                                    return_weight_q=any(a[2] for a in auxs), refine_pass=refine_pass,
                                    per_group_g=per_group_g, intra_tile_weights=intra_tile_weights,
                                    block_actorder=block_actorder,
                                )
                                for sp, qt, w_o, (mx, xa, need_wq) in zip(chunk, qts, ws_orig, auxs):
                                    b_ov, extra = (
                                        postprocess_quantized_layer(
                                            qt, w_o, s0.transpose_nk, _read_bias_f32(sp.prefix), mx, xa,
                                            absorb_bias, finetune_scales, finetune_steps,
                                        )
                                        if need_wq else (None, {})
                                    )
                                    extra["shared_hessian"] = True
                                    extra["prepared_batch"] = True
                                    _record_and_emit(sp.prefix, plan[sp.name], qt, bias_override_f32=b_ov, extra_report=extra)
                        continue
                    for b0 in range(0, len(specs), batch_experts):
                        chunk = specs[b0 : b0 + batch_experts]
                        ws_orig = [
                            _np.frombuffer(reader.read_slice_f32_bytes(name, (b0 + i) * cnt, cnt), dtype="<f4").reshape(shp).copy()
                            for i in range(len(chunk))
                        ]
                        hs_loaded = [cache.load(sp.prefix) if cache is not None else None for sp in chunk]
                        hs_raw = [h[0] if h is not None else None for h in hs_loaded]
                        ws_q = [
                            apply_qep_weight(w, s0.transpose_nk, h_r, cache, sp.prefix, qep_alpha, qep_damp)
                            for w, h_r, sp in zip(ws_orig, hs_raw, chunk)
                        ]
                        hs = [_np.ascontiguousarray(h[0], dtype=_np.float32) for h in hs_loaded] if all(h is not None for h in hs_loaded) else None
                        auxs = [_load_postproc_aux(sp.prefix, f"{sp.prefix}.bias" in reader.tensors) for sp in chunk]
                        qts = quantizer.quantize_batch(
                            ws_q, hessians=hs, bits=plan[s0.name], codebook=codebook, transpose_nk=s0.transpose_nk,
                            out_scales=out_scales, refit_svh=refit_svh, damp=damp, seed=seed + b0,
                            fast_sram=fast_sram, return_weight_q=any(a[2] for a in auxs), refine_pass=refine_pass,
                            suh_alpha=suh_alpha, per_group_g=per_group_g, intra_tile_weights=intra_tile_weights,
                            block_actorder=block_actorder,
                        )
                        for sp, qt, w_o, (mx, xa, need_wq) in zip(chunk, qts, ws_orig, auxs):
                            b_ov, extra = (
                                postprocess_quantized_layer(
                                    qt, w_o, s0.transpose_nk, _read_bias_f32(sp.prefix), mx, xa,
                                    absorb_bias, finetune_scales, finetune_steps,
                                )
                                if need_wq else (None, {})
                            )
                            _record_and_emit(sp.prefix, plan[sp.name], qt, bias_override_f32=b_ov, extra_report=extra)
                    continue
                for idx, spec in enumerate(specs):
                    count = spec.n * spec.k
                    shp = (spec.n, spec.k) if spec.transpose_nk else (spec.k, spec.n)
                    _quant_and_emit(
                        quantizer, spec.prefix, plan[spec.name], shp,
                        lambda n=name, off=idx * count, cnt=count: reader.read_slice_f32_bytes(n, off, cnt),
                        transpose_nk=spec.transpose_nk,
                    )
                continue
            if name not in plan:
                if name in block_ft_overrides["params"] and _np is not None:
                    arr_f32 = _np.ascontiguousarray(block_ft_overrides["params"][name], dtype=_np.float32)
                    dt_u = meta.dtype.upper()
                    if dt_u == "F16":
                        raw_p = arr_f32.astype("<f2").tobytes()
                    elif dt_u == "BF16":
                        raw_p = (arr_f32.view("<u4") >> 16).astype("<u2").tobytes()
                    else:
                        raw_p = arr_f32.astype("<f4").tobytes()
                    writer.add_tensor(name, meta.dtype, meta.shape, raw_p)
                else:
                    writer.add_tensor(name, meta.dtype, meta.shape, reader.read_bytes(name))
                continue
            gk = sibling_group_key(name, meta.shape[1])
            if gk is not None and len(sibling_groups.get(gk, ())) >= 2:
                if _try_quant_sibling_group(quantizer, gk, sibling_groups[gk], processed_names):
                    continue
            _quant_and_emit(
                quantizer, name[:-7], plan[name], (meta.shape[0], meta.shape[1]),
                lambda n=name: reader.read_f32_bytes(n),
            )
            processed_names.add(name)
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for model conversion."""
    args = build_arg_parser().parse_args(argv)
    convert_model(
        model_dir=args.model, out_dir=args.out, bpw=args.bpw, codebook=args.codebook, backend=args.backend,
        calib_file=args.calib_file, hessian_cache=args.hessian_cache, calib_samples=args.calib_samples,
        calib_seq_len=args.calib_seq_len, head_bits=args.head_bits, attn_bits=args.attn_bits,
        mamba_bits=args.mamba_bits, mlp_bits=args.mlp_bits, expert_bits=args.expert_bits,
        rules=[parse_rule_spec(r) for r in args.rule],
        target_bpw=args.target_bpw, out_scales=not args.no_out_scales, refit_svh=not args.no_refit,
        damp=args.damp, seed=args.seed, workspace_mib=args.workspace_mib, shard_gib=args.shard_gib,
        resume=args.resume, quantize_head=not args.no_quantize_head, max_experts=args.max_experts,
        fast_sram=args.fast, suh_alpha=args.suh_alpha, svh_gamma=args.svh_gamma, refine_pass=args.refine_pass,
        per_group_g=args.per_group_g, intra_tile_weights=args.intra_tile_weights, block_actorder=args.block_actorder,
        auto_codebook=args.auto_codebook, fisher_json=args.fisher_json, fisher_safetensors=args.fisher_safetensors,
        empirical_bpw=args.empirical_bpw, homogeneous_moe=args.homogeneous_moe, probe_experts=args.probe_experts,
        batch_experts=args.batch_experts, lib_path=args.lib, post_check=args.post_check, verbose=not args.quiet,
        sequential_qep=args.sequential_qep, qep_alpha=args.qep_alpha, qep_damp=args.qep_damp,
        absorb_bias=args.absorb_bias, finetune_scales=args.finetune_scales, finetune_steps=args.finetune_steps,
        block_finetune=args.block_finetune, block_finetune_steps=args.block_finetune_steps,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
