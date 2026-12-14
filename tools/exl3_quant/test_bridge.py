"""Python 3.9+ unittest suite for tools/exl3_quant (budget, calibrate, safetensors, live ctypes)."""
from __future__ import annotations

import array
import ctypes
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.bridge import (
    CODEBOOK_MARKERS,
    Exl3MetalQuantizer,
    QuantStats,
    QuantizedTensor,
    TfExl3Options,
    TfExl3Result,
    _extract_array_2d,
    bits_to_halves,
    find_library,
)
from tools.exl3_quant.budget import (
    BitBudgetPlanner, LayerSpec, bit_histogram, classify_layer, effective_bpw,
    is_quantizable_tensor, is_stacked_expert_tensor, parse_rule_spec, unpack_stacked_expert_specs,
)
from tools.exl3_quant.calibrate import (
    CalibrationConfig,
    CalibrationRunner,
    HessianAccumulator,
    HessianCache,
    detect_backend,
    load_calibration_tokens,
)
from tools.exl3_quant.convert import (
    SafetensorsReader,
    ShardedSafetensorsWriter,
    _load_resume_entry,
    _save_resume_entry,
    build_arg_parser,
    build_quantization_config,
    convert_model,
    decode_to_f32_bytes,
    emit_exl3_layer,
    encode_to_f16_bytes,
    write_updated_config,
)


def _dylib_available() -> bool:
    try:
        find_library()
        return True
    except FileNotFoundError:
        return False


def _f32_to_bf16_bytes(values: list[float]) -> bytes:
    raw = struct.pack(f"<{len(values)}f", *values)
    out = bytearray(len(values) * 2)
    out[0::2] = raw[2::4]
    out[1::2] = raw[3::4]
    return bytes(out)


class TestCAbiLayout(unittest.TestCase):
    """Verify ctypes struct sizes and offsets match zig/src/core/exl3_quant/c_api.zig."""

    def test_struct_sizes_and_offsets(self) -> None:
        self.assertEqual(ctypes.sizeof(TfExl3Options), 32)
        self.assertEqual(TfExl3Options.halves.offset, 0)
        self.assertEqual(TfExl3Options.codebook.offset, 2)
        self.assertEqual(TfExl3Options.transpose_nk.offset, 3)
        self.assertEqual(TfExl3Options.out_scales.offset, 4)
        self.assertEqual(TfExl3Options.refit_svh.offset, 5)
        self.assertEqual(TfExl3Options.reserved.offset, 6)
        self.assertEqual(TfExl3Options.tile_batch.offset, 8)
        self.assertEqual(TfExl3Options.workspace_mib.offset, 12)
        self.assertEqual(TfExl3Options.seed.offset, 16)
        self.assertEqual(TfExl3Options.damp.offset, 24)

        self.assertEqual(ctypes.sizeof(TfExl3Result), 104)
        self.assertEqual(TfExl3Result.trellis.offset, 0)
        self.assertEqual(TfExl3Result.suh.offset, 8)
        self.assertEqual(TfExl3Result.svh.offset, 16)
        self.assertEqual(TfExl3Result.trellis_len.offset, 24)
        self.assertEqual(TfExl3Result.k_orig.offset, 32)
        self.assertEqual(TfExl3Result.n_orig.offset, 40)
        self.assertEqual(TfExl3Result.k_pad.offset, 48)
        self.assertEqual(TfExl3Result.n_pad.offset, 56)
        self.assertEqual(TfExl3Result.rel_err.offset, 64)
        self.assertEqual(TfExl3Result.proxy_err.offset, 72)
        self.assertEqual(TfExl3Result.snr_db.offset, 80)
        self.assertEqual(TfExl3Result.damp_used.offset, 88)
        self.assertEqual(TfExl3Result.halves.offset, 96)
        self.assertEqual(TfExl3Result.codebook.offset, 98)
        self.assertEqual(TfExl3Result.data_free.offset, 99)
        self.assertEqual(TfExl3Result.reserved.offset, 100)

    def test_bits_to_halves_validation(self) -> None:
        self.assertEqual(bits_to_halves(4.0, "mul1"), 8)
        self.assertEqual(bits_to_halves(2.5, "mul1"), 5)
        self.assertEqual(bits_to_halves(3.5, "mul1"), 7)
        self.assertEqual(bits_to_halves(6.0, "mcg"), 12)
        self.assertEqual(bits_to_halves(8.0, "inst3"), 16)
        with self.assertRaises(ValueError):
            bits_to_halves(3.5, "mcg")
        with self.assertRaises(ValueError):
            bits_to_halves(4.5, "mul1")
        with self.assertRaises(ValueError):
            bits_to_halves(9.0, "mul1")

    def test_extract_array_2d_buffer_variants(self) -> None:
        # Include 0.0 (all NUL bytes) to verify bytes path does not truncate on NUL.
        vals = [0.0, 1.5, -2.25, 4.0]
        raw_f32 = struct.pack("<4f", *vals)
        for src, shp in (
            (raw_f32, (2, 2)),
            (bytearray(raw_f32), (2, 2)),
            (memoryview(raw_f32), (2, 2)),
            (array.array("f", vals), (2, 2)),
            ([[0.0, 1.5], [-2.25, 4.0]], None),
        ):
            ptr, got_shape, _keep = _extract_array_2d(src, "f", shp)
            self.assertEqual(got_shape, (2, 2))
            read_back = [ptr[i] for i in range(4)]
            self.assertEqual(read_back, vals)

    def test_alpha_gamma_validation_and_missing_sens_symbol(self) -> None:
        class _DummyLib:
            def tf_exl3_ctx_destroy(self, _ctx: ctypes.c_void_p) -> None:
                pass

        q = object.__new__(Exl3MetalQuantizer)
        q._ctx = 1
        q._lib = _DummyLib()
        try:
            w = array.array("f", [0.01] * (128 * 128))
            with self.assertRaises(ValueError):
                q.quantize_layer(w, shape=(128, 128), suh_alpha=-0.05)
            with self.assertRaises(ValueError):
                q.quantize_layer(w, shape=(128, 128), svh_gamma=0.6)
            with self.assertRaises(RuntimeError):
                q.quantize_layer(w, shape=(128, 128), out_sens=[1.0] * 128, svh_gamma=0.15)
        finally:
            q._ctx = None


class TestBitBudgetPlanner(unittest.TestCase):
    """Test uniform, role/regex rule, and target-bpw proxy-error bit allocation."""

    def setUp(self) -> None:
        self.layers = [
            LayerSpec("model.layers.0.self_attn.q_proj.weight", k=512, n=512),
            LayerSpec("model.layers.0.mlp.gate_proj.weight", k=512, n=1024),
            LayerSpec("model.layers.0.mlp.experts.0.down_proj.weight", k=1024, n=512),
            LayerSpec("model.layers.0.mlp.experts.1.down_proj.weight", k=1024, n=512),
            LayerSpec("lm_head.weight", k=512, n=1024),
        ]

    def test_classification_and_filtering(self) -> None:
        self.assertEqual(classify_layer("lm_head.weight"), "head")
        self.assertEqual(classify_layer("model.layers.0.self_attn.q_proj.weight"), "attn")
        self.assertEqual(classify_layer("model.layers.0.mlp.gate_proj.weight"), "mlp")
        self.assertEqual(classify_layer("model.layers.0.mlp.experts.3.down_proj.weight"), "expert")
        self.assertTrue(is_quantizable_tensor("model.layers.0.self_attn.o_proj.weight", (512, 512)))
        self.assertFalse(is_quantizable_tensor("model.embed_tokens.weight", (32000, 512)))
        self.assertFalse(is_quantizable_tensor("model.layers.0.input_layernorm.weight", (512,)))
        self.assertFalse(is_quantizable_tensor("model.layers.0.mlp.gate.weight", (8, 512)))
        self.assertFalse(is_quantizable_tensor("vision_model.encoder.layers.0.fc1.weight", (512, 512)))
        self.assertFalse(is_quantizable_tensor("lm_head.weight", (32000, 512), include_head=False))

    def test_qwen4_skips_min_dim_and_stacked_experts(self) -> None:
        skipped = (
            "model.ngram_embedding.weight", "model.ple_embedding.weight",
            "model.layers.0.mlp.shared_expert_gate.weight", "model.layers.0.hyper_connection.weight",
            "model.layers.0.block_inject_weight.weight", "model.layers.0.input_mix_weight.weight",
            "model.layers.0.linear_attn.in_proj_a.weight", "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.indexer.wk.weight", "visual.patch_embed.proj.weight", "model.pos_embed.weight",
            "model.layers.0.mlp.gate.weight",
        )
        for name in skipped:
            self.assertFalse(is_quantizable_tensor(name, (512, 512)), f"should skip {name}")
        self.assertFalse(is_quantizable_tensor("model.layers.0.self_attn.q_proj.weight", (32, 512)))
        self.assertFalse(is_quantizable_tensor("model.layers.0.self_attn.q_proj.weight", (512, 63)))
        self.assertTrue(is_quantizable_tensor("model.layers.0.self_attn.q_proj.weight", (64, 64)))

        gu = "model.layers.0.mlp.experts.gate_up_proj"
        dn = "model.layers.0.mlp.experts.down_proj.weight"
        self.assertTrue(is_stacked_expert_tensor(gu, (4, 256, 128)))
        self.assertTrue(is_stacked_expert_tensor(dn, (4, 128, 128)))
        self.assertFalse(is_stacked_expert_tensor(gu, (4, 127, 128)))
        self.assertFalse(is_stacked_expert_tensor(gu, (4, 64, 128)))
        gu_specs = unpack_stacked_expert_specs(gu, (4, 256, 128), max_experts=2)
        self.assertEqual([s.name for s in gu_specs], [
            "model.layers.0.mlp.experts.0.gate_proj.weight", "model.layers.0.mlp.experts.0.up_proj.weight",
            "model.layers.0.mlp.experts.1.gate_proj.weight", "model.layers.0.mlp.experts.1.up_proj.weight",
        ])
        self.assertTrue(all(s.role == "expert" and (s.k, s.n) == (128, 128) for s in gu_specs))
        dn_specs = unpack_stacked_expert_specs(dn, (4, 128, 128), max_experts=2)
        self.assertEqual([s.name for s in dn_specs], [
            "model.layers.0.mlp.experts.0.down_proj.weight", "model.layers.0.mlp.experts.1.down_proj.weight",
        ])

    def test_pattern_and_role_overrides(self) -> None:
        planner = BitBudgetPlanner(
            default_bpw=4.0,
            codebook="mul1",
            head_bits=6.0,
            attn_bits=4.0,
            mlp_bits=3.5,
            expert_bits=2.5,
            rules=[parse_rule_spec(r"experts\.1\.=3.0")],
        )
        plan = planner.plan(self.layers)
        self.assertEqual(plan["lm_head.weight"], 6.0)
        self.assertEqual(plan["model.layers.0.self_attn.q_proj.weight"], 4.0)
        self.assertEqual(plan["model.layers.0.mlp.gate_proj.weight"], 3.5)
        self.assertEqual(plan["model.layers.0.mlp.experts.0.down_proj.weight"], 2.5)
        self.assertEqual(plan["model.layers.0.mlp.experts.1.down_proj.weight"], 3.0)
        hist = bit_histogram(plan)
        self.assertEqual(hist[6.0], 1)
        self.assertEqual(hist[2.5], 1)

    def test_target_bpw_optimizer_respects_measured_proxy_errors(self) -> None:
        sensitive = LayerSpec(
            "model.layers.0.self_attn.q_proj.weight",
            k=256,
            n=256,
            proxy_errors={2.0: 0.40, 2.5: 0.25, 3.0: 0.14, 3.5: 0.08, 4.0: 0.04, 5.0: 0.02, 6.0: 0.01, 8.0: 0.002},
        )
        tolerant = LayerSpec(
            "model.layers.0.mlp.experts.0.up_proj.weight",
            k=256,
            n=256,
            proxy_errors={2.0: 0.03, 2.5: 0.025, 3.0: 0.02, 3.5: 0.015, 4.0: 0.01, 5.0: 0.008, 6.0: 0.005, 8.0: 0.001},
        )
        planner = BitBudgetPlanner(codebook="mul1", target_bpw=3.5)
        plan = planner.plan([sensitive, tolerant])
        avg = effective_bpw([sensitive, tolerant], plan)
        self.assertLessEqual(avg, 3.5 + 1e-6)
        self.assertGreaterEqual(avg, 3.25)
        self.assertGreater(plan[sensitive.name], plan[tolerant.name])

    def test_mtp_tensors_skipped_for_drafting(self) -> None:
        self.assertFalse(is_quantizable_tensor("mtp.fc_embedding.weight", (2048, 2048)))
        self.assertFalse(is_quantizable_tensor("mtp.layers.0.self_attn.o_proj.weight", (2048, 4096)))
        self.assertFalse(is_stacked_expert_tensor("mtp.layers.0.mlp.experts.gate_up_proj", (256, 1024, 2048)))
        self.assertTrue(is_stacked_expert_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj", (256, 1024, 2048)))


class TestSafetensorsAndConfig(unittest.TestCase):
    """Test pure-Python safetensors sharding, dtype conversion, EXL3 naming, and config.json."""

    def test_dtype_roundtrips(self) -> None:
        vals = [0.0, 1.0, -2.5, 3.25, 0.125, -0.75]
        bf16 = _f32_to_bf16_bytes(vals)
        f32_from_bf16 = struct.unpack(f"<{len(vals)}f", decode_to_f32_bytes(bf16, "BF16"))
        for got, want in zip(f32_from_bf16, vals):
            self.assertAlmostEqual(got, want, places=2)
        f16_padded = encode_to_f16_bytes(bf16, "BF16", pad_len=8)
        self.assertEqual(len(f16_padded), 16)
        unpacked_f16 = struct.unpack("<8e", f16_padded)
        self.assertAlmostEqual(unpacked_f16[2], -2.5, places=2)
        self.assertEqual(unpacked_f16[6], 0.0)
        self.assertEqual(unpacked_f16[7], 0.0)

    def test_sharded_writer_and_exl3_emission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            # Force multi-shard by using a tiny shard cap (~2 KiB).
            writer = ShardedSafetensorsWriter(out_dir, shard_gib=2048.0 / (1024**3))
            stats = QuantStats(128, 128, 128, 128, 0.01, 0.01, 40.0, 0.01, True)
            qt_mul1 = QuantizedTensor(
                trellis=b"",
                suh=b"",
                svh=b"",
                k=128,
                n=128,
                codebook="mul1",
                stats=stats,
                halves=8,
                trellis_bytes=b"\x01\x00" * (8 * 8 * 64),
                suh_bytes=struct.pack("<128e", *([1.0] * 128)),
                svh_bytes=struct.pack("<128e", *([1.0] * 128)),
            )
            emit_exl3_layer(writer, "model.layers.0.self_attn.q_proj", qt_mul1, bias_f16=b"\x00\x00" * 128)
            qt_mcg = QuantizedTensor(
                trellis=b"",
                suh=b"",
                svh=b"",
                k=128,
                n=128,
                codebook="mcg",
                stats=stats,
                halves=6,
                trellis_bytes=b"\x02\x00" * (8 * 8 * 48),
                suh_bytes=struct.pack("<128e", *([1.0] * 128)),
                svh_bytes=struct.pack("<128e", *([1.0] * 128)),
            )
            emit_exl3_layer(writer, "model.layers.0.self_attn.k_proj", qt_mcg)
            shards = writer.finalize()
            self.assertGreaterEqual(len(shards), 2)
            idx_path = out_dir / "model.safetensors.index.json"
            self.assertTrue(idx_path.is_file())
            reader = SafetensorsReader(out_dir)
            self.assertEqual(reader.tensors["model.layers.0.self_attn.q_proj.trellis"].dtype, "I16")
            self.assertEqual(reader.tensors["model.layers.0.self_attn.q_proj.trellis"].shape, (8, 8, 64))
            self.assertEqual(reader.tensors["model.layers.0.self_attn.q_proj.suh"].dtype, "F16")
            self.assertEqual(reader.tensors["model.layers.0.self_attn.q_proj.svh"].dtype, "F16")
            self.assertEqual(reader.tensors["model.layers.0.self_attn.q_proj.bias"].shape, (128,))
            mul1_magic = struct.unpack("<I", reader.read_bytes("model.layers.0.self_attn.q_proj.mul1"))[0]
            self.assertEqual(mul1_magic, CODEBOOK_MARKERS["mul1"][1])
            mcg_magic = struct.unpack("<I", reader.read_bytes("model.layers.0.self_attn.k_proj.mcg"))[0]
            self.assertEqual(mcg_magic, CODEBOOK_MARKERS["mcg"][1])

            src_dir = Path(tmp) / "src"
            src_dir.mkdir()
            (src_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128}))
            qcfg = build_quantization_config(bits=3.5, codebook="mul1", out_scales=True, head_bits=6.0)
            cfg_path = write_updated_config(src_dir, out_dir, qcfg)
            saved = json.loads(cfg_path.read_text())
            self.assertEqual(saved["model_type"], "llama")
            self.assertEqual(saved["quantization_config"]["quant_method"], "exl3")
            self.assertEqual(saved["quantization_config"]["bits"], 3.5)
            self.assertEqual(saved["quantization_config"]["head_bits"], 6.0)
            self.assertEqual(saved["quantization_config"]["codebook"], "mul1")

    def test_resume_cache_and_cli_parser(self) -> None:
        args = build_arg_parser().parse_args([
            "model_dir", "--out", "out_dir", "--bpw", "3.5", "--head-bits", "6",
            "--rule", "q_proj=4", "--resume", "--fast", "--max-experts", "4",
        ])
        self.assertEqual((args.bpw, args.head_bits, args.rule, args.max_experts), (3.5, 6.0, ["q_proj=4"], 4))
        self.assertTrue(args.resume and args.fast)
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / ".exl3_resume"
            stats = QuantStats(128, 128, 128, 128, 0.01, 0.01, 40.0, 0.01, True)
            qt = QuantizedTensor(
                trellis=b"", suh=b"", svh=b"", k=128, n=128, codebook="mul1", stats=stats, halves=7,
                trellis_bytes=b"\x03\x00" * (8 * 8 * 56), suh_bytes=b"\x00\x3c" * 128, svh_bytes=b"\x00\x3c" * 128,
            )
            _save_resume_entry(rdir, "model.layers.0.mlp.down_proj", qt)
            loaded = _load_resume_entry(rdir, "model.layers.0.mlp.down_proj", 7, "mul1")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.trellis_bytes, qt.trellis_bytes)
            self.assertIsNone(_load_resume_entry(rdir, "model.layers.0.mlp.down_proj", 8, "mul1"))


class TestCalibration(unittest.TestCase):
    """Test FP64 Hessian accumulation, resumable on-disk cache, and offline token loaders."""

    def test_hessian_accumulator_exact(self) -> None:
        acc = HessianAccumulator(k=3)
        batch1 = [[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]]
        batch2 = [[2.0, -1.0, 0.5]]
        acc.update(batch1)
        acc.update(batch2)
        self.assertEqual(acc.n_samples, 3)
        raw = acc.finalize_bytes()
        vals = struct.unpack("<9d", raw)
        # Expected H = (X^T X) / 3 for rows (1,2,-1), (0,1,3), (2,-1,0.5).
        expected = [
            (1.0 + 0.0 + 4.0) / 3.0,
            (2.0 + 0.0 - 2.0) / 3.0,
            (-1.0 + 0.0 + 1.0) / 3.0,
            (2.0 + 0.0 - 2.0) / 3.0,
            (4.0 + 1.0 + 1.0) / 3.0,
            (-2.0 + 3.0 - 0.5) / 3.0,
            (-1.0 + 0.0 + 1.0) / 3.0,
            (-2.0 + 3.0 - 0.5) / 3.0,
            (1.0 + 9.0 + 0.25) / 3.0,
        ]
        for got, want in zip(vals, expected):
            self.assertAlmostEqual(got, want, places=12)

    def test_hessian_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = HessianCache(tmp)
            name = "model.layers.0.self_attn.q_proj"
            self.assertFalse(cache.has(name))
            raw = struct.pack("<4d", 2.0, 0.5, 0.5, 3.0)
            cache.save(name, raw, k=2, n_samples=16)
            self.assertTrue(cache.has(name))
            loaded = cache.load(name)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            mat, k, n_samples = loaded
            self.assertEqual(k, 2)
            self.assertEqual(n_samples, 16)
            got_bytes = mat.tobytes() if hasattr(mat, "tobytes") else bytes(mat)
            self.assertEqual(got_bytes, raw)

    def test_offline_token_loaders_and_none_backend(self) -> None:
        self.assertEqual(detect_backend("none"), "none")
        runner = CalibrationRunner(CalibrationConfig(backend="none"))
        self.assertEqual(runner.backend_name, "none")
        syn = load_calibration_tokens(None, num_samples=4, seq_len=16, vocab_size=1000, seed=7)
        self.assertEqual(len(syn), 4)
        self.assertEqual(len(syn[0]), 16)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "calib.txt"
            tpath.write_text("TensorFold EXL3 offline calibration corpus text sample.\n" * 8, encoding="utf-8")
            txt_seqs = load_calibration_tokens(tpath, num_samples=3, seq_len=12, vocab_size=1024)
            self.assertEqual(len(txt_seqs), 3)
            self.assertEqual(len(txt_seqs[0]), 12)

            jpath = Path(tmp) / "calib.jsonl"
            jpath.write_text('{"input_ids": [1, 2, 3, 4]}\n{"tokens": [5, 6, 7, 8]}\n', encoding="utf-8")
            j_seqs = load_calibration_tokens(jpath, num_samples=4, seq_len=4, vocab_size=100)
            self.assertEqual(j_seqs, [[1, 2, 3, 4], [5, 6, 7, 8]])

            bpath = Path(tmp) / "calib.bin"
            bpath.write_bytes(struct.pack("<16I", *range(16)))
            b_seqs = load_calibration_tokens(bpath, num_samples=2, seq_len=8, vocab_size=100)
            self.assertEqual(b_seqs, [list(range(8)), list(range(8, 16))])



if __name__ == "__main__":
    unittest.main()
