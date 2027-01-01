"""Tests for the interactive hardware estimator, backend support matrix, and memory admission math."""

from __future__ import annotations

import importlib
import json
import shlex
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_estimator():
    """Import tensorfold_web.hardware_estimator inside tests for clean fail-before verification."""
    return importlib.import_module("tensorfold_web.hardware_estimator")


def test_presets_cover_all_shipped_real_world_hardware_profiles():
    mod = _load_estimator()
    preset_ids = {preset.id for preset in mod.HARDWARE_PRESETS}
    expected = {
        "apple-laptop-16gb",
        "mac-mini-m6-24gb",
        "mac-m5-max-64gb",
        "mac-m5-max-128gb",
        "mac-m5-ultra-256gb",
        "mac-m3-ultra-512gb",
        "rtx-4090-24gb",
        "rtx-5090-32gb",
        "dgx-spark-1x-128gb",
        "dgx-spark-2x-256gb",
        "radeon-32gb-rocm",
    }
    assert expected.issubset(preset_ids)
    assert len(mod.HARDWARE_PRESETS) >= 10

    for preset in mod.HARDWARE_PRESETS:
        report = mod.estimate_preset(preset.id)
        assert report.hardware.preset_id == preset.id
        assert report.hardware.estimation_basis == "capacity_estimate"
        assert report.recommended is not None
        assert report.recommended.fit_level in {"fits_easily", "tight"}
        parsed = json.loads(report.to_json())
        assert parsed["hardware"]["preset_id"] == preset.id


def test_authentic_backend_matrix_never_recommends_unsupported_models():
    mod = _load_estimator()

    rocm = mod.estimate_preset("radeon-32gb-rocm")
    gemma_on_hip = [item for item in rocm.ranked if item.family == "gemma4"]
    assert gemma_on_hip
    assert all(item.fit_level == "incompatible" for item in gemma_on_hip)
    assert rocm.recommended is not None and rocm.recommended.family != "gemma4"
    assert all(item.family != "gemma4" for item in rocm.fitting)

    vulkan = mod.estimate_hardware(backend="vulkan", memory_gb=32, gpu_count=1, context_tokens=7168)
    assert [item.model_id for item in vulkan.fitting] == ["mlx-community/Qwen3.5-2B-MLX-4bit"]
    non_vk = [item for item in vulkan.ranked if item.model_id != "mlx-community/Qwen3.5-2B-MLX-4bit"]
    assert all(item.fit_level == "incompatible" for item in non_vk)

    cpu = mod.estimate_hardware(backend="cpu", memory_gb=64, gpu_count=1, context_tokens=8192)
    assert [item.model_id for item in cpu.fitting] == ["mlx-community/Qwen3.5-2B-MLX-4bit"]
    non_cpu = [item for item in cpu.ranked if item.model_id != "mlx-community/Qwen3.5-2B-MLX-4bit"]
    assert all(item.fit_level == "incompatible" for item in non_cpu)

    hip_zig = (REPO_ROOT / "zig/src/native/hip.zig").read_text(encoding="utf-8")
    vulkan_zig = (REPO_ROOT / "zig/src/native/vulkan.zig").read_text(encoding="utf-8")
    assert "gemma4" not in hip_zig
    assert '"qwen3_5"' in vulkan_zig


def test_always_emits_explicit_context_flag_including_default_8192():
    mod = _load_estimator()
    for preset_id in ("apple-laptop-16gb", "rtx-4090-24gb", "radeon-32gb-rocm"):
        report = mod.estimate_preset(preset_id)
        assert report.recommended is not None
        tokens = shlex.split(report.recommended.serve_command)
        assert "--context" in tokens
        ctx_val = tokens[tokens.index("--context") + 1]
        assert int(ctx_val) == report.recommended.effective_context_tokens == 8192


def test_vulkan_respects_8192_sdpa_ceiling_and_discloses_reduction():
    mod = _load_estimator()
    vk_state = (REPO_ROOT / "zig/src/families/qwen3_5/backend/vulkan/state.zig").read_text(encoding="utf-8")
    assert "pub const max_capacity: usize = 8192;" in vk_state

    at_cap = mod.estimate_hardware(backend="vulkan", memory_gb=32, gpu_count=1, context_tokens=8192)
    q_at = at_cap.fitting[0]
    assert q_at.effective_context_tokens == 8192
    assert q_at.context_capped is False
    assert shlex.split(q_at.serve_command)[-2:] == ["--context", "8192"]

    for over_cap in (8193, 12288, 16384):
        over = mod.estimate_hardware(backend="vulkan", memory_gb=32, gpu_count=1, context_tokens=over_cap)
        q_over = over.fitting[0]
        assert q_over.effective_context_tokens == 8192
        assert q_over.context_capped is True
        assert "--context 8192" in q_over.serve_command
        assert f"--context {over_cap}" not in q_over.serve_command
        assert "8,192" in q_over.fit_reason or "8192" in q_over.fit_reason
        assert any("8,192" in note or "8192" in note for note in over.notices)


def test_metal_does_not_pool_multiple_devices_into_single_device_fit():
    mod = _load_estimator()
    two_macs = mod.estimate_hardware(backend="metal", memory_gb=16, gpu_count=2, context_tokens=8192)
    assert two_macs.hardware.effective_gpu_count == 1
    assert abs(two_macs.hardware.per_device_usable_gb - (16.0 * 2.0 / 3.0 - 2.0)) < 0.05
    assert two_macs.hardware.gpu_limit_gb == two_macs.hardware.per_device_usable_gb
    q27 = next(item for item in two_macs.ranked if item.model_id == "TensorFold/Qwen3.8-27B-MLX-4bit")
    assert q27.fit_level == "needs_more_memory"
    assert "--tp" not in q27.serve_command
    assert any("single" in note.lower() or "one" in note.lower() for note in two_macs.notices)


def test_cuda_and_hip_family_tp_topology_and_master_launch_contract():
    mod = _load_estimator()
    cuda_refusal = (REPO_ROOT / "zig/src/native/cuda_refusal.zig").read_text(encoding="utf-8")
    hip_zig = (REPO_ROOT / "zig/src/native/hip.zig").read_text(encoding="utf-8")
    assert "qwen35_plan_only" in cuda_refusal and "qwen35_moe_no_ranks" in cuda_refusal
    assert "--tp > 1 needs --master" in hip_zig

    two_16gb_cuda = mod.estimate_hardware(backend="cuda", memory_gb=16, gpu_count=2, context_tokens=8192)
    q27 = next(item for item in two_16gb_cuda.ranked if item.model_id == "TensorFold/Qwen3.8-27B-MLX-4bit")
    q36 = next(item for item in two_16gb_cuda.ranked if item.model_id == "TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP")
    assert q27.model_tp == 1 and q27.fit_level == "needs_more_memory"
    assert "--tp" not in q27.serve_command
    assert q36.model_tp == 1 and q36.fit_level == "needs_more_memory"
    assert "--tp" not in q36.serve_command

    nem = next(item for item in two_16gb_cuda.ranked if item.model_id == "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit")
    assert nem.model_tp == 2 and nem.fit_level == "fits_easily"
    assert nem.launch_mode == "multi_rank_template"
    assert "--tp 2" in nem.serve_command

    hip_tp2 = mod.estimate_hardware(backend="hip", memory_gb=32, gpu_count=2, context_tokens=8192)
    hip_nem = next(item for item in hip_tp2.ranked if item.family == "nemotron_h")
    assert hip_nem.model_tp == 2 and hip_nem.launch_mode == "multi_rank_template"
    tokens = shlex.split(hip_nem.serve_command)
    assert "--tp" in tokens and "--master" in tokens and "--rank" in tokens

    spark2 = mod.estimate_preset("dgx-spark-2x-256gb")
    glm = next(item for item in spark2.fitting if item.family == "glm5_next")
    assert glm.model_tp == 2 and glm.fit_level == "fits_easily"
    assert glm.launch_mode == "multi_rank_template"
    assert "--tp 2" in glm.serve_command


def test_backend_specific_admission_reserves_match_native_policies():
    mod = _load_estimator()
    cuda_mem = (REPO_ROOT / "zig/src/native/cuda_memory.zig").read_text(encoding="utf-8")
    cpu_admit = (REPO_ROOT / "zig/src/native/cpu_admit.zig").read_text(encoding="utf-8")
    assert "at_least = 1 << 30, .share = 32" in cuda_mem
    assert "at_least = 4 << 30, .share = 10" in cuda_mem
    assert "pub const SHARE_PERCENT: u64 = 70;" in cpu_admit

    cuda96 = mod.estimate_hardware(backend="cuda", memory_gb=96, gpu_count=1, context_tokens=8192)
    assert cuda96.hardware.per_device_reserve_gb == 3.0
    assert cuda96.hardware.per_device_usable_gb == 93.0

    spark2 = mod.estimate_preset("dgx-spark-2x-256gb")
    assert spark2.hardware.per_device_reserve_gb == 12.8
    assert spark2.hardware.per_device_usable_gb == 115.2
    assert spark2.hardware.gpu_limit_gb == 230.4

    cpu32 = mod.estimate_hardware(backend="cpu", memory_gb=32, gpu_count=1, context_tokens=8192)
    assert abs(cpu32.hardware.per_device_usable_gb - (32.0 * 0.70 - 2.0)) < 0.05

    air16 = mod.estimate_preset("apple-laptop-16gb")
    assert air16.hardware.per_device_reserve_gb == 2.0
    assert abs(air16.hardware.per_device_usable_gb - (16.0 * 2.0 / 3.0 - 2.0)) < 0.05


def test_backend_specific_qwen35_2b_fixed_state_separates_cpu_vulkan_and_other_backends():
    mod = _load_estimator()
    cfg_zig = (REPO_ROOT / "zig/src/families/qwen3_5/config.zig").read_text(encoding="utf-8")
    vk_state = (REPO_ROOT / "zig/src/families/qwen3_5/backend/vulkan/state.zig").read_text(encoding="utf-8")
    assert "pub const layers = 24;" in cfg_zig and "pub const kv_heads = 2;" in cfg_zig
    assert "s.gdn = try gpa.alloc(View, 2 * linear_layers);" in vk_state
    assert "s.conv = try gpa.alloc(View, 2 * linear_layers);" in vk_state

    cpu_rep = mod.estimate_hardware(backend="cpu", memory_gb=16, gpu_count=1, context_tokens=8192)
    q_cpu = cpu_rep.fitting[0]
    expected_cpu_fixed = round((248_320 * 2 + 18 * (16 * 128 * 128 * 4 + 3 * 6144 * 2)) / (1024**3), 4)
    assert q_cpu.cost_basis == "native_formula"
    assert q_cpu.context_kv_gb == round((8192 * 12_288) / (1024**3), 4)
    assert q_cpu.fixed_state_gb == expected_cpu_fixed

    vk_rep = mod.estimate_hardware(backend="vulkan", memory_gb=16, gpu_count=1, context_tokens=7168)
    q_vk = vk_rep.fitting[0]
    expected_vk_gdn = 2 * 18 * 16 * 128 * 128 * 4
    expected_vk_conv = 2 * (3 * (3 * 6144 * 4) + 15 * (3 * 6144 * 2))
    assert expected_vk_gdn == 37_748_736 and expected_vk_conv == 1_548_288
    expected_vk_fixed = round((expected_vk_gdn + expected_vk_conv) / (1024**3), 4)
    assert q_vk.cost_basis == "native_state_lower_bound"
    assert q_vk.context_kv_gb == round((7168 * 12_288) / (1024**3), 4)
    assert q_vk.fixed_state_gb == expected_vk_fixed
    assert q_vk.fixed_state_gb > q_cpu.fixed_state_gb
    assert "logits" in q_vk.fit_reason.lower() and "arena" in q_vk.fit_reason.lower()

    for backend in ("metal", "cuda", "hip"):
        rep = mod.estimate_hardware(backend=backend, memory_gb=24, gpu_count=1, context_tokens=8192)
        q_other = next(item for item in rep.ranked if item.model_id == "mlx-community/Qwen3.5-2B-MLX-4bit")
        assert q_other.cost_basis == "conservative_estimate"
        assert q_other.fixed_state_gb == 0.0

    caller_claim = mod.estimate_from_payload({
        "backend": "cuda",
        "memory_gb": 24,
        "catalog": [{"model_id": "custom/claim", "family": "nemotron_h", "resident_gb": 10.0,
                     "backends": ["cuda"], "cost_basis": "native_formula"}],
    })
    assert caller_claim.ranked[0].cost_basis == "conservative_estimate"


def test_caller_supplied_catalog_requires_pinned_trusted_checkpoint_for_cpu_vulkan():
    mod = _load_estimator()
    cfg_zig = (REPO_ROOT / "zig/src/families/qwen3_5/config.zig").read_text(encoding="utf-8")
    rules_zig = (REPO_ROOT / "zig/src/core/qwen35_rules.zig").read_text(encoding="utf-8")
    assert 'integer(o, "bits") != 4' in cfg_zig and 'string(rope, "rope_type", "default")' in cfg_zig
    assert '.key = "hidden_act"' in rules_zig and '.key = "attn_output_gate"' in rules_zig
    assert '.key = "attention_bias"' in rules_zig and '.key = "mamba_ssm_dtype"' in rules_zig

    bad_gemma_hip = [
        {
            "model_id": "custom/gemma-4-hip-claim",
            "name": "Gemma 4 Custom",
            "family": "gemma4",
            "quant_label": "TFQ 4-bit",
            "resident_gb": 12.0,
            "bytes_per_token": 32768,
            "max_context": 32768,
            "backends": ["hip"],
            "capability_rank": 90,
        }
    ]
    hip_rep = mod.estimate_from_payload({"backend": "hip", "memory_gb": 32, "catalog": bad_gemma_hip})
    assert hip_rep.recommended is None and hip_rep.ranked[0].fit_level == "incompatible"

    same_dims = {
        "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 24, "intermediate_size": 6144,
        "linear_num_key_heads": 16, "linear_num_value_heads": 16, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 256, "full_attention_interval": 4,
    }
    unverified_cases = [
        {"model_id": "custom/qwen3.5-small-unknown", "family": "qwen3_5", "quant_label": "TFQ 4-bit",
         "resident_gb": 1.8, "backends": ["cpu", "vulkan", "metal", "cuda", "hip"]},
        {"model_id": "custom/qwen3.5-missing-family", "quant_label": "TFQ 4-bit",
         "resident_gb": 1.6, "backends": ["cpu", "vulkan", "metal", "cuda"]},
        {"model_id": "custom/qwen3.5-same-dims-bad-activation", "family": "qwen3_5", "quant_label": "TFQ 4-bit",
         "verified_format": "mlx-q4g64", "verified_geometry": dict(same_dims),
         "hidden_act": "gelu", "resident_gb": 1.6, "backends": ["cpu", "vulkan", "metal"]},
        {"model_id": "custom/qwen3.5-same-dims-bad-rotary", "family": "qwen3_5", "quant_label": "TFQ 4-bit",
         "verified_format": "mlx-q4g64", "verified_geometry": dict(same_dims),
         "rope_theta": 10000, "resident_gb": 1.6, "backends": ["cpu", "vulkan"]},
        {"model_id": "custom/qwen3.5-same-dims-missing-rules", "family": "qwen3_5", "quant_label": "TFQ 4-bit",
         "verified_format": "mlx-q4g64", "verified_geometry": dict(same_dims),
         "resident_gb": 1.6, "backends": ["cpu", "vulkan"]},
        {"model_id": "mlx-community/Qwen3.5-2B-MLX-4bit", "family": "qwen3_5", "quant_label": "TFQ 4-bit",
         "resident_gb": 1.6, "backends": ["cpu", "vulkan"]},
        {"model_id": "mlx-community/Qwen3.5-2B-MLX-4bit", "revision": "deadbeef1234567890abcdef1234567890abcdef",
         "family": "qwen3_5", "quant_label": "TFQ 4-bit", "resident_gb": 1.6, "backends": ["cpu", "vulkan"]},
        {"model_id": "mlx-community/Qwen3.5-2B-MLX-4bit", "revision": "93760be4f1f69842a46bc13dbdc0f19e291392a3",
         "family": "qwen3_5", "has_drafter": True, "resident_gb": 1.6, "backends": ["cpu", "vulkan"]},
    ]
    for entry in unverified_cases:
        for backend in ("cpu", "vulkan"):
            rep = mod.estimate_from_payload({"backend": backend, "memory_gb": 32, "catalog": [entry]})
            assert rep.recommended is None, f"{entry['model_id']} should not be admitted on {backend}"
            assert rep.ranked[0].fit_level == "incompatible"

    missing_fam_metal = mod.estimate_from_payload({"backend": "metal", "memory_gb": 32, "catalog": [unverified_cases[1]]})
    assert missing_fam_metal.recommended is None and missing_fam_metal.ranked[0].fit_level == "incompatible"

    for backend in ("metal", "cuda", "hip"):
        fam_ok = mod.estimate_from_payload({"backend": backend, "memory_gb": 32, "catalog": [unverified_cases[0]]})
        assert fam_ok.recommended is not None and fam_ok.recommended.fit_level == "fits_easily"

    pinned_2b = {
        "model_id": "mlx-community/Qwen3.5-2B-MLX-4bit",
        "revision": "93760be4f1f69842a46bc13dbdc0f19e291392a3",
        "family": "qwen3_5",
        "quant_label": "TFQ 4-bit",
        "resident_gb": 1.6,
        "bytes_per_token": 12288,
        "max_context": 32768,
        "backends": ["cpu", "vulkan"],
    }
    for backend in ("cpu", "vulkan"):
        ok_rep = mod.estimate_from_payload({"backend": backend, "memory_gb": 32, "catalog": [pinned_2b]})
        assert ok_rep.recommended is not None and ok_rep.recommended.fit_level == "fits_easily"


def test_verified_cpu_vulkan_derives_native_kv_slope_and_resident_budget_across_catalog_paths():
    mod = _load_estimator()
    pinned_id = "mlx-community/Qwen3.5-2B-MLX-4bit"
    pinned_rev = "93760be4f1f69842a46bc13dbdc0f19e291392a3"
    expected_cpu_kv = round((32_768 * 12_288) / (1024**3), 4)
    expected_cpu_fixed = round((248_320 * 2 + 18 * (16 * 128 * 128 * 4 + 3 * 6144 * 2)) / (1024**3), 4)
    expected_vk_kv = round((8_192 * 12_288) / (1024**3), 4)
    expected_vk_fixed = round((2 * 18 * 16 * 128 * 128 * 4 + 2 * (3 * 3 * 6144 * 4 + 15 * 3 * 6144 * 2)) / (1024**3), 4)

    mapping_variants = [
        {"model_id": pinned_id, "revision": pinned_rev, "family": "qwen3_5", "resident_gb": 1.60,
         "bytes_per_token": 1, "max_context": 32_768, "backends": ["cpu", "vulkan"]},
        {"model_id": pinned_id, "revision": pinned_rev, "family": "qwen3_5", "resident_gb": 1.60,
         "bytes_per_token": 65_536, "max_context": 32_768, "backends": ["cpu", "vulkan"]},
        {"model_id": pinned_id, "revision": pinned_rev, "family": "qwen3_5", "resident_gb": 1.60,
         "max_context": 32_768, "backends": ["cpu", "vulkan"]},
        {"model_id": pinned_id, "revision": pinned_rev, "family": "qwen3_5", "resident_gb": 0.10,
         "bytes_per_token": 1, "max_context": 32_768, "backends": ["cpu", "vulkan"]},
    ]
    spec_variants = [
        mod.ModelSpec(pinned_id, pinned_rev, "Qwen3.5-2B", "qwen3_5", "TFQ 4-bit", 1.60, 1, 32_768,
                      ("cpu", "vulkan"), 1, 1, "fastest", ()),
        mod.ModelSpec(pinned_id, pinned_rev, "Qwen3.5-2B", "qwen3_5", "TFQ 4-bit", 1.60, 65_536, 32_768,
                      ("cpu", "vulkan"), 1, 1, "fastest", ()),
        mod.ModelSpec(pinned_id, pinned_rev, "Qwen3.5-2B", "qwen3_5", "TFQ 4-bit", 0.25, 1, 32_768,
                      ("cpu", "vulkan"), 1, 1, "fastest", ()),
    ]

    for entry in [*mapping_variants, *spec_variants]:
        cpu_rep = mod.estimate_hardware(backend="cpu", memory_gb=5.50, gpu_count=1, context_tokens=32_768, catalog=[entry])
        item = cpu_rep.ranked[0]
        assert item.cost_basis == "native_formula"
        assert item.resident_gb == 1.60
        assert item.context_kv_gb == expected_cpu_kv
        assert item.fixed_state_gb == expected_cpu_fixed
        assert item.required_memory_gb == round(1.60 + expected_cpu_kv + expected_cpu_fixed, 2)
        assert item.required_memory_gb > cpu_rep.hardware.per_device_usable_gb
        assert item.fit_level == "needs_more_memory" and cpu_rep.recommended is None

        vk_rep = mod.estimate_hardware(backend="vulkan", memory_gb=16.0, gpu_count=1, context_tokens=8_192, catalog=[entry])
        vk_item = vk_rep.ranked[0]
        assert vk_item.cost_basis == "native_state_lower_bound"
        assert vk_item.resident_gb == 1.60
        assert vk_item.effective_context_tokens == 8_192
        assert vk_item.context_kv_gb == expected_vk_kv
        assert vk_item.fixed_state_gb == expected_vk_fixed
        assert vk_item.required_memory_gb == round(1.60 + expected_vk_kv + expected_vk_fixed, 2)


def test_raw_json_depth_scanner_handles_escaped_quotes_backslashes_and_bounds():
    mod = _load_estimator()
    escaped_quote_payload = (
        '{"backend": "cuda", "memory_gb": 24, "label": "a\\"' + ("[" * 25) + '", "context_tokens": 8192}'
    )
    rep = mod.estimate_from_json(escaped_quote_payload)
    assert rep.hardware.backend == "cuda"
    assert "[" * 25 in rep.hardware.label

    triple_slash_quote = r'{"backend": "cuda", "memory_gb": 24, "label": "ok\\\"' + ("[" * 25) + '"}'
    assert mod.estimate_from_json(triple_slash_quote).hardware.backend == "cuda"

    escaped_backslash_deep = '{"label": "end\\\\", "x": ' + ("[" * 16) + "1" + ("]" * 16) + "}"
    with pytest.raises(ValueError, match="depth"):
        mod.check_raw_json_depth(escaped_backslash_deep)

    at_exact_limit = "[" * mod.MAX_NESTING_DEPTH + "1" + "]" * mod.MAX_NESTING_DEPTH
    mod.check_raw_json_depth(at_exact_limit)
    past_limit = "[" * (mod.MAX_NESTING_DEPTH + 1) + "1" + "]" * (mod.MAX_NESTING_DEPTH + 1)
    with pytest.raises(ValueError, match="depth"):
        mod.check_raw_json_depth(past_limit)


def test_preconstructed_modelspec_entries_undergo_full_validation():
    mod = _load_estimator()
    bad_nan = mod.ModelSpec(
        "org/nan-model", None, "Bad NaN", "qwen3_5", "TFQ 4-bit", float("nan"), 12288, 32768, ("cuda",), 1, 5, "fast", ()
    )
    with pytest.raises(ValueError, match="resident_gb"):
        mod.estimate_hardware(backend="cuda", memory_gb=24, catalog=[bad_nan])

    bad_neg = mod.ModelSpec(
        "org/neg-model", None, "Bad Neg", "qwen3_5", "TFQ 4-bit", -2.0, 12288, 32768, ("cuda",), 1, 5, "fast", ()
    )
    with pytest.raises(ValueError, match="resident_gb"):
        mod.estimate_hardware(backend="cuda", memory_gb=24, catalog=[bad_neg])

    bad_gemma = mod.ModelSpec(
        "org/gemma-hip", None, "Gemma HIP", "gemma4", "TFQ 4-bit", 10.0, 32768, 32768, ("hip",), 1, 5, "fast", ()
    )
    rep = mod.estimate_hardware(backend="hip", memory_gb=32, catalog=[bad_gemma])
    assert rep.recommended is None
    assert rep.ranked[0].fit_level == "incompatible"


def test_strict_tfq_naming_fit_precedence_shlex_quoting_and_json_safety():
    mod = _load_estimator()
    report = mod.estimate_preset("mac-m5-max-128gb")
    combined = (report.to_json() + "\n" + mod.render_estimator_html(report)).lower()
    for bad in ("gguf", "exl2", "gptq", "awq"):
        assert bad not in combined
    assert any("TFQ" in item.quant_label for item in report.ranked)

    custom_catalog = [
        {
            "model_id": "TensorFold/Huge-Capable",
            "name": "Huge Capable",
            "family": "nemotron_h",
            "quant_label": "TFQ 4-bit",
            "resident_gb": 20.5,
            "bytes_per_token": 13500,
            "max_context": 131072,
            "backends": ["cuda"],
            "capability_rank": 99,
        },
        {
            "model_id": "org/model name;rm -rf /",
            "revision": "0123456789abcdef0123456789abcdef01234567",
            "name": "<script>alert(1)</script>",
            "family": "nemotron_h",
            "quant_label": "TFQ 4-bit",
            "resident_gb": 6.0,
            "bytes_per_token": 13500,
            "max_context": 131072,
            "backends": ["cuda"],
            "capability_rank": 1,
        },
    ]
    ranked_rep = mod.estimate_hardware(backend="cuda", memory_gb=24, gpu_count=1, context_tokens=8192, catalog=custom_catalog)
    assert ranked_rep.ranked[0].fit_level == "fits_easily"
    assert ranked_rep.ranked[1].fit_level == "tight"
    assert ranked_rep.ranked[0].score > ranked_rep.ranked[1].score
    assert shlex.split(ranked_rep.ranked[0].pull_command) == [
        "tensorfold", "pull", "org/model name;rm -rf /@0123456789abcdef0123456789abcdef01234567"
    ]
    assert shlex.split(ranked_rep.ranked[0].serve_command) == [
        "tensorfold", "serve", "org/model name;rm -rf /", "--context", "8192"
    ]
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in mod.render_estimator_html(ranked_rep)

    with pytest.raises(ValueError, match="depth"):
        mod.estimate_from_json("[" * 5000 + "1" + "]" * 5000)
    with pytest.raises(ValueError, match="integer|memory_gb|range"):
        mod.estimate_from_json('{"backend": "cuda", "memory_gb": ' + ("9" * 500) + "}")
    with pytest.raises(ValueError, match="memory_gb|finite|range"):
        mod.estimate_hardware(backend="cuda", memory_gb=10**400)
    with pytest.raises(ValueError, match="Non-finite|NaN"):
        mod.estimate_from_json('{"backend": "cuda", "memory_gb": NaN}')


def test_rtx_a6000_ampere_preset_and_sm_status_classification():
    mod = _load_estimator()
    preset = mod.PRESETS_BY_ID["rtx-a6000-48gb"]
    assert preset.backend == "cuda"
    assert preset.memory_gb == 48.0
    assert preset.gpu_count == 1
    assert preset.unified_memory is False
    assert preset.bandwidth_gbs == 768
    assert preset.cuda_sm == 86

    report = mod.estimate_preset("rtx-a6000-48gb")
    assert report.hardware.cuda_sm == 86
    assert any("sm_86" in note and "NVFP4" in note for note in report.notices)

    expected_fit_ids = {
        "mlx-community/Qwen3.5-2B-MLX-4bit",
        "LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
        "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
        "TensorFold/Qwen3.8-27B-MLX-4bit",
        "TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP",
        "mlx-community/gemma-4-31B-it-4bit",
    }
    assert expected_fit_ids.issubset({item.model_id for item in report.fitting})
    for item in report.fitting:
        assert item.cuda_sm_status == "release_sm_unmeasured"
        assert "sm_86" in item.fit_reason

    nvfp4 = next(i for i in report.ranked if i.model_id == "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4")
    assert nvfp4.cuda_sm_status == "sm80_89_fallback_unqualified"
    assert "sm_86" in nvfp4.fit_reason and "fallback" in nvfp4.fit_reason.lower()
    assert "sm_86" in mod.render_estimator_html(report)


def test_custom_cuda_sm_boundaries_and_payload_round_trip():
    mod = _load_estimator()
    a6000_custom = mod.estimate_hardware(backend="cuda", memory_gb=48, cuda_sm=86)
    a6000_preset = mod.estimate_preset("rtx-a6000-48gb")
    assert a6000_custom.hardware.cuda_sm == 86
    assert [(i.model_id, i.cuda_sm_status) for i in a6000_custom.ranked] == [
        (i.model_id, i.cuda_sm_status) for i in a6000_preset.ranked
    ]

    rtx5090 = mod.estimate_hardware(backend="cuda", memory_gb=32, cuda_sm=120)
    assert rtx5090.hardware.cuda_sm == 120
    cuda_rtx5090 = [i for i in rtx5090.ranked if "cuda" in i.supported_backends]
    assert cuda_rtx5090 and all(i.cuda_sm_status == "release_sm_supported" for i in cuda_rtx5090)

    sm89 = mod.estimate_hardware(backend="cuda", memory_gb=24, cuda_sm=89)
    sm89_nvfp4 = next(i for i in sm89.ranked if i.model_id == "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4")
    assert sm89_nvfp4.cuda_sm_status == "sm80_89_fallback_unqualified"
    assert any("sm_89" in note for note in sm89.notices)

    sm75 = mod.estimate_hardware(backend="cuda", memory_gb=24, cuda_sm=75)
    assert sm75.hardware.cuda_sm == 75
    cuda_sm75 = [i for i in sm75.ranked if "cuda" in i.supported_backends]
    assert cuda_sm75 and all(i.cuda_sm_status == "sm_not_in_release_binary" for i in cuda_sm75)
    assert any("sm_75" in note and "sm_86" in note for note in sm75.notices)

    assert mod.estimate_from_payload({"backend": "cuda", "memory_gb": 48, "cuda_sm": 86}).hardware.cuda_sm == 86
    assert mod.estimate_from_json('{"backend": "cuda", "memory_gb": 48, "cuda_sm": 86}').hardware.cuda_sm == 86
    assert mod.PRESETS_BY_ID["rtx-4090-24gb"].cuda_sm == 89
    assert mod.PRESETS_BY_ID["rtx-5090-32gb"].cuda_sm == 120
    assert mod.PRESETS_BY_ID["dgx-spark-1x-128gb"].cuda_sm == 121
    assert mod.PRESETS_BY_ID["dgx-spark-2x-256gb"].cuda_sm == 121


def test_cuda_sm_rejects_invalid_values_and_non_cuda_backends():
    mod = _load_estimator()
    for backend in ("metal", "hip", "vulkan", "cpu"):
        with pytest.raises(ValueError, match="cuda_sm"):
            mod.estimate_hardware(backend=backend, memory_gb=32, cuda_sm=86)
    for bad_sm in (True, False, "86", 86.0):
        with pytest.raises((TypeError, ValueError), match="cuda_sm"):
            mod.estimate_hardware(backend="cuda", memory_gb=48, cuda_sm=bad_sm)
    for out_of_range in (69, 200, -86):
        with pytest.raises(ValueError, match="cuda_sm"):
            mod.estimate_hardware(backend="cuda", memory_gb=48, cuda_sm=out_of_range)


def test_cuda_family_matrix_matches_native_registry_and_refuses_unregistered():
    mod = _load_estimator()
    cuda_families_zig = (REPO_ROOT / "zig/src/native/cuda_families.zig").read_text(encoding="utf-8")
    glm_dsa_cfg = (REPO_ROOT / "zig/src/families/glm/config_dsa.zig").read_text(encoding="utf-8")
    for family in ("qwen4", "qwen4_text", "muse_spark", "muse_glimmer"):
        assert family in mod.NATIVE_BACKEND_FAMILIES["cuda"]
        assert family in cuda_families_zig
    assert "glm_moe_dsa" in mod.NATIVE_BACKEND_FAMILIES["cuda"]
    assert "glm.native_dsa" in cuda_families_zig and 'model_type = "glm_moe_dsa"' in glm_dsa_cfg
    dsv4 = [{"model_id": "deepseek-ai/DeepSeek-V4.1-Flash", "name": "DeepSeek V4.1 Flash",
             "family": "deepseek_v41", "quant_label": "EXL3", "resident_gb": 16.0, "backends": ["cuda"]}]
    report = mod.estimate_preset("rtx-a6000-48gb", catalog=dsv4)
    assert report.recommended is None
    assert report.ranked[0].fit_level == "incompatible"
    assert report.ranked[0].cuda_sm_status is None
    assert "not admitted on CUDA" in report.ranked[0].fit_reason


def test_blackwell_pro6000_and_4x_spark_presets_report_exact_specs():
    mod = _load_estimator()
    pro = mod.PRESETS_BY_ID["rtx-pro-6000-blackwell-96gb"]
    assert (pro.backend, pro.memory_gb, pro.gpu_count, pro.unified_memory, pro.bandwidth_gbs, pro.cuda_sm) == (
        "cuda", 96.0, 1, False, 1792, 120,
    )
    pro_rep = mod.estimate_preset("rtx-pro-6000-blackwell-96gb")
    assert pro_rep.recommended is not None
    assert pro_rep.hardware.cuda_sm == 120
    assert "--kv-cache" not in pro_rep.recommended.serve_command

    spark4 = mod.PRESETS_BY_ID["dgx-spark-4x-512gb"]
    assert (spark4.backend, spark4.memory_gb, spark4.gpu_count, spark4.unified_memory, spark4.bandwidth_gbs, spark4.cuda_sm) == (
        "cuda", 128.0, 4, True, 273, 121,
    )
    assert "RTX Spark" in spark4.label
    s4_rep = mod.estimate_preset("dgx-spark-4x-512gb")
    assert s4_rep.recommended is not None
    assert s4_rep.hardware.total_memory_gb == 512.0
    assert s4_rep.hardware.cuda_sm == 121
    assert "--kv-cache" not in s4_rep.recommended.serve_command
