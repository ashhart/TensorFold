"""Check web CUDA recommendations against the native build and family gates."""

from pathlib import Path

import pytest

from tensorfold_web import fit
from tensorfold_web.hardware_estimator import estimate_hardware, estimate_preset


def checkpoint(family, quant, **fields):
    return dict(model_id="fixture/model", family=family, quant_label=quant, backends=["cuda"], resident_gb=8, **fields)


def test_release_targets_and_thor_restrictions():
    build = (Path(__file__).resolve().parents[2] / "zig/build/cuda.zig").read_text()
    targets = ",".join(map(str, sorted(fit.CUDA_RELEASE_SMS)))
    assert f'pub const release_sms = "{targets}";' in build
    thor = estimate_hardware(backend="cuda", memory_gb=128, gpu_count=2, cuda_sm=110)
    assert thor.recommended and thor.recommended.model_id == "TensorFold/Qwen3.8-27B-MLX-4bit"
    assert thor.recommended.model_tp == 1
    assert "--drafter z-lab/Qwen3.8-27B-DFlash2 --drafter-bits 4" in thor.recommended.serve_command
    assert all(i.cuda_sm_status != "sm_not_in_release_binary" for i in thor.ranked)
    assert all("DFlash2" in i.fit_reason for i in thor.fitting)


@pytest.mark.parametrize("sm", [87, 89])
def test_release_uses_compatible_ampere_images(sm):
    report = estimate_hardware(backend="cuda", memory_gb=24, cuda_sm=sm)
    assert report.recommended.cuda_sm_status == "release_sm_compatible"
    assert "sm_86" in report.recommended.fit_reason
    assert all("build from source" not in n for n in report.notices)


@pytest.mark.parametrize("sm", [75, 90])
def test_missing_release_kernels_prevent_recommendations(sm):
    report = estimate_hardware(backend="cuda", memory_gb=128, cuda_sm=sm)
    assert report.recommended is None and not report.fitting
    assert all(i.fit_level == "incompatible" for i in report.ranked)


def test_muse_spark_requires_two_gb10_ranks_even_when_catalog_omits_minimum():
    catalog = [checkpoint("muse_spark", "EXL3")]
    for sm, devices in ((121, 1), (120, 2), (None, 2)):
        report = estimate_hardware(backend="cuda", memory_gb=128, gpu_count=devices, cuda_sm=sm, catalog=catalog)
        assert report.recommended is None
        assert "sm_121" in report.ranked[0].fit_reason
    catalog[0].update(resident_gb=210, min_gpus=2)
    item = estimate_preset("dgx-spark-2x-256gb", catalog=catalog).recommended
    assert item and item.model_tp == 2
    assert "TF_TP_WORLD=2" in item.serve_command and "tf-muse follow" in item.launch_note
    assert "--tp" not in item.serve_command


@pytest.mark.parametrize(("family", "bad", "good"), [
    ("muse_glimmer", "FP8", "BF16"), ("glm_moe_dsa", "NVFP4", "EXL3"), ("muse_spark", "FP8", "EXL3"),
])
def test_family_formats_checked_before_recommending(family, bad, good):
    for preset in ("rtx-a6000-48gb", "dgx-spark-2x-256gb"):
        report = estimate_preset(preset, catalog=[checkpoint(family, bad)])
        assert report.recommended is None and report.ranked[0].fit_level == "incompatible"
        assert "fallback" not in report.ranked[0].fit_reason
    assert estimate_preset("dgx-spark-2x-256gb", catalog=[checkpoint(family, good)]).recommended


def test_fallback_requires_a_documented_family():
    rows = [checkpoint(family, "NVFP4") for family in ("qwen3_5", "glm5_next", "gemma4")]
    items = {i.family: i for i in estimate_preset("rtx-a6000-48gb", catalog=rows).ranked}
    assert items["qwen3_5"].cuda_sm_status == "sm80_89_fallback_unqualified"
    assert "fallback" not in items["glm5_next"].fit_reason
    assert items["gemma4"].fit_level == "incompatible"


def test_thor_does_not_infer_geometry_from_a_model_name():
    row = checkpoint("qwen4_exp", "NVFP4")
    row["model_id"] = "fixture/not-Qwen4-35B-A3B"
    report = estimate_hardware(backend="cuda", memory_gb=128, cuda_sm=110, catalog=[row])
    assert report.recommended is None and "geometry" in report.ranked[0].fit_reason
