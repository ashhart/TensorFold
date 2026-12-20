#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SRC_DIR/build}"
HIPCC="${HIPCC:-hipcc}"
mkdir -p "$OUT_DIR"

FLAGS=(--genco --offload-arch=gfx1201 -O3 -ffp-contract=off -DTF_DEVICE_WMMA_GFX12=1 "-I$SRC_DIR")

build_one() {
    local src="$1"
    local out="$2"
    "$HIPCC" "${FLAGS[@]}" "$SRC_DIR/$src" -o "$OUT_DIR/$out"
}

build_one ops.hip mistral5_ops.hsaco
build_one gemm_moe.hip mistral5_gemm_moe.hsaco
build_one gdp.hip mistral5_gdp.hsaco
build_one mqa.hip mistral5_mqa.hsaco
build_one exl3_kernels.hip mistral5_exl3.hsaco
build_one exl3_mul24.hip mistral5_exl3_mul24.hsaco
build_one wave2.hip mistral5_wave2.hsaco
build_one wave3.hip mistral5_wave3.hsaco
build_one wave4_decode.hip mistral5_wave4_decode.hsaco
build_one wave4_prefill.hip mistral5_wave4_prefill.hsaco
build_one wave5_decode.hip mistral5_wave5_decode.hsaco
build_one wave5_prefill.hip mistral5_wave5_prefill.hsaco
build_one wave6_decode.hip mistral5_wave6_decode.hsaco
build_one wave6_prefill_gemm.hip mistral5_wave6_prefill_gemm.hsaco
build_one wave6_prefill_gdp.hip mistral5_wave6_prefill_gdp.hsaco
build_one wave7_decode.hip mistral5_wave7_decode.hsaco
build_one wave7_prefill.hip mistral5_wave7_prefill.hsaco
build_one wave8_decode.hip mistral5_wave8_decode.hsaco
build_one wave8_prefill.hip mistral5_wave8_prefill.hsaco
build_one wave9_decode.hip mistral5_wave9_decode.hsaco
build_one wave9_prefill.hip mistral5_wave9_prefill.hsaco
build_one wave10_decode.hip mistral5_wave10_decode.hsaco
build_one wave10_prefill.hip mistral5_wave10_prefill.hsaco
build_one wave10_batch.hip mistral5_wave10_batch.hsaco
build_one wave11_decode.hip mistral5_wave11_decode.hsaco
build_one wave11_prefill.hip mistral5_wave11_prefill.hsaco
build_one wave12_decode.hip mistral5_wave12_decode.hsaco
build_one wave12_p2p_batch.hip mistral5_wave12_p2p_batch.hsaco
build_one wave13_wmma_batch.hip mistral5_wave13_wmma_batch.hsaco
build_one wave14_decode.hip mistral5_wave14_decode.hsaco
build_one wave14_p2p_draft.hip mistral5_wave14_p2p_draft.hsaco
build_one wave14_prefill.hip mistral5_wave14_prefill.hsaco
build_one wave14_prefill_mqa.hip mistral5_wave14_prefill_mqa.hsaco
build_one wave15_exl3_wmma.hip mistral5_wave15_exl3_wmma.hsaco
build_one wave15_exl3_prefill.hip mistral5_wave15_exl3_prefill.hsaco
build_one wave15_i8_fp8_wmma.hip mistral5_wave15_i8_fp8_wmma.hsaco
build_one wave15_mxfp4_moe.hip mistral5_wave15_mxfp4_moe.hsaco
build_one wave15_mtp_q2_p2p.hip mistral5_wave15_mtp_q2_p2p.hsaco
build_one wave16_mtp_q2_moe.hip mistral5_wave16_mtp_q2_moe.hsaco
build_one wave16_mtp_early_exit.hip mistral5_wave16_mtp_early_exit.hsaco
build_one wave16_lm_head_wmma.hip mistral5_wave16_lm_head_wmma.hsaco
build_one wave16_fused_quant.hip mistral5_wave16_fused_quant.hsaco
build_one wave16_p2p_ar.hip mistral5_wave16_p2p_ar.hsaco
build_one wave16_i8_decode.hip mistral5_wave16_i8_decode.hsaco
build_one wave16_mxfp4_decode.hip mistral5_wave16_mxfp4_decode.hsaco
build_one wave17_gdp_fused.hip mistral5_wave17_gdp_fused.hsaco
build_one wave17_dsa_mqa.hip mistral5_wave17_dsa_mqa.hsaco
build_one wave17_batch_pipeline.hip mistral5_wave17_batch_pipeline.hsaco
build_one wave18_exl3_fp8_dense.hip mistral5_wave18_exl3_fp8_dense.hsaco
build_one wave18_exl3_fp8_moe.hip mistral5_wave18_exl3_fp8_moe.hsaco
build_one wave18_ttft_prefill.hip mistral5_wave18_ttft_prefill.hsaco
build_one wave19_splitkv_dsa_mqa.hip mistral5_wave19_splitkv_dsa_mqa.hsaco
build_one wave18_p2p_prefill.hip mistral5_wave18_p2p_prefill.hsaco
build_one wave19_batched_fusion.hip mistral5_wave19_batched_fusion.hsaco
build_one wave19_batched_mqa.hip mistral5_wave19_batched_mqa.hsaco
build_one wave20_router_bf16_q4.hip mistral5_wave20_router_bf16_q4.hsaco
build_one wave22_gdp_prefill_wmma.hip mistral5_wave22_gdp_prefill_wmma.hsaco
build_one wave24_i8_m32.hip mistral5_wave24_i8_m32.hsaco
build_one wave25_p2p_fused.hip mistral5_wave25_p2p_fused.hsaco
build_one wave29_gdp_bf16_fused.hip mistral5_wave29_gdp_bf16_fused.hsaco
build_one wave31_prefill_roof.hip mistral5_wave31_prefill_roof.hsaco
build_one wave32_i8_wmma_m32.hip mistral5_wave32_i8_wmma_m32.hsaco
build_one wave33_gdp_wy_prefill.hip mistral5_wave33_gdp_wy_prefill.hsaco
build_one wave33_gdp_batch_fused.hip mistral5_wave33_gdp_batch_fused.hsaco
build_one wave34_i8_m4_m8_roof.hip mistral5_wave34_i8_m4_m8_roof.hsaco
build_one wave35_glue_fusion.hip mistral5_wave35_glue_fusion.hsaco
build_one wave35_mtp_top2_fused.hip mistral5_wave35_mtp_top2_fused.hsaco
build_one wave35_mqa_splitkv_fused.hip mistral5_wave35_mqa_splitkv_fused.hsaco
build_one wave41_shared_up_fused.hip mistral5_wave41_shared_up_fused.hsaco
build_one wave41_p2p_mqa_fused.hip mistral5_wave41_p2p_mqa_fused.hsaco
build_one wave45_mxfp4_w2.hip mistral5_wave45_mxfp4_w2.hsaco
