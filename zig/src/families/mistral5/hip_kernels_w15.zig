//! Mistral 5 HIP gfx1201 Wave 15 roofline kernel loader (EXL3/MXFP4/INT8/FP8 WMMA, MTP-Q2, exact P2P).
const std = @import("std");
const hip_api = @import("hip_api.zig");
const Hip = hip_api.Hip;
const HipModule = hip_api.HipModule;
const HipFunction = hip_api.HipFunction;

pub const W15Kernels = struct {
    mod_exl3: HipModule = null,
    mod_exl3_pre: HipModule = null,
    mod_i8_fp8: HipModule = null,
    mod_mxfp4: HipModule = null,
    mod_mtp_p2p: HipModule = null,
    mod_w16_quant: HipModule = null,
    mod_w16_p2p: HipModule = null,
    mod_w16_i8_dec: HipModule = null,
    mod_w16_mx_dec: HipModule = null,
    mod_w17_batch: HipModule = null,
    mod_w18_ttft: HipModule = null,
    mod_w18_p2p_pre: HipModule = null,
    mod_w24_i8_m32: HipModule = null,
    mod_w45_mx_w2: HipModule = null,

    exl3_dense_r1_k12_sk: HipFunction = null,
    exl3_rot_in_multi4_r32: HipFunction = null,
    exl3_dense_wmma_r32_k12_sk: HipFunction = null,
    exl3_multi4_wmma_r32_k12_sk: HipFunction = null,
    exl3_moe_w1_wmma_k6_m32: HipFunction = null,
    exl3_moe_w2_wmma_k7_m32: HipFunction = null,
    exl3_moe_w1_i8_fused_k6: HipFunction = null,
    exl3_moe_w2_i8_blk_k7: HipFunction = null,
    sparse_mqa_prefill_fp8_wmma: HipFunction = null,
    dsa_indexer_scores_fp8_wmma: HipFunction = null,

    quant_bf16_to_i8_g32: HipFunction = null,
    quant_bf16_to_fp8_g32: HipFunction = null,
    quant_bf16_to_fp8_row: HipFunction = null,
    i8w32_dequant_to_fp8: HipFunction = null,
    i8w32_gemv_r1_nt: HipFunction = null,
    i8w32_gemv_mr_nt: HipFunction = null,
    i8w32_wmma_gemm: HipFunction = null,
    fp8_wmma_gemm: HipFunction = null,
    mxfp4_moe_w1_r1_nt: HipFunction = null,
    mxfp4_moe_w2_r1_nt: HipFunction = null,
    mxfp4_moe_w1_fp8_wmma: HipFunction = null,
    mxfp4_moe_w2_fp8_wmma: HipFunction = null,

    q4g32_gemv_nt: HipFunction = null,
    q2g32_gemv_nt: HipFunction = null,
    p2p_draft_step_merge_v2: HipFunction = null,
    p2p_ar_wres_exact: HipFunction = null,
    p2p_ar_pair_wres_exact: HipFunction = null,
    p2p_ar_bf16_exact: HipFunction = null,

    w16_wide_read_rms_norm_quant: HipFunction = null,
    w16_rms_norm_quant: HipFunction = null,
    w16_clamped_relu2_quant: HipFunction = null,
    w16_gdp_gated_rms_norm_quant: HipFunction = null,
    w16_fp8_peer_add_wres_read_norm_quant: HipFunction = null,
    w16_p2p_ar_wres_exact_quant: HipFunction = null,
    w16_p2p_ar_pair_wres_exact_quant: HipFunction = null,
    p2p_ar_wres_m8: HipFunction = null,
    p2p_ar_pair_wres_m8: HipFunction = null,
    p2p_ar_bf16_m8: HipFunction = null,
    p2p_ar_pair_m8: HipFunction = null,
    i8w32_gemv_m8_nt: HipFunction = null,
    i8w32_multi4_m8_nt: HipFunction = null,
    i8w32_gemv_m4_bn1_nt: HipFunction = null,
    i8w32_multi4_m4_bn1_nt: HipFunction = null,
    i8w32_gemv_m8_lds_nt: HipFunction = null,
    i8w32_multi4_m8_lds_nt: HipFunction = null,
    i8w32_gemv_relu2_q8_m8_nt: HipFunction = null,
    w40_i8w32_relu2_q8_m4_bn1_nt: HipFunction = null,
    w16_mxfp4_moe_w1_r1_nt: HipFunction = null,
    w16_mxfp4_moe_w2_r1_nt: HipFunction = null,
    mxfp4_moe_w1_small_nt: HipFunction = null,
    mxfp4_moe_w2_small_nt: HipFunction = null,
    w45f_mxfp4_moe_w2_small_nt: HipFunction = null,
    moe_bucket_sort_512_exact: HipFunction = null,

    w17_q4g32_gemm_mr16: HipFunction = null,
    w17_q2g32_gemm_mr16: HipFunction = null,
    w17_p2p_batch_draft_merge: HipFunction = null,

    w18_kv_write_fp8_rows_exact: HipFunction = null,
    w18_gdp_conv1d_silu_ind_qkv: HipFunction = null,
    w18_gdp_prefill_wave32_ind: HipFunction = null,
    w18_wide_read_norm_last_ind: HipFunction = null,
    p2p_fp8_ar_wres: HipFunction = null,
    p2p_fp8_ar_pair_wres: HipFunction = null,
    p2p_fp8_ar_bf16: HipFunction = null,
    i8w32_gemm_m16_nt: HipFunction = null,
    i8w32_multi4_m16_nt: HipFunction = null,
    i8w32_gemm_m32_nt: HipFunction = null,
    i8w32_multi4_m32_nt: HipFunction = null,
    lm_head_i8w32_m16_nt: HipFunction = null,
    lm_head_i8w32_m32_nt: HipFunction = null,
    i8w32_relu2_q8_m16_nt: HipFunction = null,
    i8w32_relu2_q8_m32_nt: HipFunction = null,

    pub fn loadFromDir(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8) !W15Kernels {
        var k: W15Kernels = .{};
        errdefer k.unload(h);

        k.mod_exl3 = try loadHsaco(io, a, h, dir, "mistral5_wave15_exl3_wmma.hsaco");
        k.exl3_dense_r1_k12_sk = try h.getFn(k.mod_exl3, "tf_ml5_w15_exl3_dense_r1_k12_sk");
        k.exl3_rot_in_multi4_r32 = try h.getFn(k.mod_exl3, "tf_ml5_w15_exl3_rot_in_multi4_r32");
        k.exl3_dense_wmma_r32_k12_sk = try h.getFn(k.mod_exl3, "tf_ml5_w15_exl3_dense_wmma_r32_k12_sk");
        k.exl3_multi4_wmma_r32_k12_sk = try h.getFn(k.mod_exl3, "tf_ml5_w15_exl3_multi4_wmma_r32_k12_sk");
        k.exl3_moe_w1_wmma_k6_m32 = try h.getFn(k.mod_exl3, "tf_ml5_w15_exl3_moe_w1_wmma_k6_m32");
        k.exl3_moe_w2_wmma_k7_m32 = try h.getFn(k.mod_exl3, "tf_ml5_w15_exl3_moe_w2_wmma_k7_m32");

        k.mod_exl3_pre = try loadHsaco(io, a, h, dir, "mistral5_wave15_exl3_prefill.hsaco");
        k.exl3_moe_w1_i8_fused_k6 = try h.getFn(k.mod_exl3_pre, "tf_ml5_w15_exl3_moe_w1_i8_fused_k6");
        k.exl3_moe_w2_i8_blk_k7 = try h.getFn(k.mod_exl3_pre, "tf_ml5_w15_exl3_moe_w2_i8_blk_k7");
        k.sparse_mqa_prefill_fp8_wmma = try h.getFn(k.mod_exl3_pre, "tf_ml5_w15_sparse_mqa_prefill_fp8_wmma");
        k.dsa_indexer_scores_fp8_wmma = try h.getFn(k.mod_exl3_pre, "tf_ml5_w15_dsa_indexer_scores_fp8_wmma");

        k.mod_i8_fp8 = try loadHsaco(io, a, h, dir, "mistral5_wave15_i8_fp8_wmma.hsaco");
        k.quant_bf16_to_i8_g32 = try h.getFn(k.mod_i8_fp8, "tf_ml5_w15_quant_bf16_to_i8_g32");
        k.quant_bf16_to_fp8_g32 = try h.getFn(k.mod_i8_fp8, "tf_ml5_w15_quant_bf16_to_fp8_g32");
        k.quant_bf16_to_fp8_row = try h.getFn(k.mod_i8_fp8, "tf_ml5_w15_quant_bf16_to_fp8_row");
        k.i8w32_dequant_to_fp8 = try h.getFn(k.mod_i8_fp8, "tf_ml5_w20_i8w32_dequant_to_fp8");
        k.i8w32_gemv_r1_nt = try h.getFn(k.mod_i8_fp8, "tf_ml5_w15_i8w32_gemv_r1_nt");
        k.i8w32_gemv_mr_nt = try h.getFn(k.mod_i8_fp8, "tf_ml5_w15_i8w32_gemv_mr_nt");
        k.i8w32_wmma_gemm = try h.getFn(k.mod_i8_fp8, "tf_ml5_w15_i8w32_wmma_gemm");
        k.fp8_wmma_gemm = try h.getFn(k.mod_i8_fp8, "tf_ml5_w15_fp8_wmma_gemm");

        k.mod_mxfp4 = try loadHsaco(io, a, h, dir, "mistral5_wave15_mxfp4_moe.hsaco");
        k.mxfp4_moe_w1_r1_nt = try h.getFn(k.mod_mxfp4, "tf_ml5_w15_mxfp4_moe_w1_r1_nt");
        k.mxfp4_moe_w2_r1_nt = try h.getFn(k.mod_mxfp4, "tf_ml5_w15_mxfp4_moe_w2_r1_nt");
        k.mxfp4_moe_w1_fp8_wmma = try h.getFn(k.mod_mxfp4, "tf_ml5_w15_mxfp4_moe_w1_fp8_wmma");
        k.mxfp4_moe_w2_fp8_wmma = try h.getFn(k.mod_mxfp4, "tf_ml5_w15_mxfp4_moe_w2_fp8_wmma");

        k.mod_mtp_p2p = try loadHsaco(io, a, h, dir, "mistral5_wave15_mtp_q2_p2p.hsaco");
        k.q4g32_gemv_nt = try h.getFn(k.mod_mtp_p2p, "tf_ml5_w15_q4g32_gemv_nt");
        k.q2g32_gemv_nt = try h.getFn(k.mod_mtp_p2p, "tf_ml5_w15_q2g32_gemv_nt");
        k.p2p_draft_step_merge_v2 = try h.getFn(k.mod_mtp_p2p, "tf_ml5_w15_p2p_draft_step_merge_v2");
        k.p2p_ar_wres_exact = try h.getFn(k.mod_mtp_p2p, "tf_ml5_w15_p2p_ar_wres_exact");
        k.p2p_ar_pair_wres_exact = try h.getFn(k.mod_mtp_p2p, "tf_ml5_w15_p2p_ar_pair_wres_exact");
        k.p2p_ar_bf16_exact = try h.getFn(k.mod_mtp_p2p, "tf_ml5_w15_p2p_ar_bf16_exact");

        k.mod_w16_quant = try loadHsaco(io, a, h, dir, "mistral5_wave16_fused_quant.hsaco");
        k.w16_wide_read_rms_norm_quant = try h.getFn(k.mod_w16_quant, "tf_ml5_w16_wide_read_rms_norm_quant");
        k.w16_rms_norm_quant = try h.getFn(k.mod_w16_quant, "tf_ml5_w16_rms_norm_quant");
        k.w16_clamped_relu2_quant = try h.getFn(k.mod_w16_quant, "tf_ml5_w16_clamped_relu2_quant");
        k.w16_gdp_gated_rms_norm_quant = try h.getFn(k.mod_w16_quant, "tf_ml5_w16_gdp_gated_rms_norm_quant");
        k.w16_fp8_peer_add_wres_read_norm_quant = try h.getFn(k.mod_w16_quant, "tf_ml5_w16_fp8_peer_add_wres_read_norm_quant");
        k.w16_p2p_ar_wres_exact_quant = try h.getFn(k.mod_w16_quant, "tf_ml5_w16_p2p_ar_wres_exact_quant");
        k.w16_p2p_ar_pair_wres_exact_quant = try h.getFn(k.mod_w16_quant, "tf_ml5_w16_p2p_ar_pair_wres_exact_quant");

        k.mod_w16_p2p = try loadHsaco(io, a, h, dir, "mistral5_wave16_p2p_ar.hsaco");
        k.p2p_ar_wres_m8 = try h.getFn(k.mod_w16_p2p, "tf_ml5_w16_p2p_ar_wres_m8");
        k.p2p_ar_pair_wres_m8 = try h.getFn(k.mod_w16_p2p, "tf_ml5_w16_p2p_ar_pair_wres_m8");
        k.p2p_ar_bf16_m8 = try h.getFn(k.mod_w16_p2p, "tf_ml5_w16_p2p_ar_bf16_m8");
        k.p2p_ar_pair_m8 = try h.getFn(k.mod_w16_p2p, "tf_ml5_w16_p2p_ar_pair_m8");

        k.mod_w16_i8_dec = try loadHsaco(io, a, h, dir, "mistral5_wave16_i8_decode.hsaco");
        k.i8w32_gemv_m8_nt = try h.getFn(k.mod_w16_i8_dec, "tf_ml5_w16_i8w32_gemv_m8_nt");
        k.i8w32_multi4_m8_nt = try h.getFn(k.mod_w16_i8_dec, "tf_ml5_w16_i8w32_multi4_m8_nt");
        k.i8w32_gemv_m4_bn1_nt = try h.getFn(k.mod_w16_i8_dec, "tf_ml5_w28_i8w32_gemv_m4_bn1_nt");
        k.i8w32_multi4_m4_bn1_nt = try h.getFn(k.mod_w16_i8_dec, "tf_ml5_w28_i8w32_multi4_m4_bn1_nt");
        k.i8w32_gemv_m8_lds_nt = try h.getFn(k.mod_w16_i8_dec, "tf_ml5_w16_i8w32_gemv_m8_lds_nt");
        k.i8w32_multi4_m8_lds_nt = try h.getFn(k.mod_w16_i8_dec, "tf_ml5_w16_i8w32_multi4_m8_lds_nt");
        k.i8w32_gemv_relu2_q8_m8_nt = try h.getFn(k.mod_w16_i8_dec, "tf_ml5_w16_i8w32_gemv_relu2_q8_m8_nt");
        k.w40_i8w32_relu2_q8_m4_bn1_nt = h.getFn(k.mod_w16_i8_dec, "tf_ml5_w40_i8w32_relu2_q8_m4_bn1_nt") catch null;

        k.mod_w16_mx_dec = try loadHsaco(io, a, h, dir, "mistral5_wave16_mxfp4_decode.hsaco");
        k.w16_mxfp4_moe_w1_r1_nt = try h.getFn(k.mod_w16_mx_dec, "tf_ml5_w16_mxfp4_moe_w1_r1_nt");
        k.w16_mxfp4_moe_w2_r1_nt = try h.getFn(k.mod_w16_mx_dec, "tf_ml5_w16_mxfp4_moe_w2_r1_nt");
        k.mxfp4_moe_w1_small_nt = try h.getFn(k.mod_w16_mx_dec, "tf_ml5_w16_mxfp4_moe_w1_small_nt");
        k.mxfp4_moe_w2_small_nt = try h.getFn(k.mod_w16_mx_dec, "tf_ml5_w16_mxfp4_moe_w2_small_nt");
        k.moe_bucket_sort_512_exact = try h.getFn(k.mod_w16_mx_dec, "tf_ml5_w16_moe_bucket_sort_512_exact");

        k.mod_w17_batch = try loadHsaco(io, a, h, dir, "mistral5_wave17_batch_pipeline.hsaco");
        k.w17_q4g32_gemm_mr16 = try h.getFn(k.mod_w17_batch, "tf_ml5_w17_q4g32_gemm_mr16");
        k.w17_q2g32_gemm_mr16 = try h.getFn(k.mod_w17_batch, "tf_ml5_w17_q2g32_gemm_mr16");
        k.w17_p2p_batch_draft_merge = try h.getFn(k.mod_w17_batch, "tf_ml5_w17_p2p_batch_draft_merge");

        k.mod_w18_ttft = try loadHsaco(io, a, h, dir, "mistral5_wave18_ttft_prefill.hsaco");
        k.w18_kv_write_fp8_rows_exact = try h.getFn(k.mod_w18_ttft, "tf_ml5_w18_kv_write_fp8_rows_exact");
        k.w18_gdp_conv1d_silu_ind_qkv = try h.getFn(k.mod_w18_ttft, "tf_ml5_w18_gdp_conv1d_silu_ind_qkv");
        k.w18_gdp_prefill_wave32_ind = try h.getFn(k.mod_w18_ttft, "tf_ml5_w18_gdp_prefill_wave32_ind");
        k.w18_wide_read_norm_last_ind = try h.getFn(k.mod_w18_ttft, "tf_ml5_w18_wide_read_norm_last_ind");

        k.mod_w18_p2p_pre = try loadHsaco(io, a, h, dir, "mistral5_wave18_p2p_prefill.hsaco");
        k.p2p_fp8_ar_wres = try h.getFn(k.mod_w18_p2p_pre, "tf_ml5_w18_p2p_fp8_ar_wres");
        k.p2p_fp8_ar_pair_wres = try h.getFn(k.mod_w18_p2p_pre, "tf_ml5_w18_p2p_fp8_ar_pair_wres");
        k.p2p_fp8_ar_bf16 = try h.getFn(k.mod_w18_p2p_pre, "tf_ml5_w18_p2p_fp8_ar_bf16");

        k.mod_w24_i8_m32 = try loadHsaco(io, a, h, dir, "mistral5_wave24_i8_m32.hsaco");
        k.i8w32_gemm_m16_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w24_i8w32_gemm_m16_nt");
        k.i8w32_multi4_m16_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w24_i8w32_multi4_m16_nt");
        k.i8w32_gemm_m32_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w24_i8w32_gemm_m32_nt");
        k.i8w32_multi4_m32_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w24_i8w32_multi4_m32_nt");
        k.lm_head_i8w32_m16_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w25_lm_head_i8w32_m16_nt");
        k.lm_head_i8w32_m32_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w25_lm_head_i8w32_m32_nt");
        k.i8w32_relu2_q8_m16_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w26_i8w32_relu2_q8_m16_nt");
        k.i8w32_relu2_q8_m32_nt = try h.getFn(k.mod_w24_i8_m32, "tf_ml5_w26_i8w32_relu2_q8_m32_nt");
        k.mod_w45_mx_w2 = loadHsaco(io, a, h, dir, "mistral5_wave45_mxfp4_w2.hsaco") catch null;
        if (k.mod_w45_mx_w2 != null) k.w45f_mxfp4_moe_w2_small_nt = h.getFn(k.mod_w45_mx_w2, "tf_ml5_w45f_mxfp4_moe_w2_small_nt") catch null;
        return k;
    }

    pub fn unload(self: *W15Kernels, h: *const Hip) void {
        const mods = [_]HipModule{ self.mod_w45_mx_w2, self.mod_w24_i8_m32, self.mod_w18_p2p_pre, self.mod_w18_ttft, self.mod_w17_batch, self.mod_w16_mx_dec, self.mod_w16_i8_dec, self.mod_w16_p2p, self.mod_w16_quant, self.mod_mtp_p2p, self.mod_mxfp4, self.mod_i8_fp8, self.mod_exl3_pre, self.mod_exl3 };
        for (mods) |m| {
            if (m != null) _ = h.hipModuleUnload(m);
        }
        self.* = .{};
    }
};

fn loadHsaco(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8, fname: []const u8) !HipModule {
    const path = try std.fs.path.join(a, &.{ dir, fname });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    return h.loadModule(bytes);
}
