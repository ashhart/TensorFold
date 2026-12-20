//! Mistral 5 HIP gfx1201 Wave 14 roofline kernel loader (decode, GPU-chained P2P draft, prefill GEMM/MoE/MQA/GDP).
const std = @import("std");
const hip_api = @import("hip_api.zig");
const Hip = hip_api.Hip;
const HipModule = hip_api.HipModule;
const HipFunction = hip_api.HipFunction;

pub const W14Kernels = struct {
    mod_dec: HipModule = null,
    mod_p2p_draft: HipModule = null,
    mod_pre: HipModule = null,
    mod_pre_mqa: HipModule = null,

    moe_bucket_sort_512: HipFunction = null,
    reset_gdp_slot: HipFunction = null,
    dense_r16_fp16_wmma_k12_sk: HipFunction = null,
    dense_multi4_r16_fp16_wmma_k12_sk: HipFunction = null,
    dense_multi4_r1_k12_sk: HipFunction = null,
    i8w32_lmhead_wmma: HipFunction = null,
    bf16_gemm_wmma_r16: HipFunction = null,

    p2p_draft_step_merge: HipFunction = null,
    p2p_ar_wres_mb: HipFunction = null,
    p2p_ar_pair_wres_mb: HipFunction = null,

    i8_wmma_gemm_k12_epi: HipFunction = null,
    moe_build_tiles_64: HipFunction = null,
    moe_rot_quant_i8: HipFunction = null,
    moe_w1_i8_wmma_k6: HipFunction = null,
    moe_w2_i8_wmma_k7: HipFunction = null,
    bf16_gemm_wmma_anyn: HipFunction = null,

    sparse_mqa_prefill_fp8_wmma: HipFunction = null,
    gdp_wy_prep: HipFunction = null,
    gdp_wy_scan: HipFunction = null,

    pub fn loadFromDir(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8) !W14Kernels {
        var k: W14Kernels = .{};
        errdefer k.unload(h);

        k.mod_dec = try loadHsaco(io, a, h, dir, "mistral5_wave14_decode.hsaco");
        k.moe_bucket_sort_512 = try h.getFn(k.mod_dec, "tf_ml5_w14_moe_bucket_sort_512");
        k.reset_gdp_slot = try h.getFn(k.mod_dec, "tf_ml5_w14_reset_gdp_slot");
        k.dense_r16_fp16_wmma_k12_sk = try h.getFn(k.mod_dec, "tf_ml5_w14_dense_r16_fp16_wmma_k12_sk");
        k.dense_multi4_r16_fp16_wmma_k12_sk = try h.getFn(k.mod_dec, "tf_ml5_w14_dense_multi4_r16_fp16_wmma_k12_sk");
        k.dense_multi4_r1_k12_sk = try h.getFn(k.mod_dec, "tf_ml5_w14_dense_multi4_r1_k12_sk");
        k.i8w32_lmhead_wmma = try h.getFn(k.mod_dec, "tf_ml5_w14_i8w32_lmhead_wmma");
        k.bf16_gemm_wmma_r16 = try h.getFn(k.mod_dec, "tf_ml5_w14_bf16_gemm_wmma_r16");

        k.mod_p2p_draft = try loadHsaco(io, a, h, dir, "mistral5_wave14_p2p_draft.hsaco");
        k.p2p_draft_step_merge = try h.getFn(k.mod_p2p_draft, "tf_ml5_w14_p2p_draft_step_merge");
        k.p2p_ar_wres_mb = try h.getFn(k.mod_p2p_draft, "tf_ml5_w14_p2p_ar_wres_mb");
        k.p2p_ar_pair_wres_mb = try h.getFn(k.mod_p2p_draft, "tf_ml5_w14_p2p_ar_pair_wres_mb");

        k.mod_pre = try loadHsaco(io, a, h, dir, "mistral5_wave14_prefill.hsaco");
        k.i8_wmma_gemm_k12_epi = try h.getFn(k.mod_pre, "tf_ml5_w14_i8_wmma_gemm_k12_epi");
        k.moe_build_tiles_64 = try h.getFn(k.mod_pre, "tf_ml5_w14_moe_build_tiles_64");
        k.moe_rot_quant_i8 = try h.getFn(k.mod_pre, "tf_ml5_w14_moe_rot_quant_i8");
        k.moe_w1_i8_wmma_k6 = try h.getFn(k.mod_pre, "tf_ml5_w14_moe_w1_i8_wmma_k6");
        k.moe_w2_i8_wmma_k7 = try h.getFn(k.mod_pre, "tf_ml5_w14_moe_w2_i8_wmma_k7");
        k.bf16_gemm_wmma_anyn = try h.getFn(k.mod_pre, "tf_ml5_w14_bf16_gemm_wmma_anyn");

        k.mod_pre_mqa = try loadHsaco(io, a, h, dir, "mistral5_wave14_prefill_mqa.hsaco");
        k.sparse_mqa_prefill_fp8_wmma = try h.getFn(k.mod_pre_mqa, "tf_ml5_w14_sparse_mqa_prefill_fp8_wmma");
        k.gdp_wy_prep = try h.getFn(k.mod_pre_mqa, "tf_ml5_w14_gdp_wy_prep");
        k.gdp_wy_scan = try h.getFn(k.mod_pre_mqa, "tf_ml5_w14_gdp_wy_scan");
        return k;
    }

    pub fn unload(self: *W14Kernels, h: *const Hip) void {
        const mods = [_]HipModule{ self.mod_pre_mqa, self.mod_pre, self.mod_p2p_draft, self.mod_dec };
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
