//! Mistral 5 HIP gfx1201 Wave 18A kernel loader (EXL3 -> native 768 TOPS fp8_fp8 dense & routed MoE WMMA).
const std = @import("std");
const hip_api = @import("hip_api.zig");
const Hip = hip_api.Hip;
const HipModule = hip_api.HipModule;
const HipFunction = hip_api.HipFunction;

pub const W18Kernels = struct {
    mod_exl3_fp8_dense: HipModule = null,
    mod_exl3_fp8_moe: HipModule = null,
    mod_w35_glue: HipModule = null,
    mod_w35_mtp: HipModule = null,
    mod_w35_mqa: HipModule = null,
    mod_w41_shared_up: HipModule = null,
    mod_w41_p2p_mqa: HipModule = null,

    exl3_rot_quant_fp8: HipFunction = null,
    exl3_mul24_dequant_k12_fp8: HipFunction = null,
    fp8_wmma_gemm_k12_epi: HipFunction = null,
    exl3_dense_fp8_wmma_k12: HipFunction = null,
    exl3_dense_fp8_wmma_r32_k12_sk: HipFunction = null,

    moe_rot_quant_fp8: HipFunction = null,
    exl3_moe_w1_fp8_fused_k6: HipFunction = null,
    exl3_moe_w2_fp8_blk_k7: HipFunction = null,
    exl3_moe_w1_fp8_m32_k6: HipFunction = null,
    exl3_moe_w2_fp8_m32_k7: HipFunction = null,

    w35_p2p_fp8_ar_wres_dual_read_quant: HipFunction = null,
    w35_router_down_topk_bucket_512: HipFunction = null,
    w35_mtp_embed_norm_concat_quant: HipFunction = null,
    w35_add_rms_norm_quant_rows: HipFunction = null,
    w35_top2_argmax_fused: HipFunction = null,
    w35_dsa_indexer_splitkv_fused: HipFunction = null,
    w35_sparse_mqa_splitkv_fused: HipFunction = null,
    w35_mqa_ln_kv_write_quant_batch: HipFunction = null,
    w41_shared_w2_up_add_m4_bn1_nt: HipFunction = null,
    w41_shared_w2_up_add_wmma_m16_nt: HipFunction = null,
    w41_shared_w2_up_add_wmma_m32_nt: HipFunction = null,
    w41_mqa_kv_proj_ln_write_fused: HipFunction = null,
    w41_p2p_ar_add_rms_norm_quant: HipFunction = null,

    pub fn loadFromDir(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8) !W18Kernels {
        var k: W18Kernels = .{};
        errdefer k.unload(h);

        k.mod_exl3_fp8_dense = try loadHsaco(io, a, h, dir, "mistral5_wave18_exl3_fp8_dense.hsaco");
        k.exl3_rot_quant_fp8 = try h.getFn(k.mod_exl3_fp8_dense, "tf_ml5_w18_exl3_rot_quant_fp8");
        k.exl3_mul24_dequant_k12_fp8 = try h.getFn(k.mod_exl3_fp8_dense, "tf_ml5_w18_exl3_mul24_dequant_k12_fp8");
        k.fp8_wmma_gemm_k12_epi = try h.getFn(k.mod_exl3_fp8_dense, "tf_ml5_w18_fp8_wmma_gemm_k12_epi");
        k.exl3_dense_fp8_wmma_k12 = try h.getFn(k.mod_exl3_fp8_dense, "tf_ml5_w18_exl3_dense_fp8_wmma_k12");
        k.exl3_dense_fp8_wmma_r32_k12_sk = try h.getFn(k.mod_exl3_fp8_dense, "tf_ml5_w18_exl3_dense_fp8_wmma_r32_k12_sk");

        k.mod_exl3_fp8_moe = try loadHsaco(io, a, h, dir, "mistral5_wave18_exl3_fp8_moe.hsaco");
        k.moe_rot_quant_fp8 = try h.getFn(k.mod_exl3_fp8_moe, "tf_ml5_w18_moe_rot_quant_fp8");
        k.exl3_moe_w1_fp8_fused_k6 = try h.getFn(k.mod_exl3_fp8_moe, "tf_ml5_w18_exl3_moe_w1_fp8_fused_k6");
        k.exl3_moe_w2_fp8_blk_k7 = try h.getFn(k.mod_exl3_fp8_moe, "tf_ml5_w18_exl3_moe_w2_fp8_blk_k7");
        k.exl3_moe_w1_fp8_m32_k6 = try h.getFn(k.mod_exl3_fp8_moe, "tf_ml5_w18_exl3_moe_w1_fp8_m32_k6");
        k.exl3_moe_w2_fp8_m32_k7 = try h.getFn(k.mod_exl3_fp8_moe, "tf_ml5_w18_exl3_moe_w2_fp8_m32_k7");

        k.mod_w35_glue = try loadHsaco(io, a, h, dir, "mistral5_wave35_glue_fusion.hsaco");
        k.w35_p2p_fp8_ar_wres_dual_read_quant = try h.getFn(k.mod_w35_glue, "tf_ml5_w35_p2p_fp8_ar_wres_dual_read_quant");
        k.w35_router_down_topk_bucket_512 = try h.getFn(k.mod_w35_glue, "tf_ml5_w35_router_down_topk_bucket_512");

        k.mod_w35_mtp = try loadHsaco(io, a, h, dir, "mistral5_wave35_mtp_top2_fused.hsaco");
        k.w35_mtp_embed_norm_concat_quant = try h.getFn(k.mod_w35_mtp, "tf_ml5_w35_mtp_embed_norm_concat_quant");
        k.w35_add_rms_norm_quant_rows = try h.getFn(k.mod_w35_mtp, "tf_ml5_w35_add_rms_norm_quant_rows");
        k.w35_top2_argmax_fused = try h.getFn(k.mod_w35_mtp, "tf_ml5_w35_top2_argmax_fused");

        k.mod_w35_mqa = try loadHsaco(io, a, h, dir, "mistral5_wave35_mqa_splitkv_fused.hsaco");
        k.w35_dsa_indexer_splitkv_fused = try h.getFn(k.mod_w35_mqa, "tf_ml5_w35_dsa_indexer_splitkv_fused");
        k.w35_sparse_mqa_splitkv_fused = try h.getFn(k.mod_w35_mqa, "tf_ml5_w35_sparse_mqa_splitkv_fused");
        k.w35_mqa_ln_kv_write_quant_batch = try h.getFn(k.mod_w35_mqa, "tf_ml5_w35_mqa_ln_kv_write_quant_batch");

        k.mod_w41_shared_up = try loadHsaco(io, a, h, dir, "mistral5_wave41_shared_up_fused.hsaco");
        k.w41_shared_w2_up_add_m4_bn1_nt = try h.getFn(k.mod_w41_shared_up, "tf_ml5_w41_shared_w2_up_add_m4_bn1_nt");
        k.w41_shared_w2_up_add_wmma_m16_nt = try h.getFn(k.mod_w41_shared_up, "tf_ml5_w41_shared_w2_up_add_wmma_m16_nt");
        k.w41_shared_w2_up_add_wmma_m32_nt = try h.getFn(k.mod_w41_shared_up, "tf_ml5_w41_shared_w2_up_add_wmma_m32_nt");

        k.mod_w41_p2p_mqa = try loadHsaco(io, a, h, dir, "mistral5_wave41_p2p_mqa_fused.hsaco");
        k.w41_mqa_kv_proj_ln_write_fused = try h.getFn(k.mod_w41_p2p_mqa, "tf_ml5_w41_mqa_kv_proj_ln_write_fused");
        k.w41_p2p_ar_add_rms_norm_quant = try h.getFn(k.mod_w41_p2p_mqa, "tf_ml5_w41_p2p_ar_add_rms_norm_quant");
        return k;
    }

    pub fn unload(self: *W18Kernels, h: *const Hip) void {
        const mods = [_]HipModule{
            self.mod_w41_p2p_mqa, self.mod_w41_shared_up, self.mod_w35_mqa,
            self.mod_w35_mtp, self.mod_w35_glue, self.mod_exl3_fp8_moe, self.mod_exl3_fp8_dense,
        };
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
