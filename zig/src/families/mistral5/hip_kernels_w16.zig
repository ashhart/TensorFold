//! Mistral 5 HIP gfx1201 Wave 16A kernel loader (Q2-g32 MoE/dense sudot4, GPU early-exit P2P, roofline lm_head WMMA).
const std = @import("std");
const hip_api = @import("hip_api.zig");
const Hip = hip_api.Hip;
const HipModule = hip_api.HipModule;
const HipFunction = hip_api.HipFunction;

pub const W16Kernels = struct {
    mod_q2_moe: HipModule = null,
    mod_early_exit: HipModule = null,
    mod_lm_head: HipModule = null,
    mod_w25_p2p: HipModule = null,

    quant_mxfp4_to_q2g32: HipFunction = null,
    quant_bf16_to_q2g32: HipFunction = null,
    q2g32_gemv_nt: HipFunction = null,
    q2g32_moe_w1_nt: HipFunction = null,
    q2g32_moe_w2_nt: HipFunction = null,

    top2_f32_stage1: HipFunction = null,
    top2_f32_stage2: HipFunction = null,
    p2p_ar_bf16_cond: HipFunction = null,
    p2p_ar_pair_cond: HipFunction = null,
    p2p_draft_step_merge_v3: HipFunction = null,

    quant_bf16_to_i8_g32_exact: HipFunction = null,
    lm_head_i8w32_wmma: HipFunction = null,
    lm_head_i8w32_m16_nt: HipFunction = null,
    lm_head_i8w32_m32_nt: HipFunction = null,
    argmax_f32_exact_stage1: HipFunction = null,
    argmax_f32_exact_stage2: HipFunction = null,
    topk64_exact_stage1: HipFunction = null,
    topk64_exact_stage2: HipFunction = null,

    w25_p2p_fp8_ar_wres_quant: HipFunction = null,
    w25_p2p_fp8_ar_pair_wres_quant: HipFunction = null,
    w25_p2p_fp8_ar_bf16: HipFunction = null,
    w25_p2p_fp8_ar_pair_bf16: HipFunction = null,

    pub fn loadFromDir(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8) !W16Kernels {
        var k: W16Kernels = .{};
        errdefer k.unload(h);

        k.mod_q2_moe = try loadHsaco(io, a, h, dir, "mistral5_wave16_mtp_q2_moe.hsaco");
        k.quant_mxfp4_to_q2g32 = try h.getFn(k.mod_q2_moe, "tf_ml5_w16_quant_mxfp4_to_q2g32");
        k.quant_bf16_to_q2g32 = try h.getFn(k.mod_q2_moe, "tf_ml5_w16_quant_bf16_to_q2g32");
        k.q2g32_gemv_nt = try h.getFn(k.mod_q2_moe, "tf_ml5_w16_q2g32_gemv_nt");
        k.q2g32_moe_w1_nt = try h.getFn(k.mod_q2_moe, "tf_ml5_w16_q2g32_moe_w1_nt");
        k.q2g32_moe_w2_nt = try h.getFn(k.mod_q2_moe, "tf_ml5_w16_q2g32_moe_w2_nt");

        k.mod_early_exit = try loadHsaco(io, a, h, dir, "mistral5_wave16_mtp_early_exit.hsaco");
        k.top2_f32_stage1 = try h.getFn(k.mod_early_exit, "tf_ml5_w16_top2_f32_stage1");
        k.top2_f32_stage2 = try h.getFn(k.mod_early_exit, "tf_ml5_w16_top2_f32_stage2");
        k.p2p_ar_bf16_cond = try h.getFn(k.mod_early_exit, "tf_ml5_w16_p2p_ar_bf16_cond");
        k.p2p_ar_pair_cond = try h.getFn(k.mod_early_exit, "tf_ml5_w16_p2p_ar_pair_cond");
        k.p2p_draft_step_merge_v3 = try h.getFn(k.mod_early_exit, "tf_ml5_w16_p2p_draft_step_merge_v3");

        k.mod_lm_head = try loadHsaco(io, a, h, dir, "mistral5_wave16_lm_head_wmma.hsaco");
        k.quant_bf16_to_i8_g32_exact = try h.getFn(k.mod_lm_head, "tf_ml5_w16_quant_bf16_to_i8_g32_exact");
        k.lm_head_i8w32_wmma = try h.getFn(k.mod_lm_head, "tf_ml5_w16_lm_head_i8w32_wmma");
        k.lm_head_i8w32_m16_nt = try h.getFn(k.mod_lm_head, "tf_ml5_w19_lm_head_i8w32_m16_nt");
        k.lm_head_i8w32_m32_nt = try h.getFn(k.mod_lm_head, "tf_ml5_w21_lm_head_i8w32_m32_nt");
        k.argmax_f32_exact_stage1 = try h.getFn(k.mod_lm_head, "tf_ml5_w16_argmax_f32_exact_stage1");
        k.argmax_f32_exact_stage2 = try h.getFn(k.mod_lm_head, "tf_ml5_w16_argmax_f32_exact_stage2");
        k.topk64_exact_stage1 = try h.getFn(k.mod_lm_head, "tf_ml5_w16_topk64_exact_stage1");
        k.topk64_exact_stage2 = try h.getFn(k.mod_lm_head, "tf_ml5_w16_topk64_exact_stage2");

        k.mod_w25_p2p = try loadHsaco(io, a, h, dir, "mistral5_wave25_p2p_fused.hsaco");
        k.w25_p2p_fp8_ar_wres_quant = try h.getFn(k.mod_w25_p2p, "tf_ml5_w25_p2p_fp8_ar_wres_quant");
        k.w25_p2p_fp8_ar_pair_wres_quant = try h.getFn(k.mod_w25_p2p, "tf_ml5_w25_p2p_fp8_ar_pair_wres_quant");
        k.w25_p2p_fp8_ar_bf16 = try h.getFn(k.mod_w25_p2p, "tf_ml5_w25_p2p_fp8_ar_bf16");
        k.w25_p2p_fp8_ar_pair_bf16 = try h.getFn(k.mod_w25_p2p, "tf_ml5_w25_p2p_fp8_ar_pair_bf16");
        return k;
    }

    pub fn unload(self: *W16Kernels, h: *const Hip) void {
        const mods = [_]HipModule{ self.mod_w25_p2p, self.mod_lm_head, self.mod_early_exit, self.mod_q2_moe };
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
