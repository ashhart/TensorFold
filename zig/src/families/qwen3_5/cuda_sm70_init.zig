//! Volta (sm_70) module loading and kernel resolution for Qwen3.5 dense MLX affine checkpoints.
const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");
const layers = @import("cuda_layers.zig");
const prompt = @import("cuda_prompt.zig");

/// Load only the six Volta-compatible modules and resolve the dense affine-4 + attention path.
pub fn load(e: *E.Engine, d: *const cuda.Driver) !void {
    const sm70 = @import("cuda_sm70_modes.zig");
    try sm70.checkMath(70, try sm70.optedIn());
    if (!sm70.admitsGeometry(e.g)) return error.QwenSm70GeometryUnqualified;
    const kk = cuda.kernels;
    const images = [_][]const u8{ kk.qmm_volta, kk.qwen35, kk.sample, kk.qwen35_keep, kk.prefill_attention_volta, kk.gdn_prefill };
    for (images) |img| if (img.len == 0) return error.QwenSm70FatbinsMissing;
    e.n_mods = 0;
    errdefer for (e.mods[0..e.n_mods]) |*m| m.unload();
    for (images, 0..) |img, i| {
        e.mods[i] = try cuda.Module.load(d, img);
        e.n_mods += 1;
    }
    e.volta = true;
    e.mt2 = .{ .enabled = false, .paged = undefined, .whole = undefined, .w2 = false, .w2whole = undefined };
    const max_k = @max(8 * e.g.hidden, @max(e.g.intermediate, @max(e.g.attnWidth(), e.g.valueWidth())));
    e.affine = try cuda.qlinear.Affine4Kernels.resolveVolta(d, e.mods[0], max_k);
    errdefer e.affine.deinit();
    e.draws = try cuda.sample.Draws.resolve(e.mods[2]);
    inline for (@typeInfo(layers.Fns).@"struct".field_names) |name|
        @field(e.fns, name) = try e.mods[1].function("tf_q35_" ++ name);
    for ([_]cuda.Function{ e.fns.attn_partial, e.fns.attn_rows, e.fns.attn_rows_join, e.fns.attn_partial_whole, e.fns.attn_rows_whole }) |f|
        try f.allowDynamicShared(@import("cuda_forward.zig").attn_tiles);
    inline for (@typeInfo(layers.Keeps).@"struct".field_names) |name|
        @field(e.keeps, name) = try e.mods[3].function("tf_q35k_" ++ name);
    e.prompt_attn = try prompt.resolveVolta(e.mods[4], e.mods[5]);
}

/// Load the 19 non-Volta CUDA modules and resolve all kernel tables, retaining rollback on failure.
pub fn loadStandard(e: *E.Engine, d: *const cuda.Driver, major: i32, minor: i32, sms: usize) !void {
    const kk = cuda.kernels;
    const images = [_][]const u8{ kk.qmm_group, kk.qmm_prefill, kk.lane_gemv, kk.affine4_pack, kk.qwen35, kk.sample, kk.qwen35_keep, kk.affine8, kk.affine_prefill, kk.qwen35_kv8, kk.experts, kk.experts_prefill, kk.experts_pack, kk.moe, kk.experts3, kk.experts3_prefill, kk.prefill_attention, kk.gdn_prefill, kk.w4a8_prefill };
    errdefer for (e.mods[0..e.n_mods]) |*m| m.unload();
    for (images, 0..) |img, i| {
        e.mods[i] = try cuda.Module.load(d, img);
        e.n_mods += 1;
    }
    const mt2 = @import("cuda_mt2.zig");
    e.mt2 = try mt2.Mt2.resolve(e.mods[9], @intCast(10 * major + minor), sms, mt2.qualifies(e.g));
    const gb10 = major == 12 and minor == 1;
    e.affine = try cuda.qlinear.Affine4Kernels.resolve(d, e.mods[0], e.mods[1], e.mods[2], e.mods[3], sms, gb10);
    errdefer e.affine.deinit();
    e.affine.half_prompt = !gb10; // the 27B's prompt tile (Tile<64, 128, 128, 2, 2, 2>), quicker on an RTX 5090
    const stages2 = try @import("sys").environment.read(?bool, "TF_CUDA_QWEN_PROMPT_STAGES2", null);
    if (stages2 orelse gb10) e.affine.enablePromptStages2(e.mods[1]) catch |err| {
        if (stages2 != null or err != error.PromptStages2Occupancy) return err;
    };
    // sm_120 too: a 32-row window of the 27B verifies in 17.8 ms on one weight pass, 22.3 ms on two 16-row ones
    if (major == 12 and minor == 0) e.affine.wide_verify = true;
    e.wide = try cuda.qlinear.AffineNKernels.resolve(d, e.mods[7], e.mods[8], e.mods[3], sms, gb10);
    errdefer e.wide.deinit();
    e.draws = try cuda.sample.Draws.resolve(e.mods[5]);
    e.experts = try cuda.experts.Affine4Experts.resolve(e.mods[10], e.mods[11], e.mods[12], sms);
    e.experts3 = try cuda.experts3.Affine3Experts.resolve(e.mods[14], e.mods[15], sms);
    e.plan = try cuda.grouped.Router.resolve(e.mods[10]);
    e.moe = try cuda.moe.Fns.resolve(e.mods[13]);
    inline for (@typeInfo(layers.Fns).@"struct".field_names) |name| @field(e.fns, name) = try e.mods[4].function("tf_q35_" ++ name);
    // bf16 tiles' two buffers
    for ([_]cuda.Function{ e.fns.attn_partial, e.fns.attn_rows, e.fns.attn_rows_join, e.fns.attn_partial_whole, e.fns.attn_rows_whole }) |f| try f.allowDynamicShared(@import("cuda_forward.zig").attn_tiles);
    inline for (@typeInfo(layers.Keeps).@"struct".field_names) |name| @field(e.keeps, name) = try e.mods[6].function("tf_q35k_" ++ name);
    e.prompt_attn = try prompt.resolve(e.mods[16], e.mods[17], sms);
    try e.int8.resolve(e.mods[18], sms);
    e.fp8 = .{ .rope = try e.mods[9].function("tf_q35_rope8"), .attn_partial = try e.mods[9].function("tf_q35_attn_partial8"), .attn_rows = try e.mods[9].function("tf_q35_attn_rows8"), .attn_rows_join = try e.mods[9].function("tf_q35_attn_rows8_join"), .attn_partial8_whole = try e.mods[9].function("tf_q35_attn_partial8_whole"), .attn_rows8_whole = try e.mods[9].function("tf_q35_attn_rows8_whole"), .compact = try e.mods[9].function("tf_q35k_compact8") };
}
