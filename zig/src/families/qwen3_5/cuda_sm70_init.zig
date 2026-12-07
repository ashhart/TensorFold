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
