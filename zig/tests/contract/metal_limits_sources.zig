//! Source-only core and GLM launch cases beside the main Metal resolver.
const std = @import("std");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const limits = @import("contract").limits;

/// Core block rows, sigmoid MoE, row glue, the NVFP4 round, selection; null lets unrelated core launches continue.
pub fn core(a: std.mem.Allocator, d: limits.MetalLaunch, comptime assemble: bool) !?[]const u8 {
    if (std.mem.startsWith(u8, d.name, "core rows ")) {
        if (!assemble) return "";
        return try tf.block_rows.source(a, .f32, 0);
    }
    if (std.mem.startsWith(u8, d.name, "core glue tf_moe_")) {
        if (!assemble) return "";
        return try tf.moe_sigmoid.source(a, 0);
    }
    if (std.mem.startsWith(u8, d.name, "core fp4 ")) {
        if (!assemble) return "";
        return try tf.nvfp4_round_metal.source(a, 0);
    }
    if (std.mem.startsWith(u8, d.name, "core sel ")) {
        if (!assemble) return "";
        return try tf.sparse_rows_metal.source(a, 0);
    }
    if (std.mem.startsWith(u8, d.name, "core glue ")) {
        if (!assemble) return "";
        return try tf.row_glue.source(a, 0);
    }
    if (std.mem.startsWith(u8, d.name, "core ewd ")) {
        if (!assemble) return "";
        return try tf.entropy_weight_metal.source(a, 0);
    }
    if (std.mem.startsWith(u8, d.name, "core utq ")) {
        if (!assemble) return "";
        const kernel = d.name["core utq ".len..];
        if (std.mem.startsWith(u8, kernel, "utq_moe_")) return sources.core_utq_moe;
        if (std.mem.startsWith(u8, kernel, "utq_int8_") or std.mem.startsWith(u8, kernel, "utq_bf16_")) return sources.core_utq_aux;
        if (std.mem.startsWith(u8, kernel, "utq_multi_") or std.mem.startsWith(u8, kernel, "utq_hc_")) return sources.core_utq_fused;
        return sources.core_utq_proj;
    }
    return null;
}

/// Generic GLM source selection after the specialized GLM cases.
pub fn glm(d: limits.MetalLaunch, comptime assemble: bool) !?[]const u8 {
    if (!std.mem.startsWith(u8, d.name, "glm ")) return null;
    if (!assemble) return "";
    const key = d.name[4..std.mem.indexOfScalarPos(u8, d.name, 4, ' ').?];
    return for (sources.glm.all) |k| {
        if (std.mem.eql(u8, k.key, key)) break k.source;
    } else return error.UnknownLaunch;
}
