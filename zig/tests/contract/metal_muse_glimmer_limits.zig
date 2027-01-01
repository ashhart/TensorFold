//! Gate 5 Metal launch resolver for Muse Glimmer 1.5 EXL3, tree, DFlash-2, and NAX prefill attention records.
const std = @import("std");
const sources = @import("kernel_sources");
const limits = @import("contract").limits;
const Launch = @import("metal_launch_helpers.zig").Launch;

pub fn tensorOnly(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "muse_glimmer attn nax ") or
        std.mem.startsWith(u8, name, "muse_glimmer exl3 dfq8_nax ") or
        std.mem.startsWith(u8, name, "muse_glimmer exl3 tree_nax ");
}

pub fn resolve(d: limits.MetalLaunch, fun: []const u8, comptime assemble: bool) !Launch {
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 fuse ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_exl3_fuse, .pre_m5 = if (d.offline) sources.muse_glimmer_exl3_fuse else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 ops ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_ops, .pre_m5 = if (d.offline) sources.muse_glimmer_ops else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 df ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_dflash2, .pre_m5 = if (d.offline) sources.muse_glimmer_dflash2 else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 dfq8_nax ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_dflash2_q8, .pre_m5 = if (d.offline) sources.muse_glimmer_dflash2_q8 else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 tree ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_tree, .pre_m5 = if (d.offline) sources.muse_glimmer_tree else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 tree_gqa_block ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_tree_gqa_block, .pre_m5 = if (d.offline) sources.muse_glimmer_tree_gqa_block else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 gqa16 ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_attn_gqa16, .pre_m5 = if (d.offline) sources.muse_glimmer_attn_gqa16 else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 tree_nax ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_tree_attn_nax, .pre_m5 = if (d.offline) sources.muse_glimmer_tree_attn_nax else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer exl3 sample ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_tree_sample, .pre_m5 = if (d.offline) sources.muse_glimmer_tree_sample else "" };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer attn nax ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.muse_glimmer_attn, .pre_m5 = if (d.offline) sources.muse_glimmer_attn else "" };
    }
    return error.UnknownLaunch;
}
