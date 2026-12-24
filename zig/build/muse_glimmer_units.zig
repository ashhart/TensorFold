//! Portable sm_80-sm_121 CUDA kernel unit catalog for Muse-Glimmer-1.5-30B.
const std = @import("std");
const cuda_build = @import("cuda_kernels.zig");

/// Exact FP32-accumulated Muse-Glimmer CUDA units (--fmad=false, no lineinfo).
pub const units = [_]cuda_build.Kernel{
    .{ .name = "muse_glimmer_ops", .src = "muse_glimmer/ops", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "muse_glimmer_attn", .src = "muse_glimmer/attn", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "muse_glimmer_q4", .src = "muse_glimmer/q4", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "muse_glimmer_dflash2", .src = "muse_glimmer/dflash2", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "muse_glimmer_vision", .src = "muse_glimmer/vision", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
};

test "muse_glimmer cuda build units: sm_80-sm_121 portable, --fmad=false, no lineinfo" {
    const release = "80,86,110,120,121";
    try std.testing.expectEqual(@as(usize, 5), units.len);
    for (units) |u| {
        try std.testing.expectEqual(@as(u32, 80), u.min_sm);
        try std.testing.expect(!u.arch_specific);
        var has_no_fmad = false;
        for (u.flags) |f| {
            try std.testing.expect(!std.mem.eql(u8, f, "-lineinfo"));
            try std.testing.expect(!std.mem.eql(u8, f, "--generate-line-info"));
            if (std.mem.eql(u8, f, "--fmad=false")) has_no_fmad = true;
        }
        try std.testing.expect(has_no_fmad);
        const prof = (try cuda_build.requiredProfiles(std.testing.allocator, u, release)).?;
        defer std.testing.allocator.free(prof);
        try std.testing.expectEqualStrings(release, prof);
    }
}
