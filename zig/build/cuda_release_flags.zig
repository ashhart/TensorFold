//! Release CUDA images carry no source line information and allow zero fast-math units.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");
const deepseek = @import("dsv41_units.zig");
const muse_glimmer = @import("muse_glimmer_units.zig");

test "release CUDA flags omit source line information in every image" {
    for (catalog.kernels ++ catalog.standalone ++ deepseek.units ++ deepseek.optional ++ deepseek.release ++ muse_glimmer.units) |kernel| {
        for (kernel.flags) |flag| {
            if (std.mem.eql(u8, flag, "-lineinfo") or std.mem.eql(u8, flag, "--generate-line-info")) {
                std.debug.print("source line information in release image: {s}\n", .{kernel.name});
                return error.ReleaseImageContainsLineInfo;
            }
        }
    }
}

test "release CUDA flags enforce zero fast-math units across all image sets" {
    try std.testing.expectEqual(@as(usize, 0), catalog.fast_math_allowlist.len);
    try catalog.checkFastMathAllowlist(
        &(catalog.kernels ++ catalog.standalone ++ deepseek.units ++ deepseek.optional ++ deepseek.release ++ muse_glimmer.units),
        &catalog.fast_math_allowlist,
    );
}
