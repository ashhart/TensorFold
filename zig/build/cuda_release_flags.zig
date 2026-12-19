//! Release CUDA images carry no source line information and keep fast-math pinned to the TFQ allowlist.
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

test "release CUDA flags restrict fast-math to the pinned TFQ allowlist across all image sets" {
    try catalog.checkFastMathAllowlist(
        &(catalog.kernels ++ catalog.standalone ++ deepseek.units ++ deepseek.optional ++ deepseek.release ++ muse_glimmer.units),
        &catalog.fast_math_allowlist,
    );
}
