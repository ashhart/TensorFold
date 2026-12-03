//! Export the generated Ergo modules for an offline SPIR-V validator or driver compile.
const std = @import("std");
const k = @import("kernels_ergo.zig");
const spv = @import("spv.zig");

test "export Ergo SPIR-V modules" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    try std.Io.Dir.cwd().createDirPath(io, "zig-out/ergo-spv");
    const entries = .{
        .{ "rms", k.spvErgoRmsNormBf16 },
        .{ "residual", k.spvErgoResidualNorm },
        .{ "qk", k.spvErgoQkNormInterleavedRope },
        .{ "router", k.spvErgoSigmoidTopkRouter },
        .{ "relu", k.spvErgoRelu2 },
        .{ "expert", k.spvErgoExpertRmsNormSum },
    };
    inline for (entries) |entry| {
        const words = try entry[1](a);
        defer a.free(words);
        try spv.validateModule(words);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = "zig-out/ergo-spv/" ++ entry[0] ++ ".spv", .data = std.mem.sliceAsBytes(words) });
    }
}
