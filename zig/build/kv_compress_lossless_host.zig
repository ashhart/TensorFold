const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_compress_lossless/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-kv-compress-lossless-host", "Bit-exact KV page compression and wire integrity without devices")
        .dependOn(&b.addRunArtifact(tests).step);
}
