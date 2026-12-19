const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_exponent_pack/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-kv-exponent-pack-host", "Lossless BF16/FP16 exponent-plane KV compression and integrity")
        .dependOn(&b.addRunArtifact(tests).step);
}
