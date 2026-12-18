const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_transfer/kv_transfer_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-kv-transfer-host", "Exact KV envelopes, transfer leases, role planning and link recovery");
    step.dependOn(&b.addRunArtifact(tests).step);
}
