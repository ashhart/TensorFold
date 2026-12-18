const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/zero_trust/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-zero-trust-host", "Body-read deadlines, keyless bind refusal and authenticated peer rendezvous")
        .dependOn(&b.addRunArtifact(tests).step);
}
