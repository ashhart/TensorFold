const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/ue8m0_codec/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const step = b.step("test-ue8m0-codec-host", "Bit-exact UE8M0 hybrid row codec, malformed inputs and allocation failures");
    step.dependOn(&tests.step);
    all.dependOn(step);
}
