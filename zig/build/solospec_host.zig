//! Host unit tests for SoloSpec core contracts in both Debug and ReleaseSafe modes.
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step("test-solospec-host", "SoloSpec adapter, schedule, mask, GDN guard and tree head contracts");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/solospec_host_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
        });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = mod, .filters = &.{"SoloSpec"} }));
        step.dependOn(&run.step);
    }
    test_step.dependOn(step);
}
