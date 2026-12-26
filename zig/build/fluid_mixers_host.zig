//! Host tests of the five token mixers' planes, one paged state and exact skip, in Debug and ReleaseSafe.
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step("test-fluid-mixers-host", "GQA, MLA, GDN, Mamba and DSA state sizes, freeze, thaw, fork, rollback and exact skip");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/core/fluid_mixers_host_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"fluid mixers:"} }));
        step.dependOn(&run.step);
    }
    test_step.dependOn(step);
}
