//! Host test step for opt-in Qwen4 sparse-index state persistence in exact SSD prompt cache images.
const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    const suite = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen4/ssd_sparse_state_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = suite }));
    const step = b.step("test-qwen4-ssd-sparse-state-host", "Opt-in Qwen4 sparse-index SSD prompt image round-trip, faults, mutations, and env refusals");
    step.dependOn(&run.step);
    parent.dependOn(step);
}
