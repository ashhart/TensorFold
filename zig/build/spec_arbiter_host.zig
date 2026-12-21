const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/spec_arbiter/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run_arbiter = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const ane_advisor = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/ane_advisor.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run_ane = b.addRunArtifact(b.addTest(.{ .root_module = ane_advisor }));

    const spec_step = b.step(
        "test-spec-arbiter-host",
        "Pure-integer zero-drift speculative strategy arbiter, bandit, and ANE seqlock host checks",
    );
    spec_step.dependOn(&run_arbiter.step);
    spec_step.dependOn(&run_ane.step);

    b.step("test-ane-advisor-host", "Off-GPU-bus ANE advisory acquire/release seqlock host checks")
        .dependOn(&run_ane.step);
}
