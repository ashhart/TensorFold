const std = @import("std");

pub fn addSteps(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.step(
        "test-muse-glimmer-host",
        "Check Muse-Glimmer-1.5 config, manifest validation, and 4-layer exact reference without Metal",
    );
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("src/muse_glimmer_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        }) }));
        host.dependOn(&run.step);
    }
    test_step.dependOn(host);
}
