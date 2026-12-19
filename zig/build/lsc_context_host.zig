const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step(
        "test-lsc-context-host",
        "Byte-exact LSC hysteretic KV boundary trimming and canonical replay tests without a GPU",
    );
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |optimize| {
        const tests = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/core/lsc_context/root.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }) });
        step.dependOn(&b.addRunArtifact(tests).step);
    }
}
