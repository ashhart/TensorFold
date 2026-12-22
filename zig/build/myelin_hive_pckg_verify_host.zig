const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/myelin/hive_pckg_verify_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-myelin-hive-pckg-verify-host", "PCKG v1 verifier, hardware matcher, static kernel screen and candidate ranker")
        .dependOn(&run.step);
}
