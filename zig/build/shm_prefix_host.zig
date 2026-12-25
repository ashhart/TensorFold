const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/shm_prefix/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    }) });
    b.step("test-shm-prefix-host", "Prompt prefixes shared between processes: layout, seqlock, publisher and reader")
        .dependOn(&b.addRunArtifact(tests).step);
}
