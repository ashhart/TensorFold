const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/stream_load_files.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    }) });
    b.step("test-stream-load-host", "Weights streamed in forward order: read plan, readiness barrier and window")
        .dependOn(&b.addRunArtifact(tests).step);
}
