const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-stream-load-host", "Weights streamed in forward order: read plan, barrier, window, and live checkpoint loader");
    for ([_][]const u8{ "zig/src/core/stream_load_files.zig", "zig/src/core/checkpoint_stream_test.zig" }) |src| {
        const tests = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(src),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }) });
        step.dependOn(&b.addRunArtifact(tests).step);
    }
}
