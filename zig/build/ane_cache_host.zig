//! Host tests for the cross-process macOS ANE compile cache (no Metal or ANE hardware required).
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/ane_cache.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-ane-cache-host", "Persistent ANE compile cache: keys, flock, manifest hashes, LRU and opt-outs")
        .dependOn(&run.step);
}
