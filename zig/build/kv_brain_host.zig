//! test-kv-brain-host: cross-restart content-addressed NVMe KV Brain core (std only, no GPU).
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const debug_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_brain/kv_brain.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    const safe_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_brain/kv_brain.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const step = b.step(
        "test-kv-brain-host",
        "Cross-restart NVMe KV Brain: Merkle prefix diff, UTF-8 boundary safety, torn-write recovery, LRU/pins and OOM",
    );
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = debug_mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = safe_mod })).step);
    test_step.dependOn(step);
}
