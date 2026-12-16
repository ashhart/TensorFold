//! test-manifold-kv-host: ManifoldKV layer 1 KV-cache primitives (std only, no device), in Debug and ReleaseSafe.
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const what = "ManifoldKV: FWHT-256, Lloyd-Max 2-5 bit codes, FP16 sinks, refusals and byte layout";
    const step = b.step("test-manifold-kv-host", what);
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const src = b.path("zig/src/core/manifold_kv.zig");
        const root = b.createModule(.{ .root_source_file = src, .target = b.graph.host, .optimize = mode });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
    test_step.dependOn(step);
}
