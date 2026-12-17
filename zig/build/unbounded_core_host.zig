//! `test-unbounded-concurrency-core-host`: `--parallel` and fit, shared KV and lanes past 16 streams, no devices.
const std = @import("std");

pub fn steps(b: *std.Build, lanes: *std.Build.Module, api: *std.Build.Module) void {
    const step = b.step("test-unbounded-concurrency-core-host", "Unbounded --parallel, shared KV and lane passes past 16 streams, bit-exact to solo");
    for ([_][]const u8{ "zig/src/core/parallel.zig", "zig/src/core/fit_request.zig", "zig/src/core/shared_kv.zig" }) |root| {
        const m = b.createModule(.{ .root_source_file = b.path(root), .target = b.graph.host, .optimize = .Debug });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    }
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"unbounded streams:"} })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"unbounded streams:"} })).step);
}
