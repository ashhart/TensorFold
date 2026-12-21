//! Focused host tests for XKV1 lossless wire framing, TraCT cxl_shm pool, and OECP step telemetry without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const host = b.graph.host;
    const xkv1_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/xkv1_test.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    const cxl_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/cxl_kv_pool_test.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    const fence_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/cxl_kv_pool_fence_test.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    const json_mod = @import("server.zig").json(b, host, optimize);
    const metrics_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/server/oecp_metrics.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "json", .module = json_mod }},
    });
    const step = b.step(
        "test-oecp-cxl-host",
        "Lossless XKV1 wire framing, TraCT cxl_shm pool, and OECP step telemetry tests without a GPU",
    );
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = xkv1_mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cxl_mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fence_mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metrics_mod })).step);
}
