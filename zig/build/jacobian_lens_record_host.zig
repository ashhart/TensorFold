//! Host-only Debug and ReleaseSafe test step for #3788 Jacobian-lens --record plumbing and Qwen3.5 readback.
const std = @import("std");

pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, mods: anytype, native: *std.Build.Module, server_tests: *std.Build.Module, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-jacobian-lens-record-host", "Jacobian-lens --record resolution, Qwen3.5 >8-layer host readback and drafted forwarding");
    const core_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/jacobian_lens.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    const lanes_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    const qwen_mod = if (optimize == .debug) mods.qwen35 else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("zig/src/families/qwen3_5/cuda.zig"),
            .target = host,
            .optimize = optimize,
            .link_libc = true,
        });
        for (mods.qwen35.import_table.keys(), mods.qwen35.import_table.values()) |k, v| m.addImport(k, v);
        break :blk m;
    };
    const record_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/native/cuda_record.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    for (native.import_table.keys(), native.import_table.values()) |k, v| record_mod.addImport(k, v);
    const server_mod = if (optimize == .debug) server_tests else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("zig/src/server/root.zig"),
            .target = host,
            .optimize = optimize,
            .link_libc = true,
        });
        for (server_tests.import_table.keys(), server_tests.import_table.values()) |k, v| m.addImport(k, v);
        break :blk m;
    };
    _ = cuda;
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core_mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes_mod, .filters = &.{ "drafted wrapper forwards", "recorded taps and emitted tokens", "recorded replies equal unrecorded" } })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen_mod, .filters = &.{ "qwen3_5 setTaps:", "qwen3_5 planTaps:", "qwen3_5 readRingHost:", "qwen3_5 Lanes prepareFeatures", "qwen3_5 record ownership:" } })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = record_mod, .filters = &.{"cuda_record "} })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_mod, .filters = &.{"record-lens:"} })).step);
}
