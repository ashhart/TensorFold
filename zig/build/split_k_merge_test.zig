//! Build steps for the shared Metal split-K attention merge host and GPU tests (#2251).
const std = @import("std");

pub fn hostTest(b: *std.Build, parent: *std.Build.Step) void {
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    const run = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/split_k_merge_host_test.zig"),
            .target = b.graph.host,
            .optimize = .debug,
            .imports = &.{.{ .name = "kernel_sources", .module = sources }},
        }),
        .filters = &.{"split-k merge host:"},
    }));
    run.has_side_effects = true;
    b.step("test-split-k-merge-host", "Verify shared split-K merge source inlining and contracts without a GPU").dependOn(&run.step);
    parent.dependOn(&run.step);
}

pub fn metalTest(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal_mod: *std.Build.Module, sources: *std.Build.Module) void {
    const t = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/metal_split_k_merge_exact.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "metal", .module = metal_mod },
                .{ .name = "kernel_sources", .module = sources },
            },
        }),
        .filters = &.{"split-k merge exact:"},
    });
    const run = b.addRunArtifact(t);
    run.has_side_effects = true;
    b.step("test-split-k-merge-exact", "Verify Qwen3.5 and Gemma 4 split-K merge byte equality and failing controls on Metal").dependOn(&run.step);
}
