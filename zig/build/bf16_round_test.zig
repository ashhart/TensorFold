//! Build steps for the shared Metal NaN-quieting round-to-even BF16 helper host and GPU tests (#2251).
const std = @import("std");

fn loop4hcMod(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = target, .optimize = optimize, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    const graph = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = target, .optimize = optimize });
    const ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = target, .optimize = optimize });
    const shared = b.createModule(.{ .root_source_file = b.path("zig/qwen4_qwen27_dflash.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    return b.createModule(.{ .root_source_file = b.path("zig/qwen4_pure_family.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "hybrid_graph", .module = graph }, .{ .name = "hybrid_ngram", .module = ngram }, .{ .name = "qwen27_dflash", .module = shared } } });
}

pub fn hostTest(b: *std.Build, parent: *std.Build.Step) void {
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    const run = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/bf16_round_host_test.zig"),
            .target = b.graph.host,
            .optimize = .debug,
            .link_libc = true,
            .imports = &.{
                .{ .name = "kernel_sources", .module = sources },
                .{ .name = "qwen4_loop4hc", .module = loop4hcMod(b, b.graph.host, .debug) },
            },
        }),
        .filters = &.{"bf16 round host:"},
    }));
    run.has_side_effects = true;
    b.step("test-bf16-round-host", "Verify shared BF16 rounding helper inlining and symbols without a GPU").dependOn(&run.step);
    parent.dependOn(&run.step);
}

pub fn metalTest(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal_mod: *std.Build.Module, sources: *std.Build.Module) void {
    const t = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/metal_bf16_round_exact.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "metal", .module = metal_mod },
                .{ .name = "kernel_sources", .module = sources },
                .{ .name = "qwen4_loop4hc", .module = loop4hcMod(b, target, optimize) },
            },
        }),
        .filters = &.{"bf16 round exact:"},
    });
    const run = b.addRunArtifact(t);
    run.has_side_effects = true;
    b.step("test-bf16-round-exact", "Verify EXL3 and Loop4-HC BF16 rounding bit-exactness and failing controls on Metal").dependOn(&run.step);
}
