//! Emit the complete real Metal fixture entry on Linux without linking Apple frameworks or compiling shaders.
const std = @import("std");
pub fn steps(b: *std.Build) void {
    const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = target, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target });
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_ngram_fixture_compile.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "qwen4", .module = @import("qwen4.zig").module(b, target, .Debug, core) }, .{ .name = "metal", .module = metal }, .{ .name = "lanes", .module = lanes } } });
    const object = b.addObject(.{ .name = "qwen4-ngram-fixture", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-qwen4-ngram-fixture", "Compile complete Metal device entry including K4/BF16 paired gate, without SDK link or execution").dependOn(&object.step);
}

pub fn host(b: *std.Build, core: *std.Build.Module, family: *std.Build.Module) *std.Build.Step {
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_ngram_fixture_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{
        .{ .name = "core", .module = core },
        .{ .name = "hybrid_ngram", .module = family.import_table.get("hybrid_ngram").? },
        .{ .name = "hybrid_graph", .module = family.import_table.get("hybrid_graph").? },
        .{ .name = "qwen27_dflash", .module = family.import_table.get("qwen27_dflash").? },
    } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Qwen4 EXL3 K4"} }));
    run.has_side_effects = true;
    const step = b.step("test-qwen4-ngram-fixture-host", "Real K4/K8 Reader, placement, scalar/batch BF16 reference and malformed sidecar checks");
    step.dependOn(&run.step);
    return step;
}
