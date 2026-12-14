//! Exercise the unchanged public loaders against recording resources, without a Metal SDK or device.
const std = @import("std");
pub fn add(b: *std.Build) void {
    const target = b.graph.host;
    const metal = b.createModule(.{ .root_source_file = b.path("zig/tests/exl3_walk_metal.zig"), .target = target });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("exl3-walk-empty.zig", "pub const bytes = \"\";\n") });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"), .target = target });
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "core", .module = core } };
    const projection = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_metal_exports.zig"), .target = target, .imports = imports });
    const config = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/config.zig"), .target = target });
    const dsv = b.createModule(.{ .root_source_file = b.addWriteFiles().add("exl3-walk-dsv.zig", "pub const config = @import(\"config\");\n"), .target = target, .imports = &.{.{ .name = "config", .module = config }} });
    const lane = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/metal/exl3_lane.zig"), .target = target, .imports = imports });
    lane.addImport("dsv41", dsv);
    lane.addImport("exl3_proj", projection);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/exl3_walk_host.zig"), .target = target, .optimize = .ReleaseSafe, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "exl3_proj", .module = projection }, .{ .name = "lane", .module = lane } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"EXL3 walk isolation:"} }));
    run.has_side_effects = true;
    run.setCwd(b.path("."));
    b.step("test-exl3-walk-isolation-host", "Actual core/DeepSeek default library isolation and optional fallback controls").dependOn(&run.step);
    const real_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target });
    const actual = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_metal_exports.zig"), .target = target, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = real_metal }, .{ .name = "kernel_sources", .module = sources } } });
    const fixture = b.addTest(.{ .emit_object = true, .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_row.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = real_metal }, .{ .name = "tensorfold", .module = actual }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, .ReleaseSafe) } } }) });
    _ = fixture.getEmittedBin();
    b.step("test-exl3-walk-contract-host", "Emit all real EXL3 Metal paired fixtures without shader execution").dependOn(&fixture.step);
    const compare = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/exl3_split_checks.zig"), .target = target, .optimize = .ReleaseSafe }) }));
    b.step("test-exl3-split-checks-host", "Strict raw-byte comparator and borrowed split-state lifetime controls").dependOn(&compare.step);
}
