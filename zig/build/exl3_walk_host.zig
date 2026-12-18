//! Exercise the unchanged public loaders against recording resources, without a Metal SDK or device.
const std = @import("std");
pub fn add(b: *std.Build) void {
    const target = b.graph.host;
    const multi_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/exl3_fast_multi_ref.zig"),
        .target = target,
    }) }));
    b.step("test-exl3-multi-oracle-host", "Integer EXL3 multi-row planner ABI, buckets and route placement without Metal").dependOn(&multi_ref.step);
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
    const multi_root = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_fast_multi.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = real_metal }, .{ .name = "tensorfold", .module = actual }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, .debug) } },
    });
    const multi_host = b.addRunArtifact(b.addTest(.{ .root_module = multi_root, .filters = &.{"EXL3 multi contract host:"} }));
    b.step("test-exl3-multi-contract-host", "EXL3 numerical contract stress margins and source control witnesses without Metal").dependOn(&multi_host.step);
    const compile_root = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("exl3-multi-compile.zig", "export fn registeredExl3Multi() usize { return @intFromPtr(&@import(\"suite\").Suite.create); }\n"),
        .target = target,
        .link_libc = true,
        .imports = &.{.{ .name = "suite", .module = multi_root }},
    });
    const multi_object = b.addObject(.{ .name = "exl3-multi-contract-host", .root_module = compile_root });
    _ = multi_object.getEmittedBin();
    b.step("compile-exl3-multi-contract-host", "Compile every new EXL3 numerical hook and its registration without linking or device work").dependOn(&multi_object.step);
    const exl3_host = b.step("test-exl3-host", "EXL3 format, loader, dispatch and numerical contract witnesses without a device");
    exl3_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core })).step);
    const fast_host = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_fast.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = real_metal }, .{ .name = "kernel_sources", .module = sources } } });
    exl3_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fast_host, .filters = &.{ "exl3_fast dispatch", "chip-aware moe128", "ungrouped row threshold" } })).step);
    exl3_host.dependOn(&multi_object.step);
    exl3_host.dependOn(&multi_ref.step);
    exl3_host.dependOn(&multi_host.step);
    const contract_host = b.addRunArtifact(b.addTest(.{ .root_module = @import("kernel_contract.zig").module(b, target, .debug) }));
    b.step("contract-host", "Kernel gate logic, numerical references and registered launch records without devices").dependOn(&contract_host.step);
    const fixture = b.addTest(.{ .emit_object = true, .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_row.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = real_metal }, .{ .name = "tensorfold", .module = actual }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, .ReleaseSafe) } } }) });
    _ = fixture.getEmittedBin();
    b.step("test-exl3-walk-contract-host", "Emit all real EXL3 Metal paired fixtures without shader execution").dependOn(&fixture.step);
    const compare = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/exl3_split_checks.zig"), .target = target, .optimize = .ReleaseSafe }) }));
    b.step("test-exl3-split-checks-host", "Strict raw-byte comparator and borrowed split-state lifetime controls").dependOn(&compare.step);
}

pub fn compileRunner(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const target = metal.resolved_target orelse b.graph.host;
    const sources = engine.import_table.get("kernel_sources").?;
    const runner = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_main.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, .debug) } },
    });
    runner.addImport("h3_kernels", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") }));
    runner.addAnonymousImport("ling_metal", .{ .root_source_file = b.path("zig/kernels/metal/ling/sources.zig") });
    runner.addAnonymousImport("ling_route", .{ .root_source_file = b.path("zig/src/families/ling/route.zig") });
    @import("kernel_contract.zig").metalRootImports(b, engine, runner);
    runner.addImport("masked_sources", b.createModule(.{ .root_source_file = b.path("zig/masked_value_sources.zig"), .imports = &.{.{ .name = "kernel_sources", .module = sources }} }));
    const root = b.createModule(.{ .root_source_file = b.path("zig/gemma4_contract_compile.zig"), .target = target, .link_libc = true, .imports = &.{.{ .name = "runner", .module = runner }} });
    const object = b.addObject(.{ .name = "dsv41-metal-contract-host", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-dsv41-metal-contract-host", "Compile the real Metal runner through all DeepSeek numerical registrations without device execution").dependOn(&object.step);
}
