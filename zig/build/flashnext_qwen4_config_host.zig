//! The published Qwen4-35B-A3B-FP8 config.json through the qwen4_moe CUDA admission, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, family: *std.Build.Module, all: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_config_qwen4_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var imports = family.import_table.iterator();
    while (imports.next()) |e| root.addImport(e.key_ptr.*, e.value_ptr.*);
    root.addAnonymousImport("qwen4_fp8_config", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/config.json") });
    root.addAnonymousImport("qwen4_nvfp4_config", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_nvfp4/config.json") });
    const step = b.step("test-flashnext-qwen4-fp8-config-host", "Check Qwen4 ModelOpt and FP8 configuration admission and head widths");
    // this file's tests and cuda_heads': other files' own tests at qwen4_moe assume Flash Next's constants
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "qwen4 fp8 config:", "qwen4 modelopt config:", "the full heads' widths", "half the heads:", "half the heads at any shape", "one rank holds the whole layer" } })).step);
    const dflash = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_flashnext_dflash2.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    if (family.import_table.get("cuda")) |m| dflash.addImport("cuda", m);
    if (family.import_table.get("core")) |m| dflash.addImport("core", m);
    dflash.addImport("flashnext", family);
    const dflash_step = b.step("test-flashnext-dflash2-contract-host", "Flash Next CUDA DFlash2 contract covers 11 launches and 13 planted controls");
    dflash_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = dflash, .filters = &.{"Flash Next CUDA DFlash2 contract"} })).step);
    const dflash_batch = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_flashnext_dflash2_batch.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    if (family.import_table.get("cuda")) |m| dflash_batch.addImport("cuda", m);
    if (family.import_table.get("core")) |m| dflash_batch.addImport("core", m);
    dflash_batch.addImport("flashnext", family);
    dflash_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = dflash_batch, .filters = &.{"Flash Next CUDA DFlash2 sampled-walk"} })).step);
    const ple_lanes = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_flashnext_ple_lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    if (family.import_table.get("cuda")) |m| ple_lanes.addImport("cuda", m);
    if (family.import_table.get("core")) |m| ple_lanes.addImport("core", m);
    ple_lanes.addImport("flashnext", family);
    dflash_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ple_lanes, .filters = &.{"Flash Next CUDA PLE/tail/tap"} })).step);
    step.dependOn(dflash_step);
    all.dependOn(step);
    @import("flashnext_head_mxfp8_host.zig").steps(b, family, all);
}
