//! The published Qwen4-35B-A3B-FP8 config.json through the qwen4_moe CUDA admission, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, family: *std.Build.Module, all: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_config_qwen4_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var imports = family.import_table.iterator();
    while (imports.next()) |e| root.addImport(e.key_ptr.*, e.value_ptr.*);
    root.addAnonymousImport("qwen4_fp8_config", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/config.json") });
    const step = b.step("test-flashnext-qwen4-fp8-config-host", "The published Qwen4-35B-A3B-FP8 config admits as qwen4_moe FP8, and one-field mutations are refused by name");
    // this file's tests and cuda_heads': other files' own tests at qwen4_moe assume Flash Next's constants
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "qwen4 fp8 config:", "the full heads' widths", "half the heads:", "half the heads at any shape", "one rank holds the whole layer" } })).step);
    const sizing = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_prefill_sizing_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var sizing_imports = family.import_table.iterator();
    while (sizing_imports.next()) |e| sizing.addImport(e.key_ptr.*, e.value_ptr.*);
    const prefill_sizing = b.addRunArtifact(b.addTest(.{ .root_module = sizing, .filters = &.{ "fixed target state accounts", "independent Qwen4 fixed-state", "VMM mapped backing counts only committed extents", "Qwen4 recurrent page run", "Qwen4 prefill format", "scratch growth refusal", "successful scratch growth records widths", "allocation telemetry distinguishes failures and successes by origin", "actual resident and borrowed fixed-state", "prefill profile counts", "profile-enabled and disabled plans preserve passRows", "disabled prefill profile", "pass memory accounting", "context length and active chunk width scale independent components", "loop-adapter attention slots are included in attention and prefix snapshot bytes", "TF_FLASHNEXT_CHUNK", "server of one stream", "a pass takes the solo rows" } }));
    const prefill_sizing_step = b.step("test-flashnext-prefill-sizing-host", "Flash Next and explicit Qwen4 chunk, scratch, profile and fixed-state accounting without a GPU");
    prefill_sizing_step.dependOn(&prefill_sizing.step);
    all.dependOn(prefill_sizing_step);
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
