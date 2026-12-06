//! The published Qwen4-35B-A3B-FP8 config.json through the qwen4_moe CUDA admission, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, family: *std.Build.Module, all: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_config_qwen4_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var imports = family.import_table.iterator();
    while (imports.next()) |e| root.addImport(e.key_ptr.*, e.value_ptr.*);
    root.addAnonymousImport("qwen4_fp8_config", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/config.json") });
    const step = b.step("test-flashnext-qwen4-fp8-config-host", "The published Qwen4-35B-A3B-FP8 config admits as qwen4_moe FP8, and one-field mutations are refused by name");
    // only this file's tests: the qwen4_moe instances of the imported files' own tests assume Flash Next's constants
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"qwen4 fp8 config:"} })).step);
    all.dependOn(step);
}
