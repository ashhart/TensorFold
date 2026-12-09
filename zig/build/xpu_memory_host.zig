//! Host tests of the XPU memory layouts: the attention row tiles and loader staging (runtime), Qwen3-ASR's arena.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, xpu: *std.Build.Module, core: *std.Build.Module) void {
    const host = b.graph.host;
    const runtime_tests = b.addRunArtifact(b.addTest(.{ .root_module = xpu }));
    b.step("test-xpu-runtime-host", "The XPU runtime's host tests (attention row tiles, loader staging) without devices").dependOn(&runtime_tests.step);
    const asr = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_asr/qwen3_asr_xpu.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "xpu", .module = xpu }, .{ .name = "core", .module = core } } });
    const asr_tests = b.addRunArtifact(b.addTest(.{ .root_module = asr, .filters = &.{"qwen3-asr xpu arena"} }));
    b.step("test-qwen3-asr-xpu-host", "Qwen3-ASR's XPU tower | language model arena layout without devices").dependOn(&asr_tests.step);
    all.dependOn(&asr_tests.step);
}
