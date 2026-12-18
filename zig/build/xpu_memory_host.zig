//! Host tests of the XPU memory layouts: attention row tiles, loader staging, Qwen3-ASR's arena, LFM3's timing stream.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, xpu: *std.Build.Module, core: *std.Build.Module) void {
    const host = b.graph.host;
    const runtime_tests = b.addRunArtifact(b.addTest(.{ .root_module = xpu }));
    b.step("test-xpu-runtime-host", "The XPU runtime's host tests (attention row tiles, loader staging) without devices").dependOn(&runtime_tests.step);
    const asr = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_asr/qwen3_asr_xpu.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "xpu", .module = xpu }, .{ .name = "core", .module = core } } });
    const asr_tests = b.addRunArtifact(b.addTest(.{ .root_module = asr, .filters = &.{ "qwen3-asr xpu arena", "qwen3-asr xpu lazy load" } }));
    b.step("test-qwen3-asr-xpu-host", "Qwen3-ASR's XPU tower | language model arena layout without devices").dependOn(&asr_tests.step);
    all.dependOn(&asr_tests.step);
    const lfm3 = b.addRunArtifact(b.addTest(.{ .root_module = @import("xpu.zig").lfm3Module(b, host, .debug, xpu), .filters = &.{ "lfm3 timing stream", "lfm3 kv growth" } }));
    b.step("test-lfm3-xpu-timing-host", "LFM3's XPU timing stream holds KV for its 16 positions only, without devices").dependOn(&lfm3.step);
    all.dependOn(&lfm3.step);
}
