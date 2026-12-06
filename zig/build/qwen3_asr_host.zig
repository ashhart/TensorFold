//! Qwen3-ASR's host parts: config, tensors, mel rows and the float64 tower, no GPU.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const host = b.graph.host;
    const family = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_asr/qwen3_asr.zig"), .target = host, .link_libc = true });
    const checks = b.step("test-qwen3-asr-host", "Qwen3-ASR config, tensor names, mel rows and reference ops");
    checks.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
    all.dependOn(checks);
    exlr8Steps(b, all);
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = host, .link_libc = true });
    // core for its Checkpoint: a folder's shards (the 1.7B's two) as one name space, as the CUDA load opens them
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    core.addImport("tokenizer", tokenizer);
    const tool = b.addExecutable(.{ .name = "tf-qwen3-asr-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen3_asr_check.zig"),
        .target = host,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{ .{ .name = "qwen3_asr", .module = family }, .{ .name = "core", .module = core }, .{ .name = "tokenizer", .module = tokenizer } },
    }) });
    b.installArtifact(tool);
    b.step("tf-qwen3-asr-check", "Check a Qwen3-ASR checkpoint and its float64 tower against a tools/zig/qwen3_asr_case.py case")
        .dependOn(&b.addInstallArtifact(tool, .{}).step);
}

/// Kindling AI's EXLR8 Qwen3-ASR release: real-header placement (given the headers and config) and a synthetic release.
pub fn exlr8Steps(b: *std.Build, all: *std.Build.Step) void {
    const options = b.addOptions();
    options.addOption([]const u8, "headers", b.option([]const u8, "qwen3-asr-exlr8-headers", "Every safetensors header of the EXLR8 Qwen3-ASR release, as one JSON object") orelse "");
    options.addOption([]const u8, "config", b.option([]const u8, "qwen3-asr-exlr8-config", "The EXLR8 Qwen3-ASR release's config.json") orelse "");
    const step = b.step("test-qwen3-asr-exlr8-host", "Place the EXLR8 Qwen3-ASR release's tensors and decode a synthetic release to BF16 slots");
    for ([_][]const u8{ "zig/qwen3_asr_exlr8_host.zig", "zig/qwen3_asr_exlr8_release_host.zig" }) |file| {
        const root = b.createModule(.{ .root_source_file = b.path(file), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
        root.addOptions("qwen3_asr_exlr8_inputs", options);
        // the core's EXLR8 decoder and the shared Qwen EXLR8 checks as modules, so only this file's tests run
        root.addImport("asr_exlr8_core", b.createModule(.{ .root_source_file = b.path("zig/src/core/exlr8.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true }));
        root.addImport("asr_qwen_exlr8", b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen_shared/qwen_exlr8.zig"), .target = b.graph.host, .optimize = .ReleaseSafe }));
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
        run.setCwd(b.path("."));
        step.dependOn(&run.step);
    }
    all.dependOn(step);
}
