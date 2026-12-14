//! Release-server refusal controls use the real admission and a private environment provider.
const std = @import("std");
pub fn tests(b: *std.Build, all: *std.Build.Step, api: *std.Build.Module, nemotron: *std.Build.Module, qwen35: *std.Build.Module) void {
    const env = b.createModule(.{ .root_source_file = b.path("zig/cuda_release_refusal_env.zig"), .target = b.graph.host });
    const refusal = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_refusal.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "nemotron", .module = nemotron }, .{ .name = "qwen35", .module = qwen35 }, .{ .name = "sys", .module = env } } });
    const root = b.createModule(.{ .root_source_file = b.path("zig/cuda_release_refusal_tests.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "release_refusal", .module = refusal }, .{ .name = "policy_env", .module = env } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "DeepSeek release:", "SM110 product:" } }));
    const sm110_root = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_sm110_refusal_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "nemotron", .module = nemotron }, .{ .name = "qwen35", .module = qwen35 }, .{ .name = "sys", .module = env } } });
    const sm110_run = b.addRunArtifact(b.addTest(.{ .root_module = sm110_root, .filters = &.{"SM110 product:"} }));
    const step = b.step("test-release-cuda-refusal-host", "CUDA release and SM110 product refusals without device work");
    step.dependOn(&run.step);
    step.dependOn(&sm110_run.step);
    all.dependOn(&run.step);
    all.dependOn(&sm110_run.step);
}
