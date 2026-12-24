//! Qwen vision tower tensor loading through small synthetic safetensors, and video settings, without a driver or GPU.
const std = @import("std");

pub fn host(b: *std.Build, core: *std.Build.Module, qwen_vision: *std.Build.Module, all: *std.Build.Step) void {
    const diagnostics = b.createModule(.{
        .root_source_file = b.path("zig/src/vision/qwen_cuda_weights_logs.zig"),
        .target = b.graph.host,
    });
    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/vision/qwen_cuda_weights_test.zig"),
            .target = b.graph.host,
            .link_libc = true,
            .imports = &.{
                .{ .name = "core", .module = core },
                .{ .name = "qwen_weights_diagnostics", .module = diagnostics },
            },
        }),
        .filters = &.{"Qwen tower weights:"},
        .test_runner = .{ .path = b.path("zig/qwen_vision_weights_runner.zig"), .mode = .simple },
    });
    const run = b.addRunArtifact(tests);
    b.step("test-qwen-vision-weights-host", "Both checkpoint names and byte layouts without a device").dependOn(&run.step);
    all.dependOn(&run.step);
    const video_settings = b.addRunArtifact(b.addTest(.{ .root_module = qwen_vision, .filters = &.{"Qwen video settings:"} }));
    b.step("test-qwen-video-settings-host", "Optional video processor reads preserve default callers").dependOn(&video_settings.step);
    all.dependOn(&video_settings.step);
    const attention = b.addRunArtifact(b.addTest(.{ .root_module = qwen_vision, .filters = &.{"Qwen vision attention:"} }));
    b.step("test-qwen-vision-attention-host", "Vision attention selects only the exact scalar kernels").dependOn(&attention.step);
    all.dependOn(&attention.step);
}
