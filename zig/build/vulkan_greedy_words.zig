const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const t = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/vulkan/greedy_scan_words.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) });
    const step = b.step("test-vulkan-greedy-words", "Exact Vulkan greedy readback checker and refusal-preserving controls, without headers or a GPU");
    step.dependOn(&b.addRunArtifact(t).step);
    all.dependOn(step);
}
