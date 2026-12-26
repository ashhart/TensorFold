//! Host step for the NVFP4 expert catalog and its uncached reader.
const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = b.graph.host, .optimize = .debug });
    const ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = b.graph.host, .optimize = .debug });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_expert_source_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "hybrid_ngram", .module = ngram } },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const step = b.step("test-qwen4-expert-source-host", "Qwen4 NVFP4 expert catalog and exact uncached expert reads, without a GPU");
    step.dependOn(&run.step);
    parent.dependOn(step);
}
