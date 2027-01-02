//! The #6333 standalone Qwen4 module assembled for the release entry wrapper.
const std = @import("std");
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize, vulkan: *std.Build.Module, images: *std.Build.Module) *std.Build.Module {
    const core = @import("vulkan.zig").coreModule(b, target, optimize);
    const qwen4 = b.createModule(.{
        .root_source_file = b.path("zig/vulkan_qwen4_standalone.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vulkan", .module = vulkan },
            .{ .name = "qwen4_spirv", .module = images },
            .{ .name = "core", .module = core },
            .{ .name = "fsr", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/fsr/fsr.zig"), .target = target, .optimize = optimize, .link_libc = true }) },
            .{ .name = "tokenizer", .module = core.import_table.get("tokenizer").? },
            .{ .name = "hybrid_ngram", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = target }) },
            .{ .name = "hybrid_graph", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = target }) },
        },
    });
    const main = b.createModule(.{
        .root_source_file = b.path("engines/vulkan_tf/src/qwen4_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "qwen4_ultra", .module = qwen4 }},
    });
    if (target.result.os.tag == .windows) {
        main.linkSystemLibrary("kernel32", .{});
        main.linkSystemLibrary("ws2_32", .{});
    } else if (target.result.os.tag == .linux) {
        main.linkSystemLibrary("dl", .{});
    }
    return main;
}
