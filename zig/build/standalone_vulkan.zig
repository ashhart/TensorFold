//! The #6333 standalone Qwen4 module assembled for the release entry wrapper.
const std = @import("std");
/// `path` null embeds empty images, which the runtime refuses: compile checks only.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize, vulkan: *std.Build.Module, path: ?[]const u8) *std.Build.Module {
    const assets = b.addWriteFiles();
    const names = .{
        "dense",            "hc_sum",     "hc_norm",     "hc_mix",         "hc_activation",     "hc_writeback",     "hc_swiglu",
        "ple_gate",         "ple_conv",   "gdn_prepare", "gdn_recurrence", "gdn_output",        "qsa_prepare",      "qsa_pool",
        "qsa_score",        "qsa_select", "qsa_parts",   "qsa_merge",      "tfq6_prepare_bf16", "tfq6_prepare_f32", "tfq6_project_bf16",
        "tfq6_project_f32", "route",      "mix",         "expert_act",     "finite_logits",     "argreduce_chunk",  "argreduce_combine",
        "ple_gate_shuffle",
    };
    var declarations: []const u8 = "";
    inline for (names) |name| {
        const file = name ++ ".spv";
        _ = if (path) |dir| assets.addCopyFile(.{ .cwd_relative = b.pathJoin(&.{ dir, file }) }, file) else assets.add(file, "");
        declarations = b.fmt("{s}pub const {s} align(4) = @embedFile(\"{s}\").*;\n", .{ declarations, name, file });
    }
    const images = b.createModule(.{ .root_source_file = assets.add("qwen4_spirv.zig", declarations) });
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
