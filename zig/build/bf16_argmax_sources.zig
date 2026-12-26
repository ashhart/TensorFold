//! The greedy-pick sources the integer BF16 order test pins, copied beside one index so embeds stay in module.
const std = @import("std");

/// One shipped greedy pick: a short label and the repository path its text is embedded from.
pub const files = [_][2][]const u8{
    .{ "glm_glue", "kernels/metal/glm/glue.metal" },
    .{ "flint_glue", "kernels/metal/flint/glue.metal" },
    .{ "kimi_norms", "kernels/metal/kimi/norms.metal" },
    .{ "nemotron_glue", "kernels/metal/nemotron/glue.metal" },
    .{ "nemotron_round", "kernels/metal/nemotron/round.metal" },
    .{ "nemotron_tree", "kernels/metal/nemotron/tree.metal" },
    .{ "qwen4_bf16_proj_fused", "kernels/metal/qwen4/bf16_proj_fused.metal" },
    .{ "qwen35_fused", "kernels/metal/qwen3_5/fused.metal" },
    .{ "hy4_flash_rows", "kernels/metal/hy4_flash/rows.metal" },
    .{ "core_pair_rows", "kernels/metal/core/pair_rows.metal" },
    .{ "core_tree_round", "kernels/metal/core/tree_round.metal" },
    .{ "core_bf16_argmax", "kernels/metal/core/bf16_argmax.metal" },
    .{ "ops_argmax", "kernels/metal/ops/argmax.metal" },
    .{ "cuda_qwen35_argmax", "kernels/cuda/qwen35_argmax.cuh" },
    .{ "cuda_tree_round", "kernels/cuda/tree_round.cu" },
    .{ "cuda_uocr_decoder", "kernels/cuda/uocr_decoder.cuh" },
    .{ "cuda_uocr_common", "kernels/cuda/uocr_common.cuh" },
    .{ "cuda_glm_glue_rows", "kernels/cuda/glm_glue_rows.cuh" },
    .{ "vulkan_argreduce_chunk", "kernels/vulkan/argreduce_chunk.comp" },
    .{ "qwen4_metal_draw", "src/families/qwen4/metal_draw.zig" },
};

/// A module of the copied sources, one name and one text each, as the pin test reads them.
pub fn module(b: *std.Build) *std.Build.Module {
    const dir = b.addWriteFiles();
    var names: []const u8 = "";
    var texts: []const u8 = "";
    for (files) |f| {
        _ = dir.addCopyFile(b.path(b.fmt("zig/{s}", .{f[1]})), f[1]);
        names = b.fmt("{s}\n    \"{s}\",", .{ names, f[1] });
        texts = b.fmt("{s}\n    @embedFile(\"{s}\"),", .{ texts, f[1] });
    }
    const index = b.fmt("pub const names = [_][]const u8{{{s}\n}};\npub const texts = [_][]const u8{{{s}\n}};\n", .{ names, texts });
    return b.createModule(.{ .root_source_file = dir.add("pick_sources.zig", index), .target = b.graph.host });
}
