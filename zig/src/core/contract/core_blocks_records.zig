//! The core Metal blocks' launches (block_rows, moe_sigmoid, row_glue, nvfp4_round, sparse_rows, page_skip).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "core rows tf_block_rows", .threads = 128, .tg_memory = 0, .reserved = 128, .m1 = 128, .m2 = 128 },
    .{ .name = "core rows tf_block_glu", .threads = 128, .tg_memory = 0, .reserved = 128, .m1 = 128, .m2 = 128 },
    .{ .name = "core rows tf_block_down", .threads = 128, .tg_memory = 0, .reserved = 128, .m1 = 128, .m2 = 128 },
    .{ .name = "core glue tf_glue_embed", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "core glue tf_glue_rms", .threads = 256, .tg_memory = 32, .reserved = 256, .m1 = 256, .m2 = 256 },
    .{ .name = "core glue tf_glue_add_rms", .threads = 256, .tg_memory = 32, .reserved = 256, .m1 = 256, .m2 = 256 },
    .{ .name = "core glue tf_glue_qk", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core glue tf_moe_select", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "core glue tf_moe_plan", .threads = 1, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core glue tf_moe_combine", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "core fp4 tf_nvfp4_round", .threads = 64, .tg_memory = 0, .reserved = 64 },
    // core/entropy_weight_decode.metal: one SIMD group a strip of rows
    .{ .name = "core ewd tf_ewd_mxfp4_rows", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core ewd tf_ewd_fp8_rows", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core ewd tf_ewd_mxfp4_unpack", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core ewd tf_ewd_fp8_unpack", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core sel tf_index_scores_rows", .threads = 64, .tg_memory = 4096, .reserved = 64 },
    .{ .name = "core sel tf_topk_rows", .threads = 256, .tg_memory = 1072, .reserved = 256 },
    .{ .name = "core sel tf_index_lists", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "core skip tf_page_skip_seal", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core skip tf_page_skip_bound", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core skip tf_page_skip_first", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core skip tf_page_skip_near", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core skip tf_page_skip_split", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core skip tf_page_skip_merge", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "core skip tf_page_skip_rest", .threads = 32, .tg_memory = 0, .reserved = 32 },
};

test "the core Metal blocks' launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
