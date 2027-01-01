//! Gate 5 launch records for Muse Glimmer 1.5 EXL3 fused rotation/QK-RoPE/norm/SwiGLU and unaligned embedding kernels.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "muse_glimmer exl3 fuse mg_exl3_rot_out_swiglu_rot_in", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = true },
    .{ .name = "muse_glimmer exl3 fuse mg_exl3_qkvg_rot_out_rope_kv", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = true },
    .{ .name = "muse_glimmer exl3 fuse mg_exl3_post_norm_rstd", .threads = 256, .tg_memory = 32, .reserved = 256, .offline = true },
    .{ .name = "muse_glimmer exl3 fuse mg_exl3_norm_rot_in_blk", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = true },
    .{ .name = "muse_glimmer exl3 fuse mg_exl3_rot_in", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = true },
    .{ .name = "muse_glimmer exl3 fuse mg_exl3_rot_out_post_norm_rot_in", .threads = 1024, .tg_memory = 8224, .reserved = 1024, .offline = true },
    .{ .name = "muse_glimmer exl3 fuse mg_exl3_attn_reduce_rot_in", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer exl3 ops mg_embed_rms_norm", .threads = 256, .tg_memory = 32, .reserved = 256, .offline = true },
    .{ .name = "muse_glimmer exl3 df mg_df_block_embed", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_qk_norm_rope_kv", .threads = 64, .tg_memory = 16, .reserved = 64, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_exl3_qkvg_rot_out_rope_kv", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_attn_split", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_attn_1pass_rot_in", .threads = 128, .tg_memory = 4160, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_attn_1pass16_rot_in", .threads = 512, .tg_memory = 16640, .reserved = 512, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_attn_split_gqa4", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_df_qk_norm_rope_kv", .threads = 64, .tg_memory = 16, .reserved = 64, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_tree_compact_kv", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer exl3 tree mg_df_tree_edges", .threads = 256, .tg_memory = 1088, .reserved = 256, .offline = true },
    .{ .name = "muse_glimmer exl3 gqa16 mg_tree_attn_split_gqa16", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = true },
    .{ .name = "muse_glimmer exl3 gqa16 mg_attn_decode_split_gqa16", .threads = 128, .tg_memory = 4096, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer exl3 gqa16 mg_attn_decode_split_gqa16_r2", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = true },
    .{ .name = "muse_glimmer exl3 tree_nax mg_tree_attn_nax_split", .threads = 64, .tg_memory = 0, .reserved = 64, .offline = false },
    .{ .name = "muse_glimmer exl3 tree_nax mg_attn_nax_split", .threads = 64, .tg_memory = 0, .reserved = 64, .offline = false },
    .{ .name = "muse_glimmer exl3 sample mg_tree_grammar_mask_f32", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = true },
    .{ .name = "muse_glimmer exl3 sample mg_tree_argmax_f32", .threads = 1024, .tg_memory = 256, .reserved = 1024, .offline = true },
    .{ .name = "muse_glimmer exl3 dfq8_nax mg_q8g64_nax_ks8_m2_bf16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "muse_glimmer exl3 dfq8_nax mg_q8g64_nax_ks8_m2_f32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "muse_glimmer exl3 dfq8_nax mg_q8g64_nax_ks8_m4_bf16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "muse_glimmer exl3 dfq8_nax mg_q8g64_nax_ks8_m4_f32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "muse_glimmer exl3 dfq8_nax mg_q8g64_nax_ks8_m2_gu_swiglu", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "muse_glimmer exl3 dfq8_nax mg_q4g64_nax_ks8_m2_f32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "muse_glimmer exl3 dfq8_nax mg_q4g64_nax_ks8_m4_f32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
};

test "Muse Glimmer EXL3 fused and unaligned embedding launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 32), records.len);
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
