//! DeepSeek V4.1 CSA2 attention launches: each source reserves its group size, which the launcher uses whole.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "dsv41 attn decode f32 tf_dsv41_attn_dec_f32", .threads = 160, .tg_memory = 12352, .reserved = 160 },
    .{ .name = "dsv41 attn decode bf16 tf_dsv41_attn_dec_bf16", .threads = 160, .tg_memory = 12352, .reserved = 160 },
    .{ .name = "dsv41 attn decode prefetch f32 tf_dsv41_attn_dec_pf_f32", .threads = 160, .tg_memory = 12352, .reserved = 160 },
    .{ .name = "dsv41 attn decode prefetch bf16 tf_dsv41_attn_dec_pf_bf16", .threads = 160, .tg_memory = 12352, .reserved = 160 },
    .{ .name = "dsv41 attn decode segs bf16 tf_dsv41_attn_dec_segs_bf16", .threads = 160, .tg_memory = 12352, .reserved = 160 },
    .{ .name = "dsv41 attn decode segs prefetch bf16 tf_dsv41_attn_dec_segs_pf_bf16", .threads = 160, .tg_memory = 12352, .reserved = 160 },
    .{ .name = "dsv41 attn decode swa bf16 tf_dsv41_attn_dec_swa_bf16", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 attn decode swa prefetch bf16 tf_dsv41_attn_dec_swa_pf_bf16", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 attn decode segs swa bf16 tf_dsv41_attn_dec_segs_swa_bf16", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 attn decode segs swa prefetch bf16 tf_dsv41_attn_dec_segs_swa_pf_bf16", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 attn decode 2sg prefetch bf16 tf_dsv41_attn_dec_2sg_pf_bf16", .threads = 64, .tg_memory = 2576, .reserved = 64 },
    .{ .name = "dsv41 attn decode segs 2sg prefetch bf16 tf_dsv41_attn_dec_segs_2sg_pf_bf16", .threads = 64, .tg_memory = 2576, .reserved = 64 },
    .{ .name = "dsv41 attn prompt f32 tf_dsv41_attn_pre_f32", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "dsv41 attn prompt bf16 tf_dsv41_attn_pre_bf16", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "dsv41 attn nax f32 tf_dsv41_attn_pre_nax_f32", .threads = 128, .tg_memory = 8448, .reserved = 128, .offline = false },
    .{ .name = "dsv41 attn nax bf16 tf_dsv41_attn_pre_nax_bf16", .threads = 128, .tg_memory = 8448, .reserved = 128, .offline = false },
    .{ .name = "dsv41 attn nax part tf_dsv41_attn_dec_nax_part", .threads = 128, .tg_memory = 8448, .reserved = 128, .offline = false },
    .{ .name = "dsv41 attn nax part segs tf_dsv41_attn_dec_nax_part_segs", .threads = 128, .tg_memory = 8448, .reserved = 128, .offline = false },
    .{ .name = "dsv41 attn nax merge bf16 tf_dsv41_attn_dec_nax_merge_bf16", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "dsv41 attn sgmm f32 tf_dsv41_attn_sgmm_f32", .threads = 128, .tg_memory = 10192, .reserved = 128 },
    .{ .name = "dsv41 attn sgmm bf16 tf_dsv41_attn_sgmm_bf16", .threads = 128, .tg_memory = 10192, .reserved = 128 },
    .{ .name = "dsv41 attn sgmm segs bf16 tf_dsv41_attn_sgmm_segs_bf16", .threads = 128, .tg_memory = 10192, .reserved = 128 },
    .{ .name = "dsv41 attn sgmm part tf_dsv41_attn_sgmm_part", .threads = 128, .tg_memory = 10192, .reserved = 128 },
    .{ .name = "dsv41 attn sgmm part segs tf_dsv41_attn_sgmm_part_segs", .threads = 128, .tg_memory = 10192, .reserved = 128 },
    .{ .name = "dsv41 attn sgmm merge f32 tf_dsv41_attn_sgmm_merge_f32", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 attn sgmm merge bf16 tf_dsv41_attn_sgmm_merge_bf16", .threads = 32, .tg_memory = 0, .reserved = 32 },
};

test "the DeepSeek V4.1 attention launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
