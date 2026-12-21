//! ACE-Music-V1-Flash Metal launches (tests/contract/metal_ace_music.zig) for Gate 5 limits.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "ace_music linear am_bf16_mv", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "ace_music linear am_bf16_head_subset", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "ace_music linear am_bf16_gemm", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "ace_music linear am_f32_gemm", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "ace_music qwen am_embed", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music qwen am_rmsnorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "ace_music qwen am_loop_boundary", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "ace_music qwen am_conv1d_silu", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music qwen am_gdn_prep", .threads = 128, .tg_memory = 128, .reserved = 128 },
    .{ .name = "ace_music qwen am_gdn_step", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "ace_music qwen am_gated_norm", .threads = 128, .tg_memory = 128, .reserved = 128 },
    .{ .name = "ace_music qwen am_qk_rope_gate", .threads = 256, .tg_memory = 1152, .reserved = 256 },
    .{ .name = "ace_music qwen am_attention", .threads = 256, .tg_memory = 9280, .reserved = 256 },
    .{ .name = "ace_music qwen am_swiglu", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music qwen am_add_bf16", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music qwen am_reverse_rows", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_dit_refiner", .threads = 256, .tg_memory = 192, .reserved = 256 },
    .{ .name = "ace_music dit_dec am_dit_time_sin", .threads = 128, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_silu_bf16", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_dit_pack", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_dit_cat4_static", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_copy_tap", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_dspark_markov", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "ace_music dit_dec am_snake1d", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_snake2d", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_bottleneck_to_2d", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_split_stereo", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_im2col_2d", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_im2col_phase", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_scatter_phase", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "ace_music dit_dec am_output_conv7x7", .threads = 256, .tg_memory = 0, .offline = false },
};

test "ACE-Music-V1-Flash Metal launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 31), records.len);
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
