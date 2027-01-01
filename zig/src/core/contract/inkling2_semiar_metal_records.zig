//! Semi-AR drafter BF16 Metal launches (zig/kernels/metal/inkling2/semiar_*.metal); each reserves its threads.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

/// The BF16 path's nineteen launches.
pub const main = [_]M{
    .{ .name = "metal inkling2 semiar walk tok_inject tf_ink2_semiar_tok_inject", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 semiar walk conv_carry tf_ink2_semiar_conv_carry", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 semiar walk norm_slice tf_ink2_semiar_norm_slice", .threads = 256, .tg_memory = 32, .reserved = 256 },
    .{ .name = "metal inkling2 semiar walk select tf_ink2_semiar_select", .threads = 256, .tg_memory = 1296, .reserved = 256 },
    .{ .name = "metal inkling2 semiar walk land tf_ink2_semiar_land", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 semiar dense embed tf_ink2_semiar_embed", .threads = 256, .tg_memory = 32, .reserved = 256 },
    .{ .name = "metal inkling2 semiar dense norm tf_ink2_semiar_norm", .threads = 256, .tg_memory = 32, .reserved = 256 },
    .{ .name = "metal inkling2 semiar dense conv tf_ink2_semiar_conv", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 semiar dense gemm tf_ink2_semiar_gemm", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 semiar dense gemm_f32 tf_ink2_semiar_gemm_f32", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 semiar dense gemm_m16 tf_ink2_semiar_gemm_m16", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 semiar dense swiglu tf_ink2_semiar_swiglu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 semiar attention block_qkv tf_ink2_semiar_block_qkv", .threads = 64, .tg_memory = 16, .reserved = 64 },
    .{ .name = "metal inkling2 semiar attention ctx_kv tf_ink2_semiar_ctx_kv", .threads = 64, .tg_memory = 16, .reserved = 64 },
    .{ .name = "metal inkling2 semiar attention attn_part tf_ink2_semiar_attn_part", .threads = 256, .tg_memory = 8704, .reserved = 256 },
    .{ .name = "metal inkling2 semiar attention attn_block tf_ink2_semiar_attn_block", .threads = 512, .tg_memory = 8704, .reserved = 512 },
    .{ .name = "metal inkling2 semiar attention attn_merge tf_ink2_semiar_attn_merge", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "metal inkling2 semiar attention top16_part tf_ink2_semiar_top16_part", .threads = 256, .tg_memory = 16480, .reserved = 256 },
    .{ .name = "metal inkling2 semiar attention top16_merge tf_ink2_semiar_top16_merge", .threads = 256, .tg_memory = 16608, .reserved = 256 },
};

pub const records = main;

test "Semi-AR BF16 Metal records reserve their threads and compile offline on every Apple Silicon generation" {
    try std.testing.expectEqual(@as(usize, 19), records.len);
    for (records) |record| {
        try std.testing.expect(std.mem.startsWith(u8, record.name, "metal inkling2 semiar "));
        try std.testing.expectEqual(record.threads, record.reserved);
        try std.testing.expect(record.offline);
    }
}
