//! Ling's TFQ6 kernels: dense decoders at any rate and at their fixed ones, the routed experts' decoders and own steps.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "metal ling tfq6 tf_ling_tfq6_rows_a16_bf16", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_rows_a16_bf16_r6", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_rows_a16_bf16_r7", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_rows_a16_bf16_r8", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_rows_a16_bf16_r12", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    // a launch takes the rows whose block sums, a byte an input value, fill 32 KiB at most
    .{ .name = "metal ling tfq6 tf_ling_tfq6_split_a16", .threads = 256, .tg_memory = 0, .dynamic = 32768, .reserved = 256 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_split_a16_r12", .threads = 256, .tg_memory = 0, .dynamic = 32768, .reserved = 256 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_split_out_a16_bf16", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    // 40 bytes an expert at 512 experts
    .{ .name = "metal ling tfq6 tf_ling_tfq6_plan", .threads = 256, .tg_memory = 64, .dynamic = 20480, .reserved = 256 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_swiglu", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_sum", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    // the shared expert decoders with FP32 block sums, one a slot size
    .{ .name = "metal ling tfq6 tfq6_dsv41_gu_8sg_ks8_m1", .threads = 256, .tg_memory = 512, .reserved = 256 },
    .{ .name = "metal ling tfq6 tfq6_dsv41_gu_8sg_ks8_m2", .threads = 256, .tg_memory = 1024, .reserved = 256 },
    .{ .name = "metal ling tfq6 tfq6_dsv41_gu_8sg_ks8_m23", .threads = 256, .tg_memory = 2048, .reserved = 256 },
    .{ .name = "metal ling tfq6 tfq6_dsv41_gu_8sg_ks8_mu", .threads = 256, .tg_memory = 2048, .reserved = 256 },
    .{ .name = "metal ling tfq6 tfq6_dsv41_down_tr8_ks6_m1", .threads = 192, .tg_memory = 384, .reserved = 192 },
    .{ .name = "metal ling tfq6 tfq6_dsv41_down_tr8_ks6_m2", .threads = 192, .tg_memory = 768, .reserved = 192 },
    .{ .name = "metal ling tfq6 tfq6_dsv41_down_tr8_ks6_m23", .threads = 192, .tg_memory = 1536, .reserved = 192 },
    .{ .name = "metal ling tfq6 tfq6_dsv41_down_tr8_ks6_mu", .threads = 192, .tg_memory = 1536, .reserved = 192 },
    // Ling's own decoders at the rates of its pack: 2.5 bits for the experts, 6 for the dense matrices
    .{ .name = "metal ling tfq6 tf_ling_tfq6_window_gate_up", .threads = 256, .tg_memory = 4096, .reserved = 256 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_window_down", .threads = 160, .tg_memory = 2560, .reserved = 160 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_window_dense", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    .{ .name = "metal ling tfq6 tf_ling_tfq6_window_split", .threads = 256, .tg_memory = 32768, .reserved = 256 },
};

test "Ling's TFQ6 launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
