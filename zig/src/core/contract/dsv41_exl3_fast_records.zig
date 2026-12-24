//! DeepSeek-V4.1 pure Metal 3.2 EXL3 fast kernels and vectorized multi-row router gate launch limits (M1-M5).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

const halves = [_][]const u8{ "h6", "h8", "h10", "h12" };
const row_specs = [_]struct { tag: []const u8, r: u32 }{
    .{ .tag = "r1", .r = 1 },
    .{ .tag = "r2", .r = 2 },
    .{ .tag = "r4", .r = 4 },
    .{ .tag = "r5", .r = 5 },
    .{ .tag = "r6", .r = 6 },
};

const dense_records = blk: {
    var out: [halves.len * row_specs.len]M = undefined;
    for (halves, 0..) |h, hi| for (row_specs, 0..) |rs, ri| {
        out[hi * row_specs.len + ri] = .{
            .name = "dsv41 exl3 fast tf_exl3_fast_dense_" ++ h ++ "_" ++ rs.tag,
            .threads = 512,
            .tg_memory = rs.r * 2 * 128 * 4,
            .reserved = 512,
        };
    };
    break :blk out;
};

const narrow_records = blk: {
    var out: [halves.len * row_specs.len]M = undefined;
    for (halves, 0..) |h, hi| for (row_specs, 0..) |rs, ri| {
        const w: u32 = if (ri <= 1) 16 else 8;
        out[hi * row_specs.len + ri] = .{
            .name = "dsv41 exl3 fast tf_exl3_fast_narrow_" ++ h ++ "_" ++ rs.tag,
            .threads = w * 32,
            .tg_memory = rs.r * w * 16 * 4,
            .reserved = w * 32,
        };
    };
    break :blk out;
};

const core_records = [_]M{
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_batched_r2", .threads = 256, .tg_memory = 2 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_batched_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_batched_r5", .threads = 256, .tg_memory = 5 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_batched_r6", .threads = 256, .tg_memory = 6 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_gateup_routes", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_routed_narrow", .threads = 256, .tg_memory = 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_routed_narrow32", .threads = 256, .tg_memory = 8 * 32 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_routed_h5mcg32", .threads = 256, .tg_memory = 8 * 32 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_rows_plan", .threads = 128, .tg_memory = 128 * 4 + 128, .reserved = 128 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_rows_r1", .threads = 256, .tg_memory = 8 * 32 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_rows_r2", .threads = 256, .tg_memory = 2 * 8 * 32 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_rows_r3", .threads = 256, .tg_memory = 3 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_rows_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_plan", .threads = 32, .tg_memory = 13056, .reserved = 32 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_multi_plan", .threads = 32, .tg_memory = 3908, .reserved = 32 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_multi_r1_32", .threads = 256, .tg_memory = 8 * 32 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_multi_h6_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_multi_h5_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_multi_h8_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_multi_other", .threads = 256, .tg_memory = 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_h6_r1", .threads = 256, .tg_memory = 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_h6_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_h5_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_h8_r4", .threads = 256, .tg_memory = 4 * 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_h4_r4", .threads = 256, .tg_memory = 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe_other", .threads = 256, .tg_memory = 8 * 16 * 4, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe128_h6_r1", .threads = 512, .tg_memory = 2 * 128 * 4, .reserved = 512 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe128_h6_r4", .threads = 512, .tg_memory = 4 * 2 * 128 * 4, .reserved = 512 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe128_h5_r4", .threads = 512, .tg_memory = 4 * 2 * 128 * 4, .reserved = 512 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe128_h8_r4", .threads = 512, .tg_memory = 4 * 2 * 128 * 4, .reserved = 512 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe128_h4_r4", .threads = 512, .tg_memory = 2 * 128 * 4, .reserved = 512 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe128_other", .threads = 512, .tg_memory = 2 * 128 * 4, .reserved = 512 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_moe128_direct", .threads = 512, .tg_memory = 2 * 128 * 4, .reserved = 512 },
    .{ .name = "dsv41 exl3 fast tf_exl3_sgmm_prefill_16", .threads = 64, .tg_memory = 3072, .reserved = 64 },
    .{ .name = "dsv41 exl3 fast tf_exl3_sgmm_prefill_32", .threads = 128, .tg_memory = 6144, .reserved = 128 },
    .{ .name = "dsv41 exl3 fast tf_exl3_sgmm_prefill_64", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_rotate_in", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 exl3 fast tf_exl3_fast_rotate_out", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 exl3 fast tf_exl3_rotate_out_reduce", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 exl3 fast tf_exl3_rot_swiglu_prerotate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 exl3 fast tf_exl3_rot_combine", .threads = 256, .tg_memory = 4144, .reserved = 256 },
    .{ .name = "dsv41 exl3 fast tf_exl3_rot_combpost", .threads = 256, .tg_memory = 4144, .reserved = 256 },
    .{ .name = "dsv41 gate fast dsv41_gate_fast_r1", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 gate fast dsv41_gate_fast_r2", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 gate fast dsv41_gate_fast_r4", .threads = 128, .tg_memory = 0, .reserved = 128 },
};

pub const records = dense_records ++ narrow_records ++ core_records;

test "DeepSeek-V4.1 EXL3 fast and gate_fast launches fit every Apple GPU family (M1-M5)" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
