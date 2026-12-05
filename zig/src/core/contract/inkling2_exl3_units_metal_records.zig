//! Inkling 2 Mini EXL3 tensor-unit, pre-M5, and core route32 Metal launch records.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "metal inkling2 exl3_units tf_exl3_down_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_gu_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_matmul_route32", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_pre_m5_gu", .threads = 128, .tg_memory = 6272, .reserved = 128 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_pre_m5_matmul", .threads = 128, .tg_memory = 6272, .reserved = 128 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_prefill_2d_m128_n32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_prefill_2d_m128_n64", .threads = 512, .tg_memory = 16384, .reserved = 512, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_prefill_w6", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_cold_down_bf16", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_combine_bf16", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_deq_rm", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_down_bf16_m64", .threads = 256, .tg_memory = 32768, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_gate_m64", .threads = 256, .tg_memory = 32768, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_gather_batch", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_plan_batches", .threads = 128, .tg_memory = 3104, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_slc_up_swiglu_m64", .threads = 256, .tg_memory = 32768, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_combine", .threads = 256, .tg_memory = 4096, .reserved = 256 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_combine_pfast", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_combine_vec4_sorted_f32", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_combine_zero", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_compact", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_compact_2d_m128", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_compact_w6", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_swiglu", .threads = 64, .tg_memory = 1024, .reserved = 64 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_swiglu_rot", .threads = 64, .tg_memory = 1280, .reserved = 64 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_swiglu_rot_pfast", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_swiglu_rot_vec4_f32", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_swiglu_rot_zero", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_8kb", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_m1_1kb", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_m2_2kb", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_m4_4kb", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_m8_8kb", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
};

test "Inkling2 EXL3 units launches reserve their threads and satisfy M1-M5 limits" {
    for (records) |record| {
        try std.testing.expectEqual(@as(u32, 0), record.m1);
        try std.testing.expectEqual(@as(u32, 0), record.m2);
        try std.testing.expectEqual(record.threads, record.reserved);
        try std.testing.expect(std.mem.startsWith(u8, record.name, "metal inkling2 exl3_units "));
    }
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
