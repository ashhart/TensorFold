//! Every Qwen27 stored-TFQ3 pipeline, its numeric composition and launch declaration.
const std = @import("std");
const c = @import("contract.zig");
const M = @import("limits.zig").MetalLaunch;
pub const names = [_][]const u8{
    "q27_pw_fwht_x",
    "q27_pw_fwht_y",
    "q27_bf16_mv1",
    "q27_bf16_mm",
    "q27_pw_dec_fused1_3b",
    "q27_pw_dec_fused1_4b",
    "q27_pw_dec_fused1_5b",
    "q27_pw_dec_fused2_3b",
    "q27_pw_dec_fused2_4b",
    "q27_pw_dec_fused2_5b",
    "q27_pw_dec_fused4_3b",
    "q27_pw_dec_fused4_4b",
    "q27_pw_dec_fused4_5b",
    "q27_pw_dec_2dsk8_1_3b",
    "q27_pw_dec_2dsk8_1_4b",
    "q27_pw_dec_2dsk8_1_5b",
    "q27_pw_dec_2dsk8_2_3b",
    "q27_pw_dec_2dsk8_2_4b",
    "q27_pw_dec_2dsk8_2_5b",
    "q27_pw_dec_2dsk8_4_3b",
    "q27_pw_dec_2dsk8_4_4b",
    "q27_pw_dec_2dsk8_4_5b",
    "q27_pw_dense_prefill_3b",
    "q27_pw_dense_prefill_4b",
    "q27_pw_dense_prefill_5b",
};
pub fn threads(i: usize) u32 {
    return if (i < 3) 32 else if (i == 3 or i >= 22) 128 else if (i < 13) 256 else 64;
}
pub fn memory(i: usize) u32 {
    return if (i >= 22) 20480 else if (i >= 4 and i < 13) 512 * (@as(u32, 1) << @intCast((i - 4) / 3)) else 0;
}
pub fn rows(i: usize) usize {
    return if (i >= 22) 17 else if (i >= 13) @as(usize, 1) << @intCast((i - 13) / 3) else if (i >= 4) @as(usize, 1) << @intCast((i - 4) / 3) else if (i == 3) 5 else 1;
}
pub fn width(i: usize) usize {
    return if (i >= 13 and i < 22) 1024 else 512;
}
pub fn bits(i: usize) u8 {
    return @intCast(3 + (i -| 4) % 3);
}
fn depth(s: c.Shape) usize {
    return 2 * s.k + 16;
}
pub fn spec(i: usize, name: []const u8) c.Spec {
    return .{ .name = name, .accum = if (i >= 4 and i < 22) .f16 else .f32, .out = if (i == 0) .f16 else .bf16, .depth = depth, .served = served(i), .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "Stored TFQ3 half dots and rotations; this composition does not claim FP32-only accumulation" } };
}
pub fn served(i: usize) []const c.Shape {
    return switch (i) {
        0, 1 => &.{ .{ .rows = 1, .n = 256, .k = 128 }, .{ .rows = 4, .n = 256, .k = 128 } },
        2 => &.{.{ .rows = 1, .n = 33, .k = 512 }},
        3 => &.{ .{ .rows = 2, .n = 33, .k = 512 }, .{ .rows = 5, .n = 33, .k = 512 }, .{ .rows = 17, .n = 33, .k = 512 } },
        4...6 => &.{.{ .rows = 1, .n = 256, .k = 512 }},
        7...9 => &.{.{ .rows = 2, .n = 256, .k = 512 }},
        10...12 => &.{ .{ .rows = 4, .n = 256, .k = 512 }, .{ .rows = 5, .n = 256, .k = 512 }, .{ .rows = 16, .n = 256, .k = 512 } },
        13...15 => &.{.{ .rows = 1, .n = 256, .k = 1024 }},
        16...18 => &.{.{ .rows = 2, .n = 256, .k = 1024 }},
        19...21 => &.{ .{ .rows = 4, .n = 256, .k = 1024 }, .{ .rows = 5, .n = 256, .k = 1024 }, .{ .rows = 16, .n = 256, .k = 1024 } },
        else => &.{ .{ .rows = 17, .n = 128, .k = 128 }, .{ .rows = 32, .n = 128, .k = 128 }, .{ .rows = 512, .n = 128, .k = 128 } },
    };
}
pub const records = blk: {
    @setEvalBranchQuota(100_000);
    var out: [50]M = undefined;
    for ([_][]const u8{ "simd", "tensor" }, 0..) |mode, m| for (names, 0..) |name, i| {
        out[m * 25 + i] = .{ .name = "qwen27 tfq3 " ++ mode ++ " " ++ name, .threads = threads(i), .tg_memory = memory(i), .offline = false };
    };
    break :blk out;
};
test "Qwen27 TFQ3: all 25 pipelines have independent SIMD and tensor launch records" {
    const registry = @import("registry.zig");
    for (records) |record| {
        var count: usize = 0;
        for (registry.all_metal) |active| if (std.mem.eql(u8, active.name, record.name)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &.{record}, true));
    }
}
