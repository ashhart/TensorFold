//! Gate 5 launch records for shared core EXL3 Metal 4 NAX INT8 prefill kernels (`exl3_nax_int8.metal`).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

const base = "core exl3 nax int8 ";

const Spec = struct { cb: []const u8, h: u32, tag: []const u8 };

const widths = [_]Spec{
    .{ .cb = "mul1", .h = 4, .tag = "4" },
    .{ .cb = "mcg", .h = 4, .tag = "4" },
    .{ .cb = "mul1", .h = 5, .tag = "5" },
    .{ .cb = "mcg", .h = 5, .tag = "5" },
    .{ .cb = "mul1", .h = 6, .tag = "6" },
    .{ .cb = "mcg", .h = 6, .tag = "6" },
    .{ .cb = "mul1", .h = 7, .tag = "7" },
    .{ .cb = "mcg", .h = 7, .tag = "7" },
    .{ .cb = "mul1", .h = 8, .tag = "8" },
    .{ .cb = "mcg", .h = 8, .tag = "8" },
    .{ .cb = "mul1", .h = 10, .tag = "10" },
    .{ .cb = "mcg", .h = 10, .tag = "10" },
    .{ .cb = "mul1", .h = 12, .tag = "12" },
    .{ .cb = "mcg", .h = 12, .tag = "12" },
    .{ .cb = "mul1", .h = 14, .tag = "14" },
    .{ .cb = "mcg", .h = 14, .tag = "14" },
    .{ .cb = "mul1", .h = 16, .tag = "16" },
    .{ .cb = "mcg", .h = 16, .tag = "16" },
};

const decode_kernels: [widths.len]M = blk: {
    var out: [widths.len]M = undefined;
    for (widths, 0..) |w, i| {
        const tg_mem: u32 = if (w.h == 8 or w.h == 16) 0 else 256 * w.h;
        out[i] = .{
            .name = base ++ "tf_exl3_nax_i8_decode_" ++ w.cb ++ "_" ++ w.tag,
            .threads = 256,
            .tg_memory = tg_mem,
            .reserved = 256,
            .offline = true,
        };
    }
    break :blk out;
};

pub const records = [_]M{
    .{ .name = base ++ "tf_exl3_nax_i8_rot_quant", .threads = 256, .tg_memory = 64, .reserved = 256, .offline = true },
    .{ .name = base ++ "tf_exl3_nax_i8_mm64_4sg", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = base ++ "tf_exl3_nax_i8_mm64_8sg", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
} ++ decode_kernels;

test "shared core EXL3 NAX INT8 launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 21), records.len);
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
