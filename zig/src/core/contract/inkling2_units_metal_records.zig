//! Inkling 2 Mini's tensor-unit launches: tensor-op kernels, so no M1/M2 compile and 256 reserved threads.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "metal inkling2 units tf_ink2_nvfp4_gu_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_nvfp4_down_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_mxfp8_gu_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_mxfp8_down_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_nvfp4_gu_units_t", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_nvfp4_down_units_t", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_mxfp8_gu_units_t", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_mxfp8_down_units_t", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_logits_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_dense_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_dense_units_p", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal inkling2 units tf_ink2_band_compact", .threads = 128, .tg_memory = 16, .reserved = 128, .offline = false },
};

test "Inkling2 units launches reserve their threads and carry no M1/M2 compile receipts" {
    for (records) |record| {
        try std.testing.expectEqual(@as(u32, 0), record.m1);
        try std.testing.expectEqual(@as(u32, 0), record.m2);
        try std.testing.expectEqual(record.threads, record.reserved);
        try std.testing.expect(!record.offline);
        try std.testing.expect(std.mem.startsWith(u8, record.name, "metal inkling2 units "));
    }
}
