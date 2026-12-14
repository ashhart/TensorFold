//! Inkling 2 Mini register-tiled and fused-visit bf16 projection launches reserve their own threads.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "metal inkling2 dense tf_ink2_dense_tiled", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    .{ .name = "metal inkling2 dense tf_ink2_visit_matvec_1", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 dense tf_ink2_visit_matvec_2", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 dense tf_ink2_visit_matvec_4", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 dense tf_ink2_visit_matvec_8", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 dense tf_ink2_visit_matvec_16", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 dense tf_ink2_visit_matvec_32", .threads = 256, .tg_memory = 0, .reserved = 256 },
};

test "Inkling2 dense launches reserve their threads and carry no M1/M2 compile receipt" {
    for (records) |record| {
        try std.testing.expectEqual(@as(u32, 0), record.m1);
        try std.testing.expectEqual(@as(u32, 0), record.m2);
        try std.testing.expectEqual(record.threads, record.reserved);
        try std.testing.expect(std.mem.startsWith(u8, record.name, "metal inkling2 dense "));
    }
}
