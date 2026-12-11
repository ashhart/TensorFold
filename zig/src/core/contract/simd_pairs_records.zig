//! simd_qmm's chunk-pair tiles (tf_sq_mmp, tf_sq_mmx, tf_sq_mmxh, prepass): M1/M2 keep tf_sq_mma below 256 threads.
const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");
pub const records = [_]limits.MetalLaunch{
    .{ .name = "simd_qmm tf_sq_mmp_16_4_2_2", .threads = 256, .tg_memory = 16384, .m1 = 224, .m2 = 224, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mmx_16_4_2_2", .threads = 256, .tg_memory = 16384, .m1 = 224, .m2 = 224, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mmxh_16_4_2_2", .threads = 256, .tg_memory = 16384, .m1 = 224, .m2 = 224, .adapts = true },
    .{ .name = "simd_qmm tf_sq_prep_s", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
};
test "the chunk-pair tiles are in the live and offline collector and fit M1 and M2" {
    for (records) |record| {
        var found: usize = 0;
        for (registry.all_metal) |active| if (std.mem.eql(u8, active.name, record.name)) {
            try std.testing.expectEqualDeep(record, active);
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &.{record}, true));
    }
}
