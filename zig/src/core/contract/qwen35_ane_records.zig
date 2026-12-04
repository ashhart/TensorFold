//! Qwen3.5-2B's Neural Engine share launches (qwen3_5/ane_share.metal) with the M1/M2 limits the offline compile measures.
const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");

pub const records = [_]limits.MetalLaunch{
    .{ .name = "qwen35 ane pack qwen35_ane_pack", .threads = 128, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "qwen35 ane merge qwen35_ane_merge", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
};

test "the ANE share's two launches are in the live and offline collector and fit every family" {
    for (records) |record| {
        var found: usize = 0;
        for (registry.all_metal) |active| if (std.mem.eql(u8, active.name, record.name)) {
            try std.testing.expectEqualDeep(record, active);
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}
