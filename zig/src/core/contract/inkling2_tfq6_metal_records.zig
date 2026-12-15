const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");
const tg_bytes = 16384 + 16 * 128 + 16 * 4 + 16 * 4 + 16 * 128 * 4;
pub const records = [_]limits.MetalLaunch{
    .{ .name = "metal inkling2 tfq6 tf_ink2_tfq6_gu_softcap_a8", .threads = 256, .reserved = 256, .tg_memory = tg_bytes },
};
test "Inkling TFQ6 GU limits are joined exactly once and fit M1 through M5" {
    for (records) |record| {
        var found: usize = 0;
        for (registry.all_metal) |active| if (std.mem.eql(u8, active.name, record.name)) {
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
        for (limits.apple) |chip| {
            var messages: std.ArrayList(u8) = .empty;
            defer messages.deinit(std.testing.allocator);
            try std.testing.expectEqual(@as(usize, 0), try limits.metal(record, chip, &messages, std.testing.allocator));
        }
    }
}
