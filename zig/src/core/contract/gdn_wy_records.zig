//! Launch identities are registered; compiler-specific usage remains pending until raw receipts exist.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "flashnext_gdn_wy fn_gdn_wy_prep", .symbol = "fn_gdn_wy_prep", .image = "flashnext_gdn_wy", .threads = 256, .dynamic = 0, .min_sm = 80 }, .usage = registry.none },
    .{ .launch = .{ .name = "flashnext_gdn_wy fn_gdn_wy_recur", .symbol = "fn_gdn_wy_recur", .image = "flashnext_gdn_wy", .threads = 64, .dynamic = 0, .min_sm = 80 }, .usage = registry.none },
};

test "GDN WY resources keep every compiler and architecture pending without a raw receipt" {
    const t = std.testing;
    for (records) |r| for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release| {
        for (registry.usageFor(r, release)) |u| try t.expectEqual(@as(u32, 0), u.regs);
    };
    try t.expectEqual(@as(u32, 256), records[0].launch.threads);
    try t.expectEqual(@as(u32, 0), records[0].launch.dynamic);
    try t.expectEqual(@as(u32, 64), records[1].launch.threads);
    try t.expectEqual(@as(u32, 0), records[1].launch.dynamic);
}
