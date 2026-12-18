//! Launch identities are registered; compiler-specific usage remains pending until raw receipts exist.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "flashnext_gdn_vsplit fn_gdn_chain_v8", .symbol = "fn_gdn_chain_v8", .image = "flashnext_gdn_vsplit", .threads = 32, .dynamic = 35328, .min_sm = 80 }, .usage = registry.none },
    .{ .launch = .{ .name = "contract_controls tf_ref_gdn_vsplit_chain", .symbol = "tf_ref_gdn_vsplit_chain", .image = "contract_controls", .threads = 256, .dynamic = 49664, .opt_in = true, .min_sm = 80 }, .usage = registry.none },
};

test "GDN vsplit resources keep every compiler and architecture pending without a raw receipt" {
    const t = std.testing;
    for (records) |r| for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release| {
        for (registry.usageFor(r, release)) |u| try t.expectEqual(@as(u32, 0), u.regs);
    };
    try t.expectEqual(@as(u32, 32), records[0].launch.threads);
    try t.expectEqual(@as(u32, 35328), records[0].launch.dynamic);
    try t.expectEqual(@as(u32, 49664), records[1].launch.dynamic);
}
