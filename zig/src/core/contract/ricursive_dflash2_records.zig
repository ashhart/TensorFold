//! Ripple's DFlash2 drafter glue on CUDA (ricursive_dflash2.cu), 256 threads each; its embed is tf_rc_embed's record.
const registry = @import("registry.zig");

/// Pending: no nvcc 13.0 receipt (usage zero, refused on 13.0 images); 13.3 images read pending_133.zig's five SMs.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "ricursive_dflash2 tf_rcd_add_norm", .symbol = "tf_rcd_add_norm", .image = "ricursive_dflash2", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "ricursive_dflash2 tf_rcd_prep", .symbol = "tf_rcd_prep", .image = "ricursive_dflash2", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "ricursive_dflash2 tf_rcd_conv", .symbol = "tf_rcd_conv", .image = "ricursive_dflash2", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "ricursive_dflash2 tf_rcd_silu", .symbol = "tf_rcd_silu", .image = "ricursive_dflash2", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 } } },
};

test "ricursive DFlash2 CUDA: each launch is in the live registry once, at the kernels' 256 threads" {
    const std = @import("std");
    const t = std.testing;
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(u32, 256), r.launch.threads);
    }
}

/// A pending launch: gate 5 refuses it on a 13.0 image; 13.3's receipt is non-zero on every SM and fits each.
fn pending(r: registry.CudaRecord) !void {
    const t = @import("std").testing;
    try t.expectEqualDeep(registry.none, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
    try t.expect(try registry.checkCuda(t.allocator, &.{r}, true) > 0);
    var at133 = r;
    at133.usage = registry.usageFor(r, .{ .major = 13, .minor = 3 });
    for (at133.usage) |u| try t.expect(u.regs > 0 and u.bound >= r.launch.threads);
    try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{at133}, true));
}

test "ricursive DFlash2 CUDA: each launch and the tap refused with no 13.0 receipt; 13.3's receipts fit every SM" {
    const std = @import("std");
    for (cuda) |r| try pending(r);
    for (@import("ricursive_dflash2_attn_records.zig").cuda) |r| try pending(r);
    for (registry.all_cuda) |r| {
        if (std.mem.eql(u8, r.launch.name, "ricursive tf_rc_tap")) break try pending(r);
    } else return error.MissingTapRecord;
}
