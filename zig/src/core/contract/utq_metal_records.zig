//! Gate 5 launch-limit declarations for clean-room native Metal `utq.v1` projection kernels.

const std = @import("std");
const limits = @import("limits.zig");

/// Declared threadgroup and static threadgroup-memory limits matching `zig/kernels/metal/utq/utq_proj.metal`.
pub const records = [_]limits.MetalLaunch{
    .{ .name = "core utq utq_rot_bf16", .threads = 128, .tg_memory = 512, .reserved = 128 },
    .{ .name = "core utq utq_proj_bf16", .threads = 128, .tg_memory = 512, .reserved = 128 },
};

test "utq metal contract records satisfy Apple M1 through M5 launch limits" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    for (records) |rec| {
        try std.testing.expectEqual(rec.threads, rec.reserved);
        for (limits.apple) |fam| {
            const errs = try limits.metal(rec, fam, &out, gpa);
            try std.testing.expectEqual(@as(usize, 0), errs);
        }
    }
}
