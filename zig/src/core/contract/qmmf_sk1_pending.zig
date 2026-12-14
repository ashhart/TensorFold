//! Physical SK1 receipts from nvcc 13.0 on sm_12x; later compilers remain pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(comptime regs: u32) [5]limits.Usage {
    const off: limits.Usage = .{ .regs = 0, .static = 0 };
    const on: limits.Usage = .{ .regs = regs, .static = 0, .bound = 128 };
    return .{ off, off, off, on, on };
}

fn record(comptime bm: u32, comptime wide: bool) registry.CudaRecord {
    return .{
        .launch = .{
            .name = std.fmt.comptimePrint("qmmf FP4 physical SK1 {d}-row {s}", .{ bm, if (wide) "fp32" else "bf16" }),
            .symbol = std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi0ELi{d}ELi64ELi1ELi4ELi4ELb{d}ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ bm, @intFromBool(wide) }),
            .image = "qmmf",
            .threads = 128,
            .dynamic = if (bm == 16) 17408 else 25600,
            .opt_in = true,
            .min_sm = 120,
        },
        .usage = usage(if (bm == 16) 56 else 96),
        .later_pending = true,
    };
}

pub const records = [_]registry.CudaRecord{ record(16, false), record(32, false), record(16, true), record(32, true) };

test "QMMF SK1: launch records hold nvcc 13.0 usage on sm_12x, later releases pending" {
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &records, true));
    for (records) |r| {
        const is16 = std.mem.indexOf(u8, r.launch.name, "16-row") != null;
        try std.testing.expectEqual(@as(u32, 128), r.launch.threads);
        try std.testing.expectEqual(@as(u32, if (is16) 17408 else 25600), r.launch.dynamic);
        try std.testing.expect(r.launch.opt_in and !r.geometry_pending);
        const measured = registry.usageFor(r, .{ .major = 13, .minor = 0 });
        for (measured[0..3]) |u| try std.testing.expectEqual(@as(u32, 0), u.regs);
        for (measured[3..]) |u| {
            try std.testing.expectEqual(@as(u32, if (is16) 56 else 96), u.regs);
            try std.testing.expectEqual(@as(u32, 0), u.static);
            try std.testing.expectEqual(@as(u32, 128), u.bound);
        }
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 } }) |rel|
            try std.testing.expectEqual(registry.none, registry.usageFor(r, rel));
    }
}
