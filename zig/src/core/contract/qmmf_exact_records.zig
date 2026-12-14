//! Exact NVFP4 16x128 launch geometry and 5-SM nvcc 13.0.88 resources; later compilers stay pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub fn symbol(comptime fp32: bool, comptime cluster: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi128ELi1ELi4ELi4ELb{d}ELb{d}ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ @intFromBool(fp32), @intFromBool(cluster) });
}

fn usage(regs: [limits.sms.len]u32) [limits.sms.len]limits.Usage {
    var out: [limits.sms.len]limits.Usage = undefined;
    for (regs, 0..) |r, i| out[i] = .{ .regs = r, .static = 0, .bound = 128 };
    return out;
}

fn record(comptime fp32: bool, comptime cluster: bool, regs: [limits.sms.len]u32) registry.CudaRecord {
    return .{
        .launch = .{
            .name = "qmmf exact tile FP4 16x128 " ++ (if (fp32) "fp32" else "bf16") ++ (if (cluster) " cluster8" else " plain"),
            .symbol = symbol(fp32, cluster),
            .image = "qmmf",
            .threads = 128,
            .dynamic = 26624,
            .cluster = if (cluster) 8 else 1,
            .min_sm = if (cluster) 90 else 80,
        },
        .usage = usage(regs),
        .later_pending = true,
    };
}

pub const records = [_]registry.CudaRecord{
    record(false, false, .{ 127, 127, 128, 80, 80 }),
    record(false, true, .{ 80, 80, 96, 68, 68 }),
    record(true, false, .{ 126, 126, 128, 80, 80 }),
    record(true, true, .{ 80, 80, 94, 68, 68 }),
    .{
        .launch = .{ .name = "qmmf exact tile reversed K16 control", .symbol = "tf_qmmf_fp4_wide_order_control", .image = "qmmf", .threads = 128, .dynamic = 26624, .min_sm = 80 },
        .usage = usage(.{ 127, 127, 128, 77, 77 }),
        .later_pending = true,
    },
};

test "qmmf exact tile: every export fits all applicable served SMs under nvcc 13.0.88" {
    try std.testing.expectEqual(@as(usize, 5), limits.sms.len);
    for (records) |r| {
        try std.testing.expectEqual(@as(u32, 128), r.launch.threads);
        try std.testing.expectEqual(@as(u32, 26624), r.launch.dynamic);
        try std.testing.expect(!r.geometry_pending);
        for (r.usage) |u| try std.testing.expect(u.regs > 0 and u.bound == 128);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, false));
        var count: usize = 0;
        for (registry.all_cuda) |active| if (std.mem.eql(u8, active.launch.symbol, r.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}
