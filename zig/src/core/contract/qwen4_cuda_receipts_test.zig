//! Five-SM 13.0 resource receipts leave unmeasured compilers and old one-SM fallback records separate.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const fast = @import("weight_only_fast_records.zig");
fn fiveSm(name: []const u8) bool {
    for (fast.cuda) |r| if (std.mem.eql(u8, r.launch.name, name)) return true;
    return false;
}
test "Qwen4 CUDA receipts: fresh 13.0 resources fit five SMs without qualifying another compiler" {
    const t = std.testing;
    const a = t.allocator;
    var count: usize = 0;
    var five: usize = 0;
    for (registry.all_cuda) |record| {
        if (!std.mem.startsWith(u8, record.launch.image, "qwen4_")) continue;
        if (std.mem.eql(u8, record.launch.symbol, "q4_exlr8_jobs")) {
            const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
            try t.expectEqualDeep(limits.Usage{ .regs = 36, .static = 0, .bound = 32 }, measured[4]);
            for (measured[0..4]) |missing| try t.expectEqualDeep(limits.Usage{ .regs = 0, .static = 0 }, missing);
            try t.expectEqual(@as(usize, 4), try registry.checkCuda(a, &.{record}, true));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            try t.expectEqual(@as(u32, 32), record.launch.threads);
            continue;
        }
        if (fiveSm(record.launch.name)) {
            // The fast projection launches carry a five-SM 13.0 receipt; later compilers stay pending.
            five += 1;
            try t.expect(record.later_pending);
            try t.expectEqual(@as(usize, 0), try registry.checkCuda(a, &.{record}, true));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            continue;
        }
        if (std.mem.eql(u8, record.launch.image, "qwen4_moe_decode")) continue;
        count += 1;
        const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
        try t.expect(measured[4].regs > 0);
        try t.expect(record.later_pending);
        try t.expectEqualDeep(record.usage, registry.usageFor(record, null));
        try t.expectEqualDeep(record.usage, registry.usageFor(record, .{ .major = 13, .minor = 1 }));
        const routed = std.mem.startsWith(u8, record.launch.symbol, "q4_");
        if (routed) try t.expectEqualDeep(registry.none, record.usage);
        for (record.usage[0..4]) |missing| try t.expectEqualDeep(limits.Usage{ .regs = 0, .static = 0 }, missing);
        try t.expectEqual(@as(usize, if (routed) 5 else 4), try registry.checkCuda(a, &.{record}, true));
        var fresh = record;
        fresh.usage = measured;
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(a, &.{fresh}, true));
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(a);
        try t.expectEqual(@as(usize, 0), try limits.cuda(record.launch, measured[4], limits.sms[4], &text, a));
        try t.expectEqual(@as(u32, 0), record.launch.dynamic);
        const bound: u32 = if (std.mem.startsWith(u8, record.launch.symbol, "q4_route")) 32 else record.launch.threads;
        try t.expectEqual(bound, measured[4].bound);
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |version|
            try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
        var absent = record;
        absent.usage = registry.none;
        try t.expectEqual(@as(usize, 5), try registry.checkCuda(a, &.{absent}, true));
    }
    try t.expectEqual(@as(usize, 32 + 3 * 5 + 4), count);
    try t.expectEqual(fast.cuda.len, five);
}

test "Qwen4 CUDA receipts: one-row experts carry five-SM 13.0 receipts while later compilers stay pending" {
    var count: usize = 0;
    for (registry.all_cuda) |record| {
        if (!std.mem.eql(u8, record.launch.image, "qwen4_moe_decode")) continue;
        count += 1;
        try std.testing.expect(record.later_pending);
        try std.testing.expectEqual(@as(u32, 256), record.launch.threads);
        const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
        try std.testing.expectEqualDeep(record.usage, measured);
        for (measured) |u| try std.testing.expect(u.regs > 0);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{record}, true));
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(record, .{ .major = 13, .minor = 3 }));
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}
