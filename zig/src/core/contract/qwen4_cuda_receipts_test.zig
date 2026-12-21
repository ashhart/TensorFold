//! Five-SM 13.0 resource receipts leave unmeasured compilers and old one-SM fallback records separate.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const fast = @import("weight_only_fast_records.zig");
const tiles = @import("projection_tile_records.zig");
const hcn = @import("qwen4_hcn_rows.zig");
const qwen4_135 = @import("measurements/qwen4_135_sm120_121.zig");
fn fiveSm(name: []const u8) bool {
    for (fast.cuda ++ tiles.cuda ++ hcn.cuda) |r| if (std.mem.eql(u8, r.launch.name, name)) return true;
    return false;
}
fn qwen4GdnReceipt(name: []const u8) ?[limits.sms.len]limits.Usage {
    for (qwen4_135.records) |r| if (std.mem.eql(u8, r.name, name)) return r.usage;
    return null;
}
test "Qwen4 CUDA receipts: compiler resources are checked only on measured SMs" {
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
        if (std.mem.eql(u8, record.launch.image, "qwen4_paged_attn")) {
            // The opt-in paged score twin is unmeasured until its first device receipt; no compiler qualifies it.
            for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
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
        if (qwen4GdnReceipt(record.launch.name)) |receipt| {
            count += 1;
            try t.expect(record.later_pending);
            try t.expectEqualDeep(record.usage, registry.usageFor(record, null));
            try t.expectEqualDeep(record.usage, registry.usageFor(record, .{ .major = 13, .minor = 1 }));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 13, .minor = 4 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
                try t.expectEqualDeep(receipt, registry.usageFor(record, version));
            for (receipt[3..5]) |usage| {
                try t.expect(usage.regs > 0);
                try t.expectEqual(record.launch.threads, usage.bound);
            }
            var fresh = record;
            fresh.usage = receipt;
            // This compiler receipt covers SM120 and SM121; keep the three absent target records explicit.
            var unmeasured: usize = 0;
            for (receipt) |usage| if (usage.regs == 0) {
                unmeasured += 1;
            };
            try t.expectEqual(unmeasured, try registry.checkCuda(a, &.{fresh}, true));
            for (limits.sms[3..5], receipt[3..5]) |sm, usage| {
                var text: std.ArrayList(u8) = .empty;
                defer text.deinit(a);
                try t.expectEqual(@as(usize, 0), try limits.cuda(record.launch, usage, sm, &text, a));
            }
            continue;
        }
        count += 1;
        const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
        try t.expect(measured[4].regs > 0);
        try t.expect(record.later_pending);
        try t.expectEqualDeep(record.usage, registry.usageFor(record, null));
        try t.expectEqualDeep(record.usage, registry.usageFor(record, .{ .major = 13, .minor = 1 }));
        const audit_only = std.mem.startsWith(u8, record.launch.symbol, "q4_") or std.mem.eql(u8, record.launch.symbol, "tf_qwen4_gdn_save_conv");
        if (audit_only) try t.expectEqualDeep(registry.none, record.usage);
        for (record.usage[0..4]) |missing| try t.expectEqualDeep(limits.Usage{ .regs = 0, .static = 0 }, missing);
        try t.expectEqual(@as(usize, if (audit_only) 5 else 4), try registry.checkCuda(a, &.{record}, true));
        var fresh = record;
        fresh.usage = measured;
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(a, &.{fresh}, true));
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(a);
        try t.expectEqual(@as(usize, 0), try limits.cuda(record.launch, measured[4], limits.sms[4], &text, a));
        try t.expectEqual(@as(u32, 0), record.launch.dynamic);
        try t.expectEqual(record.launch.threads, measured[4].bound);
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |version|
            try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
        var absent = record;
        absent.usage = registry.none;
        try t.expectEqual(@as(usize, 5), try registry.checkCuda(a, &.{absent}, true));
    }
    try t.expectEqual(@as(usize, 33 + 3 * 5 + 6), count);
    try t.expectEqual(fast.cuda.len + tiles.cuda.len + hcn.cuda.len, five);
}
