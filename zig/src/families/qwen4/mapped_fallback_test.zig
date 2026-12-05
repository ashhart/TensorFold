//! Pinned Ultra config and rounded pack budgets exercise real admission, plus the earlier conditional 64 GiB geometry.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const fit = @import("mapped_admission.zig");
const admission = @import("native_admission.zig");
const draw = @import("metal_draw.zig");
const GiB = @as(u64, 1) << 30;
const mapped: u64 = @intFromFloat(@as(f64, 35.76) * 0x1p30);
const Pack = struct { name: []const u8, total: f64 };
const packs = [_]Pack{ .{ .name = "Ultra4.50", .total = 26.92 }, .{ .name = "Pro4.00", .total = 25.04 }, .{ .name = "Micro2.00", .total = 17.53 } };
fn weight(pack: Pack) fit.Weights {
    return .{ .fixed = @as(u64, @intFromFloat(pack.total * 0x1p30)) - 248320 * 2048 * 2 + 40 * 3 * 257 * 40, .tfp6 = true };
}
fn bytes(c: *const cfg.Config, s: fit.Selection) !u64 {
    return s.plan.device + s.cache + try draw.drawBytes(c.vocab, s.plan.rows, s.options.streams);
}
test "Qwen4 mapped admission: no new refusals across Ultra Pro Micro and 36 through 256 GiB" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), &p);
    defer c.deinit();
    const trained = c.context;
    var failures: usize = 0;
    var fallbacks: usize = 0;
    for ([_]usize{ 0, 8, 4, 8192 }) |profile| {
        const interval = if (profile == 0 or profile == 8192) 4 else profile;
        c.context = if (profile == 0 or profile == 8192) trained else 262144;
        for (c.kinds[0..40], 0..) |*kind, i| kind.* = if (i % interval == interval - 1) .indexed_attention else .linear_attention;
        for (packs) |pack| for ([_]u64{ 36, 48, 64, 96, 128, 256 }) |gib| {
            const room = gib * GiB * 3 / 4 - 2 * GiB;
            const r: fit.Request = .{ .physical = .{ .ram = gib * GiB }, .room = room, .cache = @min(8 * GiB, room / 10), .context_fixed = profile == 8192 };
            const o: admission.Options = .{ .capacity = if (profile == 8192) 8192 else c.context, .streams = 8, .budget = room };
            const before: ?fit.Selection = fit.legacy(&c, weight(pack), o, r, &p) catch |err| blk: {
                if (err != error.Qwen4PathDoesNotFit) return err;
                break :blk null;
            };
            const after = fit.select(&c, .metal, weight(pack), o, r, mapped, &p) catch |err| {
                if (before != null or err != error.Qwen4PathDoesNotFit) {
                    std.debug.print("PACK {s} RAM {d} indexed {d} cap {d}: legacy {s}, candidate {s}\n", .{ pack.name, gib, 40 / interval, o.capacity, if (before != null) "loads" else "refuses", @errorName(err) });
                    failures += 1;
                }
                continue;
            };
            const held = try bytes(&c, after);
            const kept = held <= r.physical.ram - r.physical.margin - fit.reserve(mapped);
            var line: [512]u8 = undefined;
            const warned = std.mem.indexOf(u8, try after.describe(&line), "prefill may read from disk") != null;
            if (!kept) {
                fallbacks += 1;
                if (!warned or before == null) failures += 1;
                if (before) |old| {
                    try t.expectEqualDeep(old.plan, after.plan);
                    try t.expectEqualDeep(old.values(), after.values());
                }
            } else try t.expect(!warned);
            try t.expectEqual(try (try @import("state_layout.zig").Layout.of(&c, after.options.capacity)).deviceBytes(16), after.plan.state);
            try t.expectEqual(@as(usize, 16), after.options.window);
            if (gib == 64 and profile == 4 and std.mem.eql(u8, pack.name, "Ultra4.50")) {
                try t.expectEqual(@as(usize, 1), after.options.streams);
                try t.expectEqual(@as(usize, 262144), after.options.capacity);
                try t.expectEqual(@as(u64, 4939212390), after.cache);
                try t.expectEqual(@as(u64, 40239522149), held);
            }
        };
    }
    try t.expect(fallbacks > 0);
    try t.expectEqual(@as(usize, 0), failures);
}

test "Qwen4 mapped admission: preserve original refusal when even the GPU-only plan cannot fit" {
    var c = try @import("mapped_admission_test.zig").ultra();
    defer c.deinit();
    var p: cfg.Problem = .{};
    const r: fit.Request = .{ .physical = .{ .ram = 32 * GiB }, .room = 22 * GiB, .cache = 2 * GiB };
    const o: admission.Options = .{ .capacity = c.context, .streams = 8, .budget = r.room };
    try t.expectError(error.Qwen4PathDoesNotFit, fit.legacy(&c, weight(packs[0]), o, r, &p));
    try t.expectError(error.Qwen4PathDoesNotFit, fit.select(&c, .metal, weight(packs[0]), o, r, mapped, &p));
}
