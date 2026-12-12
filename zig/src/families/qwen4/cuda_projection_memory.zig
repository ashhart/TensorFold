//! Optional projection storage is reserved before placement; an exhausted cache keeps the original weight layout.
const std = @import("std");
const wo = @import("core").weight_only;
const cfg = @import("config.zig");
pub const cache_cap = 64 << 20;
pub const Plan = struct {
    fast: bool = false,
    wide_x: usize = 0,
    split_sums: usize = 0,
    cache: usize = 0,
    pub fn bytes(p: Plan) usize {
        return p.wide_x + p.split_sums + p.cache;
    }
    pub fn fit(c: *const cfg.Config, fast: bool, room: u64) !Plan {
        var p: Plan = .{ .fast = fast };
        if (!fast) return p;
        const width = @max(try std.math.mul(usize, c.hidden, c.streams), c.valueWidth());
        const x = try std.math.mul(usize, width, wo.max_rows * 2);
        const sums = @max(wo.split_slice_bytes, try std.math.mul(usize, width / 64, 32 * wo.split_max_outputs * 4));
        const scratch = try std.math.add(usize, x, sums);
        if (scratch > room) return p;
        p.wide_x = x;
        p.split_sums = sums;
        p.cache = @intCast(@min(cache_cap, room - scratch));
        return p;
    }
};

test "Qwen4 projection memory: off is zero and optional scratch and copies cannot exceed admission" {
    const t = std.testing;
    var c: cfg.Config = undefined;
    c.hidden = 2048;
    c.streams = 4;
    c.value_heads = 32;
    c.value_dim = 128;
    try t.expectEqual(@as(usize, 0), (try Plan.fit(&c, false, std.math.maxInt(u64))).bytes());
    const all = try Plan.fit(&c, true, std.math.maxInt(u64));
    try t.expectEqual(@as(usize, 2 << 20), all.wide_x);
    try t.expectEqual(@as(usize, 12 << 20), all.split_sums);
    try t.expectEqual(@as(usize, cache_cap), all.cache);
    const scratch = all.wide_x + all.split_sums;
    try t.expectEqual(@as(usize, 0), (try Plan.fit(&c, true, scratch - 1)).bytes());
    try t.expectEqual(scratch, (try Plan.fit(&c, true, scratch)).bytes());
    try t.expectEqual(scratch + 17, (try Plan.fit(&c, true, scratch + 17)).bytes());
}
