//! Timed verify costs for the depth rule: one window's width, and shared rounds of 8-row windows, best of a few runs.
const std = @import("std");
const lanes = @import("lanes");

pub const Cost = lanes.allocate.Cost;
/// Lone windows of 1..widths rows; shared rounds of `shared_streams` streams of 8 rows each.
pub const widths = 16;
pub const shared_streams = [_]u32{ 2, 3, 4 };
const shared_rows = 8;
const warm = 2;
const runs = 5;

pub const Costs = struct {
    window: [widths]Cost = undefined,
    shared: [shared_streams.len]Cost = undefined,

    /// Times `probe.run(rows, streams)` (one forward over that many windows) with `probe.now()` in ms.
    pub fn measure(probe: anytype) !Costs {
        var c: Costs = .{};
        for (&c.window, 1..) |*w, rows| w.* = .{ .width = @intCast(rows), .ms = try best(probe, @intCast(rows), 1) };
        for (&c.shared, shared_streams) |*s, n| s.* = .{ .width = n * shared_rows, .ms = try best(probe, shared_rows, n) };
        c.settle();
        return c;
    }

    /// A wider forward never costs less than a narrower one: noise in the best run is lifted to the width before.
    pub fn settle(c: *Costs) void {
        for (c.window[1..], 0..) |*w, i| w.ms = @max(w.ms, c.window[i].ms);
        for (&c.shared) |*s| for (c.window) |w| if (w.width <= s.width) {
            s.ms = @max(s.ms, w.ms);
        };
        for (c.shared[1..], 0..) |*s, i| s.ms = @max(s.ms, c.shared[i].ms);
    }
};

fn best(probe: anytype, rows: u32, streams: u32) !f64 {
    var ms: f64 = std.math.inf(f64);
    for (0..warm + runs) |i| {
        const t0 = probe.now();
        try probe.run(rows, streams);
        if (i >= warm) ms = @min(ms, probe.now() - t0);
    }
    return ms;
}

const Fake = struct {
    clock: f64 = 0,
    jitter: bool = false,
    fn now(f: *Fake) f64 {
        return f.clock;
    }
    fn run(f: *Fake, rows: u32, streams: u32) !void {
        f.clock += 1.0 + 0.1 * @as(f64, @floatFromInt(rows * streams));
        if (f.jitter and rows == 5) f.clock -= 0.3 * @as(f64, @floatFromInt(rows)); // a lucky narrow run under its neighbour
    }
};

test "measured costs are monotone and reach the config as timed shared rounds" {
    const a = std.testing.allocator;
    var f: Fake = .{ .jitter = true };
    var costs = try Costs.measure(&f);
    for (costs.window[1..], 0..) |w, i| try std.testing.expect(w.ms >= costs.window[i].ms and w.ms > 0);
    for (costs.shared[1..], 0..) |s, i| try std.testing.expect(s.ms >= costs.shared[i].ms);
    try std.testing.expectEqual(@as(u32, 8), costs.window[7].width);
    try std.testing.expectEqual(@as(u32, 32), costs.shared[2].width);
    var cfg = try lanes.Config.init(a, .{ .exact_width = 16, .mtp = false, .speculate = true, .hidden_rows = true, .plain_share = true, .batch_rows = 32, .max_streams = 16, .streams_exact = true, .window_costs = &costs.window, .shared_costs = &costs.shared }, 16, 15);
    defer cfg.deinit(a);
    try std.testing.expect(!cfg.shared_costs.empty());
    try std.testing.expect(cfg.timed);
    try std.testing.expectEqual(@as(?f64, costs.shared[2].ms), cfg.shared_costs.get(32));
    try std.testing.expectEqual(@as(?f64, costs.window[3].ms), cfg.shared_costs.get(4));
    var w: u32 = 2;
    while (w <= 32) : (w += 1) try std.testing.expect(cfg.shared_costs.get(w).? >= cfg.shared_costs.get(w - 1).?);
}
