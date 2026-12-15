//! Inkling 2 Mini's verify forwards timed over the served slots before any stream opens: shared-round prices.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("loop_engine.zig");

const Cost = lanes.config.Cost;

/// Round totals timed (the lane core interpolates between them and scales past the widest).
pub const widths = [_]u32{ 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128 };

/// Slots a round of `rows` takes over `streams`: a row each while it can, at most `block` rows a slot.
pub fn spread(rows: usize, streams: usize, block: usize) usize {
    return @max((rows + block - 1) / block, @min(rows, streams));
}

/// Rows a slot verifies at most: a block, or the whole context when that is shorter (a window past it never runs).
pub fn slotRows(block: usize, context: usize) usize {
    return @min(block, context);
}

/// Totals `streams` streams of at most `block` rows each can verify in one round.
pub fn widthsFor(streams: usize, block: usize) usize {
    var n: usize = 0;
    while (n < widths.len and widths[n] <= @min(streams * block, engine.round_rows)) n += 1;
    return n;
}

/// Entry `i` is one recorded verify forward of widths[i] rows at position 0, as `verify` runs it (cost_rule's shape).
const Timer = struct {
    m: *engine.Model,
    k: *const engine.Kernels,
    s: cuda.Stream,
    io: std.Io,
    streams: usize,
    block: usize,
    ids: *const [engine.round_rows]u32,

    pub fn time(t: Timer, i: usize) !f64 {
        const rows: usize = widths[i];
        const n = spread(rows, t.streams, t.block);
        var chains: [engine.max_slots]engine.Model.Chain = undefined;
        var at: usize = 0;
        for (chains[0..n], 0..) |*c, slot| {
            const r = rows / n + @intFromBool(slot < rows % n);
            c.* = .{ .slot = slot, .p0 = 0, .tokens = t.ids[at..][0..r] };
            at += r;
        }
        const t0 = std.Io.Clock.awake.now(t.io);
        try t.m.forwardChains(t.k, t.s, chains[0..n], 0, rows, true);
        try t.s.synchronize();
        return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(t.io)).toNanoseconds())) / 1e6;
    }
};

/// Every total `streams` slots verify, fastest run each, the slots cleared before and after; the count timed.
pub fn time(m: *engine.Model, k: *const engine.Kernels, s: cuda.Stream, io: std.Io, streams: usize, block: usize, out: *[widths.len]Cost) !usize {
    if (streams > m.n_slots) return error.TimingSlots;
    const n = widthsFor(streams, slotRows(block, m.context));
    if (n == 0) return 0;
    var ids: [engine.round_rows]u32 = undefined; // spread ids, as Kolibri's row_costs.zig times its rounds
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % m.w.c.text.unpadded_vocab);
    try clear(m, s, streams);
    defer clear(m, s, streams) catch {};
    const timer: Timer = .{ .m = m, .k = k, .s = s, .io = io, .streams = streams, .block = slotRows(block, m.context), .ids = &ids };
    for (0..3) |_| _ = try timer.time(n - 1); // the widest round first, while the GPU's clocks ramp up
    var ms: [widths.len]f64 = undefined;
    for (ms[0..n], 0..) |*x, i| x.* = try lanes.cost_rule.fastest(timer, i);
    try lanes.cost_rule.smoothWidths(timer, ms[0..n], widths[0..n]);
    for (out[0..n], widths[0..n], ms[0..n]) |*c, w, x| c.* = .{ .width = w, .ms = x };
    std.log.info("inkling2 CUDA round costs over {d} slots: 1 row {d:.2} ms, {d} rows {d:.2}, {d} rows {d:.2}", .{ streams, ms[0], widths[@min(n - 1, 3)], ms[@min(n - 1, 3)], widths[n - 1], ms[n - 1] });
    return n;
}

/// Rows 1 .. block from the totals one slot timed: linear between two, scaled by rows past the widest.
pub fn chainCosts(timed: []const Cost, block: usize, out: []Cost) usize {
    if (timed.len == 0) return 0;
    for (out[0..block], 1..) |*c, rows| {
        var below = timed[0];
        var above: ?Cost = null;
        for (timed) |t| {
            if (t.width <= rows) below = t;
            if (t.width >= rows and above == null) above = t;
        }
        const r: f64 = @floatFromInt(rows);
        const lo: f64 = @floatFromInt(below.width);
        const ms = if (above) |a| (if (a.width == below.width) a.ms else below.ms + (a.ms - below.ms) * (r - lo) / @as(f64, @floatFromInt(a.width - below.width))) else below.ms * r / lo;
        c.* = .{ .width = @intCast(rows), .ms = ms };
    }
    return block;
}

/// Each timed slot's recurrent state zeroed, as `opening` leaves a slot for its stream.
fn clear(m: *engine.Model, s: cuda.Stream, streams: usize) !void {
    const keep = m.slot;
    defer m.slot = keep;
    for (0..streams) |i| {
        m.slot = i;
        try m.reset(s);
    }
    try s.synchronize();
}

test "a round spreads a row a stream, at most a block each, and times what the streams can verify" {
    try std.testing.expectEqual(@as(usize, 4), spread(4, 8, 8));
    try std.testing.expectEqual(@as(usize, 2), spread(2, 8, 8));
    try std.testing.expectEqual(@as(usize, 8), spread(64, 8, 8));
    try std.testing.expectEqual(@as(usize, 4), spread(32, 4, 8));
    try std.testing.expectEqual(@as(usize, 1), spread(1, 4, 8));
    for ([_]usize{ 1, 2, 4, 8, 16 }, [_]u32{ 8, 16, 32, 64, 128 }) |streams, widest| {
        const n = widthsFor(streams, 8);
        try std.testing.expectEqual(widest, widths[n - 1]);
        for (widths[0..n]) |w| try std.testing.expect(spread(w, streams, 8) <= streams);
    }
}

test "a lone chain prices every row count to the block from one slot's timed totals" {
    const timed = [_]Cost{ .{ .width = 1, .ms = 30 }, .{ .width = 2, .ms = 32 }, .{ .width = 4, .ms = 40 }, .{ .width = 6, .ms = 46 }, .{ .width = 8, .ms = 50 } };
    var out: [16]Cost = undefined;
    try std.testing.expectEqual(@as(usize, 8), chainCosts(&timed, 8, &out));
    const want = [_]f64{ 30, 32, 36, 40, 43, 46, 48, 50 };
    for (out[0..8], want, 1..) |c, ms, rows| {
        try std.testing.expectEqual(@as(u32, @intCast(rows)), c.width);
        try std.testing.expectApproxEqAbs(ms, c.ms, 1e-9);
    }
    try std.testing.expectEqual(@as(usize, 10), chainCosts(&timed, 10, &out));
    try std.testing.expectApproxEqAbs(@as(f64, 62.5), out[9].ms, 1e-9); // past the widest: scaled by rows
    try std.testing.expectEqual(@as(usize, 0), chainCosts(&.{}, 8, &out));
    // a 7-token context times and publishes 7 rows a slot, never a window it cannot run; 8 keeps the block
    try std.testing.expectEqual(@as(usize, 7), slotRows(8, 7));
    try std.testing.expectEqual(@as(usize, 8), slotRows(8, 8));
    try std.testing.expectEqual(@as(u32, 6), widths[widthsFor(1, slotRows(8, 7)) - 1]);
}
