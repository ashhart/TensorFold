//! A drafter's hold pass priced from its timed passes: by the blocks it holds and their depth.
const std = @import("std");
const Table = @import("table.zig").Table;

/// A drafter's hold pass of `streams` blocks, each `depth` drafts deep, in ms (timed at load).
pub const HoldCost = struct { streams: u32, depth: u32, ms: f64 };

/// A hold pass's ms: linear in depth at each timed stream count, then in streams (past the widest, by its slope).
pub fn holdMs(costs: []const HoldCost, streams: usize, depth: i64) f64 {
    var below: ?u32 = null;
    var above: ?u32 = null;
    for (costs) |c| {
        if (c.streams <= streams and (below == null or c.streams > below.?)) below = c.streams;
        if (c.streams >= streams and (above == null or c.streams < above.?)) above = c.streams;
    }
    const lo = below orelse above.?;
    const hi = above orelse lo;
    const at_lo = atDepth(costs, lo, depth);
    if (hi == lo) {
        if (above != null) return at_lo;
        // past the widest timed count: the slope from the count below it
        var under: ?u32 = null;
        for (costs) |c| if (c.streams < lo and (under == null or c.streams > under.?)) {
            under = c.streams;
        };
        const u = under orelse return at_lo * @as(f64, @floatFromInt(streams)) / @as(f64, @floatFromInt(lo));
        const slope = (at_lo - atDepth(costs, u, depth)) / @as(f64, @floatFromInt(lo - u));
        return at_lo + slope * @as(f64, @floatFromInt(streams - lo));
    }
    const t = @as(f64, @floatFromInt(streams - lo)) / @as(f64, @floatFromInt(hi - lo));
    return at_lo + t * (atDepth(costs, hi, depth) - at_lo);
}

/// Interpolate neighboring depths, or extrapolate the nearest end segment (one alone: as timed).
fn atDepth(costs: []const HoldCost, streams: u32, depth: i64) f64 {
    var a: ?HoldCost = null;
    var b: ?HoldCost = null;
    for (costs) |c| {
        if (c.streams != streams) continue;
        if (c.depth == depth) return c.ms;
        if (c.depth < depth and (a == null or c.depth > a.?.depth)) a = c;
        if (c.depth > depth and (b == null or c.depth < b.?.depth)) b = c;
    }
    if (a == null) {
        a = b.?;
        b = null;
        for (costs) |c| if (c.streams == streams and c.depth > a.?.depth and (b == null or c.depth < b.?.depth)) {
            b = c;
        };
        if (b == null) return a.?.ms;
    } else if (b == null) {
        b = a.?;
        a = null;
        for (costs) |c| if (c.streams == streams and c.depth < b.?.depth and (a == null or c.depth > a.?.depth)) {
            a = c;
        };
        if (a == null) return b.?.ms;
    }
    const x = a.?;
    const y = b.?;
    const t = (@as(f64, @floatFromInt(depth)) - @as(f64, @floatFromInt(x.depth))) / @as(f64, @floatFromInt(y.depth - x.depth));
    return x.ms + t * (y.ms - x.ms);
}

fn gainOf(r: anytype, w: anytype) !f64 {
    if (w.gain) |g| if (w.granted != null) return g;
    return (try r.rates(w))[0];
}

fn rowsOf(w: anytype) f64 {
    return @floatFromInt(@max(1, w.granted orelse 1));
}

// Past the table, the widest measured price is a lower bound on the true cost of more rows.
fn lookupClamped(costs: *const Table, rows: i64) ?f64 {
    if (costs.slots.len == 0) return null;
    var idx = @min(rows, @as(i64, @intCast(costs.slots.len - 1)));
    while (idx >= 0) : (idx -= 1) {
        if (costs.get(idx)) |v| return v;
    }
    return null;
}

/// Granted holds kept, most expected drafts a row first, while they raise the next round's expected tokens a ms.
pub fn payHolds(r: anytype, whos: anytype, sampled: bool, out: []i64, total_streams: usize, bucket: u8) !void {
    if (whos.len > r.batch_rows) return error.BadHoldStreamCount;
    if (r.hold_order.len == 0) r.hold_order = try r.gpa.alloc(usize, r.batch_rows);
    const order = r.hold_order[0..whos.len];
    var m: usize = 0;
    var probes: usize = 0; // a probe after a grant of none keeps its hold: it measures the stream again
    var deepest: i64 = 0;
    for (whos, out, 0..) |w, d, i| {
        if (d <= 0) continue;
        if (w.granted == @as(?u32, 0)) {
            probes += 1;
            deepest = @max(deepest, d);
        } else {
            order[m] = i;
            m += 1;
        }
    }
    if (m == 0) return;
    const Ctx = struct {
        r: @TypeOf(r),
        whos: @TypeOf(whos),
        fn less(c: @This(), x: usize, y: usize) bool {
            const gx = gainOf(c.r, c.whos[x]) catch 0;
            const gy = gainOf(c.r, c.whos[y]) catch 0;
            return gx * rowsOf(c.whos[y]) > gy * rowsOf(c.whos[x]) or (gx * rowsOf(c.whos[y]) == gy * rowsOf(c.whos[x]) and x < y);
        }
    };
    std.mem.sort(usize, order[0..m], Ctx{ .r = r, .whos = whos }, Ctx.less);
    const paired = r.sharedPriceAt(total_streams, bucket, sampled);
    const streams = if (paired != null) total_streams else whos.len;
    const fixed = if (paired) |p| p.fixed else r.fixedMsAt(streams, bucket, sampled);
    const width: f64 = @floatFromInt(streams);
    // the streams a draft is counted over: block_pay's half of them in turn, every other one in one pass
    const wait: f64 = if (!r.k.lone_chances) 1 else @max(1, if (r.batched_heads) width - 1 else width / 2);
    var rows = width;
    var tokens = rows;
    var least = std.math.inf(f64);
    const plain = r.shared_costs.get(@intCast(streams)) orelse return;
    const probe_ms = if (probes > 0) holdMs(r.k.hold_costs, probes, deepest) + r.k.absorb_ms else 0;
    var best = tokens / (plain + (if (paired) |p| p.plain else fixed) + probe_ms);
    if (wait > 1) best *= r.k.plain_margin;
    var keep: usize = 0;
    for (order[0..m], 1..) |i, k| {
        rows += rowsOf(whos[i]);
        const gain = try gainOf(r, whos[i]);
        tokens += gain;
        least = @min(least, gain);
        deepest = @max(deepest, out[i]);
        const verify = lookupClamped(r.shared_costs, @intFromFloat(@ceil(rows))) orelse break;
        const extra = (if (paired) |p| p.row else r.row_cost.extraMsAt(streams, bucket, sampled)) * (rows - width);
        const lead = tokens - width - (if (k == streams) width * least else 0); // drafts past what every stream gains
        const now = (tokens - lead * (1 - 1 / wait)) / (verify + (if (extra < 0) @max(extra, plain - verify) else extra) + fixed + holdMs(r.k.hold_costs, k + probes, deepest) + r.k.absorb_ms);
        if (now > best) {
            best = now;
            keep = k;
        }
    }
    for (order[keep..m]) |i| out[i] = 0;
}

test "hold prices retain measured kernel transitions and use the adjacent depth segment" {
    const t = [_]HoldCost{
        .{ .streams = 8, .depth = 4, .ms = 18 },
        .{ .streams = 8, .depth = 1, .ms = 10 },
        .{ .streams = 8, .depth = 2, .ms = 17 },
    };
    try std.testing.expectEqual(@as(f64, 17), holdMs(&t, 8, 2));
    try std.testing.expectEqual(@as(f64, 17.5), holdMs(&t, 8, 3));
    try std.testing.expectEqual(@as(f64, 18.5), holdMs(&t, 8, 5));
    try std.testing.expectEqual(@as(f64, 3), holdMs(&t, 8, 0));
}

test "a hold's ms between and past the timed passes" {
    const t = [_]HoldCost{ .{ .streams = 1, .depth = 1, .ms = 1.0 }, .{ .streams = 1, .depth = 4, .ms = 2.5 }, .{ .streams = 4, .depth = 1, .ms = 3.0 }, .{ .streams = 4, .depth = 4, .ms = 4.5 }, .{ .streams = 8, .depth = 1, .ms = 4.0 } };
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), holdMs(&t, 1, 1), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), holdMs(&t, 1, 3), 1e-12); // linear in depth
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), holdMs(&t, 1, 5), 1e-12); // and past the deepest
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 + 2.0 / 3.0), holdMs(&t, 2, 1), 1e-12); // linear in streams
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), holdMs(&t, 8, 3), 1e-12); // one depth timed: as timed
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), holdMs(&t, 12, 1), 1e-12); // past the widest: the slope below it
}
