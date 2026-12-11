//! Which of the experts the GPU predicts for the next layer are read ahead (decode: one row).
const std = @import("std");
const sys = @import("sys");
const Gate = @import("expert_gate.zig").Gate;

/// TF_QWEN4_EXPERT_FORECAST_SRC: what predicts the next layer's experts for the read-ahead of a decode token.
pub const Src = enum { router, mixer };
var src: ?Src = null;
pub fn source() Src {
    if (src == null) {
        const one = (sys.environment.read(bool, "TF_QWEN4_EXPERT_FORECAST_SRC", false) catch false);
        src = if (one and @import("expert_env.zig").pipeline()) .mixer else .router;
    }
    return src.?;
}

/// TF_QWEN4_EXPERT_AHEAD_JOIN=1 (the `mixer` source with TF_QWEN4_EXPERT_SPLIT).
pub fn joined() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_AHEAD_JOIN", false) catch false);
}

/// TF_QWEN4_EXPERT_AHEAD_HOSTK=1 (the `mixer` source).
pub fn hostTopK() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_AHEAD_HOSTK", false) catch false);
}

/// TF_QWEN4_EXPERT_FORECAST_PREFILL=1 restores next-layer read-ahead during multi-row prefill (for A/B comparison).
pub fn prefillFromEnv() bool {
    const S = struct {
        var value: ?bool = null;
    };
    if (S.value == null) S.value = (sys.environment.read(bool, "TF_QWEN4_EXPERT_FORECAST_PREFILL", false) catch false);
    return S.value.?;
}

/// Where the pipe finds the mixer's prediction.
pub const Told = struct {
    gate: Gate,
    at: [*]const u32,
    experts: usize = 0,

    /// Copies the prediction to `out`.
    pub fn fetch(t: Told, reached: u64, out: []u32) bool {
        var spins: usize = 0;
        while (t.gate.value(t.gate.ctx) < reached) : (spins += 1) {
            if (spins < 4000) std.atomic.spinLoopHint() else if (!t.gate.wait(t.gate.ctx, reached, 250)) return false;
        }
        if (t.experts == 0) {
            @memcpy(out, t.at[0..out.len]);
            return true;
        }
        // The route's picks: the greatest logit first, the lower id on a tie; the last slot is the shared expert's.
        const logits: [*]const f32 = @ptrCast(t.at);
        var taken: [1024]bool = @splat(false);
        for (out[0 .. out.len - 1]) |*pick| {
            var best: usize = t.experts;
            for (0..@min(t.experts, taken.len)) |i| {
                if (!taken[i] and (best == t.experts or logits[i] > logits[best])) best = i;
            }
            if (best < taken.len) taken[best] = true;
            pick.* = @intCast(best);
        }
        out[out.len - 1] = @intCast(t.experts);
        return true;
    }
};

/// TF_QWEN4_EXPERT_FORECAST: how many of each row's predicted next-layer experts are read ahead at most.
pub fn widthFromEnv() usize {
    return (sys.environment.read(usize, "TF_QWEN4_EXPERT_FORECAST", std.math.maxInt(usize)) catch std.math.maxInt(usize));
}

/// TF_QWEN4_EXPERT_FORECAST_MIN (default 20).
pub fn minFromEnv() u32 {
    return (sys.environment.read(u32, "TF_QWEN4_EXPERT_FORECAST_MIN", 20) catch 20);
}

/// Percent of the predicted experts that were not resident and were then routed.
const Table = [8][6]u8;
const prior_router = Table{
    .{ 32, 61, 74, 81, 85, 90 },
    .{ 27, 53, 68, 73, 81, 86 },
    .{ 26, 48, 62, 67, 76, 81 },
    .{ 23, 43, 54, 59, 70, 76 },
    .{ 20, 37, 45, 52, 62, 67 },
    .{ 17, 31, 40, 47, 54, 61 },
    .{ 13, 25, 33, 41, 47, 55 },
    .{ 11, 22, 28, 34, 42, 46 },
};
/// The same for the `mixer` source (256 + 299 + 299 decode tokens of the same three prompts).
const prior_mixer = Table{
    .{ 72, 92, 94, 95, 97, 98 },
    .{ 62, 84, 90, 91, 93, 96 },
    .{ 55, 77, 82, 87, 89, 92 },
    .{ 48, 68, 76, 80, 85, 87 },
    .{ 41, 59, 67, 73, 76, 81 },
    .{ 34, 50, 59, 62, 67, 73 },
    .{ 27, 40, 47, 51, 58, 62 },
    .{ 21, 31, 39, 42, 48, 50 },
};
/// Predictions past this rank are not read.
pub const ranks = prior_router.len;
const unit: u32 = 256; // one prediction
const weight: u32 = 2 * unit; // the table counts as two predictions of this expert

fn column(heat: u32, one: u32) usize {
    if (heat == 0) return 0;
    var at: usize = 1;
    for ([_]u64{ 25, 50, 90, 150 }) |edge| at += @intFromBool(@as(u64, heat) * 100 >= edge * one);
    return at;
}

pub const Odds = struct {
    min: u32,
    /// The table of the source in use.
    prior: *const Table,
    /// Per key: its predictions lately.
    told: []u16,
    came: []u16,
    /// Per layer: the keys predicted for it that its demand has not settled yet (`rows` rows' ranks at most).
    last: []usize,
    count: []u8,

    /// A forward's rows that can each have a prediction: a decode token and the token drafted after it.
    pub const rows = 2;

    pub fn init(a: std.mem.Allocator, keys: usize, layers: usize, min: u32) !Odds {
        const told = try a.alloc(u16, keys * 2);
        errdefer a.free(told);
        const last = try a.alloc(usize, layers * ranks * rows);
        errdefer a.free(last);
        const count = try a.alloc(u8, layers);
        @memset(told, 0);
        @memset(count, 0);
        return .{ .min = min, .prior = if (source() == .mixer) &prior_mixer else &prior_router, .told = told[0..keys], .came = told[keys..], .last = last, .count = count };
    }

    pub fn deinit(o: *Odds, a: std.mem.Allocator) void {
        a.free(o.told.ptr[0 .. o.told.len * 2]);
        a.free(o.last);
        a.free(o.count);
    }

    /// A forward ended.
    pub fn age(o: *Odds) void {
        for (o.told.ptr[0 .. o.told.len * 2]) |*x| x.* = @intCast(@as(u32, x.*) * 9 / 10);
    }

    /// `layer` was routed to `keys`: each expert predicted for it was told once more, and the routed ones came.
    pub fn settle(o: *Odds, layer: usize, keys: []const usize) void {
        const n = o.count[layer];
        o.count[layer] = 0;
        for (o.last[layer * ranks * rows ..][0..n]) |key| {
            o.told[key] +|= @intCast(unit);
            if (std.mem.indexOfScalar(usize, keys, key) != null) o.came[key] +|= @intCast(unit);
        }
    }

    /// `keys`: the experts predicted for `layer`, best rank first; `heat` per key, `one` a demand.
    pub fn choose(o: *Odds, layer: usize, keys: []usize, heat: []const u32, one: u32, clock: anytype, limit: usize) !usize {
        return o.chooseRow(layer, 0, 100, keys, heat, one, clock, limit);
    }

    /// The same for row `row` of a forward (the rows in order from 0, which begins the layer's prediction).
    pub fn chooseRow(o: *Odds, layer: usize, row: usize, percent: u32, keys: []usize, heat: []const u32, one: u32, clock: anytype, limit: usize) !usize {
        const n = @min(keys.len, ranks);
        if (row >= rows) return 0;
        if (row == 0) o.count[layer] = 0;
        // each key is told once a forward, whichever rows predict it
        const all = o.last[layer * ranks * rows ..][0 .. ranks * rows];
        const told = keys[0..n];
        for (told) |key| if (std.mem.indexOfScalar(usize, all[0..o.count[layer]], key) == null) {
            all[o.count[layer]] = key;
            o.count[layer] += 1;
        };
        var ranked: [ranks]usize = undefined;
        @memcpy(ranked[0..n], told);
        var num: [ranks]u32 = undefined;
        var den: [ranks]u32 = undefined;
        var kept: usize = 0;
        for (ranked[0..n], 0..) |key, rank| {
            if (try clock.peek(key) != null) continue;
            const a = @as(u32, o.came[key]) * 100 + weight * o.prior[rank][column(heat[key], one)];
            const b = @as(u32, o.told[key]) + weight;
            if (@as(u64, a) * @min(percent, 100) < @as(u64, o.min) * b * 100) continue;
            var at = kept;
            while (at > 0 and @as(u64, a) * den[at - 1] > @as(u64, num[at - 1]) * b) : (at -= 1) {
                keys[at] = keys[at - 1];
                num[at] = num[at - 1];
                den[at] = den[at - 1];
            }
            keys[at] = key;
            num[at] = a;
            den[at] = b;
            kept += 1;
        }
        return @min(kept, limit);
    }
};

test "expert forecast: chance orders the predicted experts, drops the unlikely and the resident, and learns" {
    const a = std.testing.allocator;
    const one: u32 = 1 << 16;
    const Clock = struct {
        resident: usize,
        pub fn peek(c: *const @This(), key: usize) !?usize {
            return if (key == c.resident) 0 else null;
        }
    };
    var o = try Odds.init(a, 16, 2, 30);
    defer o.deinit(a);
    var heat: [16]u32 = @splat(0);
    heat[11] = one; // rank 4 and hot: 70%
    heat[12] = one / 10; // rank 5, lukewarm: 37%
    var keys = [_]usize{ 8, 9, 10, 11, 12, 13 };
    // rank 1 cold 32%, rank 2 resident, rank 3 cold 26% (under 30), rank 4 hot 70%, rank 5 37%, rank 6 cold 17%
    try std.testing.expectEqual(3, try o.choose(1, &keys, &heat, one, &Clock{ .resident = 9 }, 8));
    try std.testing.expectEqualSlices(usize, &.{ 11, 12, 8 }, keys[0..3]);
    // key 8 keeps being predicted and never comes: after three forwards its chance is 2 * 32 / 5 = 12%
    for (0..3) |_| {
        o.settle(1, &.{ 11, 12 });
        keys = .{ 8, 9, 10, 11, 12, 13 };
        _ = try o.choose(1, &keys, &heat, one, &Clock{ .resident = 9 }, 8);
    }
    try std.testing.expectEqual(3 * 256, o.told[8]);
    try std.testing.expectEqual(0, o.came[8]);
    try std.testing.expectEqual(3 * 256, o.came[11]);
    keys = .{ 8, 9, 10, 11, 12, 13 };
    try std.testing.expectEqual(1, try o.choose(1, &keys, &heat, one, &Clock{ .resident = 9 }, 1));
    try std.testing.expectEqualSlices(usize, &.{11}, keys[0..1]);
    keys = .{ 8, 9, 10, 11, 12, 13 };
    try std.testing.expectEqual(2, try o.choose(1, &keys, &heat, one, &Clock{ .resident = 9 }, 8));
    try std.testing.expectEqualSlices(usize, &.{ 11, 12 }, keys[0..2]);
    o.age();
    try std.testing.expectEqual(3 * 256 * 9 / 10, o.told[8]);
}

test "expert forecast: a second row adds its predictions to the layer's, scaled by the chance that its token is read" {
    const a = std.testing.allocator;
    const one: u32 = 1 << 16;
    const Clock = struct {
        pub fn peek(_: *const @This(), _: usize) !?usize {
            return null;
        }
    };
    var o = try Odds.init(a, 16, 2, 30);
    defer o.deinit(a);
    o.prior = &prior_mixer;
    const heat: [16]u32 = @splat(0);
    var first = [_]usize{ 8, 9 };
    try std.testing.expectEqual(2, try o.chooseRow(1, 0, 100, &first, &heat, one, &Clock{}, 8)); // 72%, 62%
    // the drafted row at a 45% chance of landing: 72% -> 32%, 62% -> 28% (under 30); key 9 is told once
    var second = [_]usize{ 10, 9 };
    try std.testing.expectEqual(1, try o.chooseRow(1, 1, 45, &second, &heat, one, &Clock{}, 8));
    try std.testing.expectEqual(10, second[0]);
    try std.testing.expectEqual(3, o.count[1]);
    o.settle(1, &.{ 8, 10 });
    try std.testing.expectEqual(256, o.told[9]);
    try std.testing.expectEqual(0, o.came[9]);
    try std.testing.expectEqual(256, o.came[10]);
    // the next forward's first row begins the layer's prediction again
    first = .{ 8, 9 };
    _ = try o.chooseRow(1, 0, 100, &first, &heat, one, &Clock{}, 8);
    try std.testing.expectEqual(2, o.count[1]);
}

test "expert forecast: the mixer's table rates a cold first rank likelier, and its prediction is fetched once told" {
    const a = std.testing.allocator;
    const one: u32 = 1 << 16;
    const Clock = struct {
        pub fn peek(_: *const @This(), _: usize) !?usize {
            return null;
        }
    };
    var o = try Odds.init(a, 16, 2, 50);
    defer o.deinit(a);
    const heat: [16]u32 = @splat(0);
    var keys = [_]usize{ 8, 9, 10 };
    try std.testing.expectEqual(0, try o.choose(1, &keys, &heat, one, &Clock{}, 8)); // router: 32%, 27%, 26%
    o.prior = &prior_mixer;
    keys = .{ 8, 9, 10 };
    try std.testing.expectEqual(3, try o.choose(1, &keys, &heat, one, &Clock{}, 8)); // mixer: 72%, 62%, 55%
    const Ev = struct {
        var at: u64 = 0;
        fn value(_: *anyopaque) u64 {
            return at;
        }
        fn set(_: *anyopaque, v: u64) void {
            at = v;
        }
        fn wait(_: *anyopaque, v: u64, _: u64) bool {
            return at >= v;
        }
    };
    var ctx: u8 = 0;
    const picks = [_]u32{ 7, 5, 3 };
    const told: Told = .{ .gate = .{ .ctx = &ctx, .value = Ev.value, .set = Ev.set, .wait = Ev.wait }, .at = &picks };
    var out: [3]u32 = @splat(0);
    try std.testing.expect(!told.fetch(3, &out));
    Ev.at = 3;
    try std.testing.expect(told.fetch(3, &out));
    try std.testing.expectEqualSlices(u32, &picks, &out);
    const logits = [_]f32{ 0.5, 2, -1, 2, 0.25, 9 }; // five experts and the shared gate's logit
    const routed: Told = .{ .gate = told.gate, .at = @ptrCast(&logits), .experts = 5 };
    try std.testing.expect(routed.fetch(3, &out));
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 5 }, &out);
}
