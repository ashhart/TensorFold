//! A committed token's log probability under the target's raw distribution, with its best tokens (OpenAI logprobs).
const std = @import("std");

/// The most alternatives a row carries (OpenAI's `top_logprobs` limit).
pub const max_top = 20;

/// The words a backend writes for one row: the log normalizer, the pick's logit, the best ids, their logits, the rank.
pub const words = 3 + 2 * max_top;

pub const Row = struct {
    token: u32, // the committed token
    logprob: f32, // its log probability; NaN when it was forced and is not among the best `count`
    count: u8 = 0,
    forced: bool = false, // true when forced to a token other than the model's pick via `forToken`
    ids: [max_top]u32 = undefined, // logit descending, ties by the lower id
    logprobs: [max_top]f32 = undefined,
    rank: u32 = 0, // vLLM's: the vocabulary's tokens at or above it, itself included, when the backend was asked for it

    /// One row from a backend's words: `pick` is the token whose logit the backend gathered, `count` best ids follow.
    pub fn fromWords(w: []const u32, pick: u32, count: u8) Row {
        std.debug.assert(count <= max_top and w.len >= words);
        const lse: f32 = @bitCast(w[0]);
        var r: Row = .{ .token = pick, .logprob = @as(f32, @bitCast(w[1])) - lse, .count = count, .rank = w[2 + 2 * max_top] };
        for (0..count) |i| {
            r.ids[i] = w[2 + i];
            r.logprobs[i] = @as(f32, @bitCast(w[2 + max_top + i])) - lse;
        }
        return r;
    }

    /// A forced token's row at this position: its log probability among the best, else NaN.
    pub fn forToken(r: Row, token: u32) Row {
        if (token == r.token) return r;
        var out = r;
        out.token = token;
        out.forced = true;
        out.logprob = std.math.nan(f32);
        for (r.ids[0..r.count], r.logprobs[0..r.count]) |id, lp| {
            if (id == token) out.logprob = lp;
        }
        return out;
    }
};

/// A bf16 word as its f32 value.
fn bf16(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

const bf16_lanes = 8;

/// Direct-mapped cache over all 16-bit BF16 patterns: 12-bit slot (sign + low 4 exp + mantissa) and 4-bit tag.
const Bf16ExpCache = struct {
    const size = 4096;
    const empty_tag: u8 = 0xff;
    tags: [size]u8,
    vals: [size]f64,
    misses: usize = 0,

    inline fn lookup(self: *Bf16ExpCache, w: u16, most: f64) f64 {
        const slot: usize = ((w & 0x8000) >> 4) | (w & 0x07ff);
        const tag: u8 = @intCast((w >> 11) & 0x0f);
        if (self.tags[slot] == tag) return self.vals[slot];
        return self.fill(w, slot, tag, most);
    }

    noinline fn fill(self: *Bf16ExpCache, w: u16, slot: usize, tag: u8, most: f64) f64 {
        self.misses += 1;
        const v = @exp(@as(f64, bf16(w)) - most);
        self.tags[slot] = tag;
        self.vals[slot] = v;
        return v;
    }
};

/// Maximum BF16 logit in `l`, matching scalar `@max(most, bf16(w))` across finite, infinite and NaN lanes.
fn maxBf16(l: []const u16) f64 {
    var vmax: @Vector(bf16_lanes, f32) = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + bf16_lanes <= l.len) : (i += bf16_lanes) {
        const vw: @Vector(bf16_lanes, u16) = l[i..][0..bf16_lanes].*;
        const vx: @Vector(bf16_lanes, f32) = @bitCast(@as(@Vector(bf16_lanes, u32), vw) << @splat(16));
        vmax = @max(vmax, vx);
    }
    var most: f64 = -std.math.inf(f64);
    const lanes: [bf16_lanes]f32 = vmax;
    for (lanes) |v| most = @max(most, @as(f64, v));
    while (i < l.len) : (i += 1) most = @max(most, @as(f64, bf16(l[i])));
    return most;
}

/// Scalar-order FP64 sum of `exp(bf16(w) - most)`, memoizing distinct BF16 words and skipping zero-underflow terms.
fn sumExpBf16(l: []const u16, most: f64) f64 {
    if (!std.math.isFinite(most) or l.len < 256) {
        var sum: f64 = 0;
        for (l) |w| sum += @exp(@as(f64, bf16(w)) - most);
        return sum;
    }
    // Below `skip_f32`, `x - most < -750 < ln(2^-1075)` so `exp` rounds to exact `+0.0`; NaN compares false.
    const skip_f32: f32 = if (@abs(most) < 262144.0) @floatCast(most - 760.0) else @floatCast(most);
    const vskip: @Vector(bf16_lanes, f32) = @splat(skip_f32);
    var cache: Bf16ExpCache = .{ .tags = @splat(Bf16ExpCache.empty_tag), .vals = undefined };
    var sum: f64 = 0;
    var active: usize = 0;
    var i: usize = 0;
    while (i + bf16_lanes <= l.len) : (i += bf16_lanes) {
        const vw: @Vector(bf16_lanes, u16) = l[i..][0..bf16_lanes].*;
        const vx: @Vector(bf16_lanes, f32) = @bitCast(@as(@Vector(bf16_lanes, u32), vw) << @splat(16));
        const under = vx < vskip;
        if (@reduce(.And, under)) continue;
        if (!@reduce(.Or, under)) {
            inline for (0..bf16_lanes) |j| sum += cache.lookup(l[i + j], most);
            active += bf16_lanes;
        } else {
            const under_lanes: [bf16_lanes]bool = under;
            inline for (0..bf16_lanes) |j| if (!under_lanes[j]) {
                sum += cache.lookup(l[i + j], most);
                active += 1;
            };
        }
        // Bail out to direct `@exp` when adversarial inputs thrash the direct-mapped cache.
        if (active >= 2048 and cache.misses * 4 > active * 3) {
            i += bf16_lanes;
            return sumExpBf16Direct(l[i..], most, skip_f32, sum);
        }
    }
    while (i < l.len) : (i += 1) {
        const w = l[i];
        if (!(bf16(w) < skip_f32)) sum += cache.lookup(w, most);
    }
    return sum;
}

/// Finish a high-miss BF16 exp sum directly without cache updates while keeping the same underflow skip and order.
fn sumExpBf16Direct(tail: []const u16, most: f64, skip_f32: f32, init_sum: f64) f64 {
    const vskip: @Vector(bf16_lanes, f32) = @splat(skip_f32);
    var sum = init_sum;
    var i: usize = 0;
    while (i + bf16_lanes <= tail.len) : (i += bf16_lanes) {
        const vw: @Vector(bf16_lanes, u16) = tail[i..][0..bf16_lanes].*;
        const vx: @Vector(bf16_lanes, f32) = @bitCast(@as(@Vector(bf16_lanes, u32), vw) << @splat(16));
        const under = vx < vskip;
        if (@reduce(.And, under)) continue;
        const vals: [bf16_lanes]f32 = vx;
        const under_lanes: [bf16_lanes]bool = under;
        inline for (0..bf16_lanes) |j| if (!under_lanes[j]) {
            sum += @exp(@as(f64, vals[j]) - most);
        };
    }
    while (i < tail.len) : (i += 1) {
        const x = bf16(tail[i]);
        if (!(x < skip_f32)) sum += @exp(@as(f64, x) - most);
    }
    return sum;
}

/// Insert one candidate into a full `max_top` table and return the refreshed cutoff `r.logprobs[max_top - 1] + lse`.
inline fn insertTopBf16(r: *Row, lse: f32, x: f32, id: usize) f32 {
    var at: usize = max_top - 1;
    while (at > 0 and x > r.logprobs[at - 1] + lse) : (at -= 1) {
        r.ids[at] = r.ids[at - 1];
        r.logprobs[at] = r.logprobs[at - 1];
    }
    r.ids[at] = @intCast(id);
    r.logprobs[at] = x - lse;
    return r.logprobs[max_top - 1] + lse;
}

/// Fill the `max_top` best ids and logprobs for `bf16Row`, screening 8-element blocks against the current cutoff.
fn topBf16(l: []const u16, lse: f32, r: *Row) void {
    var filled: usize = 0;
    var i: usize = 0;
    while (i < l.len and filled < max_top) : (i += 1) {
        const x = bf16(l[i]);
        var at = filled;
        while (at > 0 and x > r.logprobs[at - 1] + lse) : (at -= 1) {
            r.ids[at] = r.ids[at - 1];
            r.logprobs[at] = r.logprobs[at - 1];
        }
        r.ids[at] = @intCast(i);
        r.logprobs[at] = x - lse;
        filled += 1;
    }
    if (filled < max_top) return;
    var cutoff = r.logprobs[max_top - 1] + lse;
    while (i + bf16_lanes <= l.len) : (i += bf16_lanes) {
        const vw: @Vector(bf16_lanes, u16) = l[i..][0..bf16_lanes].*;
        const vx: @Vector(bf16_lanes, f32) = @bitCast(@as(@Vector(bf16_lanes, u32), vw) << @splat(16));
        if (@reduce(.And, vx <= @as(@Vector(bf16_lanes, f32), @splat(cutoff)))) continue;
        const vals: [bf16_lanes]f32 = vx;
        for (vals, 0..) |x, j| {
            if (x <= cutoff) continue;
            cutoff = insertTopBf16(r, lse, x, i + j);
        }
    }
    while (i < l.len) : (i += 1) {
        const x = bf16(l[i]);
        if (x <= cutoff) continue;
        cutoff = insertTopBf16(r, lse, x, i);
    }
}

/// The row of bf16 logits `l` for `pick`: an fp64 normalizer, `count` best ids, ties to the lower id.
pub fn bf16Row(l: []const u16, pick: u32, count: u8) Row {
    const most = maxBf16(l);
    const sum = sumExpBf16(l, most);
    const lse: f32 = @floatCast(most + @log(sum));
    var r: Row = .{ .token = pick, .logprob = bf16(l[pick]) - lse, .count = max_top };
    topBf16(l, lse, &r);
    r.count = @min(count, max_top);
    return r;
}

/// The row of f32 logits `l` for `pick`: the same fp64 normalizer, `count` best ids and lower-id ties as `bf16Row`.
pub fn f32Row(l: []const f32, pick: u32, count: u8) Row {
    var most: f64 = -std.math.inf(f64);
    for (l) |w| most = @max(most, @as(f64, w));
    var sum: f64 = 0;
    for (l) |w| sum += @exp(@as(f64, w) - most);
    const lse: f64 = most + @log(sum);
    var r: Row = .{ .token = pick, .logprob = @floatCast(@as(f64, l[pick]) - lse), .count = max_top };
    var filled: usize = 0;
    // rank the raw logits: shifting by lse first rounds ties apart and can reorder 1-ulp neighbours
    for (l, 0..) |x, id| {
        if (filled == max_top and x <= l[r.ids[max_top - 1]]) continue;
        var at = @min(filled, max_top - 1);
        while (at > 0 and x > l[r.ids[at - 1]]) : (at -= 1) r.ids[at] = r.ids[at - 1];
        r.ids[at] = @intCast(id);
        filled = @min(filled + 1, max_top);
    }
    for (0..filled) |i| r.logprobs[i] = @floatCast(@as(f64, l[r.ids[i]]) - lse);
    r.count = @min(count, max_top);
    return r;
}

/// `f32Row` with vLLM's rank of `pick` over the whole vocabulary (a prompt token's row, as the HTTP entry shows it).
pub fn rankedF32Row(l: []const f32, pick: u32, count: u8) Row {
    var r = f32Row(l, pick, count);
    var at_or_above: u32 = 0;
    for (l) |x| at_or_above += @intFromBool(x >= l[pick]);
    r.rank = at_or_above;
    return r;
}

test "a ranked f32 row counts every token at or above the pick, ties and tokens past the best twenty included" {
    var l: [64]f32 = undefined;
    for (&l, 0..) |*w, i| w.* = -@as(f32, @floatFromInt(i / 2)); // pairs of equal logits, descending
    for ([_]u32{ 0, 1, 2, 5, 39, 40, 63 }) |pick| {
        const r = rankedF32Row(&l, pick, 5);
        try std.testing.expectEqual(pick / 2 * 2 + 2, r.rank);
        const plain = f32Row(&l, pick, 5);
        try std.testing.expectEqual(plain.token, r.token);
        try std.testing.expectEqual(@as(u32, @bitCast(plain.logprob)), @as(u32, @bitCast(r.logprob)));
        try std.testing.expectEqualSlices(u32, plain.ids[0..plain.count], r.ids[0..r.count]);
    }
    var flat: [30]f32 = @splat(2.5);
    flat[29] = 3.0;
    try std.testing.expectEqual(@as(u32, 1), rankedF32Row(&flat, 29, 0).rank);
    try std.testing.expectEqual(@as(u32, 30), rankedF32Row(&flat, 0, 0).rank);
}

test "an f32 row breaks equal-logit ties to the lowest ids, at any magnitude" {
    for ([_]f32{ 1e-6, 34.0 }) |v| {
        var l: [24]f32 = @splat(v);
        const r = f32Row(&l, 0, 20);
        for (0..20) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), r.ids[i]);
    }
}

test "an f32 row prefers a one-ulp larger logit over a lower id, and still ties to the lower id" {
    var l: [26]f32 = undefined;
    for (l[0..20]) |*w| w.* = 34.0;
    const hi = std.math.nextAfter(f32, 34.0, std.math.inf(f32));
    for (l[20..]) |*w| w.* = hi;
    const r = f32Row(&l, 0, 20);
    // the six 1-ulp leaders take the top slots in ascending id, then the equal bases in ascending id
    for (0..6) |i| try std.testing.expectEqual(@as(u32, @intCast(20 + i)), r.ids[i]);
    for (0..14) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), r.ids[6 + i]);
}

test "an f32 row's listed probabilities never sum past one, even on a large peak" {
    var l: [512]f32 = undefined;
    // a peak near +34 with twenty near-equal leaders and a wide tail below it
    for (l[0..20], 0..) |*w, i| w.* = 34.0 + @as(f32, @floatFromInt(i)) * 0.05;
    for (l[20..]) |*w| w.* = -20.0;
    const r = f32Row(&l, 0, 20);
    var total: f64 = 0;
    for (0..20) |i| {
        try std.testing.expect(r.logprobs[i] <= 0.0);
        total += @exp(@as(f64, r.logprobs[i]));
    }
    try std.testing.expect(total <= 1.0 + 1e-6);
}

test "an f32 row equals a bf16 row on bf16-representable logits, field for field" {
    var b: [64]u16 = undefined;
    for (&b, 0..) |*w, i| w.* = @intCast(@as(u32, @bitCast(@as(f32, @floatFromInt((i * 5) % 11)))) >> 16);
    var f: [64]f32 = undefined;
    for (&f, b) |*w, v| w.* = bf16(v);
    for ([_]u8{ 1, 5, 20 }) |count| for ([_]u32{ 0, 7, 63 }) |pick| {
        const want = bf16Row(&b, pick, count);
        const got = f32Row(&f, pick, count);
        try std.testing.expectEqual(want.token, got.token);
        try std.testing.expectEqual(want.count, got.count);
        try std.testing.expectEqual(want.rank, got.rank);
        try std.testing.expectApproxEqAbs(want.logprob, got.logprob, 1e-6);
        try std.testing.expectEqualSlices(u32, want.ids[0..want.count], got.ids[0..got.count]);
        for (want.logprobs[0..want.count], got.logprobs[0..got.count]) |a, bv|
            try std.testing.expectApproxEqAbs(a, bv, 1e-6);
    };
}

test "an f32 row: the normalizer, twenty best ids, ties to the lower id" {
    var l: [40]f32 = undefined;
    for (&l, 0..) |*w, i| w.* = @floatFromInt(i % 7);
    const r = f32Row(&l, 6, 20);
    try std.testing.expectEqual(@as(u32, 6), r.ids[0]);
    try std.testing.expectEqual(@as(u32, 13), r.ids[1]);
    try std.testing.expectEqual(@as(u8, 20), r.count);
    try std.testing.expect(r.logprobs[0] == r.logprob and r.logprobs[19] <= r.logprobs[18]);
}

test "a row reads the normalizer, the pick and the best ids from the backend's words" {
    var w: [words]u32 = @splat(0);
    w[0] = @bitCast(@as(f32, 2.5));
    w[1] = @bitCast(@as(f32, 2.0));
    w[2] = 7;
    w[3] = 9;
    w[2 + max_top] = @bitCast(@as(f32, 2.0));
    w[3 + max_top] = @bitCast(@as(f32, 1.0));
    const r = Row.fromWords(&w, 7, 2);
    try std.testing.expectEqual(@as(f32, -0.5), r.logprob);
    try std.testing.expectEqualSlices(u32, &.{ 7, 9 }, r.ids[0..2]);
    try std.testing.expectEqual(@as(f32, -1.5), r.logprobs[1]);
    try std.testing.expectEqual(@as(f32, -1.5), r.forToken(9).logprob);
    try std.testing.expect(r.forToken(9).forced);
    try std.testing.expect(!r.forToken(7).forced);
    const missing = r.forToken(3);
    try std.testing.expect(missing.forced and std.math.isNan(missing.logprob));
    const bare = Row.fromWords(&w, 7, 0).forToken(3);
    try std.testing.expect(bare.forced and bare.count == 0 and std.math.isNan(bare.logprob));
}

test "a bf16 row: the normalizer, the best ids in order, ties to the lower id" {
    var l: [40]u16 = undefined;
    for (&l, 0..) |*w, i| w.* = @intCast(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 7)))) >> 16);
    const r = bf16Row(&l, 6, 20);
    try std.testing.expectEqual(@as(u32, 6), r.ids[0]);
    try std.testing.expectEqual(@as(u32, 13), r.ids[1]);
    try std.testing.expect(r.logprobs[0] == r.logprob and r.logprobs[19] <= r.logprobs[18]);
}

// Private oracle copied verbatim from main 920fe22c97995d3dae9bed3e320f08aaa64c25ae's step5/backend.zig.
const oracle = struct {
    const lanes = struct {
        const LogprobRow = Row;
        const logprob = struct {
            const max_top = 20;
        };
    };

    fn logit(word: u16) f32 {
        return @bitCast(@as(u32, word) << 16);
    }

    fn row(l: []const u16, pick: u32, count: u8) lanes.LogprobRow {
        const top = lanes.logprob.max_top;
        var most: f64 = -std.math.inf(f64);
        for (l) |w| most = @max(most, logit(w));
        var sum: f64 = 0;
        for (l) |w| sum += @exp(@as(f64, logit(w)) - most);
        const lse: f32 = @floatCast(most + @log(sum));
        var r: lanes.LogprobRow = .{ .token = pick, .logprob = logit(l[pick]) - lse, .count = top };
        var filled: usize = 0;
        for (l, 0..) |w, id| {
            const x = logit(w);
            if (filled == top and x <= r.logprobs[top - 1] + lse) continue;
            var at = @min(filled, top - 1);
            while (at > 0 and x > r.logprobs[at - 1] + lse) : (at -= 1) {
                r.ids[at] = r.ids[at - 1];
                r.logprobs[at] = r.logprobs[at - 1];
            }
            r.ids[at] = @intCast(id);
            r.logprobs[at] = x - lse;
            filled = @min(filled + 1, top);
        }
        r.count = @min(count, top);
        return r;
    }
};

fn expectOracleBits(l: []const u16, count: u8) !void {
    const pick: u32 = @intCast(l.len / 3);
    const want = oracle.row(l, pick, count);
    const got = bf16Row(l, pick, count);
    try std.testing.expectEqual(want.token, got.token);
    try std.testing.expectEqual(@as(u32, @bitCast(want.logprob)), @as(u32, @bitCast(got.logprob)));
    try std.testing.expectEqual(want.count, got.count);
    try std.testing.expectEqual(want.rank, got.rank);
    for (0..@min(l.len, max_top)) |i| {
        try std.testing.expectEqual(want.ids[i], got.ids[i]);
        try std.testing.expectEqual(@as(u32, @bitCast(want.logprobs[i])), @as(u32, @bitCast(got.logprobs[i])));
    }
}

fn nextPattern(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn fillRandomBits(l: []u16, seed: u32) void {
    var state = seed;
    for (l) |*w| {
        const sign: u16 = @intCast(nextPattern(&state) & 0x8000);
        const exponent: u16 = @intCast(nextPattern(&state) % 255);
        const mantissa: u16 = @intCast(nextPattern(&state) & 0x7f);
        w.* = sign | (exponent << 7) | mantissa;
    }
}

fn expectRandomBits(width: usize, count: u8, seed: u32) !void {
    const l = try std.testing.allocator.alloc(u16, width);
    defer std.testing.allocator.free(l);
    fillRandomBits(l, seed);
    try expectOracleBits(l, count);
}

test "bit oracle: every alternatives count on one odd row" {
    var l: [33]u16 = undefined;
    fillRandomBits(&l, 0x92d68ca2);
    for (0..max_top + 1) |count| try expectOracleBits(&l, @intCast(count));
}

test "bit oracle: random small, boundary and odd widths" {
    for ([_]usize{ 1, 2, 3, 7, 19, 20, 21, 31, 33, 127 }, 0..) |width, i| {
        try expectRandomBits(width, @intCast(i % (max_top + 1)), 0x6c8e9cf5 ^ @as(u32, @intCast(i + 1)));
    }
}

test "bit oracle: ties and signed zeros keep identical ids and float bits" {
    const patterns = [_]u16{ 0x3f80, 0x3f80, 0x0000, 0x8000, 0xbf80, 0xbf80, 0x3f00, 0x3f00 };
    var l: [64]u16 = undefined;
    for (&l, 0..) |*w, i| w.* = patterns[i % patterns.len];
    for ([_]u8{ 0, 1, 3, 20 }) |count| try expectOracleBits(&l, count);
}

test "bit oracle: subnormals, infinities and NaN payloads" {
    const subnormal = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x0002, 0x8002, 0x007e, 0x807e };
    const infinities = [_]u16{ 0x7f80, 0xff80, 0x3f80, 0x7f80, 0xff80, 0xbf80, 0x0000, 0x8000 };
    const nans = [_]u16{ 0x7fc1, 0x7fff, 0xffc1, 0x7f81, 0xff81, 0x7fc0, 0xfffe, 0x3f80, 0x7fc1, 0xffc1, 0x0000, 0x8000 };
    for ([_]u8{ 0, 1, 5, 20 }) |count| {
        try expectOracleBits(&subnormal, count);
        try expectOracleBits(&infinities, count);
        try expectOracleBits(&nans, count);
    }
}

test "bit oracle: every direct caller vocabulary width" {
    // Ricursive, Hy4-flash, Step5, Spark25, Flint, Llama and MiniMax M3.
    for ([_]usize{ 100352, 120832, 128896, 131072, 150144, 166912, 200064 }, 0..) |width, i| {
        try expectRandomBits(width, @intCast((i * 3) % (max_top + 1)), 0x9e3779b9 ^ @as(u32, @intCast(i + 17)));
    }
}

test "bit oracle: exp cache slot collisions, bailout, grammar mask and boundary widths" {
    const gpa = std.testing.allocator;
    // Boundary widths around the cache threshold (256) and vector width (8).
    for ([_]usize{ 255, 256, 257, 263, 264, 265, 513 }, 0..) |width, i| {
        try expectRandomBits(width, 20, 0x51a7b3c9 ^ @as(u32, @intCast(i + 3)));
    }
    // Slot collision check: exponents 120 (0x3c00) and 136 (0x4400) share slot 0 with different 4-bit tags.
    var collided: [512]u16 = undefined;
    for (&collided, 0..) |*w, i| w.* = if (i % 2 == 0) @as(u16, 0x3c00 | @as(u16, @intCast(i & 0x7f))) else @as(u16, 0x4400 | @as(u16, @intCast(i & 0x7f)));
    collided[0] = 0x4400;
    try expectOracleBits(&collided, 20);
    // Grammar-masked row: mostly -inf with mixed active/NaN lanes at every block offset.
    var masked: [1031]u16 = @splat(0xff80);
    for (0..8) |lane| masked[256 + lane * 17 + lane] = @as(u16, 0x4000 | @as(u16, @intCast(lane)));
    try expectOracleBits(&masked, 20);
    for (0..8) |lane| {
        var with_nan = masked;
        with_nan[320 + lane] = 0x7fc1;
        try expectOracleBits(&with_nan, 20);
    }
    // Adversarial dense negative exponents trigger the high-miss direct fallback mid-row.
    const dense = try gpa.alloc(u16, 8192);
    defer gpa.free(dense);
    var seed: u32 = 0x13572468;
    for (dense) |*w| {
        const exp: u16 = @intCast(nextPattern(&seed) % 127);
        const man: u16 = @intCast(nextPattern(&seed) & 0x7f);
        w.* = 0x8000 | (exp << 7) | man;
    }
    try expectOracleBits(dense, 20);
}

test "bit oracle: exhaustive 65536 patterns at underflow-cutoff and signed-zero boundaries" {
    const gpa = std.testing.allocator;
    const row_buf = try gpa.alloc(u16, 65536);
    defer gpa.free(row_buf);
    for ([_]u16{ 0x4880, 0x487f, 0x4881, 0xc880, 0x4800, 0x47ff, 0x7f7f, 0xff7f, 0x0000, 0x8000, 0x4194 }) |target| {
        const cap = bf16(target);
        for (row_buf, 0..) |*dst, k| {
            const w: u16 = @intCast(k);
            const v = bf16(w);
            dst.* = if (std.math.isNan(v) or v > cap) target else w;
        }
        try expectOracleBits(row_buf, 20);
    }
    // Signed-zero maxima across every SIMD lane offset and nonfinite maxima (+inf, -inf, all-NaN).
    for (0..16) |pos| {
        var zneg: [272]u16 = @splat(0xff80);
        zneg[pos] = 0x8000;
        zneg[pos + 1] = 0x0000;
        try expectOracleBits(&zneg, 20);
        var zpos: [272]u16 = @splat(0xff80);
        zpos[pos] = 0x0000;
        zpos[pos + 1] = 0x8000;
        try expectOracleBits(&zpos, 20);
    }
    const all_nan: [272]u16 = @splat(0x7fc1);
    const all_ninf: [272]u16 = @splat(0xff80);
    var has_pinf: [272]u16 = @splat(0x3f80);
    has_pinf[131] = 0x7f80;
    try expectOracleBits(&all_nan, 20);
    try expectOracleBits(&all_ninf, 20);
    try expectOracleBits(&has_pinf, 20);
    // Single peak at 0.0 with tail at -36.0 keeps sub-1e-12 tail mass visible in f32 lse (catches aggressive cutoffs).
    var tail_mass: [512]u16 = @splat(0xc210);
    tail_mass[17] = 0x0000;
    try expectOracleBits(&tail_mass, 20);
}
