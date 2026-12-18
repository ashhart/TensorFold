//! Host-only bitshift trellis: checked streams, scaled f32 emissions and a bounded f64 Viterbi objective.
const std = @import("std");

pub const Limits = struct {
    scratch_bytes: usize = 64 * 1024 * 1024,
    work: usize = 16 * 1024 * 1024,
};
pub const Config = struct {
    l: u5 = 16,
    kv: u6 = 13,
    v: u5 = 4,
    scale: f32 = 1,
    limits: Limits = .{},
};
pub const Error = error{ InvalidConfig, SizeOverflow, BadStreamLength, BadTargetLength, BadOutputLength, NonFiniteTarget, ReferenceBudget };

/// The preset uses 13 bits per four values asymptotically; every nonempty stream has three extra bits.
pub const q325: Config = .{};

fn valid(cfg: Config) Error!void {
    // The Gaussian magnitude is below nine; this scale bound keeps every f32 emission finite.
    if (cfg.l == 0 or cfg.l > 16 or cfg.kv == 0 or cfg.kv > cfg.l or cfg.v == 0 or cfg.v > 16 or
        !std.math.isFinite(cfg.scale) or cfg.scale <= 0 or cfg.scale > std.math.floatMax(f32) / 16)
        return error.InvalidConfig;
}
fn mul(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.SizeOverflow;
}
fn add(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch error.SizeOverflow;
}

/// Zero blocks need zero bits; other streams need L+(n-1)*kV, with checked usize arithmetic.
pub fn bitsFor(cfg: Config, n: usize) Error!usize {
    try valid(cfg);
    return if (n == 0) 0 else try add(cfg.l, try mul(n - 1, cfg.kv));
}
pub fn bytesFor(cfg: Config, n: usize) Error!usize {
    const bits = try bitsFor(cfg, n);
    return bits / 8 + @intFromBool(bits % 8 != 0);
}

/// Read one L-bit little-endian window at t*kV, bounded by the supplied byte slice.
pub fn node(cfg: Config, stream: []const u8, t: usize) Error!u32 {
    try valid(cfg);
    const off = try mul(t, cfg.kv);
    if (try add(off, cfg.l) > try mul(stream.len, 8)) return error.BadStreamLength;
    var value: u32 = 0;
    for (0..cfg.l) |i| {
        const bit = off + i;
        value |= @as(u32, stream[bit / 8] >> @intCast(bit % 8) & 1) << @intCast(i);
    }
    return value;
}

fn cb(j: u32, d: u32) f32 {
    var g = std.Random.SplitMix64.init(@as(u64, j) *% 6364136223846793005 +% @as(u64, d) *% 1442695040888963407);
    const a = g.next();
    const b = g.next();
    const ua = @as(f64, @floatFromInt(a >> 11 | 1)) / @as(f64, @floatFromInt(@as(u64, 1) << 53));
    const ub = @as(f64, @floatFromInt(b >> 11)) / @as(f64, @floatFromInt(@as(u64, 1) << 53));
    return @floatCast(@sqrt(-2 * @log(ua)) * @cos(2 * std.math.pi * ub));
}

/// Decode n blocks in order; oversized output and stream tails remain unused, and zero blocks write nothing.
pub fn decode(cfg: Config, stream: []const u8, n: usize, out: []f32) Error!void {
    const used = try bytesFor(cfg, n);
    const values = try mul(n, cfg.v);
    if (stream.len < used) return error.BadStreamLength;
    if (out.len < values) return error.BadOutputLength;
    for (0..n) |t| {
        const j = try node(cfg, stream, t);
        for (0..cfg.v) |d| out[t * cfg.v + d] = cb(j, @intCast(d)) * cfg.scale;
    }
}

/// Minimize blockwise f64 squared error over the decoded scaled f32 values; strict ties keep the first index.
pub fn encode(cfg: Config, target: []const f32, n: usize, stream: []u8, alloc: std.mem.Allocator) !void {
    const used = try bytesFor(cfg, n);
    if (target.len != try mul(n, cfg.v)) return error.BadTargetLength;
    if (stream.len < used) return error.BadStreamLength;
    for (target) |value| if (!std.math.isFinite(value)) return error.NonFiniteTarget;
    if (n == 0) return;
    const states = @as(usize, 1) << cfg.l;
    const parents = try mul(states, n - 1);
    const scratch = try add(try mul(states, 2 * @sizeOf(f64)), try add(try mul(parents, @sizeOf(u16)), try mul(n, @sizeOf(u32))));
    const work = try add(try mul(try mul(n, states), cfg.v), try mul(parents, @as(usize, 1) << @intCast(cfg.kv)));
    if (scratch > cfg.limits.scratch_bytes or work > cfg.limits.work) return error.ReferenceBudget;
    const cost = try alloc.alloc(f64, states);
    defer alloc.free(cost);
    const parent = try alloc.alloc(u16, parents);
    defer alloc.free(parent);
    const back = try alloc.alloc(u32, n);
    defer alloc.free(back);
    const next = try alloc.alloc(f64, states);
    defer alloc.free(next);
    for (0..states) |j| cost[j] = dist(cfg, target[0..cfg.v], @intCast(j));
    const overlap: u6 = @as(u6, cfg.l) - cfg.kv;
    const span = @as(usize, 1) << @intCast(overlap);
    var t: usize = 0;
    while (t + 1 < n) : (t += 1) {
        for (0..states) |j| {
            const emission = dist(cfg, target[(t + 1) * cfg.v ..][0..cfg.v], @intCast(j));
            var best = std.math.inf(f64);
            var arg: u16 = 0;
            const low = j & (span - 1);
            for (0..(@as(usize, 1) << @intCast(cfg.kv))) |h| {
                const i = (low << @intCast(cfg.kv)) + h;
                const candidate = cost[i] + emission;
                if (candidate < best) {
                    best = candidate;
                    arg = @intCast(i);
                }
            }
            next[j] = best;
            parent[t * states + j] = arg;
        }
        @memcpy(cost, next);
    }
    var best: u32 = 0;
    for (1..states) |j| if (cost[j] < cost[best]) {
        best = @intCast(j);
    };
    var j = best;
    var tt = n;
    while (tt > 0) {
        tt -= 1;
        back[tt] = j;
        if (tt > 0) j = parent[(tt - 1) * states + j];
    }
    @memset(stream[0..used], 0);
    putBits(stream, 0, cfg.l, back[0]);
    for (1..n) |at| putBits(stream, at * cfg.kv + overlap, cfg.kv, back[at] >> @intCast(overlap));
}

fn dist(cfg: Config, seg: []const f32, j: u32) f64 {
    var sum: f64 = 0;
    for (seg, 0..) |value, d| {
        const emission: f32 = cb(j, @intCast(d)) * cfg.scale;
        const delta = @as(f64, value) - @as(f64, emission);
        sum += delta * delta;
    }
    return sum;
}

fn putBits(stream: []u8, off: usize, count: u6, val: u32) void {
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const bit = off + i;
        stream[bit / 8] |= @as(u8, @intCast((val >> @intCast(i)) & 1)) << @intCast(bit % 8);
    }
}

test "qtip: decode reads back the encoded walk" {
    const small: Config = .{ .l = 8, .kv = 6, .v = 2 };
    var rng = std.Random.DefaultPrng.init(0x9133);
    const r = rng.random();
    const n = 12;
    var target: [n * 2]f32 = undefined;
    for (&target) |*x| x.* = r.floatNorm(f32);
    var stream: [64]u8 = undefined;
    try encode(small, &target, n, &stream, std.testing.allocator);
    var got: [n * 2]f32 = undefined;
    try decode(small, &stream, n, &got);
    var num: f64 = 0;
    var den: f64 = 0;
    for (target, got) |w, g| {
        const d = @as(f64, w) - g;
        num += d * d;
        den += @as(f64, w) * w;
    }
    try std.testing.expect(@sqrt(num / den) < 0.4);
}

test "qtip: rate, determinism, window reads at the real preset" {
    try std.testing.expectEqual(@as(usize, 16 + 7 * 13), try bitsFor(q325, 8));
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    var target: [4]f32 = undefined;
    for (&target) |*x| x.* = r.floatNorm(f32);
    const small: Config = .{ .l = 6, .kv = 4, .v = 2 };
    var a: [8]u8 = undefined;
    var b: [8]u8 = undefined;
    try encode(small, &target, 2, &a, std.testing.allocator);
    try encode(small, &target, 2, &b, std.testing.allocator);
    try std.testing.expectEqualSlices(u8, a[0..try bytesFor(small, 2)], b[0..try bytesFor(small, 2)]);
    var stream = [_]u8{ 0b10110101, 0 };
    var one: [4]f32 = undefined;
    try decode(q325, &stream, 1, &one);
    try std.testing.expect(try node(q325, &stream, 0) == @as(u32, 0b10110101));
    try std.testing.expect(one[0] == cb(0b10110101, 0) * q325.scale);
}

test {
    _ = @import("qtip325_test.zig");
}
