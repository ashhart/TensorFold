//! QTIP bitshift-trellis coding (arXiv:2406.11235) at 3.25 bits/value with a compute-based Gaussian codebook.
const std = @import("std");

pub const Config = struct {
    l: u5 = 16,
    kv: u6 = 13,
    v: u5 = 4,
    scale: f32 = 1,
};

/// The .q325 preset: 13 input bits per 4 emitted values.
pub const q325: Config = .{};

/// Stream bits for `n` emitted blocks: the first node's L bits plus one kV-bit group per following node.
pub fn bitsFor(cfg: Config, n: u32) usize {
    return cfg.l + (n - 1) * cfg.kv;
}

pub fn bytesFor(cfg: Config, n: u32) usize {
    return (bitsFor(cfg, n) + 7) / 8;
}

/// The node emitting block `t`: the L-bit window at offset t*kV, so node_t's low L-kV bits are node_{t-1}'s high bits.
pub fn node(cfg: Config, stream: []const u8, t: u32) u32 {
    const off: usize = t * cfg.kv;
    var w: u32 = 0;
    var i: usize = 0;
    while (i < cfg.l) : (i += 1) {
        const bit = off + i;
        w |= @as(u32, stream[bit / 8] >> @intCast(bit % 8) & 1) << @intCast(i);
    }
    return w;
}

/// Node `j`'s codebook component `d`: a fixed Gaussian draw, generated not stored.
fn cb(j: u32, d: u32) f32 {
    var g = std.Random.SplitMix64.init(@as(u64, j) *% 6364136223846793005 +% @as(u64, d) *% 1442695040888963407);
    const a = g.next();
    const b = g.next();
    const ua = @as(f64, @floatFromInt(a >> 11 | 1)) / @as(f64, @floatFromInt(@as(u64, 1) << 53));
    const ub = @as(f64, @floatFromInt(b >> 11)) / @as(f64, @floatFromInt(@as(u64, 1) << 53));
    return @floatCast(@sqrt(-2 * @log(ua)) * @cos(2 * std.math.pi * ub));
}

/// Blocks `t` 0..n of the stream to `out` ([n*v] f32): pure window reads, any order.
pub fn decode(cfg: Config, stream: []const u8, n: u32, out: []f32) void {
    var t: u32 = 0;
    while (t < n) : (t += 1) {
        const j = node(cfg, stream, t);
        for (0..cfg.v) |d| out[t * cfg.v + d] = cb(j, @intCast(d)) * cfg.scale;
    }
}

/// Nearest-walk encoding of `target` ([n*v] f32, ~unit variance) by Viterbi over the trellis; kv <= l.
pub fn encode(cfg: Config, target: []const f32, n: u32, stream: []u8, alloc: std.mem.Allocator) !void {
    std.debug.assert(target.len == n * cfg.v and cfg.kv <= cfg.l and n > 0);
    std.debug.assert(stream.len >= bytesFor(cfg, n));
    @memset(stream[0..bytesFor(cfg, n)], 0);
    const states = @as(usize, 1) << cfg.l;
    const span = @as(usize, 1) << @intCast(cfg.l - cfg.kv);
    var cost = try alloc.alloc(f32, states);
    var parent = try alloc.alloc(u16, states * (n - 1));
    var back = try alloc.alloc(u32, n);
    defer alloc.free(cost);
    defer alloc.free(parent);
    defer alloc.free(back);
    for (0..states) |j| cost[j] = dist(target[0..cfg.v], @intCast(j), cfg.v);
    var t: u32 = 0;
    while (t + 1 < n) : (t += 1) {
        var next = try alloc.alloc(f32, states);
        defer alloc.free(next);
        for (0..states) |j| {
            var best = std.math.inf(f32);
            var arg: u16 = 0;
            const low = j & (span - 1);
            for (0..(@as(usize, 1) << cfg.kv)) |h| {
                const i = (low << cfg.kv) + h;
                const c = cost[i] + dist(target[(t + 1) * cfg.v ..][0..cfg.v], @intCast(j), cfg.v);
                if (c < best) {
                    best = c;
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
    var tt: u32 = n;
    while (tt > 0) {
        tt -= 1;
        back[tt] = j;
        if (tt > 0) j = parent[(tt - 1) * states + j];
    }
    putBits(stream, 0, cfg.l, back[0]);
    for (1..n) |t5| putBits(stream, t5 * cfg.kv + (cfg.l - cfg.kv), cfg.kv, back[t5] >> @intCast(cfg.l - cfg.kv));
}

fn dist(seg: []const f32, j: u32, v: u5) f32 {
    var d: f32 = 0;
    for (0..v) |i| {
        const e = seg[i] - cb(j, @intCast(i));
        d += e * e;
    }
    return d;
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
    decode(small, &stream, n, &got);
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
    try std.testing.expectEqual(@as(usize, 16 + 7 * 13), bitsFor(q325, 8));
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    var target: [4]f32 = undefined;
    for (&target) |*x| x.* = r.floatNorm(f32);
    const small: Config = .{ .l = 6, .kv = 4, .v = 2 };
    var a: [8]u8 = undefined;
    var b: [8]u8 = undefined;
    try encode(small, &target, 2, &a, std.testing.allocator);
    try encode(small, &target, 2, &b, std.testing.allocator);
    try std.testing.expectEqualSlices(u8, a[0..bytesFor(small, 2)], b[0..bytesFor(small, 2)]);
    var stream = [_]u8{ 0b10110101, 0 };
    var one: [4]f32 = undefined;
    decode(q325, &stream, 1, &one);
    try std.testing.expect(node(q325, &stream, 0) == @as(u32, 0b10110101));
    try std.testing.expect(one[0] == cb(0b10110101, 0) * q325.scale);
}
