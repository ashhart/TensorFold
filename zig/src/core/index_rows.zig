//! Index scores, picks and lists, bit for bit CUDA sparse_rows/topk_rows and Metal sparse_rows; planted faults too.
const std = @import("std");
const fp4 = @import("nvfp4_round.zig");

pub const dim = 128;

/// The exact rule, or one planted fault: Q not rounded, heads summed last to first, ties to the higher ID, bf16 keys.
pub const Rule = enum { exact, q_unrounded, heads_reversed, higher_id, bf16_keys };

fn bf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

/// Keys a row at `pos` scores: positions sink .. pos - local, at most `ld`.
pub fn count(pos: usize, sink: usize, local: usize, ld: usize) usize {
    return @min((pos + 1) -| (sink + local), ld);
}

/// q's first heads over key rows from `sink` (head 0): fp32 fma chains, ReLU, heads in order, times scale.
pub fn scores(q: []const u16, heads: usize, k: []const u16, ks: usize, sink: usize, scale: f32, rule: Rule, out: []f32) void {
    var qr: [16 * dim]u16 = undefined;
    const qh = qr[0 .. heads * dim];
    @memcpy(qh, q[0 .. heads * dim]);
    if (rule != .q_unrounded) fp4.roundBf16(qh); // the routing query as NVFP4; attention keeps the original
    for (out, 0..) |*o, j| {
        const kr = k[(sink + j) * ks ..][0..dim];
        var acc: f32 = 0;
        for (0..heads) |i| {
            const h = if (rule == .heads_reversed) heads - 1 - i else i;
            var dot: f32 = 0;
            for (0..dim) |e| dot = @mulAdd(f32, bf(qh[h * dim + e]), bf(kr[e]), dot);
            if (dot < 0) dot = 0;
            acc = if (i == 0) dot else acc + dot;
        }
        o.* = acc * scale;
    }
}

/// A score's order key: -0 as +0, every NaN one key above +inf (topk_rows.cuh order_key).
pub fn key(s: f32, rule: Rule) u32 {
    const x: f32 = if (rule == .bf16_keys) bf(toBf16(s)) else s;
    if (std.math.isNan(x)) return 0xffff_ffff;
    const b: u32 = @bitCast(if (x == 0) @as(f32, 0) else x);
    return if (b >> 31 != 0) ~b else b | 0x8000_0000;
}

fn toBf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @intCast(b >> 16 | 0x40);
    return @intCast((b +% 0x7fff +% ((b >> 16) & 1)) >> 16);
}

/// The min(k, s.len) best of `s` (ties to the lower index), ascending into out[0..k], -1 after; returns the count.
pub fn topk(a: std.mem.Allocator, s: []const f32, k: usize, rule: Rule, out: []i32) !usize {
    const idx = try a.alloc(u32, s.len);
    defer a.free(idx);
    for (idx, 0..) |*x, i| x.* = @intCast(i);
    const Ctx = struct {
        s: []const f32,
        rule: Rule,
        fn better(c: @This(), x: u32, y: u32) bool {
            const kx = key(c.s[x], c.rule);
            const ky = key(c.s[y], c.rule);
            if (kx != ky) return kx > ky;
            return if (c.rule == .higher_id) x > y else x < y;
        }
    };
    std.mem.sort(u32, idx, Ctx{ .s = s, .rule = rule }, Ctx.better);
    const take = @min(k, s.len);
    std.mem.sort(u32, idx[0..take], {}, std.sort.asc(u32));
    for (out[0..k], 0..) |*o, i| o.* = if (i < take) @intCast(idx[i]) else -1;
    return take;
}

/// Row at `pos`'s keys: every key up to sink + k + local, else the sinks, the picks + sink, the local keys (positions).
pub fn list(pos: usize, top: []const i32, picked: usize, k: usize, sink: usize, local: usize, out: []i32) usize {
    const dense = pos + 1 <= sink + k + local;
    const p = if (dense) 0 else @min(picked, k);
    const n = @min(if (dense) pos + 1 else sink + p + local, out.len);
    for (out[0..n], 0..) |*o, i| {
        const at = if (dense or i < sink) i else if (i < sink + p) sink + @as(usize, @intCast(top[i - sink])) else pos + 1 - local + (i - sink - p);
        o.* = @intCast(at);
    }
    return n;
}

/// `picks` is exactly the top `picks.len` of `s` (lower ID on ties, ascending); `want` is scratch of the same length.
pub fn ownPicks(a: std.mem.Allocator, s: []const f32, picks: []const i32, want: []i32) !bool {
    _ = try topk(a, s, picks.len, .exact, want[0..picks.len]);
    return std.mem.eql(i32, picks, want[0..picks.len]);
}

/// Row at `pos`'s exact key list from bf16 queries and keys: scores, the top `k` (lower ID on ties), then the list.
pub fn exactList(a: std.mem.Allocator, q: []const u16, heads: usize, keys: []const u16, ks: usize, pos: usize, sink: usize, local: usize, k: usize, scale: f32, out: []i32) !usize {
    const s = try a.alloc(f32, count(pos, sink, local, std.math.maxInt(usize)));
    defer a.free(s);
    scores(q, heads, keys, ks, sink, scale, .exact, s);
    const top = try a.alloc(i32, k);
    defer a.free(top);
    const picked = try topk(a, s, k, .exact, top);
    return list(pos, top, picked, k, sink, local, out);
}

/// A row's list policy: sink keys, the top k scored keys and local keys.
pub const Policy = struct { sink: usize, k: usize, local: usize };

/// The device's list for a row (`len` keys in `dev`), whether it is the exact rule's, and the exact list's length.
pub const Gate = struct { len: usize, exact: bool, want_len: usize };

/// Row `pos`'s exact gate: the device's list from its live policy and picks against the rule under the pinned `want`.
pub fn gate(a: std.mem.Allocator, q: []const u16, heads: usize, keys: []const u16, ks: usize, pos: usize, live: Policy, top: []const i32, picked: usize, want: Policy, scale: f32, dev: []i32) !Gate {
    const n = list(pos, top, picked, live.k, live.sink, live.local, dev);
    const exact = try a.alloc(i32, want.sink + want.k + want.local);
    defer a.free(exact);
    const len = try exactList(a, q, heads, keys, ks, pos, want.sink, want.local, want.k, scale, exact);
    return .{ .len = n, .exact = std.mem.eql(i32, dev[0..n], exact[0..len]), .want_len = len };
}

test "index rows: -0 and +0 one key, NaN above +inf, bf16 keys merge near scores; ties go to the lower index" {
    try std.testing.expectEqual(key(0.0, .exact), key(-0.0, .exact));
    try std.testing.expect(key(std.math.nan(f32), .exact) > key(std.math.inf(f32), .exact));
    try std.testing.expect(key(-1, .exact) < key(-0.5, .exact) and key(-0.5, .exact) < key(0, .exact));
    try std.testing.expect(key(1.0, .exact) != key(1.0 + 1e-6, .exact) and key(1.0, .bf16_keys) == key(1.0 + 1e-6, .bf16_keys));
    var out: [3]i32 = undefined;
    const s = [_]f32{ 1, 3, 2, 3, -0.0, 0 };
    try std.testing.expectEqual(@as(usize, 3), try topk(std.testing.allocator, &s, 3, .exact, &out));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3 }, &out);
    _ = try topk(std.testing.allocator, s[0..2], 3, .exact, &out); // fewer scores than picks: -1 after them
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, -1 }, &out);
    const z = [_]f32{ 0, -0.0, 0 };
    _ = try topk(std.testing.allocator, &z, 2, .higher_id, out[0..2]);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2 }, out[0..2]);
}

test "index rows: a list holds every key up to the capacity, then sinks, picks + sink and local keys" {
    var out: [8]i32 = undefined;
    try std.testing.expectEqual(@as(usize, 5), list(4, &.{}, 0, 2, 1, 2, &out)); // 5 keys <= 1 + 2 + 2
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4 }, out[0..5]);
    try std.testing.expectEqual(@as(usize, 5), list(9, &.{ 0, 4 }, 2, 2, 1, 2, &out));
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 5, 8, 9 }, out[0..5]);
    try std.testing.expectEqual(@as(usize, 6), count(9, 2, 2, 100));
}

test "index rows: scores one ulp apart are not a tie; the exact list keeps the higher, and a swapped pick differs" {
    var out: [1]i32 = undefined;
    _ = try topk(std.testing.allocator, &.{ 1.0, std.math.nextAfter(f32, 1.0, 2.0) }, 1, .exact, &out);
    try std.testing.expectEqual(@as(i32, 1), out[0]);
    // one query head, five key rows of dim 128 after one sink; key 3's dot exceeds key 2's by one unit in its last term
    var q: [dim]u16 = @splat(0);
    q[0] = 0x3f80; // 1.0
    var keys: [6 * dim]u16 = @splat(0);
    for ([_]u16{ 0x3f80, 0x3f80, 0x4000, 0x4001, 0x3f00, 0x3f00 }, 0..) |v, row| keys[row * dim] = v;
    var want: [8]i32 = undefined;
    const n = try exactList(std.testing.allocator, &q, 1, &keys, dim, 5, 1, 2, 1, 1.0, &want);
    try std.testing.expectEqualSlices(i32, &.{ 0, 3, 4, 5 }, want[0..n]);
    var swapped: [8]i32 = undefined;
    const m = list(5, &.{1}, 1, 1, 1, 2, &swapped); // the lower of the two near scores
    try std.testing.expect(!std.mem.eql(i32, want[0..n], swapped[0..m]));
}

/// A device that runs `live` correctly: its picks are the exact rule's under that policy (scores from live.sink).
fn liveRow(a: std.mem.Allocator, q: []const u16, keys: []const u16, pos: usize, live: Policy, top: []i32) !usize {
    const s = try a.alloc(f32, count(pos, live.sink, live.local, std.math.maxInt(usize)));
    defer a.free(s);
    scores(q, 1, keys, dim, live.sink, 1.0, .exact, s);
    return topk(a, s, live.k, .exact, top);
}

test "index rows: the gate refuses a list built right under a planted policy, the equal-capacity sink/local swap too" {
    const a = std.testing.allocator;
    // one query head and ten key rows; the pinned policy (2 sinks, top 2, 3 local keys) leaves 3 keys to score at row 9
    var q: [dim]u16 = @splat(0);
    q[0] = 0x3f80;
    var keys: [10 * dim]u16 = @splat(0);
    for ([_]u16{ 0x3f80, 0x3f80, 0x3f00, 0x4040, 0x3f80, 0x4000, 0x3e80, 0x3f00, 0x3f80, 0x3f80 }, 0..) |v, row| keys[row * dim] = v;
    const want: Policy = .{ .sink = 2, .k = 2, .local = 3 };
    const plants = [_]Policy{
        want, // no plant: the gate passes
        .{ .sink = 2, .k = 2, .local = 2 }, // local_short
        .{ .sink = 1, .k = 2, .local = 3 }, // sink_short
        .{ .sink = 3, .k = 2, .local = 2 }, // local_sink_swap's shape: other sink and local counts, the same 7-key span
    };
    for (plants, 0..) |live, i| {
        var top: [2]i32 = undefined;
        const picked = try liveRow(a, &q, &keys, 9, live, &top);
        var dev: [8]i32 = undefined;
        const g = try gate(a, &q, 1, &keys, dim, 9, live, &top, picked, want, 1.0, &dev);
        try std.testing.expectEqual(i == 0, g.exact);
    }
}

test "index rows: own picks are the exact top-k of their own scores; one corrupted pick fails on any fixture" {
    const s = [_]f32{ 0.5, 3, 2, std.math.nextAfter(f32, 2, 3), -1, 0 };
    var want: [3]i32 = undefined;
    try std.testing.expect(try ownPicks(std.testing.allocator, &s, &.{ 1, 2, 3 }, &want));
    try std.testing.expect(!try ownPicks(std.testing.allocator, &s, &.{ 0, 1, 3 }, &want)); // 0.5 for the near 2
    try std.testing.expect(!try ownPicks(std.testing.allocator, &s, &.{ 1, 3, 2 }, &want)); // unsorted lists differ too
}
