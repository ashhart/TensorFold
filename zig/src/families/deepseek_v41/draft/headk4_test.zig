//! HeadK4's contract: off builds nothing, the K4 layout, least-error calibration, and the bf16 head's arithmetic.
const std = @import("std");
const k4 = @import("headk4.zig");
const t = std.testing;
const gpa = t.allocator;
const bf16 = k4.bf16;

extern "c" fn exp(x: f64) f64;

fn toBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

fn gaussian(rnd: std.Random, out: []u16, sd: f32, outliers: usize) void {
    for (out) |*o| o.* = toBf16(rnd.floatNorm(f32) * sd);
    for (0..outliers) |_| out[rnd.uintLessThan(usize, out.len)] = toBf16(rnd.floatNorm(f32) * sd * 12.0);
}

/// K4-exact values: each group an odd 5-bit scale with one ±7 code, so the first ratio is lossless; sums round.
fn exactTable(rnd: std.Random, out: []u16, group: usize) void {
    for (0..out.len / group) |g| {
        const m: f32 = @floatFromInt(2 * rnd.uintLessThan(u32, 16) + 1);
        const s = std.math.ldexp(m, -@as(i32, @intCast(6 + rnd.uintLessThan(u32, 6))));
        for (out[g * group ..][0..group]) |*o| o.* = toBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -7, 7))) * s);
        out[g * group + rnd.uintLessThan(usize, group)] = toBf16(if (rnd.boolean()) 7.0 * s else -7.0 * s);
    }
}

test "HeadK4: off by default builds nothing and allocates nothing" {
    try t.expect(!(k4.Config{}).on);
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    const junk = [_]u16{ 0x7FC0, 1, 2 };
    try t.expectEqual(@as(?k4.Head, null), try k4.build(failing.allocator(), .{}, &junk, &junk, 7, 3, null, null));
    try t.expectEqual(@as(usize, 0), failing.allocations);
}

test "HeadK4: the nibble layout and scales of a worked table" {
    const vals = [_]f32{ 0.875, -0.875, 1.75, -0.25, 0.0, 0.0, -0.4375, 0.0625 };
    var src: [8]u16 = undefined;
    for (&src, vals) |*s, v| s.* = toBf16(v);
    const tab = try k4.quantize(gpa, .{ .on = true, .group = 2 }, &src, 2, 4, null);
    defer tab.deinit(gpa);
    try t.expectEqualSlices(u8, &.{ 0x97, 0xF7, 0x00, 0x19 }, tab.nib);
    try t.expectEqualSlices(f16, &.{ 0.125, 0.25, 0.0, 0.0625 }, tab.scale);
    for (0..2) |r| for (0..4) |c| try t.expectEqual(vals[r * 4 + c], tab.at(r, c));
    try t.expect(std.math.isPositiveInf(k4.sqnr(&src, tab)));
    try t.expectEqual(@as(i4, 3), k4.code(2.5, 1.0));
    try t.expectEqual(@as(i4, -3), k4.code(-2.5, 1.0));
    try t.expectEqual(@as(i4, 7), k4.code(100.0, 1.0));
    try t.expectEqual(@as(i4, -7), k4.code(-100.0, 1.0));
    try t.expectEqual(@as(i4, 0), k4.code(-3.0, 0.0));
}

/// The search spelled out: every ratio's f16 scale, its weighted error, the first least one.
fn bruteScale(steps: u32, xs: []const u16, w: ?[]const f64) f16 {
    var amax: f32 = 0.0;
    for (xs) |b| amax = @max(amax, @abs(bf16(b)));
    if (amax == 0.0) return 0.0;
    var best: f16 = 0.0;
    var best_err: f64 = std.math.inf(f64);
    var i: u32 = 0;
    while (i < steps) : (i += 1) {
        const s: f16 = @floatCast(amax * (@as(f32, @floatFromInt(20 - i)) / 20.0) / 7.0);
        var e: f64 = 0.0;
        for (xs, 0..) |b, j| {
            const x = bf16(b);
            var c = @round(x / @as(f32, s));
            c = @min(7.0, @max(-7.0, c));
            const d = @as(f64, x) - @as(f64, c * @as(f32, s));
            e += (if (w) |ws| ws[j] else 1.0) * d * d;
        }
        if (e < best_err) {
            best_err = e;
            best = s;
        }
    }
    return best;
}

test "HeadK4: each group's scale is the first least-error clip ratio, its codes rounded and clamped" {
    var prng = std.Random.DefaultPrng.init(0x4b34_0001);
    const rnd = prng.random();
    const rows = 24;
    const cols = 64;
    var src: [rows * cols]u16 = undefined;
    var w: [cols]f64 = undefined;
    var not_first: usize = 0;
    for (0..60) |case| {
        gaussian(rnd, &src, 0.05, case % 7);
        for (&w) |*x| x.* = rnd.float(f64) * 3.0;
        if (case % 4 == 0) @memset(w[0..32], 0.0); // every ratio ties at 0: the first, absmax / 7, must win
        const group: u32 = if (case % 3 == 0) 16 else 32;
        const steps: u32 = 1 + @as(u32, @intCast(case % k4.max_steps));
        const imp: ?[]const f64 = if (case % 2 == 0) &w else null;
        const tab = try k4.quantize(gpa, .{ .on = true, .group = group, .steps = steps }, &src, rows, cols, imp);
        defer tab.deinit(gpa);
        for (tab.scale, 0..) |s, g| {
            const lo = g * group;
            const want = bruteScale(steps, src[lo..][0..group], if (imp) |im| im[lo % cols ..][0..group] else null);
            try t.expectEqual(want, s);
            not_first += @intFromBool(s != bruteScale(1, src[lo..][0..group], null));
            for (lo..lo + group) |i| {
                const x = bf16(src[i]);
                const c: i4 = @intFromFloat(@min(7.0, @max(-7.0, @round(x / @as(f32, s)))));
                try t.expectEqual(c, tab.q(i / cols, i % cols));
            }
        }
    }
    try t.expect(not_first > 100);
}

fn weighted(src: []const u16, tab: k4.Table, w: []const f64) f64 {
    var acc: f64 = 0.0;
    for (0..tab.rows) |r| for (0..tab.cols) |c| {
        const d = @as(f64, bf16(src[r * tab.cols + c])) - @as(f64, tab.at(r, c));
        acc += w[c] * d * d;
    };
    return acc;
}

test "HeadK4: calibration beats the plain absmax scale, and weighting never raises the weighted error" {
    var prng = std.Random.DefaultPrng.init(0x4b34_0002);
    const rnd = prng.random();
    const rows = 512;
    const rank = 256;
    const src = try gpa.alloc(u16, rows * rank);
    defer gpa.free(src);
    gaussian(rnd, src, 0.05, 40);
    const on: k4.Config = .{ .on = true };
    const cal = try k4.quantize(gpa, on, src, rows, rank, null);
    defer cal.deinit(gpa);
    const plain = try k4.quantize(gpa, .{ .on = true, .steps = 1 }, src, rows, rank, null);
    defer plain.deinit(gpa);
    try t.expect(k4.sqnr(src, cal) > k4.sqnr(src, plain) + 0.25);
    try t.expect(k4.sqnr(src, cal) > 19.5);
    var w: [rank]f64 = undefined;
    for (&w, 0..) |*x, c| x.* = if (c % 5 == 0) 40.0 * rnd.float(f64) else rnd.float(f64);
    const imp = try k4.quantize(gpa, on, src, rows, rank, &w);
    defer imp.deinit(gpa);
    try t.expect(weighted(src, imp, &w) < weighted(src, cal, &w));
    for (0..cal.scale.len) |g| {
        const lo = g * on.group;
        const ws = w[lo % rank ..][0..on.group];
        try t.expect(k4.groupError(src[lo..][0..on.group], ws, imp.scale[g]) <= k4.groupError(src[lo..][0..on.group], ws, cal.scale[g]));
    }
    const again = try k4.quantize(gpa, on, src, rows, rank, &w);
    defer again.deinit(gpa);
    try t.expectEqualSlices(u8, imp.nib, again.nib);
    try t.expectEqualSlices(f16, imp.scale, again.scale);
}

test "HeadK4: build weighs each table by the other's calibration energy" {
    var prng = std.Random.DefaultPrng.init(0x4b34_0003);
    const rnd = prng.random();
    const vocab = 40;
    const rank = 32;
    var w1: [vocab * rank]u16 = undefined;
    var w2: [vocab * rank]u16 = undefined;
    gaussian(rnd, &w1, 0.3, 3);
    gaussian(rnd, &w2, 0.1, 3);
    var counts: [vocab]u32 = undefined;
    for (&counts) |*c| c.* = rnd.uintLessThan(u32, 50);
    const e = try k4.columnEnergy(gpa, &w1, vocab, rank, &counts);
    defer gpa.free(e);
    for (e, 0..) |x, c| {
        var want: f64 = 0.0;
        for (0..vocab) |r| want += @as(f64, @floatFromInt(counts[r])) * @as(f64, bf16(w1[r * rank + c])) * @as(f64, bf16(w1[r * rank + c]));
        try t.expectEqual(want, x);
    }
    const on: k4.Config = .{ .on = true, .group = 16 };
    for ([_]?[]const u32{ null, &counts }) |cnt| {
        const h = (try k4.build(gpa, on, &w1, &w2, vocab, rank, null, cnt)).?;
        defer h.deinit(gpa);
        const e1 = if (cnt != null) try k4.columnEnergy(gpa, &w2, vocab, rank, cnt) else null;
        defer if (e1) |x| gpa.free(x);
        const e2 = if (cnt != null) try k4.columnEnergy(gpa, &w1, vocab, rank, cnt) else null;
        defer if (e2) |x| gpa.free(x);
        const t1 = try k4.quantize(gpa, on, &w1, vocab, rank, e1);
        defer t1.deinit(gpa);
        const t2 = try k4.quantize(gpa, on, &w2, vocab, rank, e2);
        defer t2.deinit(gpa);
        try t.expectEqualSlices(u8, t1.nib, h.w1.nib);
        try t.expectEqualSlices(f16, t1.scale, h.w1.scale);
        try t.expectEqualSlices(u8, t2.nib, h.w2.nib);
        try t.expectEqualSlices(f16, t2.scale, h.w2.scale);
    }
}

/// dspark's bf16 head one sum at a time: bf16 products, an f32 sum in rank order.
fn refBias(w1: []const u16, w2: []const u16, rank: usize, prev: usize, id: usize) f32 {
    var acc: f32 = 0.0;
    for (w1[prev * rank ..][0..rank], w2[id * rank ..][0..rank]) |x, y| acc += bf16(x) * bf16(y);
    return acc;
}

fn refConfidence(w1: []const u16, cw: []const f32, rank: usize, hid_part: f32, d: usize, prev: usize) f32 {
    var acc = hid_part;
    for (w1[prev * rank ..][0..rank], cw[d..][0..rank]) |x, w| acc += bf16(x) * w;
    return @floatCast(1.0 / (1.0 + exp(-@as(f64, acc))));
}

const Greedy = struct {
    pub fn pick(_: Greedy, _: std.mem.Allocator, ids: []const i32, z: []const f32, _: usize) !?u32 {
        var best: ?usize = null;
        for (ids, z, 0..) |id, v, i| if (id >= 0) {
            if (best == null or v > z[best.?] or (v == z[best.?] and id < ids[best.?])) best = i;
        };
        return if (best) |b| @intCast(ids[b]) else null;
    }
};

test "HeadK4: on K4-exact tables the bias, scores, confidences and chain are the bf16 head's bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x4b34_0004);
    const rnd = prng.random();
    const vocab = 96;
    const rank = 64;
    const d = 12;
    var w1: [vocab * rank]u16 = undefined;
    var w2: [vocab * rank]u16 = undefined;
    exactTable(rnd, &w1, 32);
    exactTable(rnd, &w2, 32);
    var cw: [d + rank]f32 = undefined;
    for (&cw) |*c| c.* = rnd.floatNorm(f32) * 0.2;
    const h = (try k4.build(gpa, .{ .on = true }, &w1, &w2, vocab, rank, &cw, null)).?;
    defer h.deinit(gpa);
    try t.expect(std.math.isPositiveInf(k4.sqnr(&w1, h.w1)) and std.math.isPositiveInf(k4.sqnr(&w2, h.w2)));
    for (0..vocab) |prev| {
        for (0..vocab) |id| try t.expectEqual(refBias(&w1, &w2, rank, prev, id), h.bias(@intCast(prev), @intCast(id)));
        const hp = rnd.floatNorm(f32);
        try t.expectEqual(refConfidence(&w1, &cw, rank, hp, d, prev), h.confidenceAfter(hp, d, @intCast(prev)));
    }
    const c = 9;
    const n = 5;
    var ids: [n * c]i32 = undefined;
    var base: [n * c]f32 = undefined;
    for (&ids, &base) |*id, *b| {
        id.* = if (rnd.uintLessThan(u8, 6) == 0) -1 else @intCast(rnd.uintLessThan(u32, vocab));
        b.* = rnd.floatNorm(f32);
    }
    @memset(ids[2 * c ..][0..c], -1);
    var z: [c]f32 = undefined;
    h.markovZ(ids[0..c], base[0..c], 3, &z);
    for (ids[0..c], base[0..c], z) |id, b, got| {
        const want = if (id < 0) -std.math.inf(f32) else b + refBias(&w1, &w2, rank, 3, @intCast(id));
        try t.expectEqual(want, got);
    }
    var hp: [n]f32 = undefined;
    for (&hp) |*x| x.* = rnd.floatNorm(f32);
    var drafts: [n]u32 = undefined;
    var conf: [n]f32 = undefined;
    try k4.chain(gpa, h, &ids, &base, c, 5, &hp, d, &drafts, &conf, Greedy{});
    var prev: u32 = 5;
    for (0..n) |i| {
        var zr: [c]f32 = undefined;
        for (ids[i * c ..][0..c], base[i * c ..][0..c], &zr) |id, b, *o|
            o.* = if (id < 0) -std.math.inf(f32) else b + refBias(&w1, &w2, rank, prev, @intCast(id));
        const tok = (try Greedy.pick(.{}, gpa, ids[i * c ..][0..c], &zr, i)) orelse prev;
        try t.expectEqual(refConfidence(&w1, &cw, rank, hp[i], d, prev), conf[i]);
        try t.expectEqual(tok, drafts[i]);
        prev = tok;
    }
    try k4.chain(gpa, h, &ids, &base, c, 5, null, d, &drafts, &conf, Greedy{});
    for (conf) |q| try t.expectEqual(@as(f32, 0.5), q);
}

test "HeadK4: the served Markov head's bytes, a quarter and a bit of bf16" {
    const vocab = 129280;
    const rank = 256;
    try t.expectEqual(@as(usize, 18_616_320), k4.bytesOf(vocab, rank, 32));
    const bf16_bytes = 2 * vocab * rank * @sizeOf(u16);
    try t.expectEqual(@as(usize, 132_382_720), bf16_bytes);
    try t.expectEqual(@as(usize, 2 * 18_616_320), 2 * k4.bytesOf(vocab, rank, 32));
    var src: [4 * 64]u16 = @splat(toBf16(0.5));
    const tab = try k4.quantize(gpa, .{ .on = true }, &src, 4, 64, null);
    defer tab.deinit(gpa);
    try t.expectEqual(k4.bytesOf(4, 64, 32), tab.bytes());
}

test "HeadK4: refusals, and tiny groups code to zero" {
    const on: k4.Config = .{ .on = true, .group = 4 };
    var src: [2 * 8]u16 = @splat(toBf16(0.25));
    for ([_]k4.Config{ .{ .on = true, .group = 3 }, .{ .on = true, .group = 0 }, .{ .on = true, .group = 16 }, .{ .on = true, .group = 6 }, .{ .on = true, .group = 4, .steps = 0 }, .{ .on = true, .group = 4, .steps = 21 } }) |cfg|
        try t.expectError(error.HeadK4Shape, k4.quantize(gpa, cfg, &src, 2, 8, null));
    try t.expectError(error.HeadK4Shape, k4.quantize(gpa, on, src[0..15], 2, 8, null));
    try t.expectError(error.HeadK4Shape, k4.quantize(gpa, on, &src, 0, 8, null));
    const short: [7]f64 = @splat(1.0);
    try t.expectError(error.HeadK4Shape, k4.quantize(gpa, on, &src, 2, 8, &short));
    for ([_]f64{ -1.0, std.math.nan(f64), std.math.inf(f64) }) |bad| {
        var w: [8]f64 = @splat(1.0);
        w[5] = bad;
        try t.expectError(error.HeadK4Value, k4.quantize(gpa, on, &src, 2, 8, &w));
    }
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), 1.0e30 }) |bad| {
        var s2 = src;
        s2[9] = toBf16(bad);
        try t.expectError(error.HeadK4Value, k4.quantize(gpa, on, &s2, 2, 8, null));
    }
    var tiny = src;
    for (tiny[4..8]) |*x| x.* = toBf16(1.0e-30);
    const tab = try k4.quantize(gpa, on, &tiny, 2, 8, null);
    defer tab.deinit(gpa);
    try t.expectEqual(@as(f16, 0.0), tab.scale[1]);
    for (4..8) |c| try t.expectEqual(@as(f32, 0.0), tab.at(0, c));
    const counts = [_]u32{ 1, 2, 3 };
    try t.expectError(error.HeadK4Shape, k4.columnEnergy(gpa, &src, 2, 8, &counts));
    try t.expectError(error.HeadK4Shape, k4.build(gpa, .{ .on = true, .group = 4 }, &src, src[0..8], 2, 8, null, null));
}

test "HeadK4: SIMD markovZ matches scalar bias bit for bit across groups, tails, dead lanes and fallback" {
    var prng = std.Random.DefaultPrng.init(0x4b34_0005);
    const rnd = prng.random();
    const vocab = 48;
    for ([_]struct { group: u32, rank: u32 }{
        .{ .group = 2, .rank = 64 },
        .{ .group = 4, .rank = 64 },
        .{ .group = 16, .rank = 64 },
        .{ .group = 32, .rank = 256 },
    }) |shape| {
        const w1 = try gpa.alloc(u16, vocab * shape.rank);
        defer gpa.free(w1);
        const w2 = try gpa.alloc(u16, vocab * shape.rank);
        defer gpa.free(w2);
        gaussian(rnd, w1, 0.25, 16);
        gaussian(rnd, w2, 0.25, 16);
        const h = (try k4.build(gpa, .{ .on = true, .group = shape.group }, w1, w2, vocab, shape.rank, null, null)).?;
        defer h.deinit(gpa);
        for ([_]usize{ 0, 1, 7, 8, 9, 17, 64 }) |n_ids| {
            const ids = try gpa.alloc(i32, n_ids);
            defer gpa.free(ids);
            const base = try gpa.alloc(f32, n_ids);
            defer gpa.free(base);
            const z = try gpa.alloc(f32, n_ids);
            defer gpa.free(z);
            for (ids, base, 0..) |*id, *b, i| {
                id.* = if (i % 5 == 0) -1 else @intCast(rnd.uintLessThan(u32, vocab));
                b.* = if (i == 1) -0.0 else rnd.floatNorm(f32) * 3.0;
            }
            const prev = rnd.uintLessThan(u32, vocab);
            h.markovZ(ids, base, prev, z);
            for (ids, base, z) |id, b, got| {
                const want: f32 = if (id < 0) -std.math.inf(f32) else b + h.bias(prev, @intCast(id));
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }
    const w1 = try gpa.alloc(u16, vocab * 32);
    defer gpa.free(w1);
    const w2 = try gpa.alloc(u16, vocab * 32);
    defer gpa.free(w2);
    gaussian(rnd, w1, 0.2, 4);
    gaussian(rnd, w2, 0.2, 4);
    const t1 = try k4.quantize(gpa, .{ .on = true, .group = 16 }, w1, vocab, 32, null);
    defer t1.deinit(gpa);
    const t2 = try k4.quantize(gpa, .{ .on = true, .group = 32 }, w2, vocab, 32, null);
    defer t2.deinit(gpa);
    const mixed_head: k4.Head = .{ .w1 = t1, .w2 = t2, .rank = 32, .conf = null };
    const ids = [_]i32{ 0, -1, 7, 15, 23, 31, 40, 47, 5 };
    const base = [_]f32{ 1.0, 2.0, -0.5, 0.25, -3.0, 4.5, 0.0, -0.0, 1.25 };
    var z: [ids.len]f32 = undefined;
    mixed_head.markovZ(&ids, &base, 9, &z);
    for (ids, base, z) |id, b, got| {
        const want: f32 = if (id < 0) -std.math.inf(f32) else b + mixed_head.bias(9, @intCast(id));
        try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }
}
