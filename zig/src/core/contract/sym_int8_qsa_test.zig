//! sym-int8 QSA: known codes, envelopes against f128 truth, certified selections never dropping above threshold.
const std = @import("std");
const q = @import("sym_int8_qsa.zig");
const t = std.testing;
const dims = [_]usize{ 1, 7, 32, 64, 128, 256 };
const mags = [_]f32{ 1, 40, 1e-3, 1e4 };
const blocks = [_]usize{ 4, 16, 32 };
const thresholds = [_]f64{ 0, 1e-12, 1e-6, 1e-3, 0.05, 1 };

test "sym-int8: scales and codes are the documented rule, ties to even and never -128" {
    try t.expectEqual(@as(f32, 1), try q.scaleOf(&.{ 3, -127, 0.5 }));
    try t.expectEqual(@as(f32, 2), try q.scaleOf(&.{ 254, -1 }));
    try t.expectEqual(@as(f32, 0), try q.scaleOf(&.{ 0, -0.0 }));
    const cases = [_]struct { k: f32, c: i8 }{
        .{ .k = 2.5, .c = 2 },     .{ .k = 3.5, .c = 4 },     .{ .k = -2.5, .c = -2 },   .{ .k = -3.5, .c = -4 },
        .{ .k = 0.5, .c = 0 },     .{ .k = -0.5, .c = 0 },    .{ .k = 0.49, .c = 0 },    .{ .k = 0.51, .c = 1 },
        .{ .k = 126.5, .c = 126 }, .{ .k = 127, .c = 127 },   .{ .k = -127, .c = -127 }, .{ .k = -0.0, .c = 0 },
        .{ .k = 1e-30, .c = 0 },   .{ .k = 125.5, .c = 126 },
    };
    for (cases) |x| try t.expectEqual(x.c, q.code(x.k, 1));
    try t.expectEqual(@as(i8, 127), q.code(200, 1));
    try t.expectEqual(@as(i8, -127), q.code(-200, 1));
    try t.expectEqual(@as(i8, 0), q.code(5, 0));
    try t.expectEqual(@as(i8, 2), q.code(5, 2));
    try t.expectEqual(@as(i8, 4), q.code(7, 2));
    try t.expectEqual(@as(i8, 2), q.code(5, 2.5));
    try t.expectError(error.NonFiniteKey, q.scaleOf(&.{ 1, std.math.nan(f32) }));
    try t.expectError(error.NonFiniteKey, q.scaleOf(&.{std.math.inf(f32)}));
    const l: q.Layout = .{ .keys = 3, .dim = 2, .block = 2 };
    var qz = try q.quantize(t.allocator, l, &.{ 127, -63.5, 1, 0, 0, -0.0 });
    defer qz.deinit(t.allocator);
    try t.expectEqualSlices(i8, &.{ 127, -64, 1, 0, 0, 0 }, qz.codes);
    try t.expectEqualSlices(f32, &.{ 1, 0 }, qz.scales);
    try t.expectEqualSlices(f64, &.{ 0.5, 0 }, qz.bounds);
    try t.expectError(error.EmptyLayout, q.quantize(t.allocator, .{ .keys = 0, .dim = 2, .block = 2 }, &.{}));
    try t.expectError(error.LayoutMismatch, q.quantize(t.allocator, l, &.{ 1, 2 }));
    try t.expectError(error.NonFiniteKey, q.quantize(t.allocator, l, &.{ 1, 2, 3, 4, 5, std.math.nan(f32) }));
}

fn fill(r: std.Random, out: []f32, magnitude: f32) void {
    for (out) |*x| x.* = (r.float(f32) * 2 - 1) * magnitude;
}

test "sym-int8: every key's dequantization error stays inside its block's bound, subnormal scales included" {
    var prng = std.Random.DefaultPrng.init(0x51a7_1e8);
    const r = prng.random();
    const ranges = [_]f32{ 1e30, 3.0e3, 1, 1e-3, 1e-36, 1e-40, 1e-44, 1.5e-43, 0 };
    var keys: [64]f32 = undefined;
    for (0..400) |i| {
        fill(r, &keys, ranges[i % ranges.len]);
        if (i % 3 == 0) keys[r.uintLessThan(usize, keys.len)] = -ranges[i % ranges.len];
        const s = try q.scaleOf(&keys);
        var absmax: f32 = 0;
        for (keys) |k| absmax = @max(absmax, @abs(k));
        const bound: f128 = q.errorBound(s, absmax);
        for (keys) |k| {
            const c = q.code(k, s);
            try t.expect(c >= -127 and c <= 127);
            const err = @abs(@as(f128, k) - @as(f128, s) * @as(f128, @floatFromInt(c)));
            try t.expect(err <= bound);
        }
        if (s >= std.math.floatMin(f32)) try t.expectEqual(@as(f64, s) / 2, q.errorBound(s, absmax));
    }
}

fn truthLogits(l: q.Layout, keys: []const f32, query: []const f32, softmax_scale: f32, out: []f128) void {
    for (out, 0..) |*z, j| {
        var acc: f128 = 0;
        for (query, keys[j * l.dim ..][0..l.dim]) |x, k| acc += @as(f128, x) * @as(f128, k);
        z.* = acc * @as(f128, softmax_scale);
    }
}

/// Reference softmax mass of unselected keys: f128 logits shifted by their max, then f64 exp and sums (not exact).
fn truthDropped(l: q.Layout, z: []const f128, mask: []const bool) f64 {
    var m: f128 = -std.math.inf(f128);
    for (z) |x| m = @max(m, x);
    var kept: f64 = 0;
    var dropped: f64 = 0;
    for (z, 0..) |x, j| {
        const e = @exp(@as(f64, @floatCast(x - m)));
        if (mask[j / l.block]) kept += e else dropped += e;
    }
    return dropped / (dropped + kept);
}

const Rig = struct {
    l: q.Layout,
    keys: []f32,
    query: []f32,
    z: []f128,
    iv: []q.Interval,
    upper: []f64,
    mask: []bool,
    qz: q.Quantized,

    fn init(a: std.mem.Allocator, l: q.Layout) !Rig {
        return .{ .l = l, .keys = try a.alloc(f32, l.keys * l.dim), .query = try a.alloc(f32, l.dim), .z = try a.alloc(f128, l.keys), .iv = try a.alloc(q.Interval, l.keys), .upper = try a.alloc(f64, l.blocks()), .mask = try a.alloc(bool, l.blocks()), .qz = undefined };
    }
    fn deinit(g: *Rig, a: std.mem.Allocator) void {
        inline for (.{ "keys", "query", "z", "iv", "upper", "mask" }) |f| a.free(@field(g, f));
    }
    fn run(g: *Rig, a: std.mem.Allocator, softmax_scale: f32) !void {
        g.qz = try q.quantize(a, g.l, g.keys);
        defer g.qz.deinit(a);
        try q.logitBounds(&g.qz, g.query, softmax_scale, g.iv);
        try q.blockUpper(g.l, g.iv, g.upper);
        truthLogits(g.l, g.keys, g.query, softmax_scale, g.z);
    }
};

test "sym-int8: each key's f128 logit lies inside its interval, and the interval is no wider than the envelope" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x0bad_cafe);
    const r = prng.random();
    for (0..120) |i| {
        const dim = dims[i % dims.len];
        const l: q.Layout = .{ .keys = 1 + r.uintLessThan(usize, 90), .dim = dim, .block = 1 + r.uintLessThan(usize, 33) };
        var g = try Rig.init(a, l);
        defer g.deinit(a);
        fill(r, g.keys, mags[i % mags.len]);
        fill(r, g.query, 3);
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(dim)));
        try g.run(a, scale);
        var norm1: f64 = 0;
        for (g.query) |x| norm1 += @abs(@as(f64, x));
        var qz = try q.quantize(a, l, g.keys);
        defer qz.deinit(a);
        for (g.z, g.iv, 0..) |z, iv, j| {
            try t.expect(@as(f128, iv.lo) <= z and z <= @as(f128, iv.hi));
            const envelope = 2 * scale * norm1 * qz.bounds[j / l.block];
            try t.expect(iv.hi - iv.lo <= envelope * (1 + 1e-9) + 1e-9 * (@abs(iv.hi) + @abs(iv.lo)) + 1e-300);
        }
    }
}

test "sym-int8: a block whose small channels all quantize to zero still bounds its hidden score" {
    const a = t.allocator;
    const l: q.Layout = .{ .keys = 8, .dim = 16, .block = 4 };
    var g = try Rig.init(a, l);
    defer g.deinit(a);
    @memset(g.keys, 0.01);
    for (0..4) |j| g.keys[j * 16] = 100; // block 0: one loud channel, the rest round to 0
    for (4..8) |j| g.keys[j * 16 ..][0..16].* = @splat(-0.2);
    g.query[0] = 0;
    for (g.query[1..]) |*x| x.* = 50;
    try g.run(a, 1);
    var qz = try q.quantize(a, l, g.keys);
    defer qz.deinit(a);
    for (qz.codes[0..64], 0..) |c, i| try t.expectEqual(@as(i8, if (i % 16 == 0) 127 else 0), c);
    for (g.z, g.iv) |z, iv| try t.expect(@as(f128, iv.lo) <= z and z <= @as(f128, iv.hi));
    try t.expect(g.upper[0] >= 7.5);
    g.mask[0] = false;
    g.mask[1] = true;
    const bound = (try q.droppedBound(l, g.iv, g.mask)).?;
    try t.expect(truthDropped(l, g.z, g.mask) <= bound);
    try t.expectEqual(q.Decision{ .full = .bound_above_threshold }, try q.certify(l, g.iv, g.mask, 0.5));
}

test "sym-int8: certified selections never drop more mass than their bound or the threshold" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x5e1ec7);
    const r = prng.random();
    var sparse: usize = 0;
    var full: usize = 0;
    for (0..300) |i| {
        const l: q.Layout = .{ .keys = 16 + r.uintLessThan(usize, 240), .dim = dims[2 + i % 3], .block = blocks[i % 3] };
        var g = try Rig.init(a, l);
        defer g.deinit(a);
        fill(r, g.keys, 0.5);
        fill(r, g.query, 1);
        // A few hot blocks aligned with the query make sparse attention plausible.
        for (0..1 + i % 3) |_| {
            const b = r.uintLessThan(usize, l.blocks());
            for (b * l.block..b * l.block + l.rowsOf(b)) |j| for (g.keys[j * l.dim ..][0..l.dim], g.query) |*k, x| {
                k.* += x * @as(f32, @floatFromInt(1 + i % 7));
            };
        }
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(l.dim)));
        try g.run(a, scale);
        const budget = 1 + r.uintLessThan(usize, l.blocks());
        q.select(g.upper, budget, g.mask);
        const threshold = thresholds[i % thresholds.len];
        const d = try q.certify(l, g.iv, g.mask, threshold);
        const bound = try q.droppedBound(l, g.iv, g.mask);
        const truth = truthDropped(l, g.z, g.mask);
        if (bound) |b| if (std.math.isFinite(b)) try t.expect(truth <= b * (1 + 1e-12));
        switch (d) {
            .sparse => |s| {
                sparse += 1;
                try t.expect(s.dropped <= threshold);
                try t.expect(truth <= s.dropped * (1 + 1e-12));
                try t.expectEqual(bound.?, s.dropped);
            },
            .full => |why| {
                full += 1;
                try t.expect(d.exact());
                if (budget < l.blocks()) try t.expectEqual(q.Fallback.bound_above_threshold, why) else try t.expectEqual(q.Fallback.all_blocks_selected, why);
            },
        }
    }
    try t.expect(sparse >= 60);
    try t.expect(full >= 60);
}

test "sym-int8: falls back to exact attention for every selection it cannot certify" {
    const a = t.allocator;
    const l: q.Layout = .{ .keys = 10, .dim = 4, .block = 4 };
    var g = try Rig.init(a, l);
    defer g.deinit(a);
    for (g.keys, 0..) |*k, i| k.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    @memcpy(g.query, &[_]f32{ 1, -1, 0.5, 2 });
    try g.run(a, 0.5);
    @memset(g.mask, true);
    try t.expectEqual(q.Decision{ .full = .all_blocks_selected }, try q.certify(l, g.iv, g.mask, 1));
    @memset(g.mask, false);
    try t.expectEqual(q.Decision{ .full = .nothing_selected }, try q.certify(l, g.iv, g.mask, 1));
    g.mask[0] = true;
    try t.expectEqual(q.Decision{ .full = .bound_above_threshold }, try q.certify(l, g.iv, g.mask, 0));
    const bound = (try q.droppedBound(l, g.iv, g.mask)).?;
    try t.expect(bound > 0 and bound < 1);
    try t.expectEqual(q.Decision{ .sparse = .{ .dropped = bound } }, try q.certify(l, g.iv, g.mask, bound));
    try t.expectEqual(q.Decision{ .full = .bound_above_threshold }, try q.certify(l, g.iv, g.mask, std.math.nan(f64)));
    // A dropped block of overwhelming logits overflows N: never certified.
    var wide = g.iv;
    wide[9].hi = std.math.floatMax(f64);
    try t.expectEqual(q.Decision{ .full = .bound_not_finite }, try q.certify(l, wide, g.mask, 1));
    var qz = try q.quantize(a, l, g.keys);
    defer qz.deinit(a);
    try t.expectError(error.NonFiniteQuery, q.logitBounds(&qz, &.{ 1, std.math.nan(f32), 0, 0 }, 1, g.iv));
    try t.expectError(error.BadSoftmaxScale, q.logitBounds(&qz, g.query, 0, g.iv));
}

test "sym-int8: a far-dominant block certifies a vanishing bound, and the output bound follows it" {
    const a = t.allocator;
    const l: q.Layout = .{ .keys = 64, .dim = 64, .block = 16 };
    var g = try Rig.init(a, l);
    defer g.deinit(a);
    var prng = std.Random.DefaultPrng.init(42);
    fill(prng.random(), g.keys, 0.05);
    for (g.query, 0..) |*x, i| x.* = if (i % 2 == 0) 1 else -1;
    for (32..48) |j| for (g.keys[j * 64 ..][0..64], g.query) |*k, x| {
        k.* = x * 4;
    };
    try g.run(a, 0.125);
    q.select(g.upper, 1, g.mask);
    try t.expectEqualSlices(bool, &.{ false, false, true, false }, g.mask);
    const d = try q.certify(l, g.iv, g.mask, 1e-9);
    try t.expect(d == .sparse);
    try t.expect(d.sparse.dropped < 1e-12);
    try t.expect(truthDropped(l, g.z, g.mask) <= d.sparse.dropped);
    try t.expect(q.outputBound(d.sparse.dropped, 8) >= 16 * d.sparse.dropped);
}

test "sym-int8: the reference pick takes the largest upper bounds, ties to the lower block" {
    var mask: [5]bool = undefined;
    q.select(&.{ 1, 3, 3, -1, 2 }, 2, &mask);
    try t.expectEqualSlices(bool, &.{ false, true, true, false, false }, &mask);
    q.select(&.{ 1, 3, 3, -1, 2 }, 1, &mask);
    try t.expectEqualSlices(bool, &.{ false, true, false, false, false }, &mask);
    q.select(&.{ 0, 0, 0, 0, 0 }, 9, &mask);
    try t.expectEqualSlices(bool, &.{ true, true, true, true, true }, &mask);
    q.select(&.{ 0, 0, 0, 0, 0 }, 0, &mask);
    try t.expectEqualSlices(bool, &.{ false, false, false, false, false }, &mask);
    const l: q.Layout = .{ .keys = 10, .dim = 3, .block = 4 };
    try t.expectEqual(@as(usize, 3), l.blocks());
    try t.expectEqual(@as(usize, 2), l.rowsOf(2));
}

test "sym-int8: a maximal block holds two keys without overflow" {
    const max = std.math.maxInt(usize);
    const l: q.Layout = .{ .keys = 2, .dim = 1, .block = max };
    try t.expectEqual(@as(usize, 1), l.blocks());
    try t.expectEqual(@as(usize, 2), l.rowsOf(0));
    var qz = try q.quantize(t.allocator, l, &.{ 1, -1 });
    defer qz.deinit(t.allocator);
    try t.expectEqual(@as(usize, 1), qz.scales.len);
    try t.expectEqual(@as(usize, 1), qz.bounds.len);
    try t.expectEqualSlices(i8, &.{ 127, -127 }, qz.codes);
    try t.expectEqual(try q.scaleOf(&.{ 1, -1 }), qz.scales[0]);
    const edges = [_]struct { keys: usize, block: usize, n: usize }{
        .{ .keys = max, .block = max, .n = 1 }, .{ .keys = max, .block = max - 1, .n = 2 },
        .{ .keys = max, .block = 1, .n = max }, .{ .keys = max - 1, .block = max, .n = 1 },
        .{ .keys = 8, .block = 8, .n = 1 },     .{ .keys = 9, .block = 8, .n = 2 },
        .{ .keys = 1, .block = 1, .n = 1 },     .{ .keys = 7, .block = 8, .n = 1 },
    };
    for (edges) |e| try t.expectEqual(e.n, (q.Layout{ .keys = e.keys, .dim = 1, .block = e.block }).blocks());
}
