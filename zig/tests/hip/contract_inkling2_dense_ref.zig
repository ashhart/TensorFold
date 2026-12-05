//! The HIP dense kernels' host model: HIP-DOT-Q4 (four fmaf chains a dot, joined in pairs), its cells and gate 4.
const std = @import("std");
const bf = @import("bf16_round");
const core = @import("core");
const K = @import("inkling2_dense_hip");

const threads = core.contract.reference_threads;
const Accum = core.contract.spec.Accum;
const Rows = core.contract.rows.Order;

/// The contract's geometries: Inkling 2 Mini's and tiny-inkling2-mini's, as hip_dense_test.zig reads each config.
pub const geometries = [2]K.Geometry{
    .{ .hidden = 2304, .local = .{ .q = 24, .kv = 8, .dim = 128 }, .global = .{ .q = 24, .kv = 8, .dim = 128 }, .d_rel = 16, .experts = 128 },
    .{ .hidden = 256, .local = .{ .q = 4, .kv = 2, .dim = 128 }, .global = .{ .q = 4, .kv = 2, .dim = 128 }, .d_rel = 16, .experts = 16 },
};

/// A dot's order: HIP-DOT-Q4, or a control's (W32 lanes, one chain, quarters, two other joins, rounded products).
pub const Order = enum { q4, w32, serial, quarters, seq_join, right_join, unfused };

/// The sum of w[e] * x[e] in `order`; HIP-DOT-Q4: e to chain (e / 32) % 4, @mulAdd from +0, (c0 + c1) + (c2 + c3).
pub fn dot(order: Order, x: []const f32, w: []const f32) f32 {
    std.debug.assert(x.len == w.len and x.len % K.depth_step == 0);
    switch (order) {
        .serial => {
            var s: f32 = 0;
            for (x, w) |a, b| s = @mulAdd(f32, b, a, s);
            return s;
        },
        .w32 => {
            // element e to lane (e / 8) % 32, each lane ascending, then the xor butterfly 1, 2, 4, 8, 16
            var v: [32]f32 = @splat(0);
            for (x, w, 0..) |a, b, e| v[(e / 8) % 32] = @mulAdd(f32, b, a, v[(e / 8) % 32]);
            for ([5]usize{ 1, 2, 4, 8, 16 }) |o| {
                var n: [32]f32 = undefined;
                for (&n, 0..) |*y, l| y.* = v[l] + v[l ^ o];
                v = n;
            }
            return v[0];
        },
        else => {},
    }
    var c: [K.chains]f32 = @splat(0);
    const quarter = x.len / K.chains;
    for (x, w, 0..) |a, b, e| {
        const j = if (order == .quarters) e / quarter else (e / K.group) % K.chains;
        c[j] = if (order == .unfused) c[j] + b * a else @mulAdd(f32, b, a, c[j]);
    }
    return switch (order) {
        .seq_join => ((c[0] + c[1]) + c[2]) + c[3],
        .right_join => c[0] + (c[1] + (c[2] + c[3])),
        else => (c[0] + c[1]) + (c[2] + c[3]),
    };
}

/// Two fp32 outputs agree: both NaN, or the same bits.
pub fn same32(x: f32, y: f32) bool {
    return (std.math.isNan(x) and std.math.isNan(y)) or @as(u32, @bitCast(x)) == @as(u32, @bitCast(y));
}

/// Two bf16 outputs agree: both NaN, or the same bits.
pub fn same16(x: u16, y: u16) bool {
    const nan = struct {
        fn of(h: u16) bool {
            return h & 0x7f80 == 0x7f80 and h & 0x7f != 0;
        }
    }.of;
    return (nan(x) and nan(y)) or x == y;
}

/// bf16 bits widened to f32.
pub fn widen(dst: []f32, src: []const u16) void {
    for (dst, src) |*d, s| d.* = bf.value(s);
}

/// w [n][k] widened and transposed to [k][n], the host model's layout.
pub fn transpose(dst: []f32, w: []const u16, n: usize, k: usize) void {
    for (0..n) |col| for (0..k) |e| {
        dst[e * n + col] = bf.value(w[col * k + e]);
    };
}

/// One segment as the host model reads it: x [rows][k] and w transposed [k][n], widened, and its outputs' type.
pub const Seg = struct { x: []const f32, wt: []const f32, n: usize, out: K.Out };

/// One call: its segments over `rows` rows of depth k.
pub const Call = struct { segs: []const Seg, rows: usize, k: usize };

/// Bytes a segment's outputs take, and where segment s's start in the call's output.
pub fn outBytes(s: Seg, rows: usize) usize {
    return rows * s.n * @as(usize, if (s.out == .f32) 4 else 2);
}

const V = 16;

/// One x row's sums against a segment's columns [lo, hi) under HIP-DOT-Q4, sixteen columns a vector where they fit.
fn rowQ4(x: []const f32, wt: []const f32, n: usize, lo: usize, hi: usize, out: []f32) void {
    const k = x.len;
    var col = lo;
    while (col + V <= hi) : (col += V) {
        var c: [K.chains]@Vector(V, f32) = @splat(@splat(0));
        for (0..k / K.depth_step) |i| for (0..K.group) |j| for (0..K.chains) |ch| {
            const e = (K.chains * i + ch) * K.group + j;
            const w: @Vector(V, f32) = wt[e * n + col ..][0..V].*;
            c[ch] = @mulAdd(@Vector(V, f32), w, @splat(x[e]), c[ch]);
        };
        out[col - lo ..][0..V].* = (c[0] + c[1]) + (c[2] + c[3]);
    }
    while (col < hi) : (col += 1) {
        var c: [K.chains]f32 = @splat(0);
        for (0..k / K.depth_step) |i| for (0..K.group) |j| for (0..K.chains) |ch| {
            const e = (K.chains * i + ch) * K.group + j;
            c[ch] = @mulAdd(f32, wt[e * n + col], x[e], c[ch]);
        };
        out[col - lo] = (c[0] + c[1]) + (c[2] + c[3]);
    }
}

const Job = struct {
    c: *const Call,
    lo: usize,
    hi: usize,
    out: []u8,

    pub fn run(j: *Job) void {
        var sums: [256]f32 = undefined;
        var at: usize = 0;
        for (j.c.segs) |s| {
            const size: usize = if (s.out == .f32) 4 else 2;
            for (j.lo..j.hi) |t| {
                const x = s.x[t * j.c.k ..][0..j.c.k];
                var col: usize = 0;
                while (col < s.n) : (col += sums.len) {
                    const hi = @min(s.n, col + sums.len);
                    rowQ4(x, s.wt, s.n, col, hi, sums[0 .. hi - col]);
                    for (sums[0 .. hi - col], col..) |v, i| {
                        const p = j.out[at + (t * s.n + i) * size ..];
                        if (s.out == .f32) std.mem.writeInt(u32, p[0..4], @bitCast(v), .little) else std.mem.writeInt(u16, p[0..2], bf.bits(v), .little);
                    }
                }
            }
            at += outBytes(s, j.c.rows);
        }
    }
};

/// Every segment's outputs under HIP-DOT-Q4, as the kernel lays them out: segment after segment, each [rows][n].
pub fn outputs(c: Call, out: []u8) !void {
    var total: usize = 0;
    for (c.segs) |s| {
        if (s.x.len != c.rows * c.k or s.wt.len != s.n * c.k) return error.BadShape;
        total += outBytes(s, c.rows);
    }
    if (c.k == 0 or c.k % K.depth_step != 0 or out.len != total) return error.BadShape;
    var jobs: [threads.maximum]Job = undefined;
    const n = threads.count(threads.maximum, c.rows);
    for (jobs[0..n], 0..) |*j, i| j.* = .{ .c = &c, .lo = c.rows * i / n, .hi = c.rows * (i + 1) / n, .out = out };
    threads.run(Job, jobs[0..n], .normal);
}

/// Gate 4: one output's sum with every product exact in float64 and the adds in `acc` and `order`.
pub fn simulate(acc: Accum, order: Rows, x: []const f32, wt: []const f32, n: usize, col: usize, terms: []f64) f64 {
    for (terms, x, 0..) |*t, a, e| t.* = @as(f64, a) * @as(f64, wt[e * n + col]);
    return core.contract.rows.sumIn(acc, order, terms);
}

/// The cells' x row, bf16 values and zero elsewhere (docs/kernel-contract.md names each cell's inputs).
pub fn cellRow(x: []u16) void {
    @memset(x, 0);
    const cells = [_]struct { usize, f32 }{
        .{ 0, 1 },        .{ 32, 0x1p24 },  .{ 64, 1 },         .{ 65, -0x1p63 }, .{ 66, 0x1p64 },
        .{ 96, -0x1p24 }, .{ 97, 0x1p-64 }, .{ 98, 0x1.8p-64 }, .{ 128, 1 },      .{ 160, -0x1p24 },
    };
    for (cells) |c| x[c[0]] = bf.bits(c[1]);
}

/// Columns 0-3 of a segment's weights [n][k]: the chain, join, overflow and subnormal cells, zero elsewhere.
pub fn cellColumns(w: []u16, k: usize) void {
    const cols = [4][]const struct { usize, f32 }{
        &.{ .{ 0, 1 }, .{ 32, 1 }, .{ 128, 1 }, .{ 160, 1 } },
        &.{ .{ 0, 1 }, .{ 32, 1 }, .{ 64, 1 }, .{ 96, 1 } },
        &.{ .{ 65, 0x1p64 }, .{ 66, 0x1p64 } },
        &.{ .{ 97, 0x1p-85 }, .{ 98, 0x1p-85 } },
    };
    for (cols, 0..) |col, i| {
        const row = w[i * k ..][0..k];
        @memset(row, 0);
        for (col) |c| row[c[0]] = bf.bits(c[1]);
    }
}

/// Gate 4's stress values: +-1 at random.
pub fn signs(r: std.Random, v: []u16) void {
    for (v) |*x| x.* = bf.bits(if (r.boolean()) 1 else -1);
}

/// Gate 4's plant against an x row of +-1: products +2^16 for the first 32 inputs, -2^16 for the last 32, +1 between.
pub fn plant(w: []u16, x: []const u16) void {
    const k = w.len;
    for (w, x, 0..) |*v, a, e| {
        const big: f32 = if (e < 32) 0x1p16 else if (e >= k - 32) -0x1p16 else 1;
        v.* = bf.bits(big * bf.value(a));
    }
}

test "a HIP-DOT-Q4 dot sends input e to chain (e / 32) % 4, each ascending from +0 by fmaf, joined (c0 + c1) + (c2 + c3)" {
    var prng = std.Random.DefaultPrng.init(0x5134);
    const r = prng.random();
    var x: [512]f32 = undefined;
    var w: [512]f32 = undefined;
    for (&x, &w) |*a, *b| {
        a.* = bf.value(bf.bits(r.floatNorm(f32)));
        b.* = bf.value(bf.bits(r.floatNorm(f32)));
    }
    var c: [4]f32 = .{ 0, 0, 0, 0 };
    for (0..16) |chunk| for (0..32) |i| {
        const e = 32 * chunk + i;
        c[chunk % 4] = @mulAdd(f32, w[e], x[e], c[chunk % 4]);
    };
    const want = (c[0] + c[1]) + (c[2] + c[3]);
    try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(dot(.q4, &x, &w))));
    try std.testing.expectEqual(@as(usize, 128), K.depth_step);
}

/// The cell row and column `col`'s weights at depth k, widened.
fn cell(comptime k: usize, col: usize, x: *[k]f32, w: *[k]f32) void {
    var xb: [k]u16 = undefined;
    var wb: [4 * k]u16 = undefined;
    cellRow(&xb);
    cellColumns(&wb, k);
    widen(x, &xb);
    widen(w, wb[col * k ..][0..k]);
}

test "the chain cell gives 2 under HIP-DOT-Q4, 1 with W32 lanes, 0 in one serial chain, 0 or 1 in contiguous quarters" {
    inline for ([_]usize{ 256, 512, 2304, 3072 }) |k| {
        var x: [k]f32 = undefined;
        var w: [k]f32 = undefined;
        cell(k, 0, &x, &w);
        try std.testing.expectEqual(@as(f32, 2), dot(.q4, &x, &w));
        try std.testing.expectEqual(@as(f32, 1), dot(.w32, &x, &w));
        try std.testing.expectEqual(@as(f32, 0), dot(.serial, &x, &w));
        // quarters of 64 or 128 inputs split the cell in two; wider quarters hold it all in one chain
        try std.testing.expectEqual(@as(f32, if (k <= 512) 1 else 0), dot(.quarters, &x, &w));
        try std.testing.expectEqual(@as(u16, 0x4000), bf.bits(dot(.q4, &x, &w)));
    }
}

test "the join cell gives 1 under HIP-DOT-Q4, 0 joined in sequence or in one serial chain, 2 joined from the right" {
    inline for ([_]usize{ 256, 2304 }) |k| {
        var x: [k]f32 = undefined;
        var w: [k]f32 = undefined;
        cell(k, 1, &x, &w);
        try std.testing.expectEqual(@as(f32, 1), dot(.q4, &x, &w));
        try std.testing.expectEqual(@as(f32, 0), dot(.seq_join, &x, &w));
        try std.testing.expectEqual(@as(f32, 2), dot(.right_join, &x, &w));
        try std.testing.expectEqual(@as(f32, 0), dot(.serial, &x, &w));
    }
}

test "the overflow cell ends at 2^127 through fmaf chains and at inf with each product rounded first, in f32 and bf16" {
    inline for ([_]usize{ 256, 2304 }) |k| {
        var x: [k]f32 = undefined;
        var w: [k]f32 = undefined;
        cell(k, 2, &x, &w);
        try std.testing.expectEqual(@as(u32, 0x7f000000), @as(u32, @bitCast(dot(.q4, &x, &w))));
        try std.testing.expectEqual(@as(u32, 0x7f800000), @as(u32, @bitCast(dot(.unfused, &x, &w))));
        try std.testing.expectEqual(@as(u16, 0x7f00), bf.bits(dot(.q4, &x, &w)));
        try std.testing.expectEqual(@as(u16, 0x7f80), bf.bits(dot(.unfused, &x, &w)));
    }
}

test "the subnormal cell is 2^-148 through fmaf and 3 x 2^-149 with each product rounded first; both are +0 in bf16" {
    var x: [256]f32 = undefined;
    var w: [256]f32 = undefined;
    cell(256, 3, &x, &w);
    try std.testing.expectEqual(@as(u32, 2), @as(u32, @bitCast(dot(.q4, &x, &w))));
    try std.testing.expectEqual(@as(u32, 3), @as(u32, @bitCast(dot(.unfused, &x, &w))));
    try std.testing.expectEqual(@as(u16, 0), bf.bits(dot(.q4, &x, &w)));
    try std.testing.expectEqual(@as(u16, 0), bf.bits(dot(.unfused, &x, &w)));
}

test "the threaded host model equals the scalar HIP-DOT-Q4 dot bit for bit, bf16 and f32 segments, at 1 and 9 rows" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x686d);
    const r = prng.random();
    const k = 256;
    const widths = [_]usize{ 40, 4, 17 };
    for ([_]usize{ 1, 9 }) |rows| {
        var segs: [widths.len]Seg = undefined;
        var store: [widths.len]struct { x: []f32, w: []u16, wt: []f32 } = undefined;
        for (&segs, &store, widths, 0..) |*s, *st, n, i| {
            st.x = try a.alloc(f32, rows * k);
            st.w = try a.alloc(u16, n * k);
            st.wt = try a.alloc(f32, n * k);
            for (st.x) |*v| v.* = bf.value(bf.bits(r.floatNorm(f32) * 3));
            for (st.w) |*v| v.* = bf.bits(r.floatNorm(f32));
            transpose(st.wt, st.w, n, k);
            s.* = .{ .x = st.x, .wt = st.wt, .n = n, .out = if (i == 1) .f32 else .bf16 };
        }
        defer for (store) |st| {
            a.free(st.x);
            a.free(st.w);
            a.free(st.wt);
        };
        var total: usize = 0;
        for (segs) |s| total += outBytes(s, rows);
        const out = try a.alloc(u8, total);
        defer a.free(out);
        try outputs(.{ .segs = &segs, .rows = rows, .k = k }, out);
        var at: usize = 0;
        for (segs, store) |s, st| {
            var wrow: [k]f32 = undefined;
            for (0..rows) |t| for (0..s.n) |col| {
                widen(&wrow, st.w[col * k ..][0..k]);
                const v = dot(.q4, st.x[t * k ..][0..k], &wrow);
                if (s.out == .f32) {
                    try std.testing.expectEqual(@as(u32, @bitCast(v)), std.mem.readInt(u32, out[at + 4 * (t * s.n + col) ..][0..4], .little));
                } else {
                    try std.testing.expectEqual(bf.bits(v), std.mem.readInt(u16, out[at + 2 * (t * s.n + col) ..][0..2], .little));
                }
            };
            at += outBytes(s, rows);
        }
    }
}

test "gate 4's stress row: fp32 sums exact in every order, fp16 sums overflow, bf16 sums lose the ones by 256x" {
    inline for ([_]usize{ 256, 2304, 3072 }) |k| {
        var prng = std.Random.DefaultPrng.init(0x7374);
        var xb: [k]u16 = undefined;
        var wb: [2 * k]u16 = undefined;
        signs(prng.random(), &xb);
        signs(prng.random(), &wb);
        plant(wb[0..k], &xb);
        var x: [k]f32 = undefined;
        var wt: [2 * k]f32 = undefined;
        widen(&x, &xb);
        transpose(&wt, &wb, 2, k);
        var terms: [k]f64 = undefined;
        const ones: f64 = @floatFromInt(k - 64);
        for ([_]Rows{ .sequential, .pairwise, .strided }) |o| {
            try std.testing.expectEqual(ones, simulate(.f32, o, &x, &wt, 2, 0, &terms));
            try std.testing.expect(std.math.isInf(simulate(.f16, o, &x, &wt, 2, 0, &terms)) or std.math.isNan(simulate(.f16, o, &x, &wt, 2, 0, &terms)));
            const miss = @abs(simulate(.bf16, o, &x, &wt, 2, 0, &terms) - ones);
            try std.testing.expect(miss >= 100 * (ones * 0x1p-8));
        }
        var wrow: [k]f32 = undefined;
        widen(&wrow, wb[0..k]);
        try std.testing.expectEqual(@as(f32, @floatCast(ones)), dot(.q4, &x, &wrow));
    }
}

test "the contract's geometries: Mini's widths over hidden 2,304, tiny-inkling2-mini's over 256" {
    try std.testing.expectEqual(K.Geometry.Attention{ .q = 3072, .kv = 1024, .rel = 384, .sink = 24, .taps = 32 }, geometries[0].attention(true));
    try std.testing.expectEqual(K.Geometry.Attention{ .q = 512, .kv = 256, .rel = 64, .sink = 4, .taps = 8 }, geometries[1].attention(true));
    try std.testing.expectEqual(@as(u32, 3072), geometries[0].woDepth(false));
    try std.testing.expectEqual(@as(u32, 512), geometries[1].woDepth(false));
}
