//! The norms' and residuals' host models against their rules: each baseline's order and rounding, and gate 4's rows.
const std = @import("std");
const bf = @import("bf16_round");
const core = @import("core");
const K = @import("inkling2_norms_hip");
const w32 = @import("contract_inkling2_norms_w32.zig");
const ref = @import("contract_inkling2_norms_ref.zig");

const Rows = core.contract.rows.Order;
const eps = ref.eps;
const geometries = ref.geometries;
const eps_geometry = ref.eps_geometry;
const Call = ref.Call;
const same32 = ref.same32;
const tobf = ref.tobf;
const rho = ref.rho;
const normW = ref.normW;
const normRow = ref.normRow;
const residual = ref.residual;
const ar = ref.ar;
const mix = ref.mix;
const plantProbe = ref.plantProbe;
const rhoProbeBank = ref.rhoProbeBank;
const dotBank = ref.dotBank;
const stressRow = ref.stressRow;
const stressQuery = ref.stressQuery;
const stressColumns = ref.stressColumns;
const stressQuarter = ref.stressQuarter;
const stressBank = ref.stressBank;
const stressLevel = ref.stressLevel;
const simResidual = ref.simResidual;
const simNorm = ref.simNorm;
const simMix = ref.simMix;

fn widenAll(dst: []f32, src: []const u16) void {
    for (dst, src) |*d, s| d.* = bf.value(s);
}

fn randomRow(r: std.Random, x: []f32) void {
    for (x) |*v| v.* = bf.value(bf.bits(r.floatNorm(f32) * 3));
}

test "HIP-RMS-W32's inverse is the W32 sum of squares, mean, + eps, 1 / sqrt: the rho cell tells it from one serial chain" {
    inline for (geometries) |geo| {
        const H = geo.hidden;
        var bank: [H]u16 = undefined;
        w32.rhoCellBank(&bank);
        var x: [H]f32 = undefined;
        widenAll(&x, &bank);
        const want = w32.inverseAt(@floatFromInt((1 << 24) + 31 * (H / 32)), H, eps);
        try std.testing.expectEqual(want, rho(.w32, &x, eps));
        try std.testing.expect(rho(.serial, &x, eps) != want);
        try std.testing.expectEqual(1 / @sqrt(@as(f32, 0x1p24) / H + eps), rho(.serial, &x, eps));
    }
}

test "rho follows the eps it is given: the eps geometry's 0.25 moves every norm" {
    var prng = std.Random.DefaultPrng.init(0x657073);
    var x: [256]f32 = undefined;
    randomRow(prng.random(), &x);
    var w: [256]u16 = @splat(bf.bits(1));
    var at_eps: [256]u16 = undefined;
    var usual: [256]u16 = undefined;
    normRow(.{}, &x, &w, eps_geometry.eps, &at_eps);
    normRow(.{}, &x, &w, eps, &usual);
    var differ: usize = 0;
    for (at_eps, usual) |a, b| differ += @intFromBool(a != b);
    try std.testing.expect(differ > 200);
}

test "HIP-NORM-W rounds bf16(w * (x * inv)) once; x * inv rounded first, or no norm, give other outputs" {
    inline for (geometries) |geo| {
        const H = geo.hidden;
        var prng = std.Random.DefaultPrng.init(0x6e6f726d);
        const r = prng.random();
        var x: [H]f32 = undefined;
        randomRow(r, &x);
        var w: [H]u16 = undefined;
        for (&w) |*v| v.* = bf.bits(1 + r.floatNorm(f32) * 0.25);
        const inv = rho(.w32, &x, eps);
        var last: [H]u16 = undefined;
        var mid: [H]u16 = undefined;
        var none: [H]u16 = undefined;
        normRow(.{}, &x, &w, eps, &last);
        normRow(.{ .norm = .mid_round }, &x, &w, eps, &mid);
        normRow(.{ .norm = .none }, &x, &w, eps, &none);
        var differ: usize = 0;
        for (last, mid, x, w) |a, b, v, wv| {
            try std.testing.expectEqual(tobf(bf.value(wv) * (v * inv)), a);
            differ += @intFromBool(a != b);
        }
        try std.testing.expect(differ > H / 8);
        try std.testing.expect(!std.mem.eql(u16, &last, &none));
    }
}

test "a probe weight makes the probe row's W32 and serial inverses give different bf16 outputs at its element" {
    inline for (geometries) |geo| {
        const H = geo.hidden;
        var bank: [H]u16 = undefined;
        var x: [H]f32 = undefined;
        var w: [H]u16 = @splat(bf.bits(1));
        var prng = std.Random.DefaultPrng.init(0x70726f);
        rhoProbeBank(prng.random(), &bank);
        widenAll(&x, &bank);
        try std.testing.expectEqual(@as(f32, 0x1p24), w32.sumIn(.serial, &x, &x));
        const a = rho(.w32, &x, eps);
        const b = rho(.serial, &x, eps);
        const e = plantProbe(&x, a, b, &w, 1) orelse return error.NoProbe;
        try std.testing.expect(normW(.weight_last, x[e], w[e], a) != normW(.weight_last, x[e], w[e], b));
        try std.testing.expectEqual(@as(?usize, null), plantProbe(&x, a, a, &w, 1)); // equal inverses: no probe
    }
}

test "HIP-RETRIEVE-W32's logits: banks of +-1,024 make z +-1, so the dot cell's W32, serial and reversed logits give three outputs" {
    inline for (geometries) |geo| {
        const H = geo.hidden;
        var b0: [H]u16 = undefined;
        var b1: [H]u16 = undefined;
        dotBank(&b0, false);
        dotBank(&b1, true);
        var x: [2][H]f32 = undefined;
        widenAll(&x[0], &b0);
        widenAll(&x[1], &b1);
        const xs = [2][]const f32{ &x[0], &x[1] };
        const invs = [2]f32{ rho(.w32, &x[0], eps), rho(.w32, &x[1], eps) };
        try std.testing.expectEqual(@as(f32, 0x1p-10), invs[0]);
        var q: [H]f32 = undefined;
        w32.dotCell(&q);
        var out: [3][H]f32 = undefined;
        for ([3]w32.Order{ .w32, .serial, .w32_desc }, &out) |o, *h| residual(.{ .dot = o }, &xs, &invs, &q, K.queryScale(H), h);
        for (0..3) |i| for (0..i) |j| try std.testing.expect(!same32(out[i][5], out[j][5]));
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(out[1][5]))); // serial: equal logits, w0 - w1 = +0
    }
}

test "HIP-AR-SHARES: weights by Zig's @exp of each logit less the max, the shares from +0 unfused in ascending source order" {
    var prng = std.Random.DefaultPrng.init(0x736861);
    const r = prng.random();
    const H = 256;
    var x: [5][H]f32 = undefined;
    for (&x) |*row| randomRow(r, row);
    var xs: [5][]const f32 = undefined;
    var invs: [5]f32 = undefined;
    for (&xs, &invs, &x) |*s, *inv, *row| {
        s.* = row;
        inv.* = rho(.w32, row, eps);
    }
    var q: [H]f32 = undefined;
    for (&q) |*v| v.* = r.floatNorm(f32);
    var h: [H]f32 = undefined;
    residual(.{}, &xs, &invs, &q, 1.0 / 16.0, &h);
    var l: [5]f32 = undefined;
    for (&l, xs, invs) |*v, s, inv| {
        var z: [H]f32 = undefined;
        for (&z, s) |*zz, a| zz.* = a * inv;
        v.* = w32.w32Sum(&q, &z) * (1.0 / 16.0);
    }
    const top = @max(@max(@max(@max(l[0], l[1]), l[2]), l[3]), l[4]);
    var den: f32 = 0;
    for (l) |v| den = den + @exp(v - top);
    for (h, 0..) |got, e| {
        var want: f32 = 0;
        for (l, xs, invs) |v, s, inv| want = want + (@exp(v - top) / den) * (s[e] * inv);
        try std.testing.expect(same32(want, got));
    }
    var fused: [H]f32 = undefined;
    var desc: [H]f32 = undefined;
    residual(.{ .shares = .fused }, &xs, &invs, &q, 1.0 / 16.0, &fused);
    residual(.{ .shares = .descending }, &xs, &invs, &q, 1.0 / 16.0, &desc);
    var nf: usize = 0;
    var nd: usize = 0;
    for (h, fused, desc) |a, f, d| {
        nf += @intFromBool(!same32(a, f));
        nd += @intFromBool(!same32(a, d));
    }
    try std.testing.expect(nf > 16 and nd > 16);
}

test "HIP-AR-SHARES starts the shares at +0: an element where every source is -0 is +0, which the shares alone would make -0" {
    const H = 256;
    var x: [2][H]f32 = undefined;
    for (&x[0], &x[1], 0..) |*a, *b, i| {
        a.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
        b.* = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
    }
    x[0][11] = -0.0;
    x[1][11] = -0.0;
    const xs = [2][]const f32{ &x[0], &x[1] };
    const invs = [2]f32{ rho(.w32, &x[0], eps), rho(.w32, &x[1], eps) };
    var q: [H]f32 = undefined;
    for (&q, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 3)) - 1);
    var h: [H]f32 = undefined;
    residual(.{}, &xs, &invs, &q, 1.0 / 16.0, &h);
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(h[11])));
    const neg: f32 = -0.0;
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(neg * 0.5 + neg * 0.5)));
}

/// A call's sources and queries at hidden H: n random bf16 rows a source (or f32 for an f32 partial), nq queries.
const Fixture = struct {
    x: [K.max_sources][]f32,
    q: []f32,
    norms: [K.max_queries][]u16,

    fn make(a: std.mem.Allocator, r: std.Random, n: usize, nq: usize, rows: usize, H: usize, f32_partial: bool) !Fixture {
        var f: Fixture = undefined;
        for (f.x[0..n], 0..) |*s, i| {
            s.* = try a.alloc(f32, rows * H);
            for (s.*) |*v| v.* = if (f32_partial and i == n - 1) r.floatNorm(f32) * 2 else bf.value(bf.bits(r.floatNorm(f32) * 3));
        }
        f.q = try a.alloc(f32, nq * H);
        for (f.q) |*v| v.* = r.floatNorm(f32);
        for (&f.norms) |*w| {
            w.* = try a.alloc(u16, H);
            for (w.*) |*v| v.* = bf.bits(1 + r.floatNorm(f32) * 0.25);
        }
        return f;
    }

    fn free(f: *Fixture, a: std.mem.Allocator, n: usize) void {
        for (f.x[0..n]) |s| a.free(s);
        a.free(f.q);
        for (f.norms) |w| a.free(w);
    }

    fn call(f: *const Fixture, n: usize, nq: usize, rows: usize, H: usize, normed: bool, buf: *[K.max_sources][]const f32, nbuf: *[K.max_queries][]const u16) Call {
        for (buf[0..n], f.x[0..n]) |*d, s| d.* = s;
        for (nbuf, f.norms) |*d, s| d.* = s;
        return .{ .sources = buf[0..n], .query = f.q, .nq = nq, .rows = rows, .hidden = H, .eps = eps, .norms = if (normed) nbuf else null };
    }
};

test "a mix's query 0 norms the partial alone: the norm of the last source's row, its first weight" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x71300);
    const H = 256;
    const rows = 3;
    var f = try Fixture.make(a, prng.random(), 1, 1, rows, H, false);
    defer f.free(a, 1);
    var sb: [K.max_sources][]const f32 = undefined;
    var nb: [K.max_queries][]const u16 = undefined;
    var c = f.call(1, 1, rows, H, true, &sb, &nb);
    c.query = null;
    var out: [rows * H]u16 = undefined;
    try mix(.{}, c, &out);
    for (0..rows) |t| {
        var want: [H]u16 = undefined;
        normRow(.{}, f.x[0][t * H ..][0..H], f.norms[0], eps, &want);
        try std.testing.expectEqualSlices(u16, &want, out[t * H ..][0..H]);
    }
    var skipped: [rows * H]u16 = undefined;
    try mix(.{ .norm = .none }, c, &skipped);
    try std.testing.expect(!std.mem.eql(u16, &out, &skipped));
}

test "a call of three queries writes [query][row][hidden], each query's rows as a one-query call gives them" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6e71);
    const H = 256;
    const rows = 2;
    const n = 4;
    var f = try Fixture.make(a, prng.random(), n, 3, rows, H, false);
    defer f.free(a, n);
    var sb: [K.max_sources][]const f32 = undefined;
    var nb: [K.max_queries][]const u16 = undefined;
    var raw: [3 * rows * H]f32 = undefined;
    var normed: [3 * rows * H]u16 = undefined;
    try ar(.{}, f.call(n, 3, rows, H, false, &sb, &nb), &raw);
    try mix(.{}, f.call(n, 3, rows, H, true, &sb, &nb), &normed);
    for (0..3) |q| {
        var one = f.call(n, 1, rows, H, false, &sb, &nb);
        one.query = f.q[q * H ..][0..H];
        var r1: [rows * H]f32 = undefined;
        try ar(.{}, one, &r1);
        try std.testing.expectEqualSlices(u32, @ptrCast(&r1), @ptrCast(raw[q * rows * H ..][0 .. rows * H]));
        var nbq = nb;
        nbq[0] = f.norms[q];
        one.norms = &nbq;
        var m1: [rows * H]u16 = undefined;
        try mix(.{}, one, &m1);
        try std.testing.expectEqualSlices(u16, &m1, normed[q * rows * H ..][0 .. rows * H]);
    }
}

test "a call of nine sources, eight blocks and the partial, gives each output its nine shares in source order" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x39);
    const H = 256;
    const n = K.max_sources;
    var f = try Fixture.make(a, prng.random(), n, 1, 1, H, false);
    defer f.free(a, n);
    var sb: [K.max_sources][]const f32 = undefined;
    var nb: [K.max_queries][]const u16 = undefined;
    var raw: [H]f32 = undefined;
    try ar(.{}, f.call(n, 1, 1, H, false, &sb, &nb), &raw);
    var invs: [n]f32 = undefined;
    var xs: [n][]const f32 = undefined;
    for (&invs, &xs, f.x[0..n]) |*inv, *s, x| {
        s.* = x;
        inv.* = rho(.w32, x, eps);
    }
    var h: [H]f32 = undefined;
    residual(.{}, &xs, &invs, f.q, 1.0 / 16.0, &h);
    try std.testing.expectEqualSlices(u32, @ptrCast(&h), @ptrCast(&raw));
    var eight: [H]f32 = undefined;
    residual(.{}, xs[0..8], invs[0..8], f.q, 1.0 / 16.0, &eight);
    try std.testing.expect(!std.mem.eql(u32, @ptrCast(&h), @ptrCast(&eight)));
}

test "a bf16 partial and an f32 partial of the same values give the same outputs; an f32 partial's own bits count" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7066);
    const H = 256;
    const rows = 2;
    const n = 3;
    var f = try Fixture.make(a, prng.random(), n, 1, rows, H, true);
    defer f.free(a, n);
    var sb: [K.max_sources][]const f32 = undefined;
    var nb: [K.max_queries][]const u16 = undefined;
    var exact: [rows * H]f32 = undefined;
    try ar(.{}, f.call(n, 1, rows, H, false, &sb, &nb), &exact);
    const rounded = try a.dupe(f32, f.x[n - 1]);
    defer a.free(rounded);
    for (rounded) |*v| v.* = bf.value(bf.bits(v.*));
    var c = f.call(n, 1, rows, H, false, &sb, &nb);
    sb[n - 1] = rounded;
    c.sources = sb[0..n];
    var as_bf16: [rows * H]f32 = undefined;
    try ar(.{}, c, &as_bf16);
    try std.testing.expect(!std.mem.eql(u32, @ptrCast(&exact), @ptrCast(&as_bf16)));
    var again: [rows * H]f32 = undefined;
    try ar(.{}, c, &again);
    try std.testing.expectEqualSlices(u32, @ptrCast(&as_bf16), @ptrCast(&again));
}

test "an f32 partial's squares through fmaf and rounded first give other inverses in some of 16 rows" {
    var prng = std.Random.DefaultPrng.init(0x7371);
    const r = prng.random();
    var x: [2304]f32 = undefined;
    var differ: usize = 0;
    for (0..16) |_| {
        for (&x) |*v| v.* = r.floatNorm(f32) * 2;
        differ += @intFromBool(rho(.w32, &x, eps) != rho(.w32_unfused, &x, eps));
    }
    try std.testing.expect(differ > 0);
}

test "gate 4's residual: fp32 sums exact in every order give the W32 outputs, fp16 squares overflow, bf16 squares miss" {
    inline for (geometries) |geo| {
        const H = geo.hidden;
        var prng = std.Random.DefaultPrng.init(0x4741);
        const r = prng.random();
        var x: [2][H]f64 = undefined;
        for (&x) |*row| stressRow(r, row);
        var xf: [2][H]f32 = undefined;
        for (&xf, x) |*d, s| for (d, s) |*v, u| {
            v.* = @floatCast(u);
        };
        var q: [H]f32 = undefined;
        stressQuery(&q, 3);
        const xs = [2][]const f32{ &xf[0], &xf[1] };
        const invs = [2]f32{ rho(.w32, &xf[0], eps), rho(.w32, &xf[1], eps) };
        var want: [H]f32 = undefined;
        residual(.{}, &xs, &invs, &q, K.queryScale(H), &want);
        var z: [2 * H]f32 = undefined;
        var terms: [H]f64 = undefined;
        var sim: [H]f64 = undefined;
        const xd = [2][]const f64{ &x[0], &x[1] };
        for ([_]Rows{ .sequential, .pairwise, .strided }) |o| {
            simResidual(.f32, o, &xd, &q, eps, &z, &sim, &terms);
            for (want, sim) |w, s| try std.testing.expect(same32(w, @floatCast(s)));
            simResidual(.f16, o, &xd, &q, eps, &z, &sim, &terms);
            var miss: f64 = 0;
            for (want, sim) |w, s| miss = @max(miss, @abs(s - w) / (@abs(w) * 0x1p-20 + 0x1p-149));
            try std.testing.expect(miss > 100);
            simResidual(.bf16, o, &xd, &q, eps, &z, &sim, &terms);
            miss = 0;
            for (want, sim) |w, s| miss = @max(miss, @abs(s - w) / (@abs(w) * 0x1p-20 + 0x1p-149));
            try std.testing.expect(miss > 100);
        }
    }
}

test "gate 4's norm: the squares exact in fp32 in every order, an overflow in fp16" {
    inline for (geometries) |geo| {
        const H = geo.hidden;
        var prng = std.Random.DefaultPrng.init(0x474e);
        var x: [H]f64 = undefined;
        stressRow(prng.random(), &x);
        var xf: [H]f32 = undefined;
        for (&xf, x) |*v, u| v.* = @floatCast(u);
        const w: [H]u16 = @splat(bf.bits(1.5));
        var want: [H]u16 = undefined;
        normRow(.{}, &xf, &w, eps, &want);
        var terms: [H]f64 = undefined;
        var sim: [H]f64 = undefined;
        for ([_]Rows{ .sequential, .pairwise, .strided }) |o| {
            simNorm(.f32, o, &x, &w, eps, &sim, &terms);
            for (want, sim) |a, b| try std.testing.expectEqual(bf.value(a), @as(f32, @floatCast(b)));
            simNorm(.f16, o, &x, &w, eps, &sim, &terms);
            for (sim) |v| try std.testing.expectEqual(@as(f64, 0), @abs(v)); // inv = 1 / sqrt(inf) = 0
        }
    }
}

test "gate 4's mix: the stress banks make h 0 or +-1, so fp32 sums in every order give its bits; fp16 squares give 0" {
    inline for (geometries) |geo| {
        const H = geo.hidden;
        var prng = std.Random.DefaultPrng.init(0x474d);
        const r = prng.random();
        var x: [2][H]f64 = undefined;
        for (&x) |*row| {
            stressBank(r, row);
            stressLevel(row, 1);
        }
        var xf: [2][H]f32 = undefined;
        for (&xf, x) |*d, s| for (d, s) |*v, u| {
            v.* = @floatCast(u);
        };
        var q: [H]f32 = undefined;
        stressQuery(&q, 0);
        const w: [H]u16 = @splat(bf.bits(1.5));
        const xs = [2][]const f32{ &xf[0], &xf[1] };
        const invs = [2]f32{ rho(.w32, &xf[0], eps), rho(.w32, &xf[1], eps) };
        var h: [H]f32 = undefined;
        residual(.{}, &xs, &invs, &q, K.queryScale(H), &h);
        for (h) |v| try std.testing.expect(v == 0 or @abs(v) == 1);
        var want: [H]u16 = undefined;
        normRow(.{}, &h, &w, eps, &want);
        var z: [2 * H]f32 = undefined;
        var terms: [H]f64 = undefined;
        var hs: [H]f64 = undefined;
        var sim: [H]f64 = undefined;
        const xd = [2][]const f64{ &x[0], &x[1] };
        var nonzero: usize = 0;
        for ([_]Rows{ .sequential, .pairwise, .strided }) |o| {
            simMix(.f32, o, &xd, &q, &w, eps, &z, &hs, &sim, &terms);
            for (want, sim) |a, b| try std.testing.expectEqual(bf.value(a), @as(f32, @floatCast(b)));
            simMix(.f16, o, &xd, &q, &w, eps, &z, &hs, &sim, &terms);
            for (sim, want) |v, a| {
                try std.testing.expectEqual(@as(f64, 0), @abs(v));
                nonzero += @intFromBool(bf.value(a) != 0);
            }
        }
        try std.testing.expect(nonzero > 0);
    }
}

test "gate 4's rows at eps 0.25: a quarter zeros and +-1 make mean + eps exactly 1, so every inverse is 1" {
    var prng = std.Random.DefaultPrng.init(0x7174);
    var x: [256]f64 = undefined;
    stressQuarter(prng.random(), &x);
    var xf: [256]f32 = undefined;
    for (&xf, x) |*v, u| v.* = @floatCast(u);
    try std.testing.expectEqual(@as(f32, 1), rho(.w32, &xf, eps_geometry.eps));
    for (stressColumns(256, 0) ++ stressColumns(256, 2)) |col| try std.testing.expect(x[col] != 0);
}

test {
    _ = @import("contract_inkling2_norms_w32.zig");
}
