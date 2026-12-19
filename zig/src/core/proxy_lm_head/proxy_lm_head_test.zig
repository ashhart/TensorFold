const std = @import("std");
const t = std.testing;
const pl = @import("root.zig");
const cert = pl.certificate;
const sc = pl.screener;
const px = pl.proxy;

const Model = struct {
    dim: usize,
    vocab: usize,
    dir: []f32,
    w: []u16,
    proxy: []f32,
    residual: []f32,
    norm: []f32,
    scores: []f32,
    scratch: []u32,

    fn deinit(m: *Model) void {
        const names = .{ "dir", "w", "proxy", "residual", "norm", "scores", "scratch" };
        inline for (names) |name| t.allocator.free(@field(m, name));
    }

    fn matrix(m: *const Model) sc.Matrix {
        return .{ .weights = m.w, .dim = m.dim, .vocab = m.vocab };
    }

    fn row(m: *const Model, i: usize) []u16 {
        return m.w[i * m.dim ..][0..m.dim];
    }

    fn proxyRow(m: *const Model, i: usize) []f32 {
        return m.proxy[i * m.dim ..][0..m.dim];
    }

    fn recertify(m: *Model) !usize {
        return cert.certify(m.w, m.proxy, m.dim, m.residual, m.norm);
    }

    fn requantize(m: *Model, group: usize) !void {
        const codes = try t.allocator.alloc(u8, (m.dim + 1) / 2);
        defer t.allocator.free(codes);
        const scales = try t.allocator.alloc(f32, px.groupCount(m.dim, group));
        defer t.allocator.free(scales);
        for (0..m.vocab) |i| {
            try px.quantizeRow(m.row(i), group, codes, scales);
            try px.dequantizeRow(codes, scales, group, m.proxyRow(i));
        }
    }

    fn score(m: *Model, x: []const f32) void {
        for (m.scores, 0..) |*s, i| s.* = cert.proxyScore(x, m.proxyRow(i));
    }

    fn inputs(m: *const Model, x: []const f32) sc.Inputs {
        return .{ .x = x, .proxy_scores = m.scores, .residual = m.residual, .norm = m.norm };
    }

    fn verify(m: *Model, x: []const f32, p: sc.Params) !sc.Verdict {
        m.score(x);
        return sc.exactTopKVerify(p, m.matrix(), m.inputs(x), m.scratch);
    }
};

/// Gaussian rows; `planted` rows lean on `dir` with strengths 0.9 down to 0.3, giving a peaked logit head.
fn build(vocab: usize, dim: usize, planted: usize, seed: u64) !Model {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const a = t.allocator;
    var m = Model{
        .dim = dim,
        .vocab = vocab,
        .dir = try a.alloc(f32, dim),
        .w = try a.alloc(u16, vocab * dim),
        .proxy = try a.alloc(f32, vocab * dim),
        .residual = try a.alloc(f32, vocab),
        .norm = try a.alloc(f32, vocab),
        .scores = try a.alloc(f32, vocab),
        .scratch = try a.alloc(u32, vocab),
    };
    var len: f32 = 0;
    for (m.dir) |*d| {
        d.* = r.floatNorm(f32);
        len += d.* * d.*;
    }
    for (m.dir) |*d| d.* /= @sqrt(len);
    const stride = if (planted == 0) 1 else vocab / planted;
    for (0..vocab) |i| {
        const rank = i / stride;
        const lean = planted > 0 and i % stride == 3 % stride and rank < planted;
        const step = @as(f32, @floatFromInt(rank)) / @as(f32, @floatFromInt(planted));
        const pull: f32 = if (!lean) 0 else 0.9 - 0.6 * step;
        const lift = pull * 0.05 * @sqrt(@as(f32, @floatFromInt(dim)));
        for (m.row(i), m.dir) |*word, d| {
            const noise = r.floatNorm(f32) * 0.05;
            word.* = cert.toBf16(lift * d + @sqrt(1 - pull * pull) * noise);
        }
    }
    try m.requantize(32);
    try t.expectEqual(@as(usize, 0), try m.recertify());
    return m;
}

fn peakedX(m: *const Model, x: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const scale = @sqrt(@as(f32, @floatFromInt(m.dim)));
    for (x, m.dir) |*v, d| v.* = d * scale + 0.5 * r.floatNorm(f32);
}

fn realDot(x: []const f32, w: []const f32) f128 {
    var acc: f128 = 0;
    for (x, w) |a, b| acc += @as(f128, @as(f64, a) * @as(f64, b));
    return acc;
}

fn pairwise(x: []const f32, w: []const f32) f32 {
    if (x.len == 0) return 0;
    if (x.len == 1) return x[0] * w[0];
    const h = x.len / 2;
    return pairwise(x[0..h], w[0..h]) + pairwise(x[h..], w[h..]);
}

test "certificate norms and residuals bound an f128 oracle from above, tightly" {
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    var w: [97]u16 = undefined;
    var q: [97]f32 = undefined;
    var x: [97]f32 = undefined;
    for (0..400) |trial| {
        const e: i32 = @as(i32, @intCast(trial % 40)) * 6 - 120;
        for (&w, &q, &x) |*a, *b, *c| {
            a.* = cert.toBf16(std.math.ldexp(r.floatNorm(f32), e));
            b.* = cert.bf16(a.*) + std.math.ldexp(r.floatNorm(f32), e - 4);
            c.* = std.math.ldexp(r.floatNorm(f32), -e);
        }
        var ww: f128 = 0;
        var dd: f128 = 0;
        var xx: f128 = 0;
        for (w, q, x) |a, b, c| {
            const d = @as(f128, cert.bf16(a)) - @as(f128, b);
            ww += @as(f128, cert.bf16(a)) * cert.bf16(a);
            dd += d * d;
            xx += @as(f128, c) * c;
        }
        const row = cert.certifyRow(&w, &q);
        const x_norm = cert.normUp(&x).?;
        try t.expect(@as(f128, row.norm) * row.norm >= ww and @as(f128, row.residual) * row.residual >= dd);
        try t.expect(@as(f128, x_norm) * x_norm >= xx and @as(f128, x_norm) * x_norm <= xx * (1 + 0x1p-40));
        try t.expect(@as(f128, row.norm) * row.norm <= ww * (1 + 0x1p-20) or ww < 0x1p-200);
    }
}

test "dot slack covers f32 rounding in any order, with FMA, cancellation and underflow" {
    var prng = std.Random.DefaultPrng.init(12);
    const r = prng.random();
    var w: [251]u16 = undefined;
    var wf: [251]f32 = undefined;
    var x: [251]f32 = undefined;
    var worst: f64 = 0;
    for (0..300) |trial| {
        const e: i32 = @as(i32, @intCast(trial % 25)) * 8 - 120;
        for (&w, &wf, &x, 0..) |*a, *b, *c, j| {
            const big: f32 = if (trial % 3 == 0 and j % 2 == 0) 4096 else 1;
            a.* = cert.toBf16(r.floatNorm(f32) * big);
            b.* = cert.bf16(a.*);
            c.* = std.math.ldexp(r.floatNorm(f32) * big, e);
        }
        const real = realDot(&x, &wf);
        const slack = cert.dotSlack(x.len, cert.normUp(&x).?, cert.rowNormUp(&w).?);
        var fma: f32 = 0;
        var rev: f32 = 0;
        for (x, wf) |a, b| fma = @mulAdd(f32, a, b, fma);
        for (0..x.len) |j| rev += x[x.len - 1 - j] * wf[x.len - 1 - j];
        for ([_]f32{ cert.exactLogit(&x, &w), fma, rev, pairwise(&x, &wf) }) |z| {
            const err: f64 = @floatCast(@abs(@as(f128, z) - real));
            try t.expect(err <= slack);
            worst = @max(worst, err / slack);
        }
    }
    try t.expect(worst > 0x1p-20);
    const tiny: [8]f32 = @splat(0x1p-130);
    const words: [8]u16 = @splat(cert.toBf16(0.75 * 0x1p-19));
    const vals: [8]f32 = @splat(0.75 * 0x1p-19);
    const z = cert.exactLogit(&tiny, &words);
    const err: f64 = @floatCast(@abs(@as(f128, z) - realDot(&tiny, &vals)));
    const x_norm = cert.normUp(&tiny).?;
    const w_norm = cert.rowNormUp(&words).?;
    try t.expect(err > cert.gamma(8, cert.f32_unit) * x_norm * w_norm);
    try t.expect(err <= cert.dotSlack(8, x_norm, w_norm));
}

test "an interval without rounding slack prunes the exact winner; the certified one keeps it" {
    const x: [13]f32 = @splat(1);
    var w: [26]u16 = @splat(0);
    w[0] = cert.toBf16(1);
    for (1..13) |j| w[j] = cert.toBf16(0x1p-25);
    for (13..21) |j| w[j] = cert.toBf16(0x1p-25);
    w[21] = cert.toBf16(1);
    var proxy: [26]f32 = undefined;
    for (&proxy, w) |*q, word| q.* = cert.bf16(word);
    var residual: [2]f32 = undefined;
    var norm: [2]f32 = undefined;
    _ = try cert.certify(&w, &proxy, 13, &residual, &norm);
    var scores: [2]f32 = undefined;
    for (&scores, 0..) |*s, i| s.* = @floatCast(realDot(&x, proxy[i * 13 ..][0..13]));
    try t.expectEqual(@as(f32, 1), cert.exactLogit(&x, w[0..13]));
    try t.expectEqual(@as(f32, 1 + 0x1p-22), cert.exactLogit(&x, w[13..26]));
    try t.expect(scores[0] > scores[1]);
    const x_norm = cert.normUp(&x).?;
    const naive_cut = scores[0] - x_norm * residual[0];
    try t.expect(scores[1] + x_norm * residual[1] < naive_cut);
    const m = sc.Matrix{ .weights = &w, .dim = 13, .vocab = 2 };
    const in = sc.Inputs{ .x = &x, .proxy_scores = &scores, .residual = &residual, .norm = &norm };
    var scratch: [2]u32 = undefined;
    const got = try sc.certifiedTopK(.{ .k = 1, .max_suspects = 2 }, m, in, &scratch);
    try t.expectEqual(sc.Fallback.none, got.screen.fallback);
    try t.expectEqualSlices(u32, &.{ 0, 1 }, got.screen.suspects);
    try t.expectEqual(@as(u32, 1), got.top.entries[0].token);
    const v = try sc.exactTopKVerify(.{ .k = 1, .max_suspects = 2 }, m, in, &scratch);
    try t.expect(v.identical and !v.fallback_full_scan);
}

fn edgeRows(w: []u16, proxy: []f32, x: []f32, zero_row: bool) void {
    for (w, proxy, x, 0..) |*a, *q, *v, j| {
        const tail = j > 0;
        v.* = if (tail) 0x1p-12 else 1;
        a.* = if (zero_row) 0 else cert.toBf16(v.*);
        q.* = if (tail) 0x1p-12 * (1 + 0x1p-10) else 1;
    }
}

test "the residual, exact slack, proxy slack and residual-widened proxy norm are each needed" {
    var w: [257]u16 = undefined;
    var proxy: [257]f32 = undefined;
    var x: [257]f32 = undefined;
    for ([_]bool{ false, true }) |zero_row| {
        edgeRows(&w, &proxy, &x, zero_row);
        const z: f64 = cert.exactLogit(&x, &w);
        const s = cert.proxyScore(&x, &proxy);
        try t.expectEqual(@as(f64, if (zero_row) 0 else 1), z);
        try t.expectEqual(@as(f32, 1 + 0x1p-15), s);
        const row = cert.certifyRow(&w, &proxy);
        const x_norm = cert.normUp(&x).?;
        const b = sc.interval(x.len, x_norm, s, row.residual, row.norm).ok;
        try t.expect(b.lower <= z and z <= b.upper);
        const spread = x_norm * row.residual;
        const exact = cert.dotSlack(x.len, x_norm, row.norm);
        const widened = cert.dotSlack(x.len, x_norm, row.norm + row.residual);
        if (!zero_row) try t.expect(s - (spread + exact) > z and s - (spread + widened) > z);
        if (zero_row) try t.expect(s - (spread + cert.dotSlack(x.len, x_norm, row.norm)) > z);
    }
}

test "verdicts compare logit bits, counts and non-finite masks, not just token ids" {
    var a = sc.TopK{ .count = 2 };
    a.entries[0] = .{ .token = 4, .score = 0 };
    a.entries[1] = .{ .token = 9, .score = -1 };
    var b = a;
    try t.expectEqual(@as(usize, 0), sc.mismatchCount(&a, &b));
    b.entries[0].score = -0.0;
    try t.expectEqual(@as(usize, 1), sc.mismatchCount(&a, &b));
    b = a;
    b.entries[1].token = 8;
    try t.expectEqual(@as(usize, 1), sc.mismatchCount(&a, &b));
    b = a;
    b.count = 1;
    b.nonfinite = 2;
    try t.expectEqual(@as(usize, 2), sc.mismatchCount(&a, &b));
    try t.expect(cert.residualUp(&.{0x7f80}, &.{0}) == null);
    try t.expect(cert.residualUp(&.{0}, &.{std.math.nan(f32)}) == null);
    try t.expect(cert.rowNormUp(&.{0xffc0}) == null and cert.normUp(&.{-std.math.inf(f32)}) == null);
}

test "BF16 logits: bounds equal after rounding are never pruned and the lower id wins the tie" {
    try t.expect(sc.prunes(1.0, 1.0 + 0x1p-10, .f32));
    try t.expect(!sc.prunes(1.0, 1.0 + 0x1p-10, .bf16));
    try t.expect(!sc.prunes(2.0, 2.0, .f32));
    try t.expect(sc.prunes(-std.math.inf(f64), -1e300, .f32) and !sc.prunes(0, -std.math.inf(f64), .bf16));
    const x = [_]f32{ 1, 1 };
    const w = [_]u16{ cert.toBf16(1), 0, cert.toBf16(1), cert.toBf16(0x1p-12) };
    var proxy: [4]f32 = undefined;
    for (&proxy, w) |*q, word| q.* = cert.bf16(word);
    var residual: [2]f32 = undefined;
    var norm: [2]f32 = undefined;
    _ = try cert.certify(&w, &proxy, 2, &residual, &norm);
    const scores = [_]f32{ cert.proxyScore(&x, proxy[0..2]), cert.proxyScore(&x, proxy[2..4]) };
    const m = sc.Matrix{ .weights = &w, .dim = 2, .vocab = 2 };
    const in = sc.Inputs{ .x = &x, .proxy_scores = &scores, .residual = &residual, .norm = &norm };
    var scratch: [2]u32 = undefined;
    const f = try sc.certifiedTopK(.{ .k = 1, .max_suspects = 2 }, m, in, &scratch);
    try t.expectEqualSlices(u32, &.{1}, f.screen.suspects);
    try t.expectEqual(@as(u32, 1), f.top.entries[0].token);
    const b = try sc.certifiedTopK(.{ .k = 1, .max_suspects = 2, .format = .bf16 }, m, in, &scratch);
    try t.expectEqualSlices(u32, &.{ 0, 1 }, b.screen.suspects);
    try t.expectEqual(@as(u32, 0), b.top.entries[0].token);
    try t.expectEqual(@as(f32, 1), b.top.entries[0].score);
    for ([_]sc.LogitFormat{ .f32, .bf16 }) |format| {
        const v = try sc.exactTopKVerify(.{ .k = 2, .max_suspects = 2, .format = format }, m, in, &scratch);
        try t.expect(v.identical);
    }
}

test "peaked logits: 0 mismatches for k = 1, 4, 16, 64 in both formats with at least 80% of rows pruned" {
    var x: [256]f32 = undefined;
    var cases: usize = 0;
    var pruned: usize = 0;
    for (0..4) |seed| {
        var m = try build(4096, 256, 96, 100 + seed);
        defer m.deinit();
        for (0..2) |draw| {
            peakedX(&m, &x, 1000 * seed + draw);
            for ([_]usize{ 1, 4, 16, 64 }) |k| for ([_]sc.LogitFormat{ .f32, .bf16 }) |format| {
                const v = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab / 5, .format = format });
                try t.expectEqual(@as(usize, 0), v.mismatches);
                try t.expect(v.identical and !v.fallback_full_scan and v.count == k);
                try t.expect(v.pruned_rows * 5 >= m.vocab * 4 and v.pruned_rows + v.evaluated_rows == m.vocab);
                cases += 1;
                pruned += v.pruned_rows;
            };
        }
    }
    try t.expectEqual(@as(usize, 64), cases);
    try t.expect(pruned * 10 >= cases * 4096 * 9);
}

test "unpeaked activations and proxies summed in other orders stay bit-identical" {
    var m = try build(2048, 128, 0, 7);
    defer m.deinit();
    var x: [128]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(8);
    for (0..3) |draw| {
        for (&x) |*v| v.* = prng.random().floatNorm(f32);
        for ([_]usize{ 1, 4, 16, 64 }) |k| {
            const format: sc.LogitFormat = if (draw == 1) .bf16 else .f32;
            const v = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab, .format = format });
            try t.expect(v.identical and !v.fallback_full_scan);
            for (m.scores, 0..) |*s, i| s.* = if (draw == 2) pairwise(&x, m.proxyRow(i)) else blk: {
                var acc: f32 = 0;
                for (0..m.dim) |j| acc += x[m.dim - 1 - j] * m.proxyRow(i)[m.dim - 1 - j];
                break :blk acc;
            };
            const p = sc.Params{ .k = k, .max_suspects = m.vocab };
            const got = try sc.certifiedTopK(p, m.matrix(), m.inputs(&x), m.scratch);
            const want = try sc.exactTopK(m.matrix(), &x, k, .f32);
            try t.expect(!got.fallback_full_scan);
            try t.expectEqualSlices(sc.Entry, want.slice(), got.top.slice());
        }
    }
}

test "exact ties keep the lowest ids across the k boundary; one-ulp near-ties stay exact" {
    var m = try build(512, 64, 16, 21);
    defer m.deinit();
    var x: [64]f32 = undefined;
    peakedX(&m, &x, 22);
    const best = (try sc.exactTopK(m.matrix(), &x, 1, .f32)).entries[0].token;
    const copies = [_]usize{ 0, 200, 511 };
    for (copies) |c| {
        @memcpy(m.row(c), m.row(best));
        @memcpy(m.proxyRow(c), m.proxyRow(best));
    }
    _ = try m.recertify();
    var ids = [_]u32{ 0, 200, best, 511 };
    std.mem.sort(u32, &ids, {}, std.sort.asc(u32));
    for ([_]usize{ 1, 2, 3, 4, 5 }) |k| for ([_]sc.LogitFormat{ .f32, .bf16 }) |format| {
        const v = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab, .format = format });
        try t.expect(v.identical and !v.fallback_full_scan);
        const p = sc.Params{ .k = k, .max_suspects = m.vocab, .format = format };
        const got = try sc.certifiedTopK(p, m.matrix(), m.inputs(&x), m.scratch);
        for (got.top.slice()[0..@min(k, 4)], ids[0..@min(k, 4)]) |e, id| try t.expectEqual(id, e.token);
    };
    m.row(200)[5] +%= 1;
    m.row(511)[7] -%= 1;
    _ = try m.recertify();
    for ([_]usize{ 1, 2, 3, 4, 16 }) |k| for ([_]sc.LogitFormat{ .f32, .bf16 }) |format| {
        const v = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab, .format = format });
        try t.expect(v.identical and !v.fallback_full_scan);
    };
}

test "large, small, subnormal and out-of-range activations stay bit-identical or fall back" {
    var m = try build(1024, 64, 32, 31);
    defer m.deinit();
    var base: [64]f32 = undefined;
    var x: [64]f32 = undefined;
    peakedX(&m, &base, 32);
    for ([_]i32{ 90, 60, 0, -60, -120, -135, -145 }) |e| {
        for (&x, base) |*v, b| v.* = std.math.ldexp(b, e);
        for ([_]usize{ 1, 4, 16, 64 }) |k| for ([_]sc.LogitFormat{ .f32, .bf16 }) |format| {
            const v = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab, .format = format });
            try t.expect(v.identical and !v.fallback_full_scan);
        };
    }
    for (&x, 0..) |*v, j| v.* = if (j % 2 == 0) 3e38 else -3e38;
    const v = try m.verify(&x, .{ .k = 4, .max_suspects = m.vocab });
    try t.expect(v.identical and v.fallback == .range);
}

test "extreme quantization noise widens the suspect set but never changes the answer" {
    var m = try build(1024, 64, 32, 41);
    defer m.deinit();
    var x: [64]f32 = undefined;
    peakedX(&m, &x, 42);
    var prng = std.Random.DefaultPrng.init(43);
    for (m.proxy) |*q| q.* = prng.random().floatNorm(f32) * 0.5;
    try t.expectEqual(@as(usize, 0), try m.recertify());
    for ([_]usize{ 1, 4, 16, 64 }) |k| {
        const v = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab });
        try t.expect(v.identical and !v.fallback_full_scan and v.pruned_rows * 10 < m.vocab);
    }
    @memset(m.proxy, 0);
    _ = try m.recertify();
    const v = try m.verify(&x, .{ .k = 16, .max_suspects = m.vocab - 1 });
    try t.expect(v.identical and v.fallback == .budget and v.evaluated_rows == m.vocab);
    try m.requantize(64);
    _ = try m.recertify();
    const coarse = try m.verify(&x, .{ .k = 16, .max_suspects = m.vocab });
    try t.expect(coarse.identical and coarse.pruned_rows > 0);
}

test "non-finite activations, weights, proxy scores and certificates fail closed to the full scan" {
    var m = try build(512, 32, 16, 51);
    defer m.deinit();
    var x: [32]f32 = undefined;
    const p = sc.Params{ .k = 4, .max_suspects = 512 };
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        peakedX(&m, &x, 52);
        x[3] = bad;
        const v = try m.verify(&x, p);
        try t.expect(v.identical and v.fallback == .nonfinite_input and v.evaluated_rows == 512);
        try t.expectEqual(@as(usize, 0), v.count);
    }
    peakedX(&m, &x, 53);
    m.score(&x);
    m.scores[9] = std.math.nan(f32);
    var v = try sc.exactTopKVerify(p, m.matrix(), m.inputs(&x), m.scratch);
    try t.expect(v.identical and v.fallback == .nonfinite_proxy and v.count == 4);
    m.score(&x);
    for ([_]f32{ -1, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        const keep = m.residual[17];
        m.residual[17] = bad;
        v = try sc.exactTopKVerify(p, m.matrix(), m.inputs(&x), m.scratch);
        try t.expect(v.identical and v.fallback == .invalid_certificate);
        m.residual[17] = keep;
        m.norm[17] = bad;
        v = try sc.exactTopKVerify(p, m.matrix(), m.inputs(&x), m.scratch);
        try t.expect(v.identical and v.fallback == .invalid_certificate);
        m.norm[17] = cert.toF32Up(cert.rowNormUp(m.row(17)).?);
    }
    for ([_]u16{ 0x7f80, 0xff80, 0x7fc1 }) |word| {
        const keep = m.row(23)[4];
        m.row(23)[4] = word;
        try t.expectEqual(@as(usize, 1), try m.recertify());
        try t.expect(std.math.isPositiveInf(m.residual[23]) and std.math.isPositiveInf(m.norm[23]));
        v = try m.verify(&x, p);
        try t.expect(v.identical and v.fallback == .invalid_certificate and v.count == 0);
        m.row(23)[4] = keep;
        try t.expectEqual(@as(usize, 0), try m.recertify());
    }
}

test "suspect budget: exactly |S| passes, one fewer falls back to the full exact scan" {
    var m = try build(1024, 64, 32, 61);
    defer m.deinit();
    var x: [64]f32 = undefined;
    peakedX(&m, &x, 62);
    for ([_]usize{ 1, 4, 16, 64 }) |k| {
        const free = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab });
        const need = free.evaluated_rows;
        try t.expect(need >= k and need < m.vocab);
        const fits = try m.verify(&x, .{ .k = k, .max_suspects = need });
        try t.expect(fits.identical and !fits.fallback_full_scan and fits.evaluated_rows == need);
        const over = try m.verify(&x, .{ .k = k, .max_suspects = need - 1 });
        try t.expect(over.identical and over.fallback == .budget and over.pruned_rows == 0);
        try t.expectEqual(m.vocab, over.evaluated_rows);
    }
    const none = try m.verify(&x, .{ .k = 1, .max_suspects = 0 });
    try t.expect(none.identical and none.fallback == .budget);
}

test "screen cutoff is the k-th largest lower bound and every pruned row ranks below it" {
    var m = try build(2048, 64, 64, 71);
    defer m.deinit();
    var x: [64]f32 = undefined;
    peakedX(&m, &x, 72);
    m.score(&x);
    const lowers = try t.allocator.alloc(f64, m.vocab);
    defer t.allocator.free(lowers);
    for ([_]usize{ 1, 4, 16, 64 }) |k| for ([_]sc.LogitFormat{ .f32, .bf16 }) |format| {
        const s = try sc.screen(.{ .k = k, .max_suspects = m.vocab, .format = format }, m.inputs(&x), m.scratch);
        try t.expectEqual(sc.Fallback.none, s.fallback);
        for (lowers, m.scores, m.residual, m.norm) |*l, score, r, n|
            l.* = sc.interval(m.dim, s.x_norm, score, r, n).ok.lower;
        try t.expectEqual(lowers[s.cutoff_row], s.cutoff);
        std.mem.sort(f64, lowers, {}, std.sort.desc(f64));
        try t.expectEqual(lowers[k - 1], s.cutoff);
        var next: usize = 0;
        for (0..m.vocab) |i| {
            const b = sc.interval(m.dim, s.x_norm, m.scores[i], m.residual[i], m.norm[i]).ok;
            const kept = next < s.suspects.len and s.suspects[next] == i;
            if (kept) next += 1;
            try t.expectEqual(!kept, sc.prunes(b.upper, s.cutoff, format));
            const z: f64 = cert.exactLogit(&x, m.row(i));
            try t.expect(b.lower <= z and z <= b.upper);
        }
        try t.expectEqual(s.suspects.len, next);
        const want = try sc.exactTopK(m.matrix(), &x, k, format);
        for (want.slice()) |e| try t.expect(std.mem.indexOfScalar(u32, s.suspects, e.token) != null);
    };
}

test "a stale certificate is caught when an evaluated suspect leaves its interval" {
    var m = try build(1024, 64, 32, 81);
    defer m.deinit();
    var x: [64]f32 = undefined;
    peakedX(&m, &x, 82);
    @memset(m.residual, 0);
    for ([_]usize{ 1, 16 }) |k| {
        const v = try m.verify(&x, .{ .k = k, .max_suspects = m.vocab });
        try t.expect(v.identical and v.fallback == .bound_violation and v.evaluated_rows == m.vocab);
    }
}

test "empty vocabulary, empty rows, k past the vocabulary and bad shapes" {
    var scratch: [8]u32 = undefined;
    const x = [_]f32{ 1, 2 };
    const empty = sc.Inputs{ .x = &x, .proxy_scores = &.{}, .residual = &.{}, .norm = &.{} };
    const none = sc.Matrix{ .weights = &.{}, .dim = 2, .vocab = 0 };
    const v0 = try sc.exactTopKVerify(.{ .k = 4, .max_suspects = 0 }, none, empty, &scratch);
    try t.expect(v0.identical and !v0.fallback_full_scan and v0.count == 0 and v0.evaluated_rows == 0);
    const zeros: [5]f32 = @splat(0);
    var residual: [5]f32 = undefined;
    var norm: [5]f32 = undefined;
    try t.expectEqual(@as(usize, 0), try cert.certify(&.{}, &.{}, 0, &residual, &norm));
    const flat = sc.Matrix{ .weights = &.{}, .dim = 0, .vocab = 5 };
    const in = sc.Inputs{ .x = &.{}, .proxy_scores = &zeros, .residual = &residual, .norm = &norm };
    const got = try sc.certifiedTopK(.{ .k = 3, .max_suspects = 5 }, flat, in, &scratch);
    try t.expect(!got.fallback_full_scan and got.top.count == 3);
    for (got.top.slice(), 0..) |e, i| try t.expect(e.token == i and @as(u32, @bitCast(e.score)) == 0);
    const wide = try sc.exactTopKVerify(.{ .k = 16, .max_suspects = 5 }, flat, in, &scratch);
    try t.expect(wide.identical and wide.count == 5 and wide.pruned_rows == 0);
    try t.expectError(error.BadK, sc.screen(.{ .k = 0, .max_suspects = 5 }, in, &scratch));
    try t.expectError(error.BadK, sc.screen(.{ .k = 65, .max_suspects = 5 }, in, &scratch));
    try t.expectError(error.BadK, sc.exactTopK(flat, &.{}, 65, .f32));
    try t.expectError(error.BadShape, sc.screen(.{ .k = 1, .max_suspects = 5 }, in, scratch[0..4]));
    _ = try sc.screen(.{ .k = 1, .max_suspects = 4 }, in, scratch[0..4]);
    var short = in;
    short.norm = norm[0..4];
    try t.expectError(error.BadShape, sc.screen(.{ .k = 1, .max_suspects = 5 }, short, &scratch));
    try t.expectError(error.BadShape, sc.certifiedTopK(.{ .k = 1, .max_suspects = 5 }, flat, empty, &scratch));
    try t.expectError(error.BadShape, sc.exactTopK(.{ .weights = &.{1}, .dim = 2, .vocab = 1 }, &x, 1, .f32));
    try t.expectError(error.BadShape, cert.certify(&.{1}, &.{}, 1, residual[0..1], norm[0..1]));
}
