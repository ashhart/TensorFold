//! The HIP experts' host side: HIP-DOT-Q4 over loop_model.zig's decode and activation, as the device must give it.
const std = @import("std");
const lm = @import("inkling2_loop_model");
const bf = @import("bf16_round");
const core = @import("core");

const threads = core.contract.reference_threads;

/// Every NaN the kernels write (experts.hpp kNan).
pub const nan_bits: u16 = 0x7fc0;

/// The most routes a token the combine reference holds (hip_experts.zig max_topk).
pub const max_slots = 16;

/// The longest reduction the reference and the fills hold (hip_experts.zig max_k).
pub const max_k = 2304;

fn softcap(x: f32, cap: f32) f32 {
    return cap * std.math.tanh(x / cap);
}

/// softcap4(g) * sigmoid(g): loop_model.expertActivation's first product, with its f32 std.math.tanh and @exp.
pub fn gateFactor(g: f32) f32 {
    const sigmoid: f32 = 1 / (1 + @exp(-g));
    return softcap(g, 4) * sigmoid;
}

/// softcap25(u): expertActivation's last factor.
pub fn upFactor(u: f32) f32 {
    return softcap(u, 25);
}

/// A float64 reference value's bf16 bits as the kernels store it: NaN as nan_bits, else ties to even.
pub fn bits(v: f64) u16 {
    return if (std.math.isNan(v)) nan_bits else bf.bits(@floatCast(v));
}

/// HIP-DOT-Q4 before its bf16 round: input e to chain (e div 32) mod 4, @mulAdd from +0, (c0 + c1) + (c2 + c3).
pub fn q4Sum(w: []const f64, x: []const f64) f32 {
    std.debug.assert(w.len == x.len);
    var chain: [4]f32 = @splat(0);
    for (w, x, 0..) |a, b, e| {
        const c = &chain[(e / 32) % 4];
        c.* = @mulAdd(f32, @floatCast(a), @floatCast(b), c.*);
    }
    return (chain[0] + chain[1]) + (chain[2] + chain[3]);
}

/// HIP-DOT-Q4's output: q4Sum rounded once to bf16, ties to even (NaN stays NaN).
pub fn q4Dot(w: []const f64, x: []const f64) f64 {
    return lm.bf16(q4Sum(w, x));
}

/// The longest chain of roundings a HIP-DOT-Q4 output passes through at k inputs: chain 0's steps, then the join's two.
pub fn q4Depth(k: usize) usize {
    const chunks = std.math.divCeil(usize, k, 32) catch unreachable;
    return 32 * (std.math.divCeil(usize, chunks, 4) catch unreachable) + 2;
}

/// Two fp32 outputs agree: both NaN, or the same bits.
pub fn same32(x: f32, y: f32) bool {
    return (std.math.isNan(x) and std.math.isNan(y)) or @as(u32, @bitCast(x)) == @as(u32, @bitCast(y));
}

pub const Format = enum { nvfp4, mxfp8 };

/// Inputs a scale covers: NVFP4's E4M3 per 16, MXFP8's UE8M0 per 32.
pub fn group(f: Format) usize {
    return if (f == .nvfp4) 16 else 32;
}

/// An expert matrix as the checkpoint stores it: experts of `rows` rows over `k` inputs, the first with id `first`.
pub const Mat = struct {
    format: Format,
    rows: usize,
    k: usize,
    codes: []const u8,
    scales: []const u8,
    amax: []const f32 = &.{},
    den: f32 = 1,
    first: usize = 0,

    pub fn rowBytes(m: Mat) usize {
        return if (m.format == .nvfp4) m.k / 2 else m.k;
    }

    pub fn rowScales(m: Mat) usize {
        return m.k / group(m.format);
    }

    pub fn count(m: Mat) usize {
        return m.codes.len / (m.rows * m.rowBytes());
    }

    /// Row `row` of expert `id`, decoded by loop_model into `out` (k values).
    pub fn decode(m: Mat, id: usize, row: usize, out: []f64) !void {
        if (id < m.first or id - m.first >= m.count()) return error.ExpertNotHeld;
        const e = id - m.first;
        const at = e * m.rows + row;
        const codes = m.codes[at * m.rowBytes() ..][0..m.rowBytes()];
        const scales = m.scales[at * m.rowScales() ..][0..m.rowScales()];
        switch (m.format) {
            .nvfp4 => try lm.nvfp4ReferenceRow(codes, scales, m.amax[e], m.den, out),
            .mxfp8 => try lm.mxfp8ReferenceRow(codes, scales, out),
        }
    }
};

/// A gate/up or down call's host inputs: x rows (a token's for gate/up, a route's for down) and each route's id.
pub const Call = struct {
    mat: Mat,
    x: []const u16,
    ids: []const i32,
    n: usize,
    topk: usize,
    experts: usize,
    gate_up: bool,
};

/// Columns lo..hi of every route: rows decoded once a held expert, then each route of that expert's dots.
const Cols = struct {
    call: *const Call,
    xs: []const f64,
    out: []u16,
    lo: usize,
    hi: usize,
    err: ?anyerror = null,

    pub fn run(j: *Cols) void {
        j.work() catch |e| {
            j.err = e;
        };
    }

    fn work(j: *Cols) !void {
        const cl = j.call;
        const k = cl.mat.k;
        const per: usize = if (cl.gate_up) 2 else 1;
        var w: [2 * max_k]f64 = undefined;
        var dot: [2]f64 = undefined;
        for (0..cl.mat.count()) |e| {
            const id = cl.mat.first + e;
            for (j.lo..j.hi) |col| {
                var decoded = false;
                for (cl.ids, 0..) |r_id, r| {
                    if (r_id != @as(i32, @intCast(id))) continue;
                    if (!decoded) for (0..per) |p| try cl.mat.decode(id, per * col + p, w[p * k ..][0..k]);
                    decoded = true;
                    const row = if (cl.gate_up) r / cl.topk else r;
                    for (dot[0..per], 0..) |*d, p| d.* = q4Dot(w[p * k ..][0..k], j.xs[row * k ..][0..k]);
                    j.out[r * cl.n + col] = bits(if (cl.gate_up) lm.expertActivation(dot[0], dot[1]) else dot[0]);
                }
            }
        }
    }
};

/// The kernel's outputs [routes][n] under HIP-DOT-Q4: an id at or past `experts` gives a NaN row.
pub fn project(a: std.mem.Allocator, cl: Call, out: []u16) !void {
    const k = cl.mat.k;
    if (k > max_k or out.len != cl.ids.len * cl.n) return error.BadShape;
    const xs = try a.alloc(f64, cl.x.len);
    defer a.free(xs);
    for (xs, cl.x) |*v, h| v.* = bf.value(h);
    for (cl.ids, 0..) |id, r| {
        if (id < 0 or id >= cl.experts) {
            @memset(out[r * cl.n ..][0..cl.n], nan_bits);
        } else if (@as(usize, @intCast(id)) < cl.mat.first or @as(usize, @intCast(id)) - cl.mat.first >= cl.mat.count()) return error.ExpertNotHeld;
    }
    var jobs: [threads.maximum]Cols = undefined;
    const n_jobs = threads.count(threads.maximum, cl.n);
    for (jobs[0..n_jobs], 0..) |*j, i| j.* = .{ .call = &cl, .xs = xs, .out = out, .lo = cl.n * i / n_jobs, .hi = cl.n * (i + 1) / n_jobs };
    threads.run(Cols, jobs[0..n_jobs], .normal);
    for (jobs[0..n_jobs]) |j| if (j.err) |e| return e;
}

/// The combine's outputs [tokens][n] under loop_model.combineExperts; ids outside 0..experts are skipped.
pub fn combine(a: std.mem.Allocator, down: []const u16, ids: []const i32, weights: []const f32, n: usize, topk: usize, experts: usize, out: []u16) !void {
    if (topk == 0 or topk > max_slots) return error.BadShape;
    const tokens = ids.len / topk;
    if (out.len != tokens * n or down.len != ids.len * n or weights.len != ids.len) return error.BadShape;
    const vals = try a.alloc(f64, topk * n);
    defer a.free(vals);
    const sums = try a.alloc(f64, n);
    defer a.free(sums);
    var held: [max_slots]u32 = undefined;
    var ws: [max_slots]f64 = undefined;
    for (0..tokens) |t| {
        var m: usize = 0;
        for (0..topk) |s| {
            const id = ids[t * topk + s];
            if (id < 0 or id >= experts) continue;
            held[m] = @intCast(id);
            ws[m] = weights[t * topk + s];
            for (vals[m * n ..][0..n], down[(t * topk + s) * n ..][0..n]) |*v, h| v.* = bf.value(h);
            m += 1;
        }
        try lm.combineExperts(experts, held[0..m], ws[0..m], vals[0 .. m * n], n, sums);
        for (out[t * n ..][0..n], sums) |*o, v| o.* = bits(v);
    }
}

/// One output's dot as a simulated accumulator sums it: terms w[c] * x[c], summed in `order` (gate 4).
pub fn simDot(acc: core.contract.spec.Accum, order: core.contract.rows.Order, w: []const f64, x: []const f64, terms: []f64) f64 {
    for (terms, w, x) |*t, a, b| t.* = a * b;
    return core.contract.rows.sumIn(acc, order, terms);
}

/// Gate 4's columns: 2^p of w * (1 + 2^-p), 2^p + 1 of -w, one of +1, the rest 0, in a seeded order.
pub const Stress = enum(u8) { zero, plus, minus, one };

/// The stress's p for k inputs: 7 where its 257 large terms fit outside the last scale group, else the most that fit.
pub fn stressShift(k: usize) u3 {
    var p: u3 = 7;
    while (2 * (@as(usize, 1) << p) + 1 > k - 32) p -= 1;
    return p;
}

/// A plus column's input, 1 + 2^-p: its 2^p terms then sum to exactly the 2^p + 1 minus terms' magnitude.
pub fn stressPlus(k: usize) f32 {
    return 1 + std.math.ldexp(@as(f32, 1), -@as(i32, stressShift(k)));
}

pub fn stressColumns(k: usize, out: []Stress) void {
    @memset(out[0..k], .zero);
    // the +1 sits alone in the last scale group (its own scale); the large terms spread over the others
    out[k - 1] = .one;
    const plus = @as(usize, 1) << stressShift(k);
    var prng = std.Random.DefaultPrng.init(0x57e55);
    var placed: usize = 0;
    while (placed < 2 * plus + 1) {
        const c = prng.random().uintLessThan(usize, k - 32);
        if (out[c] != .zero) continue;
        out[c] = if (placed < plus) .plus else .minus;
        placed += 1;
    }
}

/// The stress terms' value: w = 1.5 * 2^16, so every large term overflows fp16 and is a multiple of 256.
pub const stress_w: f64 = 98304;

pub fn stressTerm(s: Stress, k: usize) f64 {
    return switch (s) {
        .zero => 0,
        .plus => stress_w * stressPlus(k),
        .minus => -stress_w,
        .one => 1,
    };
}

test "loop_model's activation is one fp32 product of the two factors, rounded once: all 65,536 g by 64 u, and back" {
    var prng = std.Random.DefaultPrng.init(0x1a2b);
    var samples: [64]u16 = undefined;
    for (&samples, 0..) |*s, i| s.* = if (i < 8) ([_]u16{ 0, 0x8000, 0x7f80, 0xff80, 0x7fc0, 0x3f80, 0xc120, 0x0001 })[i] else prng.random().int(u16);
    for (0..65536) |i| for (samples) |j| for ([_][2]u16{ .{ @intCast(i), j }, .{ j, @intCast(i) } }) |p| {
        const g = bf.value(p[0]);
        const u = bf.value(p[1]);
        const want = bits(lm.expertActivation(g, u));
        const got = if (std.math.isNan(gateFactor(g) * upFactor(u))) nan_bits else bf.bits(gateFactor(g) * upFactor(u));
        if (want != got) {
            std.debug.print("g 0x{x:0>4} u 0x{x:0>4}: loop_model 0x{x:0>4}, factors 0x{x:0>4}\n", .{ p[0], p[1], want, got });
            return error.TestUnexpectedResult;
        }
    };
}

test "the reference decodes MXFP8 scale 255 as 2^128 (code 0x30 is 2^127), where an fp32 2^(s - 127) overflows" {
    try std.testing.expectEqual(@as(f64, 0x1p127), lm.mxfp8ReferenceWeight(0x30, 255));
    try std.testing.expectEqual(@as(f64, 0x1p-133), lm.mxfp8ReferenceWeight(0x08, 0)); // bf16's least subnormal
    try std.testing.expectEqual(@as(f64, 0), lm.mxfp8ReferenceWeight(0x01, 0)); // 2^-136: under half that step
    const cuda_scale: f32 = @bitCast(@as(u32, 255) << 23); // modelopt.cu e8m0(255)
    try std.testing.expect(std.math.isInf(cuda_scale));
}

test "stress rows: fp32 sums are exact in every order, fp16 sums are not finite, bf16 sums miss by 100x" {
    const c = core.contract.spec;
    for ([_]usize{ 2304, 1152, 256 }) |k| {
        var cols: [max_k]Stress = undefined;
        stressColumns(k, &cols);
        var w: [max_k]f64 = undefined;
        var x: [max_k]f64 = undefined;
        var terms: [max_k]f64 = undefined;
        for (cols[0..k], w[0..k], x[0..k]) |s, *a, *b| {
            a.* = switch (s) {
                .zero => 0,
                .one => 1,
                else => stress_w,
            };
            b.* = switch (s) {
                .plus => stressPlus(k),
                .minus => -1,
                else => 1,
            };
            try std.testing.expectEqual(stressTerm(s, k), a.* * b.*);
        }
        const exact = simDot(.none, .sequential, w[0..k], x[0..k], terms[0..k]);
        try std.testing.expectEqual(@as(f64, 1), exact);
        const want_gu = lm.expertActivation(1, 1);
        for ([_]core.contract.rows.Order{ .sequential, .pairwise, .strided }) |o| {
            try std.testing.expectEqual(exact, simDot(.f32, o, w[0..k], x[0..k], terms[0..k]));
            try std.testing.expect(!std.math.isFinite(simDot(.f16, o, w[0..k], x[0..k], terms[0..k])));
            const b16 = simDot(.bf16, o, w[0..k], x[0..k], terms[0..k]);
            const allow_down = c.boundExact(.{ .name = "", .accum = .f32, .depth = undefined, .out = .bf16, .served = &.{} }, 1);
            try std.testing.expect(@abs(lm.bf16(b16) - 1) >= 100 * allow_down);
            const g = lm.bf16(b16);
            const allow_gu = c.boundExact(.{ .name = "", .accum = .f32, .depth = undefined, .out = .bf16, .served = &.{} }, want_gu);
            try std.testing.expect(@abs(lm.expertActivation(g, g) - want_gu) >= 100 * allow_gu);
        }
    }
}

test "the combine reference skips ids past its experts and sums by ascending id, not route order" {
    const a = std.testing.allocator;
    const w = [_]f32{ 0x1p24, 1, 5, -0x1p24 };
    const down = [_]u16{ bf.bits(1), bf.bits(1), bf.bits(1), bf.bits(1) };
    var out: [1]u16 = undefined;
    // ascending: -2^24 + 1 is exact, then + 2^24 gives 1; route order loses the 1 against 2^24 and gives 0
    try combine(a, &down, &[_]i32{ 7, 3, 128, 1 }, &w, 1, 4, 128, &out);
    try std.testing.expectEqual(bf.bits(1), out[0]);
    // at 16 experts, id 16 is skipped and id 15 summed: -2^24, 1, 2^24 and 5 by ascending id give 6
    try combine(a, &down, &[_]i32{ 7, 3, 16, 1 }, &w, 1, 4, 16, &out);
    try std.testing.expectEqual(bf.bits(1), out[0]);
    try combine(a, &down, &[_]i32{ 7, 3, 15, 1 }, &w, 1, 4, 16, &out);
    try std.testing.expectEqual(bf.bits(6), out[0]);
}

test "the stress keeps Mini's 128 and 129 large terms at 1,152 and 2,304 inputs, and fits 64 and 65 into 256" {
    try std.testing.expectEqual(@as(u3, 7), stressShift(2304));
    try std.testing.expectEqual(@as(u3, 7), stressShift(1152));
    try std.testing.expectEqual(@as(u3, 6), stressShift(256));
    try std.testing.expectEqual(@as(f32, 1 + 0x1p-6), stressPlus(256));
    for ([_][3]usize{ .{ 2304, 128, 129 }, .{ 256, 64, 65 } }) |want| {
        var cols: [max_k]Stress = undefined;
        stressColumns(want[0], &cols);
        var n: [4]usize = @splat(0);
        for (cols[0..want[0]]) |col| n[@backingInt(col)] += 1;
        try std.testing.expectEqual([4]usize{ want[0] - want[1] - want[2] - 1, want[1], want[2], 1 }, n);
        try std.testing.expectEqual(Stress.one, cols[want[0] - 1]);
        for (cols[want[0] - 32 .. want[0] - 1]) |col| try std.testing.expectEqual(Stress.zero, col);
    }
}

test {
    _ = @import("contract_inkling2_experts_order.zig");
}
