//! Fused epilogues against the unfused graph's buffers: every bf16 input, edges, split-K order and drift controls.
const std = @import("std");
const bf16_round = @import("bf16_round.zig");
const ep = @import("fused_epilogue.zig");
const testing = std.testing;
const host = ep.host;
const nan: u16 = 0x7fc0;
const inf: u16 = 0x7f80;
const neg_inf: u16 = 0xff80;

fn h(f: f32) u16 {
    return bf16_round.bits(f);
}

fn v(x: u16) f32 {
    return bf16_round.value(x);
}

/// Every bf16 bit pattern, in order.
fn allBits(gpa: std.mem.Allocator) ![]u16 {
    const out = try gpa.alloc(u16, 1 << 16);
    for (out, 0..) |*x, i| x.* = @intCast(i);
    return out;
}

/// A random fp32 accumulator: any bit pattern half the time, else a value near the bf16 grid or an edge class.
fn randomAcc(r: std.Random) f32 {
    const big = std.math.inf(f32);
    const edges = [_]f32{ 0, -0.0, big, -big, std.math.nan(f32), 0x1p-149, -0x1p-126, 0x1.FEp127 };
    return switch (r.uintLessThan(u8, 4)) {
        0, 1 => @bitCast(r.int(u32)),
        2 => (r.floatNorm(f32) * 40) + @as(f32, @floatFromInt(r.intRangeAtMost(i32, -2, 2))) * 0x1p-9,
        else => edges[r.uintLessThan(usize, edges.len)],
    };
}

test "fused epilogue: softcap on every bf16 input matches the unfused kernel bit for bit at every cap" {
    const gpa = testing.allocator;
    const xs = try allBits(gpa);
    defer gpa.free(xs);
    const want = try gpa.alloc(u16, xs.len);
    defer gpa.free(want);
    for ([_]f32{ 30, 50, 1, 0.5, 7.3, 1e-3, 0x1p-140, 3e38 }) |cap| {
        const s = try ep.Softcap.init(cap);
        @memcpy(want, xs);
        ep.graphSoftcap(host, want, s);
        for (xs, want) |x, w| try testing.expectEqual(w, ep.store(host, .{ .direct = v(x) }, .{ .softcap = s }));
    }
}

test "fused epilogue: softcap's edge classes keep the unfused bits" {
    const s = try ep.Softcap.init(30);
    const cases = [_]struct { u16, u16 }{
        .{ inf, h(30) },
        .{ neg_inf, h(-30) },
        .{ 0x0000, 0x0000 },
        .{ 0x8000, 0x8000 },
        .{ 0x0001, 0x0000 },
        .{ 0x8001, 0x8000 },
        .{ 0x7f7f, h(30) },
        .{ h(1), h(1) },
    };
    for (cases) |c| try testing.expectEqual(c[1], ep.store(host, .{ .direct = v(c[0]) }, .{ .softcap = s }));
    try testing.expect(std.math.isNan(v(ep.store(host, .{ .direct = v(nan) }, .{ .softcap = s }))));
    try testing.expect(std.math.isNan(v(ep.store(host, .{ .direct = std.math.nan(f32) }, .{ .softcap = s }))));
    const bad_caps = [_]f32{ 0, -1, -0.0, std.math.inf(f32), std.math.nan(f32) };
    for (bad_caps) |cap| try testing.expectError(error.BadCap, ep.Softcap.init(cap));
}

test "fused epilogue: random split-K partials reduce, round and post once like the sum kernel then the softcap kernel" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xe9109e);
    const r = prng.random();
    const n = 4096;
    const parts_max = 8;
    const accs = try gpa.alloc(f32, n * parts_max);
    defer gpa.free(accs);
    var want: [n]u16 = undefined;
    var gathered: [parts_max]f32 = undefined;
    const s = try ep.Softcap.init(30);
    for (0..64) |round| {
        const parts = 1 + round % parts_max;
        for (accs[0 .. n * parts]) |*a| a.* = randomAcc(r);
        try ep.graphSplitSum(accs[0 .. n * parts], parts, &want);
        for (0..n) |i| {
            for (gathered[0..parts], 0..) |*g, p| g.* = accs[i + p * n];
            try testing.expectEqual(want[i], ep.store(host, .{ .split = gathered[0..parts] }, .none));
        }
        ep.graphSoftcap(host, &want, s);
        for (0..n) |i| {
            for (gathered[0..parts], 0..) |*g, p| g.* = accs[i + p * n];
            try testing.expectEqual(want[i], ep.store(host, .{ .split = gathered[0..parts] }, .{ .softcap = s }));
        }
        try ep.graphStore(accs[0..n], &want);
        ep.graphSoftcap(host, &want, s);
        for (accs[0..n], want) |a, w| try testing.expectEqual(w, ep.store(host, .{ .direct = a }, .{ .softcap = s }));
    }
    try testing.expectError(error.PartsMismatch, ep.graphSplitSum(accs[0..10], 0, want[0..0]));
    try testing.expectError(error.PartsMismatch, ep.graphSplitSum(accs[0..10], 3, want[0..3]));
    try testing.expectError(error.RowsLengthMismatch, ep.graphStore(accs[0..3], want[0..4]));
}

test "fused epilogue: the split sum starts at +0, so all minus-zero partials store +0 while a direct -0 stays -0" {
    const s = try ep.Softcap.init(30);
    const parts = [_]f32{ -0.0, -0.0, -0.0 };
    var got: [1]u16 = undefined;
    try ep.graphSplitSum(&parts, 3, &got);
    try testing.expectEqual(@as(u16, 0x0000), got[0]);
    try testing.expectEqual(@as(u16, 0x0000), ep.store(host, .{ .split = &parts }, .{ .softcap = s }));
    try testing.expectEqual(@as(u16, 0x8000), ep.store(host, .{ .direct = -0.0 }, .{ .softcap = s }));
    try testing.expectEqual(@as(u16, 0x0000), ep.store(host, .{ .split = &.{} }, .none));
}

var tanh_calls: usize = 0;

fn countedTanh(x: f32) f32 {
    tanh_calls += 1;
    return std.math.tanh(x);
}

test "fused epilogue: split-K count never changes an exact sum's output, and the post-op runs once per element" {
    const counted: ep.Math = .{ .tanh = countedTanh, .exp = host.exp };
    const s = try ep.Softcap.init(30);
    var prng = std.Random.DefaultPrng.init(0x5917);
    const r = prng.random();
    var k: [256]f32 = undefined;
    var parts: [8]f32 = undefined;
    for (0..2000) |_| {
        for (&k) |*x| x.* = @floatFromInt(r.intRangeAtMost(i32, -4096, 4096));
        var whole: f32 = 0;
        for (k) |x| whole += x;
        const once = ep.store(host, .{ .direct = whole }, .{ .softcap = s });
        for (1..9) |split| {
            for (parts[0..split], 0..) |*p, j| {
                p.* = 0;
                for (k[j * k.len / split .. (j + 1) * k.len / split]) |x| p.* += x;
            }
            tanh_calls = 0;
            const got = ep.store(counted, .{ .split = parts[0..split] }, .{ .softcap = s });
            try testing.expectEqual(@as(usize, 1), tanh_calls);
            if (whole != 0) try testing.expectEqual(once, got);
        }
    }
}

const gate_lims = [_]f32{ 7, 7.01, 10, 0.25, 0x1p-120 };

/// Specials and clamp neighbours for one limit: zeros, the limit and its bf16 neighbours both ways, NaN and infinities.
fn partners(lim: f32) [16]u16 {
    const l = h(lim);
    const m: u16 = 0x8000;
    return .{ 0, m, l, l + 1, l - 1, l | m, (l + 1) | m, (l - 1) | m, nan, inf, neg_inf, h(1), h(-1), h(0.5), 1, 0x7f7f };
}

test "fused epilogue: clamped SwiGLU over every bf16 gate and every bf16 up matches the unfused kernel bit for bit" {
    const gpa = testing.allocator;
    const xs = try allBits(gpa);
    defer gpa.free(xs);
    const width = xs.len;
    const gu = try gpa.alloc(u16, 2 * width);
    defer gpa.free(gu);
    const act = try gpa.alloc(u16, width);
    defer gpa.free(act);
    for (gate_lims) |limit| {
        const s = try ep.Swiglu.init(limit);
        for (partners(limit)) |other| for ([_]bool{ false, true }) |gate_sweeps| {
            @memcpy(gu[if (gate_sweeps) 0 else width..][0..width], xs);
            @memset(gu[if (gate_sweeps) width else 0..][0..width], other);
            try ep.graphSwiglu(host, gu, width, act, s);
            for (xs, act) |x, w| {
                const g = if (gate_sweeps) x else other;
                const u = if (gate_sweeps) other else x;
                try testing.expectEqual(w, ep.storeGlu(host, .{ .direct = v(g) }, .{ .direct = v(u) }, s));
            }
        };
    }
}

test "fused epilogue: SwiGLU clamp edges, NaN and infinities follow fmin and fmax as the kernel does" {
    const s = try ep.Swiglu.init(7.01);
    try testing.expectEqual(@as(f32, 7), s.lim);
    const l = h(7);
    for ([_]u16{ h(1), h(-3), 0x8000, h(20), neg_inf }) |up| {
        const at = s.apply(host, l, up);
        try testing.expectEqual(at, s.apply(host, l + 1, up));
        try testing.expectEqual(at, s.apply(host, inf, up));
        try testing.expectEqual(at, s.apply(host, nan, up));
        try testing.expectEqual(s.apply(host, h(2), h(-7)), s.apply(host, h(2), nan));
        try testing.expectEqual(s.apply(host, h(2), h(-7)), s.apply(host, h(2), neg_inf));
        try testing.expectEqual(s.apply(host, h(2), h(7)), s.apply(host, h(2), inf));
    }
    try testing.expect(s.apply(host, l - 1, h(1)) != s.apply(host, l, h(1)));
    try testing.expect(std.math.isNan(v(s.apply(host, neg_inf, h(1)))));
    try testing.expectEqual(@as(u16, 0x8000), s.apply(host, 0x8000, h(1)));
    try testing.expectEqual(@as(u16, 0x0000), s.apply(host, 0x8000, h(-1)));
    const bad_limits = [_]f32{ 0, -1, std.math.nan(f32), std.math.inf(f32), 0x1p-140, 3.4e38 };
    for (bad_limits) |limit| try testing.expectError(error.BadLimit, ep.Swiglu.init(limit));
    var act: [2]u16 = undefined;
    try testing.expectError(error.RowsLengthMismatch, ep.graphSwiglu(host, &.{ 1, 2, 3 }, 1, &act, s));
    try testing.expectError(error.RowsLengthMismatch, ep.graphSwiglu(host, &.{ 1, 2, 3, 4 }, 0, &act, s));
    try testing.expectError(error.RowsLengthMismatch, ep.graphSwiglu(host, &.{ 1, 2, 3, 4 }, 2, act[0..1], s));
}

fn coarseTanh(x: f32) f32 {
    return std.math.clamp(x - x * x * x / 3, -1, 1);
}

fn coarseExp(x: f32) f32 {
    return 1 + x + x * x / 2;
}

test "fused epilogue: the contract holds for any primitives the backend computes, not only Zig's" {
    const coarse: ep.Math = .{ .tanh = coarseTanh, .exp = coarseExp };
    const gpa = testing.allocator;
    const xs = try allBits(gpa);
    defer gpa.free(xs);
    const want = try gpa.dupe(u16, xs);
    defer gpa.free(want);
    const s = try ep.Softcap.init(30);
    ep.graphSoftcap(coarse, want, s);
    for (xs, want) |x, w| try testing.expectEqual(w, ep.store(coarse, .{ .direct = v(x) }, .{ .softcap = s }));
    const g = try ep.Swiglu.init(7);
    const gu = try gpa.alloc(u16, 2 * xs.len);
    defer gpa.free(gu);
    @memcpy(gu[0..xs.len], xs);
    @memset(gu[xs.len..], h(1.5));
    try ep.graphSwiglu(coarse, gu, xs.len, want, g);
    for (xs, want) |x, w| try testing.expectEqual(w, ep.storeGlu(coarse, .{ .direct = v(x) }, .{ .direct = 1.5 }, g));
}

test "fused epilogue: firstMismatch reports the first differing bits and treats NaNs alike" {
    try testing.expectEqual(@as(?usize, null), ep.firstMismatch(&.{ 1, nan, 3 }, &.{ 1, 0x7fff, 3 }));
    try testing.expectEqual(@as(?usize, 1), ep.firstMismatch(&.{ 1, 0x0000, 3 }, &.{ 1, 0x8000, 3 }));
    try testing.expectEqual(@as(?usize, 2), ep.firstMismatch(&.{ 1, 2, 3 }, &.{ 1, 2 }));
}

/// Drifted fusions a shader could plausibly ship; each must lose bits somewhere against the unfused graph.
const Drift = struct {
    fn fp32Softcap(x: f32, s: ep.Softcap) u16 {
        return h(s.cap * std.math.tanh(x / s.cap));
    }

    fn softcapEachPart(parts: []const f32, s: ep.Softcap) u16 {
        var sum: f32 = 0;
        for (parts) |p| sum += v(s.apply(host, h(p)));
        return h(sum);
    }

    fn softcapTwice(x: f32, s: ep.Softcap) u16 {
        return s.apply(host, s.apply(host, h(x)));
    }

    fn pairwise(parts: []const f32) u16 {
        return h((parts[0] + parts[1]) + (parts[2] + parts[3]));
    }

    fn fromFirst(parts: []const f32) u16 {
        var s = parts[0];
        for (parts[1..]) |p| s += p;
        return h(s);
    }

    fn swigluRawLimit(gate: u16, up: u16, limit: f32) u16 {
        const g = @min(v(gate), limit);
        const u = std.math.clamp(v(up), -limit, limit);
        const e = h(@exp(@abs(g)));
        const y = v(h(1 / v(h(1 + v(e)))));
        const sig = if (g < 0) y else v(h(1 - y));
        return h(v(h(g * sig)) * u);
    }

    fn swigluFp32Sigmoid(gate: u16, up: u16, s: ep.Swiglu) u16 {
        const g = @min(v(gate), s.lim);
        const u = std.math.clamp(v(up), -s.lim, s.lim);
        return h(v(h(g / (1 + @exp(-g)))) * u);
    }
};

test "fused epilogue: every drifted fusion is caught against the unfused graph" {
    const gpa = testing.allocator;
    const xs = try allBits(gpa);
    defer gpa.free(xs);
    const want = try gpa.dupe(u16, xs);
    defer gpa.free(want);
    const got = try gpa.alloc(u16, xs.len);
    defer gpa.free(got);
    const s = try ep.Softcap.init(30);
    ep.graphSoftcap(host, want, s);
    for (got, xs) |*o, x| o.* = Drift.fp32Softcap(v(x), s);
    try testing.expect(ep.firstMismatch(want, got) != null);
    for (got, xs) |*o, x| o.* = Drift.softcapTwice(v(x), s);
    try testing.expect(ep.firstMismatch(want, got) != null);

    const halves = [_]f32{ 20, 25 };
    var one: [1]u16 = undefined;
    try ep.graphSplitSum(&halves, 2, &one);
    ep.graphSoftcap(host, &one, s);
    try testing.expect(one[0] != Drift.softcapEachPart(&halves, s));
    try testing.expectEqual(one[0], ep.store(host, .{ .split = &halves }, .{ .softcap = s }));

    const big = [_]f32{ 1e8, 1, -1e8, 1 };
    var four: [1]u16 = undefined;
    try ep.graphSplitSum(&big, 4, &four);
    try testing.expectEqual(h(1), four[0]);
    try testing.expectEqual(four[0], ep.store(host, .{ .split = &big }, .none));
    try testing.expect(Drift.pairwise(&big) != four[0]);
    const zeros = [_]f32{ -0.0, -0.0 };
    try ep.graphSplitSum(&zeros, 2, &one);
    try testing.expect(Drift.fromFirst(&zeros) != one[0]);

    const g = try ep.Swiglu.init(7.01);
    const gu = try gpa.alloc(u16, 2 * xs.len);
    defer gpa.free(gu);
    @memset(gu[0..xs.len], h(1.25));
    @memcpy(gu[xs.len..], xs);
    try ep.graphSwiglu(host, gu, xs.len, want, g);
    for (got, xs) |*o, x| o.* = Drift.swigluRawLimit(h(1.25), x, 7.01);
    try testing.expect(ep.firstMismatch(want, got) != null);
    @memcpy(gu[0..xs.len], xs);
    @memset(gu[xs.len..], h(1.25));
    try ep.graphSwiglu(host, gu, xs.len, want, g);
    for (got, xs) |*o, x| o.* = Drift.swigluFp32Sigmoid(x, h(1.25), g);
    try testing.expect(ep.firstMismatch(want, got) != null);
}

test "fused epilogue: NaNs of any sign and payload store the canonical NaN on both paths, whichever NaN the sum keeps" {
    const s = try ep.Softcap.init(30);
    const big = std.math.inf(f32);
    // 0xffb2b9c6 then 0x7fc00000 is the pair whose surviving NaN differed between Windows and Linux debug builds.
    const nans = [_]u32{ 0x7fc00000, 0xffc00000, 0xffb2b9c6, 0x7ffa7cf6, 0x7f800001, 0xff800001, 0x7fffffff, 0xffffffff };
    const others = [_]f32{ 0, -0.0, 1.5, -3e38, big, -big };
    var got: [1]u16 = undefined;
    for (nans) |a| for (nans) |b| for (others) |o| {
        const parts = [_]f32{ @bitCast(a), o, @bitCast(b) };
        try ep.graphSplitSum(&parts, 3, &got);
        try testing.expectEqual(ep.canonical_nan, got[0]);
        try testing.expectEqual(ep.canonical_nan, ep.store(host, .{ .split = &parts }, .none));
        try testing.expectEqual(ep.canonical_nan, ep.store(host, .{ .split = &parts }, .{ .softcap = s }));
        ep.graphSoftcap(host, &got, s);
        try testing.expectEqual(ep.canonical_nan, got[0]);
        const lim = try ep.Swiglu.init(7);
        const glu = ep.storeGlu(host, .{ .split = &parts }, .{ .direct = 1 }, lim);
        try testing.expectEqual(ep.storeGlu(host, .{ .direct = std.math.nan(f32) }, .{ .direct = 1 }, lim), glu);
    };
    for (0..1 << 16) |i| {
        const x: u16 = @intCast(i);
        if (!std.math.isNan(v(x))) continue;
        try testing.expectEqual(ep.canonical_nan, ep.store(host, .{ .direct = v(x) }, .none));
        try testing.expectEqual(ep.canonical_nan, ep.store(host, .{ .direct = v(x) }, .{ .softcap = s }));
        got[0] = x;
        ep.graphSoftcap(host, &got, s);
        try testing.expectEqual(ep.canonical_nan, got[0]);
    }
}

test "fused epilogue: infinities and overflow keep exact bits on both paths; only inf minus inf becomes the NaN" {
    const s = try ep.Softcap.init(30);
    const big = std.math.inf(f32);
    const max = std.math.floatMax(f32);
    const cases = [_]struct { [2]f32, u16, u16 }{
        .{ .{ big, 1 }, inf, h(30) },
        .{ .{ -big, -1 }, neg_inf, h(-30) },
        .{ .{ big, big }, inf, h(30) },
        .{ .{ max, max }, inf, h(30) },
        .{ .{ -max, -max }, neg_inf, h(-30) },
        .{ .{ max, -max }, 0x0000, 0x0000 },
        .{ .{ big, -big }, ep.canonical_nan, ep.canonical_nan },
        .{ .{ -big, big }, ep.canonical_nan, ep.canonical_nan },
    };
    var got: [1]u16 = undefined;
    for (cases) |c| {
        try ep.graphSplitSum(&c[0], 2, &got);
        try testing.expectEqual(c[1], got[0]);
        try testing.expectEqual(c[1], ep.store(host, .{ .split = &c[0] }, .none));
        ep.graphSoftcap(host, &got, s);
        try testing.expectEqual(c[2], got[0]);
        try testing.expectEqual(c[2], ep.store(host, .{ .split = &c[0] }, .{ .softcap = s }));
    }
}
