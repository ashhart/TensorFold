//! Uniform-score attention stress: exact integer FP32 sums, with reduced accumulators replayed independently.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;
const chunk = 512;
const max_chunks = 8;

/// A chunk sums to 128; its absolute terms sum to 1,048,704, below 2^24 in every FP32 order.
pub fn value(key: usize) f32 {
    return switch ((key % chunk) / 128) {
        0 => 4096,
        1 => 1,
        2 => -4096,
        else => 0,
    };
}

const Stats = struct { numerator: f64, mass: f64, magnitude: f64, maximum: f64 };

fn expectedCount(p: anytype) usize {
    const one = p.shape.rows * p.shape.n;
    return if (p.entry.fused) one * chunk else p.nch * one * (chunk + 2);
}

fn validate(p: anytype, len: usize) !void {
    if (p.fill != .stress) return error.StressReferenceOnly;
    if (p.shape.k == 0 or p.shape.k > 2048 or p.shape.k % chunk != 0) return error.StressGeometry;
    if (p.nch == 0 or p.nch > max_chunks or p.shape.rows == 0 or p.shape.rows > 4) return error.StressGeometry;
    if (len != expectedCount(p)) return error.StressLayout;
}

// Dense rows see keys through pos+r; sparse stress rows list exactly 0..w-1. Split pages are global 2*c+rank.
fn partial(p: anytype, local_chunk: usize, row: usize, acc: c.Accum, order: g.Order) Stats {
    const global_chunk = if (p.entry.family == .split)
        2 * local_chunk + @as(usize, @intCast(p.split_rank))
    else
        local_chunk;
    const first = global_chunk * chunk;
    const visible = p.shape.k + if (p.entry.sparse) @as(usize, 0) else row;
    const n = if (first < visible) @min(chunk, visible - first) else 0;
    var terms: [chunk]f64 = undefined;
    var ones: [chunk]f64 = undefined;
    var magnitude: f64 = 0;
    for (0..n) |i| {
        terms[i] = value(first + i);
        ones[i] = 1;
        magnitude += @abs(terms[i]);
    }
    return .{
        .numerator = rows.sumIn(acc, order, terms[0..n]),
        .mass = rows.sumIn(acc, order, ones[0..n]),
        .magnitude = magnitude,
        .maximum = if (n == 0) -std.math.inf(f64) else 0,
    };
}

fn writePartial(p: anytype, local_chunk: usize, row: usize, stat: Stats, out: []f64, mag: ?[]f64) void {
    const count = p.nch * p.shape.rows * p.shape.n;
    for (0..p.shape.n) |head| {
        const i = (local_chunk * p.shape.rows + row) * p.shape.n + head;
        @memset(out[i * chunk ..][0..chunk], stat.numerator);
        out[count * chunk + i] = stat.maximum;
        out[count * (chunk + 1) + i] = stat.mass;
        if (mag) |m| {
            @memset(m[i * chunk ..][0..chunk], stat.magnitude);
            m[count * chunk + i] = 0;
            m[count * (chunk + 1) + i] = stat.mass;
        }
    }
}

fn fill(p: anytype, acc: c.Accum, order: g.Order, out: []f64, mag: ?[]f64) !void {
    try validate(p, out.len);
    if (mag) |m| if (m.len != out.len) return error.StressLayout;
    for (0..p.shape.rows) |row| {
        var numerators: [max_chunks]f64 = undefined;
        var masses: [max_chunks]f64 = undefined;
        var magnitude: f64 = 0;
        for (0..p.nch) |ch| {
            const stat = partial(p, ch, row, acc, order);
            if (!p.entry.fused) {
                writePartial(p, ch, row, stat, out, mag);
                continue;
            }
            numerators[ch] = stat.numerator;
            masses[ch] = stat.mass;
            magnitude += stat.magnitude;
        }
        if (!p.entry.fused) continue;
        const numerator = rows.sumIn(acc, order, numerators[0..p.nch]);
        const mass = rows.sumIn(acc, order, masses[0..p.nch]);
        if (mass == 0) return error.StressEmpty;
        // All maxima are zero, so the chunk merge's scale is exactly 1. Round only the final average.
        const answer = c.fromBf16(c.toBf16(@floatCast(numerator / mass)));
        const first = row * p.shape.n * chunk;
        const len = p.shape.n * chunk;
        @memset(out[first..][0..len], answer);
        if (mag) |m| @memset(m[first..][0..len], magnitude / mass);
    }
}

/// Independent integer oracle only for the uniform stress panel; other gates retain exact predecessor checks.
pub fn reference(p: anytype, want: []f64, mag: []f64) !void {
    return fill(p, .none, .sequential, want, mag);
}

/// Replay each chunk's numerator/mass, then their merge, with every addition rounded to the chosen accumulator.
pub fn simulate(p: anytype, acc: c.Accum, order: g.Order, out: []f64) !void {
    return fill(p, acc, order, out, null);
}

fn zero(_: c.Shape) usize {
    return 0;
}

fn meanSpec() c.Spec {
    return .{
        .name = "GLM6251 uniform-score mean",
        .accum = .f32,
        .depth = zero,
        .out = .bf16,
        .served = &.{.{ .rows = 1, .n = 1, .k = chunk }},
    };
}

// This panel contains no GPU object; its fields are the geometry consumed by the real probe's stress oracle.
const Panel = struct {
    shape: c.Shape = .{ .rows = 1, .n = 1, .k = chunk },
    fill: g.Fill = .stress,
    nch: usize = 1,
    split_rank: c_int = 0,
    entry: struct {
        family: enum { glm, split } = .glm,
        sparse: bool = true,
        fused: bool = false,
    } = .{},
};

fn meanMiss(sum: f64) f64 {
    if (!std.math.isFinite(sum)) return std.math.inf(f64);
    const got = c.fromBf16(c.toBf16(@floatCast(sum / chunk)));
    return @abs(got - 0.25) / c.boundExact(meanSpec(), 0.25);
}

test "GLM6251 stress: all FP32 orders are exact and each reduced order misses the BF16 mean by over 100x" {
    const t = std.testing;
    var terms: [chunk]f64 = undefined;
    var magnitude: f64 = 0;
    for (&terms, 0..) |*term, key| {
        term.* = value(key);
        magnitude += @abs(term.*);
        try t.expectEqual(term.*, c.fromBf16(c.toBf16(@floatCast(term.*))));
    }
    try t.expectEqual(@as(f64, 1048704), magnitude);
    try t.expect(magnitude < 0x1p24);
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        try t.expectEqual(@as(f64, 128), rows.sumIn(.f32, order, &terms));
        for ([_]c.Accum{ .f16, .bf16 }) |acc| try t.expect(meanMiss(rows.sumIn(acc, order, &terms)) >= 100);
    }
}

test "GLM6251 stress: raw partial layout includes independent exact numerator, maximum and mass" {
    const t = std.testing;
    var p: Panel = .{};
    var want: [chunk + 2]f64 = undefined;
    var mag: [chunk + 2]f64 = undefined;
    var got: [chunk + 2]f64 = undefined;
    try reference(&p, &want, &mag);
    for (want[0..chunk]) |v| try t.expectEqual(@as(f64, 128), v);
    try t.expectEqual(@as(f64, 0), want[chunk]);
    try t.expectEqual(@as(f64, 512), want[chunk + 1]);
    for (mag[0..chunk]) |v| try t.expectEqual(@as(f64, 1048704), v);
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        try simulate(&p, .f32, order, &got);
        try t.expectEqualSlices(f64, &want, &got);
    }
    p.fill = .random;
    try t.expectError(error.StressReferenceOnly, reference(&p, &want, &mag));
}

test "GLM6251 stress: fused simulation reduces chunks before its single BF16 store" {
    const t = std.testing;
    var p: Panel = .{ .shape = .{ .rows = 1, .n = 1, .k = 2048 }, .nch = 4 };
    p.entry.fused = true;
    var want: [chunk]f64 = undefined;
    var mag: [chunk]f64 = undefined;
    var got: [chunk]f64 = undefined;
    try reference(&p, &want, &mag);
    for (want) |v| try t.expectEqual(@as(f64, 0.25), v);
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        try simulate(&p, .f32, order, &got);
        try t.expectEqualSlices(f64, &want, &got);
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            try simulate(&p, acc, order, &got);
            const miss = if (std.math.isFinite(got[0]))
                @abs(got[0] - want[0]) / c.boundExact(meanSpec(), want[0])
            else
                std.math.inf(f64);
            try t.expect(miss >= 100);
        }
    }
}

test "GLM6251 stress: dense tail chunks and split-rank chunks use their actual visible key range" {
    const t = std.testing;
    var p: Panel = .{ .shape = .{ .rows = 4, .n = 1, .k = 2048 }, .nch = 5 };
    p.entry.sparse = false;
    const empty = partial(&p, 4, 0, .none, .sequential);
    try t.expectEqual(@as(f64, 0), empty.numerator);
    try t.expectEqual(-std.math.inf(f64), empty.maximum);
    try t.expectEqual(@as(f64, 0), empty.mass);
    const tail = partial(&p, 4, 3, .none, .sequential);
    try t.expectEqual(@as(f64, 3 * 4096), tail.numerator);
    try t.expectEqual(@as(f64, 3), tail.mass);
    p.entry.family = .split;
    p.entry.sparse = true;
    p.split_rank = 1;
    p.nch = 2;
    const split = partial(&p, 1, 0, .none, .sequential);
    try t.expectEqual(@as(f64, 128), split.numerator);
    try t.expectEqual(@as(f64, 512), split.mass);
}
