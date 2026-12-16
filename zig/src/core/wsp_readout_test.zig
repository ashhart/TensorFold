//! Host tests for core WSP readout_only taps: f64 parity, untouched hidden rows, the null no-op and refusals.
const std = @import("std");
const wsp = @import("lanes").wsp;
const wr = @import("wsp_readout.zig");
const t = std.testing;

const modes = [_]wr.Mode{ .dot, .cosine, .projection };

fn descriptor(mode: wr.Mode, layer: u32, probes: []const wsp.Probe) wr.Descriptor {
    return .{ .readout_only = true, .mode = mode, .readout = .{ .layer = layer, .probes = probes } };
}

/// The plain f64 formula each mode states, written out apart from the accumulator under test.
fn reference(mode: wr.Mode, row: []const f32, p: wsp.Probe) f64 {
    var dot: f64 = p.bias;
    for (row, p.weights) |x, w| dot += @as(f64, x) * @as(f64, w);
    var ww: f64 = 0;
    for (p.weights) |w| ww += @as(f64, w) * @as(f64, w);
    var xx: f64 = 0;
    for (row) |x| xx += @as(f64, x) * @as(f64, x);
    return switch (mode) {
        .dot => dot,
        .projection => dot / @sqrt(ww),
        .cosine => std.math.clamp(dot / (@sqrt(ww) * @sqrt(xx)), -1, 1),
    };
}

/// A function's parameter type, to show rows are only ever taken as const slices.
fn param(comptime f: anytype, comptime i: usize) type {
    return @typeInfo(@TypeOf(f)).@"fn".param_types[i].?;
}

fn widened(bits: []const u16, out: []f32) []f32 {
    for (bits, out[0..bits.len]) |b, *x| x.* = @bitCast(@as(u32, b) << 16);
    return out[0..bits.len];
}

/// Normal values scaled by 2^-20 to 2^20, so sums mix magnitudes and cancel.
fn fill(rng: std.Random, values: []f32) void {
    for (values) |*v| v.* = std.math.ldexp(rng.floatNorm(f32), rng.intRangeAtMost(i32, -20, 20));
}

/// Feeds `row` in random channel chunks (empty ones included), then finishes into `out`.
fn chunked(rng: std.Random, acc: *wr.Accumulator, row: []const f32, out: []f64) !void {
    var at: usize = 0;
    while (at < row.len) {
        const n = rng.intRangeAtMost(usize, 0, @min(row.len - at, 97));
        try acc.feed(row[at .. at + n]);
        at += n;
    }
    try acc.finish(out);
}

test "WSP core: a descriptor must be readout_only and admitted against the engine's depth and width" {
    const w4 = [_]f32{ 3, 4, 0, 0 };
    const zero = [_]f32{ 0, 0, 0, 0 };
    const biased = [_]wsp.Probe{.{ .weights = &w4, .bias = 0.5 }};
    var steer = descriptor(.dot, 1, &biased);
    steer.readout_only = false;
    try t.expectError(error.WspNotReadoutOnly, wr.Plan.init(steer, 4, 4));
    try t.expectError(error.WspLayer, wr.Plan.init(descriptor(.dot, 4, &biased), 4, 4));
    try t.expectError(error.WspLayer, wr.Plan.init(descriptor(.dot, wsp.max_layers, &biased), wsp.max_layers + 1, 4));
    try t.expectError(error.WspProbeWidth, wr.Plan.init(descriptor(.dot, 1, &biased), 4, 8));
    try t.expectError(error.WspProbeCount, wr.Plan.init(descriptor(.dot, 1, &.{}), 4, 4));
    const nan = [_]f32{ 1, std.math.nan(f32), 0, 0 };
    try t.expectError(error.WspNonFiniteProbe, wr.Plan.init(descriptor(.dot, 1, &.{.{ .weights = &nan }}), 4, 4));
    const p = try wr.Plan.init(descriptor(.dot, 1, &biased), 4, 4);
    try t.expectEqual(@as(f64, 5), p.norms[0]);
    try t.expectEqual(@as(u32, 4), p.width);
    _ = try wr.Plan.init(descriptor(.dot, 0, &.{.{ .weights = &zero, .bias = 2 }}), 4, 4);
    for ([_]wr.Mode{ .cosine, .projection }) |mode| {
        try t.expectError(error.WspBiasMode, wr.Plan.init(descriptor(mode, 1, &biased), 4, 4));
        try t.expectError(error.WspZeroProbe, wr.Plan.init(descriptor(mode, 1, &.{ .{ .weights = &w4 }, .{ .weights = &zero } }), 4, 4));
        _ = try wr.Plan.init(descriptor(mode, 1, &.{.{ .weights = &w4 }}), 4, 4);
    }
}

test "WSP core: every mode matches the f64 reference bit for bit, whole or in any chunk split" {
    var prng = std.Random.DefaultPrng.init(0x7698);
    const rng = prng.random();
    for ([_]usize{ 1, 3, 64, 257, 4096 }) |width| {
        var row_buf: [4096]f32 = undefined;
        var weight_buf: [wsp.max_probes][4096]f32 = undefined;
        var probes: [wsp.max_probes]wsp.Probe = undefined;
        const row = row_buf[0..width];
        fill(rng, row);
        for (&probes, &weight_buf) |*p, *w| {
            fill(rng, w[0..width]);
            p.* = .{ .weights = w[0..width] };
        }
        for (modes) |mode| {
            for (&probes) |*p| p.bias = if (mode == .dot) rng.floatNorm(f32) else 0;
            const plan = try wr.Plan.init(descriptor(mode, 2, &probes), 3, @intCast(width));
            var whole: [wsp.max_probes]f64 = undefined;
            try wr.readRow(&plan, row, &whole);
            for (probes, whole) |p, v| try t.expectEqual(reference(mode, row, p), v);
            if (mode == .dot) for (probes, whole) |p, v| try t.expectEqual(try wsp.score(row, p), v);
            var acc = wr.Accumulator.init(&plan);
            for (0..4) |_| {
                var split: [wsp.max_probes]f64 = undefined;
                try chunked(rng, &acc, row, &split);
                try t.expectEqualSlices(f64, &whole, &split);
            }
        }
    }
}

test "WSP core: BF16 rows read as their exact f32 widening, matching wsp.scoreBf16 for dot" {
    var prng = std.Random.DefaultPrng.init(0xbf16);
    const rng = prng.random();
    var bits: [300]u16 = undefined;
    var wide: [300]f32 = undefined;
    var weights: [2][300]f32 = undefined;
    for (&bits) |*b| b.* = @truncate(@as(u32, @bitCast(rng.floatNorm(f32) * 64)) >> 16);
    for (&weights) |*w| fill(rng, w);
    const row = widened(&bits, &wide);
    for (modes) |mode| {
        const bias: f32 = if (mode == .dot) -0.75 else 0;
        const probes = [_]wsp.Probe{ .{ .weights = &weights[0], .bias = bias }, .{ .weights = &weights[1] } };
        const plan = try wr.Plan.init(descriptor(mode, 0, &probes), 1, bits.len);
        var out: [2]f64 = undefined;
        try wr.readRowBf16(&plan, &bits, &out);
        for (probes, out) |p, v| try t.expectEqual(reference(mode, row, p), v);
        if (mode == .dot) for (probes, out) |p, v| try t.expectEqual(try wsp.scoreBf16(&bits, p), v);
        var acc = wr.Accumulator.init(&plan);
        try acc.feedBf16(bits[0..100]);
        try acc.feed(row[100..101]);
        try acc.feedBf16(bits[101..]);
        var mixed: [2]f64 = undefined;
        try acc.finish(&mixed);
        try t.expectEqualSlices(f64, &out, &mixed);
    }
}

test "WSP core: cosine and projection give their closed forms on exact rows" {
    const w = [_]f32{ 3, 4 };
    const probes = [_]wsp.Probe{.{ .weights = &w }};
    const cos = try wr.Plan.init(descriptor(.cosine, 0, &probes), 1, 2);
    const proj = try wr.Plan.init(descriptor(.projection, 0, &probes), 1, 2);
    const cases = [_]struct { row: [2]f32, cos: f64, proj: f64 }{
        .{ .row = .{ 6, 8 }, .cos = 1, .proj = 10 },
        .{ .row = .{ -6, -8 }, .cos = -1, .proj = -10 },
        .{ .row = .{ -4, 3 }, .cos = 0, .proj = 0 },
        .{ .row = .{ 5, 0 }, .cos = 0.6, .proj = 3 },
    };
    for (cases) |c| {
        var out: [1]f64 = undefined;
        try wr.readRow(&cos, &c.row, &out);
        try t.expectEqual(c.cos, out[0]);
        try wr.readRow(&proj, &c.row, &out);
        try t.expectEqual(c.proj, out[0]);
    }
    var prng = std.Random.DefaultPrng.init(1);
    var same: [513]f32 = undefined;
    fill(prng.random(), &same);
    const self = try wr.Plan.init(descriptor(.cosine, 0, &.{.{ .weights = &same }}), 1, same.len);
    var scaled: [513]f32 = undefined;
    for (&scaled, same) |*s, x| s.* = -x;
    var out: [1]f64 = undefined;
    try wr.readRow(&self, &same, &out);
    try t.expect(out[0] <= 1 and out[0] > 1 - 0x1p-40);
    try wr.readRow(&self, &scaled, &out);
    try t.expect(out[0] >= -1 and out[0] < -1 + 0x1p-40);
}

test "WSP core: f64 values stay within the rounding bound of an f128 reference" {
    var prng = std.Random.DefaultPrng.init(0xf128);
    const rng = prng.random();
    const u: f128 = 0x1p-53;
    for ([_]usize{ 2, 31, 1024 }) |width| {
        var row_buf: [1024]f32 = undefined;
        var w_buf: [1024]f32 = undefined;
        const row = row_buf[0..width];
        const weights = w_buf[0..width];
        fill(rng, row);
        fill(rng, weights);
        var dot: f128 = 0;
        var mag: f128 = 0;
        var ww: f128 = 0;
        var xx: f128 = 0;
        for (row, weights) |x, w| {
            const term = @as(f128, x) * @as(f128, w);
            dot += term;
            mag += @abs(term);
            ww += @as(f128, w) * @as(f128, w);
            xx += @as(f128, x) * @as(f128, x);
        }
        const n: f128 = @floatFromInt(width + 4);
        const probes = [_]wsp.Probe{.{ .weights = weights }};
        const want = [_]f128{ dot, dot / (@sqrt(ww) * @sqrt(xx)), dot / @sqrt(ww) };
        const tol = [_]f128{ n * u * mag, 3 * n * u * mag / (@sqrt(ww) * @sqrt(xx)), 2 * n * u * mag / @sqrt(ww) };
        for (modes, want, tol) |mode, ref, bound| {
            const plan = try wr.Plan.init(descriptor(mode, 0, &probes), 1, @intCast(width));
            var out: [1]f64 = undefined;
            try wr.readRow(&plan, row, &out);
            try t.expect(@abs(@as(f128, out[0]) - ref) <= bound);
        }
    }
}

test "WSP core: reading never writes the hidden row or past it" {
    try t.expect(param(wr.readRow, 1) == []const f32);
    try t.expect(param(wr.readRowBf16, 1) == []const u16);
    try t.expect(param(wr.Accumulator.feed, 1) == []const f32);
    try t.expect(param(wr.Accumulator.feedBf16, 1) == []const u16);
    try t.expect(param(wr.tap, 4) == []const f32);
    try t.expect(param(wr.tapBf16, 4) == []const u16);
    var prng = std.Random.DefaultPrng.init(0xc0de);
    const rng = prng.random();
    var buf: [8 + 200 + 8]f32 = undefined;
    fill(rng, &buf);
    const row = buf[8 .. 8 + 200];
    var bf_buf: [8 + 200 + 8]u16 = undefined;
    for (&bf_buf, buf) |*b, x| b.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    const bf_row = bf_buf[8 .. 8 + 200];
    const before = buf;
    const bf_before = bf_buf;
    var weights: [3][200]f32 = undefined;
    for (&weights) |*w| fill(rng, w);
    const probes = [_]wsp.Probe{ .{ .weights = &weights[0] }, .{ .weights = &weights[1] }, .{ .weights = &weights[2] } };
    var slots: [16]wr.Reading = undefined;
    var sink = try wr.Sink.init(&slots);
    for (modes) |mode| {
        const plan = try wr.Plan.init(descriptor(mode, 5, &probes), 6, 200);
        var out: [3]f64 = undefined;
        try wr.readRow(&plan, row, &out);
        try wr.readRowBf16(&plan, bf_row, &out);
        var acc = wr.Accumulator.init(&plan);
        try chunked(rng, &acc, row, &out);
        try wr.tap(&plan, &sink, 0, 5, row);
        try wr.tapBf16(&plan, &sink, 0, 5, bf_row);
        try t.expectError(error.WspProbeWidth, wr.readRow(&plan, buf[0..201], &out));
    }
    try t.expectEqual(@as(u64, 18), sink.pushed);
    try t.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&buf));
    try t.expectEqualSlices(u8, std.mem.asBytes(&bf_before), std.mem.asBytes(&bf_buf));
}

test "WSP core: a null plan or another layer reads nothing and records nothing" {
    try t.expectEqual(@as(usize, @sizeOf(usize)), @sizeOf(?*const wr.Plan));
    var slots: [4]wr.Reading = undefined;
    @memset(std.mem.asBytes(&slots), 0xa5);
    const slot_bytes = std.mem.asBytes(&slots).*;
    var sink = try wr.Sink.init(&slots);
    const bad = [_]f32{ std.math.nan(f32), std.math.inf(f32), 1 };
    const bad_bf = [_]u16{ 0x7fc0, 0x7f80 };
    try wr.tap(null, &sink, 7, 0, &bad);
    try wr.tapBf16(null, &sink, 7, 0, &bad_bf);
    try wr.tap(null, &sink, 7, 0, &.{});
    const w = [_]f32{ 1, 2 };
    const plan = try wr.Plan.init(descriptor(.dot, 3, &.{.{ .weights = &w }}), 4, 2);
    try wr.tap(&plan, &sink, 7, 2, &bad);
    try wr.tapBf16(&plan, &sink, 7, 0, &bad_bf);
    try t.expectEqual(@as(u64, 0), sink.pushed);
    try t.expectEqual(@as(usize, 0), sink.len);
    try t.expectEqualSlices(u8, &slot_bytes, std.mem.asBytes(&slots));
}

test "WSP core: bad rows are refused and leave the accumulator and sink as they were" {
    const w = [_]f32{ 1, 2, 3, 4 };
    const probes = [_]wsp.Probe{ .{ .weights = &w }, .{ .weights = &.{ 0, 0, 0, 1 } } };
    const plan = try wr.Plan.init(descriptor(.cosine, 1, &probes), 2, 4);
    var acc = wr.Accumulator.init(&plan);
    try acc.feed(&.{ 1, 2 });
    const kept = acc;
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try t.expectError(error.WspNonFiniteRow, acc.feed(&.{ 3, bad }));
        try t.expectEqual(kept, acc);
    }
    for ([_]u16{ 0x7fc0, 0x7f80, 0xff80, 0xffff }) |bad| {
        try t.expectError(error.WspNonFiniteRow, acc.feedBf16(&.{ 0x4040, bad }));
        try t.expectEqual(kept, acc);
    }
    try t.expectError(error.WspProbeWidth, acc.feed(&.{ 3, 4, 5 }));
    try t.expectEqual(kept, acc);
    var out: [2]f64 = undefined;
    try t.expectError(error.WspShortRow, acc.finish(&out));
    try t.expectEqual(kept, acc);
    try acc.feed(&.{ 3, 4 });
    var short: [1]f64 = undefined;
    try t.expectError(error.WspOutput, acc.finish(&short));
    try acc.finish(&out);
    try t.expectApproxEqAbs(@as(f64, 1), out[0], 0x1p-50);
    try t.expectEqual(@as(u32, 0), acc.at);
    try acc.feed(&.{ 0, 0, 0, 0 });
    try t.expectError(error.WspZeroRow, acc.finish(&out));
    try t.expectEqual(@as(u32, 0), acc.at);
    try t.expectEqual(@as(f64, 0), acc.row_squares);
    var slots: [8]wr.Reading = undefined;
    var sink = try wr.Sink.init(&slots);
    try wr.tap(&plan, &sink, 0, 1, &.{ 1, 2, 3, 4 });
    try t.expectError(error.WspNonFiniteRow, wr.tap(&plan, &sink, 1, 1, &.{ 1, 2, 3, std.math.nan(f32) }));
    try t.expectError(error.WspZeroRow, wr.tap(&plan, &sink, 1, 1, &.{ 0, 0, 0, 0 }));
    try t.expectError(error.WspProbeWidth, wr.tap(&plan, &sink, 1, 1, &.{ 1, 2, 3 }));
    try t.expectError(error.WspProbeWidth, wr.tapBf16(&plan, &sink, 1, 1, &.{ 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0 }));
    try t.expectEqual(@as(u64, 2), sink.pushed);
    try t.expectEqual(@as(u64, 0), sink.get(1).?.token);
    var none: [0]wr.Reading = .{};
    try t.expectError(error.WspSinkCapacity, wr.Sink.init(&none));
}

test "WSP core: the sink is a bounded ring that keeps the newest readings and reads one layer in order" {
    var slots: [5]wr.Reading = undefined;
    var sink = try wr.Sink.init(&slots);
    for (0..12) |i| sink.push(.{ .token = i, .layer = @intCast(i % 3), .probe = 0, .mode = .dot, .value = @floatFromInt(i) });
    try t.expectEqual(@as(usize, 5), sink.len);
    try t.expectEqual(@as(u64, 12), sink.pushed);
    try t.expectEqual(@as(u64, 7), sink.dropped());
    for (0..5) |i| try t.expectEqual(@as(u64, 7 + i), sink.get(i).?.token);
    try t.expectEqual(@as(?wr.Reading, null), sink.get(5));
    var layer: [5]wr.Reading = undefined;
    try t.expectEqual(@as(usize, 2), sink.layerReadings(1, &layer));
    try t.expectEqual(@as(u64, 7), layer[0].token);
    try t.expectEqual(@as(u64, 10), layer[1].token);
    try t.expectEqual(@as(usize, 1), sink.layerReadings(2, layer[0..1]));
    try t.expectEqual(@as(u64, 8), layer[0].token);
    try t.expectEqual(@as(usize, 0), sink.layerReadings(9, &layer));
    sink.clear();
    try t.expectEqual(@as(usize, 0), sink.len);
    try t.expectEqual(@as(?wr.Reading, null), sink.get(0));
    try t.expectEqual(@as(u64, 12), sink.pushed);
    try t.expectEqual(@as(u64, 7), sink.dropped());
    const w = [_][2]f32{ .{ 1, 0 }, .{ 0, 1 }, .{ 1, 1 } };
    const probes = [_]wsp.Probe{ .{ .weights = &w[0], .bias = 1 }, .{ .weights = &w[1] }, .{ .weights = &w[2] } };
    const plan = try wr.Plan.init(descriptor(.dot, 2, &probes), 3, 2);
    var tapped: [7]wr.Reading = undefined;
    var ring = try wr.Sink.init(&tapped);
    for (0..4) |tok| for (0..3) |l| try wr.tap(&plan, &ring, tok, @intCast(l), &.{ @floatFromInt(tok), 2 });
    try t.expectEqual(@as(u64, 12), ring.pushed);
    try t.expectEqual(@as(usize, 7), ring.len);
    for (0..7) |i| {
        const r = ring.get(i).?;
        const n = 5 + i;
        var want: [3]f64 = undefined;
        try wr.readRow(&plan, &.{ @floatFromInt(n / 3), 2 }, &want);
        try t.expectEqual(wr.Reading{ .token = n / 3, .layer = 2, .probe = @intCast(n % 3), .mode = .dot, .value = want[n % 3] }, r);
    }
}

fn expectCounts(sink: *const wr.Sink, pushed: u64, dropped: u64, len: usize) !void {
    try t.expectEqual(pushed, sink.pushed);
    try t.expectEqual(dropped, sink.dropped());
    try t.expectEqual(len, sink.len);
}

test "WSP core: clear keeps the lifetime counts, and dropped counts only full-ring overwrites" {
    var slots: [2]wr.Reading = undefined;
    var sink = try wr.Sink.init(&slots);
    const r = wr.Reading{ .token = 0, .layer = 0, .probe = 0, .mode = .dot, .value = 1 };
    sink.push(r);
    try expectCounts(&sink, 1, 0, 1);
    sink.clear();
    try expectCounts(&sink, 1, 0, 0);
    for (1..3) |tok| sink.push(.{ .token = tok, .layer = 0, .probe = 0, .mode = .dot, .value = 1 });
    try expectCounts(&sink, 3, 0, 2);
    sink.push(.{ .token = 3, .layer = 0, .probe = 0, .mode = .dot, .value = 1 });
    try expectCounts(&sink, 4, 1, 2);
    try t.expectEqual(@as(u64, 2), sink.get(0).?.token);
    try t.expectEqual(@as(u64, 3), sink.get(1).?.token);
    sink.clear();
    try expectCounts(&sink, 4, 1, 0);
    try t.expectEqual(@as(?wr.Reading, null), sink.get(0));
    sink.push(r);
    try expectCounts(&sink, 5, 1, 1);
    try t.expectEqual(r, sink.get(0).?);
}
