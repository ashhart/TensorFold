//! Weight-space probe (WSP) readout_only contract: read-only linear probes on one layer's hidden rows; null is off.
const std = @import("std");

/// The most probes one request may carry.
pub const max_probes = 8;
/// The widest hidden row a probe may span.
pub const max_width = 16384;
/// Tapped layers are below this bound; an engine also checks its own depth.
pub const max_layers = 1024;

/// One linear probe: a weight per hidden channel and a bias, scored as bias + sum(weights[i] * row[i]).
pub const Probe = struct {
    weights: []const f32,
    bias: f32 = 0,
};

/// One request's readout: its probes read `layer`'s hidden row of each token; it never writes or steers the row.
pub const Readout = struct {
    layer: u32,
    probes: []const Probe,

    /// Shape rules every readout holds before any engine sees it: 1 to max_probes probes of one finite width.
    pub fn validate(r: Readout) !void {
        if (r.layer >= max_layers) return error.WspLayer;
        if (r.probes.len == 0 or r.probes.len > max_probes) return error.WspProbeCount;
        const width = r.probes[0].weights.len;
        if (width == 0 or width > max_width) return error.WspProbeWidth;
        for (r.probes) |p| {
            if (p.weights.len != width) return error.WspProbeWidth;
            if (!std.math.isFinite(p.bias)) return error.WspNonFiniteProbe;
            for (p.weights) |w| if (!std.math.isFinite(w)) return error.WspNonFiniteProbe;
        }
    }

    /// An engine's admission: the tapped layer exists and every probe spans exactly its hidden width.
    pub fn check(r: Readout, layers: u32, hidden: u32) !void {
        try r.validate();
        if (r.layer >= layers) return error.WspLayer;
        if (r.probes[0].weights.len != hidden) return error.WspProbeWidth;
    }
};

/// Whether a request taps anything: null is the default path, with no readout work at all.
pub fn active(r: ?*const Readout) bool {
    return r != null;
}

/// The host reference score: f32 products are exact in f64, summed in channel order, so one row has one answer.
pub fn score(row: []const f32, p: Probe) !f64 {
    if (row.len != p.weights.len) return error.WspProbeWidth;
    var sum: f64 = p.bias;
    for (row, p.weights) |x, w| {
        if (!std.math.isFinite(x)) return error.WspNonFiniteRow;
        sum += @as(f64, x) * @as(f64, w);
    }
    return sum;
}

/// The same score over a BF16 row as engines keep it; each BF16 value widens to f32 exactly.
pub fn scoreBf16(row: []const u16, p: Probe) !f64 {
    if (row.len != p.weights.len) return error.WspProbeWidth;
    var sum: f64 = p.bias;
    for (row, p.weights) |bits, w| {
        const x: f32 = @bitCast(@as(u32, bits) << 16);
        if (!std.math.isFinite(x)) return error.WspNonFiniteRow;
        sum += @as(f64, x) * @as(f64, w);
    }
    return sum;
}

/// Every probe's score of one row into `out` (one per probe), reading the row and never writing it.
pub fn read(r: Readout, row: []const f32, out: []f64) !void {
    if (out.len != r.probes.len) return error.WspOutput;
    for (r.probes, out) |p, *o| o.* = try score(row, p);
}

const t = std.testing;

test "WSP readout: validation bounds layer, probe count, width and finiteness" {
    const w4 = [_]f32{ 1, 2, 3, 4 };
    const w3 = [_]f32{ 1, 2, 3 };
    const nan = [_]f32{ 1, std.math.nan(f32), 3, 4 };
    const ok = [_]Probe{ .{ .weights = &w4 }, .{ .weights = &w4, .bias = -1 } };
    try (Readout{ .layer = 0, .probes = &ok }).validate();
    try (Readout{ .layer = max_layers - 1, .probes = &ok }).validate();
    try t.expectError(error.WspLayer, (Readout{ .layer = max_layers, .probes = &ok }).validate());
    try t.expectError(error.WspProbeCount, (Readout{ .layer = 0, .probes = &.{} }).validate());
    const many: [max_probes + 1]Probe = @splat(.{ .weights = &w4 });
    try (Readout{ .layer = 0, .probes = many[0..max_probes] }).validate();
    try t.expectError(error.WspProbeCount, (Readout{ .layer = 0, .probes = &many }).validate());
    try t.expectError(error.WspProbeWidth, (Readout{ .layer = 0, .probes = &.{ .{ .weights = &w4 }, .{ .weights = &w3 } } }).validate());
    try t.expectError(error.WspProbeWidth, (Readout{ .layer = 0, .probes = &.{.{ .weights = &.{} }} }).validate());
    const wide: [max_width + 1]f32 = @splat(0);
    try (Readout{ .layer = 0, .probes = &.{.{ .weights = wide[0..max_width] }} }).validate();
    try t.expectError(error.WspProbeWidth, (Readout{ .layer = 0, .probes = &.{.{ .weights = &wide }} }).validate());
    try t.expectError(error.WspNonFiniteProbe, (Readout{ .layer = 0, .probes = &.{.{ .weights = &nan }} }).validate());
    try t.expectError(error.WspNonFiniteProbe, (Readout{ .layer = 0, .probes = &.{.{ .weights = &w4, .bias = std.math.inf(f32) }} }).validate());
}

test "WSP readout: an engine admits only its own depth and hidden width" {
    const w4 = [_]f32{ 1, 2, 3, 4 };
    const r = Readout{ .layer = 5, .probes = &.{.{ .weights = &w4 }} };
    try r.check(6, 4);
    try t.expectError(error.WspLayer, r.check(5, 4));
    try t.expectError(error.WspProbeWidth, r.check(6, 8));
    try t.expect(!active(null) and active(&r));
}

test "WSP readout: scores are exact for dyadic rows, ordered sums, and refuse width or nonfinite rows" {
    const p = Probe{ .weights = &.{ 0.5, -2, 0x1p-20, 3 }, .bias = 0.25 };
    try t.expectEqual(@as(f64, 0.25 + 0.5 * 4 - 2 * 1.5 + 0x1p-20 * 0x1p20 + 3 * -1), try score(&.{ 4, 1.5, 0x1p20, -1 }, p));
    const big = Probe{ .weights = &.{ 0x1p127, 0x1p127 } };
    try t.expectEqual(@as(f64, 0x1p255), try score(&.{ 0x1p127, 0x1p127 }, big)); // f64 holds what f32 products would overflow
    try t.expectEqual(@as(f64, 0x1p-298), try score(&.{0x1p-149}, .{ .weights = &.{0x1p-149} })); // and subnormal products
    try t.expectError(error.WspProbeWidth, score(&.{ 1, 2, 3 }, p));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| try t.expectError(error.WspNonFiniteRow, score(&.{ 1, bad, 0, 0 }, p));
    var rng = std.Random.DefaultPrng.init(0x5eed);
    var row: [257]f32 = undefined;
    var weights: [257]f32 = undefined;
    for (&row, &weights) |*x, *w| {
        x.* = rng.random().floatNorm(f32);
        w.* = rng.random().floatNorm(f32);
    }
    var want: f64 = 0.5;
    for (row, weights) |x, w| want += @as(f64, x) * @as(f64, w);
    try t.expectEqual(want, try score(&row, .{ .weights = &weights, .bias = 0.5 }));
}

test "WSP readout: BF16 rows score as their exact f32 widening, and read leaves the row untouched" {
    const p = Probe{ .weights = &.{ 1, -1, 0.5 } };
    const bf = [_]u16{ 0x3f80, 0xc000, 0x4040 }; // 1, -2, 3
    try t.expectEqual(try score(&.{ 1, -2, 3 }, p), try scoreBf16(&bf, p));
    try t.expectError(error.WspNonFiniteRow, scoreBf16(&.{ 0x3f80, 0x7f80, 0 }, p));
    try t.expectError(error.WspNonFiniteRow, scoreBf16(&.{ 0x3f80, 0x7fc1, 0 }, p));
    const r = Readout{ .layer = 0, .probes = &.{ p, .{ .weights = &.{ 0, 0, 1 }, .bias = 1 } } };
    const row = [_]f32{ 1, -2, 3 };
    const before = row;
    var out: [2]f64 = undefined;
    try read(r, &row, &out);
    try t.expectEqualSlices(f64, &.{ 4.5, 4 }, &out);
    try t.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&row));
    var short: [1]f64 = undefined;
    try t.expectError(error.WspOutput, read(r, &row, &short));
}
