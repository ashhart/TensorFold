//! Qwen4 Metal PLE: every BF16 rounding goes through q4_bf16, whose bits are IEEE nearest-even on any GPU.
const std = @import("std");
const t = std.testing;
const ple = @import("metal_ple.zig");
const controls = @import("ple_control_source.zig");
const cfg = @import("config.zig");

const gate_file = @embedFile("../../../kernels/metal/flashnext/q4_ple_gate_6b4b48a5b2338042.metal");
const conv_file = @embedFile("../../../kernels/metal/flashnext/q4_ple_conv_f30f7bbf4be76b4e.metal");

/// The Metal helper's integer steps on the host, one line each as rounding_helper spells them.
fn helperBits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn bf16Value(h: u16) f64 {
    const v: f32 = @bitCast(@as(u32, h) << 16);
    return v;
}

/// IEEE 754 nearest-even to BF16 by exact binary64 distances: an independent reference, not the helper's carry trick.
fn nearestEven(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lo: u16 = @truncate(u >> 16);
    if ((u & 0xffff) == 0) return lo;
    const hi = lo + 1;
    const sign: f64 = if (u >> 31 != 0) -1 else 1;
    // past the largest finite BF16 the upper neighbour is infinity, at 2^128 for the halfway test
    const hi_value: f64 = if ((hi & 0x7f80) == 0x7f80) sign * 0x1p128 else bf16Value(hi);
    const below = @abs(@as(f64, x) - bf16Value(lo));
    const above = @abs(hi_value - @as(f64, x));
    if (below < above) return lo;
    if (above < below) return hi;
    return if (lo & 1 == 0) lo else hi;
}

fn expectSame(x: f32) !void {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) {
        const h = helperBits(x);
        try t.expectEqual(@as(u16, @truncate(u >> 16)) | 0x40, h);
        try t.expect(std.math.isNan(bf16Value(h)));
        return;
    }
    try t.expectEqual(nearestEven(x), helperBits(x));
}

test "Qwen4 PLE BF16 rounding: q4_bf16's integer steps are IEEE nearest-even for every float class" {
    try t.expectEqualStrings(
        \\inline bfloat q4_bf16(float x) {
        \\  const uint u = as_type<uint>(x);
        \\  if ((u & 0x7fffffffu) > 0x7f800000u) return as_type<bfloat>(uint16_t((u >> 16) | 0x40u));
        \\  return as_type<bfloat>(uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16));
        \\}
        \\
    , ple.rounding_helper);
    // every BF16 pattern with the low halves that decide rounding: exact, just below, at and just past the tie
    const lows = [_]u32{ 0x0000, 0x0001, 0x3fff, 0x7fff, 0x8000, 0x8001, 0xc000, 0xffff };
    for (0..0x10000) |high| for (lows) |low| try expectSame(@bitCast(@as(u32, @intCast(high)) << 16 | low));
    var prng = std.Random.DefaultPrng.init(0x7371);
    for (0..1 << 20) |_| try expectSame(@bitCast(prng.random().int(u32)));
    // the sigmoid's and gate's own values at ties: 1 + 2^-8 rounds to 1, 1 + 3 * 2^-8 up to 1 + 2^-6
    try t.expectEqual(@as(u16, 0x3f80), helperBits(1.0 + 0x1p-8));
    try t.expectEqual(@as(u16, 0x3f82), helperBits(1.0 + 3 * 0x1p-8));
    try t.expectEqual(@as(u16, 0x7f80), helperBits(std.math.floatMax(f32)));
    try t.expectEqual(@as(u16, 0x0002), helperBits(0x1p-133 * 1.5));
}

fn config(a: std.mem.Allocator, hidden: usize, streams: usize) !cfg.Config {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    c.hidden = hidden;
    c.streams = streams;
    c.ple_conv = 4;
    c.ngram = 3;
    return c;
}

/// `explicit` without its helper and with q4_bf16 spelled back: byte for byte `implicit`, and no implicit cast left.
fn expectOnlyRoundingSpelled(a: std.mem.Allocator, explicit: []const u8, implicit: []const u8, helpers: usize) !void {
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, explicit, "bfloat("));
    try t.expectEqual(helpers, std.mem.count(u8, explicit, ple.rounding_helper));
    try t.expect(std.mem.count(u8, implicit, "bfloat(") > 0);
    try t.expectEqual(std.mem.count(u8, implicit, "bfloat("), std.mem.count(u8, explicit, "q4_bf16(") - helpers);
    const bare = try std.mem.replaceOwned(u8, a, explicit, ple.rounding_helper, "");
    defer a.free(bare);
    const back = try std.mem.replaceOwned(u8, a, bare, "q4_bf16(", "bfloat(");
    defer a.free(back);
    try t.expectEqualStrings(implicit, back);
}

test "Qwen4 PLE BF16 rounding: gate, convolution, direct and batched bodies change only their rounding spelling" {
    const a = t.allocator;
    for ([_][2]usize{ .{ 256, 2 }, .{ 2560, 4 }, .{ 5120, 4 } }) |shape| {
        var c = try config(a, shape[0], shape[1]);
        defer c.deinit();
        const production = try ple.source(a, &c);
        defer a.free(production);
        const implicit = try ple.fromImplicit(a, &c, gate_file, conv_file);
        defer a.free(implicit);
        try expectOnlyRoundingSpelled(a, production, implicit, 1);
        // the gate's ten roundings (ple.gated's store among them) after the sigmoid's own, then the convolution's four
        const gate_at = std.mem.indexOf(u8, production, "[[kernel]] void qwen4_ple_gate(").?;
        const conv_at = std.mem.indexOf(u8, production, "[[kernel]] void qwen4_ple_conv(").?;
        try t.expect(gate_at < conv_at);
        try t.expectEqual(@as(usize, 10), std.mem.count(u8, production[gate_at..conv_at], "q4_bf16("));
        try t.expectEqual(@as(usize, 4), std.mem.count(u8, production[conv_at..], "q4_bf16("));
        try t.expect(std.mem.indexOf(u8, production, "GATED[size_t(r) * W + e] = q4_bf16(v[i]);") != null);
        try t.expect(std.mem.indexOf(u8, production, "inline float bsig(float x) { return float(q4_bf16(") != null);
        try t.expect(std.mem.indexOf(u8, production, ple.rounding_helper).? < std.mem.indexOf(u8, production, "inline float bsig(").?);
        const batch = try ple.batchSource(a, &c);
        defer a.free(batch);
        const body = try ple.batchBodyImplicit(a, &c);
        defer a.free(body);
        const prelude = "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n";
        const batch_implicit = try std.mem.concat(a, u8, &.{ prelude, body });
        defer a.free(batch_implicit);
        try expectOnlyRoundingSpelled(a, batch, batch_implicit, 1);
        // the production library appends the batch body to the gate library: one helper serves all four kernels
        const explicit_body = try ple.batchBody(a, &c);
        defer a.free(explicit_body);
        const loaded = try std.mem.concat(a, u8, &.{ production, "\n", explicit_body });
        defer a.free(loaded);
        const loaded_implicit = try std.mem.concat(a, u8, &.{ implicit, "\n", body });
        defer a.free(loaded_implicit);
        try expectOnlyRoundingSpelled(a, loaded, loaded_implicit, 1);
        for ([_][]const u8{ "qwen4_ple_gate(", "qwen4_ple_conv(", "qwen4_ple_conv_direct(", "qwen4_ple_conv_batch(" }) |kernel| try t.expectEqual(@as(usize, 1), std.mem.count(u8, loaded, kernel));
        // fault controls still find their stores and wrap the explicit rounding; production keeps none of them
        for (std.enums.values(controls.Control)) |control| {
            const text = try controls.metal(a, production, control);
            defer a.free(text);
            try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, ple.rounding_helper));
            if (control == .production) try t.expectEqualStrings(production, text);
            if (control == .nan) try t.expect(std.mem.indexOf(u8, text, "bfloat(qwen4_ple_control(float(q4_bf16(v[i])), 0));") != null);
        }
    }
}

test "Qwen4 PLE BF16 rounding: a source already explicit or without a cast is refused, not spelled twice" {
    const a = t.allocator;
    try t.expectError(error.Qwen4PleRounding, ple.explicitRounding(a, "float y = x;"));
    try t.expectError(error.Qwen4PleRounding, ple.explicitRounding(a, "float y = float(q4_bf16(x)) + float(bfloat(z));"));
    const one = try ple.explicitRounding(a, "H[at] = bfloat(float(H[at]) + float(bfloat(g)));");
    defer a.free(one);
    try t.expectEqualStrings("H[at] = q4_bf16(float(H[at]) + float(q4_bf16(g)));", one);
}
