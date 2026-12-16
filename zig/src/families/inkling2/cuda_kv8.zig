//! Inkling 2 Mini `--kv-cache fp8` on CUDA: FP8 row format, cache layout and window admission, refused until served.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const fp8 = @import("core").quant.fp8;

pub const refused = "--kv-cache fp8: Inkling 2 Mini on CUDA keeps BF16 KV caches until its attention kernels read FP8 rows; serve without it";

/// The family's pre-open KV refusal: `--kv-cache fp8` alone, by name; an open without it is admitted as before.
pub fn refusal(o: anytype) ?[]const u8 {
    return if (o.kv8) refused else null;
}

/// The largest finite E4M3 value; codes 0x7f and 0xff are NaN and never written.
pub const max_code_value = 448;

/// The E4M3 code of finite `x`: nearest, ties to even, saturated to +-448 as the CUDA conversion with SATFINITE.
pub fn encode(x: f32) u8 {
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a: f64 = @min(@abs(@as(f64, x)), max_code_value);
    const e: i32 = if (a < 0x1p-6) -6 else std.math.frexp(a).exponent - 1;
    const step = std.math.ldexp(@as(f64, 1), e - 3);
    const v = even(a / step) * step;
    if (v < 0x1p-6) return sign | @as(u8, @intFromFloat(v * 512));
    const top = std.math.frexp(v).exponent - 1;
    const m: u8 = @intFromFloat((std.math.ldexp(v, -top) - 1) * 8);
    return sign | @as(u8, @intCast(top + 7)) << 3 | m;
}

/// y rounded to an integer, ties to even; exact for the power-of-two scaled values `encode` passes.
fn even(y: f64) f64 {
    const f = @floor(y);
    const d = y - f;
    if (d != 0.5) return if (d > 0.5) f + 1 else f;
    return if (@mod(f, 2) == 0) f else f + 1;
}

/// A stored code's exact value; NaN codes are refused.
pub fn decode(c: u8) !f32 {
    if (c & 0x7f == 0x7f) return error.InvalidKvCode;
    return @floatCast(fp8.e4m3(c));
}

/// One K or V head row as kv_fp8.cuh's finite-scale quantizer writes it, f32 operations in order; returns the scale.
pub fn quantRow(row: []const f32, codes: []u8) !f32 {
    try width(row.len);
    if (codes.len != row.len) return error.UnsupportedKvWidth;
    var amax: f32 = 0;
    for (row) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteKvRow;
        amax = @max(amax, @abs(x));
    }
    var inv: f32 = if (amax > 0) 448.0 / amax else 1;
    var scale: f32 = if (amax > 0) amax / 448.0 else 1;
    if (scale < 0x1p-126) {
        scale = 0x1p-126;
        inv = 1 / scale;
    }
    for (row, codes) |x, *c| c.* = encode(x * inv);
    return scale;
}

/// The attention read's input: each code's value times the row's scale, rounded once to f32.
pub fn dequantRow(codes: []const u8, scale: f32, out: []f32) !void {
    if (!std.math.isFinite(scale) or scale <= 0) return error.InvalidKvScale;
    if (out.len != codes.len) return error.UnsupportedKvWidth;
    for (codes, out) |c, *x| x.* = try decode(c) * scale;
}

/// Head widths the shared row quantizer takes: whole warps, at most one block of 1024.
pub fn width(dim: usize) !void {
    if (dim == 0 or dim % 32 != 0 or dim > 1024) return error.UnsupportedKvWidth;
}

/// One visit's K and V bytes: BF16 rows, or E4M3 codes plus one FP32 scale per token and KV head for each of K and V.
pub fn kvBytes(tokens: u32, heads: config.Heads, kv8: bool) !u64 {
    const rows = try std.math.mul(u64, 2 * @as(u64, tokens), heads.kv);
    if (!kv8) return std.math.mul(u64, rows, 2 * @as(u64, heads.dim));
    try width(heads.dim);
    return std.math.mul(u64, rows, @as(u64, heads.dim) + 4);
}

/// A stream's cache bytes with BF16 or FP8 KV rows beside the unchanged FP32 conv states, in loop.CacheLayout's rule.
pub fn bytes(c: *const config.Text, p: *const plan_.Plan, context: u32, kv8: bool) !u64 {
    if (context == 0 or context > c.max_context or p.n_visits != c.visitCount()) return error.BadLoopCache;
    const conv_values = 3 * (2 * @as(u64, c.local.kv * c.local.dim) + 2 * @as(u64, c.hidden));
    const rows: u32 = @intCast(@min(2048, context));
    var total: u64 = try std.math.mul(u64, p.n_visits, conv_values * 4);
    for (p.visits[0..p.n_visits]) |visit| {
        const layer = p.layers[visit.layer];
        const tokens = if (layer.kind == .global) std.mem.alignForward(u32, context, 64) else std.mem.alignForward(u32, c.window + rows - 1, 64);
        total = try std.math.add(u64, total, try kvBytes(tokens, layer.heads, kv8));
    }
    return total;
}

/// The longest context whose stream cache fits `room` bytes (0: none), searched over the model's whole window.
pub fn largestContext(c: *const config.Text, p: *const plan_.Plan, room: u64, kv8: bool) !u32 {
    var lo: u32 = 0;
    var hi: u32 = c.max_context;
    while (lo < hi) {
        const mid = hi - (hi - lo) / 2;
        if (try bytes(c, p, mid, kv8) <= room) lo = mid else hi = mid - 1;
    }
    return lo;
}

const t = std.testing;

fn mini(a: std.mem.Allocator) !struct { text: config.Text, plan: plan_.Plan } {
    var why: config.Why = .{};
    const c = try config.parse(a, @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    return .{ .text = c.text, .plan = try plan_.build(&c.text, &prec) };
}

test "Inkling 2 Mini kv8: every finite code round-trips, midpoints tie to even, the range saturates" {
    for (0..256) |i| {
        const c: u8 = @intCast(i);
        if (c & 0x7f == 0x7f) {
            try t.expectError(error.InvalidKvCode, decode(c));
            continue;
        }
        try t.expectEqual(c, encode(try decode(c)));
        if (c & 0x7f == 0x7e) continue;
        const lo = try decode(c);
        const hi = try decode(c + 1);
        const mid: f32 = @floatCast((@as(f64, lo) + @as(f64, hi)) / 2);
        try t.expectEqual(if (c & 1 == 0) c else c + 1, encode(mid));
        try t.expectEqual(c, encode(@floatCast(@as(f64, mid) - (@as(f64, hi) - @as(f64, lo)) / 8)));
    }
    try t.expectEqual(@as(u8, 0x7e), encode(464));
    try t.expectEqual(@as(u8, 0xfe), encode(-1e30));
    try t.expectEqual(@as(u8, 0x7e), encode(std.math.floatMax(f32)));
    try t.expectEqual(@as(u8, 0x00), encode(0x1p-11));
    try t.expectEqual(@as(u8, 0x01), encode(0x1p-10 + 0x1p-20));
    try t.expectEqual(@as(u8, 0x80), encode(-0.0));
    var rng = std.Random.DefaultPrng.init(0xe4e3);
    for (0..4096) |_| {
        const x = std.math.ldexp(rng.random().float(f32) * 2 - 1, rng.random().intRangeAtMost(i32, -12, 9));
        try t.expectEqual(@as(f64, @abs(fp8.toE4m3(x))), @abs(@as(f64, try decode(encode(x)))));
    }
}

test "Inkling 2 Mini kv8: rows quantize within half a code step and dequantize to the scaled codes" {
    var rng = std.Random.DefaultPrng.init(0x4ead);
    var row: [128]f32 = undefined;
    var codes: [128]u8 = undefined;
    var back: [128]f32 = undefined;
    for (0..64) |trial| {
        const spread = std.math.ldexp(@as(f32, 1), @as(i32, @intCast(trial % 48)) - 24);
        for (&row) |*x| x.* = (rng.random().float(f32) * 2 - 1) * spread;
        row[trial % row.len] = -spread;
        const scale = try quantRow(&row, &codes);
        try t.expectEqual(spread / 448.0, scale);
        try t.expectEqual(@as(u8, 0xfe), codes[trial % row.len]);
        try dequantRow(&codes, scale, &back);
        for (row, codes, back) |x, c, y| {
            try t.expect(c & 0x7f != 0x7f);
            try t.expectEqual((try decode(c)) * scale, y);
            try t.expect(@abs(y - x) <= @max(0x1p-4 * @abs(x), 0x1p-10 * scale) * (1 + 0x1p-20));
        }
    }
}

test "Inkling 2 Mini kv8: zero, tiny and huge rows keep finite scales; nonfinite rows, bad widths and NaN codes refuse" {
    var row: [64]f32 = @splat(0);
    var codes: [64]u8 = undefined;
    try t.expectEqual(@as(f32, 1), try quantRow(&row, &codes));
    for (codes) |c| try t.expectEqual(@as(u8, 0), c);
    row[3] = 0x1p-140;
    try t.expectEqual(@as(f32, 0x1p-126), try quantRow(&row, &codes));
    try t.expectEqual(@as(u8, 0), codes[3]);
    row[3] = std.math.floatMax(f32);
    const big = try quantRow(&row, &codes);
    try t.expect(std.math.isFinite(big) and codes[3] == 0x7e);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        row[7] = bad;
        try t.expectError(error.NonFiniteKvRow, quantRow(&row, &codes));
    }
    try t.expectError(error.UnsupportedKvWidth, quantRow(row[0..48], codes[0..48]));
    try t.expectError(error.UnsupportedKvWidth, quantRow(row[0..32], codes[0..31]));
    var wide: [1056]f32 = @splat(1);
    var wide_codes: [1056]u8 = undefined;
    _ = try quantRow(wide[0..1024], wide_codes[0..1024]);
    try t.expectError(error.UnsupportedKvWidth, quantRow(&wide, &wide_codes));
    var out: [2]f32 = undefined;
    try t.expectError(error.InvalidKvCode, dequantRow(&.{ 0x10, 0x7f }, 1, &out));
    try t.expectError(error.InvalidKvScale, dequantRow(&.{ 0x10, 0x11 }, 0, &out));
    try t.expectError(error.InvalidKvScale, dequantRow(&.{ 0x10, 0x11 }, std.math.inf(f32), &out));
}

test "Inkling 2 Mini kv8: BF16 bytes equal the served cache layout; FP8 rows hold a longer window in the same room" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    for ([_]u32{ 1, 63, 64, 2047, 2048, 2049, 4096, 131_072, 262_144, m.text.max_context }) |context| {
        if (context > m.text.max_context) continue;
        const served = try @import("loop.zig").CacheLayout.init(&m.text, &m.plan, context);
        try t.expectEqual(served.bytes, try bytes(&m.text, &m.plan, context, false));
        try t.expect(try bytes(&m.text, &m.plan, context, true) < served.bytes);
    }
    try t.expectError(error.BadLoopCache, bytes(&m.text, &m.plan, 0, true));
    try t.expectError(error.BadLoopCache, bytes(&m.text, &m.plan, m.text.max_context + 1, false));
    const want = @min(262_144, m.text.max_context);
    const room = try bytes(&m.text, &m.plan, want, false);
    const plain = try largestContext(&m.text, &m.plan, room, false);
    const narrow = try largestContext(&m.text, &m.plan, room, true);
    try t.expect(plain >= want and try bytes(&m.text, &m.plan, plain, false) <= room);
    if (plain < m.text.max_context) try t.expect(try bytes(&m.text, &m.plan, plain + 1, false) > room);
    try t.expect(narrow >= plain);
    try t.expectEqual(@as(u32, 0), try largestContext(&m.text, &m.plan, (try bytes(&m.text, &m.plan, 1, false)) - 1, false));
    try t.expectError(error.UnsupportedKvWidth, kvBytes(1, .{ .q = 1, .kv = 1, .dim = 48 }, true));
    try t.expectEqual(@as(u64, 2 * 2 * 48 * 2), try kvBytes(2, .{ .q = 1, .kv = 1, .dim = 48 }, false));
}

test "Inkling 2 Mini kv8: the refusal names --kv-cache fp8 alone and leaves every other open admitted" {
    try t.expectEqualStrings(refused, refusal(.{ .kv8 = true }).?);
    try t.expect(refusal(.{ .kv8 = false }) == null);
}
