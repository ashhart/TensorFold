//! Inkling 2 Mini CUDA KV precision contract: BF16 as served, FP8 or mixed (global visits FP8) as host-only layouts.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const fp8 = @import("core").quant.fp8;

/// TF_INK2_CUDA_KV's words in order; unset is bf16, and the startup refusal turns fp8 and mixed away before any open.
pub const Mode = enum { bf16, fp8, mixed };

/// Whether a visit of `kind` keeps E4M3 rows under `mode`: mixed narrows only the whole-context global visits.
pub fn narrow(mode: Mode, kind: plan_.Kind) bool {
    return switch (mode) {
        .bf16 => false,
        .fp8 => true,
        .mixed => kind == .global,
    };
}

/// One visit's K and V bytes: BF16 rows, or E4M3 codes plus one FP32 scale per token and KV head for each of K and V.
pub fn kvBytes(tokens: u32, heads: config.Heads, fp8_rows: bool) !u64 {
    const rows = try std.math.mul(u64, 2 * @as(u64, tokens), heads.kv);
    if (!fp8_rows) return std.math.mul(u64, rows, 2 * @as(u64, heads.dim));
    if (heads.dim == 0 or heads.dim % 32 != 0 or heads.dim > 1024) return error.UnsupportedKvWidth;
    return std.math.mul(u64, rows, @as(u64, heads.dim) + 4);
}

pub const Layout = struct {
    kv: [config.max_visits]u64,
    fp8_rows: [config.max_visits]bool,
    n: u32,
    bytes: u64,
};

/// Every visit's KV under `mode` beside the unchanged FP32 convolution states, in loop.CacheLayout's token rule.
pub fn layout(c: *const config.Text, p: *const plan_.Plan, context: u32, mode: Mode) !Layout {
    if (context == 0 or context > c.max_context or p.n_visits != c.visitCount()) return error.BadLoopCache;
    var out: Layout = .{ .kv = @splat(0), .fp8_rows = @splat(false), .n = p.n_visits, .bytes = 0 };
    const conv_values = 3 * (2 * @as(u64, c.local.kv * c.local.dim) + 2 * @as(u64, c.hidden));
    const rows: u32 = @intCast(@min(2048, context));
    for (p.visits[0..p.n_visits], 0..) |visit, i| {
        const layer = p.layers[visit.layer];
        const tokens = if (layer.kind == .global) std.mem.alignForward(u32, context, 64) else std.mem.alignForward(u32, c.window + rows - 1, 64);
        out.fp8_rows[i] = narrow(mode, layer.kind);
        out.kv[i] = try kvBytes(tokens, layer.heads, out.fp8_rows[i]);
        out.bytes = try std.math.add(u64, out.bytes, out.kv[i]);
    }
    out.bytes = try std.math.add(u64, out.bytes, try std.math.mul(u64, out.n, conv_values * 4));
    return out;
}

/// The saturated nearest-even E4M3 code of `x`, as the CUDA conversion with finite saturation writes it.
pub fn code(x: f32) u8 {
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const v: f32 = @floatCast(@abs(fp8.toE4m3(x)));
    if (v < 0x1p-6) return sign | @as(u8, @intFromFloat(v * 512));
    const b: u32 = @bitCast(v);
    return sign | @as(u8, @intCast((((b >> 23) - 120) << 3) | ((b >> 20) & 7)));
}

/// One K or V head row as the shared CUDA row quantizer keeps it with finite scales (kv_fp8.cuh); returns the scale.
pub fn packRow(row: []const f32, codes: []u8) !f32 {
    if (row.len == 0 or row.len != codes.len or row.len % 32 != 0 or row.len > 1024) return error.UnsupportedKvWidth;
    var amax: f32 = 0;
    for (row) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteKvRow;
        amax = @max(amax, @abs(x));
    }
    var inv: f32 = if (amax > 0) 448 / amax else 1;
    var scale: f32 = if (amax > 0) amax / 448 else 1;
    if (scale < 0x1p-126) {
        scale = 0x1p-126;
        inv = 1 / scale;
    }
    for (row, codes) |x, *slot| slot.* = code(x * inv);
    return scale;
}

/// A stored code's value times its row scale, the attention read's input.
pub fn unpack(c: u8, scale: f32) f32 {
    return @as(f32, @floatCast(fp8.e4m3(c))) * scale;
}

const t = std.testing;
fn mini(a: std.mem.Allocator) !struct { text: config.Text, plan: plan_.Plan } {
    var why: config.Why = .{};
    const c = try config.parse(a, @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    return .{ .text = c.text, .plan = try plan_.build(&c.text, &prec) };
}

test "Inkling 2 CUDA KV: bf16 keeps the served cache layout byte for byte at every context" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    for ([_]u32{ 1, 63, 64, 2047, 2048, 2049, 4096, 131_072, m.text.max_context }) |context| {
        const served = try @import("loop.zig").CacheLayout.init(&m.text, &m.plan, context);
        const kept = try layout(&m.text, &m.plan, context, .bf16);
        try t.expectEqual(served.bytes, kept.bytes);
        try t.expectEqual(served.n, kept.n);
        for (served.slots[0..served.n], kept.kv[0..kept.n], kept.fp8_rows[0..kept.n]) |slot, kv, narrowed| {
            try t.expectEqual(slot.kv_bytes, kv);
            try t.expect(!narrowed);
        }
    }
    try t.expectError(error.BadLoopCache, layout(&m.text, &m.plan, 0, .fp8));
    try t.expectError(error.BadLoopCache, layout(&m.text, &m.plan, m.text.max_context + 1, .mixed));
}

test "Inkling 2 CUDA KV: fp8 narrows every visit and mixed only the global ones, codes plus FP32 row scales" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    const context: u32 = 131_072;
    const wide = try layout(&m.text, &m.plan, context, .bf16);
    const all = try layout(&m.text, &m.plan, context, .fp8);
    const some = try layout(&m.text, &m.plan, context, .mixed);
    var globals: u32 = 0;
    for (m.plan.visits[0..m.plan.n_visits], 0..) |visit, i| {
        const layer = m.plan.layers[visit.layer];
        const scaled = wide.kv[i] / (2 * layer.heads.dim) * (layer.heads.dim + 4);
        try t.expect(all.fp8_rows[i]);
        try t.expectEqual(scaled, all.kv[i]);
        try t.expectEqual(layer.kind == .global, some.fp8_rows[i]);
        try t.expectEqual(if (layer.kind == .global) scaled else wide.kv[i], some.kv[i]);
        globals += @intFromBool(layer.kind == .global);
    }
    try t.expect(globals > 0 and globals < m.plan.n_visits);
    try t.expect(all.bytes < some.bytes and some.bytes < wide.bytes);
    try t.expectError(error.UnsupportedKvWidth, kvBytes(1, .{ .q = 1, .kv = 1, .dim = 48 }, true));
    try t.expectEqual(@as(u64, 2 * 2 * 48 * 2), try kvBytes(2, .{ .q = 1, .kv = 1, .dim = 48 }, false));
    try t.expectError(error.Overflow, kvBytes(std.math.maxInt(u32), .{ .q = 1, .kv = std.math.maxInt(u32), .dim = 1024 }, true));
}

test "Inkling 2 CUDA KV: rows keep saturated nearest-even E4M3 codes within half a step of the scaled value" {
    var rng = std.Random.DefaultPrng.init(0xe4f3);
    var row: [128]f32 = undefined;
    var codes: [128]u8 = undefined;
    var again: [128]u8 = undefined;
    for (0..64) |trial| {
        const spread: f32 = std.math.ldexp(@as(f32, 1), @as(i32, @intCast(trial % 40)) - 20);
        for (&row) |*x| x.* = (rng.random().float(f32) * 2 - 1) * spread;
        row[trial % row.len] = -spread;
        const scale = try packRow(&row, &codes);
        for (row, codes) |x, c| {
            try t.expect(c & 0x7f != 0x7f);
            const got = unpack(c, scale);
            try t.expect(@abs(got - x) <= @max(0x1p-4 * @abs(x), 0x1p-10 * scale) * (1 + 0x1p-20));
        }
        try t.expectEqual(@as(u8, 0xfe), codes[trial % row.len]);
        var back: [128]f32 = undefined;
        for (&back, codes) |*v, c| v.* = unpack(c, scale);
        try t.expect(std.math.approxEqRel(f32, scale, try packRow(&back, &again), 0x1p-20));
        try t.expectEqualSlices(u8, &codes, &again);
    }
    @memset(&row, 0);
    try t.expectEqual(@as(f32, 1), try packRow(&row, &codes));
    for (codes) |c| try t.expectEqual(@as(u8, 0), c);
    row[3] = 0x1p-140;
    try t.expectEqual(@as(f32, 0x1p-126), try packRow(&row, &codes));
    row[5] = std.math.nan(f32);
    try t.expectError(error.NonFiniteKvRow, packRow(&row, &codes));
    try t.expectError(error.UnsupportedKvWidth, packRow(row[0..48], codes[0..48]));
    for ([_]f32{ 0.5, -1.75, 448, 0x1p-9, 0x1p-6 }) |exact| try t.expectEqual(exact, @as(f32, @floatCast(fp8.e4m3(code(exact)))));
    try t.expectEqual(@as(u8, 0x7e), code(1e9));
    try t.expectEqual(@as(u8, 0x00), code(0x1p-11));
}
