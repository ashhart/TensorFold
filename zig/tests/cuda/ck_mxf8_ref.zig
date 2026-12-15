//! Host mirrors for the opt-in MXFP8 kernels' contract: E4M3 rounding, MXFP8 rows, weight packs and expert plans.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mx = cuda.w4a8.ck_mxf8;
const c = core.contract.spec;
const fp8 = core.quant.fp8;
const t = std.testing;

/// The larger, or a NaN when either is: tf_ck4::max_nan, which the kernels' block maxima use.
pub fn maxNan(a: f32, b: f32) f32 {
    return if (a > b or a != a) a else b;
}

/// __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3): nearest even, saturating at 448, signed zeros kept.
pub fn e4m3Byte(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7f;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a: f64 = @min(@abs(@as(f64, x)), 448.0);
    const e: i32 = if (a < 0x1p-6) -6 else std.math.frexp(a).exponent - 1;
    const q = a / std.math.ldexp(@as(f64, 1), e - 3);
    const whole = @floor(q);
    var n: u32 = @intFromFloat(whole);
    if (q - whole > 0.5 or (q - whole == 0.5 and n % 2 == 1)) n += 1;
    if (a < 0x1p-6) return sign | @as(u8, @intCast(n)); // subnormal steps of 2^-9; 8 of them is 2^-6's code
    const exp: u32 = if (n == 16) @intCast(e + 8) else @intCast(e + 7);
    const mant: u32 = if (n == 16) 0 else n - 8;
    return sign | @as(u8, @intCast(exp << 3 | mant));
}

/// An E4M3 byte the GPU's conversion makes of a NaN: either sign of 0x7f.
pub fn isNanCode(b: u8) bool {
    return b & 0x7f == 0x7f;
}

/// An MXFP8 element's value: its E4M3 code times its block's UE8M0 scale (NaN at 255).
pub fn value(code: u8, sf: u8) f64 {
    if (sf == 255) return std.math.nan(f64);
    return fp8.e4m3(code) * std.math.ldexp(@as(f64, 1), @as(i32, sf) - 127);
}

/// tf_ck_mxf8_quant's bytes for bf16 rows `ldx` apart: e4m3 codes [m][k], then a UE8M0 byte a 32 [m][k/32].
pub fn quantRows(x: []const u16, ldx: usize, m: usize, k: usize, out: []u8) void {
    for (0..m) |r| for (0..k / 32) |b| {
        const block = x[r * ldx + b * 32 ..][0..32];
        var amax: f32 = 0;
        for (block) |h| amax = maxNan(amax, @abs(c.fromBf16(h)));
        const sf = mx.scaleByte(amax);
        const inv = mx.invScale(sf);
        for (block, out[r * k + b * 32 ..][0..32]) |h, *o| o.* = e4m3Byte(c.fromBf16(h) * inv);
        out[m * k + r * (k / 32) + b] = sf;
    };
}

/// bf16 rounding as tf_ck4::bf: to the nearest even bf16 and back.
pub fn bf(x: f32) f32 {
    return c.fromBf16(c.toBf16(x));
}

fn fmin(a: f32, b: f32) f32 {
    return if (a != a) b else if (b != b) a else @min(a, b);
}

/// tf_ck4::swiglu with the host's expf: a device result may differ by one bf16 step of its silu.
pub fn swiglu(g: f32, u: f32, limit: f32) f32 {
    var gv = bf(g);
    var uv = bf(u);
    if (limit > 0) {
        gv = fmin(gv, limit);
        uv = fmin(-fmin(-uv, limit), limit);
    }
    return bf(gv / (1.0 + @exp(-gv))) * uv;
}

/// Bytes tf_ck_mxf8_128's packed weight takes a direction: 64-column tiles of 64-input steps.
pub fn laneBytes(n: usize, k: usize) [2]usize {
    const tiles = (n + 63) / 64;
    return .{ tiles * (k / 64) * 4096, tiles * (k / 64) * 128 };
}

/// tf_ck_mxf8_128's weight from e4m3 [n][k] and UE8M0 [n][k/32]: tiles of [half][n8][lane][8] codes, [half][64] scales.
pub fn packLane(codes: []const u8, scales: []const u8, n: usize, k: usize, w: []u8, ws: []u8) void {
    const kg = k / 64;
    for (0..(n + 63) / 64) |tile| for (0..kg) |g| for (0..2) |h| {
        const at = (tile * kg + g) * 2 + h;
        for (0..8) |nt| for (0..32) |lane| for (0..8) |i| {
            const col = tile * 64 + nt * 8 + lane / 4;
            const kk = g * 64 + h * 32 + (i / 4) * 16 + (lane % 4) * 4 + i % 4;
            w[((at * 8 + nt) * 32 + lane) * 8 + i] = if (col < n) codes[col * k + kk] else 0;
        };
        for (0..64) |cc| {
            const col = tile * 64 + cc;
            ws[at * 64 + cc] = if (col < n) scales[col * (k / 32) + g * 2 + h] else 127;
        }
    };
}

/// The grouped kernels' MXFP4 weight from nibbles [count][n][k] and UE8M0 [count][n][k/32] (n a multiple of 64).
pub fn packMxf4(nib: []const u8, scales: []const u8, count: usize, n: usize, k: usize, w: []u32, ws: []u8) void {
    const kg = k / 64;
    for (0..count * n / 64) |tile| for (0..kg) |g| for (0..2) |h| {
        const at = (tile * kg + g) * 2 + h;
        for (0..8) |nt| for (0..32) |lane| {
            const row = tile * 64 + nt * 8 + lane / 4;
            const base = row * k + g * 64 + h * 32 + (lane % 4) * 4;
            var word: u32 = 0;
            for (0..4) |i| word |= @as(u32, nib[base + i] & 15) << @intCast(4 * i) | @as(u32, nib[base + 16 + i] & 15) << @intCast(16 + 4 * i);
            w[(at * 8 + nt) * 32 + lane] = word;
        };
        for (0..64) |cc| ws[at * 64 + cc] = scales[(tile * 64 + cc) * (k / 32) + g * 2 + h];
    };
}

/// A plan as the grouped kernels read it: (expert, first member, pairs) items, their count, and the members.
pub const Plan = struct { items: []i32, counts: [2]i32, members: []i32 };

/// Pairs grouped by ascending expert, ascending within one, at most `tile` an item.
pub fn plan(a: std.mem.Allocator, picks: []const i32, experts: usize, tile: usize) !Plan {
    const members = try a.alloc(i32, picks.len);
    errdefer a.free(members);
    var items: std.ArrayList(i32) = .empty;
    errdefer items.deinit(a);
    var at: usize = 0;
    for (0..experts) |e| {
        const first = at;
        for (picks, 0..) |p, i| if (p == @as(i32, @intCast(e))) {
            members[at] = @intCast(i);
            at += 1;
        };
        var from = first;
        while (from < at) : (from += tile) try items.appendSlice(a, &.{ @intCast(e), @intCast(from), @intCast(@min(tile, at - from)) });
    }
    if (at != picks.len) return error.PickOutOfRange;
    const n: i32 = @intCast(items.items.len / 3);
    return .{ .items = try items.toOwnedSlice(a), .counts = .{ n, 0 }, .members = members };
}

/// Half the distance from an MXFP8 output to its neighbours (E4M3's step at its binade) plus one bf16 step of silu.
pub fn mxf8Allow(want: f64, sf: u8) f64 {
    return @abs(want) * (0x1p-4 + 0x1p-6) + std.math.ldexp(@as(f64, 1), @as(i32, sf) - 137);
}

/// The scale bytes a block's maximum may take when each of its values may move by one bf16 step.
pub fn scaleRange(amax: f32) [2]u8 {
    return .{ mx.scaleByte(amax * (1 - 0x1p-6)), mx.scaleByte(amax * (1 + 0x1p-6)) };
}

test "E4M3 rounding: every finite code round-trips, and random values match core's nearest-even reference" {
    for (0..256) |b| {
        const code: u8 = @intCast(b);
        if (isNanCode(code)) continue;
        try t.expectEqual(code, e4m3Byte(@floatCast(fp8.e4m3(code))));
    }
    var prng = std.Random.DefaultPrng.init(0xe4e3);
    const r = prng.random();
    for (0..200_000) |_| {
        const x: f32 = (r.float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -14, 10));
        const got = fp8.e4m3(e4m3Byte(x));
        try t.expectEqual(fp8.toE4m3(x), got);
    }
    try t.expectEqual(@as(u8, 0x7e), e4m3Byte(464));
    try t.expectEqual(@as(u8, 0x7e), e4m3Byte(std.math.inf(f32)));
    try t.expectEqual(@as(u8, 0xfe), e4m3Byte(-std.math.inf(f32)));
    try t.expect(isNanCode(e4m3Byte(std.math.nan(f32))));
    try t.expectEqual(@as(u8, 0x00), e4m3Byte(0x1p-10)); // the tie below the least subnormal goes to even zero
    try t.expectEqual(@as(u8, 0x01), e4m3Byte(0x1.8p-10));
    try t.expectEqual(@as(u8, 0x80), e4m3Byte(-0x1p-12));
    try t.expectEqual(@as(u8, 0x08), e4m3Byte(0x1.fp-7)); // the largest subnormal rounds up into 2^-6
}

test "MXFP8 rows: scale bytes are the least power keeping 448, codes decode within half a step, NaN poisons a block" {
    const k = 64;
    var x: [2 * (k + 32)]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(0x6d78);
    const r = prng.random();
    for (&x) |*h| h.* = c.toBf16((r.float(f32) * 2 - 1) * 300);
    x[k + 32 + 5] = c.toBf16(std.math.nan(f32));
    var out: [2 * k + 2 * (k / 32)]u8 = undefined;
    quantRows(&x, k + 32, 2, k, &out);
    for (0..2) |row| for (0..k / 32) |b| {
        const sf = out[2 * k + row * 2 + b];
        for (0..32) |i| {
            const v: f64 = c.fromBf16(x[row * (k + 32) + b * 32 + i]);
            const got = value(out[row * k + b * 32 + i], sf);
            if (row == 1 and b == 0) {
                try t.expectEqual(@as(u8, 255), sf);
                try t.expect(isNanCode(out[row * k + b * 32 + i]));
            } else try t.expect(@abs(got - v) <= @abs(v) * 0x1p-4 + std.math.ldexp(@as(f64, 1), @as(i32, sf) - 137));
        }
    };
}

test "weight packs: each code, nibble and scale lands where the kernels' fragment indexing reads it" {
    const a = t.allocator;
    const n = 70;
    const k = 128;
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    const scales = try a.alloc(u8, n * k / 32);
    defer a.free(scales);
    for (codes, 0..) |*v, i| v.* = @truncate(i * 7 + 3);
    for (scales, 0..) |*v, i| v.* = @truncate(i * 5 + 1);
    const bytes = laneBytes(n, k);
    const w = try a.alloc(u8, bytes[0]);
    defer a.free(w);
    const ws = try a.alloc(u8, bytes[1]);
    defer a.free(ws);
    packLane(codes, scales, n, k, w, ws);
    // b[j] = pw[(tile * 2 + h) * 256 + n8 * 32 + lane]: byte i is input 4 t + i of the half, then 16 + 4 t + i
    const tile = 1;
    const h = 1;
    const nt = 0;
    const lane = 13;
    const at = ((tile * (k / 64) + 1) * 2 + h) * 8 + nt;
    for (0..8) |i| try t.expectEqual(codes[(64 + lane / 4) * k + 64 + 32 + (i / 4) * 16 + (lane % 4) * 4 + i % 4], w[(at * 32 + lane) * 8 + i]);
    try t.expectEqual(scales[(64 + 5) * (k / 32) + 2 + h], ws[((tile * (k / 64) + 1) * 2 + h) * 64 + 5]);
    try t.expectEqual(@as(u8, 127), ws[((tile * (k / 64) + 1) * 2 + h) * 64 + 6]);
    const nib = try a.alloc(u8, 2 * 64 * k);
    defer a.free(nib);
    for (nib, 0..) |*v, i| v.* = @truncate((i * 11 + i / 7) & 15);
    const w4 = try a.alloc(u32, 2 * 64 * k / 8);
    defer a.free(w4);
    const ws4 = try a.alloc(u8, 2 * 64 * k / 32);
    defer a.free(ws4);
    const s4 = try a.alloc(u8, 2 * 64 * k / 32);
    defer a.free(s4);
    for (s4, 0..) |*v, i| v.* = @truncate(i * 3 + 2);
    packMxf4(nib, s4, 2, 64, k, w4, ws4);
    const word = w4[((((1 * (k / 64)) + 1) * 2 + 0) * 8 + 3) * 32 + 22];
    const row = 64 + 3 * 8 + 22 / 4;
    for (0..4) |i| {
        try t.expectEqual(nib[row * k + 64 + (22 % 4) * 4 + i], @as(u8, @truncate(word >> @intCast(4 * i))) & 15);
        try t.expectEqual(nib[row * k + 64 + 16 + (22 % 4) * 4 + i], @as(u8, @truncate(word >> @intCast(16 + 4 * i))) & 15);
    }
    try t.expectEqual(s4[(row - 5) * (k / 32) + 2], ws4[(((1 * (k / 64)) + 1) * 2 + 0) * 64 + 3 * 8 + 0]);
    try t.expectEqual((mx.e2m1x4ToBreg(@truncate(word)) >> 2) & 15, word & 15);
}

test "plans: ascending experts, members in pair order, items split at the tile, every pair once" {
    const a = t.allocator;
    const picks = [_]i32{ 2, 0, 2, 2, 1, 0, 2 };
    const p = try plan(a, &picks, 3, 2);
    defer a.free(p.items);
    defer a.free(p.members);
    try t.expectEqualSlices(i32, &.{ 1, 5, 4, 0, 2, 3, 6 }, p.members);
    try t.expectEqualSlices(i32, &.{ 0, 0, 2, 1, 2, 1, 2, 3, 2, 2, 5, 2 }, p.items);
    try t.expectEqual(@as(i32, 4), p.counts[0]);
    try t.expectError(error.PickOutOfRange, plan(a, &.{3}, 3, 2));
}

test "SwiGLU mirror: the clamp keeps NaN out as fminf does, and no limit lets it through" {
    try t.expect(std.math.isNan(swiglu(std.math.nan(f32), 1, 0)));
    try t.expect(!std.math.isNan(swiglu(std.math.nan(f32), 1, 7)));
    try t.expectEqual(bf(7.0 / (1.0 + @exp(@as(f32, -7)))) * 7, swiglu(100, 100, 7));
    const r = scaleRange(448);
    try t.expect(r[0] == 126 or r[0] == 127);
    try t.expectEqual(@as(u8, 128), r[1]);
}
