//! Arithmetic-derived allowances for the opt-in EXL3 TensorOps paths: float64 bounds, the E4M3 grid, planted refusals.
const std = @import("std");
const c = @import("contract").spec;
const ex = @import("tensorfold").exl3_projection;

/// sup |d/dg silu(g)| over the reals is 1.0998... near g = 2.4 and tends to 1 as g grows, so 1.1 bounds it.
pub const silu_slope: f64 = 1.1;

/// The fp32 SwiGLU's reach: exp's implementation may give a few last bits, and each of silu's four roundings one more.
pub const swiglu_reach: f32 = 8 * 0x1p-24;

/// The worst over a comparison: |got - want| / allow, |got - want|, the largest reference, rounding steps, and where.
pub const Worst = struct { ratio: f64 = 0, max_abs: f64 = 0, max_ref: f64 = 0, ulps: f64 = 0, at: usize = 0 };

/// An output outside its allowance, or of another class than its reference.
pub const Miss = struct { at: usize, got: f64, want: f64, ratio: f64 };

/// The code of element `i` as a signed-magnitude integer: neighbours differ by one on either side of zero.
fn ordered(out: c.Elem, bytes: []const u8, i: usize) i64 {
    return switch (out) {
        .bf16, .f16 => signedMag(u16, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)),
        .f32 => signedMag(u32, std.mem.readInt(u32, bytes[4 * i ..][0..4], .little)),
        .raw => bytes[i],
    };
}

fn signedMag(comptime T: type, bits: T) i64 {
    const top: T = @as(T, 1) << (@bitSizeOf(T) - 1);
    const mag: i64 = bits & ~top;
    return if (bits & top != 0) -mag else mag;
}

fn putOrdered(out: c.Elem, bytes: []u8, i: usize, o: i64) void {
    const mag: u64 = @intCast(@abs(o));
    const sign: u64 = if (o < 0) 1 else 0;
    switch (out) {
        .bf16, .f16 => std.mem.writeInt(u16, bytes[2 * i ..][0..2], @as(u16, @intCast(mag)) | @as(u16, @intCast(sign << 15)), .little),
        .f32 => std.mem.writeInt(u32, bytes[4 * i ..][0..4], @as(u32, @intCast(mag)) | @as(u32, @intCast(sign << 31)), .little),
        .raw => bytes[i] = @intCast(o),
    }
}

/// The output type's code of a value, as the device would write it.
fn code(out: c.Elem, v: f64) [4]u8 {
    var bytes: [4]u8 = undefined;
    switch (out) {
        .bf16 => std.mem.writeInt(u16, bytes[0..2], c.toBf16(@floatCast(v)), .little),
        .f16 => std.mem.writeInt(u16, bytes[0..2], @bitCast(@as(f16, @floatCast(v))), .little),
        .f32 => std.mem.writeInt(u32, bytes[0..4], @bitCast(@as(f32, @floatCast(v))), .little),
        .raw => bytes[0] = @intFromFloat(v),
    }
    return bytes;
}

/// Every output within its allowance: its reference's class where that is not finite, else |got - want| <= allow.
pub fn check(got: []const u8, out: c.Elem, want: []const f64, allow: []const f64, w: *Worst) ?Miss {
    for (want, allow, 0..) |wv, al, i| {
        const gv = c.read(out, got, i);
        if (c.classOf(gv) != c.classOf(wv)) return .{ .at = i, .got = gv, .want = wv, .ratio = std.math.inf(f64) };
        if (c.classOf(wv) == .finite) {
            const dist = @abs(gv - wv);
            const q = if (dist == 0) 0 else dist / al;
            if (!(q <= 1)) return .{ .at = i, .got = gv, .want = wv, .ratio = q };
            w.max_abs = @max(w.max_abs, dist);
            w.max_ref = @max(w.max_ref, @abs(wv));
            if (q > w.ratio) {
                w.ratio = q;
                w.at = i;
            }
            // within two output steps of its reference, only rounding can differ: count those steps
            const here = ordered(out, got, i);
            const nearest = ordered(out, &code(out, wv), 0);
            if (al <= 2 * stepFrom(out, nearest, here)) w.ulps = @max(w.ulps, @as(f64, @floatFromInt(@abs(here - nearest))));
        }
    }
    return null;
}

/// The value change of one output step from the code `from` toward `to`; infinite when the two coincide.
fn stepFrom(out: c.Elem, from: i64, to: i64) f64 {
    if (from == to) return std.math.inf(f64);
    var one: [4]u8 = undefined;
    var base: [4]u8 = undefined;
    putOrdered(out, &one, 0, from + @as(i64, if (to > from) 1 else -1));
    putOrdered(out, &base, 0, from);
    return @abs(c.read(out, &one, 0) - c.read(out, &base, 0));
}

/// The worst of two comparisons, as one run over both.
pub fn merge(into: *Worst, from: Worst) void {
    into.ratio = @max(into.ratio, from.ratio);
    into.max_abs = @max(into.max_abs, from.max_abs);
    into.max_ref = @max(into.max_ref, from.max_ref);
    into.ulps = @max(into.ulps, from.ulps);
}

/// A copy of `got` with element `at` set past its reference's allowance on the output's grid: a gate must refuse it.
pub fn planted(a: std.mem.Allocator, got: []const u8, out: c.Elem, want: []const f64, allow: []const f64, at: usize) !void {
    if (c.classOf(want[at]) != .finite) return error.PlantNeedsFiniteReference;
    const copy = try a.dupe(u8, got);
    defer a.free(copy);
    const wv = want[at];
    const dir: i64 = if (wv < c.read(out, got, at)) -1 else 1;
    // the allowance's edge rounded to the grid, then on past it: a coarse grid may round the edge back inside
    var o = ordered(out, &code(out, wv + @as(f64, @floatFromInt(dir)) * allow[at]), 0);
    var steps: usize = 0;
    while (steps < 64) : (steps += 1) {
        putOrdered(out, copy, at, o);
        const v = c.read(out, copy, at);
        if (c.classOf(v) != .finite or @abs(v - wv) > allow[at]) break;
        o += dir;
    }
    var sink: Worst = .{};
    if (check(copy, out, want, allow, &sink) == null) return error.PlantedNotRefused;
}

/// tf_exl3_to_swiglu_actq's block exponent: ceil(log2(max(amax, 1e-4) / 448)), read off the float's fields.
pub fn e4m3Exp(amax: f32) i32 {
    @setFloatMode(.strict);
    const b: u32 = @bitCast(@max(amax, 1e-4) * (1.0 / 448.0));
    return @as(i32, @intCast((b >> 23) & 0xFF)) - 127 + @intFromBool((b & 0x7FFFFF) != 0);
}

/// One E4M3 grid step at `v` in a block of exponent e: 2^-9 below the smallest normal 2^-6, else its binade's 2^(a-3).
pub fn e4m3Step(v: f64, e: i32) f64 {
    const scaled = @abs(v) * std.math.ldexp(@as(f64, 1.0), @intCast(-e));
    if (scaled < 0.015625) return std.math.ldexp(@as(f64, 1.0), @intCast(e - 9));
    const fr = std.math.frexp(scaled);
    return std.math.ldexp(@as(f64, 1.0), @as(i32, fr.exponent) - 4 + e);
}

/// Half a bf16 ulp at `v`: 2^(e-8) in the binade [2^e, 2^(e+1)), and 2^-133 below its smallest normal.
pub fn halfUlpBf16(v: f64) f64 {
    const a = @abs(v);
    if (a < 0x1p-126) return 0x1p-133;
    const fr = std.math.frexp(a);
    return std.math.ldexp(@as(f64, 1.0), @as(i32, fr.exponent) - 9);
}

/// A rotated output's term magnitude: its 128-column block's summed terms over sqrt(128), as the dense reference's.
pub fn blockMag(terms: []const f64, j: usize) f64 {
    const inv = 1.0 / std.math.sqrt(@as(f64, 128));
    const b = j / 128 * 128;
    var total: f64 = 0;
    for (terms[b..][0..128]) |m| total += m;
    return total * inv;
}

/// The kernels' rotate_in on one row: bf16 x times an fp16 scale, the seven fp32 butterflies, one fp16 rounding.
pub fn rotateIn(x: []const u16, su: []const f16, out: []f16) void {
    @setFloatMode(.strict);
    var b: usize = 0;
    while (b < out.len) : (b += 128) {
        var blk: [128]f32 = undefined;
        for (0..128) |i| blk[i] = c.fromBf16(x[b + i]) * @as(f32, su[b + i]);
        ex.decoder.hadamard(&blk);
        for (0..128) |i| out[b + i] = @floatCast(blk[i]);
    }
}

/// Float64 column sums of one rotated row through decoded weights [k][n]; with `mag`, each sum's term magnitude.
pub fn sums(w: []const f16, xrot: []const f16, n: usize, want: []f64, mag: ?[]f64) void {
    @memset(want, 0);
    if (mag) |m| @memset(m, 0);
    for (xrot, 0..) |xv, k| {
        const x: f64 = xv;
        const row = w[k * n ..][0..n];
        for (row, 0..) |wv, j| {
            const t = x * @as(f64, wv);
            want[j] += t;
            if (mag) |m| m[j] += @abs(t);
        }
    }
}

fn pow2(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

/// Round half to even, as the Metal rint does.
fn rint(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) != 0.5) return r;
    return if (@mod(r, 2.0) != 0) r - std.math.sign(r) else r;
}

/// tf_exl3_to_moe_e4m3_code over a non-negative magnitude already scaled into the grid.
fn e4m3Code(a: f32, neg: bool) u32 {
    var b: u32 = @bitCast(a);
    b +%= 0x7FFFF + ((b >> 20) & 1);
    const mag: u32 = if (a < 0.015625) @intFromFloat(rint(a * 512.0)) else (((b >> 23) - 120) << 3) | ((b >> 20) & 7);
    return if (neg) mag | 0x80 else mag;
}

fn e4m3Val(cc: u32) f32 {
    const h: u16 = @truncate(((cc & 0x7F) << 7) | ((cc & 0x80) << 8));
    return @as(f32, @as(f16, @bitCast(h))) * 256.0;
}

/// tf_exl3_to_moe_round_bf16: the bf16-rounded value kept as fp32 bits.
fn roundBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF + ((u >> 16) & 1)) >> 16);
}

/// tf_exl3_to_swiglu_actq's round trip over one 32-value block, as the bf16 codes it stores.
pub fn actQuant(block: []const f32, out: []u16) void {
    @setFloatMode(.strict);
    var amax: f32 = 0;
    var bad = false;
    for (block) |v| {
        if (std.math.isFinite(v)) amax = @max(amax, @abs(v)) else bad = true;
    }
    if (bad) {
        for (out) |*o| o.* = c.toBf16(std.math.nan(f32));
        return;
    }
    const e = e4m3Exp(amax);
    for (block, out) |v, *o| {
        const a = @min(@abs(v) * pow2(-e), 448.0);
        const q = e4m3Val(e4m3Code(a, std.math.signbit(v))) * pow2(e);
        o.* = roundBf16(q);
    }
}

/// The next bf16 code from `cc` away from or toward zero.
fn nextBf16(cc: u16, away: bool) u16 {
    const mag: u16 = cc & 0x7FFF;
    return (cc & 0x8000) | (if (away) mag + 1 else mag -| 1);
}

/// Whether every value within `rel` of s rounds to s's own bf16: then two fp32 SwiGLUs agree on the quantizer's input.
pub fn roundsTo(s: f32, rel: f32) bool {
    const a: f64 = @abs(@as(f64, s));
    const reach: f64 = @as(f64, rel) * a;
    const own: f64 = @abs(c.fromBf16(c.toBf16(s)));
    const up: f64 = @abs(c.fromBf16(nextBf16(c.toBf16(s), true)));
    const dn: f64 = @abs(c.fromBf16(nextBf16(c.toBf16(s), false)));
    return @abs(a - (own + up) / 2) > reach and @abs(a - (own + dn) / 2) > reach;
}

test "Metal family contract: the allowance checker takes a value within its bound, refuses one past it and any class change, and its plant is refused" {
    const a = std.testing.allocator;
    var got: [8]u8 = undefined;
    for ([_]u16{ 0x3f80, 0xc000, 0x7fc0 }, 0..) |v, i| std.mem.writeInt(u16, got[2 * i ..][0..2], v, .little);
    const want = [_]f64{ 1.0, -2.0, std.math.nan(f64) };
    const allow = [_]f64{ 0.01, 0.01, 1.0 };
    var w: Worst = .{};
    try std.testing.expect(check(&got, .bf16, &want, &allow, &w) == null);
    try std.testing.expectEqual(@as(f64, 0), w.max_abs);
    var far = got;
    std.mem.writeInt(u16, far[0..2], 0x3f81, .little); // one bf16 step up from 1.0 is 0.0078: inside
    try std.testing.expect(check(&far, .bf16, &want, &allow, &w) == null);
    try std.testing.expectEqual(@as(f64, 0.78125), w.ratio);
    std.mem.writeInt(u16, far[0..2], 0x3f82, .little); // two steps are 0.0156: past 0.01
    const miss = check(&far, .bf16, &want, &allow, &w).?;
    try std.testing.expectEqual(@as(usize, 0), miss.at);
    try std.testing.expect(miss.ratio > 1 and miss.ratio < 2);
    far = got;
    std.mem.writeInt(u16, far[4..6], 0x7f80, .little); // an infinity where the reference is NaN
    try std.testing.expectEqual(std.math.inf(f64), check(&far, .bf16, &want, &allow, &w).?.ratio);
    try planted(a, &got, .bf16, &want, &allow, 0);
    try std.testing.expectError(error.PlantNeedsFiniteReference, planted(a, &got, .bf16, &want, &allow, 2));
    try planted(a, &got, .bf16, &want, &.{ 0, 0.01, 1.0 }, 0); // no allowance: the first step is already refused
}

test "Metal family contract: the E4M3 grid step, the bf16 half ulp and the act_quant round trip follow the kernels' integer arithmetic" {
    try std.testing.expectEqual(@as(i32, -5), e4m3Exp(10.0));
    try std.testing.expectEqual(@as(i32, -5), e4m3Exp(8.0));
    try std.testing.expectEqual(@as(i32, -6), e4m3Exp(7.0));
    try std.testing.expectEqual(@as(i32, 0), e4m3Exp(448.0));
    try std.testing.expectEqual(@as(i32, -22), e4m3Exp(0.0));
    try std.testing.expectEqual(@as(f64, 1.0), e4m3Step(9.0, -5)); // [8, 16) scaled by 32 lands in [256, 512), whose steps are 32
    try std.testing.expectEqual(@as(f64, 0.5), e4m3Step(4.0, -5));
    try std.testing.expectEqual(@as(f64, 0x1p-14), e4m3Step(0.0, -5)); // below 2^-6 scaled: steps of 2^-9
    try std.testing.expectEqual(@as(f64, 0.5), e4m3Step(4.0, -6));
    try std.testing.expectEqual(@as(f64, 0x1p-7), halfUlpBf16(2.0));
    try std.testing.expectEqual(@as(f64, 0x1p-7), halfUlpBf16(3.984375));
    try std.testing.expectEqual(@as(f64, 0x1p-6), halfUlpBf16(4.0));
    try std.testing.expectEqual(@as(f64, 0x1p-133), halfUlpBf16(0.0));
    var block: [32]f32 = @splat(0);
    var out: [32]u16 = undefined;
    actQuant(&block, &out);
    for (out) |v| try std.testing.expectEqual(@as(u16, 0), v);
    @memset(&block, 9.0);
    actQuant(&block, &out);
    for (out) |v| try std.testing.expectEqual(c.toBf16(9.0), v); // a block's maximum is always on its own grid
    @memset(&block, 0.0);
    block[0] = -3.0;
    block[1] = 9.4;
    actQuant(&block, &out);
    try std.testing.expectEqual(c.toBf16(-3.0), out[0]);
    try std.testing.expectEqual(c.toBf16(9.0), out[1]); // 9.4 sets the block's exponent: the grid there steps by 1
    block[1] = std.math.nan(f32);
    actQuant(&block, &out);
    for (out) |v| try std.testing.expect(std.math.isNan(c.fromBf16(v)));
    try std.testing.expect(roundsTo(1.0, swiglu_reach));
    try std.testing.expect(!roundsTo(@as(f32, 1.0) + 0x1p-8, swiglu_reach)); // a bf16 midpoint
}
