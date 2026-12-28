//! Reference arithmetic and quantization helpers for SiOQ v0.9.8 HIP kernel contract tests.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;

pub const hsq4_tab = [256]i8{
    -8,   -6,   -5,  -4,  -3,  -2,  -1,  0,  0, 1,  2,  3,  4,  5,  6,   8,
    -16,  -13,  -10, -8,  -6,  -4,  -3,  -1, 1, 3,  4,  6,  8,  10, 13,  16,
    -23,  -19,  -15, -12, -9,  -6,  -4,  -1, 1, 4,  6,  9,  12, 15, 19,  23,
    -31,  -25,  -20, -16, -12, -9,  -5,  -2, 2, 5,  9,  12, 16, 20, 25,  31,
    -39,  -31,  -25, -20, -15, -11, -6,  -2, 2, 6,  11, 15, 20, 25, 31,  39,
    -47,  -38,  -30, -24, -18, -13, -8,  -3, 3, 8,  13, 18, 24, 30, 38,  47,
    -54,  -44,  -35, -28, -21, -15, -9,  -3, 3, 9,  15, 21, 28, 35, 44,  54,
    -62,  -50,  -40, -32, -24, -17, -10, -4, 4, 10, 17, 24, 32, 40, 50,  62,
    -70,  -56,  -45, -35, -27, -19, -11, -4, 4, 11, 19, 27, 35, 45, 56,  70,
    -78,  -63,  -50, -39, -30, -21, -13, -4, 4, 13, 21, 30, 39, 50, 63,  78,
    -85,  -69,  -55, -43, -33, -23, -14, -5, 5, 14, 23, 33, 43, 55, 69,  85,
    -93,  -75,  -60, -47, -36, -26, -15, -5, 5, 15, 26, 36, 47, 60, 75,  93,
    -101, -81,  -65, -51, -39, -28, -16, -6, 6, 16, 28, 39, 51, 65, 81,  101,
    -109, -88,  -70, -55, -42, -30, -18, -6, 6, 18, 30, 42, 55, 70, 88,  109,
    -116, -94,  -75, -59, -45, -32, -19, -7, 7, 19, 32, 45, 59, 75, 94,  116,
    -124, -100, -80, -63, -48, -34, -20, -7, 7, 20, 34, 48, 63, 80, 100, 124,
};

pub fn noDepth(_: c.Shape) usize {
    return 0;
}

pub fn k128Depth(s: c.Shape) usize {
    return s.k / 128;
}

pub fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

pub fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7F800000) == 0x7F800000) {
        if ((u & 0x007FFFFF) != 0) return @truncate((u >> 16) | 0x0040);
        return @truncate(u >> 16);
    }
    return @truncate((u +% (0x7FFF + ((u >> 16) & 1))) >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn fwht128Cpu(x: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = x[i + j];
                const b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const inv: f32 = 0.088388347648318443;
    for (x) |*v| v.* *= inv;
}

pub fn rintTiesEven(v: f32) i32 {
    const fl = @floor(v);
    const fr = v - fl;
    if (fr > 0.5) return @intFromFloat(fl + 1.0);
    if (fr < 0.5) return @intFromFloat(fl);
    const iv: i32 = @intFromFloat(fl);
    return if (@mod(iv, 2) == 0) iv else iv + 1;
}

pub fn quantI8(v: f32) i8 {
    if (!std.math.isFinite(v)) return 0;
    return @intCast(std.math.clamp(rintTiesEven(v), -127, 127));
}

pub fn roundAs(v: f64, acc: c.Accum) f64 {
    return switch (acc) {
        .f32 => @floatCast(@as(f32, @floatCast(v))),
        .f16 => @floatCast(@as(f16, @floatCast(v))),
        .bf16 => @floatCast(bf16ToF32(f32ToBf16(@floatCast(v)))),
        .none => v,
    };
}

pub fn sumOrder(vals: []const f64, acc: c.Accum, order: g.Order) f64 {
    if (vals.len == 0) return 0;
    if (order == .sequential) {
        var s: f64 = 0;
        for (vals) |v| s = roundAs(s + roundAs(v, acc), acc);
        return s;
    }
    if (order == .strided) {
        var s0: f64 = 0;
        var s1: f64 = 0;
        for (vals, 0..) |v, i| if ((i & 1) == 0) {
            s0 = roundAs(s0 + roundAs(v, acc), acc);
        } else {
            s1 = roundAs(s1 + roundAs(v, acc), acc);
        };
        return roundAs(s0 + s1, acc);
    }
    var tmp: [64]f64 = undefined;
    var n = vals.len;
    for (vals, 0..) |v, i| tmp[i] = roundAs(v, acc);
    while (n > 1) {
        var out: usize = 0;
        var i: usize = 0;
        while (i + 1 < n) : (i += 2) {
            tmp[out] = roundAs(tmp[i] + tmp[i + 1], acc);
            out += 1;
        }
        if (i < n) {
            tmp[out] = tmp[i];
            out += 1;
        }
        n = out;
    }
    return tmp[0];
}

pub fn matchF32(got: f32, want: f32) bool {
    if (!std.math.isFinite(want)) return c.classOf(got) == c.classOf(want);
    if (!std.math.isFinite(got)) return false;
    return @as(u32, @bitCast(got)) == @as(u32, @bitCast(want));
}

pub fn matchF32Ulps(got: f32, want: f32, max_ulp: u32) bool {
    if (!std.math.isFinite(want)) return c.classOf(got) == c.classOf(want);
    if (!std.math.isFinite(got)) return false;
    const gb: u32 = @bitCast(got);
    const wb: u32 = @bitCast(want);
    const gi: i64 = if ((gb & 0x8000_0000) != 0) -@as(i64, gb & 0x7FFF_FFFF) else @as(i64, gb);
    const wi: i64 = if ((wb & 0x8000_0000) != 0) -@as(i64, wb & 0x7FFF_FFFF) else @as(i64, wb);
    return @abs(gi - wi) <= max_ulp;
}

pub fn siluF32(v: f32) f32 {
    return v / (1.0 + @exp(-v));
}

pub fn hsq4Dot(act: []const i8, codes: []const u8, sub: []const u8, r: usize, col: usize, k: usize, kb: usize) i32 {
    const cs = k / 2;
    const ss = k / 32;
    var dot: i32 = 0;
    for (0..128) |j| {
        const kk = kb * 128 + j;
        const sb = sub[col * ss + kk / 32];
        const g16: usize = if (((kk >> 4) & 1) != 0) (sb >> 4) else (sb & 0xF);
        const cb = codes[col * cs + kk / 2];
        const nib: usize = if ((kk & 1) != 0) (cb >> 4) else (cb & 0xF);
        dot += @as(i32, act[r * k + kk]) * @as(i32, hsq4_tab[g16 * 16 + nib]);
    }
    return dot;
}

pub fn matchBf16(got: u16, want: u16) bool {
    const wf = bf16ToF32(want);
    const gf = bf16ToF32(got);
    if (!std.math.isFinite(wf)) return c.classOf(gf) == c.classOf(wf);
    if (!std.math.isFinite(gf)) return false;
    return got == want;
}
