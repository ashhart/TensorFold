//! FITQ 2.0 code table, tile decoder, input-major matrix decode, and FP64 Hadamard unrotation.

const std = @import("std");
const builtin = @import("builtin");

pub const Code = enum(u8) {
    fq0p5,
    fq0p75,
    fq1,
    fq1p25,
    fq1p5,
    fq1p75,
    fq2,
    fq2p5,
    fq3,
    fq3p5,
    fq4,
    fq4p5,
    fq5,
    fq5p5,
    fq6,

    /// Parses a FITQ 2.0 packed code name (`fq0p5`..`fq6`); returns null for v1 names or `plain8`.
    pub fn parse(text: []const u8) ?Code {
        return std.meta.stringToEnum(Code, text);
    }

    pub fn name(c: Code) []const u8 {
        return @tagName(c);
    }

    pub fn spec(c: Code) Spec {
        return specs[@backingInt(c)];
    }
};

pub const Fam = enum(u8) {
    v16_lin,
    v16_tern,
    u4_v8,
    q2_v8,
    q2,
    q3,
    q4,

    pub fn cmax(f: Fam) u8 {
        return switch (f) {
            .v16_lin => 3,
            .v16_tern => 2,
            .u4_v8 => 15,
            .q2_v8, .q2 => 30,
            .q3 => 45,
            .q4 => 60,
        };
    }
};

/// Constants for one FITQ 2.0 packed trellis code (`quarter_bits = 4 * bpw`, `centre = centre256 / 256`).
pub const Spec = struct {
    quarter_bits: u8,
    V: u8,
    L: u8,
    kS: u8,
    f_bits: u8,
    fam: Fam,
    sc: u8,
    delta: u8,
    centre256: i32,
    unit_bits: u32,
    W: u8,

    pub fn steps(s: Spec) usize {
        return 256 / @as(usize, s.V);
    }

    pub fn coarseWords(s: Spec) usize {
        return (s.steps() * @as(usize, s.kS)) / 32;
    }

    pub fn fineWords(s: Spec) usize {
        return 8 * @as(usize, s.f_bits);
    }

    pub fn centre(s: Spec) f64 {
        return @as(f64, @floatFromInt(s.centre256)) / 256.0;
    }

    pub fn centre32(s: Spec) f32 {
        return @floatCast(s.centre());
    }

    pub fn unit32(s: Spec) f32 {
        return @bitCast(s.unit_bits);
    }

    pub fn unit64(s: Spec) f64 {
        return @floatCast(s.unit32());
    }
};

const specs = [_]Spec{
    .{ .quarter_bits = 2, .V = 16, .L = 32, .kS = 8, .f_bits = 0, .fam = .v16_lin, .sc = 1, .delta = 0, .centre256 = 384, .unit_bits = 0x3F40BFF2, .W = 4 },
    .{ .quarter_bits = 3, .V = 16, .L = 32, .kS = 12, .f_bits = 0, .fam = .v16_tern, .sc = 1, .delta = 0, .centre256 = 256, .unit_bits = 0x3FA43882, .W = 6 },
    .{ .quarter_bits = 4, .V = 8, .L = 32, .kS = 8, .f_bits = 0, .fam = .u4_v8, .sc = 1, .delta = 0, .centre256 = 1920, .unit_bits = 0x3E56958A, .W = 8 },
    .{ .quarter_bits = 5, .V = 8, .L = 32, .kS = 10, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E18AD25, .W = 10 },
    .{ .quarter_bits = 6, .V = 8, .L = 32, .kS = 12, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E19EED5, .W = 12 },
    .{ .quarter_bits = 7, .V = 4, .L = 32, .kS = 7, .f_bits = 0, .fam = .q2, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E24ED9B, .W = 14 },
    .{ .quarter_bits = 8, .V = 4, .L = 32, .kS = 8, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E004030, .W = 16 },
    .{ .quarter_bits = 10, .V = 4, .L = 32, .kS = 10, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E05617A, .W = 20 },
    .{ .quarter_bits = 12, .V = 4, .L = 32, .kS = 8, .f_bits = 1, .fam = .q2, .sc = 1, .delta = 8, .centre256 = 4864, .unit_bits = 0x3E18A01C, .W = 24 },
    .{ .quarter_bits = 14, .V = 4, .L = 24, .kS = 6, .f_bits = 2, .fam = .q2, .sc = 1, .delta = 4, .centre256 = 5376, .unit_bits = 0x3E14F4B8, .W = 28 },
    .{ .quarter_bits = 16, .V = 4, .L = 32, .kS = 8, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DF62ACF, .W = 32 },
    .{ .quarter_bits = 18, .V = 4, .L = 32, .kS = 10, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DFCE181, .W = 36 },
    .{ .quarter_bits = 20, .V = 4, .L = 32, .kS = 8, .f_bits = 3, .fam = .q3, .sc = 4, .delta = 7, .centre256 = 29312, .unit_bits = 0x3D073D59, .W = 40 },
    .{ .quarter_bits = 22, .V = 4, .L = 24, .kS = 6, .f_bits = 4, .fam = .q3, .sc = 3, .delta = 4, .centre256 = 24960, .unit_bits = 0x3D1DDC2B, .W = 44 },
    .{ .quarter_bits = 24, .V = 4, .L = 32, .kS = 8, .f_bits = 4, .fam = .q4, .sc = 3, .delta = 4, .centre256 = 30720, .unit_bits = 0x3D116618, .W = 48 },
};

/// Shared FITQ 2.0 odd value-function multipliers indexed by step phase `t & 3`.
pub const K0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const K1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

const V4U = @Vector(4, u32);
const V4F = @Vector(4, f32);
const V4D = @Vector(4, f64);
const V4U64 = @Vector(4, u64);
const V8F = @Vector(8, f32);
const V8U8 = @Vector(8, u8);

/// True if `text` is a FITQ 1.0 code name (`t2`..`t6`), which is unconditionally illegal in FITQ 2.0.
pub fn isV1ForbiddenName(text: []const u8) bool {
    const forbidden = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" };
    for (forbidden) |f| if (std.mem.eql(u8, text, f)) return true;
    return false;
}

/// True iff `bits` is an IEEE 754 binary32 finite normal positive value (`>= 2^-126`).
pub fn isNormalPositiveF32(bits: u32) bool {
    return bits >= 0x0080_0000 and bits < 0x7F80_0000;
}

inline fn wordAt(bytes: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
}

inline fn storeU32x4(dst: *[16]u8, v: V4U) void {
    if (comptime builtin.cpu.arch.endian() == .little) {
        dst.* = @bitCast(v);
        return;
    }
    const arr: [4]u32 = v;
    inline for (0..4) |i| std.mem.writeInt(u32, dst[4 * i ..][0..4], arr[i], .little);
}

inline fn nib4(u: V4U) V4U {
    const m: V4U = @splat(0x0F0F0F0F);
    return (u & m) +% ((u >> @as(@Vector(4, u5), @splat(4))) & m);
}

inline fn stepState(comptime w_c: usize, comptime kS: u8, comptime mask_l: u64, cw: *const [w_c]u32, t: usize) u32 {
    const e = (t + 1) * @as(usize, kS);
    const w = (e - 1) >> 5;
    const prev = if (w == 0) w_c - 1 else w - 1;
    const shift: u6 = @intCast(32 * (w + 1) - e);
    return @intCast((((@as(u64, cw[prev]) << 32) | @as(u64, cw[w])) >> shift) & mask_l);
}

inline fn states4(comptime s: Spec, cw: *const [s.coarseWords()]u32, t: usize) V4U {
    const w_c = comptime s.coarseWords();
    const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << s.L) - 1;
    if (comptime s.kS == 8 and s.L == 32) {
        const w = t >> 2;
        const prev = if (w == 0) w_c - 1 else w - 1;
        const comb: u64 = (@as(u64, cw[prev]) << 32) | @as(u64, cw[w]);
        return .{ @truncate(comb >> 24), @truncate(comb >> 16), @truncate(comb >> 8), cw[w] };
    }
    return .{
        stepState(w_c, s.kS, mask_l, cw, t + 0),
        stepState(w_c, s.kS, mask_l, cw, t + 1),
        stepState(w_c, s.kS, mask_l, cw, t + 2),
        stepState(w_c, s.kS, mask_l, cw, t + 3),
    };
}

inline fn fineWord4(wf: []const u8, t: usize, comptime f_bits: u8) V4U {
    return switch (f_bits) {
        0 => @splat(0),
        1 => blk: {
            const w: V4U = @splat(wordAt(wf, t >> 3));
            const sh: @Vector(4, u5) = if ((t & 4) == 0) .{ 0, 1, 2, 3 } else .{ 4, 5, 6, 7 };
            break :blk (w >> sh) & @as(V4U, @splat(0x01010101));
        },
        2 => (@as(V4U, @splat(wordAt(wf, t >> 2))) >> @as(@Vector(4, u5), .{ 0, 2, 4, 6 })) & @as(V4U, @splat(0x03030303)),
        3 => blk: {
            const g = t >> 3;
            const w0 = wordAt(wf, 3 * g);
            const w1 = wordAt(wf, 3 * g + 1);
            if ((t & 4) == 0) {
                break :blk V4U{ w0, w0 >> 3, w1, w1 >> 3 } & @as(V4U, @splat(0x07070707));
            }
            const w2 = wordAt(wf, 3 * g + 2);
            break :blk .{
                w2 & 0x07070707,
                (w2 >> 3) & 0x07070707,
                ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
                ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
            };
        },
        4 => blk: {
            const w0 = wordAt(wf, t >> 1);
            const w1 = wordAt(wf, (t >> 1) + 1);
            break :blk V4U{ w0, w0 >> 4, w1, w1 >> 4 } & @as(V4U, @splat(0x0F0F0F0F));
        },
        else => unreachable,
    };
}

/// Decodes one 16x16 FITQ 2.0 tile (`4 * W` little-endian bytes) to 256 u8 codes in row-major tile order.
pub fn decodeTile(c: Code, tile_bytes: []const u8, q: *[256]u8) void {
    switch (c) {
        inline else => |code| decodeTileComptime(code, tile_bytes, q),
    }
}

fn decodeTileComptime(comptime c: Code, tile_bytes: []const u8, q: *[256]u8) void {
    const s = comptime c.spec();
    const n_steps = comptime s.steps();
    const w_c = comptime s.coarseWords();
    std.debug.assert(tile_bytes.len >= @as(usize, s.W) * 4);
    const wf = tile_bytes[4 * w_c ..];

    var cw: [w_c]u32 = undefined;
    inline for (0..w_c) |i| cw[i] = wordAt(tile_bytes, i);
    const k0_v: V4U = K0;
    const k1_v: V4U = K1;
    const sc_v: V4U = @splat(s.sc);
    const delta_v: V4U = @splat(s.delta);

    var t: usize = 0;
    while (t < n_steps) : (t += 4) {
        const xv = states4(s, &cw, t);
        const a = xv *% k0_v;
        const b = xv *% k1_v;
        switch (comptime s.fam) {
            .q2, .q3, .q4 => {
                const cv: V4U = switch (comptime s.fam) {
                    .q2 => nib4(a),
                    .q3 => nib4(a) +% (b & @as(V4U, @splat(0x0F0F0F0F))),
                    .q4 => nib4(a) +% nib4(b),
                    else => unreachable,
                };
                const fv = fineWord4(wf, t, s.f_bits);
                storeU32x4(q[4 * t ..][0..16], sc_v *% cv +% delta_v *% fv);
            },
            .u4_v8, .q2_v8 => {
                const w0: V4U = sc_v *% (if (comptime s.fam == .u4_v8) a & @as(V4U, @splat(0x0F0F0F0F)) else nib4(a));
                const w1: V4U = sc_v *% (if (comptime s.fam == .u4_v8) (a >> @as(@Vector(4, u5), @splat(4))) & @as(V4U, @splat(0x0F0F0F0F)) else nib4(b));
                storeU32x4(q[8 * t ..][0..16], @shuffle(u32, w0, w1, [4]i32{ 0, -1, 1, -2 }));
                storeU32x4(q[8 * t + 16 ..][0..16], @shuffle(u32, w0, w1, [4]i32{ 2, -3, 3, -4 }));
            },
            .v16_lin, .v16_tern => {
                const src = if (comptime s.fam == .v16_tern)
                    a -% ((a >> @as(@Vector(4, u5), @splat(1))) & @as(V4U, @splat(0x55555555)))
                else
                    a;
                const m03: V4U = @splat(0x03030303);
                const r0 = sc_v *% (src & m03);
                const r1 = sc_v *% ((src >> @as(@Vector(4, u5), @splat(2))) & m03);
                const r2 = sc_v *% ((src >> @as(@Vector(4, u5), @splat(4))) & m03);
                const r3 = sc_v *% ((src >> @as(@Vector(4, u5), @splat(6))) & m03);
                const a0 = @shuffle(u32, r0, r1, [4]i32{ 0, -1, 1, -2 });
                const a1 = @shuffle(u32, r0, r1, [4]i32{ 2, -3, 3, -4 });
                const b0 = @shuffle(u32, r2, r3, [4]i32{ 0, -1, 1, -2 });
                const b1 = @shuffle(u32, r2, r3, [4]i32{ 2, -3, 3, -4 });
                storeU32x4(q[16 * t ..][0..16], @shuffle(u32, a0, b0, [4]i32{ 0, 1, -1, -2 }));
                storeU32x4(q[16 * t + 16 ..][0..16], @shuffle(u32, a0, b0, [4]i32{ 2, 3, -3, -4 }));
                storeU32x4(q[16 * t + 32 ..][0..16], @shuffle(u32, a1, b1, [4]i32{ 0, 1, -1, -2 }));
                storeU32x4(q[16 * t + 48 ..][0..16], @shuffle(u32, a1, b1, [4]i32{ 2, 3, -3, -4 }));
            },
        }
    }
}

/// Centered integer times FP32 unit, left-to-right FP32 arithmetic.
pub fn unitValue(s: Spec, q: u8, unit: f32) f32 {
    return (@as(f32, @floatFromInt(q)) - s.centre32()) * unit;
}

/// Rotated-basis FP32 weight: `(((f32(q) - centre) * unit) * s_row)`.
pub fn weight(s: Spec, q: u8, unit: f32, s_row: f32) f32 {
    return unitValue(s, q, unit) * s_row;
}

/// Rotated-basis FP32 weight for `plain8`: `s_row * (f32(u) - 128.0)`.
pub fn plain8Weight(u: u8, s_row: f32) f32 {
    return s_row * (@as(f32, @floatFromInt(u)) - 128.0);
}

/// Sign bit `i` from an LSB-first u32 sign stream: `1` means multiply by `-1`.
pub fn signBit(bits: []const u8, i: usize) u1 {
    return @truncate(wordAt(bits, i / 32) >> @intCast(i % 32));
}

/// Decodes a FITQ 2.0 matrix (non-null `c`: input-major `[K/16, N/16, W]`; null: `plain8` `[N, K]`) to `[N, K]`.
pub fn decodeMatrixRotated(
    c: ?Code,
    streams_or_u8: []const u8,
    s_row_f32: []const u8,
    n: usize,
    k: usize,
    unit: f32,
    out_nk: []f32,
) void {
    std.debug.assert(s_row_f32.len >= n * 4 and out_nk.len >= n * k);
    if (c) |code| {
        std.debug.assert(n % 16 == 0 and k % 16 == 0);
        const s = code.spec();
        const tn = n / 16;
        const tk = k / 16;
        const tile_bytes = @as(usize, s.W) * 4;
        std.debug.assert(streams_or_u8.len >= tk * tn * tile_bytes);
        const vcentre: V8F = @splat(s.centre32());
        const vunit: V8F = @splat(unit);
        var tile: [256]u8 = undefined;
        for (0..tk) |tki| {
            for (0..tn) |tni| {
                const off = (tki * tn + tni) * tile_bytes;
                decodeTile(code, streams_or_u8[off..][0..tile_bytes], &tile);
                for (0..16) |r| {
                    const row = 16 * tni + r;
                    const vsr: V8F = @splat(@as(f32, @bitCast(wordAt(s_row_f32, row))));
                    const dst = out_nk[row * k + 16 * tki ..][0..16];
                    const src = tile[16 * r ..][0..16];
                    const q0: V8F = @floatFromInt(@as(V8U8, src[0..8].*));
                    const q1: V8F = @floatFromInt(@as(V8U8, src[8..16].*));
                    dst[0..8].* = ((q0 - vcentre) * vunit) * vsr;
                    dst[8..16].* = ((q1 - vcentre) * vunit) * vsr;
                }
            }
        }
    } else {
        std.debug.assert(streams_or_u8.len >= n * k);
        const v128: V8F = @splat(128.0);
        for (0..n) |row| {
            const sr: f32 = @bitCast(wordAt(s_row_f32, row));
            const vsr: V8F = @splat(sr);
            const dst = out_nk[row * k ..][0..k];
            const src = streams_or_u8[row * k ..][0..k];
            var col: usize = 0;
            while (col + 8 <= k) : (col += 8) {
                const uv: V8F = @floatFromInt(@as(V8U8, src[col..][0..8].*));
                dst[col..][0..8].* = vsr * (uv - v128);
            }
            while (col < k) : (col += 1) dst[col] = plain8Weight(src[col], sr);
        }
    }
}

inline fn xorSign4D(v: V4D, comptime mask: V4U64) V4D {
    return @bitCast(@as(V4U64, @bitCast(v)) ^ mask);
}

fn hadamardF64Contiguous(x: []f64, b: usize) void {
    const sbit: u64 = 0x8000_0000_0000_0000;
    var i: usize = 0;
    while (i < b) : (i += 4) {
        const v: V4D = x[i..][0..4].*;
        const s1 = @shuffle(f64, v, undefined, [4]i32{ 1, 0, 3, 2 }) + xorSign4D(v, .{ 0, sbit, 0, sbit });
        x[i..][0..4].* = @shuffle(f64, s1, undefined, [4]i32{ 2, 3, 0, 1 }) + xorSign4D(s1, .{ 0, 0, sbit, sbit });
    }
    var h: usize = 4;
    while (h < b) : (h *= 2) {
        var blk: usize = 0;
        while (blk < b) : (blk += 2 * h) {
            var j: usize = blk;
            while (j < blk + h) : (j += 4) {
                const a: V4D = x[j..][0..4].*;
                const d: V4D = x[j + h ..][0..4].*;
                x[j..][0..4].* = a + d;
                x[j + h ..][0..4].* = a - d;
            }
        }
    }
    const vroot: V4D = @splat(@sqrt(@as(f64, @floatFromInt(b))));
    i = 0;
    while (i < b) : (i += 4) x[i..][0..4].* = @as(V4D, x[i..][0..4].*) / vroot;
}

fn hadamardF64Cols4(x: []f64, b: usize, stride: usize) void {
    var h: usize = 1;
    while (h < b) : (h *= 2) {
        var i: usize = 0;
        while (i < b) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a: V4D = x[j * stride ..][0..4].*;
                const d: V4D = x[(j + h) * stride ..][0..4].*;
                x[j * stride ..][0..4].* = a + d;
                x[(j + h) * stride ..][0..4].* = a - d;
            }
        }
    }
    const vroot: V4D = @splat(@sqrt(@as(f64, @floatFromInt(b))));
    for (0..b) |j| x[j * stride ..][0..4].* = @as(V4D, x[j * stride ..][0..4].*) / vroot;
}

/// Orthonormal Sylvester FWHT on one block of length `b` at element `stride`, in FP64.
pub fn hadamardF64(x: []f64, b: usize, stride: usize) void {
    if (stride == 1 and b >= 4 and (b & (b - 1)) == 0) {
        hadamardF64Contiguous(x, b);
        return;
    }
    var h: usize = 1;
    while (h < b) : (h *= 2) {
        var i: usize = 0;
        while (i < b) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = x[j * stride];
                const d = x[(j + h) * stride];
                x[j * stride] = a + d;
                x[(j + h) * stride] = a - d;
            }
        }
    }
    const root = @sqrt(@as(f64, @floatFromInt(b)));
    for (0..b) |j| x[j * stride] /= root;
}

/// Decodes a FITQ 2.0 matrix to original basis `[N, K]`: rotated FP32, FP64 FWHT + signs, single FP32 round.
pub fn decodeMatrixOriginal(
    c: ?Code,
    streams_or_u8: []const u8,
    s_row_f32: []const u8,
    sign_in_bits: []const u8,
    out_signs_bits: []const u8,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    unit: f32,
    out_nk: []f32,
    scratch_f64: []f64,
) void {
    std.debug.assert(scratch_f64.len >= n * k);
    decodeMatrixRotated(c, streams_or_u8, s_row_f32, n, k, unit, out_nk);
    const x = scratch_f64[0 .. n * k];
    var idx: usize = 0;
    while (idx + 4 <= n * k) : (idx += 4) {
        x[idx..][0..4].* = @as(V4D, @floatCast(@as(V4F, out_nk[idx..][0..4].*)));
    }
    while (idx < n * k) : (idx += 1) x[idx] = out_nk[idx];

    if (rot_in > 1) {
        for (0..n) |i| {
            const row = x[i * k ..][0..k];
            var j: usize = 0;
            while (j < k) : (j += rot_in) hadamardF64(row[j..], rot_in, 1);
            var col: usize = 0;
            while (col + 32 <= k) : (col += 32) {
                var sw = wordAt(sign_in_bits, col >> 5);
                if (sw == 0) continue;
                var bit_i: usize = 0;
                while (sw != 0) : (sw >>= 1) {
                    if ((sw & 1) != 0) row[col + bit_i] *= -1.0;
                    bit_i += 1;
                }
            }
            while (col < k) : (col += 1) if (signBit(sign_in_bits, col) == 1) {
                row[col] *= -1.0;
            };
        }
    }
    if (rot_out > 1) {
        var i: usize = 0;
        while (i < n) : (i += rot_out) {
            var col: usize = 0;
            while (col + 4 <= k) : (col += 4) hadamardF64Cols4(x[i * k + col ..], rot_out, k);
            while (col < k) : (col += 1) hadamardF64(x[i * k + col ..], rot_out, k);
        }
        const neg_v: V4D = @splat(-1.0);
        for (0..n) |row| if (signBit(out_signs_bits, row) == 1) {
            const dst_row = x[row * k ..][0..k];
            var col: usize = 0;
            while (col + 4 <= k) : (col += 4) dst_row[col..][0..4].* = @as(V4D, dst_row[col..][0..4].*) * neg_v;
            while (col < k) : (col += 1) dst_row[col] *= -1.0;
        };
    }
    idx = 0;
    while (idx + 4 <= n * k) : (idx += 4) {
        out_nk[idx..][0..4].* = @as(V4F, @floatCast(@as(V4D, x[idx..][0..4].*)));
    }
    while (idx < n * k) : (idx += 1) out_nk[idx] = @floatCast(x[idx]);
}

test "FITQ 2.0 SIMD decodeTile and FWHT match scalar reference bit for bit across all 15 codes" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0xF172_2026);
    var tile_bytes: [48 * 4]u8 = undefined;
    prng.random().bytes(&tile_bytes);
    for (std.enums.values(Code)) |code| {
        const s = code.spec();
        const n_steps = s.steps();
        const w_c = s.coarseWords();
        const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(s.L)) - 1;
        const wf = tile_bytes[4 * w_c ..];
        var want: [256]u8 = undefined;
        for (0..n_steps) |step| {
            const e = (step + 1) * @as(usize, s.kS);
            const w = (e - 1) >> 5;
            const p_w = wordAt(&tile_bytes, (w + w_c - 1) % w_c);
            const c_w = wordAt(&tile_bytes, w);
            const shift: u6 = @intCast(32 * (w + 1) - e);
            const xv: u32 = @intCast((((@as(u64, p_w) << 32) | @as(u64, c_w)) >> shift) & mask_l);
            const a = xv *% K0[step & 3];
            const b = xv *% K1[step & 3];
            const nib_s = struct {
                fn f(u: u32) u32 {
                    return (u & 0x0F0F0F0F) +% ((u >> 4) & 0x0F0F0F0F);
                }
            }.f;
            switch (s.fam) {
                .q2, .q3, .q4 => {
                    const cv = switch (s.fam) {
                        .q2 => nib_s(a),
                        .q3 => nib_s(a) +% (b & 0x0F0F0F0F),
                        .q4 => nib_s(a) +% nib_s(b),
                        else => unreachable,
                    };
                    const fv: u32 = switch (s.f_bits) {
                        0 => 0,
                        1 => (wordAt(wf, step >> 3) >> @intCast(step & 7)) & 0x01010101,
                        2 => (wordAt(wf, step >> 2) >> @intCast(2 * (step & 3))) & 0x03030303,
                        3 => blk: {
                            const gg = step >> 3;
                            const ss = step & 7;
                            const w0 = wordAt(wf, 3 * gg);
                            const w1 = wordAt(wf, 3 * gg + 1);
                            const w2 = if (ss >= 4) wordAt(wf, 3 * gg + 2) else 0;
                            break :blk switch (ss) {
                                0 => w0 & 0x07070707,
                                1 => (w0 >> 3) & 0x07070707,
                                2 => w1 & 0x07070707,
                                3 => (w1 >> 3) & 0x07070707,
                                4 => w2 & 0x07070707,
                                5 => (w2 >> 3) & 0x07070707,
                                6 => ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
                                else => ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
                            };
                        },
                        4 => (wordAt(wf, step >> 1) >> @intCast(4 * (step & 1))) & 0x0F0F0F0F,
                        else => unreachable,
                    };
                    const r = @as(u32, s.sc) *% cv +% @as(u32, s.delta) *% fv;
                    inline for (0..4) |ei| want[4 * step + ei] = @truncate(r >> (8 * ei));
                },
                .u4_v8, .q2_v8 => {
                    const ws = if (s.fam == .u4_v8) [2]u32{ a & 0x0F0F0F0F, (a >> 4) & 0x0F0F0F0F } else [2]u32{ nib_s(a), nib_s(b) };
                    inline for (0..2) |qi| {
                        const r = @as(u32, s.sc) *% ws[qi];
                        inline for (0..4) |ei| want[8 * step + 4 * qi + ei] = @truncate(r >> (8 * ei));
                    }
                },
                .v16_lin, .v16_tern => {
                    const src = if (s.fam == .v16_tern) a -% ((a >> 1) & 0x55555555) else a;
                    inline for (0..4) |qi| {
                        const r = @as(u32, s.sc) *% ((src >> (2 * qi)) & 0x03030303);
                        inline for (0..4) |ei| want[16 * step + 4 * qi + ei] = @truncate(r >> (8 * ei));
                    }
                },
            }
        }
        var got: [256]u8 = undefined;
        decodeTile(code, tile_bytes[0 .. @as(usize, s.W) * 4], &got);
        try t.expectEqualSlices(u8, &want, &got);
    }
    var a16: [16 * 16]f64 = undefined;
    for (&a16, 0..) |*v, i| v.* = if (i == 0) -0.0 else if (i == 1) 0.0 else prng.random().floatNorm(f64);
    var b16 = a16;
    hadamardF64(&a16, 16, 1);
    var h: usize = 1;
    while (h < 16) : (h *= 2) {
        var i: usize = 0;
        while (i < 16) : (i += 2 * h) for (i..i + h) |j| {
            const x0 = b16[j];
            const x1 = b16[j + h];
            b16[j] = x0 + x1;
            b16[j + h] = x0 - x1;
        };
    }
    for (0..16) |j| b16[j] /= @sqrt(@as(f64, 16.0));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(b16[0..16]), std.mem.sliceAsBytes(a16[0..16]));
    var col_a = a16;
    var col_b = a16;
    hadamardF64Cols4(&col_a, 16, 16);
    for (0..4) |c| hadamardF64(col_b[c..], 16, 16);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&col_b), std.mem.sliceAsBytes(&col_a));
}
