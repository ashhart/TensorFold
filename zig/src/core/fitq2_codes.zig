//! FITQ 2.0 code table, tile decoder, input-major matrix decode, and FP64 Hadamard unrotation.

const std = @import("std");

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

inline fn nib(u: u32) u32 {
    return (u & 0x0F0F0F0F) +% ((u >> 4) & 0x0F0F0F0F);
}

inline fn fineWord(wf: []const u8, t: usize, comptime f_bits: u8) u32 {
    return switch (f_bits) {
        0 => 0,
        1 => (wordAt(wf, t >> 3) >> @intCast(t & 7)) & 0x01010101,
        2 => (wordAt(wf, t >> 2) >> @intCast(2 * (t & 3))) & 0x03030303,
        3 => blk: {
            const g = t >> 3;
            const s = t & 7;
            const w0 = wordAt(wf, 3 * g);
            const w1 = wordAt(wf, 3 * g + 1);
            const w2 = if (s >= 4) wordAt(wf, 3 * g + 2) else 0;
            break :blk switch (s) {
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
        4 => (wordAt(wf, t >> 1) >> @intCast(4 * (t & 1))) & 0x0F0F0F0F,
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
    const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << s.L) - 1;
    std.debug.assert(tile_bytes.len >= @as(usize, s.W) * 4);
    const wf = tile_bytes[4 * w_c ..];

    for (0..n_steps) |t| {
        const e = (t + 1) * @as(usize, s.kS);
        const w = (e - 1) >> 5;
        const p_w = wordAt(tile_bytes, (w + w_c - 1) % w_c);
        const c_w = wordAt(tile_bytes, w);
        const shift: u6 = @intCast(32 * (w + 1) - e);
        const x: u32 = @intCast((((@as(u64, p_w) << 32) | @as(u64, c_w)) >> shift) & mask_l);
        const phase = t & 3;
        const a = x *% K0[phase];
        const b = x *% K1[phase];

        switch (comptime s.fam) {
            .q2, .q3, .q4 => {
                const cv: u32 = switch (comptime s.fam) {
                    .q2 => nib(a),
                    .q3 => nib(a) +% (b & 0x0F0F0F0F),
                    .q4 => nib(a) +% nib(b),
                    else => unreachable,
                };
                const fv = fineWord(wf, t, s.f_bits);
                const r = @as(u32, s.sc) *% cv +% @as(u32, s.delta) *% fv;
                inline for (0..4) |ei| q[4 * t + ei] = @truncate(r >> (8 * ei));
            },
            .u4_v8, .q2_v8 => {
                const ws = if (comptime s.fam == .u4_v8)
                    [2]u32{ a & 0x0F0F0F0F, (a >> 4) & 0x0F0F0F0F }
                else
                    [2]u32{ nib(a), nib(b) };
                inline for (0..2) |qi| {
                    const r = @as(u32, s.sc) *% ws[qi];
                    inline for (0..4) |ei| q[8 * t + 4 * qi + ei] = @truncate(r >> (8 * ei));
                }
            },
            .v16_lin, .v16_tern => {
                const src = if (comptime s.fam == .v16_tern) a -% ((a >> 1) & 0x55555555) else a;
                inline for (0..4) |qi| {
                    const r = @as(u32, s.sc) *% ((src >> (2 * qi)) & 0x03030303);
                    inline for (0..4) |ei| q[16 * t + 4 * qi + ei] = @truncate(r >> (8 * ei));
                }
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
        var tile: [256]u8 = undefined;
        for (0..tk) |tki| {
            for (0..tn) |tni| {
                const off = (tki * tn + tni) * tile_bytes;
                decodeTile(code, streams_or_u8[off..][0..tile_bytes], &tile);
                for (0..16) |r| {
                    const row = 16 * tni + r;
                    const sr: f32 = @bitCast(wordAt(s_row_f32, row));
                    const dst = out_nk[row * k + 16 * tki ..][0..16];
                    const src = tile[16 * r ..][0..16];
                    for (dst, src) |*o, qv| o.* = weight(s, qv, unit, sr);
                }
            }
        }
    } else {
        std.debug.assert(streams_or_u8.len >= n * k);
        for (0..n) |row| {
            const sr: f32 = @bitCast(wordAt(s_row_f32, row));
            const dst = out_nk[row * k ..][0..k];
            const src = streams_or_u8[row * k ..][0..k];
            for (dst, src) |*o, uv| o.* = plain8Weight(uv, sr);
        }
    }
}

/// Orthonormal Sylvester FWHT on one block of length `b` at element `stride`, in FP64.
pub fn hadamardF64(x: []f64, b: usize, stride: usize) void {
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
    for (x, out_nk[0 .. n * k]) |*d, s| d.* = s;
    if (rot_in > 1) {
        for (0..n) |i| {
            const row = x[i * k ..][0..k];
            var j: usize = 0;
            while (j < k) : (j += rot_in) hadamardF64(row[j..], rot_in, 1);
            for (row, 0..) |*v, col| if (signBit(sign_in_bits, col) == 1) {
                v.* *= -1.0;
            };
        }
    }
    if (rot_out > 1) {
        var i: usize = 0;
        while (i < n) : (i += rot_out) {
            for (0..k) |col| hadamardF64(x[i * k + col ..], rot_out, k);
        }
        for (0..n) |row| if (signBit(out_signs_bits, row) == 1) {
            for (x[row * k ..][0..k]) |*v| v.* *= -1.0;
        };
    }
    for (out_nk[0 .. n * k], x) |*o, v| o.* = @floatCast(v);
}
