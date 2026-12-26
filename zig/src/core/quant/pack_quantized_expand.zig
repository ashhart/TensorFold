//! Vectorized host BF16 expansion for compressed-tensors pack-quantized INT4 and INT8 weights.
const std = @import("std");
const builtin = @import("builtin");
const bf16_round = @import("bf16_round");

const has_tbl16 = builtin.zig_backend != .stage2_c and
    (builtin.cpu.arch == .aarch64 or
        (builtin.cpu.arch == .x86_64 and (builtin.cpu.has(.x86, .avx) or builtin.cpu.has(.x86, .ssse3))));

const uzp_lo_16 = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, ~@as(i32, 0), ~@as(i32, 2), ~@as(i32, 4), ~@as(i32, 6), ~@as(i32, 8), ~@as(i32, 10), ~@as(i32, 12), ~@as(i32, 14) };
const uzp_hi_16 = [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, ~@as(i32, 1), ~@as(i32, 3), ~@as(i32, 5), ~@as(i32, 7), ~@as(i32, 9), ~@as(i32, 11), ~@as(i32, 13), ~@as(i32, 15) };
const zip_lo_16 = [16]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3), 4, ~@as(i32, 4), 5, ~@as(i32, 5), 6, ~@as(i32, 6), 7, ~@as(i32, 7) };
const zip_hi_16 = [16]i32{ 8, ~@as(i32, 8), 9, ~@as(i32, 9), 10, ~@as(i32, 10), 11, ~@as(i32, 11), 12, ~@as(i32, 12), 13, ~@as(i32, 13), 14, ~@as(i32, 14), 15, ~@as(i32, 15) };

/// Hardware 16-byte table lookup for index lanes in 0..15.
inline fn tbl16(table: @Vector(16, u8), idx: @Vector(16, u8)) @Vector(16, u8) {
    if (comptime builtin.cpu.arch == .aarch64) {
        return asm ("tbl %[out].16b, { %[tab].16b }, %[idx].16b"
            : [out] "=w" (-> @Vector(16, u8)),
            : [tab] "w" (table),
              [idx] "w" (idx),
        );
    } else if (comptime builtin.cpu.arch == .x86_64 and builtin.cpu.has(.x86, .avx)) {
        return asm ("vpshufb %[idx], %[tab], %[out]"
            : [out] "=x" (-> @Vector(16, u8)),
            : [tab] "x" (table),
              [idx] "x" (idx),
        );
    } else if (comptime builtin.cpu.arch == .x86_64 and builtin.cpu.has(.x86, .ssse3)) {
        var out = table;
        asm ("pshufb %[idx], %[out]"
            : [out] "+x" (out),
            : [idx] "x" (idx),
        );
        return out;
    }
    @compileError("tbl16 requires aarch64 NEON or x86_64 SSSE3/AVX");
}

/// Bit-exact IEEE round-to-nearest-even from non-NaN f32 to BF16 bits on little-endian hosts.
inline fn roundFinite8(v: @Vector(8, f32)) @Vector(8, u16) {
    const raw: @Vector(16, u16) = @bitCast(v);
    const lo: @Vector(8, u16) = @shuffle(u16, raw, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
    const hi: @Vector(8, u16) = @shuffle(u16, raw, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });
    const thresh: @Vector(8, u16) = @as(@Vector(8, u16), @splat(0x8000)) -% (hi & @as(@Vector(8, u16), @splat(1)));
    return hi +% @intFromBool(lo > thresh);
}

inline fn roundFinite4(v: @Vector(4, f32)) @Vector(4, u16) {
    const raw: @Vector(8, u16) = @bitCast(v);
    const lo: @Vector(4, u16) = @shuffle(u16, raw, undefined, [4]i32{ 0, 2, 4, 6 });
    const hi: @Vector(4, u16) = @shuffle(u16, raw, undefined, [4]i32{ 1, 3, 5, 7 });
    const thresh: @Vector(4, u16) = @as(@Vector(4, u16), @splat(0x8000)) -% (hi & @as(@Vector(4, u16), @splat(1)));
    return hi +% @intFromBool(lo > thresh);
}

/// Exact scalar group fallback for Inf/NaN BF16 scales where 0 * Inf or payload propagation needs bf16_round.bits.
noinline fn expandGroupScalar(
    comptime bits: u8,
    c_ptr: [*]const u8,
    o_ptr: [*]u16,
    gsize: usize,
    bias: i32,
    s: f32,
) void {
    if (bits == 4) {
        var off: usize = 0;
        while (off < gsize) : (off += 2) {
            const b = c_ptr[off / 2];
            o_ptr[off] = bf16_round.bits(@as(f32, @floatFromInt(@as(i32, b & 0xf) - bias)) * s);
            o_ptr[off + 1] = bf16_round.bits(@as(f32, @floatFromInt(@as(i32, b >> 4) - bias)) * s);
        }
    } else {
        for (0..gsize) |i| {
            o_ptr[i] = bf16_round.bits(@as(f32, @floatFromInt(@as(i32, c_ptr[i]) - bias)) * s);
        }
    }
}

inline fn dequant16I8(diff: @Vector(16, i8), scale_v: @Vector(8, f32), out: *[16]u16) void {
    const d0: @Vector(8, i8) = @shuffle(i8, diff, undefined, [8]i32{ 0, 1, 2, 3, 4, 5, 6, 7 });
    const d1: @Vector(8, i8) = @shuffle(i8, diff, undefined, [8]i32{ 8, 9, 10, 11, 12, 13, 14, 15 });
    out[0..8].* = roundFinite8(@as(@Vector(8, f32), @floatFromInt(d0)) * scale_v);
    out[8..16].* = roundFinite8(@as(@Vector(8, f32), @floatFromInt(d1)) * scale_v);
}

inline fn dequant16I16(q: @Vector(16, u8), bias_v: @Vector(16, i16), scale_v: @Vector(8, f32), out: *[16]u16) void {
    const diff: @Vector(16, i16) = @as(@Vector(16, i16), q) - bias_v;
    const d0: @Vector(8, i16) = @shuffle(i16, diff, undefined, [8]i32{ 0, 1, 2, 3, 4, 5, 6, 7 });
    const d1: @Vector(8, i16) = @shuffle(i16, diff, undefined, [8]i32{ 8, 9, 10, 11, 12, 13, 14, 15 });
    out[0..8].* = roundFinite8(@as(@Vector(8, f32), @floatFromInt(d0)) * scale_v);
    out[8..16].* = roundFinite8(@as(@Vector(8, f32), @floatFromInt(d1)) * scale_v);
}

inline fn expandInt4GroupTbl(c_ptr: [*]const u8, o_ptr: [*]u16, gsize: usize, bias: u32, s: f32) void {
    const f_idx0: @Vector(8, f32) = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const f_idx1: @Vector(8, f32) = .{ 8, 9, 10, 11, 12, 13, 14, 15 };
    const bias_f: @Vector(8, f32) = @splat(@floatFromInt(bias));
    const scale_v: @Vector(8, f32) = @splat(s);
    const r0 = roundFinite8((f_idx0 - bias_f) * scale_v);
    const r1 = roundFinite8((f_idx1 - bias_f) * scale_v);
    const l0: @Vector(16, u8) = @bitCast(r0);
    const l1: @Vector(16, u8) = @bitCast(r1);
    const lut_lo = @shuffle(u8, l0, l1, uzp_lo_16);
    const lut_hi = @shuffle(u8, l0, l1, uzp_hi_16);
    var off: usize = 0;
    while (off + 32 <= gsize) : (off += 32) {
        const raw: @Vector(16, u8) = c_ptr[off / 2 ..][0..16].*;
        const lo: @Vector(16, u8) = raw & @as(@Vector(16, u8), @splat(0x0f));
        const hi: @Vector(16, u8) = raw >> @as(@Vector(16, u8), @splat(4));
        const q0 = @shuffle(u8, lo, hi, zip_lo_16);
        const q1 = @shuffle(u8, lo, hi, zip_hi_16);
        const b0_lo = tbl16(lut_lo, q0);
        const b0_hi = tbl16(lut_hi, q0);
        const b1_lo = tbl16(lut_lo, q1);
        const b1_hi = tbl16(lut_hi, q1);
        o_ptr[off..][0..8].* = @bitCast(@shuffle(u8, b0_lo, b0_hi, zip_lo_16));
        o_ptr[off + 8 ..][0..8].* = @bitCast(@shuffle(u8, b0_lo, b0_hi, zip_hi_16));
        o_ptr[off + 16 ..][0..8].* = @bitCast(@shuffle(u8, b1_lo, b1_hi, zip_lo_16));
        o_ptr[off + 24 ..][0..8].* = @bitCast(@shuffle(u8, b1_lo, b1_hi, zip_hi_16));
    }
    if (off < gsize) {
        var lut: [16]u16 = undefined;
        lut[0..8].* = r0;
        lut[8..16].* = r1;
        while (off < gsize) : (off += 8) {
            inline for (0..4) |bi| {
                const b = c_ptr[off / 2 + bi];
                o_ptr[off + bi * 2] = lut[b & 0xf];
                o_ptr[off + bi * 2 + 1] = lut[b >> 4];
            }
        }
    }
}

inline fn expandInt4GroupDirect(c_ptr: [*]const u8, o_ptr: [*]u16, gsize: usize, bias: u32, s: f32) void {
    const bias_v: @Vector(16, i8) = @splat(@intCast(bias));
    const scale_v: @Vector(8, f32) = @splat(s);
    var off: usize = 0;
    while (off + 32 <= gsize) : (off += 32) {
        const raw: @Vector(16, u8) = c_ptr[off / 2 ..][0..16].*;
        const lo: @Vector(16, i8) = @as(@Vector(16, i8), @bitCast(raw & @as(@Vector(16, u8), @splat(0x0f)))) - bias_v;
        const hi: @Vector(16, i8) = @as(@Vector(16, i8), @bitCast(raw >> @as(@Vector(16, u8), @splat(4)))) - bias_v;
        dequant16I8(@shuffle(i8, lo, hi, zip_lo_16), scale_v, o_ptr[off..][0..16]);
        dequant16I8(@shuffle(i8, lo, hi, zip_hi_16), scale_v, o_ptr[off + 16 ..][0..16]);
    }
    const bias8: @Vector(8, i8) = @splat(@intCast(bias));
    while (off < gsize) : (off += 8) {
        const b = c_ptr[off / 2 ..][0..4];
        const q: @Vector(8, i8) = .{
            @intCast(b[0] & 0xf), @intCast(b[0] >> 4),
            @intCast(b[1] & 0xf), @intCast(b[1] >> 4),
            @intCast(b[2] & 0xf), @intCast(b[2] >> 4),
            @intCast(b[3] & 0xf), @intCast(b[3] >> 4),
        };
        o_ptr[off..][0..8].* = roundFinite8(@as(@Vector(8, f32), @floatFromInt(q - bias8)) * scale_v);
    }
}

fn expandInt4(
    comptime symmetric: bool,
    comptime use_tbl: bool,
    n: usize,
    k: usize,
    gsize: usize,
    codes: []const u8,
    scales: []const u8,
    zeros: []const u8,
    out: []u16,
) void {
    const groups = k / gsize;
    const row_code_bytes = k / 2;
    if (gsize == 32) {
        for (0..n) |j| {
            const c_row = codes[j * row_code_bytes ..];
            const s_row = scales[j * groups * 2 ..];
            const o_row = out[j * k ..];
            const z_row = if (!symmetric) zeros[(j / 8) * groups * 4 ..] else &.{};
            const z_shift: u5 = @intCast((j % 8) * 4);
            for (0..groups) |g| {
                const sb = std.mem.readInt(u16, s_row[g * 2 ..][0..2], .little);
                const s = bf16_round.value(sb);
                const bias: u32 = if (symmetric) 8 else (std.mem.readInt(u32, z_row[g * 4 ..][0..4], .little) >> z_shift) & 0xf;
                if ((sb & 0x7f80) == 0x7f80) {
                    expandGroupScalar(4, c_row.ptr + g * 16, o_row.ptr + g * 32, 32, @intCast(bias), s);
                } else if (use_tbl) {
                    expandInt4GroupTbl(c_row.ptr + g * 16, o_row.ptr + g * 32, 32, bias, s);
                } else {
                    expandInt4GroupDirect(c_row.ptr + g * 16, o_row.ptr + g * 32, 32, bias, s);
                }
            }
        }
        return;
    }
    const gbytes = gsize / 2;
    for (0..n) |j| {
        const c_row = codes[j * row_code_bytes ..];
        const s_row = scales[j * groups * 2 ..];
        const o_row = out[j * k ..];
        const z_row = if (!symmetric) zeros[(j / 8) * groups * 4 ..] else &.{};
        const z_shift: u5 = @intCast((j % 8) * 4);
        for (0..groups) |g| {
            const sb = std.mem.readInt(u16, s_row[g * 2 ..][0..2], .little);
            const s = bf16_round.value(sb);
            const bias: u32 = if (symmetric) 8 else (std.mem.readInt(u32, z_row[g * 4 ..][0..4], .little) >> z_shift) & 0xf;
            if ((sb & 0x7f80) == 0x7f80) {
                expandGroupScalar(4, c_row.ptr + g * gbytes, o_row.ptr + g * gsize, gsize, @intCast(bias), s);
            } else if (use_tbl) {
                expandInt4GroupTbl(c_row.ptr + g * gbytes, o_row.ptr + g * gsize, gsize, bias, s);
            } else {
                expandInt4GroupDirect(c_row.ptr + g * gbytes, o_row.ptr + g * gsize, gsize, bias, s);
            }
        }
    }
}

fn expandInt8(
    comptime symmetric: bool,
    n: usize,
    k: usize,
    gsize: usize,
    codes: []const u8,
    scales: []const u8,
    zeros: []const u8,
    out: []u16,
) void {
    const groups = k / gsize;
    const flip16: @Vector(16, u8) = @splat(0x80);
    const flip4: @Vector(4, u8) = @splat(0x80);
    for (0..n) |j| {
        const c_row = codes[j * k ..];
        const s_row = scales[j * groups * 2 ..];
        const o_row = out[j * k ..];
        const z_row = if (!symmetric) zeros[(j / 4) * groups * 4 ..] else &.{};
        const z_lane: usize = j % 4;
        for (0..groups) |g| {
            const sb = std.mem.readInt(u16, s_row[g * 2 ..][0..2], .little);
            const s = bf16_round.value(sb);
            const bias: i16 = if (symmetric) 128 else z_row[g * 4 + z_lane];
            const base = g * gsize;
            if ((sb & 0x7f80) == 0x7f80) {
                expandGroupScalar(8, c_row.ptr + base, o_row.ptr + base, gsize, bias, s);
                continue;
            }
            const scale8: @Vector(8, f32) = @splat(s);
            const scale4: @Vector(4, f32) = @splat(s);
            var off: usize = 0;
            if (symmetric) {
                while (off + 32 <= gsize) : (off += 32) {
                    const q0: @Vector(16, u8) = c_row[base + off ..][0..16].*;
                    const q1: @Vector(16, u8) = c_row[base + off + 16 ..][0..16].*;
                    dequant16I8(@bitCast(q0 ^ flip16), scale8, o_row[base + off ..][0..16]);
                    dequant16I8(@bitCast(q1 ^ flip16), scale8, o_row[base + off + 16 ..][0..16]);
                }
                if (off + 16 <= gsize) {
                    const q0: @Vector(16, u8) = c_row[base + off ..][0..16].*;
                    dequant16I8(@bitCast(q0 ^ flip16), scale8, o_row[base + off ..][0..16]);
                    off += 16;
                }
                while (off < gsize) : (off += 4) {
                    const q: @Vector(4, u8) = c_row[base + off ..][0..4].*;
                    const d: @Vector(4, i8) = @bitCast(q ^ flip4);
                    o_row[base + off ..][0..4].* = roundFinite4(@as(@Vector(4, f32), @floatFromInt(d)) * scale4);
                }
            } else {
                const bias16: @Vector(16, i16) = @splat(bias);
                const bias4: @Vector(4, i16) = @splat(bias);
                while (off + 32 <= gsize) : (off += 32) {
                    dequant16I16(c_row[base + off ..][0..16].*, bias16, scale8, o_row[base + off ..][0..16]);
                    dequant16I16(c_row[base + off + 16 ..][0..16].*, bias16, scale8, o_row[base + off + 16 ..][0..16]);
                }
                if (off + 16 <= gsize) {
                    dequant16I16(c_row[base + off ..][0..16].*, bias16, scale8, o_row[base + off ..][0..16]);
                    off += 16;
                }
                while (off < gsize) : (off += 4) {
                    const q: @Vector(4, u8) = c_row[base + off ..][0..4].*;
                    const d: @Vector(4, i16) = @as(@Vector(4, i16), q) - bias4;
                    o_row[base + off ..][0..4].* = roundFinite4(@as(@Vector(4, f32), @floatFromInt(d)) * scale4);
                }
            }
        }
    }
}

/// Expands validated pack-quantized INT4 or INT8 weights to bit-exact BF16 on little-endian hosts.
pub fn expand(
    bits: u8,
    gsize: usize,
    symmetric: bool,
    n: usize,
    k: usize,
    codes: []const u8,
    scales: []const u8,
    zeros: []const u8,
    out: []u16,
) void {
    if (n == 0 or k == 0) return;
    if (bits == 4) {
        if (symmetric) {
            expandInt4(true, has_tbl16, n, k, gsize, codes, scales, zeros, out);
        } else {
            expandInt4(false, has_tbl16, n, k, gsize, codes, scales, zeros, out);
        }
    } else {
        std.debug.assert(bits == 8);
        if (symmetric) {
            expandInt8(true, n, k, gsize, codes, scales, zeros, out);
        } else {
            expandInt8(false, n, k, gsize, codes, scales, zeros, out);
        }
    }
}

test "pack-quantized: SIMD expand matches scalar bf16_round across all 65,536 BF16 scales" {
    var codes_i4: [16]u8 = undefined;
    for (0..16) |i| codes_i4[i] = @intCast((i & 0xf) | (((15 - i) & 0xf) << 4));
    var out_fast: [32]u16 = undefined;
    var out_direct: [32]u16 = undefined;
    var out_ref: [32]u16 = undefined;
    var scale_buf: [2]u8 = undefined;
    var zero_buf: [4]u8 = undefined;
    const z_samples = [_]u32{ 0, 5, 8, 15 };
    for (0..65536) |sb_i| {
        const sb: u16 = @intCast(sb_i);
        std.mem.writeInt(u16, &scale_buf, sb, .little);
        const z_raw = z_samples[sb_i & 3];
        std.mem.writeInt(u32, &zero_buf, z_raw, .little);
        const s = bf16_round.value(sb);
        expandGroupScalar(4, &codes_i4, &out_ref, 32, @intCast(z_raw), s);
        expand(4, 32, false, 1, 32, &codes_i4, &scale_buf, &zero_buf, &out_fast);
        try std.testing.expectEqualSlices(u16, &out_ref, &out_fast);
        expandInt4(false, false, 1, 32, 32, &codes_i4, &scale_buf, &zero_buf, &out_direct);
        try std.testing.expectEqualSlices(u16, &out_ref, &out_direct);
    }
}

test "pack-quantized: INT8 SIMD expand matches scalar bf16_round across all 256 codes and edge scales" {
    var codes: [256]u8 = undefined;
    for (&codes, 0..) |*c, i| c.* = @intCast(i);
    const edge_scales = [_]u16{
        0x0000, 0x8000, 0x0001, 0x007f, 0x8001, 0x807f, 0x0080, 0x3b55, 0x3c00,
        0x3f80, 0x3f81, 0x3f83, 0xbf81, 0x4049, 0x7f7e, 0x7f7f, 0xff7f, 0x7f80,
        0xff80, 0x7f81, 0x7fc0, 0x7fff, 0xff81, 0xffc0, 0xffff,
    };
    const zeros_vals = [_]u8{ 0, 1, 63, 127, 128, 254, 255 };
    var out_fast: [256]u16 = undefined;
    var out_ref: [256]u16 = undefined;
    var scale_buf: [2]u8 = undefined;
    for (edge_scales) |sb| {
        std.mem.writeInt(u16, &scale_buf, sb, .little);
        const s = bf16_round.value(sb);
        expandGroupScalar(8, &codes, &out_ref, 256, 128, s);
        expand(8, 256, true, 1, 256, &codes, &scale_buf, &.{}, &out_fast);
        try std.testing.expectEqualSlices(u16, &out_ref, &out_fast);
        for (zeros_vals) |zv| {
            const zbuf = [4]u8{ zv, 0, 0, 0 };
            expandGroupScalar(8, &codes, &out_ref, 256, zv, s);
            expand(8, 256, false, 1, 256, &codes, &scale_buf, &zbuf, &out_fast);
            try std.testing.expectEqualSlices(u16, &out_ref, &out_fast);
        }
    }
}

test "pack-quantized: non-32-multiple group tails and direct path match scalar bit for bit" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x9a11_7a11);
    const rng = prng.random();
    for ([_]usize{ 8, 16, 24, 40, 48, 64, 96, 128 }) |gsize| {
        for ([_]bool{ false, true }) |sym| {
            const n: usize = 16;
            const k: usize = gsize * 3;
            const groups = k / gsize;
            const codes = try a.alloc(u8, n * (k / 2));
            defer a.free(codes);
            rng.bytes(codes);
            const scales = try a.alloc(u8, n * groups * 2);
            defer a.free(scales);
            rng.bytes(scales);
            const zeros = if (!sym) try a.alloc(u8, (n / 8) * groups * 4) else &[_]u8{};
            defer if (!sym) a.free(zeros);
            if (!sym) rng.bytes(@constCast(zeros));
            const out_tbl = try a.alloc(u16, n * k);
            defer a.free(out_tbl);
            const out_dir = try a.alloc(u16, n * k);
            defer a.free(out_dir);
            const out_ref = try a.alloc(u16, n * k);
            defer a.free(out_ref);
            for (0..n) |j| for (0..groups) |g| {
                const sb = std.mem.readInt(u16, scales[(j * groups + g) * 2 ..][0..2], .little);
                const z: i32 = if (sym) 8 else @intCast((std.mem.readInt(u32, zeros[((j / 8) * groups + g) * 4 ..][0..4], .little) >> @intCast((j % 8) * 4)) & 0xf);
                expandGroupScalar(4, codes.ptr + j * (k / 2) + g * (gsize / 2), out_ref.ptr + j * k + g * gsize, gsize, z, bf16_round.value(sb));
            };
            expand(4, gsize, sym, n, k, codes, scales, zeros, out_tbl);
            try std.testing.expectEqualSlices(u16, out_ref, out_tbl);
            if (sym) {
                expandInt4(true, false, n, k, gsize, codes, scales, zeros, out_dir);
            } else {
                expandInt4(false, false, n, k, gsize, codes, scales, zeros, out_dir);
            }
            try std.testing.expectEqualSlices(u16, out_ref, out_dir);
        }
    }
    for ([_]usize{ 4, 8, 12, 16, 20, 24, 36, 48, 64, 128 }) |gsize| {
        for ([_]bool{ false, true }) |sym| {
            const n: usize = 8;
            const k: usize = gsize * 3;
            const groups = k / gsize;
            const codes = try a.alloc(u8, n * k);
            defer a.free(codes);
            rng.bytes(codes);
            const scales = try a.alloc(u8, n * groups * 2);
            defer a.free(scales);
            rng.bytes(scales);
            const zeros = if (!sym) try a.alloc(u8, (n / 4) * groups * 4) else &[_]u8{};
            defer if (!sym) a.free(zeros);
            if (!sym) rng.bytes(@constCast(zeros));
            const out_fast = try a.alloc(u16, n * k);
            defer a.free(out_fast);
            const out_ref = try a.alloc(u16, n * k);
            defer a.free(out_ref);
            for (0..n) |j| for (0..groups) |g| {
                const sb = std.mem.readInt(u16, scales[(j * groups + g) * 2 ..][0..2], .little);
                const z: i32 = if (sym) 128 else zeros[((j / 4) * groups + g) * 4 + (j % 4)];
                expandGroupScalar(8, codes.ptr + j * k + g * gsize, out_ref.ptr + j * k + g * gsize, gsize, z, bf16_round.value(sb));
            };
            expand(8, gsize, sym, n, k, codes, scales, zeros, out_fast);
            try std.testing.expectEqualSlices(u16, out_ref, out_fast);
        }
    }
}
