//! The TFQ5 CPU reference codec: tile packing and lane-exact decode, FWHT-128, dequantization and matvec.

const std = @import("std");
const lut_shift = @import("tfq5_format.zig").lut_shift;
const mul_const = @import("tfq5_format.zig").mul_const;
const seed_init = @import("tfq5_format.zig").seed_init;
const Error = @import("tfq5_format.zig").Error;
const validRateX2 = @import("tfq5_format.zig").validRateX2;
const rateKEven = @import("tfq5_format.zig").rateKEven;
const rateKOdd = @import("tfq5_format.zig").rateKOdd;
const tileU32Words = @import("tfq5_format.zig").tileU32Words;

// ============================================================================
// CPU Reference TFQ5 Codec & Decode (Bit-Exact with reference/tfq5_trellis.py)
// ============================================================================
pub fn f16BitsToF32(h: u16) f32 {
    const f: f16 = @bitCast(h);
    return @floatCast(f);
}

pub fn f32ToF16Bits(f: f32) u16 {
    const clamped = std.math.clamp(f, -65504.0, 65504.0);
    const h: f16 = @floatCast(clamped);
    return @bitCast(h);
}

pub const TilePlacement = struct {
    out_r: u32,
    in_c: u32,
};

pub inline fn placement(p: u32) TilePlacement {
    const l = p >> 3;
    const j = p & 7;
    return .{
        .out_r = (l >> 2) + 8 * (j >> 2),
        .in_c = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1),
    };
}

pub fn packTileSymbols(syms: *const [256]u32, rate_x2: u32, words_out: []u32) void {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    @memset(words_out[0..nw], 0);
    var bit_pos: u32 = 0;
    for (0..256) |p_us| {
        const p: u32 = @intCast(p_us);
        const k: u32 = if ((p & 1) != 0) ko else ke;
        const mask: u32 = (@as(u32, 1) << @intCast(k)) - 1;
        const sym = syms[p_us] & mask;
        var b: i32 = @as(i32, @intCast(k)) - 1;
        while (b >= 0) : (b -= 1) {
            if (((sym >> @intCast(b)) & 1) != 0) {
                const w = bit_pos >> 5;
                const off: u5 = @intCast(31 - (bit_pos & 31));
                words_out[w] |= (@as(u32, 1) << off);
            }
            bit_pos += 1;
        }
    }
}

pub fn decodeTileStatesLaneExact(words: []const u32, rate_x2: u32) [256]u32 {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    var states: [256]u32 = undefined;

    for (0..32) |l_us| {
        const l: u32 = @intCast(l_us);
        const b0: u32 = 16 + 4 * l * rate_x2 + ke;
        const widx: u32 = b0 >> 5;
        const off: u6 = @intCast(b0 & 31);

        const t0: u32 = if (widx == 0) seed_init else if (widx <= nw) words[widx - 1] else 0;
        const t1: u32 = if (widx + 1 <= nw) words[widx] else 0;
        const t2: u32 = if (widx + 2 <= nw) words[widx + 1] else 0;

        const hi: u64 = (@as(u64, t0) << 32) | @as(u64, t1);
        const bits: u64 = (hi << off) | ((@as(u64, t2) << off) >> 32);

        for (0..4) |pair_us| {
            const pair: u32 = @intCast(pair_us);
            const sh_e: u6 = @intCast(48 - pair * rate_x2);
            const sh_o: u6 = @intCast(48 - pair * rate_x2 - ko);
            states[8 * l_us + 2 * pair_us] = @intCast((bits >> sh_e) & 0xFFFF);
            states[8 * l_us + 2 * pair_us + 1] = @intCast((bits >> sh_o) & 0xFFFF);
        }
    }
    return states;
}

// Decodes one 16x16 tile into row-major [16, 16] FP16 bit patterns (u16).
pub fn decodeTileFp16Bits(words: []const u32, rate_x2: u32, lut_fp16: *const [2048]u16) [256]u16 {
    const states = decodeTileStatesLaneExact(words, rate_x2);
    var tile: [256]u16 = undefined;
    for (0..256) |p_us| {
        const st = states[p_us];
        const idx: usize = @intCast((st *% mul_const) >> lut_shift);
        const pl = placement(@intCast(p_us));
        tile[pl.out_r * 16 + pl.in_c] = lut_fp16[idx];
    }
    return tile;
}

pub fn decodeTileFp16(words: []const u32, rate_x2: u32, lut_fp16: *const [2048]u16) [256]f32 {
    const bits = decodeTileFp16Bits(words, rate_x2, lut_fp16);
    var tile: [256]f32 = undefined;
    for (0..256) |i| tile[i] = f16BitsToF32(bits[i]);
    return tile;
}

pub fn fwht128Vec(v: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = v[i + j];
                const b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const inv = 1.0 / @sqrt(128.0);
    for (v) |*x| x.* *= inv;
}

pub fn fwht128_2d(blk: *[128 * 128]f64) void {
    for (0..128) |r| {
        fwht128Vec(blk[r * 128 ..][0..128]);
    }
    var col: [128]f64 = undefined;
    for (0..128) |c| {
        for (0..128) |r| col[r] = blk[r * 128 + c];
        fwht128Vec(&col);
        for (0..128) |r| blk[r * 128 + c] = col[r];
    }
}

pub fn dequantizeMatrixMixed(
    a: std.mem.Allocator,
    words: []const u32,
    scales_f16: []const u16,
    R: u32,
    C: u32,
    rowblk_rates: []const u8,
    rowblk_word_offs: []const u64,
    lut_fp16: *const [2048]u16,
    su_f16: ?[]const u16,
    sv_f16: ?[]const u16,
) ![]f32 {
    if ((R & 127) != 0 or (C & 127) != 0) return error.Tfq5BadTensorMeta;
    const nbr: usize = R / 128;
    const nbc: usize = C / 128;
    if (rowblk_rates.len != nbr or rowblk_word_offs.len != nbr + 1) return error.Tfq5BadRowblkMeta;
    const expected_scales = std.math.mul(usize, nbr, nbc) catch return error.Tfq5BadBounds;
    if (scales_f16.len != expected_scales) return error.Tfq5BadBounds;
    if (su_f16) |su| {
        if (su.len < C) return error.Tfq5BadBounds;
    }
    if (sv_f16) |sv| {
        if (sv.len < R) return error.Tfq5BadBounds;
    }
    for (0..nbr) |br| {
        const r2: u32 = rowblk_rates[br];
        if (!validRateX2(r2)) return error.Tfq5BadRate;
        const rb_off = std.math.cast(usize, rowblk_word_offs[br]) orelse return error.Tfq5BadBounds;
        const blk_words = std.math.mul(usize, 64, tileU32Words(r2)) catch return error.Tfq5BadBounds;
        const row_words = std.math.mul(usize, nbc, blk_words) catch return error.Tfq5BadBounds;
        const row_end = std.math.add(usize, rb_off, row_words) catch return error.Tfq5BadBounds;
        if (row_end > words.len) return error.Tfq5BadBounds;
    }

    const out_len = std.math.mul(usize, R, C) catch return error.Tfq5BadBounds;
    const out = try a.alloc(f32, out_len);
    errdefer a.free(out);

    var q_blk: [128 * 128]f64 = undefined;
    for (0..nbr) |br| {
        const r2: u32 = rowblk_rates[br];
        if (!validRateX2(r2)) return error.Tfq5BadRate;
        const tw = tileU32Words(r2);
        const rb_off: usize = @intCast(rowblk_word_offs[br]);
        for (0..nbc) |bc| {
            const blk_off = rb_off + bc * 64 * tw;
            const sc: f64 = @floatCast(f16BitsToF32(scales_f16[br * nbc + bc]));
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_off = blk_off + (8 * tc8 + tr8) * tw;
                    const tile = decodeTileFp16(words[t_off .. t_off + tw], r2, lut_fp16);
                    for (0..16) |r_loc| {
                        for (0..16) |c_loc| {
                            q_blk[(tr8 * 16 + r_loc) * 128 + (tc8 * 16 + c_loc)] =
                                @as(f64, tile[r_loc * 16 + c_loc]) * sc;
                        }
                    }
                }
            }
            fwht128_2d(&q_blk);
            for (0..128) |r_loc| {
                const rg = br * 128 + r_loc;
                const sv_val: f64 = if (sv_f16) |sv| @floatCast(f16BitsToF32(sv[rg])) else 1.0;
                for (0..128) |c_loc| {
                    const cg = bc * 128 + c_loc;
                    const su_val: f64 = if (su_f16) |su| @floatCast(f16BitsToF32(su[cg])) else 1.0;
                    out[rg * C + cg] = @floatCast(q_blk[r_loc * 128 + c_loc] * sv_val * su_val);
                }
            }
        }
    }
    return out;
}

pub fn dequantizeMatrix(
    a: std.mem.Allocator,
    words: []const u32,
    scales_f16: []const u16,
    R: u32,
    C: u32,
    rate_x2: u32,
    lut_fp16: *const [2048]u16,
    su_f16: ?[]const u16,
    sv_f16: ?[]const u16,
) ![]f32 {
    if (!validRateX2(rate_x2)) return error.Tfq5BadRate;
    const nbr = R / 128;
    const nbc = C / 128;
    const rates = try a.alloc(u8, nbr);
    defer a.free(rates);
    @memset(rates, @intCast(rate_x2));
    const offs = try a.alloc(u64, nbr + 1);
    defer a.free(offs);
    for (0..nbr + 1) |br| {
        offs[br] = @as(u64, br) * @as(u64, nbc) * 256 * @as(u64, rate_x2);
    }
    return dequantizeMatrixMixed(a, words, scales_f16, R, C, rates, offs, lut_fp16, su_f16, sv_f16);
}

// Fast CPU reference matvec matching GPU shader flow:
//   x_rot = H_128(su * x) -> y_rot = sum_bc scale[br,bc] * Q_blk @ x_rot_bc -> y = sv * H_128(y_rot)
pub fn matvecRef(
    words: []const u32,
    scales_f16: []const u16,
    R: u32,
    C: u32,
    rate_x2: u32,
    lut_fp16: *const [2048]u16,
    su_f16: ?[]const u16,
    sv_f16: ?[]const u16,
    x_f32: []const f32,
    y_out: []f32,
) Error!void {
    if ((R & 127) != 0 or (C & 127) != 0 or !validRateX2(rate_x2)) return error.Tfq5BadTensorMeta;
    if (x_f32.len < C or y_out.len < R) return error.Tfq5BadBounds;
    if (su_f16) |su| {
        if (su.len < C) return error.Tfq5BadBounds;
    }
    if (sv_f16) |sv| {
        if (sv.len < R) return error.Tfq5BadBounds;
    }
    const nbr: usize = R / 128;
    const nbc: usize = C / 128;
    const tw: usize = tileU32Words(rate_x2);
    const n_blocks = std.math.mul(usize, nbr, nbc) catch return error.Tfq5BadBounds;
    if (scales_f16.len < n_blocks) return error.Tfq5BadBounds;
    const blk_words = std.math.mul(usize, 64, tw) catch return error.Tfq5BadBounds;
    const need_words = std.math.mul(usize, n_blocks, blk_words) catch return error.Tfq5BadBounds;
    if (words.len < need_words) return error.Tfq5BadBounds;

    var x_blk: [128]f64 = undefined;
    var y_blk: [128]f64 = undefined;

    for (0..nbr) |br| {
        @memset(&y_blk, 0.0);
        for (0..nbc) |bc| {
            for (0..128) |c_loc| {
                const cg = bc * 128 + c_loc;
                const su_v: f64 = if (su_f16) |su| @floatCast(f16BitsToF32(su[cg])) else 1.0;
                x_blk[c_loc] = @as(f64, x_f32[cg]) * su_v;
            }
            fwht128Vec(&x_blk);

            const sc: f64 = @floatCast(f16BitsToF32(scales_f16[br * nbc + bc]));
            const blk_off = (br * nbc + bc) * 64 * tw;
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_off = blk_off + (8 * tc8 + tr8) * tw;
                    const tile = decodeTileFp16(words[t_off .. t_off + tw], rate_x2, lut_fp16);
                    for (0..16) |r_loc| {
                        var dot: f64 = 0.0;
                        for (0..16) |c_loc| {
                            dot += @as(f64, tile[r_loc * 16 + c_loc]) * x_blk[tc8 * 16 + c_loc];
                        }
                        y_blk[tr8 * 16 + r_loc] += dot * sc;
                    }
                }
            }
        }
        fwht128Vec(&y_blk);
        for (0..128) |r_loc| {
            const rg = br * 128 + r_loc;
            const sv_v: f64 = if (sv_f16) |sv| @floatCast(f16BitsToF32(sv[rg])) else 1.0;
            y_out[rg] = @floatCast(y_blk[r_loc] * sv_v);
        }
    }
}

test "TFQ reference dequantizeMatrixMixed and matvecRef reject short slices and overflowing offsets" {
    const a = std.testing.allocator;
    const lut: [2048]u16 = @splat(0);
    const scales = [_]u16{0x3c00};
    const rates = [_]u8{4};
    const good_words: [64 * 16]u32 = @splat(0);
    const short_vec: [64]u16 = @splat(0x3c00);
    const good_vec: [128]u16 = @splat(0x3c00);
    const good_offs = [_]u64{ 0, good_words.len };
    const overflow_offs = [_]u64{ std.math.maxInt(u64), 0 };

    try std.testing.expectError(
        error.Tfq5BadBounds,
        dequantizeMatrixMixed(a, &.{}, &scales, 128, 128, &rates, &good_offs, &lut, null, null),
    );
    try std.testing.expectError(
        error.Tfq5BadBounds,
        dequantizeMatrixMixed(a, &good_words, &scales, 128, 128, &rates, &good_offs, &lut, &short_vec, null),
    );
    try std.testing.expectError(
        error.Tfq5BadBounds,
        dequantizeMatrixMixed(a, &good_words, &scales, 128, 128, &rates, &good_offs, &lut, null, &short_vec),
    );
    try std.testing.expectError(
        error.Tfq5BadBounds,
        dequantizeMatrixMixed(a, &good_words, &scales, 128, 128, &rates, &overflow_offs, &lut, null, null),
    );

    const x: [128]f32 = @splat(1.0);
    var y: [128]f32 = @splat(0.0);
    try std.testing.expectError(error.Tfq5BadBounds, matvecRef(&.{}, &scales, 128, 128, 4, &lut, null, null, &x, &y));
    try std.testing.expectError(error.Tfq5BadBounds, matvecRef(&good_words, &.{}, 128, 128, 4, &lut, null, null, &x, &y));
    try std.testing.expectError(error.Tfq5BadBounds, matvecRef(&good_words, &scales, 128, 128, 4, &lut, &short_vec, null, &x, &y));
    try std.testing.expectError(error.Tfq5BadBounds, matvecRef(&good_words, &scales, 128, 128, 4, &lut, null, &short_vec, &x, &y));

    const mat = try dequantizeMatrixMixed(a, &good_words, &scales, 128, 128, &rates, &good_offs, &lut, &good_vec, &good_vec);
    defer a.free(mat);
    try matvecRef(&good_words, &scales, 128, 128, 4, &lut, &good_vec, &good_vec, &x, &y);
    try std.testing.expectEqual(@as(usize, 128 * 128), mat.len);
    try std.testing.expectEqual(@as(f32, 0.0), y[0]);
}
