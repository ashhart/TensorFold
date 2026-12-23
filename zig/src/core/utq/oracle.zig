//! Fixed-order scalar and FP64 reference operators for `utq.v1` trellis projections.

const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");

/// Accumulation order used by the fixed-order FP32 scalar reference and contract checks.
pub const Order = enum {
    sequential,
    pairwise,
    strided,
};

/// IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32 rounding preserving NaN/Inf.
pub inline fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000) {
        if ((bits & 0x007F_FFFF) != 0) return @bitCast(bits | 0x0040_0000);
        return x;
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = (bits +% (0x7FFF + lsb)) & 0xFFFF_0000;
    return @bitCast(rounded);
}

/// Applies `signs * FWHT-128` in fixed FP32 order to BF16-rounded input `x_in[0..orig_k]`, writing BF16-rounded output.
pub fn rotateInputBf16(
    x_in: []const f32,
    signs_bytes: []const u8,
    orig_k: usize,
    k_pad: usize,
    out_rot_bf16: []f32,
) !void {
    if (k_pad == 0 or (k_pad % fmt.hadamard_block) != 0) return error.InvalidKAlignment;
    if (orig_k > k_pad or x_in.len < orig_k or out_rot_bf16.len < k_pad) return error.InvalidShape;
    const need_signs = try std.math.mul(usize, k_pad >> 5, 4);
    if (signs_bytes.len < need_signs) return error.InvalidShape;

    for (0..k_pad) |k| {
        const xv: f32 = if (k < orig_k) bf16Round(x_in[k]) else 0.0;
        const word = std.mem.readInt(u32, signs_bytes[(k >> 5) * 4 ..][0..4], .little);
        const bit: u1 = @truncate(word >> @as(u5, @intCast(k & 31)));
        out_rot_bf16[k] = if (bit == 1) -xv else xv;
    }

    const inv_sqrt_128_f32: f32 = @floatCast(fmt.inv_sqrt_128_f64);
    var blk: usize = 0;
    while (blk < k_pad) : (blk += fmt.hadamard_block) {
        var step: usize = 1;
        while (step < fmt.hadamard_block) : (step <<= 1) {
            var base: usize = blk;
            while (base < blk + fmt.hadamard_block) : (base += step * 2) {
                for (0..step) |i| {
                    const a = out_rot_bf16[base + i];
                    const b = out_rot_bf16[base + i + step];
                    out_rot_bf16[base + i] = a + b;
                    out_rot_bf16[base + i + step] = a - b;
                }
            }
        }
        for (out_rot_bf16[blk .. blk + fmt.hadamard_block]) |*v| v.* = bf16Round(v.* * inv_sqrt_128_f32);
    }
}

fn checkTrellisSlices(
    tw_bytes: []const u8,
    scales_bytes: []const u8,
    x_rot_bf16: []const f32,
    n_rt: usize,
    n_cb: usize,
    eff_n: usize,
    bpw_x2: u8,
    cb: luts.CodebookId,
    y_len: usize,
) !usize {
    if (!luts.validRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
    if (n_rt == 0 or n_cb == 0) return error.InvalidShape;
    const n_pad = std.math.mul(usize, n_rt, fmt.tile_rows) catch return error.InvalidShape;
    const k_pad = std.math.mul(usize, n_cb, fmt.tile_cols) catch return error.InvalidShape;
    if (eff_n > n_pad or x_rot_bf16.len < k_pad or y_len < eff_n) return error.InvalidShape;
    const nw = fmt.tileWords(bpw_x2);
    const tiles = std.math.mul(usize, n_rt, n_cb) catch return error.InvalidShape;
    const need_tw = std.math.mul(usize, std.math.mul(usize, tiles, nw) catch return error.InvalidShape, 4) catch return error.InvalidShape;
    const need_scales = std.math.mul(usize, eff_n, 4) catch return error.InvalidShape;
    if (tw_bytes.len < need_tw or scales_bytes.len < need_scales) return error.InvalidShape;
    return nw;
}

/// Exact FP64 trellis matvec over an expert-local packed slice and pre-rotated BF16 input `x_rot_bf16[0..k_pad]`.
pub fn projectTrellisF64(
    tw_bytes: []const u8,
    scales_bytes: []const u8,
    x_rot_bf16: []const f32,
    n_rt: usize,
    n_cb: usize,
    eff_n: usize,
    bpw_x2: u8,
    cb: luts.CodebookId,
    y_out: []f64,
) !void {
    const nw = try checkTrellisSlices(tw_bytes, scales_bytes, x_rot_bf16, n_rt, n_cb, eff_n, bpw_x2, cb, y_out.len);
    const lut = luts.slice(cb);
    var tile_buf: [48]u32 = undefined;
    const tile_u32 = tile_buf[0..nw];

    for (0..eff_n) |r| {
        const rt = r / fmt.tile_rows;
        const lane: u5 = @intCast(r % fmt.tile_rows);
        const sr_bits = std.mem.readInt(u32, scales_bytes[r * 4 ..][0..4], .little);
        const sr: f64 = @as(f32, @bitCast(sr_bits));
        var acc: f64 = 0.0;
        for (0..n_cb) |cb_i| {
            const tile_word_off = (rt * n_cb + cb_i) * nw;
            const raw = tw_bytes[tile_word_off * 4 ..][0 .. nw * 4];
            for (0..nw) |w| tile_u32[w] = std.mem.readInt(u32, raw[w * 4 ..][0..4], .little);
            const states = fmt.unpackTileLaneStates(tile_u32, bpw_x2, lane);
            for (0..fmt.tile_cols) |c| {
                const q: i8 = lut[fmt.hashIndex(states[c], cb)];
                const w_val: f64 = @as(f64, @floatFromInt(q)) * fmt.inv_128_f64;
                acc += w_val * @as(f64, bf16Round(x_rot_bf16[cb_i * fmt.tile_cols + c]));
            }
        }
        y_out[r] = acc * sr;
    }
}

/// Fixed-order FP32 FMA trellis matvec over an expert-local packed slice matching GPU accumulation order.
pub fn projectTrellisF32Ordered(
    tw_bytes: []const u8,
    scales_bytes: []const u8,
    x_rot_bf16: []const f32,
    n_rt: usize,
    n_cb: usize,
    eff_n: usize,
    bpw_x2: u8,
    cb: luts.CodebookId,
    order: Order,
    y_out: []f32,
) !void {
    const nw = try checkTrellisSlices(tw_bytes, scales_bytes, x_rot_bf16, n_rt, n_cb, eff_n, bpw_x2, cb, y_out.len);
    const lut = luts.slice(cb);
    var tile_buf: [48]u32 = undefined;
    const tile_u32 = tile_buf[0..nw];

    for (0..eff_n) |r| {
        const rt = r / fmt.tile_rows;
        const lane: u5 = @intCast(r % fmt.tile_rows);
        const sr: f32 = @bitCast(std.mem.readInt(u32, scales_bytes[r * 4 ..][0..4], .little));
        var lanes_acc = [_]f32{ 0, 0, 0, 0 };
        var seq_acc: f32 = 0.0;

        for (0..n_cb) |cb_i| {
            const tile_word_off = (rt * n_cb + cb_i) * nw;
            const raw = tw_bytes[tile_word_off * 4 ..][0 .. nw * 4];
            for (0..nw) |w| tile_u32[w] = std.mem.readInt(u32, raw[w * 4 ..][0..4], .little);
            const states = fmt.unpackTileLaneStates(tile_u32, bpw_x2, lane);
            switch (order) {
                .sequential => {
                    for (0..fmt.tile_cols) |c| {
                        const q: i8 = lut[fmt.hashIndex(states[c], cb)];
                        const wv: f32 = @as(f32, @floatFromInt(q)) * fmt.inv_128_f32;
                        seq_acc = @mulAdd(f32, wv, bf16Round(x_rot_bf16[cb_i * fmt.tile_cols + c]), seq_acc);
                    }
                },
                .pairwise => {
                    var p: [4]f32 = undefined;
                    for (0..4) |j| {
                        const q0: i8 = lut[fmt.hashIndex(states[2 * j], cb)];
                        const q1: i8 = lut[fmt.hashIndex(states[2 * j + 1], cb)];
                        const t0 = (@as(f32, @floatFromInt(q0)) * fmt.inv_128_f32) * bf16Round(x_rot_bf16[cb_i * fmt.tile_cols + 2 * j]);
                        const t1 = (@as(f32, @floatFromInt(q1)) * fmt.inv_128_f32) * bf16Round(x_rot_bf16[cb_i * fmt.tile_cols + 2 * j + 1]);
                        p[j] = t0 + t1;
                    }
                    seq_acc += (p[0] + p[1]) + (p[2] + p[3]);
                },
                .strided => {
                    const slot = cb_i & 3;
                    for (0..fmt.tile_cols) |c| {
                        const q: i8 = lut[fmt.hashIndex(states[c], cb)];
                        const wv: f32 = @as(f32, @floatFromInt(q)) * fmt.inv_128_f32;
                        lanes_acc[slot] = @mulAdd(f32, wv, bf16Round(x_rot_bf16[cb_i * fmt.tile_cols + c]), lanes_acc[slot]);
                    }
                },
            }
        }
        const sum = if (order == .strided) (lanes_acc[0] + lanes_acc[1]) + (lanes_acc[2] + lanes_acc[3]) else seq_acc;
        y_out[r] = sum * sr;
    }
}

test "utq oracle: bf16Round, slice-bounds guards, and agreement with format.refMatvecF64" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(f32, 1.0), bf16Round(1.0));
    try std.testing.expect(std.math.isNan(bf16Round(std.math.nan(f32))));
    try std.testing.expect(std.math.isPositiveInf(bf16Round(std.math.inf(f32))));
    try std.testing.expect(std.math.isNegativeInf(bf16Round(-std.math.inf(f32))));

    // Build a 32x128 tile (n_rt=1, n_cb=16, bpw_x2=6, cb0) and verify against format.refMatvecF64.
    const n_rt: usize = 1;
    const n_cb: usize = 16;
    const bpw_x2: u8 = 6;
    const nw = fmt.tileWords(bpw_x2);
    const tw_u32 = try gpa.alloc(u32, n_rt * n_cb * nw);
    defer gpa.free(tw_u32);
    for (tw_u32, 0..) |*w, i| w.* = @as(u32, @intCast(i * 2654435761 % 0x10000_0000));
    const tw_bytes = std.mem.sliceAsBytes(tw_u32);

    var scales: [32]f32 = undefined;
    for (&scales, 0..) |*s, i| s.* = 0.25 + @as(f32, @floatFromInt(i % 7)) * 0.125;
    const signs_u32 = [_]u32{ 0xA5A5_5A5A, 0x3C3C_C3C3, 0x0F0F_F0F0, 0x5555_AAAA };
    const signs_bytes = std.mem.sliceAsBytes(&signs_u32);

    var x_in: [128]f32 = undefined;
    for (&x_in, 0..) |*v, i| v.* = bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.125);

    var x_rot: [128]f32 = undefined;
    try rotateInputBf16(&x_in, signs_bytes, 128, 128, &x_rot);

    var y_oracle: [32]f64 = undefined;
    try projectTrellisF64(tw_bytes, std.mem.sliceAsBytes(&scales), &x_rot, n_rt, n_cb, 32, bpw_x2, .gauss128_i8, &y_oracle);

    const decoded = try fmt.decodeCodesAndWrot(gpa, tw_bytes, std.mem.sliceAsBytes(&scales), 1, n_rt, n_cb, bpw_x2, .gauss128_i8);
    defer decoded.deinit(gpa);
    const y_ref = try fmt.refMatvecF64(gpa, decoded.q_i8, std.mem.sliceAsBytes(&scales), signs_bytes, false, 32, 128, 32, 128, 0, &x_in);
    defer gpa.free(y_ref);

    // BF16 rounding of x_rot differs slightly from pure FP64 Hadamard within BF16 kernel tolerance.
    for (y_oracle, y_ref) |yo, yr| {
        try std.testing.expect(@abs(yo - yr) <= 1e-2);
    }

    // Short slice bounds must fail cleanly instead of panicking.
    var y32: [32]f32 = undefined;
    try std.testing.expectError(error.InvalidShape, projectTrellisF64(tw_bytes[0 .. tw_bytes.len - 4], std.mem.sliceAsBytes(&scales), &x_rot, n_rt, n_cb, 32, bpw_x2, .gauss128_i8, &y_oracle));
    try std.testing.expectError(error.InvalidShape, projectTrellisF32Ordered(tw_bytes, std.mem.sliceAsBytes(&scales)[0..124], &x_rot, n_rt, n_cb, 32, bpw_x2, .gauss128_i8, .strided, &y32));
}
