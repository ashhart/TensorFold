//! QK4/QK3 tile packing and multi-threaded row repacking (moved from gguf.zig).
const std = @import("std");
const owner = @import("gguf.zig");
const deq = @import("gguf_dequant.zig");
const GgmlType = owner.GgmlType;
const QK4_256_TILE_ELEMS = owner.QK4_256_TILE_ELEMS;
const QK4_256_TILE_BYTES = owner.QK4_256_TILE_BYTES;
const QK4_256_HEADER_BYTES = owner.QK4_256_HEADER_BYTES;
const QK4_128_TILE_ELEMS = owner.QK4_128_TILE_ELEMS;
const QK4_128_TILE_BYTES = owner.QK4_128_TILE_BYTES;
const QK4_128_HEADER_BYTES = owner.QK4_128_HEADER_BYTES;
const QK3_128_TILE_ELEMS = owner.QK3_128_TILE_ELEMS;
const QK3_128_TILE_BYTES = owner.QK3_128_TILE_BYTES;
const QK3_128_SUBBLOCK_BYTES = owner.QK3_128_SUBBLOCK_BYTES;
const f32ToF16Bits = deq.f32ToF16Bits;
const dequantSingleBlock = deq.dequantSingleBlock;
const dequantBlocksToF32 = deq.dequantBlocksToF32;

pub fn packGroup64(vals: *const [64]f32, hdr_dst: *[4]u8, pay_dst: *[32]u8) void {
    var vmin: f32 = vals[0];
    var vmax: f32 = vals[0];
    for (vals[1..]) |v| {
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const raw_scale = (vmax - vmin) / 15.0;
    const sc_h: f16 = if (raw_scale < 1e-12)
        0.0
    else
        @floatCast(std.math.clamp(raw_scale, 0.0, 65504.0));
    const bi_h: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));
    const s_f: f32 = @floatCast(sc_h);
    const b_f: f32 = @floatCast(bi_h);

    const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
    std.mem.writeInt(u32, hdr_dst, hdr, .little);

    if (s_f <= 0.0) {
        @memset(pay_dst, 0);
        return;
    }

    const inv_s: f32 = 1.0 / s_f;
    for (0..8) |wi| {
        var word: u32 = 0;
        inline for (0..8) |ni| {
            const w = vals[wi * 8 + ni];
            const q: u32 = @intFromFloat(@round(std.math.clamp((w - b_f) * inv_s, 0.0, 15.0)));
            word |= (q & 0xF) << @intCast(ni * 4);
        }
        std.mem.writeInt(u32, pay_dst[wi * 4 ..][0..4], word, .little);
    }
}

pub fn packQk4_256Tile(vals: *const [256]f32, dst: *[QK4_256_TILE_BYTES]u8) void {
    inline for (0..4) |sub| {
        packGroup64(
            vals[sub * 64 ..][0..64],
            dst[sub * 4 ..][0..4],
            dst[QK4_256_HEADER_BYTES + sub * 32 ..][0..32],
        );
    }
}

pub fn packQk4_128Tile(vals: *const [128]f32, dst: *[QK4_128_TILE_BYTES]u8) void {
    inline for (0..2) |sub| {
        packGroup64(
            vals[sub * 64 ..][0..64],
            dst[sub * 4 ..][0..4],
            dst[QK4_128_HEADER_BYTES + sub * 32 ..][0..32],
        );
    }
}

pub fn fwht128InPlace(v: *[128]f32) void {
    const V4 = @Vector(4, f32);
    comptime var step: usize = 1;
    inline while (step < 4) : (step *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    inline while (step < 128) : (step *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            var j: usize = 0;
            while (j < step) : (j += 4) {
                const a: V4 = v[i + j ..][0..4].*;
                const b: V4 = v[i + j + step ..][0..4].*;
                v[i + j ..][0..4].* = a + b;
                v[i + j + step ..][0..4].* = a - b;
            }
        }
    }
    const vscale: V4 = @splat(0.08838834764831845);
    var k: usize = 0;
    while (k < 128) : (k += 4) {
        const x: V4 = v[k..][0..4].*;
        v[k..][0..4].* = x * vscale;
    }
}

pub fn packChunk32Qk3(q: *const [32]u32, dst: *[12]u8) void {
    var w0: u32 = (q[30] & 3) << 30;
    var w1: u32 = (q[31] & 3) << 30;
    var w2: u32 = (((q[30] >> 2) & 1) << 30) | (((q[31] >> 2) & 1) << 31);
    inline for (0..10) |i| {
        const sh: u5 = @intCast(3 * i);
        w0 |= (q[i] & 7) << sh;
        w1 |= (q[10 + i] & 7) << sh;
        w2 |= (q[20 + i] & 7) << sh;
    }
    std.mem.writeInt(u32, dst[0..4], w0, .little);
    std.mem.writeInt(u32, dst[4..8], w1, .little);
    std.mem.writeInt(u32, dst[8..12], w2, .little);
}

pub fn packGroup64Qk3(vals: *const [64]f32, sub_dst: *[QK3_128_SUBBLOCK_BYTES]u8) void {
    const V4 = @Vector(4, f32);
    const V4U = @Vector(4, u32);
    const vzero: V4 = @splat(0.0);
    const vseven: V4 = @splat(7.0);

    var vmin_v: V4 = vals[0..4].*;
    var vmax_v: V4 = vmin_v;
    var vsum_w: V4 = vmin_v;
    var vsum_ww: V4 = vmin_v * vmin_v;
    var idx: usize = 4;
    while (idx < 64) : (idx += 4) {
        const wv: V4 = vals[idx..][0..4].*;
        vmin_v = @min(vmin_v, wv);
        vmax_v = @max(vmax_v, wv);
        vsum_w += wv;
        vsum_ww += wv * wv;
    }
    const vmin: f32 = @reduce(.Min, vmin_v);
    const vmax: f32 = @reduce(.Max, vmax_v);
    const sum_w: f32 = @reduce(.Add, vsum_w);
    const sum_ww: f32 = @reduce(.Add, vsum_ww);

    const raw_scale = (vmax - vmin) / 7.0;
    if (raw_scale < 1e-12) {
        const sc_h: f16 = 0.0;
        const bi_h: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));
        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
        std.mem.writeInt(u32, sub_dst[0..4], hdr, .little);
        @memset(sub_dst[4..28], 0);
        return;
    }

    // Fast 2-clip LSQ refit with analytical O(1) MSE keeps SNR >= 15.3 dB at minimal CPU cost.
    const mu: f32 = sum_w * (1.0 / 64.0);
    const mid: f32 = 0.5 * (vmin + vmax);
    const half0: f32 = 0.5 * (vmax - vmin);

    var best_mse: f32 = std.math.inf(f32);
    var best_sc_h: f16 = @floatCast(std.math.clamp(raw_scale, 0.0, 65504.0));
    var best_bi_h: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));

    const clip_fracs = [_]f32{ 0.92, 0.78 };
    for (clip_fracs) |cf| {
        const c_half = half0 * cf;
        const s0 = (2.0 * c_half) / 7.0;
        if (s0 <= 1e-12) continue;
        const b0 = mid - c_half;
        const vb0: V4 = @splat(b0);
        const vinv0: V4 = @splat(1.0 / s0);

        var vsq: V4 = vzero;
        var vsqq: V4 = vzero;
        var vsqw: V4 = vzero;
        var k: usize = 0;
        while (k < 64) : (k += 4) {
            const wv: V4 = vals[k..][0..4].*;
            const qv = @round(@min(@max((wv - vb0) * vinv0, vzero), vseven));
            vsq += qv;
            vsqq += qv * qv;
            vsqw += qv * wv;
        }
        const sum_q: f32 = @reduce(.Add, vsq);
        const sum_qq: f32 = @reduce(.Add, vsqq);
        const sum_qw: f32 = @reduce(.Add, vsqw);
        const qm = sum_q * (1.0 / 64.0);
        const den = sum_qq - 64.0 * qm * qm;

        var sc_h: f16 = @floatCast(std.math.clamp(s0, 0.0, 65504.0));
        var bi_h: f16 = @floatCast(std.math.clamp(b0, -65504.0, 65504.0));
        if (den > 1e-6) {
            const num = sum_qw - 64.0 * qm * mu;
            const s2_h: f16 = @floatCast(std.math.clamp(num / den, 0.0, 65504.0));
            const s2_f: f32 = @floatCast(s2_h);
            if (s2_f > 0.0) {
                sc_h = s2_h;
                bi_h = @floatCast(std.math.clamp(mu - s2_f * qm, -65504.0, 65504.0));
            }
        }
        const s_f: f32 = @floatCast(sc_h);
        const b_f: f32 = @floatCast(bi_h);
        const mse = sum_ww + s_f * s_f * sum_qq + 64.0 * b_f * b_f + 2.0 * s_f * b_f * sum_q - 2.0 * s_f * sum_qw - 2.0 * b_f * sum_w;
        if (mse < best_mse) {
            best_mse = mse;
            best_sc_h = sc_h;
            best_bi_h = bi_h;
        }
    }

    const s_f: f32 = @floatCast(best_sc_h);
    const b_f: f32 = @floatCast(best_bi_h);
    const hdr: u32 = @as(u32, @as(u16, @bitCast(best_sc_h))) | (@as(u32, @as(u16, @bitCast(best_bi_h))) << 16);
    std.mem.writeInt(u32, sub_dst[0..4], hdr, .little);

    if (s_f <= 0.0) {
        @memset(sub_dst[4..28], 0);
        return;
    }

    const vb: V4 = @splat(b_f);
    const vinv: V4 = @splat(1.0 / s_f);
    var q_all: [64]u32 = undefined;
    var k: usize = 0;
    while (k < 64) : (k += 4) {
        const wv: V4 = vals[k..][0..4].*;
        const qv = @round(@min(@max((wv - vb) * vinv, vzero), vseven));
        const qi: V4U = @intFromFloat(qv);
        q_all[k..][0..4].* = qi;
    }
    packChunk32Qk3(q_all[0..32], sub_dst[4..16]);
    packChunk32Qk3(q_all[32..64], sub_dst[16..28]);
}

pub fn packQk3_128Tile(vals: *[128]f32, dst: *[QK3_128_TILE_BYTES]u8) void {
    fwht128InPlace(vals);
    packGroup64Qk3(vals[0..64], dst[0..28]);
    packGroup64Qk3(vals[64..128], dst[28..56]);
}

pub const PackMode = enum {
    qk4_256,
    qk4_128,
    qk3_128,

    pub fn tileElems(comptime self: PackMode) u32 {
        return switch (self) {
            .qk4_256 => QK4_256_TILE_ELEMS,
            .qk4_128 => QK4_128_TILE_ELEMS,
            .qk3_128 => QK3_128_TILE_ELEMS,
        };
    }

    pub fn tileBytes(comptime self: PackMode) u32 {
        return switch (self) {
            .qk4_256 => QK4_256_TILE_BYTES,
            .qk4_128 => QK4_128_TILE_BYTES,
            .qk3_128 => QK3_128_TILE_BYTES,
        };
    }
};

pub const RepackWorkerCtx = struct {
    ggml_type: GgmlType,
    raw: []const u8,
    dst: []u8,
    k: usize,
    row_raw_bytes: usize,
    row_dst_bytes: usize,
    row_start: usize,
    row_end: usize,
};

pub fn repackWorkerEntry(comptime mode: PackMode) fn (RepackWorkerCtx) void {
    return struct {
        fn run(ctx: RepackWorkerCtx) void {
            repackRowsDispatch(mode, ctx);
        }
    }.run;
}

pub fn repackRowsDispatch(comptime mode: PackMode, ctx: RepackWorkerCtx) void {
    switch (ctx.ggml_type) {
        .f32 => repackTypedRows(.f32, mode, ctx),
        .f16 => repackTypedRows(.f16, mode, ctx),
        .bf16 => repackTypedRows(.bf16, mode, ctx),
        .q4_0 => repackTypedRows(.q4_0, mode, ctx),
        .q4_1 => repackTypedRows(.q4_1, mode, ctx),
        .q5_0 => repackTypedRows(.q5_0, mode, ctx),
        .q5_1 => repackTypedRows(.q5_1, mode, ctx),
        .q8_0 => repackTypedRows(.q8_0, mode, ctx),
        .q4_k => repackTypedRows(.q4_k, mode, ctx),
        .q5_k => repackTypedRows(.q5_k, mode, ctx),
        .q6_k => repackTypedRows(.q6_k, mode, ctx),
        _ => unreachable,
    }
}

fn repackTypedRows(
    comptime gt: GgmlType,
    comptime mode: PackMode,
    ctx: RepackWorkerCtx,
) void {
    const blk_elems: usize = comptime @intCast(gt.blockElems().?);
    const blk_bytes: usize = comptime @intCast(gt.blockBytes().?);
    const tile_bytes: usize = comptime mode.tileBytes();

    if (comptime mode == .qk4_256) {
        const tiles_per_row = ctx.k / QK4_256_TILE_ELEMS;
        const tile_raw_bytes: usize = comptime (QK4_256_TILE_ELEMS / blk_elems) * blk_bytes;
        var vals: [256]f32 = undefined;
        for (ctx.row_start..ctx.row_end) |r| {
            const row_raw = ctx.raw[r * ctx.row_raw_bytes ..][0..ctx.row_raw_bytes];
            const row_dst = ctx.dst[r * ctx.row_dst_bytes ..][0..ctx.row_dst_bytes];
            for (0..tiles_per_row) |ti| {
                dequantBlocksToF32(gt, row_raw[ti * tile_raw_bytes ..][0..tile_raw_bytes], &vals);
                packQk4_256Tile(&vals, row_dst[ti * tile_bytes ..][0..QK4_256_TILE_BYTES]);
            }
        }
    } else if (comptime blk_elems <= 128) {
        const tiles_per_row = ctx.k / 128;
        const tile_raw_bytes: usize = comptime (128 / blk_elems) * blk_bytes;
        var vals: [128]f32 = undefined;
        for (ctx.row_start..ctx.row_end) |r| {
            const row_raw = ctx.raw[r * ctx.row_raw_bytes ..][0..ctx.row_raw_bytes];
            const row_dst = ctx.dst[r * ctx.row_dst_bytes ..][0..ctx.row_dst_bytes];
            for (0..tiles_per_row) |ti| {
                dequantBlocksToF32(gt, row_raw[ti * tile_raw_bytes ..][0..tile_raw_bytes], &vals);
                if (comptime mode == .qk4_128) {
                    packQk4_128Tile(&vals, row_dst[ti * tile_bytes ..][0..QK4_128_TILE_BYTES]);
                } else {
                    packQk3_128Tile(&vals, row_dst[ti * tile_bytes ..][0..QK3_128_TILE_BYTES]);
                }
            }
        }
    } else {
        // K-quant block covers 256 weights = 2 consecutive 128-element tiles.
        const blocks_per_row = ctx.k / 256;
        var vals: [256]f32 = undefined;
        for (ctx.row_start..ctx.row_end) |r| {
            const row_raw = ctx.raw[r * ctx.row_raw_bytes ..][0..ctx.row_raw_bytes];
            const row_dst = ctx.dst[r * ctx.row_dst_bytes ..][0..ctx.row_dst_bytes];
            for (0..blocks_per_row) |bi| {
                dequantBlocksToF32(gt, row_raw[bi * blk_bytes ..][0..blk_bytes], &vals);
                if (comptime mode == .qk4_128) {
                    packQk4_128Tile(vals[0..128], row_dst[(bi * 2) * tile_bytes ..][0..QK4_128_TILE_BYTES]);
                    packQk4_128Tile(vals[128..256], row_dst[(bi * 2 + 1) * tile_bytes ..][0..QK4_128_TILE_BYTES]);
                } else {
                    packQk3_128Tile(vals[0..128], row_dst[(bi * 2) * tile_bytes ..][0..QK3_128_TILE_BYTES]);
                    packQk3_128Tile(vals[128..256], row_dst[(bi * 2 + 1) * tile_bytes ..][0..QK3_128_TILE_BYTES]);
                }
            }
        }
    }
}
