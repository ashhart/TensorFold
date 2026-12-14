//! Part 1 of 34 of kernels_inkling2_prefill.zig: std to emitWmmaKTile32QuadLoop.
const spv = @import("spv.zig");
const Builder = spv.Builder;

// Inkling 2 Mini Wave 22 prefill (3-pass parallel MoE bucket builder + GPU indirect commands, Split-K 64x64 F16 NT K32/K64/K64V4 WMMA, software-pipelined K32/K64/K64V4 dense & MoE QK4 WMMA with aliased-LDS vectorized epilogues, fused 8-wave MoE Gu+SiTU->F16, and single/3-role QKV aliased-LDS v4f32/FP16 K64V4 LoopCtrlUpBlend WMMA) and <=64-VGPR split-half 128-bit/64-bit M4/M8 FP16 MoE bucket GEMV kernels.
pub const std = @import("std");

pub const QK4_256_TILE_ELEMS: u32 = 256;

pub const QK4_256_TILE_BYTES: u32 = 144;

pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const QK4_128_TILE_ELEMS: u32 = 128;

pub const QK4_128_TILE_BYTES: u32 = 72;

pub const QK4_128_HEADER_BYTES: u32 = 8;

pub const NUM_EXPERTS: u32 = 128;

pub const WMMA_TILE_M32: u32 = 32;

pub const WMMA_TILE_M64: u32 = 64;

pub const WMMA_TILE_M128: u32 = 128;

pub const WMMA_TILE_N: u32 = 64;

pub const WMMA_TILE_N128: u32 = 128;

pub const WMMA_TILE_N256: u32 = 256;

pub const WMMA_K_TILE: u32 = 32;

pub const WMMA_K_TILE64: u32 = 64;

pub const LDS_STRIDE_K64: u32 = 72;

pub const LDS_STRIDE_K64_V4: u32 = LDS_STRIDE_K64 / 8;

pub const LDS_STRIDE_K32_V4: u32 = LDS_STRIDE_K32 / 8;

pub const LOOP_CTRL_WMMA_TILE_M: u32 = 64;

pub const LOOP_CTRL_WMMA_TILE_N: u32 = 64;

pub const LOOP_CTRL_OUT_F16_BIT: u32 = 0x8000_0000;

pub const MOE_BUCKET_PAR_CHUNKS: u32 = 32;

pub const MOE_BUCKET_GEMV_TILE_M: u32 = 8;

pub const MOE_BUCKET_GEMV_TILE_M4: u32 = 4;

pub const MOE_GEMV_ROWS_PER_WG: u32 = 4;

pub const MOE_GU_GEMV_ROWS_PER_WG: u32 = 4;

pub const MOE_DOWN_GEMV_ROWS_PER_WG: u32 = 8;

pub const INDIRECT_CMD_GU_BYTE_OFF: u32 = 16;

pub const INDIRECT_CMD_DN_BYTE_OFF: u32 = 32;

pub const LDS_STRIDE_K32: u32 = 40;

pub const LOOP_CTRL_GATE_RANK: u32 = 64;

pub const SITU_BETA_F32: f32 = 4.0;

pub const SITU_BETA_INV_F32: f32 = 0.25;

pub const SITU_LIN_BETA_F32: f32 = 25.0;

pub const SITU_LIN_BETA_INV_F32: f32 = 0.04;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

pub fn maxBucketTilesTiled(rows: u32, topk: u32, tile_m: u32) u32 {
    const pairs = rows * topk;
    if (pairs == 0) return 0;
    return @min(pairs, ceilDiv(pairs, tile_m) + NUM_EXPERTS);
}

pub fn loopCondDontUnroll(b: *Builder, lp: spv.LoopBlock, cond_bool: u32) void {
    const idx = b.body.items.len;
    b.loopCond(lp, cond_bool);
    if (idx + 3 < b.body.items.len and (b.body.items[idx] & 0xFFFF) == spv.Op.loop_merge) {
        b.body.items[idx + 3] = 0x2;
    }
}

pub fn reduceWave32(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(mask)));
    }
    return s;
}

pub fn emitSafeTanh(b: *Builder, x: u32) u32 {
    return b.tanh(b.fClamp(x, b.constF32(-15.0), b.constF32(15.0)));
}

pub fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

pub fn emitSitu(b: *Builder, g: u32, u: u32) u32 {
    const g_term = b.fmul(b.fmul(b.constF32(SITU_BETA_F32), emitSafeTanh(b, b.fmul(g, b.constF32(SITU_BETA_INV_F32)))), emitSigmoid(b, g));
    const u_term = b.fmul(b.constF32(SITU_LIN_BETA_F32), emitSafeTanh(b, b.fmul(u, b.constF32(SITU_LIN_BETA_INV_F32))));
    return b.fmul(g_term, u_term);
}

pub fn extractNibbleU32(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    return if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
}

pub fn extractNibbleF32(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    return b.uToF(b.typeF32(), extractNibbleU32(b, word, nibble_idx));
}

pub fn extractNibbleF16(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    return b.uToF(b.typeF16(), extractNibbleU32(b, word, nibble_idx));
}

pub fn dequantQ4WordF32(b: *Builder, word: u32, sc: u32, bi: u32) [8]u32 {
    var w: [8]u32 = undefined;
    inline for (0..8) |i| {
        w[i] = b.fma(extractNibbleF32(b, word, @intCast(i)), sc, bi);
    }
    return w;
}

pub fn dotF32Word(b: *Builder, w: [8]u32, x0_v4: u32, x1_v4: u32, acc_in: u32) u32 {
    const tf32 = b.typeF32();
    var acc = acc_in;
    inline for (0..4) |i| {
        acc = b.fma(b.compositeExtract(tf32, x0_v4, @intCast(i)), w[i], acc);
    }
    inline for (0..4) |i| {
        acc = b.fma(b.compositeExtract(tf32, x1_v4, @intCast(i)), w[i + 4], acc);
    }
    return acc;
}

pub fn selectV4Word(b: *Builder, v4: u32, wi: u32) u32 {
    const tu32 = b.typeU32();
    const w0 = b.compositeExtract(tu32, v4, 0);
    const w1 = b.compositeExtract(tu32, v4, 1);
    const w2 = b.compositeExtract(tu32, v4, 2);
    const w3 = b.compositeExtract(tu32, v4, 3);
    const w01 = b.select(tu32, b.iEqual(wi, b.constU32(0)), w0, w1);
    const w23 = b.select(tu32, b.iEqual(wi, b.constU32(2)), w2, w3);
    return b.select(tu32, b.uLt(wi, b.constU32(2)), w01, w23);
}

pub fn selectF32Quad(b: *Builder, vals: [4]u32, idx: u32) u32 {
    const tf32 = b.typeF32();
    const v01 = b.select(tf32, b.iEqual(idx, b.constU32(0)), vals[0], vals[1]);
    const v23 = b.select(tf32, b.iEqual(idx, b.constU32(2)), vals[2], vals[3]);
    return b.select(tf32, b.uLt(idx, b.constU32(2)), v01, v23);
}

pub fn dequantQ4WordV4F32(b: *Builder, word: u32, sc: u32, bi: u32) [2]u32 {
    const tv4u32 = b.typeV4U32();
    const tv4f32 = b.typeV4F32();
    const sc_v4 = b.compositeConstruct(tv4f32, &.{ sc, sc, sc, sc });
    const bi_v4 = b.compositeConstruct(tv4f32, &.{ bi, bi, bi, bi });
    const n0 = b.compositeConstruct(tv4u32, &.{
        extractNibbleU32(b, word, 0),
        extractNibbleU32(b, word, 1),
        extractNibbleU32(b, word, 2),
        extractNibbleU32(b, word, 3),
    });
    const n1 = b.compositeConstruct(tv4u32, &.{
        extractNibbleU32(b, word, 4),
        extractNibbleU32(b, word, 5),
        extractNibbleU32(b, word, 6),
        extractNibbleU32(b, word, 7),
    });
    return .{
        b.fmaT(tv4f32, b.uToF(tv4f32, n0), sc_v4, bi_v4),
        b.fmaT(tv4f32, b.uToF(tv4f32, n1), sc_v4, bi_v4),
    };
}

pub fn dotV4F32Pair(b: *Builder, w: [2]u32, x0_v4: u32, x1_v4: u32) u32 {
    return b.fadd(b.dot(w[0], x0_v4), b.dot(w[1], x1_v4));
}

pub fn emitStoreRegV4ToLdsF16(b: *Builder, lds_arr: u32, lds_base: u32, reg_v4: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    inline for (0..4) |wi| {
        const pair = b.bitcast(tv2f16, b.compositeExtract(tu32, reg_v4, @intCast(wi)));
        const idx0 = if (wi == 0) lds_base else b.uadd(lds_base, b.constU32(@intCast(wi * 2)));
        const idx1 = b.uadd(lds_base, b.constU32(@intCast(wi * 2 + 1)));
        b.storeWorkgroup(lds_arr, idx0, b.compositeExtract(tf16, pair, 0));
        b.storeWorkgroup(lds_arr, idx1, b.compositeExtract(tf16, pair, 1));
    }
}

pub fn emitTailLoadNF16FromAddr(
    b: *Builder,
    row_col_kt_addr: u32,
    row_in_bounds: u32,
    col0: u32,
    col_limit: u32,
    lds_arr: u32,
    lds_base: u32,
    i_var: u32,
    tmp_f16: u32,
    comptime count: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    b.storeVar(i_var, b.constU32(0));
    const lp = b.loopBegin();
    const i = b.loadVar(i_var, tu32);
    b.loopCond(lp, b.uLt(i, b.constU32(count)));
    const col = b.uadd(col0, i);
    b.storeVar(tmp_f16, b.constF16Bits(0));
    const ok = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(col, col_limit)));
    b.storeVar(tmp_f16, b.loadF16(b.addrF16(row_col_kt_addr, i)));
    b.ifEnd(ok);
    b.storeWorkgroup(lds_arr, b.uadd(lds_base, i), b.loadVar(tmp_f16, tf16));
    b.loopContinue(lp);
    b.storeVar(i_var, b.uadd(b.loadVar(i_var, tu32), b.constU32(1)));
    b.loopEnd(lp);
}

pub fn emitTailLoad8F16FromAddr(
    b: *Builder,
    row_col_kt_addr: u32,
    row_in_bounds: u32,
    col0: u32,
    col_limit: u32,
    lds_arr: u32,
    lds_base: u32,
    i_var: u32,
    tmp_f16: u32,
) void {
    emitTailLoadNF16FromAddr(b, row_col_kt_addr, row_in_bounds, col0, col_limit, lds_arr, lds_base, i_var, tmp_f16, 8);
}

pub fn emitTailLoad16F16FromAddr(
    b: *Builder,
    row_col_kt_addr: u32,
    row_in_bounds: u32,
    col0: u32,
    col_limit: u32,
    lds_arr: u32,
    lds_base: u32,
    i_var: u32,
    tmp_f16: u32,
) void {
    emitTailLoadNF16FromAddr(b, row_col_kt_addr, row_in_bounds, col0, col_limit, lds_arr, lds_base, i_var, tmp_f16, 16);
}

// Tail loader for v4u32 LDS arrays: gathers 16 f16s with zero-padding and packs into 2 coalesced 128-bit ds_store_b128 writes.
pub fn emitTailLoad16F16ToLdsV4(
    b: *Builder,
    row_col_kt_addr: u32,
    row_in_bounds: u32,
    col0: u32,
    col_limit: u32,
    lds_arr: u32,
    lds_v4_base: u32,
    vi_var: u32,
    pi_var: u32,
    tmp_f16: u32,
    tail_u: [4]u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const tv4u32 = b.typeV4U32();
    const zero_f16 = b.constF16Bits(0);

    b.storeVar(vi_var, b.constU32(0));
    const lp_v = b.loopBegin();
    const vi = b.loadVar(vi_var, tu32);
    b.loopCond(lp_v, b.uLt(vi, b.constU32(2)));

    inline for (0..4) |k| {
        b.storeVar(tail_u[k], b.constU32(0));
    }
    const base_elem = b.shl32(vi, b.constU32(3));

    b.storeVar(pi_var, b.constU32(0));
    const lp_p = b.loopBegin();
    const pi = b.loadVar(pi_var, tu32);
    b.loopCond(lp_p, b.uLt(pi, b.constU32(4)));

    const off0 = b.uadd(base_elem, b.shl32(pi, b.constU32(1)));
    const off1 = b.uadd(off0, b.constU32(1));

    b.storeVar(tmp_f16, zero_f16);
    const ok0 = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(b.uadd(col0, off0), col_limit)));
    b.storeVar(tmp_f16, b.loadF16(b.addrF16(row_col_kt_addr, off0)));
    b.ifEnd(ok0);
    const f0 = b.loadVar(tmp_f16, tf16);

    b.storeVar(tmp_f16, zero_f16);
    const ok1 = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(b.uadd(col0, off1), col_limit)));
    b.storeVar(tmp_f16, b.loadF16(b.addrF16(row_col_kt_addr, off1)));
    b.ifEnd(ok1);
    const f1 = b.loadVar(tmp_f16, tf16);

    const pair_u32 = b.bitcast(tu32, b.compositeConstruct(tv2f16, &.{ f0, f1 }));
    inline for (0..4) |k| {
        const cur = b.loadVar(tail_u[k], tu32);
        b.storeVar(tail_u[k], b.select(tu32, b.iEqual(pi, b.constU32(@intCast(k))), pair_u32, cur));
    }

    b.loopContinue(lp_p);
    b.storeVar(pi_var, b.uadd(b.loadVar(pi_var, tu32), b.constU32(1)));
    b.loopEnd(lp_p);

    const packed_v4 = b.compositeConstruct(tv4u32, &.{
        b.loadVar(tail_u[0], tu32),
        b.loadVar(tail_u[1], tu32),
        b.loadVar(tail_u[2], tu32),
        b.loadVar(tail_u[3], tu32),
    });
    b.storeWorkgroup(lds_arr, b.uadd(lds_v4_base, vi), packed_v4);

    b.loopContinue(lp_v);
    b.storeVar(vi_var, b.uadd(b.loadVar(vi_var, tu32), b.constU32(1)));
    b.loopEnd(lp_v);
}

pub fn emitStoreRegV4PairToLds(
    b: *Builder,
    comptime use_v4_lds: bool,
    lds_arr: u32,
    lds_base: u32,
    reg0: u32,
    reg1: u32,
) void {
    if (use_v4_lds) {
        b.storeWorkgroup(lds_arr, lds_base, reg0);
        b.storeWorkgroup(lds_arr, b.uadd(lds_base, b.constU32(1)), reg1);
    } else {
        emitStoreRegV4ToLdsF16(b, lds_arr, lds_base, reg0);
        emitStoreRegV4ToLdsF16(b, lds_arr, b.uadd(lds_base, b.constU32(8)), reg1);
    }
}

// Packed v2f16 FMA dequant of 8 nibbles (1 u32 word) into shared_b[lds_base..+7].
pub fn emitDequantQk4WordV2F16(b: *Builder, shared_b: u32, lds_base: u32, word: u32, sc_v2: u32, bi_v2: u32) void {
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    inline for (0..4) |pi| {
        const q0 = extractNibbleF16(b, word, @intCast(pi * 2));
        const q1 = extractNibbleF16(b, word, @intCast(pi * 2 + 1));
        const q_v2 = b.compositeConstruct(tv2f16, &.{ q0, q1 });
        const res_v2 = b.fmaT(tv2f16, q_v2, sc_v2, bi_v2);
        const off0: u32 = @intCast(pi * 2);
        const idx0 = if (off0 == 0) lds_base else b.uadd(lds_base, b.constU32(off0));
        const idx1 = b.uadd(lds_base, b.constU32(off0 + 1));
        b.storeWorkgroup(shared_b, idx0, b.compositeExtract(tf16, res_v2, 0));
        b.storeWorkgroup(shared_b, idx1, b.compositeExtract(tf16, res_v2, 1));
    }
}

// Bit-exact IEEE-754 packed v2f16 bit-trick dequant of 8 nibbles (1 u32 word) into a single v4u32 for 128-bit LDS store.
pub fn emitDequantQk4WordToV4(b: *Builder, word: u32, sc_v2: u32, bi_v2: u32) u32 {
    const tu32 = b.typeU32();
    const tv2f16 = b.typeV2F16();
    const tv4u32 = b.typeV4U32();
    const c_bias_bits = b.constU32(0x6400_6400);
    const c_neg1024_v2 = b.bitcast(tv2f16, b.constU32(0xE400_E400));
    const c_mask_lo = b.constU32(0x0000_000F);
    const c_mask_hi = b.constU32(0x000F_0000);
    var u_words: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const lo = switch (pi) {
            0 => b.and32(word, c_mask_lo),
            1 => b.and32(b.shr32(word, b.constU32(8)), c_mask_lo),
            2 => b.and32(b.shr32(word, b.constU32(16)), c_mask_lo),
            3 => b.and32(b.shr32(word, b.constU32(24)), c_mask_lo),
            else => unreachable,
        };
        const hi = switch (pi) {
            0 => b.and32(b.shl32(word, b.constU32(12)), c_mask_hi),
            1 => b.and32(b.shl32(word, b.constU32(4)), c_mask_hi),
            2 => b.and32(b.shr32(word, b.constU32(4)), c_mask_hi),
            3 => b.and32(b.shr32(word, b.constU32(12)), c_mask_hi),
            else => unreachable,
        };
        const bits = b.or32(b.or32(lo, hi), c_bias_bits);
        const q_v2 = b.faddT(tv2f16, b.bitcast(tv2f16, bits), c_neg1024_v2);
        const res_v2 = b.fmaT(tv2f16, q_v2, sc_v2, bi_v2);
        u_words[pi] = b.bitcast(tu32, res_v2);
    }
    return b.compositeConstruct(tv4u32, &u_words);
}

pub fn emitDequantQk4U32ToLds(b: *Builder, shared_b: u32, b_lds_base: u32, b_hdr: u32, b_word: u32) void {
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const hdr_v2 = b.bitcast(tv2f16, b_hdr);
    const sc_h = b.compositeExtract(tf16, hdr_v2, 0);
    const bi_h = b.compositeExtract(tf16, hdr_v2, 1);
    const sc_v2 = b.compositeConstruct(tv2f16, &.{ sc_h, sc_h });
    const bi_v2 = b.compositeConstruct(tv2f16, &.{ bi_h, bi_h });
    emitDequantQk4WordV2F16(b, shared_b, b_lds_base, b_word, sc_v2, bi_v2);
}

pub fn emitDequantQk4V2ToLds(b: *Builder, shared_b: u32, b_lds_base: u32, b_hdr: u32, b_v2: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const hdr_v2 = b.bitcast(tv2f16, b_hdr);
    const sc_h = b.compositeExtract(tf16, hdr_v2, 0);
    const bi_h = b.compositeExtract(tf16, hdr_v2, 1);
    const sc_v2 = b.compositeConstruct(tv2f16, &.{ sc_h, sc_h });
    const bi_v2 = b.compositeConstruct(tv2f16, &.{ bi_h, bi_h });
    emitDequantQk4WordV2F16(b, shared_b, b_lds_base, b.compositeExtract(tu32, b_v2, 0), sc_v2, bi_v2);
    emitDequantQk4WordV2F16(b, shared_b, b.uadd(b_lds_base, b.constU32(8)), b.compositeExtract(tu32, b_v2, 1), sc_v2, bi_v2);
}

pub fn emitDequantQk4V2ToLdsV4(b: *Builder, shared_b: u32, b_lds_v4_base: u32, b_hdr: u32, b_v2: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const hdr_v2 = b.bitcast(tv2f16, b_hdr);
    const sc_h = b.compositeExtract(tf16, hdr_v2, 0);
    const bi_h = b.compositeExtract(tf16, hdr_v2, 1);
    const sc_v2 = b.compositeConstruct(tv2f16, &.{ sc_h, sc_h });
    const bi_v2 = b.compositeConstruct(tv2f16, &.{ bi_h, bi_h });
    const v0 = emitDequantQk4WordToV4(b, b.compositeExtract(tu32, b_v2, 0), sc_v2, bi_v2);
    const v1 = emitDequantQk4WordToV4(b, b.compositeExtract(tu32, b_v2, 1), sc_v2, bi_v2);
    b.storeWorkgroup(shared_b, b_lds_v4_base, v0);
    b.storeWorkgroup(shared_b, b.uadd(b_lds_v4_base, b.constU32(1)), v1);
}

pub fn emitDequantQk4V4ToLdsV4(b: *Builder, shared_b: u32, b_lds_v4_base: u32, b_hdr: u32, b_v4: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const hdr_v2 = b.bitcast(tv2f16, b_hdr);
    const sc_h = b.compositeExtract(tf16, hdr_v2, 0);
    const bi_h = b.compositeExtract(tf16, hdr_v2, 1);
    const sc_v2 = b.compositeConstruct(tv2f16, &.{ sc_h, sc_h });
    const bi_v2 = b.compositeConstruct(tv2f16, &.{ bi_h, bi_h });
    inline for (0..4) |wi| {
        const v = emitDequantQk4WordToV4(b, b.compositeExtract(tu32, b_v4, @intCast(wi)), sc_v2, bi_v2);
        const dst = if (wi == 0) b_lds_v4_base else b.uadd(b_lds_v4_base, b.constU32(@intCast(wi)));
        b.storeWorkgroup(shared_b, dst, v);
    }
}

// 2x2 register-tiled WMMA K-tile loop (DontUnroll on ks=0..k_tile step 16, 4 independent accs, 1:1 LDS-to-WMMA ratio).
pub fn emitWmmaKTileQuadLoop(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row: u32,
    a1_row: u32,
    b0_row: u32,
    b1_row: u32,
    comptime sa_stride: u32,
    comptime sb_stride: u32,
    comptime k_tile: u32,
    acc_vars: [4]u32,
    ks_v: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(ks_v, b.constU32(0));
    const lp_k = b.loopBegin();
    const ks = b.loadVar(ks_v, tu32);
    loopCondDontUnroll(b, lp_k, b.uLt(ks, b.constU32(k_tile)));

    const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a0_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
    const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b0_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[0], b.coopMatMulAdd(mat_c_ty, ma0, mb0, b.loadVar(acc_vars[0], mat_c_ty), spv.CoopMatOperands.none));

    const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b1_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[1], b.coopMatMulAdd(mat_c_ty, ma0, mb1, b.loadVar(acc_vars[1], mat_c_ty), spv.CoopMatOperands.none));

    const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a1_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
    b.storeVar(acc_vars[3], b.coopMatMulAdd(mat_c_ty, ma1, mb1, b.loadVar(acc_vars[3], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(acc_vars[2], b.coopMatMulAdd(mat_c_ty, ma1, mb0, b.loadVar(acc_vars[2], mat_c_ty), spv.CoopMatOperands.none));

    b.loopContinue(lp_k);
    b.storeVar(ks_v, b.uadd(b.loadVar(ks_v, tu32), b.constU32(16)));
    b.loopEnd(lp_k);
}

// 2x2 register-tiled WMMA K-tile loop over v4u32 LDS arrays (DontUnroll on ks_v4=0..k_tile_v4 step 2, stride in v4u32 units).
pub fn emitWmmaKTileQuadLoopV4(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row_v4: u32,
    a1_row_v4: u32,
    b0_row_v4: u32,
    b1_row_v4: u32,
    comptime sa_stride_v4: u32,
    comptime sb_stride_v4: u32,
    comptime k_tile_v4: u32,
    acc_vars: [4]u32,
    ks_v: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(ks_v, b.constU32(0));
    const lp_k = b.loopBegin();
    const ks = b.loadVar(ks_v, tu32);
    loopCondDontUnroll(b, lp_k, b.uLt(ks, b.constU32(k_tile_v4)));

    const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a0_row_v4, ks)), b.constU32(sa_stride_v4), spv.CoopMatLayout.row_major);
    const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b0_row_v4, ks)), b.constU32(sb_stride_v4), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[0], b.coopMatMulAdd(mat_c_ty, ma0, mb0, b.loadVar(acc_vars[0], mat_c_ty), spv.CoopMatOperands.none));

    const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b1_row_v4, ks)), b.constU32(sb_stride_v4), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[1], b.coopMatMulAdd(mat_c_ty, ma0, mb1, b.loadVar(acc_vars[1], mat_c_ty), spv.CoopMatOperands.none));

    const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a1_row_v4, ks)), b.constU32(sa_stride_v4), spv.CoopMatLayout.row_major);
    b.storeVar(acc_vars[3], b.coopMatMulAdd(mat_c_ty, ma1, mb1, b.loadVar(acc_vars[3], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(acc_vars[2], b.coopMatMulAdd(mat_c_ty, ma1, mb0, b.loadVar(acc_vars[2], mat_c_ty), spv.CoopMatOperands.none));

    b.loopContinue(lp_k);
    b.storeVar(ks_v, b.uadd(b.loadVar(ks_v, tu32), b.constU32(2)));
    b.loopEnd(lp_k);
}

pub fn emitWmmaKTile32QuadLoop(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row: u32,
    a1_row: u32,
    b0_row: u32,
    b1_row: u32,
    comptime sa_stride: u32,
    comptime sb_stride: u32,
    acc_vars: [4]u32,
    ks_v: u32,
) void {
    emitWmmaKTileQuadLoop(b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE, acc_vars, ks_v);
}
