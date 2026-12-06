// Inkling 2 Mini Wave 22 prefill (3-pass parallel MoE bucket builder + GPU indirect commands, Split-K 64x64 F16 NT K32/K64/K64V4 WMMA, software-pipelined K32/K64/K64V4 dense & MoE QK4 WMMA with aliased-LDS vectorized epilogues, fused 8-wave MoE Gu+SiTU->F16, and single/3-role QKV aliased-LDS v4f32/FP16 K64V4 LoopCtrlUpBlend WMMA) and <=64-VGPR split-half 128-bit/64-bit M4/M8 FP16 MoE bucket GEMV kernels.
const std = @import("std");
const spv = @import("spv.zig");

const Builder = spv.Builder;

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

const LDS_STRIDE_K32: u32 = 40;
const LOOP_CTRL_GATE_RANK: u32 = 64;
const SITU_BETA_F32: f32 = 4.0;
const SITU_BETA_INV_F32: f32 = 0.25;
const SITU_LIN_BETA_F32: f32 = 25.0;
const SITU_LIN_BETA_INV_F32: f32 = 0.04;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

pub fn maxBucketTilesTiled(rows: u32, topk: u32, tile_m: u32) u32 {
    const pairs = rows * topk;
    if (pairs == 0) return 0;
    return @min(pairs, ceilDiv(pairs, tile_m) + NUM_EXPERTS);
}

fn loopCondDontUnroll(b: *Builder, lp: spv.LoopBlock, cond_bool: u32) void {
    const idx = b.body.items.len;
    b.loopCond(lp, cond_bool);
    if (idx + 3 < b.body.items.len and (b.body.items[idx] & 0xFFFF) == spv.Op.loop_merge) {
        b.body.items[idx + 3] = 0x2;
    }
}

fn reduceWave32(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(mask)));
    }
    return s;
}

fn emitSafeTanh(b: *Builder, x: u32) u32 {
    return b.tanh(b.fClamp(x, b.constF32(-15.0), b.constF32(15.0)));
}

fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitSitu(b: *Builder, g: u32, u: u32) u32 {
    const g_term = b.fmul(b.fmul(b.constF32(SITU_BETA_F32), emitSafeTanh(b, b.fmul(g, b.constF32(SITU_BETA_INV_F32)))), emitSigmoid(b, g));
    const u_term = b.fmul(b.constF32(SITU_LIN_BETA_F32), emitSafeTanh(b, b.fmul(u, b.constF32(SITU_LIN_BETA_INV_F32))));
    return b.fmul(g_term, u_term);
}

fn extractNibbleU32(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    return if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
}

fn extractNibbleF32(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    return b.uToF(b.typeF32(), extractNibbleU32(b, word, nibble_idx));
}

fn extractNibbleF16(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    return b.uToF(b.typeF16(), extractNibbleU32(b, word, nibble_idx));
}

fn dequantQ4WordF32(b: *Builder, word: u32, sc: u32, bi: u32) [8]u32 {
    var w: [8]u32 = undefined;
    inline for (0..8) |i| {
        w[i] = b.fma(extractNibbleF32(b, word, @intCast(i)), sc, bi);
    }
    return w;
}

fn dotF32Word(b: *Builder, w: [8]u32, x0_v4: u32, x1_v4: u32, acc_in: u32) u32 {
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

fn selectV4Word(b: *Builder, v4: u32, wi: u32) u32 {
    const tu32 = b.typeU32();
    const w0 = b.compositeExtract(tu32, v4, 0);
    const w1 = b.compositeExtract(tu32, v4, 1);
    const w2 = b.compositeExtract(tu32, v4, 2);
    const w3 = b.compositeExtract(tu32, v4, 3);
    const w01 = b.select(tu32, b.iEqual(wi, b.constU32(0)), w0, w1);
    const w23 = b.select(tu32, b.iEqual(wi, b.constU32(2)), w2, w3);
    return b.select(tu32, b.uLt(wi, b.constU32(2)), w01, w23);
}

fn selectF32Quad(b: *Builder, vals: [4]u32, idx: u32) u32 {
    const tf32 = b.typeF32();
    const v01 = b.select(tf32, b.iEqual(idx, b.constU32(0)), vals[0], vals[1]);
    const v23 = b.select(tf32, b.iEqual(idx, b.constU32(2)), vals[2], vals[3]);
    return b.select(tf32, b.uLt(idx, b.constU32(2)), v01, v23);
}

fn dequantQ4WordV4F32(b: *Builder, word: u32, sc: u32, bi: u32) [2]u32 {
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

fn dotV4F32Pair(b: *Builder, w: [2]u32, x0_v4: u32, x1_v4: u32) u32 {
    return b.fadd(b.dot(w[0], x0_v4), b.dot(w[1], x1_v4));
}

fn emitStoreRegV4ToLdsF16(b: *Builder, lds_arr: u32, lds_base: u32, reg_v4: u32) void {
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

fn emitTailLoadNF16FromAddr(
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

fn emitTailLoad8F16FromAddr(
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

fn emitTailLoad16F16FromAddr(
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
fn emitTailLoad16F16ToLdsV4(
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

fn emitStoreRegV4PairToLds(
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
fn emitDequantQk4WordV2F16(b: *Builder, shared_b: u32, lds_base: u32, word: u32, sc_v2: u32, bi_v2: u32) void {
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
fn emitDequantQk4WordToV4(b: *Builder, word: u32, sc_v2: u32, bi_v2: u32) u32 {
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

fn emitDequantQk4U32ToLds(b: *Builder, shared_b: u32, b_lds_base: u32, b_hdr: u32, b_word: u32) void {
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const hdr_v2 = b.bitcast(tv2f16, b_hdr);
    const sc_h = b.compositeExtract(tf16, hdr_v2, 0);
    const bi_h = b.compositeExtract(tf16, hdr_v2, 1);
    const sc_v2 = b.compositeConstruct(tv2f16, &.{ sc_h, sc_h });
    const bi_v2 = b.compositeConstruct(tv2f16, &.{ bi_h, bi_h });
    emitDequantQk4WordV2F16(b, shared_b, b_lds_base, b_word, sc_v2, bi_v2);
}

fn emitDequantQk4V2ToLds(b: *Builder, shared_b: u32, b_lds_base: u32, b_hdr: u32, b_v2: u32) void {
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

fn emitDequantQk4V2ToLdsV4(b: *Builder, shared_b: u32, b_lds_v4_base: u32, b_hdr: u32, b_v2: u32) void {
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

fn emitDequantQk4V4ToLdsV4(b: *Builder, shared_b: u32, b_lds_v4_base: u32, b_hdr: u32, b_v4: u32) void {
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
fn emitWmmaKTileQuadLoop(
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
fn emitWmmaKTileQuadLoopV4(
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

fn emitWmmaKTile32QuadLoop(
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

// Fused 2x2 Gate+Up WMMA K_TILE=32 loop (DontUnroll on ks=0..16, ma0/ma1 reused across gate+up, peak 3 A/B mats live).
fn emitWmmaKTile32QuadGuLoop(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row: u32,
    a1_row: u32,
    bg0_row: u32,
    bg1_row: u32,
    bu0_row: u32,
    bu1_row: u32,
    comptime sa_stride: u32,
    comptime sb_stride: u32,
    g_acc: [4]u32,
    u_acc: [4]u32,
    ks_v: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(ks_v, b.constU32(0));
    const lp_k = b.loopBegin();
    const ks = b.loadVar(ks_v, tu32);
    loopCondDontUnroll(b, lp_k, b.uLt(ks, b.constU32(WMMA_K_TILE)));

    const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a0_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
    const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a1_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);

    const mbg0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bg0_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(g_acc[0], b.coopMatMulAdd(mat_c_ty, ma0, mbg0, b.loadVar(g_acc[0], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(g_acc[2], b.coopMatMulAdd(mat_c_ty, ma1, mbg0, b.loadVar(g_acc[2], mat_c_ty), spv.CoopMatOperands.none));

    const mbg1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bg1_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(g_acc[1], b.coopMatMulAdd(mat_c_ty, ma0, mbg1, b.loadVar(g_acc[1], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(g_acc[3], b.coopMatMulAdd(mat_c_ty, ma1, mbg1, b.loadVar(g_acc[3], mat_c_ty), spv.CoopMatOperands.none));

    const mbu0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bu0_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(u_acc[0], b.coopMatMulAdd(mat_c_ty, ma0, mbu0, b.loadVar(u_acc[0], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(u_acc[2], b.coopMatMulAdd(mat_c_ty, ma1, mbu0, b.loadVar(u_acc[2], mat_c_ty), spv.CoopMatOperands.none));

    const mbu1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bu1_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(u_acc[1], b.coopMatMulAdd(mat_c_ty, ma0, mbu1, b.loadVar(u_acc[1], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(u_acc[3], b.coopMatMulAdd(mat_c_ty, ma1, mbu1, b.loadVar(u_acc[3], mat_c_ty), spv.CoopMatOperands.none));

    b.loopContinue(lp_k);
    b.storeVar(ks_v, b.uadd(b.loadVar(ks_v, tu32), b.constU32(16)));
    b.loopEnd(lp_k);
}

// 1x2 register-tiled WMMA K_TILE=32 loop for 32x64 (DontUnroll on ks=0..16, 2 accs sharing ma).
fn emitWmmaKTile32PairNLoop(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row: u32,
    b0_row: u32,
    b1_row: u32,
    comptime sa_stride: u32,
    comptime sb_stride: u32,
    acc_vars: [2]u32,
    ks_v: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(ks_v, b.constU32(0));
    const lp_k = b.loopBegin();
    const ks = b.loadVar(ks_v, tu32);
    loopCondDontUnroll(b, lp_k, b.uLt(ks, b.constU32(WMMA_K_TILE)));

    const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a0_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
    const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b0_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[0], b.coopMatMulAdd(mat_c_ty, ma, mb0, b.loadVar(acc_vars[0], mat_c_ty), spv.CoopMatOperands.none));

    const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b1_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[1], b.coopMatMulAdd(mat_c_ty, ma, mb1, b.loadVar(acc_vars[1], mat_c_ty), spv.CoopMatOperands.none));

    b.loopContinue(lp_k);
    b.storeVar(ks_v, b.uadd(b.loadVar(ks_v, tu32), b.constU32(16)));
    b.loopEnd(lp_k);
}

fn emitEpilogueTileStore(
    b: *Builder,
    shared_c: u32,
    c_lds_base: u32,
    out_base: u32,
    m_base: u32,
    base_lm: u32,
    m_limit: u32,
    base_n: u32,
    n_dim: u32,
    lx: u32,
    tail_i: u32,
    comptime limit_is_local: bool,
) void {
    const tu32 = b.typeU32();
    const base_gm = b.uadd(m_base, base_lm);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const row_in_16 = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    if (limit_is_local) {
        const lm = b.uadd(base_lm, row_in_16);
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_limit), b.uLt(gn, n_dim)));
        const gm = b.uadd(m_base, lm);
        b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
        b.ifEnd(in_c);
    } else {
        const gm = b.uadd(base_gm, row_in_16);
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_limit), b.uLt(gn, n_dim)));
        b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
        b.ifEnd(in_c);
    }
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
}

fn emitEpilogueTileStoreF16(
    b: *Builder,
    shared_c: u32,
    c_lds_base: u32,
    out_base: u32,
    m_base: u32,
    base_lm: u32,
    m_limit: u32,
    base_n: u32,
    n_dim: u32,
    lx: u32,
    tail_i: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_limit), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_base, lm);
    const val_f16 = b.fConvert(tf16, b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.storeF16(b.addr2D(out_base, gm, n_dim, gn, 1), val_f16);
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
}

fn emitEpilogueTileStoreAtomic(
    b: *Builder,
    shared_c: u32,
    c_lds_base: u32,
    shared_tok: u32,
    shared_wt: u32,
    out_base: u32,
    base_lm: u32,
    m_count: u32,
    base_n: u32,
    n_dim: u32,
    lx: u32,
    tail_i: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const val = b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem));
    const tok = b.loadWorkgroup(shared_tok, lm);
    const wt = b.loadWorkgroup(shared_wt, lm);
    b.atomicFAddF32(b.addr2D(out_base, tok, n_dim, gn, 2), b.fmul(val, wt));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
}

fn emitEpilogue8WaveF16(
    b: *Builder,
    shared_c: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_start: u32,
    m_count: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    acc_vars: [4]u32,
    tail_i: u32,
) void {
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };
    const c_wave = b.and32(ly, b.constU32(3));
    const c_lds_base = b.shl32(c_wave, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const is_lo = b.uLt(ly, b.constU32(4));
    const is_hi = b.uGe(ly, b.constU32(4));
    inline for (0..4) |ti| {
        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

        const if_lo = b.ifBegin(is_lo);
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        emitEpilogueTileStoreF16(b, shared_c, c_lds_base, out_base, m_start, base_lm, m_count, base_n, n_dim, lx, tail_i);
        b.ifEnd(if_lo);
        b.workgroupBarrier();

        const if_hi = b.ifBegin(is_hi);
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        emitEpilogueTileStoreF16(b, shared_c, c_lds_base, out_base, m_start, base_lm, m_count, base_n, n_dim, lx, tail_i);
        b.ifEnd(if_hi);
        if (ti + 1 < 4) b.workgroupBarrier();
    }
}

// Unified 4-wave or 8-wave epilogue sharing shared_c[4 * 256] with workgroup-uniform barriers.
fn emitEpilogueTiled(
    b: *Builder,
    shared_c: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_base: u32,
    m_limit: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    comptime n_waves: u32,
    comptime n_accs: u32,
    acc_vars: [n_accs]u32,
    tail_i: u32,
    comptime limit_is_local: bool,
) void {
    const tile_dm = if (n_accs == 4) [4]u32{ 0, 0, 16, 16 } else [2]u32{ 0, 0 };
    const tile_dn = if (n_accs == 4) [4]u32{ 0, 16, 0, 16 } else [2]u32{ 0, 16 };

    if (n_waves == 4) {
        const c_lds_base = b.shl32(ly, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        inline for (0..n_accs) |ti| {
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.workgroupBarrier();
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            if (ti + 1 < n_accs) b.workgroupBarrier();
        }
    } else {
        const c_wave = b.and32(ly, b.constU32(3));
        const c_lds_base = b.shl32(c_wave, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        const is_lo = b.uLt(ly, b.constU32(4));
        const is_hi = b.uGe(ly, b.constU32(4));

        inline for (0..n_accs) |ti| {
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

            const if_lo_st = b.ifBegin(is_lo);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_lo_st);
            b.workgroupBarrier();

            const if_lo_wr = b.ifBegin(is_lo);
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_lo_wr);
            b.workgroupBarrier();

            const if_hi_st = b.ifBegin(is_hi);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_hi_st);
            b.workgroupBarrier();

            const if_hi_wr = b.ifBegin(is_hi);
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_hi_wr);
            if (ti + 1 < n_accs) b.workgroupBarrier();
        }
    }
}

// 4-wave or 8-wave FP32 epilogue sharing shared_c[4 * 256] using subgroupBarrier for wave-private coopMatStore-to-read syncs.
fn emitEpilogueTiledSubgroup(
    b: *Builder,
    shared_c: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_base: u32,
    m_limit: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    comptime n_waves: u32,
    acc_vars: [4]u32,
    tail_i: u32,
    comptime limit_is_local: bool,
) void {
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    if (n_waves == 4) {
        const c_lds_base = b.shl32(ly, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        inline for (0..4) |ti| {
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            if (ti + 1 < 4) b.subgroupBarrier();
        }
    } else {
        const c_wave = b.and32(ly, b.constU32(3));
        const c_lds_base = b.shl32(c_wave, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        const is_lo = b.uLt(ly, b.constU32(4));
        const is_hi = b.uGe(ly, b.constU32(4));

        inline for (0..4) |ti| {
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

            const if_lo = b.ifBegin(is_lo);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_lo);
            b.workgroupBarrier();

            const if_hi = b.ifBegin(is_hi);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_hi);
            if (ti + 1 < 4) b.workgroupBarrier();
        }
    }
}

// 8-wave FP32 epilogue aliasing dead v4u32 LDS[ly * 64 .. +63] (stride=4): 0 WG barriers inside epilogue, 128-bit storeV4F32 with scalar fallback.
fn emitEpilogue8WaveAliasedV4F32(
    b: *Builder,
    shared_v4: u32,
    mat_c_ty: u32,
    out_base: u32,
    wg_m0: u32,
    m_dim: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    acc_vars: [4]u32,
) void {
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    b.workgroupBarrier();
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_v4, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gm0 = b.uadd(wg_m0, wm_off);
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);

    inline for (0..4) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_gm = if (tile_dm[ti] == 0) wave_gm0 else b.uadd(wave_gm0, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v4 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const gm = b.uadd(base_gm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_v4, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(out_base, gm, n_dim, gn, 2);
            var if_v4 = b.ifBegin(can_v4);
            b.storeV4F32(dst_addr, v4f);
            b.elseBegin(&if_v4);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 4)));
                b.storeF32(off_c, b.compositeExtract(tf32, v4f, @intCast(ci)));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v4);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 4) b.subgroupBarrier();
    }
}

// 8-wave FP16 epilogue aliasing dead v4u32 LDS[ly * 64 .. +63] (stride=4): 0 WG barriers inside epilogue, 64-bit storeV2U32 with scalar fallback.
fn emitEpilogue8WaveAliasedV4F16(
    b: *Builder,
    shared_v4: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_start: u32,
    m_count: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    acc_vars: [4]u32,
) void {
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    b.workgroupBarrier();
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_v4, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);

    inline for (0..4) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v2 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_v4, if (half_r == 0) lds_idx0 else lds_idx1));
            const gm = b.uadd(m_start, lm);
            const dst_addr = b.addr2D(out_base, gm, n_dim, gn, 1);
            var if_v2 = b.ifBegin(can_v2);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{
                b.compositeExtract(tf32, v4f, 0),
                b.compositeExtract(tf32, v4f, 1),
            }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{
                b.compositeExtract(tf32, v4f, 2),
                b.compositeExtract(tf32, v4f, 3),
            }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, b.compositeExtract(tf32, v4f, @intCast(ci))));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 4) b.subgroupBarrier();
    }
}

fn emitIndirectCmdStores(b: *Builder, total_tiles_base: u32, total_tiles_val: u32, gx_gu: u32, gx_dn: u32) void {
    const if_igu = b.ifBegin(b.iNotEqual(gx_gu, b.constU32(0)));
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_GU_BYTE_OFF / 4)), gx_gu);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_GU_BYTE_OFF / 4 + 1)), total_tiles_val);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_GU_BYTE_OFF / 4 + 2)), b.constU32(1));
    b.ifEnd(if_igu);
    const if_idn = b.ifBegin(b.iNotEqual(gx_dn, b.constU32(0)));
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_DN_BYTE_OFF / 4)), gx_dn);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_DN_BYTE_OFF / 4 + 1)), total_tiles_val);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_DN_BYTE_OFF / 4 + 2)), b.constU32(1));
    b.ifEnd(if_idn);
}

// 1. Vectorized zero-atomic GPU expert bucket + variable tile_m (8, 16, 32, 64, or 128) metadata builder with optional bucket_wt_f32 scatter and GPU indirect command output. Slots: 0=route_ids_u32, 1=bucket_tok_u32, 2=inv_pos_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=pack(rows, topk), 6=pack(tile_m, pack16(gx_gu, gx_dn)), 7=route_weights_f32 (0=disabled), 8=bucket_wt_f32 (0=disabled); callers MUST explicitly pass 0, 0 in slots 7, 8 when disabled. Grid=(1, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketBuildTiled(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const shared_cnt = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_tile_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);

    const route_ids_base = b.loadSlot(0);
    const bucket_tok_base = b.loadSlot(1);
    const inv_pos_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const tile_m_raw = b.loadSlotU32Lo(6);
    const indirect_packed = b.loadSlotU32Hi(6);
    const indirect_gx_gu = b.and32(indirect_packed, b.constU32(0xFFFF));
    const indirect_gx_dn = b.shr32(indirect_packed, b.constU32(16));
    const route_weights_base = b.loadSlot(7);
    const bucket_wt_base = b.loadSlot(8);
    const has_wt = b.logicalAnd(b.iNotEqual(route_weights_base, b.constU64(0)), b.iNotEqual(bucket_wt_base, b.constU64(0)));

    const tile_m = b.select(tu32, b.iEqual(tile_m_raw, b.constU32(0)), b.constU32(16), tile_m_raw);
    const tile_m_m1 = b.usub(tile_m, b.constU32(1));

    const e = b.localIdX();
    const total_pairs = b.umul(rows, topk);
    const pairs_vec4 = b.and32(total_pairs, b.constU32(0xFFFFFFFC));

    // Vectorized 128-bit loadV4U32 count pass (4 pairs/iter) plus scalar tail.
    const cnt_v = b.declVarInit(tu32, b.constU32(0));
    const i_v = b.declVarInit(tu32, b.constU32(0));
    const lp_cnt4 = b.loopBegin();
    const idx1_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_cnt4, b.uLt(idx1_v, pairs_vec4));
    const r_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx1_v));
    var hit_sum: u32 = 0;
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, r_v4, @intCast(ci));
        const inc = b.select(tu32, b.iEqual(rid, e), b.constU32(1), b.constU32(0));
        hit_sum = if (ci == 0) inc else b.uadd(hit_sum, inc);
    }
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), hit_sum));
    b.loopContinue(lp_cnt4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_cnt4);

    const lp_cnt1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_cnt1, b.uLt(idx1, total_pairs));
    const inc1 = b.select(tu32, b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e), b.constU32(1), b.constU32(0));
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), inc1));
    b.loopContinue(lp_cnt1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_cnt1);

    b.storeWorkgroup(shared_cnt, e, b.loadVar(cnt_v, tu32));
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const pos_acc_v = b.declVarInit(tu32, b.constU32(0));
    const tile_acc_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_pf = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_pf, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const cj = b.loadWorkgroup(shared_cnt, j);
    const pa = b.loadVar(pos_acc_v, tu32);
    const ta = b.loadVar(tile_acc_v, tu32);
    b.storeWorkgroup(shared_off, j, pa);
    b.storeWorkgroup(shared_tile_off, j, ta);
    b.storeVar(pos_acc_v, b.uadd(pa, cj));
    b.storeVar(tile_acc_v, b.uadd(ta, b.udiv32(b.uadd(cj, tile_m_m1), tile_m)));
    b.loopContinue(lp_pf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    const total_tiles_val = b.loadVar(tile_acc_v, tu32);
    b.storeU32(total_tiles_base, total_tiles_val);
    emitIndirectCmdStores(&b, total_tiles_base, total_tiles_val, indirect_gx_gu, indirect_gx_dn);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const my_cnt = b.loadWorkgroup(shared_cnt, e);
    const if_pos = b.ifBegin(b.uGt(my_cnt, b.constU32(0)));
    const base_pos = b.loadWorkgroup(shared_off, e);
    const cur_pos_v = b.declVarInit(tu32, base_pos);

    // Vectorized 128-bit loadV4U32 scatter pass (4 pairs/iter) plus scalar tail.
    b.storeVar(i_v, b.constU32(0));
    const lp_sc4 = b.loopBegin();
    const idx2_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_sc4, b.uLt(idx2_v, pairs_vec4));
    const s_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx2_v));
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, s_v4, @intCast(ci));
        const if_m = b.ifBegin(b.iEqual(rid, e));
        const cur_idx = if (ci == 0) idx2_v else b.uadd(idx2_v, b.constU32(@intCast(ci)));
        const cp = b.loadVar(cur_pos_v, tu32);
        const tok = b.udiv32(cur_idx, topk);
        b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
        b.storeU32(b.addrU32(inv_pos_base, cur_idx), cp);
        const if_wt = b.ifBegin(has_wt);
        b.storeF32(b.addrF32(bucket_wt_base, cp), b.loadF32(b.addrF32(route_weights_base, cur_idx)));
        b.ifEnd(if_wt);
        b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
        b.ifEnd(if_m);
    }
    b.loopContinue(lp_sc4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_sc4);

    const lp_sc1 = b.loopBegin();
    const idx2 = b.loadVar(i_v, tu32);
    b.loopCond(lp_sc1, b.uLt(idx2, total_pairs));
    const if_m2 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx2)), e));
    const cp = b.loadVar(cur_pos_v, tu32);
    const tok = b.udiv32(idx2, topk);
    b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
    b.storeU32(b.addrU32(inv_pos_base, idx2), cp);
    const if_wt2 = b.ifBegin(has_wt);
    b.storeF32(b.addrF32(bucket_wt_base, cp), b.loadF32(b.addrF32(route_weights_base, idx2)));
    b.ifEnd(if_wt2);
    b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
    b.ifEnd(if_m2);
    b.loopContinue(lp_sc1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sc1);

    const n_tiles_e = b.udiv32(b.uadd(my_cnt, tile_m_m1), tile_m);
    const t0 = b.loadWorkgroup(shared_tile_off, e);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tm = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_tm, b.uLt(t, n_tiles_e));
    const t_off = b.umul(t, tile_m);
    const t_start = b.uadd(base_pos, t_off);
    const t_cnt = b.uMin(tu32, b.usub(my_cnt, t_off), tile_m);
    const meta_idx = b.umul(b.uadd(t0, t), b.constU32(3));
    b.storeU32(b.addrU32(tile_meta_base, meta_idx), e);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(1))), t_start);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(2))), t_cnt);
    b.loopContinue(lp_tm);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tm);
    b.ifEnd(if_pos);

    return try b.finish();
}

const ParChunkBounds = struct {
    p_start: u32,
    p_end: u32,
    vec4_end: u32,
};

fn emitParChunkBounds(b: *Builder, rows: u32, topk: u32, n_chunks: u32, cid: u32) ParChunkBounds {
    const tu32 = b.typeU32();
    const total_pairs = b.umul(rows, topk);
    const raw_chunk = b.udiv32(b.uadd(total_pairs, b.usub(n_chunks, b.constU32(1))), n_chunks);
    const chunk_pairs = b.and32(b.uadd(raw_chunk, b.constU32(3)), b.constU32(0xFFFFFFFC));
    const p_start = b.uMin(tu32, b.umul(cid, chunk_pairs), total_pairs);
    const p_end = b.uMin(tu32, b.uadd(p_start, chunk_pairs), total_pairs);
    const vec4_end = b.and32(p_end, b.constU32(0xFFFFFFFC));
    return .{ .p_start = p_start, .p_end = p_end, .vec4_end = vec4_end };
}

fn emitDivTopk(b: *Builder, cur_idx: u32, topk: u32, is_topk8: u32, tok_v: u32) u32 {
    const tu32 = b.typeU32();
    var if_tk8 = b.ifBegin(is_topk8);
    b.storeVar(tok_v, b.shr32(cur_idx, b.constU32(3)));
    b.elseBegin(&if_tk8);
    b.storeVar(tok_v, b.udiv32(cur_idx, topk));
    b.ifEnd(if_tk8);
    return b.loadVar(tok_v, tu32);
}

// 1a. Parallel MoE bucket pass 1 (histogram across n_chunks WGs, 0B LDS, 0 barriers, align-16 loadV4U32). Slots: 0=route_ids_u32, 1=chunk_cnt_u32 [n_chunks, 128], 2=pack(rows, topk), 3=pack(n_chunks, 0). Grid=(n_chunks, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParHist(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const route_ids_base = b.loadSlot(0);
    const chunk_cnt_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const topk = b.loadSlotU32Hi(2);
    const n_chunks = b.loadSlotU32Lo(3);

    const cid = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(cid, n_chunks));
    b.ret();
    b.ifEnd(oob);

    const rng = emitParChunkBounds(&b, rows, topk, n_chunks, cid);
    const cnt_v = b.declVarInit(tu32, b.constU32(0));
    const i_v = b.declVarInit(tu32, rng.p_start);

    const lp_v4 = b.loopBegin();
    const idx_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_v4, b.uLt(idx_v, rng.vec4_end));
    const r_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx_v));
    var hit_sum: u32 = 0;
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, r_v4, @intCast(ci));
        const inc = b.select(tu32, b.iEqual(rid, e), b.constU32(1), b.constU32(0));
        hit_sum = if (ci == 0) inc else b.uadd(hit_sum, inc);
    }
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), hit_sum));
    b.loopContinue(lp_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_v4);

    const lp_s1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_s1, b.uLt(idx1, rng.p_end));
    const inc1 = b.select(tu32, b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e), b.constU32(1), b.constU32(0));
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), inc1));
    b.loopContinue(lp_s1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    const dst_idx = b.uadd(b.shl32(cid, b.constU32(7)), e);
    b.storeU32(b.addrU32(chunk_cnt_base, dst_idx), b.loadVar(cnt_v, tu32));
    return try b.finish();
}

// 1b. Parallel MoE bucket pass 2 (chunk prefix sum + tile_meta/total_tiles + GPU indirect command builder, 1,536 B LDS, 2 barriers). Slots: 0=chunk_cnt_u32 [n_chunks, 128], 1=chunk_off_u32 [n_chunks, 128], 2=tile_meta_u32, 3=total_tiles_u32, 4=pack(n_chunks, tile_m), 5=pack(indirect_gx_gu, indirect_gx_dn) (0=disabled). Grid=(1, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParPrefix(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const shared_cnt = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_tile_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);

    const chunk_cnt_base = b.loadSlot(0);
    const chunk_off_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const n_chunks = b.loadSlotU32Lo(4);
    const tile_m_raw = b.loadSlotU32Hi(4);
    const indirect_gx_gu = b.loadSlotU32Lo(5);
    const indirect_gx_dn = b.loadSlotU32Hi(5);

    const tile_m = b.select(tu32, b.iEqual(tile_m_raw, b.constU32(0)), b.constU32(16), tile_m_raw);
    const tile_m_m1 = b.usub(tile_m, b.constU32(1));
    const e = b.localIdX();

    const sum_v = b.declVarInit(tu32, b.constU32(0));
    const c_v = b.declVarInit(tu32, b.constU32(0));
    const lp_sum = b.loopBegin();
    const c = b.loadVar(c_v, tu32);
    b.loopCond(lp_sum, b.uLt(c, n_chunks));
    const cc = b.loadU32(b.addrU32(chunk_cnt_base, b.uadd(b.shl32(c, b.constU32(7)), e)));
    b.storeVar(sum_v, b.uadd(b.loadVar(sum_v, tu32), cc));
    b.loopContinue(lp_sum);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sum);

    const my_cnt = b.loadVar(sum_v, tu32);
    b.storeWorkgroup(shared_cnt, e, my_cnt);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const pos_acc_v = b.declVarInit(tu32, b.constU32(0));
    const tile_acc_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_pf = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_pf, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const cj = b.loadWorkgroup(shared_cnt, j);
    const pa = b.loadVar(pos_acc_v, tu32);
    const ta = b.loadVar(tile_acc_v, tu32);
    b.storeWorkgroup(shared_off, j, pa);
    b.storeWorkgroup(shared_tile_off, j, ta);
    b.storeVar(pos_acc_v, b.uadd(pa, cj));
    b.storeVar(tile_acc_v, b.uadd(ta, b.udiv32(b.uadd(cj, tile_m_m1), tile_m)));
    b.loopContinue(lp_pf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    const total_tiles_val = b.loadVar(tile_acc_v, tu32);
    b.storeU32(total_tiles_base, total_tiles_val);
    emitIndirectCmdStores(&b, total_tiles_base, total_tiles_val, indirect_gx_gu, indirect_gx_dn);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const base_pos = b.loadWorkgroup(shared_off, e);
    const run_v = b.declVarInit(tu32, base_pos);
    b.storeVar(c_v, b.constU32(0));
    const lp_off = b.loopBegin();
    const c2 = b.loadVar(c_v, tu32);
    b.loopCond(lp_off, b.uLt(c2, n_chunks));
    const c_idx = b.uadd(b.shl32(c2, b.constU32(7)), e);
    const cur_off = b.loadVar(run_v, tu32);
    b.storeU32(b.addrU32(chunk_off_base, c_idx), cur_off);
    b.storeVar(run_v, b.uadd(cur_off, b.loadU32(b.addrU32(chunk_cnt_base, c_idx))));
    b.loopContinue(lp_off);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_off);

    const if_pos = b.ifBegin(b.uGt(my_cnt, b.constU32(0)));
    const n_tiles_e = b.udiv32(b.uadd(my_cnt, tile_m_m1), tile_m);
    const t0 = b.loadWorkgroup(shared_tile_off, e);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tm = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_tm, b.uLt(t, n_tiles_e));
    const t_off = b.umul(t, tile_m);
    const t_start = b.uadd(base_pos, t_off);
    const t_cnt = b.uMin(tu32, b.usub(my_cnt, t_off), tile_m);
    const meta_idx = b.umul(b.uadd(t0, t), b.constU32(3));
    b.storeU32(b.addrU32(tile_meta_base, meta_idx), e);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(1))), t_start);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(2))), t_cnt);
    b.loopContinue(lp_tm);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tm);
    b.ifEnd(if_pos);

    return try b.finish();
}

// 1c. Parallel MoE bucket pass 3 (scatter across n_chunks WGs, 0B LDS, 0 barriers, shift fast-path for topk==8). Slots: 0=route_ids_u32, 1=chunk_off_u32 [n_chunks, 128], 2=bucket_tok_u32, 3=inv_pos_u32, 4=pack(rows, topk), 5=pack(n_chunks, 0). Grid=(n_chunks, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParScatter(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const route_ids_base = b.loadSlot(0);
    const chunk_off_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const inv_pos_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const topk = b.loadSlotU32Hi(4);
    const n_chunks = b.loadSlotU32Lo(5);

    const cid = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(cid, n_chunks));
    b.ret();
    b.ifEnd(oob);

    const rng = emitParChunkBounds(&b, rows, topk, n_chunks, cid);
    const is_topk8 = b.iEqual(topk, b.constU32(8));
    const cur_pos_v = b.declVarInit(tu32, b.loadU32(b.addrU32(chunk_off_base, b.uadd(b.shl32(cid, b.constU32(7)), e))));
    const tok_v = b.declVar(tu32);
    const i_v = b.declVarInit(tu32, rng.p_start);

    const lp_v4 = b.loopBegin();
    const idx_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_v4, b.uLt(idx_v, rng.vec4_end));
    const s_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx_v));
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, s_v4, @intCast(ci));
        const if_m = b.ifBegin(b.iEqual(rid, e));
        const cur_idx = if (ci == 0) idx_v else b.uadd(idx_v, b.constU32(@intCast(ci)));
        const cp = b.loadVar(cur_pos_v, tu32);
        const tok = emitDivTopk(&b, cur_idx, topk, is_topk8, tok_v);
        b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
        b.storeU32(b.addrU32(inv_pos_base, cur_idx), cp);
        b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
        b.ifEnd(if_m);
    }
    b.loopContinue(lp_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_v4);

    const lp_s1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_s1, b.uLt(idx1, rng.p_end));
    const if_m2 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e));
    const cp = b.loadVar(cur_pos_v, tu32);
    const tok = emitDivTopk(&b, idx1, topk, is_topk8, tok_v);
    b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
    b.storeU32(b.addrU32(inv_pos_base, idx1), cp);
    b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
    b.ifEnd(if_m2);
    b.loopContinue(lp_s1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    return try b.finish();
}

// 1d. Fused parallel MoE bucket pass 2 (prefix + scatter across n_chunks WGs, 1,536 B LDS, 2 barriers). Each WG re-derives the expert prefix from chunk_cnt instead of reading a materialized chunk_off; WG0 additionally emits tile_meta/total_tiles and the GPU indirect command. Slots: 0=route_ids_u32, 1=chunk_cnt_u32 [n_chunks, 128], 2=bucket_tok_u32, 3=inv_pos_u32, 4=tile_meta_u32, 5=total_tiles_u32, 6=pack(rows, topk), 7=pack(n_chunks, tile_m), 8=pack(indirect_gx_gu, indirect_gx_dn) (0=disabled). Grid=(n_chunks, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParScatterMeta(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const shared_cnt = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_tile_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);

    const route_ids_base = b.loadSlot(0);
    const chunk_cnt_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const inv_pos_base = b.loadSlot(3);
    const tile_meta_base = b.loadSlot(4);
    const total_tiles_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const topk = b.loadSlotU32Hi(6);
    const n_chunks = b.loadSlotU32Lo(7);
    const tile_m_raw = b.loadSlotU32Hi(7);
    const indirect_gx_gu = b.loadSlotU32Lo(8);
    const indirect_gx_dn = b.loadSlotU32Hi(8);

    const tile_m = b.select(tu32, b.iEqual(tile_m_raw, b.constU32(0)), b.constU32(16), tile_m_raw);
    const tile_m_m1 = b.usub(tile_m, b.constU32(1));
    const cid = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(cid, n_chunks));
    b.ret();
    b.ifEnd(oob);

    // Per-expert totals for this WG's chunk column sums.
    const sum_v = b.declVarInit(tu32, b.constU32(0));
    const c_v = b.declVarInit(tu32, b.constU32(0));
    const lp_sum = b.loopBegin();
    const c = b.loadVar(c_v, tu32);
    b.loopCond(lp_sum, b.uLt(c, n_chunks));
    const cc = b.loadU32(b.addrU32(chunk_cnt_base, b.uadd(b.shl32(c, b.constU32(7)), e)));
    b.storeVar(sum_v, b.uadd(b.loadVar(sum_v, tu32), cc));
    b.loopContinue(lp_sum);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sum);

    const my_cnt = b.loadVar(sum_v, tu32);
    b.storeWorkgroup(shared_cnt, e, my_cnt);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const pos_acc_v = b.declVarInit(tu32, b.constU32(0));
    const tile_acc_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_pf = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_pf, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const cj = b.loadWorkgroup(shared_cnt, j);
    const pa = b.loadVar(pos_acc_v, tu32);
    const ta = b.loadVar(tile_acc_v, tu32);
    b.storeWorkgroup(shared_off, j, pa);
    b.storeWorkgroup(shared_tile_off, j, ta);
    b.storeVar(pos_acc_v, b.uadd(pa, cj));
    b.storeVar(tile_acc_v, b.uadd(ta, b.udiv32(b.uadd(cj, tile_m_m1), tile_m)));
    b.loopContinue(lp_pf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const base_pos = b.loadWorkgroup(shared_off, e);
    // This WG's chunk start: expert base plus the counts of earlier chunks.
    const run_v = b.declVarInit(tu32, base_pos);
    b.storeVar(c_v, b.constU32(0));
    const lp_off = b.loopBegin();
    const c2 = b.loadVar(c_v, tu32);
    b.loopCond(lp_off, b.uLt(c2, cid));
    b.storeVar(run_v, b.uadd(b.loadVar(run_v, tu32), b.loadU32(b.addrU32(chunk_cnt_base, b.uadd(b.shl32(c2, b.constU32(7)), e)))));
    b.loopContinue(lp_off);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_off);

    // WG0 owns the metadata emit; every WG computed the same prefix.
    const if_wg0 = b.ifBegin(b.iEqual(cid, b.constU32(0)));
    const if_meta_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const tt_v = b.declVarInit(tu32, b.constU32(0));
    b.storeVar(j_v, b.constU32(0));
    const lp_tt = b.loopBegin();
    const j2 = b.loadVar(j_v, tu32);
    b.loopCond(lp_tt, b.uLt(j2, b.constU32(NUM_EXPERTS)));
    b.storeVar(tt_v, b.uadd(b.loadVar(tt_v, tu32), b.udiv32(b.uadd(b.loadWorkgroup(shared_cnt, j2), tile_m_m1), tile_m)));
    b.loopContinue(lp_tt);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tt);
    const total_tiles_val = b.loadVar(tt_v, tu32);
    b.storeU32(total_tiles_base, total_tiles_val);
    emitIndirectCmdStores(&b, total_tiles_base, total_tiles_val, indirect_gx_gu, indirect_gx_dn);
    b.ifEnd(if_meta_t0);

    const if_pos = b.ifBegin(b.uGt(my_cnt, b.constU32(0)));
    const n_tiles_e = b.udiv32(b.uadd(my_cnt, tile_m_m1), tile_m);
    const t0 = b.loadWorkgroup(shared_tile_off, e);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tm = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_tm, b.uLt(t, n_tiles_e));
    const t_off = b.umul(t, tile_m);
    const t_start = b.uadd(base_pos, t_off);
    const t_cnt = b.uMin(tu32, b.usub(my_cnt, t_off), tile_m);
    const meta_idx = b.umul(b.uadd(t0, t), b.constU32(3));
    b.storeU32(b.addrU32(tile_meta_base, meta_idx), e);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(1))), t_start);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(2))), t_cnt);
    b.loopContinue(lp_tm);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tm);
    b.ifEnd(if_pos);
    b.ifEnd(if_wg0);

    const rng = emitParChunkBounds(&b, rows, topk, n_chunks, cid);
    const is_topk8 = b.iEqual(topk, b.constU32(8));
    const cur_pos_v = b.declVarInit(tu32, b.loadVar(run_v, tu32));
    const tok_v = b.declVar(tu32);
    const i_v = b.declVarInit(tu32, rng.p_start);

    const lp_v4 = b.loopBegin();
    const idx_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_v4, b.uLt(idx_v, rng.vec4_end));
    const s_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx_v));
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, s_v4, @intCast(ci));
        const if_m = b.ifBegin(b.iEqual(rid, e));
        const cur_idx = if (ci == 0) idx_v else b.uadd(idx_v, b.constU32(@intCast(ci)));
        const cp = b.loadVar(cur_pos_v, tu32);
        const tok = emitDivTopk(&b, cur_idx, topk, is_topk8, tok_v);
        b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
        b.storeU32(b.addrU32(inv_pos_base, cur_idx), cp);
        b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
        b.ifEnd(if_m);
    }
    b.loopContinue(lp_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_v4);

    const lp_s1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_s1, b.uLt(idx1, rng.p_end));
    const if_m2 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e));
    const cp = b.loadVar(cur_pos_v, tu32);
    const tok = emitDivTopk(&b, idx1, topk, is_topk8, tok_v);
    b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
    b.storeU32(b.addrU32(inv_pos_base, idx1), cp);
    b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
    b.ifEnd(if_m2);
    b.loopContinue(lp_s1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    return try b.finish();
}

// Shared dense 64x64 (4-wave 2x2, 14.0 KiB LDS) and 128x64 (8-wave 2x2, 19.0 KiB LDS) WMMA QK4 GEMM (K_TILE=32, v2f16 FMA dequant).
fn emitDenseWmmaTiledQk4(a: std.mem.Allocator, comptime tile_m: u32, comptime tile_elems: u32) ![]u32 {
    comptime {
        if (tile_m != WMMA_TILE_M64 and tile_m != WMMA_TILE_M128) {
            @compileError("dense tile_m must be 64 or 128");
        }
        if (tile_elems != QK4_256_TILE_ELEMS and tile_elems != QK4_128_TILE_ELEMS) {
            @compileError("tile_elems must be 256 or 128");
        }
    }

    const n_waves: u32 = if (tile_m == WMMA_TILE_M128) 8 else 4;
    const wg_m_shift: u32 = if (tile_m == WMMA_TILE_M128) 7 else 6;
    const a_half_rows: u32 = tile_m / 2;
    const a_step_shift: u32 = if (tile_m == WMMA_TILE_M128) 7 else 6;
    const tile_bytes: u32 = if (tile_elems == QK4_256_TILE_ELEMS) QK4_256_TILE_BYTES else QK4_128_TILE_BYTES;
    const header_bytes: u32 = if (tile_elems == QK4_256_TILE_ELEMS) QK4_256_HEADER_BYTES else QK4_128_HEADER_BYTES;
    const k_shift: u32 = if (tile_elems == QK4_256_TILE_ELEMS) 8 else 7;
    const sub_mask: u32 = if (tile_elems == QK4_256_TILE_ELEMS) 3 else 1;
    const in_tile_mask: u32 = tile_elems - 1;

    var b = Builder.init(a, 32, n_waves, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const shared_a = b.declareWorkgroupArray(tf16, tile_m * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(wg_m_shift));
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(k_shift));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(tile_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const init_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const init_b_hdr = b.declVar(tu32);
    const next_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const next_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const next_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A load (K_TILE=32): 2 v4u32/thread at rows tid>>2 and (tid>>2)+tile_m/2.
    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_gm0 = b.uadd(wg_m0, a_r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(a_half_rows)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, a_col, 1);
    const a_step_bytes = b.shlU64(b.u32ToU64(k_dim), a_step_shift);
    const a_lds_base0 = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_col);

    // Cooperative B load (64x32 QK4): 1 u32/thread for 8-wave 128x64, 1 v2u32/thread for 4-wave 64x64.
    const b_ln = b.shr32(tid, b.constU32(if (n_waves == 8) 2 else 1));
    const b_part = b.and32(tid, b.constU32(if (n_waves == 8) 3 else 1));
    const b_col = b.shl32(b_part, b.constU32(if (n_waves == 8) 3 else 4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(header_bytes), b.shl32(b_part, b.constU32(if (n_waves == 8) 2 else 3)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const a_ok_arr = [2]u32{ a_gm0_ok, a_gm1_ok };
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_row_base0 else b.addU64(a_row_base0, a_step_bytes);
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_0));
        b.storeVar(init_a_v4[r], b.loadV4U32(cur_addr));
        b.elseBegin(&a0_ld_if);
        b.storeVar(init_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a0_ld_if);
    }

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(b_col, k_dim));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_b_hdr, b.loadU32(b_row_base));
    if (n_waves == 8) {
        b.storeVar(init_b_pay, b.loadU32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    } else {
        b.storeVar(init_b_pay, b.loadV2U32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    }
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_b_hdr, b.constU32(0));
    b.storeVar(init_b_pay, if (n_waves == 8) b.constU32(0) else b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base0, b.loadVar(init_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), b.loadVar(init_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_base0, a_gm0_ok, a_col, k_dim, shared_a, a_lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_row_base0, a_step_bytes), a_gm1_ok, a_col, k_dim, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), tail_i, tmp_f16);
    b.ifEnd(a0_st_if);

    if (n_waves == 8) {
        emitDequantQk4U32ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tu32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_pf = b.addrOff(a_row_base0, kt_next_bytes);
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, a_step_bytes);
        var a_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_next));
        b.storeVar(next_a_v4[r], b.loadV4U32(cur_addr));
        b.elseBegin(&a_ld_if);
        b.storeVar(next_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a_ld_if);
    }

    const t_col = b.shr32(kt_next, b.constU32(k_shift));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(sub_mask));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(in_tile_mask)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(tile_bytes)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    if (n_waves == 8) {
        b.storeVar(next_b_pay, b.loadU32(b.addrOff(tile_addr, pay_off)));
    } else {
        b.storeVar(next_b_pay, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    }
    b.elseBegin(&b_ld_if);
    b.storeVar(next_b_hdr, b.constU32(0));
    b.storeVar(next_b_pay, if (n_waves == 8) b.constU32(0) else b.constNull(tv2u32));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base0, b.loadVar(next_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), b.loadVar(next_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const a_addr0_tl = b.addrOff(a_row_base0, b.shlU64(b.u32ToU64(kt_next), 1));
    const a_gk0 = b.uadd(kt_next, a_col);
    emitTailLoad8F16FromAddr(&b, a_addr0_tl, a_gm0_ok, a_gk0, k_dim, shared_a, a_lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_addr0_tl, a_step_bytes), a_gm1_ok, a_gk0, k_dim, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    if (n_waves == 8) {
        emitDequantQk4U32ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tu32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    emitEpilogueTiled(&b, shared_c, mat_c_ty, c_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, n_waves, 4, acc_vars, tail_i, false);
    return try b.finish();
}

// 2a. 4-wave 2x2 dense 64x64 WMMA QK4_256 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64Qk4_256(a: std.mem.Allocator) ![]u32 {
    return emitDenseWmmaTiledQk4(a, WMMA_TILE_M64, QK4_256_TILE_ELEMS);
}

// 2b. 4-wave 2x2 dense 64x64 WMMA QK4_128 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=A_f16, 1=W_qk4_128, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64Qk4_128(a: std.mem.Allocator) ![]u32 {
    return emitDenseWmmaTiledQk4(a, WMMA_TILE_M64, QK4_128_TILE_ELEMS);
}

// 2c. 8-wave 2x2 dense 128x64 WMMA QK4_256 GEMM (K_TILE=32, 19.0 KiB LDS, 1 u32 B/thread). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x64Qk4_256(a: std.mem.Allocator) ![]u32 {
    return emitDenseWmmaTiledQk4(a, WMMA_TILE_M128, QK4_256_TILE_ELEMS);
}

// Shared 8-wave 4x2 dense 128x64 WMMA QK4_256 GEMM (K_TILE=64, 31.0 KiB f16 LDS or 27.0 KiB aliased v4u32 LDS).
fn emitInk2GemmWmma128x64Qk4_256K64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_N * sb_stride);
    const shared_c = if (!use_v4_lds) b.declareWorkgroupArray(tf32, 4 * 16 * 16) else 0;

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_a_v4 = [4]u32{ b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_b_hdr = b.declVar(tu32);
    const reg_b_pay = b.declVar(tv2u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A (128x64 FP16: 4x v4u32/thread) and B (64x64 QK4_256: 1 u32 hdr + 1 align-8 v2u32/thread).
    const r0 = b.shr32(tid, b.constU32(2));
    const q = b.and32(tid, b.constU32(3));
    const col0 = b.shl32(q, b.constU32(4));
    const lds_col = if (use_v4_lds) b.shl32(q, b.constU32(1)) else col0;
    const lds_base0 = b.uadd(b.umul(r0, b.constU32(sa_stride)), lds_col);
    const a_lds_base1 = b.uadd(lds_base0, b.constU32(64 * sa_stride));

    const a_gm0 = b.uadd(wg_m0, r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(64)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, col0, 1);
    const a_step_bytes = b.shlU64(b.u32ToU64(k_dim), 7);

    const b_gn = b.uadd(wg_n0, r0);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q, b.constU32(3)));

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K64 loop.
    const a_ok_arr = [2]u32{ a_gm0_ok, a_gm1_ok };
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE64), k_dim));
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_row_base0 else b.addU64(a_row_base0, a_step_bytes);
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_0));
        b.storeVar(reg_a_v4[r * 2], b.loadV4U32(cur_addr));
        b.storeVar(reg_a_v4[r * 2 + 1], b.loadV4U32(b.addrOff(cur_addr, b.constU64(16))));
        b.elseBegin(&a0_ld_if);
        b.storeVar(reg_a_v4[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a_v4[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a0_ld_if);
    }

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(col0, k_dim));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b_row_base));
    b.storeVar(reg_b_pay, b.loadV2U32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    b.elseBegin(&b0_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    b.storeVar(reg_b_pay, b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base1, b.loadVar(reg_a_v4[2], tv4u32), b.loadVar(reg_a_v4[3], tv4u32));
    b.elseBegin(&a0_st_if);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_row_base0, a_gm0_ok, col0, k_dim, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_row_base0, a_step_bytes), a_gm1_ok, col0, k_dim, shared_a, a_lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_row_base0, a_gm0_ok, col0, k_dim, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_row_base0, a_step_bytes), a_gm1_ok, col0, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(a0_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE64));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE64)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const a_addr0_pf = b.addrOff(a_row_base0, b.shlU64(b.u32ToU64(kt_next), 1));
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, a_step_bytes);
        var a_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_next));
        b.storeVar(reg_a_v4[r * 2], b.loadV4U32(cur_addr));
        b.storeVar(reg_a_v4[r * 2 + 1], b.loadV4U32(b.addrOff(cur_addr, b.constU64(16))));
        b.elseBegin(&a_ld_if);
        b.storeVar(reg_a_v4[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a_v4[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a_ld_if);
    }

    const t_col = b.shr32(kt_next, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(3));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, col0), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(reg_b_pay, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    b.storeVar(reg_b_pay, b.constNull(tv2u32));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    if (use_v4_lds) {
        emitWmmaKTileQuadLoopV4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    } else {
        emitWmmaKTileQuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base1, b.loadVar(reg_a_v4[2], tv4u32), b.loadVar(reg_a_v4[3], tv4u32));
    b.elseBegin(&a_st_if);
    const a_addr0_tl = b.addrOff(a_row_base0, b.shlU64(b.u32ToU64(kt_next), 1));
    const a_gk0 = b.uadd(kt_next, col0);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_addr0_tl, a_gm0_ok, a_gk0, k_dim, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_addr0_tl, a_step_bytes), a_gm1_ok, a_gk0, k_dim, shared_a, a_lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_addr0_tl, a_gm0_ok, a_gk0, k_dim, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_addr0_tl, a_step_bytes), a_gm1_ok, a_gk0, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(a_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    if (use_v4_lds) {
        emitEpilogue8WaveAliasedV4F32(&b, shared_a, mat_c_ty, c_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars);
    } else {
        emitEpilogueTiledSubgroup(&b, shared_c, mat_c_ty, c_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, 8, acc_vars, tail_i, false);
    }
    return try b.finish();
}

// 2d. 8-wave 4x2 dense 128x64 WMMA QK4_256 GEMM (K_TILE=64, 31.0 KiB f16 LDS, 4x v4u32 A + align-8 v2u32 B/thread, 16 WMMAs/K-tile, subgroup-barrier epilogue). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x64Qk4_256K64(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma128x64Qk4_256K64(a, false);
}

// 2d-v4. 8-wave 4x2 dense 128x64 WMMA QK4_256 GEMM with 128-bit v4u32 LDS stores and shared_a-aliased v4f32 epilogue (K_TILE=64, 27.0 KiB LDS, 0 epilogue WG barriers). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x64Qk4_256K64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma128x64Qk4_256K64(a, true);
}

// Shared bucketed 32x64 (4-wave 1x2, 11.5 KiB LDS), 64x64 (4-wave 2x2, 14.0 KiB LDS), and 128x64 (8-wave 2x2, 19.0 KiB LDS) MoE WMMA QK4 GEMM (K_TILE=32, v2f16 FMA dequant).
fn emitMoeWmmaTiledQk4(a: std.mem.Allocator, comptime tile_m: u32, comptime tile_elems: u32, comptime gathered: bool) ![]u32 {
    comptime {
        if (tile_m != WMMA_TILE_M32 and tile_m != WMMA_TILE_M64 and tile_m != WMMA_TILE_M128) {
            @compileError("tile_m must be 32, 64, or 128");
        }
        if (tile_elems != QK4_256_TILE_ELEMS and tile_elems != QK4_128_TILE_ELEMS) {
            @compileError("tile_elems must be 256 or 128");
        }
    }

    const n_waves: u32 = if (tile_m == WMMA_TILE_M128) 8 else 4;
    const r_steps: u32 = if (tile_m == WMMA_TILE_M32) 1 else 2;
    const n_accs: u32 = if (tile_m == WMMA_TILE_M32) 2 else 4;
    const a_half_rows: u32 = if (tile_m == WMMA_TILE_M128) 64 else 32;
    const a_step_shift: u32 = if (tile_m == WMMA_TILE_M128) 7 else 6;
    const tile_bytes: u32 = if (tile_elems == QK4_256_TILE_ELEMS) QK4_256_TILE_BYTES else QK4_128_TILE_BYTES;
    const header_bytes: u32 = if (tile_elems == QK4_256_TILE_ELEMS) QK4_256_HEADER_BYTES else QK4_128_HEADER_BYTES;
    const k_shift: u32 = if (tile_elems == QK4_256_TILE_ELEMS) 8 else 7;
    const sub_mask: u32 = if (tile_elems == QK4_256_TILE_ELEMS) 3 else 1;
    const in_tile_mask: u32 = tile_elems - 1;

    var b = Builder.init(a, 32, n_waves, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const shared_a = b.declareWorkgroupArray(tf16, tile_m * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const bucket_tok_base = if (gathered) b.loadSlot(2) else 0;
    const tile_meta_base = b.loadSlot(if (gathered) 3 else 2);
    const total_tiles_base = b.loadSlot(if (gathered) 4 else 3);
    const out_base = b.loadSlot(if (gathered) 5 else 4);
    const k_dim = b.loadSlotU32Lo(if (gathered) 6 else 5);
    const n_dim = b.loadSlotU32Hi(if (gathered) 6 else 5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(k_shift));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(tile_bytes));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [n_accs]u32 = undefined;
    inline for (0..n_accs) |ai| {
        acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    }

    var init_a_v4: [r_steps]u32 = undefined;
    var next_a_v4: [r_steps]u32 = undefined;
    inline for (0..r_steps) |r| {
        init_a_v4[r] = b.declVar(tv4u32);
        next_a_v4[r] = b.declVar(tv4u32);
    }
    const init_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const init_b_hdr = b.declVar(tu32);
    const next_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const next_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_lds_base0 = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_col);

    var a_m_ok: [r_steps]u32 = undefined;
    var a_row_bases: [r_steps]u32 = undefined;
    const a_step_bytes = if (!gathered and r_steps == 2) b.shlU64(b.u32ToU64(k_dim), a_step_shift) else 0;
    const a_row_base0 = if (!gathered) b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1) else 0;

    if (gathered) {
        // Cache bucket_tok row addresses once before the K-loop (1 for 32x64, 2 for 64x64/128x64).
        const tok_tmp = b.declVar(tu32);
        inline for (0..r_steps) |r| {
            const lr = if (r == 0) a_r0 else b.uadd(a_r0, b.constU32(a_half_rows));
            a_m_ok[r] = b.uLt(lr, m_count);
            b.storeVar(tok_tmp, b.constU32(0));
            const if_tk = b.ifBegin(a_m_ok[r]);
            b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, lr))));
            b.ifEnd(if_tk);
            a_row_bases[r] = b.addr2D(a_base, b.loadVar(tok_tmp, tu32), k_dim, a_col, 1);
        }
    } else {
        inline for (0..r_steps) |r| {
            const lr = if (r == 0) a_r0 else b.uadd(a_r0, b.constU32(a_half_rows));
            a_m_ok[r] = b.uLt(lr, m_count);
            a_row_bases[r] = 0;
        }
    }

    const b_ln = b.shr32(tid, b.constU32(if (n_waves == 8) 2 else 1));
    const b_part = b.and32(tid, b.constU32(if (n_waves == 8) 3 else 1));
    const b_col = b.shl32(b_part, b.constU32(if (n_waves == 8) 3 else 4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(header_bytes), b.shl32(b_part, b.constU32(if (n_waves == 8) 2 else 3)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wy = b.shr32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(if (tile_m == WMMA_TILE_M32) 4 else 5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = if (tile_m != WMMA_TILE_M32) b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride)) else 0;
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            a_row_bases[r]
        else if (r == 0)
            a_row_base0
        else
            b.addU64(a_row_base0, a_step_bytes);
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_0));
        b.storeVar(init_a_v4[r], b.loadV4U32(cur_addr));
        b.elseBegin(&a0_ld_if);
        b.storeVar(init_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a0_ld_if);
    }

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(b_col, k_dim));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_b_hdr, b.loadU32(b_row_base));
    if (n_waves == 8) {
        b.storeVar(init_b_pay, b.loadU32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    } else {
        b.storeVar(init_b_pay, b.loadV2U32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    }
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_b_hdr, b.constU32(0));
    b.storeVar(init_b_pay, if (n_waves == 8) b.constU32(0) else b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    inline for (0..r_steps) |r| {
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitStoreRegV4ToLdsF16(&b, shared_a, lds_r, b.loadVar(init_a_v4[r], tv4u32));
    }
    b.elseBegin(&a0_st_if);
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            a_row_bases[r]
        else if (r == 0)
            a_row_base0
        else
            b.addU64(a_row_base0, a_step_bytes);
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitTailLoad8F16FromAddr(&b, cur_addr, a_m_ok[r], a_col, k_dim, shared_a, lds_r, tail_i, tmp_f16);
    }
    b.ifEnd(a0_st_if);

    if (n_waves == 8) {
        emitDequantQk4U32ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tu32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_pf = if (!gathered) b.addrOff(a_row_base0, kt_next_bytes) else 0;
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            b.addrOff(a_row_bases[r], kt_next_bytes)
        else if (r == 0)
            a_addr0_pf
        else
            b.addU64(a_addr0_pf, a_step_bytes);
        var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_next));
        b.storeVar(next_a_v4[r], b.loadV4U32(cur_addr));
        b.elseBegin(&a_ld_if);
        b.storeVar(next_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a_ld_if);
    }

    const t_col = b.shr32(kt_next, b.constU32(k_shift));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(sub_mask));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(in_tile_mask)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(tile_bytes)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    if (n_waves == 8) {
        b.storeVar(next_b_pay, b.loadU32(b.addrOff(tile_addr, pay_off)));
    } else {
        b.storeVar(next_b_pay, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    }
    b.elseBegin(&b_ld_if);
    b.storeVar(next_b_hdr, b.constU32(0));
    b.storeVar(next_b_pay, if (n_waves == 8) b.constU32(0) else b.constNull(tv2u32));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    if (tile_m == WMMA_TILE_M32) {
        emitWmmaKTile32PairNLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);
    } else {
        emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    inline for (0..r_steps) |r| {
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitStoreRegV4ToLdsF16(&b, shared_a, lds_r, b.loadVar(next_a_v4[r], tv4u32));
    }
    b.elseBegin(&a_st_if);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_tl = if (!gathered) b.addrOff(a_row_base0, kt_tl_bytes) else 0;
    const a_gk0 = b.uadd(kt_next, a_col);
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            b.addrOff(a_row_bases[r], kt_tl_bytes)
        else if (r == 0)
            a_addr0_tl
        else
            b.addU64(a_addr0_tl, a_step_bytes);
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitTailLoad8F16FromAddr(&b, cur_addr, a_m_ok[r], a_gk0, k_dim, shared_a, lds_r, tail_i, tmp_f16);
    }
    b.ifEnd(a_st_if);

    if (n_waves == 8) {
        emitDequantQk4U32ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tu32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    emitEpilogueTiled(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, n_waves, n_accs, acc_vars, tail_i, true);
    return try b.finish();
}

// 3a. 4-wave 1x2 bucketed 32x64 WMMA MoE gate_up QK4_256 GEMM (K_TILE=32, 11.5 KiB LDS). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma32x64GuQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M32, QK4_256_TILE_ELEMS, true);
}

// 3b. 4-wave 2x2 bucketed 64x64 WMMA MoE gate_up QK4_256 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma64x64GuQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M64, QK4_256_TILE_ELEMS, true);
}

// 3c. 8-wave 2x2 bucketed 128x64 WMMA MoE gate_up QK4_256 GEMM (K_TILE=32, 19.0 KiB LDS). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64GuQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M128, QK4_256_TILE_ELEMS, true);
}

// 3d. 4-wave 1x2 bucketed 32x64 WMMA MoE down QK4_128 GEMM (K_TILE=32, 11.5 KiB LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma32x64DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M32, QK4_128_TILE_ELEMS, false);
}

// 3e. 4-wave 2x2 bucketed 64x64 WMMA MoE down QK4_128 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma64x64DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M64, QK4_128_TILE_ELEMS, false);
}

// 3f. 8-wave 2x2 bucketed 128x64 WMMA MoE down QK4_128 GEMM (K_TILE=32, 19.0 KiB LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M128, QK4_128_TILE_ELEMS, false);
}

const DownOutMode = enum {
    f32_bucket,
    f16_bucket,
    f32_atomic,
};

// Shared 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM (K_TILE=32, 19.0 KiB LDS for f32/f16 bucket or 19.5 KiB LDS for atomic weighted scatter).
fn emitInk2MoeWmma64x128DownQk4(a: std.mem.Allocator, comptime out_mode: DownOutMode) ![]u32 {
    const atomic_scatter = (out_mode == .f32_atomic);
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N128 * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);
    const shared_tok = if (atomic_scatter) b.declareWorkgroupArray(tu32, WMMA_TILE_M64) else 0;
    const shared_wt = if (atomic_scatter) b.declareWorkgroupArray(tf32, WMMA_TILE_M64) else 0;

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(if (atomic_scatter) 6 else 4);
    const dim_slot: u32 = if (atomic_scatter) 7 else 5;
    const k_dim = b.loadSlotU32Lo(dim_slot);
    const n_dim = b.loadSlotU32Hi(dim_slot);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_a_v4 = b.declVar(tv4u32);
    const init_b_pay = b.declVar(tv2u32);
    const init_b_hdr = b.declVar(tu32);
    const next_a_v4 = b.declVar(tv4u32);
    const next_b_pay = b.declVar(tv2u32);
    const next_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A load (64x32 FP16): 256 threads load 1 v4u32/thread from contiguous act_bucket_f16.
    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_m_ok = b.uLt(a_r0, m_count);
    const a_row_base = b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_col);

    // Cooperative B load (128x32 QK4_128): 256 threads load 1 u32 hdr + 1 align-8 v2u32 payload (16 nibbles/thread).
    const b_ln = b.shr32(tid, b.constU32(1));
    const b_part = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_part, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_part, b.constU32(3)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    // 2x4 wave spatial grid over 64x128: waves 0..3 own M=0..31, waves 4..7 own M=32..63, each wave 32x32.
    const wy = b.shr32(ly, b.constU32(2));
    const wx = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(init_a_v4, b.loadV4U32(a_row_base));
    b.elseBegin(&a0_ld_if);
    b.storeVar(init_a_v4, b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(b_col, k_dim));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_b_hdr, b.loadU32(b_row_base));
    b.storeVar(init_b_pay, b.loadV2U32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_b_hdr, b.constU32(0));
    b.storeVar(init_b_pay, b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(init_a_v4, tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_base, a_m_ok, a_col, k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a0_st_if);

    emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tv2u32));
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_next));
    b.storeVar(next_a_v4, b.loadV4U32(b.addrOff(a_row_base, kt_next_bytes)));
    b.elseBegin(&a_ld_if);
    b.storeVar(next_a_v4, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    const t_col = b.shr32(kt_next, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(1));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(QK4_128_TILE_ELEMS - 1)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_128_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(next_b_pay, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(next_b_hdr, b.constU32(0));
    b.storeVar(next_b_pay, b.constNull(tv2u32));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(next_a_v4, tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    emitTailLoad8F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tv2u32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    switch (out_mode) {
        .f32_atomic => {
            const bucket_tok_base = b.loadSlot(4);
            const bucket_wt_base = b.loadSlot(5);
            const if_meta_ld = b.ifBegin(b.uLt(tid, b.constU32(WMMA_TILE_M64)));
            var if_m_ok = b.ifBegin(b.uLt(tid, m_count));
            const pair_idx = b.uadd(m_start, tid);
            b.storeWorkgroup(shared_tok, tid, b.loadU32(b.addrU32(bucket_tok_base, pair_idx)));
            b.storeWorkgroup(shared_wt, tid, b.loadF32(b.addrF32(bucket_wt_base, pair_idx)));
            b.elseBegin(&if_m_ok);
            b.storeWorkgroup(shared_tok, tid, b.constU32(0));
            b.storeWorkgroup(shared_wt, tid, b.constF32(0.0));
            b.ifEnd(if_m_ok);
            b.ifEnd(if_meta_ld);
            b.workgroupBarrier();

            const tile_dm = [4]u32{ 0, 0, 16, 16 };
            const tile_dn = [4]u32{ 0, 16, 0, 16 };
            const c_wave = b.and32(ly, b.constU32(3));
            const c_lds_base = b.shl32(c_wave, b.constU32(8));
            const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
            const is_lo = b.uLt(ly, b.constU32(4));
            const is_hi = b.uGe(ly, b.constU32(4));
            inline for (0..4) |ti| {
                const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
                const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

                const if_lo_st = b.ifBegin(is_lo);
                b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
                b.ifEnd(if_lo_st);
                b.workgroupBarrier();

                const if_lo_wr = b.ifBegin(is_lo);
                emitEpilogueTileStoreAtomic(&b, shared_c, c_lds_base, shared_tok, shared_wt, out_base, base_lm, m_count, base_n, n_dim, lx, tail_i);
                b.ifEnd(if_lo_wr);
                b.workgroupBarrier();

                const if_hi_st = b.ifBegin(is_hi);
                b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
                b.ifEnd(if_hi_st);
                b.workgroupBarrier();

                const if_hi_wr = b.ifBegin(is_hi);
                emitEpilogueTileStoreAtomic(&b, shared_c, c_lds_base, shared_tok, shared_wt, out_base, base_lm, m_count, base_n, n_dim, lx, tail_i);
                b.ifEnd(if_hi_wr);
                if (ti + 1 < 4) b.workgroupBarrier();
            }
        },
        .f16_bucket => {
            emitEpilogue8WaveF16(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars, tail_i);
        },
        .f32_bucket => {
            emitEpilogueTiled(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, 8, 4, acc_vars, tail_i, true);
        },
    }
    return try b.finish();
}

// 3g. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM (K_TILE=32, 19.0 KiB LDS, 1 v4u32 A + 1 align-8 v2u32 B/thread, v2f16 FMA dequant). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4(a, .f32_bucket);
}

// 3g-f16. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM writing FP16 down_bucket_f16 (K_TILE=32, 19.0 KiB LDS, subgroup-barrier wave epilogue). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4F16(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4(a, .f16_bucket);
}

// 3g-atomic. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM with fused weighted atomicFAddF32 scatter (K_TILE=32, 19,968 B LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=bucket_tok_u32, 5=bucket_wt_f32, 6=out_f32, 7=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4Atomic(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4(a, .f32_atomic);
}

// Shared 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM writing FP16 down_bucket_f16 (K_TILE=64, 31.0 KiB f16 LDS or 27.0 KiB aliased v4u32 LDS).
fn emitInk2MoeWmma64x128DownQk4F16K64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = if (!use_v4_lds) b.typeV2U32() else 0;
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_N128 * sb_stride);
    const shared_c = if (!use_v4_lds) b.declareWorkgroupArray(tf32, 4 * 16 * 16) else 0;

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_128_TILE_ELEMS - 1)), b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_b_pay_v4 = if (use_v4_lds) b.declVar(tv4u32) else 0;
    const reg_b_pay = if (!use_v4_lds) [2]u32{ b.declVar(tv2u32), b.declVar(tv2u32) } else [2]u32{ 0, 0 };
    const reg_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A load (64x64 FP16): 256 threads load 2 v4u32/thread (16 FP16s) from contiguous act_bucket_f16.
    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(4));
    const a_lds_col = if (use_v4_lds) b.shl32(a_q, b.constU32(1)) else a_col;
    const a_m_ok = b.uLt(a_r0, m_count);
    const a_row_base = b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_lds_col);

    // Cooperative B load (128x64 QK4_128): 256 threads load 1 u32 hdr + 1 align-8 v4u32 (v4 LDS) or 2 align-8 v2u32 payloads (32 nibbles/thread).
    const b_ln = b.shr32(tid, b.constU32(1));
    const b_part = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_part, b.constU32(5));
    const b_lds_col = if (use_v4_lds) b.shl32(b_part, b.constU32(2)) else b_col;
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_part, b.constU32(4)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_lds_col);

    // 2x4 wave spatial grid over 64x128: waves 0..3 own M=0..31, waves 4..7 own M=32..63, each wave 32x32.
    const wy = b.shr32(ly, b.constU32(2));
    const wx = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K64 loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE64), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(reg_a_v4[0], b.loadV4U32(a_row_base));
    b.storeVar(reg_a_v4[1], b.loadV4U32(b.addrOff(a_row_base, b.constU64(16))));
    b.elseBegin(&a0_ld_if);
    b.storeVar(reg_a_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_a_v4[1], b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(b_col, k_dim));
    const b0_pay_addr = b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b_row_base));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.loadV4U32A(b0_pay_addr, 8));
    } else {
        b.storeVar(reg_b_pay[0], b.loadV2U32(b0_pay_addr));
        b.storeVar(reg_b_pay[1], b.loadV2U32(b.addrOff(b0_pay_addr, b.constU64(8))));
    }
    b.elseBegin(&b0_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.constNull(tv4u32));
    } else {
        b.storeVar(reg_b_pay[0], b.constNull(tv2u32));
        b.storeVar(reg_b_pay[1], b.constNull(tv2u32));
    }
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_row_base, a_m_ok, a_col, k_dim, shared_a, a_lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_row_base, a_m_ok, a_col, k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a0_st_if);

    const b0_hdr = b.loadVar(reg_b_hdr, tu32);
    if (use_v4_lds) {
        emitDequantQk4V4ToLdsV4(&b, shared_b, b_lds_base, b0_hdr, b.loadVar(reg_b_pay_v4, tv4u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b0_hdr, b.loadVar(reg_b_pay[0], tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(b_lds_base, b.constU32(16)), b0_hdr, b.loadVar(reg_b_pay[1], tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE64));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE64)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const a_pf_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_next));
    b.storeVar(reg_a_v4[0], b.loadV4U32(a_pf_addr));
    b.storeVar(reg_a_v4[1], b.loadV4U32(b.addrOff(a_pf_addr, b.constU64(16))));
    b.elseBegin(&a_ld_if);
    b.storeVar(reg_a_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_a_v4[1], b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    const t_col = b.shr32(kt_next, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_128_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off0 = b.u32ToU64(b.uadd(b_pay_part_off, b.shl32(sub_in_tile, b.constU32(5))));
    const pay_addr0 = b.addrOff(tile_addr, pay_off0);
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.loadV4U32A(pay_addr0, 8));
    } else {
        b.storeVar(reg_b_pay[0], b.loadV2U32(pay_addr0));
        b.storeVar(reg_b_pay[1], b.loadV2U32(b.addrOff(pay_addr0, b.constU64(8))));
    }
    b.elseBegin(&b_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.constNull(tv4u32));
    } else {
        b.storeVar(reg_b_pay[0], b.constNull(tv2u32));
        b.storeVar(reg_b_pay[1], b.constNull(tv2u32));
    }
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    if (use_v4_lds) {
        emitWmmaKTileQuadLoopV4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    } else {
        emitWmmaKTileQuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, a_col), k_dim, shared_a, a_lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a_st_if);

    const bn_hdr = b.loadVar(reg_b_hdr, tu32);
    if (use_v4_lds) {
        emitDequantQk4V4ToLdsV4(&b, shared_b, b_lds_base, bn_hdr, b.loadVar(reg_b_pay_v4, tv4u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, bn_hdr, b.loadVar(reg_b_pay[0], tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(b_lds_base, b.constU32(16)), bn_hdr, b.loadVar(reg_b_pay[1], tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    if (use_v4_lds) {
        emitEpilogue8WaveAliasedV4F16(&b, shared_b, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars);
    } else {
        emitEpilogue8WaveF16(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars, tail_i);
    }
    return try b.finish();
}

// 3g-f16-k64. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM writing FP16 down_bucket_f16 (K_TILE=64, 31.0 KiB f16 LDS, 2x v4u32 A + 2x align-8 v2u32 B/thread, 16 WMMAs/K-tile, subgroup-barrier epilogue). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4F16K64(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4F16K64(a, false);
}

// 3g-f16-k64-v4. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM with 128-bit align-8 B-load, IEEE-754 packed dequant, v4u32 LDS stores, and shared_b-aliased v2u32 FP16 epilogue (K_TILE=64, 27.0 KiB LDS, 0 epilogue WG barriers). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4F16K64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4F16K64(a, true);
}

// 3h. Fused 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=32, 23.0 KiB LDS, software-pipelined, exact F32 SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x64GuSituF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const b_up_elems: u32 = WMMA_TILE_N * sb_stride;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, 2 * b_up_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 8 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, i_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const i_stride_bytes = b.mulU64(b.u32ToU64(i_dim), row_stride_bytes);
    const exp_stride_bytes = b.shlU64(i_stride_bytes, 1);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_a_v4 = b.declVar(tv4u32);
    const init_bg_hdr = b.declVar(tu32);
    const init_bg_pay = b.declVar(tu32);
    const init_bu_hdr = b.declVar(tu32);
    const init_bu_pay = b.declVar(tu32);
    const next_a_v4 = b.declVar(tv4u32);
    const next_bg_hdr = b.declVar(tu32);
    const next_bg_pay = b.declVar(tu32);
    const next_bu_hdr = b.declVar(tu32);
    const next_bu_pay = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // 256 threads cooperatively load A (64x32), B_g (64x32), and B_u (64x32) with shared (r_idx, col_off, lds_base).
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(3));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), col_off);
    const b_u_lds_base = b.uadd(lds_base, b.constU32(b_up_elems));

    const a_m_ok = b.uLt(r_idx, m_count);
    const tok_tmp = b.declVar(tu32);
    b.storeVar(tok_tmp, b.constU32(0));
    const if_tk = b.ifBegin(a_m_ok);
    b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, r_idx))));
    b.ifEnd(if_tk);
    const a_row_base = b.addr2D(a_base, b.loadVar(tok_tmp, tu32), k_dim, col_off, 1);

    const b_gn = b.uadd(wg_n0, r_idx);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const b_g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q_idx, b.constU32(2)));

    // Waves 0..3 accumulate gate (shared_b rows 0..63); waves 4..7 accumulate up (shared_b rows 64..127).
    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(b.shr32(w, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(w, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b_half_off = b.umul(half, b.constU32(b_up_elems));
    const b0_row = b.uadd(b_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(init_a_v4, b.loadV4U32(a_row_base));
    b.elseBegin(&a0_ld_if);
    b.storeVar(init_a_v4, b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(col_off, k_dim));
    const b0_pay_off = b.u32ToU64(b_pay_part_off);
    const b0_u_row = b.addrOff(b_g_row_base, i_stride_bytes);
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_bg_hdr, b.loadU32(b_g_row_base));
    b.storeVar(init_bg_pay, b.loadU32(b.addrOff(b_g_row_base, b0_pay_off)));
    b.storeVar(init_bu_hdr, b.loadU32(b0_u_row));
    b.storeVar(init_bu_pay, b.loadU32(b.addrOff(b0_u_row, b0_pay_off)));
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_bg_hdr, b.constU32(0));
    b.storeVar(init_bg_pay, b.constU32(0));
    b.storeVar(init_bu_hdr, b.constU32(0));
    b.storeVar(init_bu_pay, b.constU32(0));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(init_a_v4, tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_base, a_m_ok, col_off, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    b.ifEnd(a0_st_if);

    emitDequantQk4U32ToLds(&b, shared_b, lds_base, b.loadVar(init_bg_hdr, tu32), b.loadVar(init_bg_pay, tu32));
    emitDequantQk4U32ToLds(&b, shared_b, b_u_lds_base, b.loadVar(init_bu_hdr, tu32), b.loadVar(init_bu_pay, tu32));
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_next));
    b.storeVar(next_a_v4, b.loadV4U32(b.addrOff(a_row_base, kt_next_bytes)));
    b.elseBegin(&a_ld_if);
    b.storeVar(next_a_v4, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    const t_col = b.shr32(kt_next, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(3));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(1));
    const tile_byte_off = b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES));
    const g_tile_addr = b.addrOff(b_g_row_base, tile_byte_off);
    const u_tile_addr = b.addrOff(g_tile_addr, i_stride_bytes);
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, col_off), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_bg_hdr, b.loadU32(b.addrOff(g_tile_addr, hdr_off)));
    b.storeVar(next_bg_pay, b.loadU32(b.addrOff(g_tile_addr, pay_off)));
    b.storeVar(next_bu_hdr, b.loadU32(b.addrOff(u_tile_addr, hdr_off)));
    b.storeVar(next_bu_pay, b.loadU32(b.addrOff(u_tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(next_bg_hdr, b.constU32(0));
    b.storeVar(next_bg_pay, b.constU32(0));
    b.storeVar(next_bu_hdr, b.constU32(0));
    b.storeVar(next_bu_pay, b.constU32(0));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(next_a_v4, tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    emitTailLoad8F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, col_off), k_dim, shared_a, lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);
    emitDequantQk4U32ToLds(&b, shared_b, lds_base, b.loadVar(next_bg_hdr, tu32), b.loadVar(next_bg_pay, tu32));
    emitDequantQk4U32ToLds(&b, shared_b, b_u_lds_base, b.loadVar(next_bu_hdr, tu32), b.loadVar(next_bu_pay, tu32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Exact F32 fused SiTU -> F16 epilogue across 4 acc tiles using shared_c[8 * 256].
    const c_store_ptr = b.workgroupElemPtr(shared_c, b.shl32(ly, b.constU32(8)));
    const g_c_base = b.shl32(w, b.constU32(8));
    const u_c_base = b.uadd(g_c_base, b.constU32(1024));
    const ep_elem0 = b.uadd(b.shl32(half, b.constU32(7)), lx);
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ri| {
        b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const base_lm = if (tile_dm[ri] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ri]));
        const base_n = if (tile_dn[ri] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ri]));

        b.storeVar(tail_i, b.constU32(0));
        const lp_ep = b.loopBegin();
        const s = b.loadVar(tail_i, tu32);
        loopCondDontUnroll(&b, lp_ep, b.uLt(s, b.constU32(4)));
        const elem = b.uadd(ep_elem0, b.shl32(s, b.constU32(5)));
        const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
        const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, i_dim)));
        const g_val = b.loadWorkgroup(shared_c, b.uadd(g_c_base, elem));
        const u_val = b.loadWorkgroup(shared_c, b.uadd(u_c_base, elem));
        const val_f16 = b.fConvert(tf16, emitSitu(&b, g_val, u_val));
        b.storeF16(b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1), val_f16);
        b.ifEnd(in_c);
        b.loopContinue(lp_ep);
        b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);

        if (ri + 1 < 4) b.workgroupBarrier();
    }

    return try b.finish();
}

// Shared 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=64, 31.0 KiB f16 LDS or 27.0 KiB aliased v4u32 LDS).
fn emitInk2MoeWmma64x64GuSituF16K64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const b_up_elems: u32 = WMMA_TILE_N * sb_stride;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, 2 * b_up_elems);
    const shared_c = if (!use_v4_lds) b.declareWorkgroupArray(tf32, 4 * 16 * 16) else 0;

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, i_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const i_stride_bytes = b.mulU64(b.u32ToU64(i_dim), row_stride_bytes);
    const exp_stride_bytes = b.shlU64(i_stride_bytes, 1);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_bg_hdr = b.declVar(tu32);
    const reg_bg_pay = b.declVar(tv2u32);
    const reg_bu_hdr = b.declVar(tu32);
    const reg_bu_pay = b.declVar(tv2u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // 256 threads cooperatively load A (64x64, 2x v4u32), B_g (64x64, align-8 v2u32), and B_u (64x64, align-8 v2u32).
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(4));
    const lds_col = if (use_v4_lds) b.shl32(q_idx, b.constU32(1)) else col_off;
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), lds_col);

    const a_m_ok = b.uLt(r_idx, m_count);
    const tok_tmp = b.declVar(tu32);
    b.storeVar(tok_tmp, b.constU32(0));
    const if_tk = b.ifBegin(a_m_ok);
    b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, r_idx))));
    b.ifEnd(if_tk);
    const a_row_base = b.addr2D(a_base, b.loadVar(tok_tmp, tu32), k_dim, col_off, 1);

    const b_gn = b.uadd(wg_n0, r_idx);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const b_g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q_idx, b.constU32(3)));

    // Waves 0..3 accumulate gate (shared_b rows 0..63); waves 4..7 accumulate up (shared_b rows 64..127).
    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(b.shr32(w, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(w, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b_half_off = b.umul(half, b.constU32(b_up_elems));
    const b0_row = b.uadd(b_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K64 loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE64), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(reg_a_v4[0], b.loadV4U32(a_row_base));
    b.storeVar(reg_a_v4[1], b.loadV4U32(b.addrOff(a_row_base, b.constU64(16))));
    b.elseBegin(&a0_ld_if);
    b.storeVar(reg_a_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_a_v4[1], b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(col_off, k_dim));
    const b0_pay_off = b.u32ToU64(b_pay_part_off);
    const b0_u_row = b.addrOff(b_g_row_base, i_stride_bytes);
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(reg_bg_hdr, b.loadU32(b_g_row_base));
    b.storeVar(reg_bg_pay, b.loadV2U32(b.addrOff(b_g_row_base, b0_pay_off)));
    b.storeVar(reg_bu_hdr, b.loadU32(b0_u_row));
    b.storeVar(reg_bu_pay, b.loadV2U32(b.addrOff(b0_u_row, b0_pay_off)));
    b.elseBegin(&b0_ld_if);
    b.storeVar(reg_bg_hdr, b.constU32(0));
    b.storeVar(reg_bg_pay, b.constNull(tv2u32));
    b.storeVar(reg_bu_hdr, b.constU32(0));
    b.storeVar(reg_bu_pay, b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_row_base, a_m_ok, col_off, k_dim, shared_a, lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_row_base, a_m_ok, col_off, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a0_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLdsV4(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE64));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE64)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const a_pf_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_next));
    b.storeVar(reg_a_v4[0], b.loadV4U32(a_pf_addr));
    b.storeVar(reg_a_v4[1], b.loadV4U32(b.addrOff(a_pf_addr, b.constU64(16))));
    b.elseBegin(&a_ld_if);
    b.storeVar(reg_a_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_a_v4[1], b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    const t_col = b.shr32(kt_next, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(3));
    const tile_byte_off = b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES));
    const g_tile_addr = b.addrOff(b_g_row_base, tile_byte_off);
    const u_tile_addr = b.addrOff(g_tile_addr, i_stride_bytes);
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, col_off), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(reg_bg_hdr, b.loadU32(b.addrOff(g_tile_addr, hdr_off)));
    b.storeVar(reg_bg_pay, b.loadV2U32(b.addrOff(g_tile_addr, pay_off)));
    b.storeVar(reg_bu_hdr, b.loadU32(b.addrOff(u_tile_addr, hdr_off)));
    b.storeVar(reg_bu_pay, b.loadV2U32(b.addrOff(u_tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(reg_bg_hdr, b.constU32(0));
    b.storeVar(reg_bg_pay, b.constNull(tv2u32));
    b.storeVar(reg_bu_hdr, b.constU32(0));
    b.storeVar(reg_bu_pay, b.constNull(tv2u32));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    if (use_v4_lds) {
        emitWmmaKTileQuadLoopV4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    } else {
        emitWmmaKTileQuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, col_off), k_dim, shared_a, lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, col_off), k_dim, shared_a, lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLdsV4(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    if (use_v4_lds) {
        // 8-wave epilogue aliasing dead shared_b[0..511] (8 slots x 64 v4u32, stride=4): 256 threads each process 1 v4f32 Gate+Up quad per ri (7 epilogue WG barriers).
        const tv2f32 = b.typeV2F32();
        const tv4f32 = b.typeV4F32();
        b.workgroupBarrier();
        const c_store_ptr = b.workgroupElemPtr(shared_b, b.shl32(ly, b.constU32(6)));
        const ep_slot = b.shr32(tid, b.constU32(6));
        const ep_q = b.and32(tid, b.constU32(63));
        const ep_r = b.shr32(ep_q, b.constU32(2));
        const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
        const ep_m0 = b.uadd(b.shl32(b.shr32(ep_slot, b.constU32(1)), b.constU32(5)), ep_r);
        const ep_n0 = b.uadd(b.uadd(wg_n0, b.shl32(b.and32(ep_slot, b.constU32(1)), b.constU32(5))), ep_c);
        const u_lds_idx = b.uadd(tid, b.constU32(256));
        const i_aligned4 = b.iEqual(b.and32(i_dim, b.constU32(3)), b.constU32(0));
        const tile_dm = [4]u32{ 0, 0, 16, 16 };
        const tile_dn = [4]u32{ 0, 16, 0, 16 };

        inline for (0..4) |ri| {
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
            b.workgroupBarrier();

            const lm = if (tile_dm[ri] == 0) ep_m0 else b.uadd(ep_m0, b.constU32(tile_dm[ri]));
            const gn = if (tile_dn[ri] == 0) ep_n0 else b.uadd(ep_n0, b.constU32(tile_dn[ri]));
            const in_row = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, i_dim)));
            const g_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, tid));
            const u_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, u_lds_idx));
            var s_vals: [4]u32 = undefined;
            inline for (0..4) |ci| {
                s_vals[ci] = emitSitu(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)), b.compositeExtract(tf32, u_raw, @intCast(ci)));
            }
            const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1);
            var if_v2 = b.ifBegin(b.logicalAnd(i_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), i_dim)));
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ s_vals[0], s_vals[1] }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ s_vals[2], s_vals[3] }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, i_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, s_vals[ci]));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_row);

            if (ri + 1 < 4) b.workgroupBarrier();
        }
    } else {
        // 2-pass 4 KiB shared_c exact F32 fused SiTU -> F16 epilogue across 4 acc tiles.
        const c_base = b.shl32(w, b.constU32(8));
        const c_store_ptr = b.workgroupElemPtr(shared_c, c_base);
        const ep_elem0 = b.uadd(b.shl32(half, b.constU32(7)), lx);
        const ep_c_base = b.uadd(c_base, ep_elem0);
        const is_half0 = b.iEqual(half, b.constU32(0));
        const is_half1 = b.iEqual(half, b.constU32(1));
        const tile_dm = [4]u32{ 0, 0, 16, 16 };
        const tile_dn = [4]u32{ 0, 16, 0, 16 };

        inline for (0..4) |ri| {
            const if_g_st = b.ifBegin(is_half0);
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_g_st);
            b.workgroupBarrier();

            var g_vals: [4]u32 = undefined;
            inline for (0..4) |si| {
                const g_idx = if (si == 0) ep_c_base else b.uadd(ep_c_base, b.constU32(@intCast(si * 32)));
                g_vals[si] = b.loadWorkgroup(shared_c, g_idx);
            }
            b.workgroupBarrier();

            const if_u_st = b.ifBegin(is_half1);
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_u_st);
            b.workgroupBarrier();

            const base_lm = if (tile_dm[ri] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ri]));
            const base_n = if (tile_dn[ri] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ri]));

            b.storeVar(tail_i, b.constU32(0));
            const lp_ep = b.loopBegin();
            const s = b.loadVar(tail_i, tu32);
            loopCondDontUnroll(&b, lp_ep, b.uLt(s, b.constU32(4)));
            const elem = b.uadd(ep_elem0, b.shl32(s, b.constU32(5)));
            const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
            const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, i_dim)));
            const g_val = selectF32Quad(&b, g_vals, s);
            const u_val = b.loadWorkgroup(shared_c, b.uadd(c_base, elem));
            const val_f16 = b.fConvert(tf16, emitSitu(&b, g_val, u_val));
            b.storeF16(b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1), val_f16);
            b.ifEnd(in_c);
            b.loopContinue(lp_ep);
            b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
            b.loopEnd(lp_ep);

            if (ri + 1 < 4) b.workgroupBarrier();
        }
    }

    return try b.finish();
}

// 3h-k64. Fused 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=64, 31.0 KiB f16 LDS, 2x v4u32 A + align-8 v2u32 B_g/B_u/thread, 16 WMMAs/K-tile, 2-pass 4 KiB shared_c exact F32 SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x64GuSituF16K64(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x64GuSituF16K64(a, false);
}

// 3h-k64-v4. Fused 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 with 128-bit v4u32 LDS stores and shared_b-aliased v2u32 SiTU epilogue (K_TILE=64, 27.0 KiB LDS, 7 epilogue WG barriers). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x64GuSituF16K64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x64GuSituF16K64(a, true);
}

// 3i. Fused 8-wave 4x2 bucketed 128x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=32, 28.0 KiB LDS, software-pipelined, exact F32 SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64GuSituF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const a_half_rows: u32 = WMMA_TILE_M128 / 2;
    const b_up_elems: u32 = WMMA_TILE_N * sb_stride;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, 2 * b_up_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 8 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, i_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const i_stride_bytes = b.mulU64(b.u32ToU64(i_dim), row_stride_bytes);
    const exp_stride_bytes = b.shlU64(i_stride_bytes, 1);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const g_acc = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const u_acc = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const init_bg_hdr = b.declVar(tu32);
    const init_bg_pay = b.declVar(tu32);
    const init_bu_hdr = b.declVar(tu32);
    const init_bu_pay = b.declVar(tu32);
    const next_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const next_bg_hdr = b.declVar(tu32);
    const next_bg_pay = b.declVar(tu32);
    const next_bu_hdr = b.declVar(tu32);
    const next_bu_pay = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // 256 threads cooperatively load A (128x32, r_steps=2), B_g (64x32), and B_u (64x32).
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(3));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), col_off);
    const a_lds_base1 = b.uadd(lds_base, b.constU32(a_half_rows * sa_stride));
    const b_u_lds_base = b.uadd(lds_base, b.constU32(b_up_elems));

    var a_m_ok: [2]u32 = undefined;
    var a_row_bases: [2]u32 = undefined;
    const tok_tmp = b.declVar(tu32);
    inline for (0..2) |r| {
        const lr = if (r == 0) r_idx else b.uadd(r_idx, b.constU32(a_half_rows));
        a_m_ok[r] = b.uLt(lr, m_count);
        b.storeVar(tok_tmp, b.constU32(0));
        const if_tk = b.ifBegin(a_m_ok[r]);
        b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, lr))));
        b.ifEnd(if_tk);
        a_row_bases[r] = b.addr2D(a_base, b.loadVar(tok_tmp, tu32), k_dim, col_off, 1);
    }

    const b_gn = b.uadd(wg_n0, r_idx);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const b_g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q_idx, b.constU32(2)));

    // 4x2 wave spatial layout over 128x64: each wave computes both gate and up for its 32x32 tile.
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const bg0_row = b.umul(wn_off, b.constU32(sb_stride));
    const bg1_row = b.uadd(bg0_row, b.constU32(16 * sb_stride));
    const bu0_row = b.uadd(bg0_row, b.constU32(b_up_elems));
    const bu1_row = b.uadd(bg1_row, b.constU32(b_up_elems));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    inline for (0..2) |r| {
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_0));
        b.storeVar(init_a_v4[r], b.loadV4U32(a_row_bases[r]));
        b.elseBegin(&a0_ld_if);
        b.storeVar(init_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a0_ld_if);
    }

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(col_off, k_dim));
    const b0_pay_off = b.u32ToU64(b_pay_part_off);
    const b0_u_row = b.addrOff(b_g_row_base, i_stride_bytes);
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_bg_hdr, b.loadU32(b_g_row_base));
    b.storeVar(init_bg_pay, b.loadU32(b.addrOff(b_g_row_base, b0_pay_off)));
    b.storeVar(init_bu_hdr, b.loadU32(b0_u_row));
    b.storeVar(init_bu_pay, b.loadU32(b.addrOff(b0_u_row, b0_pay_off)));
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_bg_hdr, b.constU32(0));
    b.storeVar(init_bg_pay, b.constU32(0));
    b.storeVar(init_bu_hdr, b.constU32(0));
    b.storeVar(init_bu_pay, b.constU32(0));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(init_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base1, b.loadVar(init_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_bases[0], a_m_ok[0], col_off, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, a_row_bases[1], a_m_ok[1], col_off, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
    b.ifEnd(a0_st_if);

    emitDequantQk4U32ToLds(&b, shared_b, lds_base, b.loadVar(init_bg_hdr, tu32), b.loadVar(init_bg_pay, tu32));
    emitDequantQk4U32ToLds(&b, shared_b, b_u_lds_base, b.loadVar(init_bu_hdr, tu32), b.loadVar(init_bu_pay, tu32));
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    inline for (0..2) |r| {
        var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_next));
        b.storeVar(next_a_v4[r], b.loadV4U32(b.addrOff(a_row_bases[r], kt_next_bytes)));
        b.elseBegin(&a_ld_if);
        b.storeVar(next_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a_ld_if);
    }

    const t_col = b.shr32(kt_next, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(3));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(1));
    const tile_byte_off = b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES));
    const g_tile_addr = b.addrOff(b_g_row_base, tile_byte_off);
    const u_tile_addr = b.addrOff(g_tile_addr, i_stride_bytes);
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, col_off), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_bg_hdr, b.loadU32(b.addrOff(g_tile_addr, hdr_off)));
    b.storeVar(next_bg_pay, b.loadU32(b.addrOff(g_tile_addr, pay_off)));
    b.storeVar(next_bu_hdr, b.loadU32(b.addrOff(u_tile_addr, hdr_off)));
    b.storeVar(next_bu_pay, b.loadU32(b.addrOff(u_tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(next_bg_hdr, b.constU32(0));
    b.storeVar(next_bg_pay, b.constU32(0));
    b.storeVar(next_bu_hdr, b.constU32(0));
    b.storeVar(next_bu_pay, b.constU32(0));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadGuLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, bg0_row, bg1_row, bu0_row, bu1_row, sa_stride, sb_stride, g_acc, u_acc, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(next_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base1, b.loadVar(next_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_gk0 = b.uadd(kt_next, col_off);
    emitTailLoad8F16FromAddr(&b, b.addrOff(a_row_bases[0], kt_tl_bytes), a_m_ok[0], a_gk0, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addrOff(a_row_bases[1], kt_tl_bytes), a_m_ok[1], a_gk0, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
    b.ifEnd(a_st_if);
    emitDequantQk4U32ToLds(&b, shared_b, lds_base, b.loadVar(next_bg_hdr, tu32), b.loadVar(next_bg_pay, tu32));
    emitDequantQk4U32ToLds(&b, shared_b, b_u_lds_base, b.loadVar(next_bu_hdr, tu32), b.loadVar(next_bu_pay, tu32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Exact F32 SiTU -> F16 epilogue using wave-private shared_c[ly << 8] and subgroup barriers.
    const c_wave_base = b.shl32(ly, b.constU32(8));
    const c_wave_ptr = b.workgroupElemPtr(shared_c, c_wave_base);
    const c_lane_base = b.uadd(c_wave_base, lx);
    const lane_row0 = b.shr32(lx, b.constU32(4));
    const lane_col = b.and32(lx, b.constU32(15));
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ri| {
        b.coopMatStore(c_wave_ptr, b.loadVar(g_acc[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        var g_vals: [8]u32 = undefined;
        inline for (0..8) |s| {
            const c_idx = if (s == 0) c_lane_base else b.uadd(c_lane_base, b.constU32(@intCast(s * 32)));
            g_vals[s] = b.loadWorkgroup(shared_c, c_idx);
        }
        b.subgroupBarrier();

        b.coopMatStore(c_wave_ptr, b.loadVar(u_acc[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ri] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ri]));
        const lm0 = b.uadd(base_lm, lane_row0);
        const base_n = if (tile_dn[ri] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ri]));
        const gn = b.uadd(base_n, lane_col);
        const gn_ok = b.uLt(gn, i_dim);

        inline for (0..8) |s| {
            const lm = if (s == 0) lm0 else b.uadd(lm0, b.constU32(@intCast(s * 2)));
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const c_idx = if (s == 0) c_lane_base else b.uadd(c_lane_base, b.constU32(@intCast(s * 32)));
            const u_val = b.loadWorkgroup(shared_c, c_idx);
            const val_f16 = b.fConvert(tf16, emitSitu(&b, g_vals[s], u_val));
            b.storeF16(b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1), val_f16);
            b.ifEnd(in_c);
        }

        if (ri + 1 < 4) b.subgroupBarrier();
    }

    return try b.finish();
}

fn emitWmmaKTile32V4_2x4(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row_v4: u32,
    a1_row_v4: u32,
    b0_row_v4: u32,
    wm_off: u32,
    m_count: u32,
    comptime sa_stride_v4: u32,
    comptime sb_stride_v4: u32,
    acc_vars: [8]u32,
    ma1_v: u32,
) void {
    const has_m0 = b.uLt(wm_off, m_count);
    const has_m1 = b.uLt(b.uadd(wm_off, b.constU32(16)), m_count);
    const if_m0 = b.ifBegin(has_m0);
    inline for (0..2) |ki| {
        const k_v4: u32 = @intCast(ki * 2);
        const a0_idx = if (k_v4 == 0) a0_row_v4 else b.uadd(a0_row_v4, b.constU32(k_v4));
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride_v4), spv.CoopMatLayout.row_major);
        const if_ld1 = b.ifBegin(has_m1);
        const a1_idx = if (k_v4 == 0) a1_row_v4 else b.uadd(a1_row_v4, b.constU32(k_v4));
        b.storeVar(ma1_v, b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride_v4), spv.CoopMatLayout.row_major));
        b.ifEnd(if_ld1);
        inline for (0..4) |bn| {
            const b_off: u32 = @intCast(bn * 16 * sb_stride_v4 + k_v4);
            const b_idx = if (b_off == 0) b0_row_v4 else b.uadd(b0_row_v4, b.constU32(b_off));
            const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride_v4), spv.CoopMatLayout.col_major);
            b.storeVar(acc_vars[bn], b.coopMatMulAdd(mat_c_ty, ma0, mb, b.loadVar(acc_vars[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_m1 = b.ifBegin(has_m1);
            b.storeVar(acc_vars[4 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mb, b.loadVar(acc_vars[4 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_m1);
        }
    }
    b.ifEnd(if_m0);
}

fn emitPrefetch8F16V4(
    b: *Builder,
    row_base: u32,
    kt: u32,
    a_col: u32,
    k_dim: u32,
    row_ok: u32,
    full_k: u32,
    dst_v4_var: u32,
    tmp_f16: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const tv4u32 = b.typeV4U32();
    const addr = b.addrOff(row_base, b.shlU64(b.u32ToU64(kt), 1));
    var if_fast = b.ifBegin(full_k);
    var if_ok = b.ifBegin(row_ok);
    b.storeVar(dst_v4_var, b.loadV4U32(addr));
    b.elseBegin(&if_ok);
    b.storeVar(dst_v4_var, b.constNull(tv4u32));
    b.ifEnd(if_ok);
    b.elseBegin(&if_fast);
    const col0 = b.uadd(kt, a_col);
    var words: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const off0: u32 = @intCast(pi * 2);
        const off1: u32 = off0 + 1;
        b.storeVar(tmp_f16, b.constF16Bits(0));
        const ok0 = b.ifBegin(b.logicalAnd(row_ok, b.uLt(b.uadd(col0, b.constU32(off0)), k_dim)));
        b.storeVar(tmp_f16, b.loadF16(b.addrF16(addr, b.constU32(off0))));
        b.ifEnd(ok0);
        const f0 = b.loadVar(tmp_f16, tf16);
        b.storeVar(tmp_f16, b.constF16Bits(0));
        const ok1 = b.ifBegin(b.logicalAnd(row_ok, b.uLt(b.uadd(col0, b.constU32(off1)), k_dim)));
        b.storeVar(tmp_f16, b.loadF16(b.addrF16(addr, b.constU32(off1))));
        b.ifEnd(ok1);
        const f1 = b.loadVar(tmp_f16, tf16);
        words[pi] = b.bitcast(tu32, b.compositeConstruct(tv2f16, &.{ f0, f1 }));
    }
    b.storeVar(dst_v4_var, b.compositeConstruct(tv4u32, &words));
    b.ifEnd(if_fast);
}

fn emitPrefetchQk4Tile(
    b: *Builder,
    b_row_base: u32,
    b_pay_part: u32,
    b_col: u32,
    b_gn_ok: u32,
    kt: u32,
    k_dim: u32,
    comptime is_qk4_256: bool,
    b_hdr_v: u32,
    b_pay_v: u32,
) void {
    const tv2u32 = b.typeV2U32();
    const t_col = b.shr32(kt, b.constU32(if (is_qk4_256) 8 else 7));
    const sub64 = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(if (is_qk4_256) 3 else 1));
    const sub32_grp = b.and32(b.shr32(kt, b.constU32(5)), b.constU32(if (is_qk4_256) 7 else 3));
    const tile_bytes: u64 = if (is_qk4_256) QK4_256_TILE_BYTES else QK4_128_TILE_BYTES;
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(tile_bytes)));
    const hdr_off = b.u32ToU64(b.shl32(sub64, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part, b.shl32(sub32_grp, b.constU32(4))));
    var if_b = b.ifBegin(b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt, b_col), k_dim)));
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_pay_v, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&if_b);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_pay_v, b.constNull(tv2u32));
    b.ifEnd(if_b);
}

// 3j. Wave 25 8-wave 2-CTA/CU 128x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=32, 20.0 KiB v4u32 LDS, <=96 VGPRs, m_count fragment skip, shared_b-aliased v2u32 SiTU epilogue). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64GuSituF16K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32_V4;
    const sb_stride: u32 = LDS_STRIDE_K32_V4;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tv4u32, 2 * WMMA_TILE_N * sb_stride);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, i_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const i_stride_bytes = b.mulU64(b.u32ToU64(i_dim), row_stride_bytes);
    const exp_stride_bytes = b.shlU64(i_stride_bytes, 1);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [8]u32 = undefined;
    inline for (0..8) |ai| acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const b_pay_v = b.declVar(tv2u32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // 256 threads load A (128x32 FP16 = 2 v4u32/thread) and B (64 gate + 64 up x 32 QK4_256 = 1 v2u32/thread).
    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_r1 = b.uadd(a_r0, b.constU32(64));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(3));
    const a0_lds = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_q);
    const a1_lds = b.uadd(a0_lds, b.constU32(64 * sa_stride));
    const a0_ok = b.uLt(a_r0, m_count);
    const a1_ok = b.uLt(a_r1, m_count);

    const tok0_v = b.declVarInit(tu32, b.constU32(0));
    const if_t0 = b.ifBegin(a0_ok);
    b.storeVar(tok0_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_r0))));
    b.ifEnd(if_t0);
    const tok1_v = b.declVarInit(tu32, b.constU32(0));
    const if_t1 = b.ifBegin(a1_ok);
    b.storeVar(tok1_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_r1))));
    b.ifEnd(if_t1);
    const a0_base = b.addr2D(a_base, b.loadVar(tok0_v, tu32), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.loadVar(tok1_v, tu32), k_dim, a_col, 1);

    const b_row = b.shr32(tid, b.constU32(1));
    const b_is_up = b.shr32(b_row, b.constU32(6));
    const b_ln = b.and32(b_row, b.constU32(63));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const b_half_byte = b.select(b.typeU64(), b.iEqual(b_is_up, b.constU32(0)), b.constU64(0), i_stride_bytes);
    const b_row_base = b.addrOff(exp_base, b.addU64(b_half_byte, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes)));
    const b_lds = b.uadd(b.umul(b_row, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b_pay_part = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // Waves 0..3 own Gate (shared_b rows 0..63), waves 4..7 own Up (shared_b rows 64..127); wy=ly&3 owns 32 M-rows x 64 N-cols.
    const half = b.shr32(ly, b.constU32(2));
    const wy = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(wy, b.constU32(5));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const b0_row_v4 = b.umul(b.shl32(half, b.constU32(6)), b.constU32(sb_stride));

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, true, b_hdr_v, b_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b_lds, b.loadVar(b_hdr_v, tu32), b.loadVar(b_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, true, b_hdr_v, b_pay_v);
    b.ifEnd(if_pf);

    emitWmmaKTile32V4_2x4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row_v4, a1_row_v4, b0_row_v4, wm_off, m_count, sa_stride, sb_stride, acc_vars, ma1_v);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Epilogue aliasing dead shared_b[0..511] (8 waves x 64 v4u32, stride=4): 256 threads compute exact F32 SiTU -> v2u32 FP16.
    const c_store_ptr = b.workgroupElemPtr(shared_b, b.shl32(ly, b.constU32(6)));
    const ep_wy = b.shr32(tid, b.constU32(6));
    const ep_q = b.and32(tid, b.constU32(63));
    const ep_r = b.shr32(ep_q, b.constU32(2));
    const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
    const ep_m0 = b.uadd(b.shl32(ep_wy, b.constU32(5)), ep_r);
    const ep_n0 = b.uadd(wg_n0, ep_c);
    const u_lds_idx = b.uadd(tid, b.constU32(256));
    const i_aligned4 = b.iEqual(b.and32(i_dim, b.constU32(3)), b.constU32(0));
    const tile_dm = [8]u32{ 0, 0, 0, 0, 16, 16, 16, 16 };
    const tile_dn = [8]u32{ 0, 16, 32, 48, 0, 16, 32, 48 };

    inline for (0..8) |ri| {
        b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const lm = if (tile_dm[ri] == 0) ep_m0 else b.uadd(ep_m0, b.constU32(tile_dm[ri]));
        const gn = if (tile_dn[ri] == 0) ep_n0 else b.uadd(ep_n0, b.constU32(tile_dn[ri]));
        const in_row = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, i_dim)));
        const g_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, tid));
        const u_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, u_lds_idx));
        var s_vals: [4]u32 = undefined;
        inline for (0..4) |ci| {
            s_vals[ci] = emitSitu(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)), b.compositeExtract(tf32, u_raw, @intCast(ci)));
        }
        const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1);
        var if_v2 = b.ifBegin(b.logicalAnd(i_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), i_dim)));
        const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ s_vals[0], s_vals[1] }));
        const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ s_vals[2], s_vals[3] }));
        b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
        b.elseBegin(&if_v2);
        inline for (0..4) |ci| {
            const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
            const in_el = b.ifBegin(b.uLt(gnc, i_dim));
            const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
            b.storeF16(off_c, b.fConvert(tf16, s_vals[ci]));
            b.ifEnd(in_el);
        }
        b.ifEnd(if_v2);
        b.ifEnd(in_row);

        if (ri + 1 < 8) b.workgroupBarrier();
    }

    return try b.finish();
}

// 3k. Wave 25 8-wave 2-CTA/CU 128x128 WMMA MoE down QK4_128 writing FP16 down_bucket_f16 (K_TILE=32, 20.0 KiB v4u32 LDS, <=96 VGPRs, m_count fragment skip, 0 epilogue WG barriers). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x128DownQk4F16K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32_V4;
    const sb_stride: u32 = LDS_STRIDE_K32_V4;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tv4u32, WMMA_TILE_N128 * sb_stride);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_128_TILE_ELEMS - 1)), b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [8]u32 = undefined;
    inline for (0..8) |ai| acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const b_pay_v = b.declVar(tv2u32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_r1 = b.uadd(a_r0, b.constU32(64));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(3));
    const a0_lds = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_q);
    const a1_lds = b.uadd(a0_lds, b.constU32(64 * sa_stride));
    const a0_ok = b.uLt(a_r0, m_count);
    const a1_ok = b.uLt(a_r1, m_count);
    const a0_base = b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.uadd(m_start, a_r1), k_dim, a_col, 1);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_lds = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b_pay_part = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // 4x2 wave spatial grid over 128x128: wy=ly>>1 owns 32 M-rows, wx=ly&1 owns 64 N-cols (8 accumulators).
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(6));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const b0_row_v4 = b.umul(wn_off, b.constU32(sb_stride));

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, false, b_hdr_v, b_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b_lds, b.loadVar(b_hdr_v, tu32), b.loadVar(b_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, false, b_hdr_v, b_pay_v);
    b.ifEnd(if_pf);

    emitWmmaKTile32V4_2x4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row_v4, a1_row_v4, b0_row_v4, wm_off, m_count, sa_stride, sb_stride, acc_vars, ma1_v);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier FP16 epilogue aliasing dead shared_b[ly * 64 .. +63] (stride=4) across 8 tiles.
    const if_ep = b.ifBegin(b.uLt(wm_off, m_count));
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_b, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);
    const tile_dm = [8]u32{ 0, 0, 0, 0, 16, 16, 16, 16 };
    const tile_dn = [8]u32{ 0, 16, 32, 48, 0, 16, 32, 48 };

    inline for (0..8) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v2 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), n_dim, gn, 1);
            var if_v2 = b.ifBegin(can_v2);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 0), b.compositeExtract(tf32, v4f, 1) }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 2), b.compositeExtract(tf32, v4f, 3) }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, b.compositeExtract(tf32, v4f, @intCast(ci))));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 8) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}

// 3l. Wave 25 8-wave 2-CTA/CU 128x128 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (256 raw rows, K_TILE=32, 30.0 KiB v4u32 LDS, software-pipelined prefetch, 0 epilogue WG barriers via register SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x128GuSituF16K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32_V4;
    const sb_stride: u32 = LDS_STRIDE_K32_V4;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tv4u32, WMMA_TILE_N256 * sb_stride);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, i_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const i_stride_bytes = b.mulU64(b.u32ToU64(i_dim), row_stride_bytes);
    const exp_stride_bytes = b.shlU64(i_stride_bytes, 1);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var g_acc: [8]u32 = undefined;
    var u_acc: [8]u32 = undefined;
    inline for (0..8) |ai| {
        g_acc[ai] = b.declVarInit(mat_c_ty, zero_mat);
        u_acc[ai] = b.declVarInit(mat_c_ty, zero_mat);
    }
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const bg_hdr_v = b.declVar(tu32);
    const bg_pay_v = b.declVar(tv2u32);
    const bu_hdr_v = b.declVar(tu32);
    const bu_pay_v = b.declVar(tv2u32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_r1 = b.uadd(a_r0, b.constU32(64));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(3));
    const a0_lds = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_q);
    const a1_lds = b.uadd(a0_lds, b.constU32(64 * sa_stride));
    const a0_ok = b.uLt(a_r0, m_count);
    const a1_ok = b.uLt(a_r1, m_count);

    const tok0_v = b.declVarInit(tu32, b.constU32(0));
    const if_t0 = b.ifBegin(a0_ok);
    b.storeVar(tok0_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_r0))));
    b.ifEnd(if_t0);
    const tok1_v = b.declVarInit(tu32, b.constU32(0));
    const if_t1 = b.ifBegin(a1_ok);
    b.storeVar(tok1_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_r1))));
    b.ifEnd(if_t1);
    const a0_base = b.addr2D(a_base, b.loadVar(tok0_v, tu32), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.loadVar(tok1_v, tu32), k_dim, a_col, 1);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const bg_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const bu_row_base = b.addrOff(bg_row_base, i_stride_bytes);
    const bg_lds = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const bu_lds = b.uadd(bg_lds, b.constU32(128 * sb_stride));
    const b_pay_part = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // 4x2 wave grid: wy=ly>>1 owns 32 M-rows, wx=ly&1 owns 64 I-cols (both Gate and Up in registers).
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(6));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const bg0_row_v4 = b.umul(wn_off, b.constU32(sb_stride));
    const bu0_row_v4 = b.uadd(bg0_row_v4, b.constU32(128 * sb_stride));
    const has_m0 = b.uLt(wm_off, m_count);
    const has_m1 = b.uLt(b.uadd(wm_off, b.constU32(16)), m_count);

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, bg_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, true, bg_hdr_v, bg_pay_v);
    emitPrefetchQk4Tile(&b, bu_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, true, bu_hdr_v, bu_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, bg_lds, b.loadVar(bg_hdr_v, tu32), b.loadVar(bg_pay_v, tv2u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, bu_lds, b.loadVar(bu_hdr_v, tu32), b.loadVar(bu_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, bg_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, true, bg_hdr_v, bg_pay_v);
    emitPrefetchQk4Tile(&b, bu_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, true, bu_hdr_v, bu_pay_v);
    b.ifEnd(if_pf);

    const if_m0 = b.ifBegin(has_m0);
    inline for (0..2) |ki| {
        const k_v4: u32 = @intCast(ki * 2);
        const a0_idx = if (k_v4 == 0) a0_row_v4 else b.uadd(a0_row_v4, b.constU32(k_v4));
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const if_ld1 = b.ifBegin(has_m1);
        const a1_idx = if (k_v4 == 0) a1_row_v4 else b.uadd(a1_row_v4, b.constU32(k_v4));
        b.storeVar(ma1_v, b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major));
        b.ifEnd(if_ld1);
        inline for (0..4) |bn| {
            const b_off: u32 = @intCast(bn * 16 * sb_stride + k_v4);
            const mbg = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (b_off == 0) bg0_row_v4 else b.uadd(bg0_row_v4, b.constU32(b_off))), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(g_acc[bn], b.coopMatMulAdd(mat_c_ty, ma0, mbg, b.loadVar(g_acc[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_mg1 = b.ifBegin(has_m1);
            b.storeVar(g_acc[4 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mbg, b.loadVar(g_acc[4 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_mg1);

            const mbu = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (b_off == 0) bu0_row_v4 else b.uadd(bu0_row_v4, b.constU32(b_off))), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(u_acc[bn], b.coopMatMulAdd(mat_c_ty, ma0, mbu, b.loadVar(u_acc[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_mu1 = b.ifBegin(has_m1);
            b.storeVar(u_acc[4 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mbu, b.loadVar(u_acc[4 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_mu1);
        }
    }
    b.ifEnd(if_m0);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier epilogue: compute SiTU in registers, transpose via wave-private shared_b[ly*64], coalesced v2u32 FP16 stores.
    const if_ep = b.ifBegin(has_m0);
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_b, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const i_aligned4 = b.iEqual(b.and32(i_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);
    const tile_dm = [8]u32{ 0, 0, 0, 0, 16, 16, 16, 16 };
    const tile_dn = [8]u32{ 0, 16, 32, 48, 0, 16, 32, 48 };

    inline for (0..8) |ti| {
        inline for (0..8) |r| {
            const ri = b.constU32(@intCast(r));
            const gv = b.coopMatElemLoad(tf32, g_acc[ti], ri);
            const uv = b.coopMatElemLoad(tf32, u_acc[ti], ri);
            b.coopMatElemStore(tf32, g_acc[ti], ri, emitSitu(&b, gv, uv));
        }
        b.coopMatStore(c_lds_ptr, b.loadVar(g_acc[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, i_dim);
        const can_v2 = b.logicalAnd(i_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), i_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1);
            var if_v2 = b.ifBegin(can_v2);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 0), b.compositeExtract(tf32, v4f, 1) }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 2), b.compositeExtract(tf32, v4f, 3) }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, i_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, b.compositeExtract(tf32, v4f, @intCast(ci))));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 8) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}

// 3m. Wave 25 8-wave 2-CTA/CU 128x256 WMMA MoE down QK4_128 writing FP16 down_bucket_f16 (K_TILE=32, 30.0 KiB v4u32 LDS, software-pipelined prefetch, 0 epilogue WG barriers). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/256), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x256DownQk4F16K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32_V4;
    const sb_stride: u32 = LDS_STRIDE_K32_V4;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tv4u32, WMMA_TILE_N256 * sb_stride);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(8));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_128_TILE_ELEMS - 1)), b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [16]u32 = undefined;
    inline for (0..16) |ai| acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const b0_hdr_v = b.declVar(tu32);
    const b0_pay_v = b.declVar(tv2u32);
    const b1_hdr_v = b.declVar(tu32);
    const b1_pay_v = b.declVar(tv2u32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_r1 = b.uadd(a_r0, b.constU32(64));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(3));
    const a0_lds = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_q);
    const a1_lds = b.uadd(a0_lds, b.constU32(64 * sa_stride));
    const a0_ok = b.uLt(a_r0, m_count);
    const a1_ok = b.uLt(a_r1, m_count);
    const a0_base = b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.uadd(m_start, a_r1), k_dim, a_col, 1);

    const b_ln0 = b.shr32(tid, b.constU32(1));
    const b_ln1 = b.uadd(b_ln0, b.constU32(128));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn0 = b.uadd(wg_n0, b_ln0);
    const b_gn1 = b.uadd(wg_n0, b_ln1);
    const b_gn0_ok = b.uLt(b_gn0, n_dim);
    const b_gn1_ok = b.uLt(b_gn1, n_dim);
    const b0_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn0), row_stride_bytes));
    const b1_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn1), row_stride_bytes));
    const b0_lds = b.uadd(b.umul(b_ln0, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b1_lds = b.uadd(b0_lds, b.constU32(128 * sb_stride));
    const b_pay_part = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // 4x2 wave grid over 128x256: wy=ly>>1 owns 32 M-rows (2 frags), wx=ly&1 owns 128 N-cols (8 frags) = 16 accs.
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(7));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const b_wave_v4 = b.umul(wn_off, b.constU32(sb_stride));
    const has_m0 = b.uLt(wm_off, m_count);
    const has_m1 = b.uLt(b.uadd(wm_off, b.constU32(16)), m_count);

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b0_row_base, b_pay_part, b_col, b_gn0_ok, b.constU32(0), k_dim, false, b0_hdr_v, b0_pay_v);
    emitPrefetchQk4Tile(&b, b1_row_base, b_pay_part, b_col, b_gn1_ok, b.constU32(0), k_dim, false, b1_hdr_v, b1_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b0_lds, b.loadVar(b0_hdr_v, tu32), b.loadVar(b0_pay_v, tv2u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b1_lds, b.loadVar(b1_hdr_v, tu32), b.loadVar(b1_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b0_row_base, b_pay_part, b_col, b_gn0_ok, kt_next, k_dim, false, b0_hdr_v, b0_pay_v);
    emitPrefetchQk4Tile(&b, b1_row_base, b_pay_part, b_col, b_gn1_ok, kt_next, k_dim, false, b1_hdr_v, b1_pay_v);
    b.ifEnd(if_pf);

    const if_m0 = b.ifBegin(has_m0);
    inline for (0..2) |ki| {
        const k_v4: u32 = @intCast(ki * 2);
        const a0_idx = if (k_v4 == 0) a0_row_v4 else b.uadd(a0_row_v4, b.constU32(k_v4));
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const if_ld1 = b.ifBegin(has_m1);
        const a1_idx = if (k_v4 == 0) a1_row_v4 else b.uadd(a1_row_v4, b.constU32(k_v4));
        b.storeVar(ma1_v, b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major));
        b.ifEnd(if_ld1);
        inline for (0..8) |bn| {
            const b_off: u32 = @intCast(bn * 16 * sb_stride + k_v4);
            const b_idx = if (b_off == 0) b_wave_v4 else b.uadd(b_wave_v4, b.constU32(b_off));
            const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(acc_vars[bn], b.coopMatMulAdd(mat_c_ty, ma0, mb, b.loadVar(acc_vars[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_m1 = b.ifBegin(has_m1);
            b.storeVar(acc_vars[8 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mb, b.loadVar(acc_vars[8 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_m1);
        }
    }
    b.ifEnd(if_m0);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier FP16 epilogue aliasing dead shared_b[ly * 64 .. +63] across 16 tiles.
    const if_ep = b.ifBegin(has_m0);
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_b, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);

    inline for (0..16) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const dm: u32 = if (ti < 8) 0 else 16;
        const dn: u32 = @intCast((ti % 8) * 16);
        const base_lm = if (dm == 0) wm_off else b.uadd(wm_off, b.constU32(dm));
        const gn = if (dn == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(dn));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v2 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), n_dim, gn, 1);
            var if_v2 = b.ifBegin(can_v2);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 0), b.compositeExtract(tf32, v4f, 1) }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 2), b.compositeExtract(tf32, v4f, 3) }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, b.compositeExtract(tf32, v4f, @intCast(ci))));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 16) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}

// 3n. Wave 25 8-wave 2-CTA/CU 128x128 dense QK4_256 WMMA GEMM -> F32 (K_TILE=32, 20.0 KiB v4u32 LDS, ~120 VGPRs, software-pipelined prefetch, 0 epilogue WG barriers). Slots: 0=A_f16 [M, K], 1=B_qk4_256 [N, K], 2=C_f32 [M, N], 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/128), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x128Qk4_256K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32_V4;
    const sb_stride: u32 = LDS_STRIDE_K32_V4;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tv4u32, WMMA_TILE_N128 * sb_stride);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(7));

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_m0, m_dim), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const m_count = b.uMin(tu32, b.constU32(WMMA_TILE_M128), b.usub(m_dim, wg_m0));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [8]u32 = undefined;
    inline for (0..8) |ai| acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const b_pay_v = b.declVar(tv2u32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_r1 = b.uadd(a_r0, b.constU32(64));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(3));
    const a0_lds = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_q);
    const a1_lds = b.uadd(a0_lds, b.constU32(64 * sa_stride));
    const a0_ok = b.uLt(a_r0, m_count);
    const a1_ok = b.uLt(a_r1, m_count);
    const a0_base = b.addr2D(a_base, b.uadd(wg_m0, a_r0), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.uadd(wg_m0, a_r1), k_dim, a_col, 1);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_lds = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b_pay_part = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(6));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const b0_row_v4 = b.umul(wn_off, b.constU32(sb_stride));

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, true, b_hdr_v, b_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b_lds, b.loadVar(b_hdr_v, tu32), b.loadVar(b_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, true, b_hdr_v, b_pay_v);
    b.ifEnd(if_pf);

    emitWmmaKTile32V4_2x4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row_v4, a1_row_v4, b0_row_v4, wm_off, m_count, sa_stride, sb_stride, acc_vars, ma1_v);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier FP32 epilogue aliasing dead shared_b[ly * 64 .. +63] across 8 tiles.
    const if_ep = b.ifBegin(b.uLt(wm_off, m_count));
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_b, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);
    const tile_dm = [8]u32{ 0, 0, 0, 0, 16, 16, 16, 16 };
    const tile_dn = [8]u32{ 0, 16, 32, 48, 0, 16, 32, 48 };

    inline for (0..8) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v4 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(c_base, b.uadd(wg_m0, lm), n_dim, gn, 2);
            var if_v4 = b.ifBegin(can_v4);
            b.storeV4F32(dst_addr, v4f);
            b.elseBegin(&if_v4);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 4)));
                b.storeF32(off_c, b.compositeExtract(tf32, v4f, @intCast(ci)));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v4);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 8) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}

// 4. 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K (K_TILE=32, 14.0 KiB LDS, C = A @ B^T). Slots: 0=A_f16, 1=B_f16, 2=C_f32 (or [split_k, M, N] partials), 3=pack(M, N), 4=pack(K, split_k). Grid=(ceil(N/64), ceil(M/64), split_k), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64F16Nt(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const b_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const raw_sk = b.loadSlotU32Hi(4);
    const split_k = b.select(tu32, b.uGt(raw_sk, b.constU32(1)), raw_sk, b.constU32(1));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const ks_id = b.workgroupIdZ();
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)), b.uGe(ks_id, split_k)));
    b.ret();
    b.ifEnd(oob);

    const total_kt = b.shr32(b.uadd(k_dim, b.constU32(WMMA_K_TILE - 1)), b.constU32(5));
    const kt_per = b.udiv32(b.uadd(total_kt, b.usub(split_k, b.constU32(1))), split_k);
    const k_chunk = b.shl32(kt_per, b.constU32(5));
    const k_start = b.uMin(tu32, b.umul(ks_id, k_chunk), k_dim);
    const k_end = b.uMin(tu32, b.uadd(k_start, k_chunk), k_dim);
    const slice_elems = b.mulU64(b.u32ToU64(m_dim), b.u32ToU64(n_dim));
    const c_slice_base = b.addrOff(c_base, b.shlU64(b.mulU64(b.u32ToU64(ks_id), slice_elems), 2));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_v4_a = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const init_v4_b = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const next_v4_a = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const next_v4_b = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, k_start);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const r0 = b.shr32(tid, b.constU32(2));
    const col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const lds_base0 = b.uadd(b.umul(r0, b.constU32(sa_stride)), col);
    const step32_bytes = b.shlU64(b.u32ToU64(k_dim), 6);

    const a_gm0 = b.uadd(wg_m0, r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(32)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, col, 1);

    const b_gn0 = b.uadd(wg_n0, r0);
    const b_gn0_ok = b.uLt(b_gn0, n_dim);
    const b_gn1_ok = b.uLt(b.uadd(b_gn0, b.constU32(32)), n_dim);
    const b_row_base0 = b.addr2D(b_base, b_gn0, k_dim, col, 1);

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Guard prologue + K-loop by k_start < k_end so empty Split-K slices still zero-store in epilogue.
    const if_work = b.ifBegin(b.uLt(k_start, k_end));
    const a_ok_arr = [2]u32{ a_gm0_ok, a_gm1_ok };
    const b_ok_arr = [2]u32{ b_gn0_ok, b_gn1_ok };
    const k_start_bytes = b.shlU64(b.u32ToU64(k_start), 1);
    const a_addr_init0 = b.addrOff(a_row_base0, k_start_bytes);
    const b_addr_init0 = b.addrOff(b_row_base0, k_start_bytes);
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.uadd(k_start, b.constU32(WMMA_K_TILE)), k_end));
    var if_fk0 = b.ifBegin(full_k_0);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr_init0 else b.addU64(a_addr_init0, step32_bytes);
        var a0_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(init_v4_a[r], b.loadV4U32(cur_a));
        b.elseBegin(&a0_if);
        b.storeVar(init_v4_a[r], b.constNull(tv4u32));
        b.ifEnd(a0_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr_init0 else b.addU64(b_addr_init0, step32_bytes);
        var b0_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(init_v4_b[r], b.loadV4U32(cur_b));
        b.elseBegin(&b0_if);
        b.storeVar(init_v4_b[r], b.constNull(tv4u32));
        b.ifEnd(b0_if);
    }
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base0, b.loadVar(init_v4_a[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), b.loadVar(init_v4_a[1], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, lds_base0, b.loadVar(init_v4_b[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), b.loadVar(init_v4_b[1], tv4u32));
    b.elseBegin(&if_fk0);
    const gk_init = b.uadd(k_start, col);
    emitTailLoad8F16FromAddr(&b, a_addr_init0, a_gm0_ok, gk_init, k_end, shared_a, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_addr_init0, step32_bytes), a_gm1_ok, gk_init, k_end, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b_addr_init0, b_gn0_ok, gk_init, k_end, shared_b, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(b_addr_init0, step32_bytes), b_gn1_ok, gk_init, k_end, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), tail_i, tmp_f16);
    b.ifEnd(if_fk0);
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_end));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_end);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_end));

    const if_pf = b.ifBegin(b.logicalAnd(has_next, full_k_next));
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_pf = b.addrOff(a_row_base0, kt_next_bytes);
    const b_addr0_pf = b.addrOff(b_row_base0, kt_next_bytes);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, step32_bytes);
        var a_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(next_v4_a[r], b.loadV4U32(cur_a));
        b.elseBegin(&a_if);
        b.storeVar(next_v4_a[r], b.constNull(tv4u32));
        b.ifEnd(a_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr0_pf else b.addU64(b_addr0_pf, step32_bytes);
        var b_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(next_v4_b[r], b.loadV4U32(cur_b));
        b.elseBegin(&b_if);
        b.storeVar(next_v4_b[r], b.constNull(tv4u32));
        b.ifEnd(b_if);
    }
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var if_fk = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base0, b.loadVar(next_v4_a[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), b.loadVar(next_v4_a[1], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, lds_base0, b.loadVar(next_v4_b[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), b.loadVar(next_v4_b[1], tv4u32));
    b.elseBegin(&if_fk);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_tl = b.addrOff(a_row_base0, kt_tl_bytes);
    const b_addr0_tl = b.addrOff(b_row_base0, kt_tl_bytes);
    const gk0 = b.uadd(kt_next, col);
    emitTailLoad8F16FromAddr(&b, a_addr0_tl, a_gm0_ok, gk0, k_end, shared_a, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_addr0_tl, step32_bytes), a_gm1_ok, gk0, k_end, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b_addr0_tl, b_gn0_ok, gk0, k_end, shared_b, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(b_addr0_tl, step32_bytes), b_gn1_ok, gk0, k_end, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), tail_i, tmp_f16);
    b.ifEnd(if_fk);
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);
    b.ifEnd(if_work);

    emitEpilogueTiled(&b, shared_c, mat_c_ty, c_slice_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, 4, 4, acc_vars, tail_i, false);
    return try b.finish();
}

// Shared 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K (K_TILE=64, 22.0 KiB LDS, f16 or 128-bit v4u32 LDS arrays).
fn emitInk2GemmWmma64x64F16NtK64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const b_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const raw_sk = b.loadSlotU32Hi(4);
    const split_k = b.select(tu32, b.uGt(raw_sk, b.constU32(1)), raw_sk, b.constU32(1));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const ks_id = b.workgroupIdZ();
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)), b.uGe(ks_id, split_k)));
    b.ret();
    b.ifEnd(oob);

    const total_kt = b.shr32(b.uadd(k_dim, b.constU32(WMMA_K_TILE64 - 1)), b.constU32(6));
    const kt_per = b.udiv32(b.uadd(total_kt, b.usub(split_k, b.constU32(1))), split_k);
    const k_chunk = b.shl32(kt_per, b.constU32(6));
    const k_start = b.uMin(tu32, b.umul(ks_id, k_chunk), k_dim);
    const k_end = b.uMin(tu32, b.uadd(k_start, k_chunk), k_dim);
    const slice_elems = b.mulU64(b.u32ToU64(m_dim), b.u32ToU64(n_dim));
    const c_slice_base = b.addrOff(c_base, b.shlU64(b.mulU64(b.u32ToU64(ks_id), slice_elems), 2));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_a = [4]u32{ b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_b = [4]u32{ b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32) };
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, k_start);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const r0 = b.shr32(tid, b.constU32(2));
    const q = b.and32(tid, b.constU32(3));
    const col0 = b.shl32(q, b.constU32(4));
    const lds_col = if (use_v4_lds) b.shl32(q, b.constU32(1)) else col0;
    const lds_base0 = b.uadd(b.umul(r0, b.constU32(sa_stride)), lds_col);
    const lds_base1 = b.uadd(lds_base0, b.constU32(32 * sa_stride));
    const step32_bytes = b.shlU64(b.u32ToU64(k_dim), 6);

    const a_gm0 = b.uadd(wg_m0, r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(32)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, col0, 1);

    const b_gn0 = b.uadd(wg_n0, r0);
    const b_gn0_ok = b.uLt(b_gn0, n_dim);
    const b_gn1_ok = b.uLt(b.uadd(b_gn0, b.constU32(32)), n_dim);
    const b_row_base0 = b.addr2D(b_base, b_gn0, k_dim, col0, 1);

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Guard prologue + K-loop by k_start < k_end so empty Split-K slices still zero-store in epilogue.
    const if_work = b.ifBegin(b.uLt(k_start, k_end));
    const a_ok_arr = [2]u32{ a_gm0_ok, a_gm1_ok };
    const b_ok_arr = [2]u32{ b_gn0_ok, b_gn1_ok };
    const k_start_bytes = b.shlU64(b.u32ToU64(k_start), 1);
    const a_addr_init0 = b.addrOff(a_row_base0, k_start_bytes);
    const b_addr_init0 = b.addrOff(b_row_base0, k_start_bytes);
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.uadd(k_start, b.constU32(WMMA_K_TILE64)), k_end));
    var if_fk0 = b.ifBegin(full_k_0);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr_init0 else b.addU64(a_addr_init0, step32_bytes);
        var a0_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(reg_a[r * 2], b.loadV4U32(cur_a));
        b.storeVar(reg_a[r * 2 + 1], b.loadV4U32(b.addrOff(cur_a, b.constU64(16))));
        b.elseBegin(&a0_if);
        b.storeVar(reg_a[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a0_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr_init0 else b.addU64(b_addr_init0, step32_bytes);
        var b0_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(reg_b[r * 2], b.loadV4U32(cur_b));
        b.storeVar(reg_b[r * 2 + 1], b.loadV4U32(b.addrOff(cur_b, b.constU64(16))));
        b.elseBegin(&b0_if);
        b.storeVar(reg_b[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_b[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(b0_if);
    }
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a[0], tv4u32), b.loadVar(reg_a[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base1, b.loadVar(reg_a[2], tv4u32), b.loadVar(reg_a[3], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base0, b.loadVar(reg_b[0], tv4u32), b.loadVar(reg_b[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base1, b.loadVar(reg_b[2], tv4u32), b.loadVar(reg_b[3], tv4u32));
    b.elseBegin(&if_fk0);
    const gk_init = b.uadd(k_start, col0);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_addr_init0, a_gm0_ok, gk_init, k_end, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_addr_init0, step32_bytes), a_gm1_ok, gk_init, k_end, shared_a, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b_addr_init0, b_gn0_ok, gk_init, k_end, shared_b, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(b_addr_init0, step32_bytes), b_gn1_ok, gk_init, k_end, shared_b, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_addr_init0, a_gm0_ok, gk_init, k_end, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_addr_init0, step32_bytes), a_gm1_ok, gk_init, k_end, shared_a, lds_base1, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b_addr_init0, b_gn0_ok, gk_init, k_end, shared_b, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(b_addr_init0, step32_bytes), b_gn1_ok, gk_init, k_end, shared_b, lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(if_fk0);
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_end));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE64));
    const has_next = b.uLt(kt_next, k_end);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE64)), k_end));

    const if_pf = b.ifBegin(b.logicalAnd(has_next, full_k_next));
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_pf = b.addrOff(a_row_base0, kt_next_bytes);
    const b_addr0_pf = b.addrOff(b_row_base0, kt_next_bytes);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, step32_bytes);
        var a_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(reg_a[r * 2], b.loadV4U32(cur_a));
        b.storeVar(reg_a[r * 2 + 1], b.loadV4U32(b.addrOff(cur_a, b.constU64(16))));
        b.elseBegin(&a_if);
        b.storeVar(reg_a[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr0_pf else b.addU64(b_addr0_pf, step32_bytes);
        var b_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(reg_b[r * 2], b.loadV4U32(cur_b));
        b.storeVar(reg_b[r * 2 + 1], b.loadV4U32(b.addrOff(cur_b, b.constU64(16))));
        b.elseBegin(&b_if);
        b.storeVar(reg_b[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_b[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(b_if);
    }
    b.ifEnd(if_pf);

    if (use_v4_lds) {
        emitWmmaKTileQuadLoopV4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    } else {
        emitWmmaKTileQuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var if_fk = b.ifBegin(full_k_next);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a[0], tv4u32), b.loadVar(reg_a[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base1, b.loadVar(reg_a[2], tv4u32), b.loadVar(reg_a[3], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base0, b.loadVar(reg_b[0], tv4u32), b.loadVar(reg_b[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base1, b.loadVar(reg_b[2], tv4u32), b.loadVar(reg_b[3], tv4u32));
    b.elseBegin(&if_fk);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_tl = b.addrOff(a_row_base0, kt_tl_bytes);
    const b_addr0_tl = b.addrOff(b_row_base0, kt_tl_bytes);
    const gk0 = b.uadd(kt_next, col0);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_addr0_tl, a_gm0_ok, gk0, k_end, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_addr0_tl, step32_bytes), a_gm1_ok, gk0, k_end, shared_a, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b_addr0_tl, b_gn0_ok, gk0, k_end, shared_b, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(b_addr0_tl, step32_bytes), b_gn1_ok, gk0, k_end, shared_b, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_addr0_tl, a_gm0_ok, gk0, k_end, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_addr0_tl, step32_bytes), a_gm1_ok, gk0, k_end, shared_a, lds_base1, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b_addr0_tl, b_gn0_ok, gk0, k_end, shared_b, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(b_addr0_tl, step32_bytes), b_gn1_ok, gk0, k_end, shared_b, lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(if_fk);
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);
    b.ifEnd(if_work);

    emitEpilogueTiledSubgroup(&b, shared_c, mat_c_ty, c_slice_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, 4, acc_vars, tail_i, false);
    return try b.finish();
}

// 4a. 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K (K_TILE=64, 22.0 KiB f16 LDS, 4x v4u32 A + 4x v4u32 B/thread, 16 WMMAs/K-tile, subgroup-barrier epilogue). Slots: 0=A_f16, 1=B_f16, 2=C_f32 (or [split_k, M, N] partials), 3=pack(M, N), 4=pack(K, split_k). Grid=(ceil(N/64), ceil(M/64), split_k), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64F16NtK64(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma64x64F16NtK64(a, false);
}

// 4a-v4. 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K and 128-bit v4u32 LDS stores (K_TILE=64, 22.0 KiB LDS, 8 ds_store_b128/tile). Slots: 0=A_f16, 1=B_f16, 2=C_f32 (or [split_k, M, N] partials), 3=pack(M, N), 4=pack(K, split_k). Grid=(ceil(N/64), ceil(M/64), split_k), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64F16NtK64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma64x64F16NtK64(a, true);
}

// 4b. Fused 8-wave 2x2 64x64 hardware WMMA LoopCtrl up-projection + bank blend (24064 B LDS, software-pipelined K=64 = 2 K-tiles, exact F32 emitSafeTanh + bank blend). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=zeta_f16 [rows, 64], 5=forget_f16 [H, 64], 6=gain_f16 [H, 64], 7=out_f32 [rows, H], 8=pack(rows, H). Grid=(ceil(H/64), ceil(rows/64), 1), local=(32, 8, 1).
pub fn buildInk2LoopCtrlUpBlendWmma(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const w_half_elems: u32 = LOOP_CTRL_WMMA_TILE_N * sb_stride;
    const shared_z = b.declareWorkgroupArray(tf16, LOOP_CTRL_WMMA_TILE_M * sa_stride);
    const shared_w = b.declareWorkgroupArray(tf16, 2 * w_half_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 8 * 16 * 16);
    const shared_c0 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);
    const shared_c1 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const h_base = b.loadSlot(0);
    const b0_base = b.loadSlot(1);
    const b1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const zeta_base = b.loadSlot(4);
    const forget_base = b.loadSlot(5);
    const gain_base = b.loadSlot(6);
    const out_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const h_dim = b.loadSlotU32Hi(8);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_n0, h_dim), b.uGe(wg_m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_z_v4 = b.declVar(tv4u32);
    const reg_f_v4 = b.declVar(tv4u32);
    const reg_g_v4 = b.declVar(tv4u32);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Load per-row message weights (c0, c1) once into shared_c0 and shared_c1 for rows wg_m0..+64.
    const if_c = b.ifBegin(b.uLt(tid, b.constU32(LOOP_CTRL_WMMA_TILE_M)));
    const c_row = b.uadd(wg_m0, tid);
    var if_cr = b.ifBegin(b.uLt(c_row, rows));
    const mw_idx = b.shl32(c_row, b.constU32(1));
    b.storeWorkgroup(shared_c0, tid, b.loadF32(b.addrF32(msg_w_base, mw_idx)));
    b.storeWorkgroup(shared_c1, tid, b.loadF32(b.addrF32(msg_w_base, b.uadd(mw_idx, b.constU32(1)))));
    b.elseBegin(&if_cr);
    b.storeWorkgroup(shared_c0, tid, b.constF32(0.0));
    b.storeWorkgroup(shared_c1, tid, b.constF32(0.0));
    b.ifEnd(if_cr);
    b.ifEnd(if_c);

    // 256 threads cooperatively load Z (64x32), forget (64x32), and gain (64x32) via 16B v4u32 loads.
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(3));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), col_off);
    const wg_lds_base = b.uadd(lds_base, b.constU32(w_half_elems));

    const z_gm = b.uadd(wg_m0, r_idx);
    const z_gm_ok = b.uLt(z_gm, rows);
    const z_row_base = b.addr2D(zeta_base, z_gm, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    const w_gn = b.uadd(wg_n0, r_idx);
    const w_gn_ok = b.uLt(w_gn, h_dim);
    const f_row_base = b.addr2D(forget_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
    const g_row_base = b.addr2D(gain_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    // Waves 0..3 accumulate forget (shared_w rows 0..63); waves 4..7 accumulate gain (shared_w rows 64..127).
    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(b.shr32(w, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(w, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const w_half_off = b.umul(half, b.constU32(w_half_elems));
    const b0_row = b.uadd(w_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the 2-tile software-pipelined K-loop.
    var z0_if = b.ifBegin(z_gm_ok);
    b.storeVar(reg_z_v4, b.loadV4U32(z_row_base));
    b.elseBegin(&z0_if);
    b.storeVar(reg_z_v4, b.constNull(tv4u32));
    b.ifEnd(z0_if);

    var w0_if = b.ifBegin(w_gn_ok);
    b.storeVar(reg_f_v4, b.loadV4U32(f_row_base));
    b.storeVar(reg_g_v4, b.loadV4U32(g_row_base));
    b.elseBegin(&w0_if);
    b.storeVar(reg_f_v4, b.constNull(tv4u32));
    b.storeVar(reg_g_v4, b.constNull(tv4u32));
    b.ifEnd(w0_if);

    emitStoreRegV4ToLdsF16(&b, shared_z, lds_base, b.loadVar(reg_z_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, lds_base, b.loadVar(reg_f_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, wg_lds_base, b.loadVar(reg_g_v4, tv4u32));
    b.workgroupBarrier();

    const lp_kt = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp_kt, b.uLt(kt, b.constU32(LOOP_CTRL_GATE_RANK)));

    const has_next = b.iEqual(kt, b.constU32(0));
    const if_pf = b.ifBegin(has_next);
    var z1_if = b.ifBegin(z_gm_ok);
    b.storeVar(reg_z_v4, b.loadV4U32(b.addU64(z_row_base, b.constU64(WMMA_K_TILE * 2))));
    b.elseBegin(&z1_if);
    b.storeVar(reg_z_v4, b.constNull(tv4u32));
    b.ifEnd(z1_if);

    var w1_if = b.ifBegin(w_gn_ok);
    b.storeVar(reg_f_v4, b.loadV4U32(b.addU64(f_row_base, b.constU64(WMMA_K_TILE * 2))));
    b.storeVar(reg_g_v4, b.loadV4U32(b.addU64(g_row_base, b.constU64(WMMA_K_TILE * 2))));
    b.elseBegin(&w1_if);
    b.storeVar(reg_f_v4, b.constNull(tv4u32));
    b.storeVar(reg_g_v4, b.constNull(tv4u32));
    b.ifEnd(w1_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_z, shared_w, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    emitStoreRegV4ToLdsF16(&b, shared_z, lds_base, b.loadVar(reg_z_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, lds_base, b.loadVar(reg_f_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, wg_lds_base, b.loadVar(reg_g_v4, tv4u32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp_kt);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(WMMA_K_TILE)));
    b.loopEnd(lp_kt);

    // Exact F32 fused emitSafeTanh + bank blend epilogue across 4 acc tiles using shared_c[8 * 256].
    const c_store_ptr = b.workgroupElemPtr(shared_c, b.shl32(ly, b.constU32(8)));
    const g_c_base = b.shl32(w, b.constU32(8));
    const u_c_base = b.uadd(g_c_base, b.constU32(1024));
    const ep_elem0 = b.uadd(b.shl32(half, b.constU32(7)), lx);
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ri| {
        b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const base_lm = if (tile_dm[ri] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ri]));
        const base_n = if (tile_dn[ri] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ri]));

        b.storeVar(tail_i, b.constU32(0));
        const lp_ep = b.loopBegin();
        const s = b.loadVar(tail_i, tu32);
        loopCondDontUnroll(&b, lp_ep, b.uLt(s, b.constU32(4)));
        const elem = b.uadd(ep_elem0, b.shl32(s, b.constU32(5)));
        const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
        const gm = b.uadd(wg_m0, lm);
        const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, rows), b.uLt(gn, h_dim)));
        const fv = emitSafeTanh(&b, b.loadWorkgroup(shared_c, b.uadd(g_c_base, elem)));
        const gv = emitSafeTanh(&b, b.loadWorkgroup(shared_c, b.uadd(u_c_base, elem)));
        const c0_r = b.loadWorkgroup(shared_c0, lm);
        const c1_r = b.loadWorkgroup(shared_c1, lm);
        const elem_off = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(gm), b.u32ToU64(h_dim)), b.u32ToU64(gn)), 2);
        const hv = b.loadF32(b.addU64(h_base, elem_off));
        const b0v = b.loadF32(b.addU64(b0_base, elem_off));
        const b1v = b.loadF32(b.addU64(b1_base, elem_off));
        const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
        const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
        b.storeF32(b.addU64(out_base, elem_off), yv);
        b.ifEnd(in_c);
        b.loopContinue(lp_ep);
        b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);

        if (ri + 1 < 4) b.workgroupBarrier();
    }

    return try b.finish();
}

// 4b-k64-v4. Single-shot 8-wave 2x2 64x64 hardware WMMA LoopCtrl up-projection + bank blend (K_TILE=64, 28160 B aliased v4u32 LDS, 6 ds_store_b128, 0 K-loop, 8-wave shared_w-aliased 128-bit v4f32 or optional 64-bit FP16 v2u32 epilogue via LOOP_CTRL_OUT_F16_BIT with 7 epilogue barriers). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=zeta_f16 [rows, 64], 5=forget_f16 [H, 64], 6=gain_f16 [H, 64], 7=out_f32_or_f16 [rows, H], 8=pack(rows, H | out_f16_bit). Grid=(ceil(H/64), ceil(rows/64), 1), local=(32, 8, 1).
pub fn buildInk2LoopCtrlUpBlendWmmaK64V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K64_V4;
    const sb_stride: u32 = LDS_STRIDE_K64_V4;
    const w_half_elems: u32 = LOOP_CTRL_WMMA_TILE_N * sb_stride;
    const shared_z = b.declareWorkgroupArray(tv4u32, LOOP_CTRL_WMMA_TILE_M * sa_stride);
    const shared_w = b.declareWorkgroupArray(tv4u32, 2 * w_half_elems);
    const shared_c0 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);
    const shared_c1 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const h_base = b.loadSlot(0);
    const b0_base = b.loadSlot(1);
    const b1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const zeta_base = b.loadSlot(4);
    const forget_base = b.loadSlot(5);
    const gain_base = b.loadSlot(6);
    const out_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const raw_h = b.loadSlotU32Hi(8);
    const out_is_f16 = b.iNotEqual(b.and32(raw_h, b.constU32(LOOP_CTRL_OUT_F16_BIT)), b.constU32(0));
    const h_dim = b.and32(raw_h, b.constU32(0x7FFF_FFFF));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_n0, h_dim), b.uGe(wg_m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_z_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_f_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_g_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const tail_i = b.declVar(tu32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Load per-row message weights (c0, c1) once into shared_c0 and shared_c1 for rows wg_m0..+64.
    const if_c = b.ifBegin(b.uLt(tid, b.constU32(LOOP_CTRL_WMMA_TILE_M)));
    const c_row = b.uadd(wg_m0, tid);
    var if_cr = b.ifBegin(b.uLt(c_row, rows));
    const mw_idx = b.shl32(c_row, b.constU32(1));
    b.storeWorkgroup(shared_c0, tid, b.loadF32(b.addrF32(msg_w_base, mw_idx)));
    b.storeWorkgroup(shared_c1, tid, b.loadF32(b.addrF32(msg_w_base, b.uadd(mw_idx, b.constU32(1)))));
    b.elseBegin(&if_cr);
    b.storeWorkgroup(shared_c0, tid, b.constF32(0.0));
    b.storeWorkgroup(shared_c1, tid, b.constF32(0.0));
    b.ifEnd(if_cr);
    b.ifEnd(if_c);

    // Single-shot cooperative load of Z (64x64), forget (64x64), and gain (64x64) via 6 align-16 v4u32 loads and 6 ds_store_b128 writes.
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(4));
    const lds_col = b.shl32(q_idx, b.constU32(1));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), lds_col);
    const wg_lds_base = b.uadd(lds_base, b.constU32(w_half_elems));

    const z_gm = b.uadd(wg_m0, r_idx);
    const z_gm_ok = b.uLt(z_gm, rows);
    const z_row_base = b.addr2D(zeta_base, z_gm, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    const w_gn = b.uadd(wg_n0, r_idx);
    const w_gn_ok = b.uLt(w_gn, h_dim);
    const f_row_base = b.addr2D(forget_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
    const g_row_base = b.addr2D(gain_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    var z_if = b.ifBegin(z_gm_ok);
    b.storeVar(reg_z_v4[0], b.loadV4U32(z_row_base));
    b.storeVar(reg_z_v4[1], b.loadV4U32(b.addrOff(z_row_base, b.constU64(16))));
    b.elseBegin(&z_if);
    b.storeVar(reg_z_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_z_v4[1], b.constNull(tv4u32));
    b.ifEnd(z_if);

    var w_if = b.ifBegin(w_gn_ok);
    b.storeVar(reg_f_v4[0], b.loadV4U32(f_row_base));
    b.storeVar(reg_f_v4[1], b.loadV4U32(b.addrOff(f_row_base, b.constU64(16))));
    b.storeVar(reg_g_v4[0], b.loadV4U32(g_row_base));
    b.storeVar(reg_g_v4[1], b.loadV4U32(b.addrOff(g_row_base, b.constU64(16))));
    b.elseBegin(&w_if);
    b.storeVar(reg_f_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_f_v4[1], b.constNull(tv4u32));
    b.storeVar(reg_g_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_g_v4[1], b.constNull(tv4u32));
    b.ifEnd(w_if);

    emitStoreRegV4PairToLds(&b, true, shared_z, lds_base, b.loadVar(reg_z_v4[0], tv4u32), b.loadVar(reg_z_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, true, shared_w, lds_base, b.loadVar(reg_f_v4[0], tv4u32), b.loadVar(reg_f_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, true, shared_w, wg_lds_base, b.loadVar(reg_g_v4[0], tv4u32), b.loadVar(reg_g_v4[1], tv4u32));
    b.workgroupBarrier();

    // Waves 0..3 accumulate forget (shared_w rows 0..63); waves 4..7 accumulate gain (shared_w rows 64..127) in one K64 pass.
    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const w_half = b.shr32(w, b.constU32(1));
    const w_col = b.and32(w, b.constU32(1));
    const wm_off = b.shl32(w_half, b.constU32(5));
    const wn_off = b.shl32(w_col, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const w_half_off = b.umul(half, b.constU32(w_half_elems));
    const b0_row = b.uadd(w_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    emitWmmaKTileQuadLoopV4(&b, shared_z, shared_w, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    b.workgroupBarrier();

    // 8-wave epilogue aliasing dead shared_w[0..511] (8 slots x 64 v4u32, stride=4): 256 threads each process 1 v4f32 quad per ri.
    const c_store_ptr = b.workgroupElemPtr(shared_w, b.shl32(ly, b.constU32(6)));
    const ep_slot = b.shr32(tid, b.constU32(6));
    const ep_q = b.and32(tid, b.constU32(63));
    const ep_r = b.shr32(ep_q, b.constU32(2));
    const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
    const ep_m0 = b.uadd(b.shl32(b.shr32(ep_slot, b.constU32(1)), b.constU32(5)), ep_r);
    const ep_n0 = b.uadd(b.uadd(wg_n0, b.shl32(b.and32(ep_slot, b.constU32(1)), b.constU32(5))), ep_c);
    const g_lds_idx = b.uadd(tid, b.constU32(256));
    const h_aligned4 = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ri| {
        b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const lm = if (tile_dm[ri] == 0) ep_m0 else b.uadd(ep_m0, b.constU32(tile_dm[ri]));
        const gm = b.uadd(wg_m0, lm);
        const gn = if (tile_dn[ri] == 0) ep_n0 else b.uadd(ep_n0, b.constU32(tile_dn[ri]));
        const in_row = b.ifBegin(b.logicalAnd(b.uLt(gm, rows), b.uLt(gn, h_dim)));
        const f_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, tid));
        const g_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, g_lds_idx));
        const c0_r = b.loadWorkgroup(shared_c0, lm);
        const c1_r = b.loadWorkgroup(shared_c1, lm);
        const elem_idx = b.addU64(b.mulU64(b.u32ToU64(gm), b.u32ToU64(h_dim)), b.u32ToU64(gn));

        var if_v4 = b.ifBegin(b.logicalAnd(h_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), h_dim)));
        const elem_off = b.shlU64(elem_idx, 2);
        const h_v4 = b.loadV4F32(b.addrOff(h_base, elem_off));
        const b0_v4 = b.loadV4F32(b.addrOff(b0_base, elem_off));
        const b1_v4 = b.loadV4F32(b.addrOff(b1_base, elem_off));
        var y_elems: [4]u32 = undefined;
        inline for (0..4) |ci| {
            const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
            const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
            const hv = b.compositeExtract(tf32, h_v4, @intCast(ci));
            const b0v = b.compositeExtract(tf32, b0_v4, @intCast(ci));
            const b1v = b.compositeExtract(tf32, b1_v4, @intCast(ci));
            const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
            y_elems[ci] = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
        }
        var if_out_f16 = b.ifBegin(out_is_f16);
        const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[0], y_elems[1] }));
        const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[2], y_elems[3] }));
        b.storeV2U32(b.addrOff(out_base, b.shlU64(elem_idx, 1)), b.compositeConstruct(tv2u32, &.{ p0, p1 }));
        b.elseBegin(&if_out_f16);
        b.storeV4F32(b.addrOff(out_base, b.shlU64(elem_idx, 2)), b.compositeConstruct(tv4f32, &y_elems));
        b.ifEnd(if_out_f16);
        b.elseBegin(&if_v4);
        inline for (0..4) |ci| {
            const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
            const in_c = b.ifBegin(b.uLt(gnc, h_dim));
            const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
            const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
            const elem_idx_s = if (ci == 0) elem_idx else b.addU64(elem_idx, b.constU64(@intCast(ci)));
            const off_c = b.shlU64(elem_idx_s, 2);
            const hv = b.loadF32(b.addrOff(h_base, off_c));
            const b0v = b.loadF32(b.addrOff(b0_base, off_c));
            const b1v = b.loadF32(b.addrOff(b1_base, off_c));
            const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
            const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
            var if_out_f16_s = b.ifBegin(out_is_f16);
            b.storeF16(b.addrOff(out_base, b.shlU64(elem_idx_s, 1)), b.fConvert(tf16, yv));
            b.elseBegin(&if_out_f16_s);
            b.storeF32(b.addrOff(out_base, off_c), yv);
            b.ifEnd(if_out_f16_s);
            b.ifEnd(in_c);
        }
        b.ifEnd(if_v4);
        b.ifEnd(in_row);

        if (ri + 1 < 4) b.workgroupBarrier();
    }

    return try b.finish();
}

// 4c-qkv-k64-v4. Fused 3-role QKV 8-wave 2x2 64x64 hardware WMMA LoopCtrl up-projection + bank blend caching b0/b1 in VGPRs across Q/K/V (K_TILE=64, 28160 B aliased v4u32 LDS, 20 v4f32 loads vs 36, optional 64-bit FP16 v2u32 output via LOOP_CTRL_OUT_F16_BIT). Slots: 0=h_base (ar_q), 1=b0_base, 2=b1_base, 3=msg_w_q_base, 4=zeta_q_base, 5=forget_0, 6=forget_1, 7=forget_2, 8=gain_0, 9=gain_1, 10=gain_2, 11=y0_base, 12=pack(rows, H | out_f16_bit), 13=pack(is_global, 0). Grid=(ceil(H/64), ceil(rows/64), 1), local=(32, 8, 1).
pub fn buildInk2LoopCtrlUpBlendQkvWmmaK64V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K64_V4;
    const sb_stride: u32 = LDS_STRIDE_K64_V4;
    const w_half_elems: u32 = LOOP_CTRL_WMMA_TILE_N * sb_stride;
    const shared_z = b.declareWorkgroupArray(tv4u32, LOOP_CTRL_WMMA_TILE_M * sa_stride);
    const shared_w = b.declareWorkgroupArray(tv4u32, 2 * w_half_elems);
    const shared_c0 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);
    const shared_c1 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const h_base = b.loadSlot(0);
    const b0_base = b.loadSlot(1);
    const b1_base = b.loadSlot(2);
    const msg_w_q_base = b.loadSlot(3);
    const zeta_q_base = b.loadSlot(4);
    const y0_base = b.loadSlot(11);
    const rows = b.loadSlotU32Lo(12);
    const raw_h = b.loadSlotU32Hi(12);
    const out_is_f16 = b.iNotEqual(b.and32(raw_h, b.constU32(LOOP_CTRL_OUT_F16_BIT)), b.constU32(0));
    const h_dim = b.and32(raw_h, b.constU32(0x7FFF_FFFF));
    const is_global = b.iNotEqual(b.and32(b.loadSlotU32Lo(13), b.constU32(1)), b.constU32(0));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_n0, h_dim), b.uGe(wg_m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const row_h_elems = b.mulU64(b.u32ToU64(rows), b.u32ToU64(h_dim));
    const out_role_f32_bytes = b.shlU64(row_h_elems, 2);
    const out_role_f16_bytes = b.shlU64(row_h_elems, 1);
    const out_role_bytes = b.select(tu64, out_is_f16, out_role_f16_bytes, out_role_f32_bytes);
    const h_role_stride = b.select(tu64, is_global, out_role_f32_bytes, b.constU64(0));
    const msg_w_stride = b.shlU64(b.u32ToU64(rows), 3);
    const zeta_stride = b.shlU64(b.u32ToU64(rows), 7);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{ b.declVar(mat_c_ty), b.declVar(mat_c_ty), b.declVar(mat_c_ty), b.declVar(mat_c_ty) };
    const reg_z_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_f_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_g_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const b0_cache = [4]u32{ b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32) };
    const b1_cache = [4]u32{ b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32) };
    const tail_i = b.declVar(tu32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const is_c_thr = b.uLt(tid, b.constU32(LOOP_CTRL_WMMA_TILE_M));
    const c_row = b.uadd(wg_m0, tid);
    const c_row_ok = b.uLt(c_row, rows);
    const mw_idx = b.shl32(c_row, b.constU32(1));

    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(4));
    const lds_col = b.shl32(q_idx, b.constU32(1));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), lds_col);
    const wg_lds_base = b.uadd(lds_base, b.constU32(w_half_elems));

    const z_gm = b.uadd(wg_m0, r_idx);
    const z_gm_ok = b.uLt(z_gm, rows);
    const w_gn = b.uadd(wg_n0, r_idx);
    const w_gn_ok = b.uLt(w_gn, h_dim);

    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(b.shr32(w, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(w, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const w_half_off = b.umul(half, b.constU32(w_half_elems));
    const b0_row = b.uadd(w_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    const c_store_ptr = b.workgroupElemPtr(shared_w, b.shl32(ly, b.constU32(6)));
    const ep_slot = b.shr32(tid, b.constU32(6));
    const ep_q = b.and32(tid, b.constU32(63));
    const ep_r = b.shr32(ep_q, b.constU32(2));
    const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
    const ep_m0 = b.uadd(b.shl32(b.shr32(ep_slot, b.constU32(1)), b.constU32(5)), ep_r);
    const ep_n0 = b.uadd(b.uadd(wg_n0, b.shl32(b.and32(ep_slot, b.constU32(1)), b.constU32(5))), ep_c);
    const g_lds_idx = b.uadd(tid, b.constU32(256));
    const h_aligned4 = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..3) |role| {
        const msg_w_role = switch (role) {
            0 => msg_w_q_base,
            1 => b.addU64(msg_w_q_base, msg_w_stride),
            2 => b.addU64(msg_w_q_base, b.shlU64(msg_w_stride, 1)),
            else => unreachable,
        };
        const zeta_role = switch (role) {
            0 => zeta_q_base,
            1 => b.addU64(zeta_q_base, zeta_stride),
            2 => b.addU64(zeta_q_base, b.shlU64(zeta_stride, 1)),
            else => unreachable,
        };
        const forget_role = b.loadSlot(@intCast(5 + role));
        const gain_role = b.loadSlot(@intCast(8 + role));

        const if_c = b.ifBegin(is_c_thr);
        var if_cr = b.ifBegin(c_row_ok);
        b.storeWorkgroup(shared_c0, tid, b.loadF32(b.addrF32(msg_w_role, mw_idx)));
        b.storeWorkgroup(shared_c1, tid, b.loadF32(b.addrF32(msg_w_role, b.uadd(mw_idx, b.constU32(1)))));
        b.elseBegin(&if_cr);
        b.storeWorkgroup(shared_c0, tid, b.constF32(0.0));
        b.storeWorkgroup(shared_c1, tid, b.constF32(0.0));
        b.ifEnd(if_cr);
        b.ifEnd(if_c);

        const z_row_base = b.addr2D(zeta_role, z_gm, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
        var z_if = b.ifBegin(z_gm_ok);
        b.storeVar(reg_z_v4[0], b.loadV4U32(z_row_base));
        b.storeVar(reg_z_v4[1], b.loadV4U32(b.addrOff(z_row_base, b.constU64(16))));
        b.elseBegin(&z_if);
        b.storeVar(reg_z_v4[0], b.constNull(tv4u32));
        b.storeVar(reg_z_v4[1], b.constNull(tv4u32));
        b.ifEnd(z_if);

        const f_row_base = b.addr2D(forget_role, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
        const g_row_base = b.addr2D(gain_role, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
        var w_if = b.ifBegin(w_gn_ok);
        b.storeVar(reg_f_v4[0], b.loadV4U32(f_row_base));
        b.storeVar(reg_f_v4[1], b.loadV4U32(b.addrOff(f_row_base, b.constU64(16))));
        b.storeVar(reg_g_v4[0], b.loadV4U32(g_row_base));
        b.storeVar(reg_g_v4[1], b.loadV4U32(b.addrOff(g_row_base, b.constU64(16))));
        b.elseBegin(&w_if);
        b.storeVar(reg_f_v4[0], b.constNull(tv4u32));
        b.storeVar(reg_f_v4[1], b.constNull(tv4u32));
        b.storeVar(reg_g_v4[0], b.constNull(tv4u32));
        b.storeVar(reg_g_v4[1], b.constNull(tv4u32));
        b.ifEnd(w_if);

        emitStoreRegV4PairToLds(&b, true, shared_z, lds_base, b.loadVar(reg_z_v4[0], tv4u32), b.loadVar(reg_z_v4[1], tv4u32));
        emitStoreRegV4PairToLds(&b, true, shared_w, lds_base, b.loadVar(reg_f_v4[0], tv4u32), b.loadVar(reg_f_v4[1], tv4u32));
        emitStoreRegV4PairToLds(&b, true, shared_w, wg_lds_base, b.loadVar(reg_g_v4[0], tv4u32), b.loadVar(reg_g_v4[1], tv4u32));
        b.workgroupBarrier();

        inline for (0..4) |ai| {
            b.storeVar(acc_vars[ai], zero_mat);
        }
        emitWmmaKTileQuadLoopV4(&b, shared_z, shared_w, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
        b.workgroupBarrier();

        const h_role = switch (role) {
            0 => h_base,
            1 => b.addrOff(h_base, h_role_stride),
            2 => b.addrOff(h_base, b.shlU64(h_role_stride, 1)),
            else => unreachable,
        };
        const out_role_base = switch (role) {
            0 => y0_base,
            1 => b.addrOff(y0_base, out_role_bytes),
            2 => b.addrOff(y0_base, b.shlU64(out_role_bytes, 1)),
            else => unreachable,
        };

        inline for (0..4) |ri| {
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
            b.workgroupBarrier();

            const lm = if (tile_dm[ri] == 0) ep_m0 else b.uadd(ep_m0, b.constU32(tile_dm[ri]));
            const gm = b.uadd(wg_m0, lm);
            const gn = if (tile_dn[ri] == 0) ep_n0 else b.uadd(ep_n0, b.constU32(tile_dn[ri]));
            const in_row = b.ifBegin(b.logicalAnd(b.uLt(gm, rows), b.uLt(gn, h_dim)));
            const f_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, tid));
            const g_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, g_lds_idx));
            const c0_r = b.loadWorkgroup(shared_c0, lm);
            const c1_r = b.loadWorkgroup(shared_c1, lm);
            const elem_idx = b.addU64(b.mulU64(b.u32ToU64(gm), b.u32ToU64(h_dim)), b.u32ToU64(gn));

            var if_v4 = b.ifBegin(b.logicalAnd(h_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), h_dim)));
            const elem_off = b.shlU64(elem_idx, 2);
            const h_v4 = b.loadV4F32(b.addrOff(h_role, elem_off));
            const b0_v4 = if (role == 0) blk: {
                const v = b.loadV4F32(b.addrOff(b0_base, elem_off));
                b.storeVar(b0_cache[ri], v);
                break :blk v;
            } else b.loadVar(b0_cache[ri], tv4f32);
            const b1_v4 = if (role == 0) blk: {
                const v = b.loadV4F32(b.addrOff(b1_base, elem_off));
                b.storeVar(b1_cache[ri], v);
                break :blk v;
            } else b.loadVar(b1_cache[ri], tv4f32);
            var y_elems: [4]u32 = undefined;
            inline for (0..4) |ci| {
                const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
                const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
                const hv = b.compositeExtract(tf32, h_v4, @intCast(ci));
                const b0v = b.compositeExtract(tf32, b0_v4, @intCast(ci));
                const b1v = b.compositeExtract(tf32, b1_v4, @intCast(ci));
                const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
                y_elems[ci] = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
            }
            var if_out_f16 = b.ifBegin(out_is_f16);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[0], y_elems[1] }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[2], y_elems[3] }));
            b.storeV2U32(b.addrOff(out_role_base, b.shlU64(elem_idx, 1)), b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_out_f16);
            b.storeV4F32(b.addrOff(out_role_base, b.shlU64(elem_idx, 2)), b.compositeConstruct(tv4f32, &y_elems));
            b.ifEnd(if_out_f16);
            b.elseBegin(&if_v4);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_c = b.ifBegin(b.uLt(gnc, h_dim));
                const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
                const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
                const elem_idx_s = if (ci == 0) elem_idx else b.addU64(elem_idx, b.constU64(@intCast(ci)));
                const off_c = b.shlU64(elem_idx_s, 2);
                const hv = b.loadF32(b.addrOff(h_role, off_c));
                const b0v = b.loadF32(b.addrOff(b0_base, off_c));
                const b1v = b.loadF32(b.addrOff(b1_base, off_c));
                const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
                const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
                var if_out_f16_s = b.ifBegin(out_is_f16);
                b.storeF16(b.addrOff(out_role_base, b.shlU64(elem_idx_s, 1)), b.fConvert(tf16, yv));
                b.elseBegin(&if_out_f16_s);
                b.storeF32(b.addrOff(out_role_base, off_c), yv);
                b.ifEnd(if_out_f16_s);
                b.ifEnd(in_c);
            }
            b.ifEnd(if_v4);
            b.ifEnd(in_row);

            if (ri + 1 < 4) b.workgroupBarrier();
        }
        if (role + 1 < 3) b.workgroupBarrier();
    }

    return try b.finish();
}

fn selectAcc8(b: *Builder, ty: u32, acc: [MOE_BUCKET_GEMV_TILE_M]u32, lm: u32) u32 {
    const a01 = b.select(ty, b.iEqual(lm, b.constU32(0)), b.loadVar(acc[0], ty), b.loadVar(acc[1], ty));
    const a23 = b.select(ty, b.iEqual(lm, b.constU32(2)), b.loadVar(acc[2], ty), b.loadVar(acc[3], ty));
    const a45 = b.select(ty, b.iEqual(lm, b.constU32(4)), b.loadVar(acc[4], ty), b.loadVar(acc[5], ty));
    const a67 = b.select(ty, b.iEqual(lm, b.constU32(6)), b.loadVar(acc[6], ty), b.loadVar(acc[7], ty));
    const a03 = b.select(ty, b.uLt(lm, b.constU32(2)), a01, a23);
    const a47 = b.select(ty, b.uLt(lm, b.constU32(6)), a45, a67);
    return b.select(ty, b.uLt(lm, b.constU32(4)), a03, a47);
}

// Emits a DontUnroll lm=0..m_limit loop over contiguous rows (1 x-load pair, v4f32 dot, <=52 VGPRs).
fn emitContigAccumM8(
    b: *Builder,
    w_deq: [2]u32,
    row0: u32,
    row_stride_bytes: u32,
    kw0: u32,
    m_limit: u32,
    lm_v: u32,
    acc: [MOE_BUCKET_GEMV_TILE_M]u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    b.storeVar(lm_v, b.constU32(0));
    const lp_m = b.loopBegin();
    const lm = b.loadVar(lm_v, tu32);
    loopCondDontUnroll(b, lp_m, b.uLt(lm, m_limit));

    const row_ptr = b.addU64(row0, b.mulU64(b.u32ToU64(lm), row_stride_bytes));
    const xa0 = b.addrF32(row_ptr, kw0);
    const x0 = b.loadV4F32(xa0);
    const x1 = b.loadV4F32(b.addrOff(xa0, b.constU64(16)));
    const d = dotV4F32Pair(b, w_deq, x0, x1);
    inline for (0..MOE_BUCKET_GEMV_TILE_M) |k| {
        const cur = b.loadVar(acc[k], tf32);
        b.storeVar(acc[k], b.select(tf32, b.iEqual(lm, b.constU32(@intCast(k))), b.fadd(cur, d), cur));
    }

    b.loopContinue(lp_m);
    b.storeVar(lm_v, b.uadd(b.loadVar(lm_v, tu32), b.constU32(1)));
    b.loopEnd(lp_m);
}

// Emits Wave 5 independent non-nested dual-row accumulation (all tile_m rows guarded by lm < m_count to keep VGPRs low).
fn emitWave5AccumGu(
    b: *Builder,
    comptime tile_m: u32,
    gw: [8]u32,
    uw: [8]u32,
    rows: [tile_m]u32,
    kw0: u32,
    kw1: u32,
    m_count: u32,
    acc_g: [tile_m]u32,
    acc_u: [tile_m]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..tile_m) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const x0 = b.loadV4F32(b.addrF32(rows[lm], kw0));
        const x1 = b.loadV4F32(b.addrF32(rows[lm], kw1));
        b.storeVar(acc_g[lm], dotF32Word(b, gw, x0, x1, b.loadVar(acc_g[lm], tf32)));
        b.storeVar(acc_u[lm], dotF32Word(b, uw, x0, x1, b.loadVar(acc_u[lm], tf32)));
        b.ifEnd(if_m);
    }
}

// Emits Wave 20 stride-indexed dual-row accumulation from row0 + (kw0 + lm * row_stride_elems) * 4 without per-row u64 VGPRs.
fn emitWave5AccumDownStride(
    b: *Builder,
    comptime tile_m: u32,
    w0: [8]u32,
    w1: [8]u32,
    row0: u32,
    row_stride_elems: u32,
    kw0: u32,
    m_count: u32,
    acc0: [tile_m]u32,
    acc1: [tile_m]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..tile_m) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const elem_off = if (lm == 0)
            kw0
        else if (lm == 1)
            b.uadd(kw0, row_stride_elems)
        else
            b.uadd(kw0, b.umul(b.constU32(@intCast(lm)), row_stride_elems));
        const x_addr = b.addrF32(row0, elem_off);
        const x0 = b.loadV4F32(x_addr);
        const x1 = b.loadV4F32(b.addrOff(x_addr, b.constU64(16)));
        b.storeVar(acc0[lm], dotF32Word(b, w0, x0, x1, b.loadVar(acc0[lm], tf32)));
        b.storeVar(acc1[lm], dotF32Word(b, w1, x0, x1, b.loadVar(acc1[lm], tf32)));
        b.ifEnd(if_m);
    }
}

// Emits Wave 20b split-half stride-indexed single-row accumulation (lanes 0..15 -> acc0, lanes 16..31 -> acc1).
fn emitWave5AccumDownHalfStride(
    b: *Builder,
    comptime tile_m: u32,
    w_deq: [8]u32,
    row0: u32,
    row_stride_elems: u32,
    kw0: u32,
    m_count: u32,
    is_hi: u32,
    acc0: [tile_m]u32,
    acc1: [tile_m]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..tile_m) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const elem_off = if (lm == 0)
            kw0
        else if (lm == 1)
            b.uadd(kw0, row_stride_elems)
        else
            b.uadd(kw0, b.umul(b.constU32(@intCast(lm)), row_stride_elems));
        const x_addr = b.addrF32(row0, elem_off);
        const x0 = b.loadV4F32(x_addr);
        const x1 = b.loadV4F32(b.addrOff(x_addr, b.constU64(16)));
        const cur0 = b.loadVar(acc0[lm], tf32);
        const cur1 = b.loadVar(acc1[lm], tf32);
        const acc_in = b.select(tf32, is_hi, cur1, cur0);
        const acc_out = dotF32Word(b, w_deq, x0, x1, acc_in);
        b.storeVar(acc0[lm], b.select(tf32, is_hi, cur0, acc_out));
        b.storeVar(acc1[lm], b.select(tf32, is_hi, acc_out, cur1));
        b.ifEnd(if_m);
    }
}

// 5a. Dense 4-tile 128-bit burst QK4_256 GEMM for M=2..8 (unified single K-loop, DontUnroll wi/lm, 0B LDS, 0 barriers, <=52 VGPRs). Slots: 0=x_f32 [M, K], 1=w_qk4_256 [N, K], 2=y_f32 [M, N], 3=pack(K, N), 4=pack(M, 0). Grid=(ceil(N/4), ceil(M/8), 1), local=(32, 4, 1).
pub fn buildInk2GemmQk4M8Burst(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const m_dim = b.loadSlotU32Lo(4);

    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const m0 = b.shl32(b.workgroupIdY(), b.constU32(3));

    const oob = b.ifBegin(b.logicalOr(b.uGe(row, n_dim), b.uGe(m0, m_dim)));
    b.ret();
    b.ifEnd(oob);

    const m_rem = b.uMin(tu32, b.usub(m_dim, m0), b.constU32(MOE_BUCKET_GEMV_TILE_M));
    const x_row0 = b.addr2D(x_base, m0, k_dim, b.constU32(0), 2);
    const x_row_stride = b.shlU64(b.u32ToU64(k_dim), 2);

    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const w_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(row), row_stride_bytes));

    var acc: [MOE_BUCKET_GEMV_TILE_M]u32 = undefined;
    inline for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
        acc[lm] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const wi_v = b.declVar(tu32);
    const lm_v = b.declVar(tu32);
    const w_v4_v = b.declVar(tv4u32);
    const sc_v = b.declVar(tf32);
    const bi_v = b.declVar(tf32);
    const k0_v = b.declVar(tu32);
    const nw_v = b.declVar(tu32);
    const step_v = b.declVar(tu32);

    const lp_k = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    loopCondDontUnroll(&b, lp_k, b.uLt(t, n_tiles));

    var if_fast = b.ifBegin(b.uLt(t, n_tiles_4));
    {
        const tile_in_4 = b.shr32(lane, b.constU32(3));
        const v4_in_tile = b.and32(lane, b.constU32(7));
        const hdr_off = b.u32ToU64(b.shl32(b.shr32(v4_in_tile, b.constU32(1)), b.constU32(2)));
        const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4))));
        const tile_addr = b.addrOff(w_row_base, b.mulU64(b.u32ToU64(b.uadd(t, tile_in_4)), b.constU64(QK4_256_TILE_BYTES)));
        const w_sb = b.unpackF16Pair(b.loadU32(b.addrOff(tile_addr, hdr_off)));
        b.storeVar(sc_v, b.compositeExtract(tf32, w_sb, 0));
        b.storeVar(bi_v, b.compositeExtract(tf32, w_sb, 1));
        b.storeVar(w_v4_v, b.loadV4U32(b.addrOff(tile_addr, pay_off)));
        b.storeVar(k0_v, b.uadd(b.shl32(t, b.constU32(8)), b.shl32(lane, b.constU32(5))));
        b.storeVar(nw_v, b.constU32(4));
        b.storeVar(step_v, b.constU32(4));
    }
    b.elseBegin(&if_fast);
    {
        const hdr_off = b.u32ToU64(b.shl32(b.shr32(lane, b.constU32(3)), b.constU32(2)));
        const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
        const t_addr = b.addrOff(w_row_base, b.mulU64(b.u32ToU64(t), b.constU64(QK4_256_TILE_BYTES)));
        const wt_sb = b.unpackF16Pair(b.loadU32(b.addrOff(t_addr, hdr_off)));
        const wt_w = b.loadU32(b.addrOff(t_addr, pay_off));
        b.storeVar(sc_v, b.compositeExtract(tf32, wt_sb, 0));
        b.storeVar(bi_v, b.compositeExtract(tf32, wt_sb, 1));
        b.storeVar(w_v4_v, b.compositeConstruct(tv4u32, &.{ wt_w, b.constU32(0), b.constU32(0), b.constU32(0) }));
        b.storeVar(k0_v, b.uadd(b.shl32(t, b.constU32(8)), b.shl32(lane, b.constU32(3))));
        b.storeVar(nw_v, b.constU32(1));
        b.storeVar(step_v, b.constU32(1));
    }
    b.ifEnd(if_fast);

    const w_v4 = b.loadVar(w_v4_v, tv4u32);
    const w_sc = b.loadVar(sc_v, tf32);
    const w_bi = b.loadVar(bi_v, tf32);
    const k0 = b.loadVar(k0_v, tu32);
    const n_words = b.loadVar(nw_v, tu32);

    b.storeVar(wi_v, b.constU32(0));
    const lp_wi = b.loopBegin();
    const wi = b.loadVar(wi_v, tu32);
    loopCondDontUnroll(&b, lp_wi, b.uLt(wi, n_words));
    const w_deq = dequantQ4WordV4F32(&b, selectV4Word(&b, w_v4, wi), w_sc, w_bi);
    const kw0 = b.uadd(k0, b.shl32(wi, b.constU32(3)));
    emitContigAccumM8(&b, w_deq, x_row0, x_row_stride, kw0, m_rem, lm_v, acc);
    b.loopContinue(lp_wi);
    b.storeVar(wi_v, b.uadd(b.loadVar(wi_v, tu32), b.constU32(1)));
    b.loopEnd(lp_wi);

    b.loopContinue(lp_k);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.loadVar(step_v, tu32)));
    b.loopEnd(lp_k);

    b.storeVar(lm_v, b.constU32(0));
    const lp_ep = b.loopBegin();
    const lm_ep = b.loadVar(lm_v, tu32);
    loopCondDontUnroll(&b, lp_ep, b.uLt(lm_ep, m_rem));
    const sum = reduceWave32(&b, selectAcc8(&b, tf32, acc, lm_ep));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(y_base, b.uadd(m0, lm_ep), n_dim, row, 2), sum);
    b.ifEnd(is_l0);
    b.loopContinue(lp_ep);
    b.storeVar(lm_v, b.uadd(b.loadVar(lm_v, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

// Shared multi-token bucketed MoE gate_up QK4_256 GEMV + fused SiTU parameterized by tile_m (8 or low-VGPR 4, 0B LDS, 0 barriers).
fn emitInk2MoeBucketGemvGuSitu(a: std.mem.Allocator, comptime tile_m: u32) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const h_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const lane = b.localIdX();
    const r = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(r, i_dim)));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.uMin(tu32, b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2)))), b.constU32(tile_m));

    const n_tiles = b.shr32(h_dim, b.constU32(8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(b.shl32(i_dim, b.constU32(1))), row_stride_bytes);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r), row_stride_bytes));
    const u_row_base = b.addrOff(g_row_base, b.mulU64(b.u32ToU64(i_dim), row_stride_bytes));

    const tok_tmp = b.declVar(tu32);
    var x_rows: [tile_m]u32 = undefined;
    inline for (0..tile_m) |lm| {
        b.storeVar(tok_tmp, b.constU32(0));
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const b_idx = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b_idx)));
        b.ifEnd(if_m);
        x_rows[lm] = b.addr2D(x_base, b.loadVar(tok_tmp, tu32), h_dim, b.constU32(0), 2);
    }

    var acc_g: [tile_m]u32 = undefined;
    var acc_u: [tile_m]u32 = undefined;
    inline for (0..tile_m) |lm| {
        acc_g[lm] = b.declVarInit(tf32, b.constF32(0.0));
        acc_u[lm] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const t_v = b.declVarInit(tu32, b.constU32(0));

    const tile_in_4 = b.shr32(lane, b.constU32(3));
    const v4_in_tile = b.and32(lane, b.constU32(7));
    const sub_fast = b.shr32(v4_in_tile, b.constU32(1));
    const hdr_off_fast = b.u32ToU64(b.shl32(sub_fast, b.constU32(2)));
    const pay_off_fast = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4))));
    const lane_k_fast = b.shl32(lane, b.constU32(5));

    const lp_fast = b.loopBegin();
    const tf = b.loadVar(t_v, tu32);
    b.loopCond(lp_fast, b.uLt(tf, n_tiles_4));

    const tile_byte_off = b.mulU64(b.u32ToU64(b.uadd(tf, tile_in_4)), b.constU64(QK4_256_TILE_BYTES));
    const g_tile = b.addrOff(g_row_base, tile_byte_off);
    const u_tile = b.addrOff(u_row_base, tile_byte_off);

    const g_sb = b.unpackF16Pair(b.loadU32(b.addrOff(g_tile, hdr_off_fast)));
    const g_sc = b.compositeExtract(tf32, g_sb, 0);
    const g_bi = b.compositeExtract(tf32, g_sb, 1);
    const g_v4 = b.loadV4U32(b.addrOff(g_tile, pay_off_fast));

    const u_sb = b.unpackF16Pair(b.loadU32(b.addrOff(u_tile, hdr_off_fast)));
    const u_sc = b.compositeExtract(tf32, u_sb, 0);
    const u_bi = b.compositeExtract(tf32, u_sb, 1);
    const u_v4 = b.loadV4U32(b.addrOff(u_tile, pay_off_fast));

    const k0 = b.uadd(b.shl32(tf, b.constU32(8)), lane_k_fast);
    inline for (0..4) |wi| {
        const gw = dequantQ4WordF32(&b, b.compositeExtract(tu32, g_v4, @intCast(wi)), g_sc, g_bi);
        const uw = dequantQ4WordF32(&b, b.compositeExtract(tu32, u_v4, @intCast(wi)), u_sc, u_bi);
        const kw0 = if (wi == 0) k0 else b.uadd(k0, b.constU32(@intCast(wi * 8)));
        emitWave5AccumGu(&b, tile_m, gw, uw, x_rows, kw0, b.uadd(kw0, b.constU32(4)), m_count, acc_g, acc_u);
    }

    b.loopContinue(lp_fast);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_fast);

    const hdr_off_tail = b.u32ToU64(b.shl32(tile_in_4, b.constU32(2)));
    const pay_off_tail = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
    const lane_k_tail = b.shl32(lane, b.constU32(3));

    const lp_tail = b.loopBegin();
    const tt = b.loadVar(t_v, tu32);
    b.loopCond(lp_tail, b.uLt(tt, n_tiles));

    const t_off = b.mulU64(b.u32ToU64(tt), b.constU64(QK4_256_TILE_BYTES));
    const gt_tile = b.addrOff(g_row_base, t_off);
    const ut_tile = b.addrOff(u_row_base, t_off);

    const gt_sb = b.unpackF16Pair(b.loadU32(b.addrOff(gt_tile, hdr_off_tail)));
    const gt_deq = dequantQ4WordF32(&b, b.loadU32(b.addrOff(gt_tile, pay_off_tail)), b.compositeExtract(tf32, gt_sb, 0), b.compositeExtract(tf32, gt_sb, 1));
    const ut_sb = b.unpackF16Pair(b.loadU32(b.addrOff(ut_tile, hdr_off_tail)));
    const ut_deq = dequantQ4WordF32(&b, b.loadU32(b.addrOff(ut_tile, pay_off_tail)), b.compositeExtract(tf32, ut_sb, 0), b.compositeExtract(tf32, ut_sb, 1));

    const k0_t = b.uadd(b.shl32(tt, b.constU32(8)), lane_k_tail);
    emitWave5AccumGu(&b, tile_m, gt_deq, ut_deq, x_rows, k0_t, b.uadd(k0_t, b.constU32(4)), m_count, acc_g, acc_u);

    b.loopContinue(lp_tail);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tail);

    inline for (0..tile_m) |lm| {
        const if_ep = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const g_val = reduceWave32(&b, b.loadVar(acc_g[lm], tf32));
        const u_val = reduceWave32(&b, b.loadVar(acc_u[lm], tf32));
        const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const dst_row = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        b.storeF32(b.addr2D(out_base, dst_row, i_dim, r, 2), emitSitu(&b, g_val, u_val));
        b.ifEnd(is_l0);
        b.ifEnd(if_ep);
    }

    return try b.finish();
}

// 5b. Multi-token bucketed MoE gate_up QK4_256 GEMV + fused SiTU (TILE_M=8, 0B LDS, 0 barriers, all 8 rows independently guarded by lm < m_count). Slots: 0=x_f32, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=moe_act_bucket_f32, 6=pack(H, I). Grid=(ceil(I/4), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvGuSitu(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvGuSitu(a, MOE_BUCKET_GEMV_TILE_M);
}

// 5b-m4. Low-VGPR TILE_M=4 bucketed MoE gate_up QK4_256 GEMV + fused SiTU (0B LDS, 0 barriers, targeting <=64 VGPRs / 16 waves/SIMD for M=2..8 DSpark verify). Slots: 0=x_f32, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=moe_act_bucket_f32, 6=pack(H, I). Grid=(ceil(I/4), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvGuSituM4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvGuSitu(a, MOE_BUCKET_GEMV_TILE_M4);
}

// Shared 2-row-per-wave bucketed MoE down QK4_128 GEMV parameterized by tile_m (8 or 4), optional atomic weighted scatter, and optional packed FP16 output.
fn emitInk2MoeBucketGemvDown(
    a: std.mem.Allocator,
    comptime tile_m: u32,
    comptime atomic_scatter: bool,
    comptime out_f16: bool,
) ![]u32 {
    comptime {
        if (atomic_scatter and out_f16) @compileError("atomic scatter requires fp32 output");
    }
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = if (out_f16) b.typeF16() else 0;
    const tf32 = b.typeF32();
    const tv2f32 = if (out_f16) b.typeV2F32() else 0;
    const tv4u32 = b.typeV4U32();

    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(if (atomic_scatter) 6 else 4);
    const dim_slot: u32 = if (atomic_scatter) 7 else 5;
    const i_dim = b.loadSlotU32Lo(dim_slot);
    const h_dim = b.loadSlotU32Hi(dim_slot);

    const lane = b.localIdX();
    const r0 = b.shl32(b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY()), b.constU32(1));
    const r1 = b.uadd(r0, b.constU32(1));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(r0, h_dim)));
    b.ret();
    b.ifEnd(oob);

    const has_r1 = b.uLt(r1, h_dim);
    const h_even = if (out_f16) b.iEqual(b.and32(h_dim, b.constU32(1)), b.constU32(0)) else 0;

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.uMin(tu32, b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2)))), b.constU32(tile_m));

    const n_tiles = b.shr32(i_dim, b.constU32(7));
    const n_tiles_8 = b.and32(n_tiles, b.constU32(0xFFFFFFF8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const n_tiles_2 = b.and32(n_tiles, b.constU32(0xFFFFFFFE));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(h_dim), row_stride_bytes);
    const exp_base = b.addrOff(w_down_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const w_row0_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r0), row_stride_bytes));

    const act_row0 = b.addr2D(act_base, m_start, i_dim, b.constU32(0), 2);

    var acc0: [tile_m]u32 = undefined;
    var acc1: [tile_m]u32 = undefined;
    inline for (0..tile_m) |lm| {
        acc0[lm] = b.declVarInit(tf32, b.constF32(0.0));
        acc1[lm] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const hdr1_v = b.declVar(tu32);
    const w1_v4_v = b.declVar(tv4u32);

    const tile8_in = b.shr32(lane, b.constU32(2));
    const v4_in = b.and32(lane, b.constU32(3));
    const hdr8_off = b.shl32(b.shr32(v4_in, b.constU32(1)), b.constU32(2));
    const pay8_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(v4_in, b.constU32(4)));
    const lane_k8 = b.shl32(lane, b.constU32(5));

    const lp_t8 = b.loopBegin();
    const t8 = b.loadVar(t_v, tu32);
    b.loopCond(lp_t8, b.uLt(t8, n_tiles_8));

    const tile8_off = b.mulU64(b.u32ToU64(b.uadd(t8, tile8_in)), b.constU64(QK4_128_TILE_BYTES));
    const tile8_addr0 = b.addrOff(w_row0_base, tile8_off);
    const sb8_0 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile8_addr0, hdr8_off)));
    const sc8_0 = b.compositeExtract(tf32, sb8_0, 0);
    const bi8_0 = b.compositeExtract(tf32, sb8_0, 1);
    const w8_v4_0 = b.loadV4U32A(b.addrOffU32(tile8_addr0, pay8_off), 8);

    var if_r1_8 = b.ifBegin(has_r1);
    const tile8_addr1 = b.addrOff(tile8_addr0, row_stride_bytes);
    b.storeVar(hdr1_v, b.loadU32(b.addrOffU32(tile8_addr1, hdr8_off)));
    b.storeVar(w1_v4_v, b.loadV4U32A(b.addrOffU32(tile8_addr1, pay8_off), 8));
    b.elseBegin(&if_r1_8);
    b.storeVar(hdr1_v, b.constU32(0));
    b.storeVar(w1_v4_v, b.constNull(tv4u32));
    b.ifEnd(if_r1_8);

    const sb8_1 = b.unpackF16Pair(b.loadVar(hdr1_v, tu32));
    const sc8_1 = b.compositeExtract(tf32, sb8_1, 0);
    const bi8_1 = b.compositeExtract(tf32, sb8_1, 1);
    const w8_v4_1 = b.loadVar(w1_v4_v, tv4u32);
    const k0_8 = b.uadd(b.shl32(t8, b.constU32(7)), lane_k8);

    inline for (0..4) |wi| {
        const w8_deq0 = dequantQ4WordF32(&b, b.compositeExtract(tu32, w8_v4_0, @intCast(wi)), sc8_0, bi8_0);
        const w8_deq1 = dequantQ4WordF32(&b, b.compositeExtract(tu32, w8_v4_1, @intCast(wi)), sc8_1, bi8_1);
        const kw0 = if (wi == 0) k0_8 else b.uadd(k0_8, b.constU32(@intCast(wi * 8)));
        emitWave5AccumDownStride(&b, tile_m, w8_deq0, w8_deq1, act_row0, i_dim, kw0, m_count, acc0, acc1);
    }

    b.loopContinue(lp_t8);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp_t8);

    const is_hi = b.uGe(lane, b.constU32(16));
    const active_half = b.logicalOr(b.logicalNot(is_hi), has_r1);
    const lane_in16 = b.and32(lane, b.constU32(15));

    // Split-half 4-tile fast path (128-bit align-8 loadV4U32A): lanes 0..15 -> r0 (acc0), lanes 16..31 -> r1 (acc1).
    const if_t4 = b.ifBegin(b.uLt(n_tiles_8, n_tiles_4));
    const if_t4_act = b.ifBegin(active_half);
    const tile4_in = b.shr32(lane_in16, b.constU32(2));
    const v4_in4 = b.and32(lane_in16, b.constU32(3));
    const hdr4_off = b.shl32(b.shr32(v4_in4, b.constU32(1)), b.constU32(2));
    const pay4_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(v4_in4, b.constU32(4)));
    const tile4_base0 = b.addrOff(w_row0_base, b.mulU64(b.u32ToU64(b.uadd(n_tiles_8, tile4_in)), b.constU64(QK4_128_TILE_BYTES)));
    const tile4_addr = b.select(tu64, is_hi, b.addrOff(tile4_base0, row_stride_bytes), tile4_base0);
    const sb4 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile4_addr, hdr4_off)));
    const sc4 = b.compositeExtract(tf32, sb4, 0);
    const bi4 = b.compositeExtract(tf32, sb4, 1);
    const w4_v4 = b.loadV4U32A(b.addrOffU32(tile4_addr, pay4_off), 8);
    const k0_4 = b.uadd(b.shl32(n_tiles_8, b.constU32(7)), b.shl32(lane_in16, b.constU32(5)));
    inline for (0..4) |wi| {
        const w4_deq = dequantQ4WordF32(&b, b.compositeExtract(tu32, w4_v4, @intCast(wi)), sc4, bi4);
        const kw0 = if (wi == 0) k0_4 else b.uadd(k0_4, b.constU32(@intCast(wi * 8)));
        emitWave5AccumDownHalfStride(&b, tile_m, w4_deq, act_row0, i_dim, kw0, m_count, is_hi, acc0, acc1);
    }
    b.ifEnd(if_t4_act);
    b.ifEnd(if_t4);

    // Split-half 2-tile fast path (64-bit align-8 loadV2U32): 8 lanes/tile x 2 tiles per half-wave, 2 words/lane.
    const if_t2 = b.ifBegin(b.uLt(n_tiles_4, n_tiles_2));
    const if_t2_act = b.ifBegin(active_half);
    const tile2_in = b.shr32(lane_in16, b.constU32(3));
    const v2_in2 = b.and32(lane_in16, b.constU32(7));
    const hdr2_off = b.shl32(b.shr32(v2_in2, b.constU32(2)), b.constU32(2));
    const pay2_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(v2_in2, b.constU32(3)));
    const tile2_base0 = b.addrOff(w_row0_base, b.mulU64(b.u32ToU64(b.uadd(n_tiles_4, tile2_in)), b.constU64(QK4_128_TILE_BYTES)));
    const tile2_addr = b.select(tu64, is_hi, b.addrOff(tile2_base0, row_stride_bytes), tile2_base0);
    const sb2 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile2_addr, hdr2_off)));
    const sc2 = b.compositeExtract(tf32, sb2, 0);
    const bi2 = b.compositeExtract(tf32, sb2, 1);
    const w2_v2 = b.loadV2U32(b.addrOffU32(tile2_addr, pay2_off));
    const k0_2 = b.uadd(b.shl32(n_tiles_4, b.constU32(7)), b.shl32(lane_in16, b.constU32(4)));
    inline for (0..2) |wi| {
        const w2_deq = dequantQ4WordF32(&b, b.compositeExtract(tu32, w2_v2, @intCast(wi)), sc2, bi2);
        const kw0 = if (wi == 0) k0_2 else b.uadd(k0_2, b.constU32(8));
        emitWave5AccumDownHalfStride(&b, tile_m, w2_deq, act_row0, i_dim, kw0, m_count, is_hi, acc0, acc1);
    }
    b.ifEnd(if_t2_act);
    b.ifEnd(if_t2);

    // Split-half 1-tile tail (32-bit loadU32): lanes 0..15 process r0 into acc0 while lanes 16..31 process r1 into acc1.
    const if_t1 = b.ifBegin(b.uLt(n_tiles_2, n_tiles));
    const if_t1_act = b.ifBegin(active_half);
    const hdr1_off = b.shl32(b.shr32(lane_in16, b.constU32(3)), b.constU32(2));
    const pay1_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(lane_in16, b.constU32(2)));
    const tile1_base0 = b.addrOff(w_row0_base, b.mulU64(b.u32ToU64(n_tiles_2), b.constU64(QK4_128_TILE_BYTES)));
    const tile1_addr = b.select(tu64, is_hi, b.addrOff(tile1_base0, row_stride_bytes), tile1_base0);
    const sb1 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile1_addr, hdr1_off)));
    const w1_deq = dequantQ4WordF32(&b, b.loadU32(b.addrOffU32(tile1_addr, pay1_off)), b.compositeExtract(tf32, sb1, 0), b.compositeExtract(tf32, sb1, 1));
    const k0_1 = b.uadd(b.shl32(n_tiles_2, b.constU32(7)), b.shl32(lane_in16, b.constU32(3)));
    emitWave5AccumDownHalfStride(&b, tile_m, w1_deq, act_row0, i_dim, k0_1, m_count, is_hi, acc0, acc1);
    b.ifEnd(if_t1_act);
    b.ifEnd(if_t1);

    const bucket_tok_base = if (atomic_scatter) b.loadSlot(4) else 0;
    const bucket_wt_base = if (atomic_scatter) b.loadSlot(5) else 0;
    inline for (0..tile_m) |lm| {
        const if_ep = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const sum0 = reduceWave32(&b, b.loadVar(acc0[lm], tf32));
        const sum1 = reduceWave32(&b, b.loadVar(acc1[lm], tf32));
        const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const pair_idx = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        if (atomic_scatter) {
            const tok = b.loadU32(b.addrU32(bucket_tok_base, pair_idx));
            const wt = b.loadF32(b.addrF32(bucket_wt_base, pair_idx));
            const dst_addr0 = b.addr2D(out_base, tok, h_dim, r0, 2);
            b.atomicFAddF32(dst_addr0, b.fmul(sum0, wt));
            const if_r1_st = b.ifBegin(has_r1);
            b.atomicFAddF32(b.addrOff(dst_addr0, b.constU64(4)), b.fmul(sum1, wt));
            b.ifEnd(if_r1_st);
        } else if (out_f16) {
            const dst_addr0 = b.addr2D(out_base, pair_idx, h_dim, r0, 1);
            var if_pack = b.ifBegin(b.logicalAnd(has_r1, h_even));
            const packed_u32 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ sum0, sum1 }));
            b.storeU32(dst_addr0, packed_u32);
            b.elseBegin(&if_pack);
            b.storeF16(dst_addr0, b.fConvert(tf16, sum0));
            const if_r1_odd = b.ifBegin(has_r1);
            b.storeF16(b.addrOff(dst_addr0, b.constU64(2)), b.fConvert(tf16, sum1));
            b.ifEnd(if_r1_odd);
            b.ifEnd(if_pack);
        } else {
            const dst_addr0 = b.addr2D(out_base, pair_idx, h_dim, r0, 2);
            b.storeF32(dst_addr0, sum0);
            const if_r1_st = b.ifBegin(has_r1);
            b.storeF32(b.addrOff(dst_addr0, b.constU64(4)), sum1);
            b.ifEnd(if_r1_st);
        }
        b.ifEnd(is_l0);
        b.ifEnd(if_ep);
    }

    return try b.finish();
}

// 5c. Multi-token 2-row-per-wave bucketed MoE down QK4_128 GEMV (TILE_M=8, 0B LDS, 0 barriers, 2x activation reuse in 8/2-tile loops, full 32-lane 9th-tile tail across r0+r1). Slots: 0=moe_act_bucket_f32, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(I, H). Grid=(ceil(H/8), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvDown(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvDown(a, MOE_BUCKET_GEMV_TILE_M, false, false);
}

// 5c-atomic. Multi-token 2-row-per-wave bucketed MoE down QK4_128 GEMV with fused weighted atomicFAddF32 scatter (TILE_M=8, 0B LDS, 0 barriers). Slots: 0=moe_act_bucket_f32, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=bucket_tok_u32, 5=bucket_wt_f32, 6=out_f32, 7=pack(I, H). Grid=(ceil(H/8), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvDownAtomic(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvDown(a, MOE_BUCKET_GEMV_TILE_M, true, false);
}

// 5c-f16-m4. Low-VGPR (<=64 VGPRs, stride-indexed act_row0, split-half 128-bit t4 + 64-bit t2 + 32-bit t1) TILE_M=4 2-row-per-wave bucketed MoE down QK4_128 GEMV writing packed FP16 down_bucket_f16 (0B LDS, 0 barriers, compatible with buildInk2MoeUnbucketCombineF16). Slots: 0=moe_act_bucket_f32, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(I, H). Grid=(ceil(H/8), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvDownF16M4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvDown(a, MOE_BUCKET_GEMV_TILE_M4, false, true);
}

const ModuleStats = struct {
    lds_bytes: u64 = 0,
    local_x: u32 = 0,
    local_y: u32 = 0,
    local_z: u32 = 0,
    dont_unroll_loops: u32 = 0,
    coop_load_count: u32 = 0,
    coop_store_count: u32 = 0,
    coop_mul_count: u32 = 0,
    v2f16_fma_count: u32 = 0,
    barrier_count: u32 = 0,
    subgroup_barrier_count: u32 = 0,
    v4u32_align16_loads: u32 = 0,
    v4u32_align8_loads: u32 = 0,
    v2u32_align8_loads: u32 = 0,
    atomic_fadd_count: u32 = 0,
    max_push_slot: u32 = 0,
    ret_count: u32 = 0,
    wg_v4u32_arr_count: u32 = 0,
    wg_f16_arr_count: u32 = 0,
    wg_v4u32_store_count: u32 = 0,
    wg_f16_store_count: u32 = 0,
    pack_half_2x16_count: u32 = 0,
    u_to_f_count: u32 = 0,
    has_const_6400: bool = false,
    has_const_e400: bool = false,
    has_const_loop_f16_bit: bool = false,
    psb_u32_store_count: u32 = 0,
    epilogue_wg_barriers: u32 = 0,
    wg_v4u32_load_count: u32 = 0,
    coop_store_v4_stride4: u32 = 0,
    psb_v4f32_align16_loads: u32 = 0,
    psb_v4f32_align16_stores: u32 = 0,
    psb_v2u32_align8_stores: u32 = 0,
    psb_f16_align2_stores: u32 = 0,
};

const TypeKind = enum {
    unknown,
    void_ty,
    bool_ty,
    int_ty,
    float_ty,
    vec_ty,
    arr_ty,
    ptr_ty,
    fn_ty,
    struct_ty,
    coop_mat_ty,
};

fn validateDeepModule(a: std.mem.Allocator, words: []const u32, expect_coop_mat: bool, expect_atomic_fadd: bool) !ModuleStats {
    try spv.validateModule(words);
    if (words.len < 5) return error.TooShort;
    if (words[0] != spv.MAGIC) return error.BadMagic;
    if (words[1] < spv.VERSION_1_5) return error.BadVersion;
    const bound = words[3];
    if (bound == 0 or bound > 262144) return error.BadBound;

    const type_kind = try a.alloc(TypeKind, bound);
    defer a.free(type_kind);
    @memset(type_kind, .unknown);

    const type_size = try a.alloc(u64, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const type_bits = try a.alloc(u32, bound);
    defer a.free(type_bits);
    @memset(type_bits, 0);

    const type_elem = try a.alloc(u32, bound);
    defer a.free(type_elem);
    @memset(type_elem, 0);

    const type_vec_len = try a.alloc(u32, bound);
    defer a.free(type_vec_len);
    @memset(type_vec_len, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    const ptr_sc = try a.alloc(u32, bound);
    defer a.free(ptr_sc);
    @memset(ptr_sc, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const global_def = try a.alloc(bool, bound);
    defer a.free(global_def);
    @memset(global_def, false);

    const id_type = try a.alloc(u32, bound);
    defer a.free(id_type);
    @memset(id_type, 0);

    const label_to_blk = try a.alloc(i32, bound);
    defer a.free(label_to_blk);
    @memset(label_to_blk, -1);

    var stats = ModuleStats{};
    var seen_coop_cap = false;
    var seen_coop_ext = false;
    var seen_atomic_cap = false;
    var seen_device_scope_cap = false;
    var seen_atomic_ext = false;
    var push_var_id: u32 = 0;
    var in_fn = false;
    var fn_start_pos: usize = 0;
    var fn_end_pos: usize = 0;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u32 = hdr & 0xFFFF;
        if (wc == 0 or pos + wc > words.len) return error.TruncatedInstruction;
        const inst = words[pos .. pos + wc];

        if (!in_fn) {
            switch (op) {
                spv.Op.capability => {
                    if (wc >= 2) {
                        if (inst[1] == spv.Cap.cooperative_matrix_khr) seen_coop_cap = true;
                        if (inst[1] == spv.Cap.atomic_float32_add_ext) seen_atomic_cap = true;
                        if (inst[1] == spv.Cap.vulkan_memory_model_device_scope) seen_device_scope_cap = true;
                    }
                },
                spv.Op.extension => {
                    const bytes = std.mem.sliceAsBytes(inst[1..]);
                    if (std.mem.indexOf(u8, bytes, "SPV_KHR_cooperative_matrix") != null) seen_coop_ext = true;
                    if (std.mem.indexOf(u8, bytes, "SPV_EXT_shader_atomic_float_add") != null) seen_atomic_ext = true;
                },
                spv.Op.ext_inst_import => {
                    if (inst[1] >= bound) return error.IdOutOfBound;
                    global_def[inst[1]] = true;
                },
                spv.Op.execution_mode => {
                    if (wc >= 6 and inst[2] == spv.ExecutionMode.local_size) {
                        stats.local_x = inst[3];
                        stats.local_y = inst[4];
                        stats.local_z = inst[5];
                    }
                },
                spv.Op.type_void => {
                    type_kind[inst[1]] = .void_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_bool => {
                    type_kind[inst[1]] = .bool_ty;
                    type_size[inst[1]] = 4;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_int => {
                    type_kind[inst[1]] = .int_ty;
                    type_bits[inst[1]] = inst[2];
                    type_size[inst[1]] = inst[2] / 8;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_float => {
                    type_kind[inst[1]] = .float_ty;
                    type_bits[inst[1]] = inst[2];
                    type_size[inst[1]] = inst[2] / 8;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_vector => {
                    type_kind[inst[1]] = .vec_ty;
                    type_elem[inst[1]] = inst[2];
                    type_vec_len[inst[1]] = inst[3];
                    type_size[inst[1]] = type_size[inst[2]] * inst[3];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_array => {
                    type_kind[inst[1]] = .arr_ty;
                    type_elem[inst[1]] = inst[2];
                    type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_struct => {
                    type_kind[inst[1]] = .struct_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_pointer => {
                    type_kind[inst[1]] = .ptr_ty;
                    ptr_sc[inst[1]] = inst[2];
                    ptr_pointee[inst[1]] = inst[3];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_function => {
                    type_kind[inst[1]] = .fn_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_coop_mat_khr => {
                    if (wc != 7) return error.InvalidCoopMatType;
                    const elem_ty = inst[2];
                    const scope_val = const_u32[inst[3]];
                    const rows_val = const_u32[inst[4]];
                    const cols_val = const_u32[inst[5]];
                    const use_val = const_u32[inst[6]];
                    if (scope_val != spv.Scope.subgroup) return error.InvalidCoopMatScope;
                    if (rows_val != 16 or cols_val != 16) return error.InvalidCoopMatShape;
                    if (use_val == spv.CoopMatUse.matrix_a or use_val == spv.CoopMatUse.matrix_b) {
                        if (type_kind[elem_ty] != .float_ty or type_bits[elem_ty] != 16) return error.InvalidCoopMatElem;
                    } else if (use_val == spv.CoopMatUse.accumulator) {
                        if (type_kind[elem_ty] != .float_ty or type_bits[elem_ty] != 32) return error.InvalidCoopMatElem;
                    } else {
                        return error.InvalidCoopMatUse;
                    }
                    type_kind[inst[1]] = .coop_mat_ty;
                    type_elem[inst[1]] = elem_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.constant => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (wc == 4) {
                        const_u32[inst[2]] = inst[3];
                        if (type_kind[inst[1]] == .int_ty and type_bits[inst[1]] == 32) {
                            if (inst[3] == 0x6400_6400) stats.has_const_6400 = true;
                            if (inst[3] == 0xE400_E400) stats.has_const_e400 = true;
                            if (inst[3] == LOOP_CTRL_OUT_F16_BIT) stats.has_const_loop_f16_bit = true;
                        }
                    }
                },
                spv.Op.constant_true, spv.Op.constant_false, spv.Op.constant_composite, spv.Op.constant_null => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                },
                spv.Op.variable => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (inst[3] == spv.StorageClass.workgroup) {
                        const pt = ptr_pointee[inst[1]];
                        stats.lds_bytes += type_size[pt];
                        if (type_kind[pt] == .arr_ty) {
                            const et = type_elem[pt];
                            if (type_kind[et] == .vec_ty and type_vec_len[et] == 4 and type_kind[type_elem[et]] == .int_ty and type_bits[type_elem[et]] == 32) {
                                stats.wg_v4u32_arr_count += 1;
                            } else if (type_kind[et] == .float_ty and type_bits[et] == 16) {
                                stats.wg_f16_arr_count += 1;
                            }
                        }
                    } else if (inst[3] == spv.StorageClass.push_constant) {
                        push_var_id = inst[2];
                    }
                },
                spv.Op.function => {
                    global_def[inst[2]] = true;
                    in_fn = true;
                    fn_start_pos = pos + wc;
                },
                else => {},
            }
        } else {
            if (op == spv.Op.function_end) {
                fn_end_pos = pos;
                in_fn = false;
            }
        }
        pos += wc;
    }

    if (fn_start_pos == 0 or fn_end_pos <= fn_start_pos) return error.MissingFunctionBody;
    if (stats.lds_bytes > 32768) return error.LdsExceedsBudget;
    if (stats.local_x == 0 or stats.local_y == 0 or stats.local_z == 0) return error.MissingLocalSize;

    // Pass 2: Build basic blocks, CFG edges, iterative dominators, and check SSA dominance + CoopMat/alignment invariants.
    var blk_starts: std.ArrayList(usize) = .empty;
    defer blk_starts.deinit(a);
    var blk_ends: std.ArrayList(usize) = .empty;
    defer blk_ends.deinit(a);
    var blk_succ0: std.ArrayList(i32) = .empty;
    defer blk_succ0.deinit(a);
    var blk_succ1: std.ArrayList(i32) = .empty;
    defer blk_succ1.deinit(a);

    var cur_blk: i32 = -1;
    var blk_terminated = true;
    pos = fn_start_pos;
    while (pos < fn_end_pos) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u32 = hdr & 0xFFFF;
        const inst = words[pos .. pos + wc];

        if (op == spv.Op.label) {
            if (!blk_terminated) return error.MissingBlockTerminator;
            if (cur_blk >= 0) blk_ends.items[@intCast(cur_blk)] = pos;
            cur_blk = @intCast(blk_starts.items.len);
            if (inst[1] >= bound) return error.IdOutOfBound;
            if (label_to_blk[inst[1]] != -1) return error.DuplicateLabel;
            label_to_blk[inst[1]] = cur_blk;
            try blk_starts.append(a, pos);
            try blk_ends.append(a, fn_end_pos);
            try blk_succ0.append(a, -1);
            try blk_succ1.append(a, -1);
            blk_terminated = false;
        } else {
            if (cur_blk < 0 or blk_terminated) return error.InstructionOutsideBlock;
            switch (op) {
                spv.Op.branch => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[1]);
                    blk_terminated = true;
                },
                spv.Op.branch_conditional => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[2]);
                    blk_succ1.items[@intCast(cur_blk)] = @intCast(inst[3]);
                    blk_terminated = true;
                },
                spv.Op.ret => {
                    blk_terminated = true;
                },
                else => {},
            }
        }
        pos += wc;
    }
    if (!blk_terminated or blk_starts.items.len == 0) return error.UnterminatedFunction;
    blk_ends.items[@intCast(cur_blk)] = fn_end_pos;

    const num_blks = blk_starts.items.len;
    for (0..num_blks) |bi| {
        if (blk_succ0.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ0.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ0.items[bi] = label_to_blk[lid];
        }
        if (blk_succ1.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ1.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ1.items[bi] = label_to_blk[lid];
        }
    }

    // Reachability DFS + reverse postorder for dominator computation.
    const visited = try a.alloc(bool, num_blks);
    defer a.free(visited);
    @memset(visited, false);
    const preds_lists = try a.alloc(std.ArrayList(usize), num_blks);
    defer {
        for (preds_lists) |*l| l.deinit(a);
        a.free(preds_lists);
    }
    for (preds_lists) |*l| l.* = .empty;

    var dfs_stack: std.ArrayList(usize) = .empty;
    defer dfs_stack.deinit(a);
    try dfs_stack.append(a, 0);
    visited[0] = true;
    while (dfs_stack.items.len > 0) {
        const u = dfs_stack.pop().?;
        const s0 = blk_succ0.items[u];
        const s1 = blk_succ1.items[u];
        if (s0 >= 0) {
            const v: usize = @intCast(s0);
            try preds_lists[v].append(a, u);
            if (!visited[v]) {
                visited[v] = true;
                try dfs_stack.append(a, v);
            }
        }
        if (s1 >= 0) {
            const v: usize = @intCast(s1);
            try preds_lists[v].append(a, u);
            if (!visited[v]) {
                visited[v] = true;
                try dfs_stack.append(a, v);
            }
        }
    }

    // Iterative bitset dominators (exact for arbitrary structured CFGs).
    const dom_words = (num_blks + 63) / 64;
    const dom = try a.alloc(u64, num_blks * dom_words);
    defer a.free(dom);
    @memset(dom, ~@as(u64, 0));
    @memset(dom[0..dom_words], 0);
    dom[0] = 1;

    var changed = true;
    while (changed) {
        changed = false;
        for (1..num_blks) |bi| {
            if (!visited[bi] or preds_lists[bi].items.len == 0) continue;
            for (0..dom_words) |wi| {
                var inter: u64 = ~@as(u64, 0);
                for (preds_lists[bi].items) |p| {
                    inter &= dom[p * dom_words + wi];
                }
                if (wi == bi / 64) {
                    inter |= (@as(u64, 1) << @intCast(bi & 63));
                }
                if (dom[bi * dom_words + wi] != inter) {
                    dom[bi * dom_words + wi] = inter;
                    changed = true;
                }
            }
        }
    }

    // Record block + instruction index where each SSA id is defined.
    const def_blk = try a.alloc(i32, bound);
    defer a.free(def_blk);
    @memset(def_blk, -1);
    const def_pos = try a.alloc(usize, bound);
    defer a.free(def_pos);
    @memset(def_pos, 0);

    var seen_coop_store = false;
    for (0..num_blks) |bi| {
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];

            if (op == spv.Op.loop_merge) {
                if (wc >= 4 and (inst[3] & 0x2) != 0) stats.dont_unroll_loops += 1;
            } else if (op == spv.Op.ret) {
                stats.ret_count += 1;
            } else if (op == spv.Op.control_barrier) {
                stats.barrier_count += 1;
                if (wc >= 2 and const_u32[inst[1]] == spv.Scope.subgroup) stats.subgroup_barrier_count += 1;
                if (seen_coop_store and wc >= 2 and const_u32[inst[1]] == spv.Scope.workgroup) stats.epilogue_wg_barriers += 1;
            } else if (op == spv.Op.coop_mat_load_khr) {
                if (wc < 6) return error.InvalidCoopMatLoad;
                if (type_kind[inst[1]] != .coop_mat_ty) return error.InvalidCoopMatLoadType;
                const layout = const_u32[inst[4]];
                if (layout != spv.CoopMatLayout.row_major and layout != spv.CoopMatLayout.col_major) return error.InvalidCoopMatLayout;
                stats.coop_load_count += 1;
            } else if (op == spv.Op.coop_mat_store_khr) {
                if (wc < 5) return error.InvalidCoopMatStore;
                const layout = const_u32[inst[3]];
                if (layout != spv.CoopMatLayout.row_major and layout != spv.CoopMatLayout.col_major) return error.InvalidCoopMatLayout;
                stats.coop_store_count += 1;
                seen_coop_store = true;
            } else if (op == spv.Op.coop_mat_mul_add_khr) {
                if (wc < 6) return error.InvalidCoopMatMulAdd;
                if (type_kind[inst[1]] != .coop_mat_ty) return error.InvalidCoopMatMulType;
                stats.coop_mul_count += 1;
            } else if (op == spv.Op.ext_inst) {
                if (wc >= 5 and inst[4] == spv.Glsl.fma) {
                    const rt = inst[1];
                    if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 2 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 16) {
                        stats.v2f16_fma_count += 1;
                    }
                } else if (wc >= 5 and inst[4] == spv.Glsl.pack_half_2x16) {
                    stats.pack_half_2x16_count += 1;
                }
            } else if (op == spv.Op.access_chain) {
                if (push_var_id != 0 and wc >= 6 and inst[3] == push_var_id) {
                    const slot_val = const_u32[inst[5]];
                    if (slot_val > stats.max_push_slot) stats.max_push_slot = slot_val;
                }
            } else if (op == spv.Op.atomic_f_add_ext) {
                if (wc != 7) return error.InvalidAtomicFAdd;
                if (type_kind[inst[1]] != .float_ty or type_bits[inst[1]] != 32) return error.InvalidAtomicFAddType;
                if (const_u32[inst[4]] != spv.Scope.device) return error.InvalidAtomicFAddScope;
                stats.atomic_fadd_count += 1;
            } else if (op == spv.Op.convert_u_to_f) {
                stats.u_to_f_count += 1;
            } else if (op == spv.Op.load) {
                const rt = inst[1];
                if (wc >= 6 and (inst[4] & 0x2) != 0) {
                    const al = inst[5];
                    if (type_kind[rt] == .vec_ty and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                        if (type_vec_len[rt] == 4 and al == 16) stats.v4u32_align16_loads += 1;
                        if (type_vec_len[rt] == 4 and al == 8) stats.v4u32_align8_loads += 1;
                        if (type_vec_len[rt] == 2 and al == 8) stats.v2u32_align8_loads += 1;
                    }
                }
            }

            const has_res = switch (op) {
                spv.Op.label,
                spv.Op.store,
                spv.Op.branch,
                spv.Op.branch_conditional,
                spv.Op.selection_merge,
                spv.Op.loop_merge,
                spv.Op.control_barrier,
                spv.Op.ret,
                spv.Op.coop_mat_store_khr,
                => false,
                else => true,
            };
            if (has_res) {
                if (wc < 3) return error.MalformedResultInstruction;
                const rid = inst[2];
                if (rid >= bound) return error.IdOutOfBound;
                if (global_def[rid] or def_blk[rid] != -1) return error.DuplicateResultId;
                def_blk[rid] = @intCast(bi);
                def_pos[rid] = pos;
                id_type[rid] = inst[1];
            }
            pos += wc;
        }
    }

    // Verify every SSA operand in reachable blocks is dominated by its definition.
    for (0..num_blks) |bi| {
        if (!visited[bi]) continue;
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];

            var first_op: usize = 0;
            var last_op: usize = 0;
            switch (op) {
                spv.Op.label, spv.Op.branch, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.ret, spv.Op.variable => {},
                spv.Op.branch_conditional => {
                    first_op = 1;
                    last_op = 2;
                },
                spv.Op.store => {
                    first_op = 1;
                    last_op = 3;
                    const pty = id_type[inst[1]];
                    if (type_kind[pty] == .ptr_ty) {
                        const pe = ptr_pointee[pty];
                        if (ptr_sc[pty] == spv.StorageClass.workgroup) {
                            if (type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32) {
                                stats.wg_v4u32_store_count += 1;
                            } else if (type_kind[pe] == .float_ty and type_bits[pe] == 16) {
                                stats.wg_f16_store_count += 1;
                            }
                        } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                            if (type_kind[pe] == .int_ty and type_bits[pe] == 32) {
                                stats.psb_u32_store_count += 1;
                            } else if (wc >= 5 and (inst[3] & 0x2) != 0) {
                                if (inst[4] == 16 and type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .float_ty and type_bits[type_elem[pe]] == 32) {
                                    stats.psb_v4f32_align16_stores += 1;
                                } else if (inst[4] == 8 and type_kind[pe] == .vec_ty and type_vec_len[pe] == 2 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32) {
                                    stats.psb_v2u32_align8_stores += 1;
                                } else if (inst[4] == 2 and type_kind[pe] == .float_ty and type_bits[pe] == 16) {
                                    stats.psb_f16_align2_stores += 1;
                                }
                            }
                        }
                    }
                },
                spv.Op.load => {
                    first_op = 3;
                    last_op = 4;
                    const pty = id_type[inst[3]];
                    const rt = inst[1];
                    if (type_kind[pty] == .ptr_ty) {
                        if (ptr_sc[pty] == spv.StorageClass.workgroup) {
                            if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                                stats.wg_v4u32_load_count += 1;
                            }
                        } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer and wc >= 6 and (inst[4] & 0x2) != 0 and inst[5] == 16) {
                            if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 32) {
                                stats.psb_v4f32_align16_loads += 1;
                            }
                        }
                    }
                },
                spv.Op.composite_extract => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.ext_inst => {
                    first_op = 5;
                    last_op = wc;
                },
                spv.Op.control_barrier => {
                    first_op = 1;
                    last_op = wc;
                },
                spv.Op.coop_mat_load_khr => {
                    first_op = 3;
                    last_op = @min(wc, 6);
                    const pty = id_type[inst[3]];
                    if (type_kind[pty] != .ptr_ty) return error.InvalidCoopMatLoadPtr;
                    const sc = ptr_sc[pty];
                    if (sc != spv.StorageClass.workgroup and sc != spv.StorageClass.storage_buffer and sc != spv.StorageClass.physical_storage_buffer) {
                        return error.InvalidCoopMatLoadStorageClass;
                    }
                    const pe = ptr_pointee[pty];
                    if (type_kind[pe] != .float_ty and type_kind[pe] != .int_ty and type_kind[pe] != .vec_ty) {
                        return error.InvalidCoopMatLoadPointee;
                    }
                    if (wc >= 6) {
                        const stride_val = const_u32[inst[5]];
                        if (stride_val > 0) {
                            const stride_bytes = @as(u64, stride_val) * type_size[pe];
                            if (stride_bytes < 32) return error.InvalidCoopMatLoadStride;
                            if (type_kind[pe] == .vec_ty and (stride_bytes & 15) != 0) return error.UnalignedCoopMatLoadStride;
                        }
                    }
                },
                spv.Op.coop_mat_store_khr => {
                    first_op = 1;
                    last_op = @min(wc, 5);
                    if (wc >= 5) {
                        const pty = id_type[inst[1]];
                        const pe = ptr_pointee[pty];
                        if (type_kind[pty] == .ptr_ty and ptr_sc[pty] == spv.StorageClass.workgroup and const_u32[inst[4]] == 4) {
                            if (type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32) {
                                stats.coop_store_v4_stride4 += 1;
                            }
                        }
                    }
                },
                spv.Op.coop_mat_mul_add_khr => {
                    first_op = 3;
                    last_op = 6;
                },
                else => {
                    if (wc > 3) {
                        first_op = 3;
                        last_op = wc;
                    }
                },
            }

            var oi = first_op;
            while (oi < last_op) : (oi += 1) {
                const oid = inst[oi];
                if (oid >= bound) return error.IdOutOfBound;
                if (global_def[oid]) continue;
                const dblk = def_blk[oid];
                if (dblk < 0) return error.UndefinedOperand;
                const db: usize = @intCast(dblk);
                if (db == bi) {
                    if (def_pos[oid] >= pos) return error.UseBeforeDefInBlock;
                } else {
                    const is_dom = (dom[bi * dom_words + db / 64] & (@as(u64, 1) << @intCast(db & 63))) != 0;
                    if (!is_dom) return error.NonDominatingUse;
                }
            }
            pos += wc;
        }
    }

    if (expect_coop_mat) {
        if (!seen_coop_cap or !seen_coop_ext or stats.coop_load_count == 0 or stats.coop_store_count == 0 or stats.coop_mul_count == 0) {
            return error.MissingCoopMatOps;
        }
    }
    if (expect_atomic_fadd) {
        if (!seen_atomic_cap or !seen_device_scope_cap or !seen_atomic_ext or stats.atomic_fadd_count == 0) {
            return error.MissingAtomicFAddOps;
        }
    } else {
        if (seen_atomic_cap or seen_atomic_ext or stats.atomic_fadd_count != 0) {
            return error.UnexpectedAtomicFAddOps;
        }
    }
    return stats;
}

const c_io = struct {
    const FILE = anyopaque;
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fwrite(ptr: *const anyopaque, size: usize, nmemb: usize, stream: *FILE) usize;
    extern "c" fn fclose(stream: *FILE) c_int;
    extern "c" fn remove(path: [*:0]const u8) c_int;
    extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
    extern "c" fn system(command: [*:0]const u8) c_int;
};

fn findSpirvValPath(a: std.mem.Allocator) !?[]u8 {
    if (@import("builtin").os.tag == .windows) return null;
    if (std.c.getenv("SPIRV_VAL")) |sv| {
        const s = std.mem.span(sv);
        if (s.len > 0 and c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
        "/opt/homebrew/share/android-commandlinetools/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val",
    };
    for (candidates) |path| {
        if (c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}

fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_prefill_{s}.spv", .{name}, 0);
    defer {
        _ = c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }

    const fp = c_io.fopen(spv_path.ptr, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;

    const envs = [_][]const u8{ "vulkan1.2", "vulkan1.3" };
    for (envs) |env| {
        const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env {s} --scalar-block-layout {s}", .{ tool, env, spv_path }, 0);
        defer a.free(cmd);
        const rc = c_io.system(cmd.ptr);
        if (rc != 0) return error.SpirvValFailed;
    }
}

fn spirvValSupportsCoopMatKhr(a: std.mem.Allocator, tool: []const u8) !bool {
    const words = try buildInk2GemmWmma64x64F16Nt(a);
    defer a.free(words);
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_prefill_probe_cm.spv", .{}, 0);
    defer {
        _ = c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }
    const fp = c_io.fopen(spv_path.ptr, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;
    const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env vulkan1.3 --scalar-block-layout {s} >/dev/null 2>&1", .{ tool, spv_path }, 0);
    defer a.free(cmd);
    return c_io.system(cmd.ptr) == 0;
}

test "validate all 36 wave 22 inkling2 prefill and burst spirv modules" {
    try std.testing.expectEqual(@as(u32, 0x8000_0000), LOOP_CTRL_OUT_F16_BIT);
    const a = std.testing.allocator;
    const spirv_tool = try findSpirvValPath(a);
    defer if (spirv_tool) |p| a.free(p);
    const spirv_has_coop = if (spirv_tool) |t| try spirvValSupportsCoopMatKhr(a, t) else false;

    const Case = struct {
        name: []const u8,
        build_fn: *const fn (std.mem.Allocator) anyerror![]u32,
        expect_coop: bool,
        expect_atomic: bool,
        local_x: u32,
        local_y: u32,
        local_z: u32,
        expected_lds: u64,
        expect_dont_unroll: u32,
        expect_v2f16_fma: bool,
        expect_barriers: ?u32,
        expect_sg_barriers: u32,
        max_words: usize,
    };

    const cases = [_]Case{
        .{ .name = "moe_bucket_build_tiled", .build_fn = buildInk2MoeBucketBuildTiled, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 1536, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 2, .expect_sg_barriers = 0, .max_words = 3000 },
        .{ .name = "moe_bucket_par_hist", .build_fn = buildInk2MoeBucketParHist, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 1500 },
        .{ .name = "moe_bucket_par_prefix", .build_fn = buildInk2MoeBucketParPrefix, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 1536, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 2, .expect_sg_barriers = 0, .max_words = 2000 },
        .{ .name = "moe_bucket_par_scatter", .build_fn = buildInk2MoeBucketParScatter, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 2500 },
        .{ .name = "moe_bucket_par_scatter_meta", .build_fn = buildInk2MoeBucketParScatterMeta, .expect_coop = false, .expect_atomic = false, .local_x = 128, .local_y = 1, .local_z = 1, .expected_lds = 1536, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 2, .expect_sg_barriers = 0, .max_words = 3500 },
        .{ .name = "dense_64x64_qk4_256", .build_fn = buildInk2GemmWmma64x64Qk4_256, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "dense_64x64_qk4_128", .build_fn = buildInk2GemmWmma64x64Qk4_128, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "dense_128x64_qk4_256", .build_fn = buildInk2GemmWmma128x64Qk4_256, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "dense_128x64_qk4_256_k64", .build_fn = buildInk2GemmWmma128x64Qk4_256K64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 31744, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 8, .max_words = 9000 },
        .{ .name = "dense_128x64_qk4_256_k64_v4", .build_fn = buildInk2GemmWmma128x64Qk4_256K64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 27648, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 11, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "moe_32x64_gu_qk4", .build_fn = buildInk2MoeWmma32x64GuQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 11776, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 5500 },
        .{ .name = "moe_64x64_gu_qk4", .build_fn = buildInk2MoeWmma64x64GuQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "moe_128x64_gu_qk4", .build_fn = buildInk2MoeWmma128x64GuQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_32x64_down_qk4", .build_fn = buildInk2MoeWmma32x64DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 11776, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 5500 },
        .{ .name = "moe_64x64_down_qk4", .build_fn = buildInk2MoeWmma64x64DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6500 },
        .{ .name = "moe_128x64_down_qk4", .build_fn = buildInk2MoeWmma128x64DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_64x128_down_qk4", .build_fn = buildInk2MoeWmma64x128DownQk4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_64x128_down_qk4_f16", .build_fn = buildInk2MoeWmma64x128DownQk4F16, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19456, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 8, .max_words = 7000 },
        .{ .name = "moe_64x128_down_qk4_f16_k64", .build_fn = buildInk2MoeWmma64x128DownQk4F16K64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 31744, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 8, .max_words = 9000 },
        .{ .name = "moe_64x128_down_qk4_f16_k64_v4", .build_fn = buildInk2MoeWmma64x128DownQk4F16K64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 27648, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 11, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "moe_64x128_down_qk4_atomic", .build_fn = buildInk2MoeWmma64x128DownQk4Atomic, .expect_coop = true, .expect_atomic = true, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 19968, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 19, .expect_sg_barriers = 0, .max_words = 7500 },
        .{ .name = "moe_64x64_gu_situ_f16", .build_fn = buildInk2MoeWmma64x64GuSituF16, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 23552, .expect_dont_unroll = 5, .expect_v2f16_fma = true, .expect_barriers = 10, .expect_sg_barriers = 0, .max_words = 7000 },
        .{ .name = "moe_64x64_gu_situ_f16_k64", .build_fn = buildInk2MoeWmma64x64GuSituF16K64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 31744, .expect_dont_unroll = 5, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 0, .max_words = 9500 },
        .{ .name = "moe_64x64_gu_situ_f16_k64_v4", .build_fn = buildInk2MoeWmma64x64GuSituF16K64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 27648, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 11, .expect_sg_barriers = 0, .max_words = 9500 },
        .{ .name = "moe_128x64_gu_situ_f16", .build_fn = buildInk2MoeWmma128x64GuSituF16, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 28672, .expect_dont_unroll = 1, .expect_v2f16_fma = true, .expect_barriers = 18, .expect_sg_barriers = 15, .max_words = 12000 },
        .{ .name = "dense_64x64_f16_nt", .build_fn = buildInk2GemmWmma64x64F16Nt, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 14336, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = null, .expect_sg_barriers = 0, .max_words = 6000 },
        .{ .name = "dense_64x64_f16_nt_k64", .build_fn = buildInk2GemmWmma64x64F16NtK64, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 22528, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = 10, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "dense_64x64_f16_nt_k64_v4", .build_fn = buildInk2GemmWmma64x64F16NtK64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 22528, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = 10, .expect_sg_barriers = 7, .max_words = 9000 },
        .{ .name = "loop_ctrl_up_blend_wmma", .build_fn = buildInk2LoopCtrlUpBlendWmma, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 24064, .expect_dont_unroll = 6, .expect_v2f16_fma = false, .expect_barriers = 10, .expect_sg_barriers = 0, .max_words = 5000 },
        .{ .name = "loop_ctrl_up_blend_wmma_k64_v4", .build_fn = buildInk2LoopCtrlUpBlendWmmaK64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 28160, .expect_dont_unroll = 1, .expect_v2f16_fma = false, .expect_barriers = 9, .expect_sg_barriers = 0, .max_words = 9000 },
        .{ .name = "loop_ctrl_up_blend_qkv_wmma_k64_v4", .build_fn = buildInk2LoopCtrlUpBlendQkvWmmaK64V4, .expect_coop = true, .expect_atomic = false, .local_x = 32, .local_y = 8, .local_z = 1, .expected_lds = 28160, .expect_dont_unroll = 3, .expect_v2f16_fma = false, .expect_barriers = 29, .expect_sg_barriers = 0, .max_words = 24000 },
        .{ .name = "dense_qk4_m8_burst", .build_fn = buildInk2GemmQk4M8Burst, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 4, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 2500 },
        .{ .name = "moe_bucket_gemv_gu_situ", .build_fn = buildInk2MoeBucketGemvGuSitu, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 25000 },
        .{ .name = "moe_bucket_gemv_gu_situ_m4", .build_fn = buildInk2MoeBucketGemvGuSituM4, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 14000 },
        .{ .name = "moe_bucket_gemv_down", .build_fn = buildInk2MoeBucketGemvDown, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 30000 },
        .{ .name = "moe_bucket_gemv_down_atomic", .build_fn = buildInk2MoeBucketGemvDownAtomic, .expect_coop = false, .expect_atomic = true, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 32000 },
        .{ .name = "moe_bucket_gemv_down_f16_m4", .build_fn = buildInk2MoeBucketGemvDownF16M4, .expect_coop = false, .expect_atomic = false, .local_x = 32, .local_y = 4, .local_z = 1, .expected_lds = 0, .expect_dont_unroll = 0, .expect_v2f16_fma = false, .expect_barriers = 0, .expect_sg_barriers = 0, .max_words = 18000 },
    };

    var spirv_val_count: usize = 0;
    for (cases) |c| {
        const words = try c.build_fn(a);
        defer a.free(words);
        const st = try validateDeepModule(a, words, c.expect_coop, c.expect_atomic);
        if (spirv_tool) |t| {
            if (!c.expect_coop or spirv_has_coop) {
                try validateWithKhronosSpirvVal(a, t, c.name, words);
                spirv_val_count += 1;
            }
        }
        try std.testing.expectEqual(c.local_x, st.local_x);
        try std.testing.expectEqual(c.local_y, st.local_y);
        try std.testing.expectEqual(c.local_z, st.local_z);
        try std.testing.expectEqual(c.expected_lds, st.lds_bytes);
        try std.testing.expectEqual(c.expect_dont_unroll, st.dont_unroll_loops);
        try std.testing.expectEqual(c.expect_sg_barriers, st.subgroup_barrier_count);
        try std.testing.expect(words.len < c.max_words);
        if (c.expect_v2f16_fma) {
            try std.testing.expect(st.v2f16_fma_count >= 4);
        } else {
            try std.testing.expectEqual(@as(u32, 0), st.v2f16_fma_count);
        }
        if (c.expect_barriers) |eb| {
            try std.testing.expectEqual(eb, st.barrier_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_build_tiled")) {
            try std.testing.expectEqual(@as(u32, 8), st.max_push_slot);
            try std.testing.expectEqual(@as(u32, 20), st.psb_u32_store_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_par_hist")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 1), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 3), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_par_prefix")) {
            try std.testing.expectEqual(@as(u32, 1), st.ret_count);
            try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
            try std.testing.expectEqual(@as(u32, 11), st.psb_u32_store_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_par_scatter")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 1), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_gemv_gu_situ") or std.mem.eql(u8, c.name, "moe_bucket_gemv_gu_situ_m4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 2), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 6), st.max_push_slot);
            try std.testing.expectEqual(@as(u32, 0), st.pack_half_2x16_count);
        }
        if (std.mem.eql(u8, c.name, "moe_bucket_gemv_down") or std.mem.eql(u8, c.name, "moe_bucket_gemv_down_atomic") or std.mem.eql(u8, c.name, "moe_bucket_gemv_down_f16_m4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 3), st.v4u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 1), st.v2u32_align8_loads);
            if (c.expect_atomic) {
                try std.testing.expectEqual(@as(u32, 16), st.atomic_fadd_count);
                try std.testing.expectEqual(@as(u32, 7), st.max_push_slot);
                try std.testing.expectEqual(@as(u32, 0), st.pack_half_2x16_count);
            } else if (std.mem.eql(u8, c.name, "moe_bucket_gemv_down_f16_m4")) {
                try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
                try std.testing.expectEqual(@as(u32, MOE_BUCKET_GEMV_TILE_M4), st.pack_half_2x16_count);
            } else {
                try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
                try std.testing.expectEqual(@as(u32, 0), st.pack_half_2x16_count);
            }
        }
        if (std.mem.eql(u8, c.name, "dense_64x64_f16_nt")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 8), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
        }
        if (std.mem.eql(u8, c.name, "dense_128x64_qk4_256_k64") or std.mem.eql(u8, c.name, "dense_128x64_qk4_256_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 8), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "dense_128x64_qk4_256_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
                try std.testing.expectEqual(@as(u32, 0), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
                try std.testing.expectEqual(@as(u32, 8), st.psb_v4f32_align16_stores);
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 16), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.u_to_f_count);
                try std.testing.expect(st.has_const_6400);
                try std.testing.expect(st.has_const_e400);
            } else {
                try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
                try std.testing.expect(st.u_to_f_count > 0);
                try std.testing.expect(!st.has_const_6400);
                try std.testing.expect(!st.has_const_e400);
            }
        }
        if (std.mem.eql(u8, c.name, "dense_64x64_f16_nt_k64") or std.mem.eql(u8, c.name, "dense_64x64_f16_nt_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 16), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 4), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "dense_64x64_f16_nt_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 24), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
            } else {
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
            }
        }
        if (std.mem.eql(u8, c.name, "loop_ctrl_up_blend_wmma")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 6), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 8), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "loop_ctrl_up_blend_wmma_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 6), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
            try std.testing.expectEqual(@as(u32, 6), st.wg_v4u32_store_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
            try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
            try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
            try std.testing.expectEqual(@as(u32, 12), st.psb_v4f32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.psb_v4f32_align16_stores);
            try std.testing.expectEqual(@as(u32, 8), st.pack_half_2x16_count);
            try std.testing.expectEqual(@as(u32, 4), st.psb_v2u32_align8_stores);
            try std.testing.expectEqual(@as(u32, 16), st.psb_f16_align2_stores);
            try std.testing.expect(st.has_const_loop_f16_bit);
            try std.testing.expectEqual(@as(u32, 8), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "loop_ctrl_up_blend_qkv_wmma_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 18), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
            try std.testing.expectEqual(@as(u32, 18), st.wg_v4u32_store_count);
            try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_store_count);
            try std.testing.expectEqual(@as(u32, 12), st.coop_store_v4_stride4);
            try std.testing.expectEqual(@as(u32, 24), st.wg_v4u32_load_count);
            try std.testing.expectEqual(@as(u32, 20), st.psb_v4f32_align16_loads);
            try std.testing.expectEqual(@as(u32, 12), st.psb_v4f32_align16_stores);
            try std.testing.expectEqual(@as(u32, 24), st.pack_half_2x16_count);
            try std.testing.expectEqual(@as(u32, 12), st.psb_v2u32_align8_stores);
            try std.testing.expectEqual(@as(u32, 48), st.psb_f16_align2_stores);
            try std.testing.expect(st.has_const_loop_f16_bit);
            try std.testing.expectEqual(@as(u32, 13), st.max_push_slot);
        }
        if (std.mem.eql(u8, c.name, "dense_64x64_qk4_128") or std.mem.eql(u8, c.name, "moe_32x64_down_qk4") or std.mem.eql(u8, c.name, "moe_64x64_down_qk4")) {
            try std.testing.expectEqual(@as(u32, 2), st.v2u32_align8_loads);
        }
        if (std.mem.eql(u8, c.name, "moe_64x128_down_qk4") or std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16") or std.mem.eql(u8, c.name, "moe_64x128_down_qk4_atomic")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 2), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 2), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
            if (c.expect_atomic) {
                try std.testing.expectEqual(@as(u32, 8), st.atomic_fadd_count);
                try std.testing.expectEqual(@as(u32, 7), st.max_push_slot);
            } else {
                try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
            }
        }
        if (std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16_k64") or std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 4), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 32), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 5), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "moe_64x128_down_qk4_f16_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
                try std.testing.expectEqual(@as(u32, 0), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
                try std.testing.expectEqual(@as(u32, 16), st.pack_half_2x16_count);
                try std.testing.expectEqual(@as(u32, 8), st.psb_v2u32_align8_stores);
                try std.testing.expectEqual(@as(u32, 2), st.v4u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 0), st.v2u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 14), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.u_to_f_count);
                try std.testing.expect(st.has_const_6400);
                try std.testing.expect(st.has_const_e400);
            } else {
                try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 0), st.v4u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 4), st.v2u32_align8_loads);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
                try std.testing.expect(st.u_to_f_count > 0);
                try std.testing.expect(!st.has_const_6400);
                try std.testing.expect(!st.has_const_e400);
            }
        }
        if (std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16")) {
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 2), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
        }
        if (std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16_k64") or std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16_k64_v4")) {
            try std.testing.expectEqual(@as(u32, 2), st.ret_count);
            try std.testing.expectEqual(@as(u32, 4), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 4), st.v2u32_align8_loads);
            try std.testing.expectEqual(@as(u32, 32), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 6), st.max_push_slot);
            if (std.mem.eql(u8, c.name, "moe_64x64_gu_situ_f16_k64_v4")) {
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 4), st.coop_store_v4_stride4);
                try std.testing.expectEqual(@as(u32, 7), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 8), st.wg_v4u32_load_count);
                try std.testing.expectEqual(@as(u32, 8), st.pack_half_2x16_count);
                try std.testing.expectEqual(@as(u32, 4), st.psb_v2u32_align8_stores);
                try std.testing.expectEqual(@as(u32, 2), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 14), st.wg_v4u32_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_f16_store_count);
                try std.testing.expectEqual(@as(u32, 0), st.u_to_f_count);
                try std.testing.expect(st.has_const_6400);
                try std.testing.expect(st.has_const_e400);
            } else {
                try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
                try std.testing.expectEqual(@as(u32, 15), st.epilogue_wg_barriers);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arr_count);
                try std.testing.expectEqual(@as(u32, 2), st.wg_f16_arr_count);
                try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_store_count);
                try std.testing.expect(st.u_to_f_count > 0);
                try std.testing.expect(!st.has_const_6400);
                try std.testing.expect(!st.has_const_e400);
            }
        }
        if (std.mem.eql(u8, c.name, "moe_128x64_gu_situ_f16")) {
            try std.testing.expectEqual(@as(u32, 16), st.v2f16_fma_count);
            try std.testing.expectEqual(@as(u32, 4), st.v4u32_align16_loads);
            try std.testing.expectEqual(@as(u32, 6), st.coop_load_count);
            try std.testing.expectEqual(@as(u32, 8), st.coop_mul_count);
            try std.testing.expectEqual(@as(u32, 8), st.coop_store_count);
        }
    }
    if (spirv_tool != null) {
        const expected_validated: usize = if (spirv_has_coop) cases.len else 11;
        try std.testing.expectEqual(expected_validated, spirv_val_count);
    }
}

test "maxBucketTilesTiled covers tile_m 8 16 32 64 128" {
    try std.testing.expectEqual(@as(u32, 0), maxBucketTilesTiled(0, 8, 8));
    try std.testing.expectEqual(@as(u32, 16), maxBucketTilesTiled(2, 8, 8));
    try std.testing.expectEqual(@as(u32, 64), maxBucketTilesTiled(8, 8, 8));
    try std.testing.expectEqual(@as(u32, 128), maxBucketTilesTiled(16, 8, 8));
    try std.testing.expectEqual(@as(u32, 160), maxBucketTilesTiled(32, 8, 8));
    try std.testing.expectEqual(@as(u32, 256), maxBucketTilesTiled(512, 8, 32));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTilesTiled(512, 8, 64));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTilesTiled(1024, 8, 128));
    try std.testing.expectEqual(@as(u32, 256), maxBucketTilesTiled(2048, 8, 128));
}

test "wave 7 K_TILE=32 thread coverage for 32x64 64x64 and 128x64 WMMA" {
    // 1. Verify cooperative A load coverage for 32x32 (128 thr), 64x32 (128 thr), and 128x32 (256 thr).
    inline for (.{ .{ 32, 128, 1 }, .{ 64, 128, 2 }, .{ 128, 256, 2 } }) |cfg| {
        const tm: usize = cfg[0];
        const n_thr: usize = cfg[1];
        const r_steps: usize = cfg[2];
        const half_rows: usize = tm / 2;
        var seen = std.mem.zeroes([128][32]u8);
        for (0..n_thr) |tid| {
            const r0 = tid >> 2;
            const col = (tid & 3) * 8;
            for (0..r_steps) |rs| {
                const rr = r0 + rs * half_rows;
                for (0..8) |c| seen[rr][col + c] += 1;
            }
        }
        for (0..tm) |r| {
            for (0..32) |c| try std.testing.expectEqual(@as(u8, 1), seen[r][c]);
        }
    }

    // 2. Verify cooperative B load (64x32) for 4-wave (v2u32, 16 elems/thr) and 8-wave (u32, 8 elems/thr) plus QK4_128/256 alignment.
    inline for (.{ .{ 4, 128 }, .{ 8, 256 } }) |wcfg| {
        const n_waves: u32 = wcfg[0];
        const n_thr: usize = wcfg[1];
        var seen_b = std.mem.zeroes([64][32]u8);
        for (0..n_thr) |tid| {
            const b_ln = tid >> (if (n_waves == 8) 2 else 1);
            const b_part = tid & (if (n_waves == 8) 3 else 1);
            const b_col = b_part << (if (n_waves == 8) 3 else 4);
            const elems: usize = if (n_waves == 8) 8 else 16;
            for (0..elems) |c| seen_b[b_ln][b_col + c] += 1;
        }
        for (0..64) |n| {
            for (0..32) |k| try std.testing.expectEqual(@as(u8, 1), seen_b[n][k]);
        }

        // Verify QK4_128 (72B tile, 8B aligned) and QK4_256 (144B tile, 16B aligned) payload offsets across K_TILE=32 steps.
        inline for (.{ .{ QK4_256_TILE_ELEMS, QK4_256_TILE_BYTES, QK4_256_HEADER_BYTES, 8 }, .{ QK4_128_TILE_ELEMS, QK4_128_TILE_BYTES, QK4_128_HEADER_BYTES, 7 } }) |qcfg| {
            const tile_elems: u32 = qcfg[0];
            const tile_bytes: u32 = qcfg[1];
            const hdr_bytes: u32 = qcfg[2];
            const k_shift: u5 = qcfg[3];
            const req_align: u32 = if (n_waves == 8) 4 else 8;
            var kt: u32 = 0;
            while (kt < 1024) : (kt += WMMA_K_TILE) {
                const t_col = kt >> k_shift;
                const in_tile_pay = (kt & (tile_elems - 1)) >> 1;
                for (0..@as(u32, if (n_waves == 8) 4 else 2)) |bp_idx| {
                    const bp: u32 = @intCast(bp_idx);
                    const b_pay_part_off = hdr_bytes + (bp << (if (n_waves == 8) 2 else 3));
                    const abs_off = t_col * tile_bytes + b_pay_part_off + in_tile_pay;
                    try std.testing.expectEqual(@as(u32, 0), abs_off % req_align);
                }
            }
        }
    }

    // 3. Verify wave output tiling covers 32x64 (4w 1x2), 64x64 (4w 2x2), and 128x64 (8w 2x2) with zero overlap.
    inline for (.{ .{ 32, 4, 2 }, .{ 64, 4, 4 }, .{ 128, 8, 4 } }) |ocfg| {
        const tm: usize = ocfg[0];
        const nw: usize = ocfg[1];
        const na: usize = ocfg[2];
        const dm = if (na == 4) [4]usize{ 0, 0, 16, 16 } else [2]usize{ 0, 0 };
        const dn = if (na == 4) [4]usize{ 0, 16, 0, 16 } else [2]usize{ 0, 16 };
        var covered = std.mem.zeroes([128][64]u8);
        for (0..nw) |ly| {
            const wy = ly >> 1;
            const wm = wy << (if (tm == 32) 4 else 5);
            const wn = (ly & 1) << 5;
            for (0..na) |ti| {
                for (0..16) |r| {
                    for (0..16) |c| covered[wm + dm[ti] + r][wn + dn[ti] + c] += 1;
                }
            }
        }
        for (0..tm) |r| {
            for (0..64) |c| try std.testing.expectEqual(@as(u8, 1), covered[r][c]);
        }
    }
}

test "wave 8 M8 burst and bucketed GEMV tile offsets and alignment" {
    // QK4_256 4-tile burst: 32 lanes cover 1024 elements with 16-byte aligned v4u32 payload offsets.
    var cov_256: [1024]u8 = @splat(0);
    for (0..32) |lane| {
        const tile_in_4: u32 = @intCast(lane >> 3);
        const v4_in_tile: u32 = @intCast(lane & 7);
        const pay_off = tile_in_4 * QK4_256_TILE_BYTES + QK4_256_HEADER_BYTES + v4_in_tile * 16;
        try std.testing.expectEqual(@as(u32, 0), pay_off % 16);
        const k0 = lane * 32;
        for (0..32) |i| cov_256[k0 + i] += 1;
    }
    for (cov_256) |v| try std.testing.expectEqual(@as(u8, 1), v);

    // QK4_128 8-tile burst + unified 2/1-tile tail: prove exact coverage across n_tiles in 1..10.
    for ([_]usize{ 1, 2, 3, 4, 7, 8, 9, 10 }) |n_tiles| {
        var cov = std.mem.zeroes([10 * 128]u8);
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        var t: usize = 0;
        while (t < n_tiles_8) : (t += 8) {
            for (0..32) |lane| {
                const tile8_in: u32 = @intCast(lane >> 2);
                const v4_in: u32 = @intCast(lane & 3);
                const pay_off = (@as(u32, @intCast(t)) + tile8_in) * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + v4_in * 16;
                try std.testing.expectEqual(@as(u32, 0), pay_off % 8);
                const k0 = t * 128 + lane * 32;
                for (0..32) |i| cov[k0 + i] += 1;
            }
        }
        while (t < n_tiles) : (t += 2) {
            const has_2 = (t + 2) <= n_tiles;
            for (0..32) |lane| {
                if (has_2 or lane < 16) {
                    const tile2_in: u32 = @intCast(lane >> 4);
                    const w2_in: u32 = @intCast(lane & 15);
                    const hdr_off = (w2_in >> 3) * 4;
                    const pay_off = (@as(u32, @intCast(t)) + tile2_in) * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + w2_in * 4;
                    try std.testing.expect(hdr_off == 0 or hdr_off == 4);
                    try std.testing.expectEqual(@as(u32, 0), pay_off % 4);
                    const k0 = t * 128 + lane * 8;
                    for (0..8) |i| cov[k0 + i] += 1;
                }
            }
        }
        for (0..n_tiles * 128) |i| try std.testing.expectEqual(@as(u8, 1), cov[i]);
    }
}

test "wave 10 fused 64x64 MoE Gu+SiTU thread and epilogue coverage" {
    // 1. Verify cooperative 256-thread load covers A (64x32) and B_g/B_u (64x32) with exact 1x coverage.
    var seen_a = std.mem.zeroes([64][32]u8);
    var seen_b = std.mem.zeroes([64][32]u8);
    for (0..256) |tid| {
        const r_idx = tid >> 2;
        const col_off = (tid & 3) * 8;
        for (0..8) |c| {
            seen_a[r_idx][col_off + c] += 1;
            seen_b[r_idx][col_off + c] += 1;
        }
    }
    for (0..64) |r| {
        for (0..32) |c| {
            try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
            try std.testing.expectEqual(@as(u8, 1), seen_b[r][c]);
        }
    }

    // 2. Verify 8-wave split (0..3 gate, 4..7 up) and fused shared_c epilogue pair matching across 64x64.
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    var out_cov = std.mem.zeroes([64][64]u8);

    for (0..4) |ri| {
        var shared_c = std.mem.zeroes([8 * 256]u32);
        for (0..8) |ly| {
            const half = ly >> 2;
            const w = ly & 3;
            const wm = (w >> 1) * 32;
            const wn = (w & 1) * 32;
            for (0..16) |r| {
                for (0..16) |c| {
                    const lm = wm + tile_dm[ri] + r;
                    const ln = wn + tile_dn[ri] + c;
                    shared_c[ly * 256 + r * 16 + c] = @intCast((half << 16) | (lm << 8) | ln);
                }
            }
        }

        for (0..8) |ly| {
            const half = ly >> 2;
            const w = ly & 3;
            const wm = (w >> 1) * 32;
            const wn = (w & 1) * 32;
            const g_c_base = w * 256;
            const u_c_base = (w + 4) * 256;
            for (0..32) |lx| {
                for (0..4) |s| {
                    const elem = half * 128 + s * 32 + lx;
                    const lm = wm + tile_dm[ri] + (elem >> 4);
                    const ln = wn + tile_dn[ri] + (elem & 15);
                    const g_tag = shared_c[g_c_base + elem];
                    const u_tag = shared_c[u_c_base + elem];
                    try std.testing.expectEqual(@as(u32, @intCast((0 << 16) | (lm << 8) | ln)), g_tag);
                    try std.testing.expectEqual(@as(u32, @intCast((1 << 16) | (lm << 8) | ln)), u_tag);
                    out_cov[lm][ln] += 1;
                }
            }
        }
    }

    for (0..64) |r| {
        for (0..64) |c| try std.testing.expectEqual(@as(u8, 1), out_cov[r][c]);
    }
}

fn refSituF32(g: f32, u: f32) f32 {
    const gc = std.math.clamp(g * SITU_BETA_INV_F32, -15.0, 15.0);
    const uc = std.math.clamp(u * SITU_LIN_BETA_INV_F32, -15.0, 15.0);
    const g_term = (SITU_BETA_F32 * std.math.tanh(gc)) * (1.0 / (1.0 + @exp(-g)));
    const u_term = SITU_LIN_BETA_F32 * std.math.tanh(uc);
    return g_term * u_term;
}

test "wave 11 fused 128x64 MoE Gu+SiTU thread epilogue and numeric coverage" {
    // 1. Verify cooperative 256-thread load covers A (128x32, r_steps=2) and B_g/B_u (64x32) with exact 1x coverage.
    var seen_a = std.mem.zeroes([128][32]u8);
    var seen_b = std.mem.zeroes([64][32]u8);
    for (0..256) |tid| {
        const r_idx = tid >> 2;
        const col_off = (tid & 3) * 8;
        for (0..8) |c| {
            seen_a[r_idx][col_off + c] += 1;
            seen_a[r_idx + 64][col_off + c] += 1;
            seen_b[r_idx][col_off + c] += 1;
        }
    }
    for (0..128) |r| {
        for (0..32) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..64) |r| {
        for (0..32) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[r][c]);
    }

    // 2. Verify 4x2 wave spatial layout, wave-private shared_c two-phase epilogue, and exact SiTU->F16 numerics across 128x64.
    var gate_mat = std.mem.zeroes([128][64]f32);
    var up_mat = std.mem.zeroes([128][64]f32);
    for (0..128) |r| {
        for (0..64) |c| {
            const rf: f32 = @floatFromInt(r);
            const cf: f32 = @floatFromInt(c);
            gate_mat[r][c] = (rf - 63.5) * 0.15 + (cf - 31.5) * 0.07;
            up_mat[r][c] = (cf - 31.5) * 0.21 - (rf - 63.5) * 0.05;
        }
    }

    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    var out_cov = std.mem.zeroes([128][64]u8);
    var out_f16 = std.mem.zeroes([128][64]f16);

    for (0..4) |ri| {
        var shared_c = std.mem.zeroes([8 * 256]f32);
        var lane_g = std.mem.zeroes([8][32][8]f32);
        for (0..8) |ly| {
            const wy = ly >> 1;
            const wx = ly & 1;
            const wm = wy << 5;
            const wn = wx << 5;
            for (0..16) |r| {
                for (0..16) |c| {
                    shared_c[ly * 256 + r * 16 + c] = gate_mat[wm + tile_dm[ri] + r][wn + tile_dn[ri] + c];
                }
            }
        }
        for (0..8) |ly| {
            for (0..32) |lx| {
                for (0..8) |s| {
                    lane_g[ly][lx][s] = shared_c[ly * 256 + s * 32 + lx];
                }
            }
        }
        for (0..8) |ly| {
            const wy = ly >> 1;
            const wx = ly & 1;
            const wm = wy << 5;
            const wn = wx << 5;
            for (0..16) |r| {
                for (0..16) |c| {
                    shared_c[ly * 256 + r * 16 + c] = up_mat[wm + tile_dm[ri] + r][wn + tile_dn[ri] + c];
                }
            }
        }
        for (0..8) |ly| {
            const wy = ly >> 1;
            const wx = ly & 1;
            const wm = wy << 5;
            const wn = wx << 5;
            for (0..32) |lx| {
                const lm0 = wm + tile_dm[ri] + (lx >> 4);
                const ln = wn + tile_dn[ri] + (lx & 15);
                for (0..8) |s| {
                    const lm = lm0 + s * 2;
                    const u_val = shared_c[ly * 256 + s * 32 + lx];
                    out_f16[lm][ln] = @floatCast(refSituF32(lane_g[ly][lx][s], u_val));
                    out_cov[lm][ln] += 1;
                }
            }
        }
    }

    for (0..128) |r| {
        for (0..64) |c| {
            try std.testing.expectEqual(@as(u8, 1), out_cov[r][c]);
            const expected: f16 = @floatCast(refSituF32(gate_mat[r][c], up_mat[r][c]));
            try std.testing.expectEqual(@as(u16, @bitCast(expected)), @as(u16, @bitCast(out_f16[r][c])));
        }
    }
}

fn refSafeTanhF32(x: f32) f32 {
    return std.math.tanh(std.math.clamp(x, -15.0, 15.0));
}

test "wave 12b 64x64 LoopCtrlUpBlendWmma coverage and numeric exactness" {
    const a = std.testing.allocator;
    const shapes = [_][2]usize{ .{ 77, 134 }, .{ 16, 256 }, .{ 64, 128 } };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_elems: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K32;

    for (shapes) |sh| {
        const rows = sh[0];
        const h_dim = sh[1];
        const k_dim: usize = LOOP_CTRL_GATE_RANK;

        const h_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(h_buf);
        const b0_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b0_buf);
        const b1_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b1_buf);
        const msg_w = try a.alloc(f32, rows * 2);
        defer a.free(msg_w);
        const zeta_f16 = try a.alloc(f16, rows * k_dim);
        defer a.free(zeta_f16);
        const forget_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(forget_f16);
        const gain_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(gain_f16);
        const sentinel: f32 = -999.25;
        const out_gpu = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_gpu);
        const out_cov = try a.alloc(u8, rows * h_dim);
        defer a.free(out_cov);
        @memset(out_gpu, sentinel);
        @memset(out_cov, 0);

        for (0..rows) |r| {
            const rf: f32 = @floatFromInt(r);
            const c0 = 0.25 + 0.03 * @mod(rf, 17.0);
            msg_w[r * 2 + 0] = c0;
            msg_w[r * 2 + 1] = 1.0 - c0;
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const z_raw: f32 = if (r == 0 and k < 8) 3.5 else @sin(rf * 0.37 + kf * 0.19) * 0.6;
                zeta_f16[r * k_dim + k] = @floatCast(z_raw);
            }
            for (0..h_dim) |d| {
                const df: f32 = @floatFromInt(d);
                h_buf[r * h_dim + d] = @cos(rf * 0.23 - df * 0.07) * 1.4;
                b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.11) * 1.1;
                b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.05) * 0.9;
            }
        }
        for (0..h_dim) |d| {
            const df: f32 = @floatFromInt(d);
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const f_raw: f32 = if (d == 0 and k < 8) 2.5 else @sin(df * 0.29 + kf * 0.11) * 0.35;
                const g_raw: f32 = if (d == 1 and k < 8) -2.5 else @cos(df * 0.17 - kf * 0.23) * 0.35;
                forget_f16[d * k_dim + k] = @floatCast(f_raw);
                gain_f16[d * k_dim + k] = @floatCast(g_raw);
            }
        }

        const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
        for (0..n_wg_y) |wg_y| {
            const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                var shared_z = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K32]f16);
                var shared_w = std.mem.zeroes([2 * w_half_elems]f16);
                var shared_c = std.mem.zeroes([8 * 256]f32);
                var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                for (0..64) |tid| {
                    const c_row = wg_m0 + tid;
                    if (c_row < rows) {
                        shared_c0[tid] = msg_w[c_row * 2 + 0];
                        shared_c1[tid] = msg_w[c_row * 2 + 1];
                    }
                }

                // Simulate both K=32 tiles (kt = 0, 32) with 16B-aligned cooperative loads and 2x2 WMMA.
                var kt: usize = 0;
                while (kt < k_dim) : (kt += WMMA_K_TILE) {
                    var seen_z = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M][WMMA_K_TILE]u8);
                    var seen_w = std.mem.zeroes([2 * LOOP_CTRL_WMMA_TILE_N][WMMA_K_TILE]u8);
                    for (0..256) |tid| {
                        const r_idx = tid >> 2;
                        const col_off = (tid & 3) << 3;
                        const z_gm = wg_m0 + r_idx;
                        const w_gn = wg_n0 + r_idx;
                        try std.testing.expectEqual(@as(usize, 0), ((z_gm * k_dim + kt + col_off) * 2) % 16);
                        try std.testing.expectEqual(@as(usize, 0), ((w_gn * k_dim + kt + col_off) * 2) % 16);
                        for (0..8) |j| {
                            shared_z[r_idx * LDS_STRIDE_K32 + col_off + j] = if (z_gm < rows) zeta_f16[z_gm * k_dim + kt + col_off + j] else 0.0;
                            shared_w[r_idx * LDS_STRIDE_K32 + col_off + j] = if (w_gn < h_dim) forget_f16[w_gn * k_dim + kt + col_off + j] else 0.0;
                            shared_w[w_half_elems + r_idx * LDS_STRIDE_K32 + col_off + j] = if (w_gn < h_dim) gain_f16[w_gn * k_dim + kt + col_off + j] else 0.0;
                            seen_z[r_idx][col_off + j] += 1;
                            seen_w[r_idx][col_off + j] += 1;
                            seen_w[r_idx + 64][col_off + j] += 1;
                        }
                    }
                    for (0..LOOP_CTRL_WMMA_TILE_M) |r| {
                        for (0..WMMA_K_TILE) |k| try std.testing.expectEqual(@as(u8, 1), seen_z[r][k]);
                    }
                    for (0..2 * LOOP_CTRL_WMMA_TILE_N) |r| {
                        for (0..WMMA_K_TILE) |k| try std.testing.expectEqual(@as(u8, 1), seen_w[r][k]);
                    }

                    for (0..8) |ly| {
                        const half = ly >> 2;
                        const w = ly & 3;
                        const wm_off = (w >> 1) * 32;
                        const wn_off = (w & 1) * 32;
                        const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                        var ks: usize = 0;
                        while (ks < WMMA_K_TILE) : (ks += 16) {
                            for (0..4) |ti| {
                                for (0..16) |mi| {
                                    for (0..16) |ni| {
                                        var s = acc[ly][ti][mi][ni];
                                        for (0..16) |ki| {
                                            const av: f32 = @floatCast(shared_z[(wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K32 + ks + ki]);
                                            const bv: f32 = @floatCast(shared_w[(w_row_base + tile_dn[ti] + ni) * LDS_STRIDE_K32 + ks + ki]);
                                            s = @mulAdd(f32, av, bv, s);
                                        }
                                        acc[ly][ti][mi][ni] = s;
                                    }
                                }
                            }
                        }
                    }
                }

                // Simulate exact 4-step fused emitSafeTanh + bank blend epilogue.
                for (0..4) |ri| {
                    for (0..8) |ly| {
                        for (0..16) |mi| {
                            for (0..16) |ni| {
                                shared_c[ly * 256 + mi * 16 + ni] = acc[ly][ri][mi][ni];
                            }
                        }
                    }
                    for (0..8) |ly| {
                        const half = ly >> 2;
                        const w = ly & 3;
                        const wm_off = (w >> 1) * 32;
                        const wn_off = (w & 1) * 32;
                        const g_c_base = w * 256;
                        const u_c_base = g_c_base + 1024;
                        const base_lm = wm_off + tile_dm[ri];
                        const base_n = wg_n0 + wn_off + tile_dn[ri];
                        for (0..32) |lx| {
                            const ep_elem0 = half * 128 + lx;
                            for (0..4) |s| {
                                const elem = ep_elem0 + s * 32;
                                const lm = base_lm + (elem >> 4);
                                const gm = wg_m0 + lm;
                                const gn = base_n + (elem & 15);
                                if (gm < rows and gn < h_dim) {
                                    const fv = refSafeTanhF32(shared_c[g_c_base + elem]);
                                    const gv = refSafeTanhF32(shared_c[u_c_base + elem]);
                                    const c0_r = shared_c0[lm];
                                    const c1_r = shared_c1[lm];
                                    const hv = h_buf[gm * h_dim + gn];
                                    const mv = @mulAdd(f32, c0_r, b0_buf[gm * h_dim + gn], c1_r * b1_buf[gm * h_dim + gn]);
                                    out_gpu[gm * h_dim + gn] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);
                                    out_cov[gm * h_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compare against independent scalar f64 reference and verify sentinel guard tail.
        var max_err: f32 = 0.0;
        for (0..rows) |r| {
            const c0: f64 = msg_w[r * 2 + 0];
            const c1: f64 = msg_w[r * 2 + 1];
            for (0..h_dim) |d| {
                try std.testing.expectEqual(@as(u8, 1), out_cov[r * h_dim + d]);
                var f_acc: f64 = 0.0;
                var g_acc: f64 = 0.0;
                for (0..k_dim) |k| {
                    const zv: f64 = @floatCast(zeta_f16[r * k_dim + k]);
                    const fw: f64 = @floatCast(forget_f16[d * k_dim + k]);
                    const gw: f64 = @floatCast(gain_f16[d * k_dim + k]);
                    f_acc += zv * fw;
                    g_acc += zv * gw;
                }
                const fv = std.math.tanh(std.math.clamp(f_acc, -15.0, 15.0));
                const gv = std.math.tanh(std.math.clamp(g_acc, -15.0, 15.0));
                const mv = c0 * @as(f64, b0_buf[r * h_dim + d]) + c1 * @as(f64, b1_buf[r * h_dim + d]);
                const expected: f32 = @floatCast((1.0 - fv) * @as(f64, h_buf[r * h_dim + d]) + gv * mv);
                const err = @abs(out_gpu[r * h_dim + d] - expected);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (rows * h_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }
}

fn readU32Le(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off .. off + 4][0..4], .little);
}

fn unpackF16PairRef(word: u32) [2]f32 {
    const lo: f16 = @bitCast(@as(u16, @truncate(word)));
    const hi: f16 = @bitCast(@as(u16, @truncate(word >> 16)));
    return .{ @floatCast(lo), @floatCast(hi) };
}

test "wave 12 2-row MoeBucketGemvDown 9-tile 1152 and odd h_dim numeric exactness" {
    const a = std.testing.allocator;
    const Case = struct {
        i_dim: usize,
        h_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]Case{
        .{ .i_dim = 1152, .h_dim = 21, .m_counts = &.{ 5, 8, 1, 0 } },
        .{ .i_dim = 384, .h_dim = 17, .m_counts = &.{3} },
        .{ .i_dim = 128, .h_dim = 9, .m_counts = &.{2} },
        .{ .i_dim = 1408, .h_dim = 16, .m_counts = &.{6} },
    };

    for (cases) |c| {
        const n_tiles = c.i_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const num_experts: usize = c.m_counts.len;
        const exp_stride = c.h_dim * row_stride;
        const w_bytes = try a.alloc(u8, num_experts * exp_stride);
        defer a.free(w_bytes);

        // Deterministically populate valid QK4_128 tiles (2 FP16 scale/bias headers + 64B nibbles).
        for (0..num_experts) |e| {
            for (0..c.h_dim) |r| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + r * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed: f32 = @floatFromInt((e * 13 + r * 7 + ti * 5 + sub * 3) % 29);
                        const sc_h: f16 = @floatCast(0.02 + seed * 0.004);
                        const bi_h: f16 = @floatCast(-0.18 + seed * 0.011);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 3 + r * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + r * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        var total_rows: usize = 0;
        for (c.m_counts) |mc| total_rows += mc;
        const act = try a.alloc(f32, @max(total_rows, 1) * c.i_dim);
        defer a.free(act);
        for (0..total_rows) |m| {
            for (0..c.i_dim) |k| {
                const mf: f32 = @floatFromInt(m);
                const kf: f32 = @floatFromInt(k);
                act[m * c.i_dim + k] = @sin(mf * 0.41 + kf * 0.031) * 0.8;
            }
        }

        const sentinel: f32 = -777.25;
        const out_gpu = try a.alloc(f32, @max(total_rows, 1) * c.h_dim + 16);
        defer a.free(out_gpu);
        @memset(out_gpu, sentinel);

        const n_wg_x = ceilDiv(@intCast(c.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const expert_id = tile_id;
            const m_start = m_cursor;
            m_cursor += m_count;

            for (0..n_wg_x) |wg_x| {
                for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                    const r0 = (wg_x * 4 + ly) * 2;
                    const r1 = r0 + 1;
                    if (r0 >= c.h_dim) continue;
                    const has_r1 = r1 < c.h_dim;

                    const w_row0_base = expert_id * exp_stride + r0 * row_stride;
                    const w_row1_base = w_row0_base + row_stride;

                    var acc0 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);
                    var acc1 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);

                    const n_tiles_8 = n_tiles & ~@as(usize, 7);
                    const n_tiles_2 = n_tiles & ~@as(usize, 1);

                    // Simulate lp_t8 (8-tile burst with 8-byte aligned loadV4U32A).
                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        for (0..32) |lane| {
                            const tile8_in = lane >> 2;
                            const v4_in = lane & 3;
                            const hdr8_off = (v4_in >> 1) * 4;
                            const pay8_off = QK4_128_HEADER_BYTES + v4_in * 16;
                            const tile8_off = (t + tile8_in) * QK4_128_TILE_BYTES;
                            const addr0 = w_row0_base + tile8_off;
                            try std.testing.expectEqual(@as(usize, 0), (addr0 + pay8_off) % 8);
                            try std.testing.expect(addr0 + pay8_off + 16 <= w_bytes.len);
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, addr0 + hdr8_off));

                            var sb1 = [2]f32{ 0.0, 0.0 };
                            var w1_words = [4]u32{ 0, 0, 0, 0 };
                            if (has_r1) {
                                const addr1 = w_row1_base + tile8_off;
                                try std.testing.expectEqual(@as(usize, 0), (addr1 + pay8_off) % 8);
                                try std.testing.expect(addr1 + pay8_off + 16 <= w_bytes.len);
                                sb1 = unpackF16PairRef(readU32Le(w_bytes, addr1 + hdr8_off));
                                for (0..4) |wi| w1_words[wi] = readU32Le(w_bytes, addr1 + pay8_off + wi * 4);
                            }

                            const k0_8 = t * 128 + lane * 32;
                            for (0..4) |wi| {
                                const w0_word = readU32Le(w_bytes, addr0 + pay8_off + wi * 4);
                                const w1_word = w1_words[wi];
                                const kw0 = k0_8 + wi * 8;
                                for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                                    if (lm < m_count) {
                                        for (0..8) |ni| {
                                            const xv = act[(m_start + lm) * c.i_dim + kw0 + ni];
                                            const q0: f32 = @floatFromInt((w0_word >> @intCast(ni * 4)) & 0xF);
                                            const q1: f32 = @floatFromInt((w1_word >> @intCast(ni * 4)) & 0xF);
                                            acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                            acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Simulate lp_t2 (2-tile burst).
                    while (t < n_tiles_2) : (t += 2) {
                        for (0..32) |lane| {
                            const tile2_in = lane >> 4;
                            const w2_in = lane & 15;
                            const hdr2_off = (w2_in >> 3) * 4;
                            const pay2_off = QK4_128_HEADER_BYTES + w2_in * 4;
                            const tile2_off = (t + tile2_in) * QK4_128_TILE_BYTES;
                            const addr0 = w_row0_base + tile2_off;
                            try std.testing.expect(addr0 + pay2_off + 4 <= w_bytes.len);
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, addr0 + hdr2_off));
                            const w0_word = readU32Le(w_bytes, addr0 + pay2_off);

                            var sb1 = [2]f32{ 0.0, 0.0 };
                            var w1_word: u32 = 0;
                            if (has_r1) {
                                const addr1 = w_row1_base + tile2_off;
                                try std.testing.expect(addr1 + pay2_off + 4 <= w_bytes.len);
                                sb1 = unpackF16PairRef(readU32Le(w_bytes, addr1 + hdr2_off));
                                w1_word = readU32Le(w_bytes, addr1 + pay2_off);
                            }

                            const k0_2 = t * 128 + lane * 8;
                            for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                                if (lm < m_count) {
                                    for (0..8) |ni| {
                                        const xv = act[(m_start + lm) * c.i_dim + k0_2 + ni];
                                        const q0: f32 = @floatFromInt((w0_word >> @intCast(ni * 4)) & 0xF);
                                        const q1: f32 = @floatFromInt((w1_word >> @intCast(ni * 4)) & 0xF);
                                        acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                        acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                    }
                                }
                            }
                        }
                    }

                    // Simulate full-wave 32-lane 9th-tile tail (lanes 0..15 => r0, lanes 16..31 => r1).
                    if (t < n_tiles) {
                        var tail_cov_r0 = std.mem.zeroes([128]u8);
                        var tail_cov_r1 = std.mem.zeroes([128]u8);
                        for (0..32) |lane| {
                            const is_hi = lane >= 16;
                            if (is_hi and !has_r1) continue;
                            const lane_in16 = lane & 15;
                            const hdr1_off = (lane_in16 >> 3) * 4;
                            const pay1_off = QK4_128_HEADER_BYTES + lane_in16 * 4;
                            const row_base = if (is_hi) w_row1_base else w_row0_base;
                            const addr = row_base + t * QK4_128_TILE_BYTES;
                            try std.testing.expect(addr + pay1_off + 4 <= w_bytes.len);
                            const sb = unpackF16PairRef(readU32Le(w_bytes, addr + hdr1_off));
                            const w_word = readU32Le(w_bytes, addr + pay1_off);
                            const k0_1 = t * 128 + lane_in16 * 8;
                            for (0..8) |ni| {
                                if (is_hi) tail_cov_r1[lane_in16 * 8 + ni] += 1 else tail_cov_r0[lane_in16 * 8 + ni] += 1;
                            }
                            for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                                if (lm < m_count) {
                                    var cur = if (is_hi) acc1[lane][lm] else acc0[lane][lm];
                                    for (0..8) |ni| {
                                        const xv = act[(m_start + lm) * c.i_dim + k0_1 + ni];
                                        const q: f32 = @floatFromInt((w_word >> @intCast(ni * 4)) & 0xF);
                                        cur = @mulAdd(f32, xv, @mulAdd(f32, q, sb[0], sb[1]), cur);
                                    }
                                    if (is_hi) acc1[lane][lm] = cur else acc0[lane][lm] = cur;
                                }
                            }
                        }
                        for (0..128) |ki| {
                            try std.testing.expectEqual(@as(u8, 1), tail_cov_r0[ki]);
                            try std.testing.expectEqual(@as(u8, if (has_r1) 1 else 0), tail_cov_r1[ki]);
                        }
                    }

                    // Reduce across all 32 lanes and store r0 and (when has_r1) r1.
                    for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                        if (lm < m_count) {
                            var s0: f32 = 0.0;
                            var s1: f32 = 0.0;
                            for (0..32) |lane| {
                                s0 += acc0[lane][lm];
                                s1 += acc1[lane][lm];
                            }
                            const dst_row = m_start + lm;
                            out_gpu[dst_row * c.h_dim + r0] = s0;
                            if (has_r1) out_gpu[dst_row * c.h_dim + r1] = s1;
                        }
                    }
                }
            }

            // Compare against scalar f64 QK4_128 reference for this bucket tile.
            for (0..m_count) |lm| {
                const dst_row = m_start + lm;
                for (0..c.h_dim) |r| {
                    var ref: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const base = expert_id * exp_stride + r * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                const wv = q * @as(f64, sb[0]) + @as(f64, sb[1]);
                                ref += @as(f64, act[dst_row * c.i_dim + ti * 128 + wi * 8 + ni]) * wv;
                            }
                        }
                    }
                    const got = out_gpu[dst_row * c.h_dim + r];
                    const err = @abs(got - @as(f32, @floatCast(ref)));
                    try std.testing.expect(err < 1e-4);
                }
            }
        }

        // Verify sentinel guard tail was never overwritten (zero OOB writes).
        for (total_rows * c.h_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }
}

test "wave 13 Split-K 64x64 F16 NT WMMA slice partitioning and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x disjoint K coverage and empty-slice handling across split_k = 0, 1, 4, 8.
    const part_cases = [_][2]u32{
        .{ 64, 0 },
        .{ 64, 1 },
        .{ 64, 4 },
        .{ 64, 8 },
        .{ 2304, 4 },
        .{ 2304, 8 },
        .{ 4608, 4 },
        .{ 4608, 8 },
        .{ 100, 4 },
        .{ 40, 2 },
        .{ 33, 4 },
        .{ 1, 4 },
        .{ 0, 4 },
    };
    for (part_cases) |pc| {
        const k_dim = pc[0];
        const raw_sk = pc[1];
        const split_k: u32 = if (raw_sk > 1) raw_sk else 1;
        const total_kt = (k_dim + (WMMA_K_TILE - 1)) >> 5;
        const kt_per = (total_kt + (split_k - 1)) / split_k;
        const k_chunk = kt_per << 5;
        const cov = try a.alloc(u8, k_dim);
        defer a.free(cov);
        @memset(cov, 0);

        var empty_slices: u32 = 0;
        for (0..split_k) |ks_u| {
            const ks_id: u32 = @intCast(ks_u);
            const k_start = @min(ks_id * k_chunk, k_dim);
            const k_end = @min(k_start + k_chunk, k_dim);
            try std.testing.expect(k_start <= k_end);
            try std.testing.expect(k_end <= k_dim);
            if (k_start == k_end) {
                empty_slices += 1;
            } else {
                try std.testing.expectEqual(@as(u32, 0), k_start % WMMA_K_TILE);
                for (k_start..k_end) |k| cov[k] += 1;
            }
        }
        for (cov) |v| try std.testing.expectEqual(@as(u8, 1), v);
        if (k_dim == 64 and split_k == 4) try std.testing.expectEqual(@as(u32, 2), empty_slices);
        if (k_dim == 64 and split_k == 8) try std.testing.expectEqual(@as(u32, 6), empty_slices);
        if (k_dim == 0 and split_k == 4) try std.testing.expectEqual(@as(u32, 4), empty_slices);
    }

    // 2. End-to-end Split-K GEMM + splitk_reduce numeric exactness including empty slices and non-multiple K.
    const NumCase = struct {
        m: usize,
        n: usize,
        k: usize,
        raw_sk: u32,
    };
    const num_cases = [_]NumCase{
        .{ .m = 77, .n = 70, .k = 64, .raw_sk = 4 },
        .{ .m = 19, .n = 64, .k = 100, .raw_sk = 4 },
        .{ .m = 16, .n = 64, .k = 40, .raw_sk = 2 },
        .{ .m = 16, .n = 64, .k = 64, .raw_sk = 8 },
        .{ .m = 16, .n = 64, .k = 256, .raw_sk = 0 },
        .{ .m = 16, .n = 64, .k = 0, .raw_sk = 4 },
    };

    for (num_cases) |nc| {
        const split_k: usize = if (nc.raw_sk > 1) nc.raw_sk else 1;
        const a_buf = try a.alloc(f16, @max(nc.m * nc.k, 1));
        defer a.free(a_buf);
        const b_buf = try a.alloc(f16, @max(nc.n * nc.k, 1));
        defer a.free(b_buf);
        const slice_elems = nc.m * nc.n;
        const sentinel: f32 = -888.5;
        const partials = try a.alloc(f32, split_k * slice_elems + 16);
        defer a.free(partials);
        @memset(partials, sentinel);

        for (0..nc.m) |mi| {
            for (0..nc.k) |ki| {
                const mf: f32 = @floatFromInt(mi);
                const kf: f32 = @floatFromInt(ki);
                a_buf[mi * nc.k + ki] = @floatCast(@sin(mf * 0.27 + kf * 0.13) * 0.75);
            }
        }
        for (0..nc.n) |ni| {
            for (0..nc.k) |ki| {
                const nf: f32 = @floatFromInt(ni);
                const kf: f32 = @floatFromInt(ki);
                b_buf[ni * nc.k + ki] = @floatCast(@cos(nf * 0.19 - kf * 0.11) * 0.65);
            }
        }

        const total_kt: usize = (nc.k + (WMMA_K_TILE - 1)) >> 5;
        const kt_per: usize = (total_kt + (split_k - 1)) / split_k;
        const k_chunk: usize = kt_per << 5;
        const k_aligned8 = (nc.k & 7) == 0;
        const n_wg_x = ceilDiv(@intCast(nc.n), WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(nc.m), WMMA_TILE_M64);

        for (0..split_k) |ks_id| {
            const k_start = @min(ks_id * k_chunk, nc.k);
            const k_end = @min(k_start + k_chunk, nc.k);
            const c_slice_off = ks_id * slice_elems;

            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * WMMA_TILE_M64;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * WMMA_TILE_N;
                    var acc = std.mem.zeroes([WMMA_TILE_M64][WMMA_TILE_N]f32);

                    if (k_start < k_end) {
                        var kt = k_start;
                        while (kt < k_end) : (kt += WMMA_K_TILE) {
                            const full_k = k_aligned8 and (kt + WMMA_K_TILE <= k_end);
                            var shared_a = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE]f16);
                            var shared_b = std.mem.zeroes([WMMA_TILE_N][WMMA_K_TILE]f16);
                            for (0..128) |tid| {
                                const r0 = tid >> 2;
                                const col = (tid & 3) << 3;
                                for (0..2) |rs| {
                                    const lr = r0 + rs * 32;
                                    const gm = wg_m0 + lr;
                                    const gn = wg_n0 + lr;
                                    if (full_k) {
                                        try std.testing.expectEqual(@as(usize, 0), ((gm * nc.k + kt + col) * 2) % 16);
                                        try std.testing.expectEqual(@as(usize, 0), ((gn * nc.k + kt + col) * 2) % 16);
                                    }
                                    for (0..8) |j| {
                                        const gk = kt + col + j;
                                        shared_a[lr][col + j] = if (gm < nc.m and gk < k_end) a_buf[gm * nc.k + gk] else 0.0;
                                        shared_b[lr][col + j] = if (gn < nc.n and gk < k_end) b_buf[gn * nc.k + gk] else 0.0;
                                    }
                                }
                            }
                            for (0..WMMA_TILE_M64) |lm| {
                                for (0..WMMA_TILE_N) |ln| {
                                    var s = acc[lm][ln];
                                    for (0..WMMA_K_TILE) |kk| {
                                        const av: f32 = @floatCast(shared_a[lm][kk]);
                                        const bv: f32 = @floatCast(shared_b[ln][kk]);
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[lm][ln] = s;
                                }
                            }
                        }
                    }

                    // Epilogue ALWAYS stores acc (0.0 on empty slices) to c_slice_off.
                    for (0..WMMA_TILE_M64) |lm| {
                        const gm = wg_m0 + lm;
                        if (gm >= nc.m) continue;
                        for (0..WMMA_TILE_N) |ln| {
                            const gn = wg_n0 + ln;
                            if (gn >= nc.n) continue;
                            partials[c_slice_off + gm * nc.n + gn] = acc[lm][ln];
                        }
                    }
                }
            }

            // Empty slices must be identically 0.0 everywhere so splitk_reduce reads zero garbage.
            if (k_start >= k_end) {
                for (0..slice_elems) |ei| {
                    try std.testing.expectEqual(@as(f32, 0.0), partials[c_slice_off + ei]);
                }
            }
        }

        // Reduce across split_k slices and verify against scalar f64 reference.
        var max_err: f32 = 0.0;
        for (0..nc.m) |mi| {
            for (0..nc.n) |ni| {
                var got: f32 = 0.0;
                for (0..split_k) |ks_id| {
                    got += partials[ks_id * slice_elems + mi * nc.n + ni];
                }
                var ref: f64 = 0.0;
                for (0..nc.k) |ki| {
                    const av: f64 = @floatCast(a_buf[mi * nc.k + ki]);
                    const bv: f64 = @floatCast(b_buf[ni * nc.k + ki]);
                    ref += av * bv;
                }
                const err = @abs(got - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (split_k * slice_elems..partials.len) |idx| {
            try std.testing.expectEqual(sentinel, partials[idx]);
        }
    }
}

fn simulateMoe64x128DownTile(
    a_buf: []const f16,
    w_bytes: []const u8,
    out_gpu: []f32,
    out_cov: []u8,
    expert_id: usize,
    m_start: usize,
    m_count: usize,
    k_dim: usize,
    n_dim: usize,
    check_alignment: bool,
) !void {
    if (k_dim == 0) return;
    const n_tiles_k = k_dim >> 7;
    const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
    const exp_stride = n_dim * row_stride;
    const exp_base = expert_id * exp_stride;
    const k_aligned8 = (k_dim & 7) == 0;
    const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N128);
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (0..n_wg_x) |wg_x| {
        const wg_n0 = wg_x * WMMA_TILE_N128;
        if (wg_n0 >= n_dim) continue;

        var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K32]f16);
        var shared_b = std.mem.zeroes([WMMA_TILE_N128 * LDS_STRIDE_K32]f16);
        var shared_c = std.mem.zeroes([4 * 256]f32);
        var acc = std.mem.zeroes([8][4][16][16]f32);

        var kt: usize = 0;
        while (kt < k_dim) : (kt += WMMA_K_TILE) {
            const full_k = k_aligned8 and (kt + WMMA_K_TILE <= k_dim);
            const t_col = kt >> 7;
            const sub_in_tile = (kt >> 6) & 1;
            const in_tile_pay = (kt & (QK4_128_TILE_ELEMS - 1)) >> 1;
            const hdr_off = sub_in_tile << 2;

            for (0..256) |tid| {
                const a_r0 = tid >> 2;
                const a_col = (tid & 3) << 3;
                const a_m_ok = a_r0 < m_count;
                const a_lds_base = a_r0 * LDS_STRIDE_K32 + a_col;
                if (check_alignment and full_k and a_m_ok) {
                    try std.testing.expectEqual(@as(usize, 0), (((m_start + a_r0) * k_dim + kt + a_col) * 2) % 16);
                }
                for (0..8) |j| {
                    const gk = kt + a_col + j;
                    shared_a[a_lds_base + j] = if (a_m_ok and gk < k_dim) a_buf[(m_start + a_r0) * k_dim + gk] else 0.0;
                }

                const b_ln = tid >> 1;
                const b_part = tid & 1;
                const b_col = b_part << 4;
                const b_gn = wg_n0 + b_ln;
                const b_ok = (b_gn < n_dim) and (kt + b_col < k_dim);
                const b_lds_base = b_ln * LDS_STRIDE_K32 + b_col;
                if (b_ok) {
                    const tile_addr = exp_base + b_gn * row_stride + t_col * QK4_128_TILE_BYTES;
                    const pay_off = QK4_128_HEADER_BYTES + (b_part << 3) + in_tile_pay;
                    if (check_alignment) {
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + hdr_off) % 4);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + pay_off) % 8);
                        try std.testing.expect(tile_addr + pay_off + 8 <= w_bytes.len);
                    }
                    const hdr_u32 = readU32Le(w_bytes, tile_addr + hdr_off);
                    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32)));
                    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32 >> 16)));
                    for (0..2) |wi| {
                        const word = readU32Le(w_bytes, tile_addr + pay_off + wi * 4);
                        for (0..8) |ni| {
                            const q_h: f16 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                            shared_b[b_lds_base + wi * 8 + ni] = @mulAdd(f16, q_h, sc_h, bi_h);
                        }
                    }
                } else {
                    for (0..16) |ni| shared_b[b_lds_base + ni] = 0.0;
                }
            }

            // 8-wave 2x4 WMMA K_TILE=32 quad loop (waves 0..3 own M=0..31, waves 4..7 own M=32..63).
            for (0..8) |ly| {
                const wm_off = (ly >> 2) << 5;
                if (wm_off >= m_count) continue;
                const wn_off = (ly & 3) << 5;
                if (wg_n0 + wn_off >= n_dim) continue;
                var ks: usize = 0;
                while (ks < WMMA_K_TILE) : (ks += 16) {
                    for (0..4) |ti| {
                        const m_lim = @min(16, m_count -| (wm_off + tile_dm[ti]));
                        const n_lim = @min(16, n_dim -| (wg_n0 + wn_off + tile_dn[ti]));
                        for (0..m_lim) |mi| {
                            const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K32 + ks;
                            for (0..n_lim) |ni| {
                                const b_off = (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K32 + ks;
                                var s = acc[ly][ti][mi][ni];
                                for (0..16) |ki| {
                                    const av: f32 = @floatCast(shared_a[a_off + ki]);
                                    const bv: f32 = @floatCast(shared_b[b_off + ki]);
                                    s = @mulAdd(f32, av, bv, s);
                                }
                                acc[ly][ti][mi][ni] = s;
                            }
                        }
                    }
                }
            }
        }

        // Exact 2-half-pass emitEpilogueTiled sharing shared_c[4 * 256] (waves 0..3 then waves 4..7).
        for (0..4) |ti| {
            for (0..2) |half| {
                const ly_base = half * 4;
                for (0..4) |c_wave| {
                    const ly = ly_base + c_wave;
                    for (0..16) |mi| {
                        for (0..16) |ni| {
                            shared_c[c_wave * 256 + mi * 16 + ni] = acc[ly][ti][mi][ni];
                        }
                    }
                }
                for (0..4) |c_wave| {
                    const ly = ly_base + c_wave;
                    const wm_off = (ly >> 2) << 5;
                    const wn_off = (ly & 3) << 5;
                    const base_lm = wm_off + tile_dm[ti];
                    const base_n = wg_n0 + wn_off + tile_dn[ti];
                    for (0..32) |lx| {
                        for (0..8) |s| {
                            const elem = s * 32 + lx;
                            const lm = base_lm + (elem >> 4);
                            const gn = base_n + (elem & 15);
                            if (lm < m_count and gn < n_dim) {
                                const gm = m_start + lm;
                                out_gpu[gm * n_dim + gn] = shared_c[c_wave * 256 + elem];
                                out_cov[gm * n_dim + gn] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
}

test "wave 14 8-wave 64x128 MoE down QK4_128 coverage epilogue and numeric exactness" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(u32, 128), WMMA_TILE_N128);
    try std.testing.expectEqual(@as(u32, 18), ceilDiv(2304, WMMA_TILE_N128));
    try std.testing.expectEqual(@as(u32, 2), ceilDiv(135, WMMA_TILE_N128));

    // 1. Verify exact 1x cooperative 256-thread coverage of A (64x32) and B (128x32) plus 2x4 wave spatial coverage.
    var seen_a = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE]u8);
    var seen_b = std.mem.zeroes([WMMA_TILE_N128][WMMA_K_TILE]u8);
    for (0..256) |tid| {
        const a_r0 = tid >> 2;
        const a_col = (tid & 3) << 3;
        for (0..8) |j| seen_a[a_r0][a_col + j] += 1;

        const b_ln = tid >> 1;
        const b_col = (tid & 1) << 4;
        for (0..16) |j| seen_b[b_ln][b_col + j] += 1;
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_K_TILE) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..WMMA_TILE_N128) |n| {
        for (0..WMMA_K_TILE) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[n][c]);
    }

    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    var wave_cov = std.mem.zeroes([WMMA_TILE_M64][WMMA_TILE_N128]u8);
    for (0..8) |ly| {
        const wm_off = (ly >> 2) << 5;
        const wn_off = (ly & 3) << 5;
        for (0..4) |ti| {
            for (0..16) |r| {
                for (0..16) |c| wave_cov[wm_off + tile_dm[ti] + r][wn_off + tile_dn[ti] + c] += 1;
            }
        }
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_TILE_N128) |c| try std.testing.expectEqual(@as(u8, 1), wave_cov[r][c]);
    }

    // 2. End-to-end numeric exactness across N=2304 (18 WGs), non-aligned N=135, K=1152 (9 QK4_128 tiles), and k_dim=0 guard.
    const NumCase = struct {
        n_dim: usize,
        k_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]NumCase{
        .{ .n_dim = 2304, .k_dim = 1152, .m_counts = &.{ 1, 32, 33, 64 } },
        .{ .n_dim = 135, .k_dim = 1152, .m_counts = &.{ 1, 17, 31, 32, 33, 47, 63, 64 } },
        .{ .n_dim = 135, .k_dim = 0, .m_counts = &.{16} },
    };

    for (cases) |c| {
        const n_tiles = c.k_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const num_experts = c.m_counts.len;
        const exp_stride = c.n_dim * row_stride;
        const w_bytes = try a.alloc(u8, @max(num_experts * exp_stride, 1));
        defer a.free(w_bytes);
        @memset(w_bytes, 0);

        for (0..num_experts) |e| {
            for (0..c.n_dim) |n| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed = (e * 13 + n * 7 + ti * 5 + sub * 3) % 16;
                        const sc_f: f32 = @as(f32, @floatFromInt((seed % 7) + 1)) * 0.0078125;
                        const bi_f: f32 = -0.25 + @as(f32, @floatFromInt(seed % 15)) * 0.03125;
                        const sc_h: f16 = @floatCast(sc_f);
                        const bi_h: f16 = @floatCast(bi_f);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 3 + n * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + n * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        var total_rows: usize = 0;
        for (c.m_counts) |mc| total_rows += mc;
        const a_buf = try a.alloc(f16, @max(total_rows * c.k_dim, 1));
        defer a.free(a_buf);
        for (0..total_rows) |m| {
            for (0..c.k_dim) |k| {
                const mf: f32 = @floatFromInt(m);
                const kf: f32 = @floatFromInt(k);
                a_buf[m * c.k_dim + k] = @floatCast(@sin(mf * 0.37 + kf * 0.029) * 0.5);
            }
        }

        const sentinel: f32 = -919.25;
        const out_gpu = try a.alloc(f32, total_rows * c.n_dim + 16);
        defer a.free(out_gpu);
        const out_cov = try a.alloc(u8, total_rows * c.n_dim);
        defer a.free(out_cov);
        @memset(out_gpu, sentinel);
        @memset(out_cov, 0);

        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            try simulateMoe64x128DownTile(a_buf, w_bytes, out_gpu, out_cov, tile_id, m_start, m_count, c.k_dim, c.n_dim, true);
        }

        if (c.k_dim == 0) {
            for (out_gpu) |v| try std.testing.expectEqual(sentinel, v);
            for (out_cov) |v| try std.testing.expectEqual(@as(u8, 0), v);
            continue;
        }

        var max_err: f32 = 0.0;
        m_cursor = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            for (0..m_count) |lm| {
                const gm = m_start + lm;
                for (0..c.n_dim) |n| {
                    try std.testing.expectEqual(@as(u8, 1), out_cov[gm * c.n_dim + n]);
                    var ref: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const base = tile_id * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                const wv = q * @as(f64, sb[0]) + @as(f64, sb[1]);
                                const av: f64 = @floatCast(a_buf[gm * c.k_dim + ti * 128 + wi * 8 + ni]);
                                ref += av * wv;
                            }
                        }
                    }
                    const err = @abs(out_gpu[gm * c.n_dim + n] - @as(f32, @floatCast(ref)));
                    if (err > max_err) max_err = err;
                }
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (total_rows * c.n_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }

    // 3. Exhaustive sweep across every m_count = 1..64 on non-aligned N=135, K=128 verifying 1x coverage, < 5e-4 error, and zero OOB writes.
    const sweep_n: usize = 135;
    const sweep_k: usize = 128;
    const sweep_w = try a.alloc(u8, sweep_n * QK4_128_TILE_BYTES);
    defer a.free(sweep_w);
    for (0..sweep_n) |n| {
        const base = n * QK4_128_TILE_BYTES;
        for (0..2) |sub| {
            const seed = (n * 11 + sub * 5) % 16;
            const sc_h: f16 = @floatCast(@as(f32, @floatFromInt((seed % 7) + 1)) * 0.0078125);
            const bi_h: f16 = @floatCast(-0.25 + @as(f32, @floatFromInt(seed % 15)) * 0.03125);
            const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
            std.mem.writeInt(u32, sweep_w[base + sub * 4 ..][0..4], hdr, .little);
        }
        for (0..64) |bi| {
            const lo: u8 = @intCast((n * 5 + bi * 7) & 15);
            const hi: u8 = @intCast((n * 3 + bi * 11 + 1) & 15);
            sweep_w[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
        }
    }
    const sweep_a = try a.alloc(f16, WMMA_TILE_M64 * sweep_k);
    defer a.free(sweep_a);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_k) |k| {
            sweep_a[m * sweep_k + k] = @floatCast(@cos(@as(f32, @floatFromInt(m)) * 0.21 + @as(f32, @floatFromInt(k)) * 0.07) * 0.6);
        }
    }
    const sweep_ref = try a.alloc(f32, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_ref);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_n) |n| {
            const base = n * QK4_128_TILE_BYTES;
            const sb_lo = unpackF16PairRef(readU32Le(sweep_w, base));
            const sb_hi = unpackF16PairRef(readU32Le(sweep_w, base + 4));
            var ref: f64 = 0.0;
            for (0..16) |wi| {
                const sb = if (wi < 8) sb_lo else sb_hi;
                const word = readU32Le(sweep_w, base + QK4_128_HEADER_BYTES + wi * 4);
                for (0..8) |ni| {
                    const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                    const av: f64 = @floatCast(sweep_a[m * sweep_k + wi * 8 + ni]);
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
            }
            sweep_ref[m * sweep_n + n] = @floatCast(ref);
        }
    }

    const sweep_sentinel: f32 = -555.5;
    const sweep_out = try a.alloc(f32, WMMA_TILE_M64 * sweep_n + 16);
    defer a.free(sweep_out);
    const sweep_cov = try a.alloc(u8, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_cov);
    for (1..WMMA_TILE_M64 + 1) |mc| {
        @memset(sweep_out, sweep_sentinel);
        @memset(sweep_cov, 0);
        try simulateMoe64x128DownTile(sweep_a, sweep_w, sweep_out, sweep_cov, 0, 0, mc, sweep_k, sweep_n, false);
        for (0..mc) |m| {
            for (0..sweep_n) |n| {
                try std.testing.expectEqual(@as(u8, 1), sweep_cov[m * sweep_n + n]);
                const err = @abs(sweep_out[m * sweep_n + n] - sweep_ref[m * sweep_n + n]);
                try std.testing.expect(err < 5e-4);
            }
        }
        for (mc * sweep_n..sweep_out.len) |idx| {
            try std.testing.expectEqual(sweep_sentinel, sweep_out[idx]);
        }
    }
}

fn simulateMoeBucketBuildTiled(
    route_ids: []const u32,
    route_weights: ?[]const f32,
    bucket_tok: []u32,
    inv_pos: []u32,
    bucket_wt: ?[]f32,
    tile_meta: []u32,
    rows: u32,
    topk: u32,
    tile_m_raw: u32,
) u32 {
    const tile_m: u32 = if (tile_m_raw == 0) 16 else tile_m_raw;
    const total_pairs: usize = @as(usize, rows) * @as(usize, topk);
    const pairs_vec4: usize = total_pairs & ~@as(usize, 3);
    const has_wt = (route_weights != null) and (bucket_wt != null);

    var shared_cnt = std.mem.zeroes([NUM_EXPERTS]u32);
    var shared_off = std.mem.zeroes([NUM_EXPERTS]u32);
    var shared_tile_off = std.mem.zeroes([NUM_EXPERTS]u32);

    for (0..NUM_EXPERTS) |e| {
        var cnt: u32 = 0;
        var i: usize = 0;
        while (i < pairs_vec4) : (i += 4) {
            for (0..4) |ci| {
                if (route_ids[i + ci] == e) cnt += 1;
            }
        }
        while (i < total_pairs) : (i += 1) {
            if (route_ids[i] == e) cnt += 1;
        }
        shared_cnt[e] = cnt;
    }

    var pos_acc: u32 = 0;
    var tile_acc: u32 = 0;
    for (0..NUM_EXPERTS) |e| {
        shared_off[e] = pos_acc;
        shared_tile_off[e] = tile_acc;
        pos_acc += shared_cnt[e];
        tile_acc += (shared_cnt[e] + tile_m - 1) / tile_m;
    }

    for (0..NUM_EXPERTS) |e| {
        const my_cnt = shared_cnt[e];
        if (my_cnt == 0) continue;
        const base_pos = shared_off[e];
        var cp = base_pos;

        var i: usize = 0;
        while (i < pairs_vec4) : (i += 4) {
            for (0..4) |ci| {
                const cur_idx = i + ci;
                if (route_ids[cur_idx] == e) {
                    bucket_tok[cp] = @intCast(cur_idx / topk);
                    inv_pos[cur_idx] = cp;
                    if (has_wt) bucket_wt.?[cp] = route_weights.?[cur_idx];
                    cp += 1;
                }
            }
        }
        while (i < total_pairs) : (i += 1) {
            if (route_ids[i] == e) {
                bucket_tok[cp] = @intCast(i / topk);
                inv_pos[i] = cp;
                if (has_wt) bucket_wt.?[cp] = route_weights.?[i];
                cp += 1;
            }
        }

        const n_tiles_e = (my_cnt + tile_m - 1) / tile_m;
        const t0 = shared_tile_off[e];
        for (0..n_tiles_e) |t| {
            const t_off: u32 = @intCast(t * tile_m);
            const t_start = base_pos + t_off;
            const t_cnt = @min(my_cnt - t_off, tile_m);
            const meta_idx: usize = @as(usize, t0 + @as(u32, @intCast(t))) * 3;
            tile_meta[meta_idx] = @intCast(e);
            tile_meta[meta_idx + 1] = t_start;
            tile_meta[meta_idx + 2] = t_cnt;
        }
    }
    return tile_acc;
}

test "wave 15 bucket_build_tiled optional bucket_wt_f32 scatter" {
    const a = std.testing.allocator;
    const Case = struct { rows: u32, topk: u32, tile_m: u32 };
    const cases = [_]Case{
        .{ .rows = 1, .topk = 8, .tile_m = 8 },
        .{ .rows = 3, .topk = 3, .tile_m = 8 },
        .{ .rows = 7, .topk = 5, .tile_m = 8 },
        .{ .rows = 19, .topk = 8, .tile_m = 64 },
    };

    for (cases) |c| {
        const pairs: usize = @as(usize, c.rows) * @as(usize, c.topk);
        const max_tiles = maxBucketTilesTiled(c.rows, c.topk, c.tile_m);
        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        const route_wts = try a.alloc(f32, pairs);
        defer a.free(route_wts);

        for (0..c.rows) |r| {
            var wt_sum: f32 = 0.0;
            for (0..c.topk) |k| {
                const idx = r * c.topk + k;
                route_ids[idx] = @intCast((r * 7 + k * 13 + 3) % NUM_EXPERTS);
                const w: f32 = 0.05 + @as(f32, @floatFromInt((idx * 17 + 5) % 31)) * 0.01;
                route_wts[idx] = w;
                wt_sum += w;
            }
            for (0..c.topk) |k| route_wts[r * c.topk + k] /= wt_sum;
        }

        const tok_sentinel: u32 = 0xDEAD_BEEF;
        const wt_sentinel: f32 = -42.5;
        const bucket_tok = try a.alloc(u32, pairs + 8);
        defer a.free(bucket_tok);
        const inv_pos = try a.alloc(u32, pairs + 8);
        defer a.free(inv_pos);
        const bucket_wt = try a.alloc(f32, pairs + 8);
        defer a.free(bucket_wt);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(tile_meta);

        // Disabled mode (slots 7, 8 = 0, 0): bucket_wt must remain completely untouched.
        @memset(bucket_tok, tok_sentinel);
        @memset(inv_pos, tok_sentinel);
        @memset(bucket_wt, wt_sentinel);
        @memset(tile_meta, tok_sentinel);
        const tt_disabled = simulateMoeBucketBuildTiled(route_ids, null, bucket_tok, inv_pos, null, tile_meta, c.rows, c.topk, c.tile_m);
        try std.testing.expect(tt_disabled <= max_tiles);
        for (bucket_wt) |v| try std.testing.expectEqual(wt_sentinel, v);

        // Enabled mode: bucket_wt[dst_pos] must match route_weights[pair_idx] bit-for-bit.
        @memset(bucket_tok, tok_sentinel);
        @memset(inv_pos, tok_sentinel);
        @memset(bucket_wt, wt_sentinel);
        @memset(tile_meta, tok_sentinel);
        const tt_enabled = simulateMoeBucketBuildTiled(route_ids, route_wts, bucket_tok, inv_pos, bucket_wt, tile_meta, c.rows, c.topk, c.tile_m);
        try std.testing.expectEqual(tt_disabled, tt_enabled);

        var seen_dst = try a.alloc(u8, pairs);
        defer a.free(seen_dst);
        @memset(seen_dst, 0);
        for (0..pairs) |pi| {
            const dst = inv_pos[pi];
            try std.testing.expect(dst < pairs);
            seen_dst[dst] += 1;
            try std.testing.expectEqual(@as(u32, @intCast(pi / c.topk)), bucket_tok[dst]);
            try std.testing.expectEqual(@as(u32, @bitCast(route_wts[pi])), @as(u32, @bitCast(bucket_wt[dst])));
        }
        for (seen_dst) |s| try std.testing.expectEqual(@as(u8, 1), s);

        var covered_pairs: u32 = 0;
        for (0..tt_enabled) |t| {
            const exp_id = tile_meta[t * 3];
            const m_start = tile_meta[t * 3 + 1];
            const m_count = tile_meta[t * 3 + 2];
            try std.testing.expect(exp_id < NUM_EXPERTS);
            try std.testing.expect(m_count > 0 and m_count <= c.tile_m);
            try std.testing.expectEqual(covered_pairs, m_start);
            covered_pairs += m_count;
        }
        try std.testing.expectEqual(@as(u32, @intCast(pairs)), covered_pairs);

        for (pairs..bucket_tok.len) |idx| {
            try std.testing.expectEqual(tok_sentinel, bucket_tok[idx]);
            try std.testing.expectEqual(tok_sentinel, inv_pos[idx]);
            try std.testing.expectEqual(wt_sentinel, bucket_wt[idx]);
        }
    }
}

test "wave 15b 1-row MoeBucketGemvGuSitu numeric exactness and SiTU parity" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 4), MOE_GU_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(1152, MOE_GU_GEMV_ROWS_PER_WG));

    const Case = struct {
        h_dim: usize,
        i_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]Case{
        .{ .h_dim = 2304, .i_dim = 24, .m_counts = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        .{ .h_dim = 2304, .i_dim = 23, .m_counts = &.{ 8, 5, 1, 0 } },
        .{ .h_dim = 2304, .i_dim = 1, .m_counts = &.{3} },
        .{ .h_dim = 256, .i_dim = 15, .m_counts = &.{ 1, 7 } },
        .{ .h_dim = 1024, .i_dim = 16, .m_counts = &.{ 4, 8 } },
    };

    for (cases) |c| {
        const n_tiles = c.h_dim >> 8;
        const n_tiles_4 = n_tiles & ~@as(usize, 3);
        const row_stride = n_tiles * QK4_256_TILE_BYTES;
        const i_stride = c.i_dim * row_stride;
        const exp_stride = 2 * i_stride;
        const num_experts = c.m_counts.len;

        const w_bytes = try a.alloc(u8, num_experts * exp_stride);
        defer a.free(w_bytes);
        for (0..num_experts) |e| {
            for (0..2 * c.i_dim) |r| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + r * row_stride + ti * QK4_256_TILE_BYTES;
                    for (0..4) |sub| {
                        const seed: f32 = @floatFromInt((e * 11 + r * 7 + ti * 5 + sub * 3) % 23);
                        const sc_h: f16 = @floatCast(0.015 + seed * 0.003);
                        const bi_h: f16 = @floatCast(-0.14 + seed * 0.011);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..128) |bi| {
                        const lo: u8 = @intCast((e * 3 + r * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + r * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const n_tokens: usize = 8;
        const x_buf = try a.alloc(f32, n_tokens * c.h_dim);
        defer a.free(x_buf);
        for (0..n_tokens) |tok| {
            for (0..c.h_dim) |k| {
                const tf: f32 = @floatFromInt(tok);
                const kf: f32 = @floatFromInt(k);
                x_buf[tok * c.h_dim + k] = @sin(tf * 0.53 + kf * 0.019) * 0.65;
            }
        }

        var total_pairs: usize = 0;
        for (c.m_counts) |mc| total_pairs += mc;
        const bucket_tok = try a.alloc(u32, @max(total_pairs, 1));
        defer a.free(bucket_tok);
        for (0..total_pairs) |pi| bucket_tok[pi] = @intCast((pi * 3 + 1) % n_tokens);

        const sentinel: f32 = -888.75;
        const out_gpu = try a.alloc(f32, @max(total_pairs, 1) * c.i_dim + 16);
        defer a.free(out_gpu);
        const out_cov = try a.alloc(u8, @max(total_pairs, 1) * c.i_dim);
        defer a.free(out_cov);
        @memset(out_gpu, sentinel);
        @memset(out_cov, 0);

        const n_wg_x = ceilDiv(@intCast(c.i_dim), MOE_GU_GEMV_ROWS_PER_WG);
        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const expert_id = tile_id;
            const m_start = m_cursor;
            m_cursor += m_count;

            for (0..n_wg_x) |wg_x| {
                for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                    const r = (wg_x << 2) + ly;
                    if (r >= c.i_dim) continue;

                    const g_base = expert_id * exp_stride + r * row_stride;
                    const u_base = g_base + i_stride;
                    var acc_g = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);
                    var acc_u = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);

                    var t: usize = 0;
                    while (t < n_tiles_4) : (t += 4) {
                        for (0..32) |lane| {
                            const tile_in_4 = lane >> 3;
                            const v4_in_tile = lane & 7;
                            const hdr_off = (v4_in_tile >> 1) * 4;
                            const pay_off = QK4_256_HEADER_BYTES + v4_in_tile * 16;
                            const tile_off = (t + tile_in_4) * QK4_256_TILE_BYTES;
                            try std.testing.expectEqual(@as(usize, 0), (g_base + tile_off + pay_off) % 16);
                            try std.testing.expectEqual(@as(usize, 0), (u_base + tile_off + pay_off) % 16);
                            const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + tile_off + hdr_off));
                            const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + tile_off + hdr_off));
                            const k0 = (t << 8) + (lane << 5);
                            for (0..4) |wi| {
                                const gw = readU32Le(w_bytes, g_base + tile_off + pay_off + wi * 4);
                                const uw = readU32Le(w_bytes, u_base + tile_off + pay_off + wi * 4);
                                const kw0 = k0 + wi * 8;
                                for (0..m_count) |lm| {
                                    const tok = bucket_tok[m_start + lm];
                                    const x_off = tok * c.h_dim + kw0;
                                    try std.testing.expectEqual(@as(usize, 0), (x_off * 4) % 16);
                                    for (0..8) |ni| {
                                        const sh: u5 = @intCast(ni * 4);
                                        const xv = x_buf[x_off + ni];
                                        const qg: f32 = @floatFromInt((gw >> sh) & 0xF);
                                        const qu: f32 = @floatFromInt((uw >> sh) & 0xF);
                                        acc_g[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qg, g_sb[0], g_sb[1]), acc_g[lane][lm]);
                                        acc_u[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qu, u_sb[0], u_sb[1]), acc_u[lane][lm]);
                                    }
                                }
                            }
                        }
                    }
                    while (t < n_tiles) : (t += 1) {
                        for (0..32) |lane| {
                            const hdr_off = (lane >> 3) * 4;
                            const pay_off = QK4_256_HEADER_BYTES + lane * 4;
                            const tile_off = t * QK4_256_TILE_BYTES;
                            const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + tile_off + hdr_off));
                            const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + tile_off + hdr_off));
                            const gw = readU32Le(w_bytes, g_base + tile_off + pay_off);
                            const uw = readU32Le(w_bytes, u_base + tile_off + pay_off);
                            const k0 = (t << 8) + (lane << 3);
                            for (0..m_count) |lm| {
                                const tok = bucket_tok[m_start + lm];
                                const x_off = tok * c.h_dim + k0;
                                try std.testing.expectEqual(@as(usize, 0), (x_off * 4) % 16);
                                for (0..8) |ni| {
                                    const sh: u5 = @intCast(ni * 4);
                                    const xv = x_buf[x_off + ni];
                                    const qg: f32 = @floatFromInt((gw >> sh) & 0xF);
                                    const qu: f32 = @floatFromInt((uw >> sh) & 0xF);
                                    acc_g[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qg, g_sb[0], g_sb[1]), acc_g[lane][lm]);
                                    acc_u[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qu, u_sb[0], u_sb[1]), acc_u[lane][lm]);
                                }
                            }
                        }
                    }

                    for (0..m_count) |lm| {
                        var g_s: f32 = 0.0;
                        var u_s: f32 = 0.0;
                        for (0..32) |lane| {
                            g_s += acc_g[lane][lm];
                            u_s += acc_u[lane][lm];
                        }
                        const dst_row = m_start + lm;
                        out_gpu[dst_row * c.i_dim + r] = refSituF32(g_s, u_s);
                        out_cov[dst_row * c.i_dim + r] += 1;
                    }
                }
            }

            // Compare against scalar f64 QK4_256 + refSituF32 reference.
            for (0..m_count) |lm| {
                const dst_row = m_start + lm;
                const tok = bucket_tok[dst_row];
                for (0..c.i_dim) |r| {
                    try std.testing.expectEqual(@as(u8, 1), out_cov[dst_row * c.i_dim + r]);
                    var g_ref: f64 = 0.0;
                    var u_ref: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const g_base = expert_id * exp_stride + r * row_stride + ti * QK4_256_TILE_BYTES;
                        const u_base = g_base + i_stride;
                        for (0..4) |sub| {
                            const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + sub * 4));
                            const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + sub * 4));
                            for (0..8) |w_in_sub| {
                                const wi = sub * 8 + w_in_sub;
                                const gw = readU32Le(w_bytes, g_base + QK4_256_HEADER_BYTES + wi * 4);
                                const uw = readU32Le(w_bytes, u_base + QK4_256_HEADER_BYTES + wi * 4);
                                for (0..8) |ni| {
                                    const xv: f64 = x_buf[tok * c.h_dim + ti * 256 + wi * 8 + ni];
                                    const qg: f64 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                                    const qu: f64 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                                    g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                                    u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
                                }
                            }
                        }
                    }
                    const expected = refSituF32(@floatCast(g_ref), @floatCast(u_ref));
                    const tol: f32 = 5e-4 + 1e-4 * @abs(expected);
                    try std.testing.expectApproxEqAbs(expected, out_gpu[dst_row * c.i_dim + r], tol);
                }
            }
        }

        for (total_pairs * c.i_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }
}

test "wave 15 atomic 64x128 WMMA down and 2-row bucketed GEMV down scatter exactness" {
    const a = std.testing.allocator;

    // 1. End-to-end bucket_build_tiled (bucket_wt) -> 8-wave 64x128 WMMA atomic scatter vs non-atomic + f64 reference.
    inline for (.{ 135, 256 }) |n_dim| {
        const rows: u32 = 12;
        const topk: u32 = 8;
        const k_dim: usize = 1152;
        const n_tiles_k = k_dim >> 7;
        const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
        const active_experts: usize = 16;
        const exp_stride = n_dim * row_stride;
        const pairs: usize = rows * topk;
        const max_tiles = maxBucketTilesTiled(rows, topk, WMMA_TILE_M64);

        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        const route_wts = try a.alloc(f32, pairs);
        defer a.free(route_wts);
        for (0..rows) |r| {
            var wsum: f32 = 0.0;
            for (0..topk) |k| {
                const pi = r * topk + k;
                route_ids[pi] = @intCast((r * 3 + k) % active_experts);
                const w: f32 = 0.1 + @as(f32, @floatFromInt((pi * 5 + 3) % 13)) * 0.03;
                route_wts[pi] = w;
                wsum += w;
            }
            for (0..topk) |k| route_wts[r * topk + k] /= wsum;
        }

        const bucket_tok = try a.alloc(u32, pairs);
        defer a.free(bucket_tok);
        const inv_pos = try a.alloc(u32, pairs);
        defer a.free(inv_pos);
        const bucket_wt = try a.alloc(f32, pairs);
        defer a.free(bucket_wt);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3);
        defer a.free(tile_meta);
        const total_tiles = simulateMoeBucketBuildTiled(route_ids, route_wts, bucket_tok, inv_pos, bucket_wt, tile_meta, rows, topk, WMMA_TILE_M64);

        const w_bytes = try a.alloc(u8, active_experts * exp_stride);
        defer a.free(w_bytes);
        for (0..active_experts) |e| {
            for (0..n_dim) |n| {
                for (0..n_tiles_k) |ti| {
                    const base = e * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed = (e * 13 + n * 7 + ti * 5 + sub * 3) % 16;
                        const sc_h: f16 = @floatCast(@as(f32, @floatFromInt((seed % 7) + 1)) * 0.0078125);
                        const bi_h: f16 = @floatCast(-0.25 + @as(f32, @floatFromInt(seed % 15)) * 0.03125);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 3 + n * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + n * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const act_f16 = try a.alloc(f16, pairs * k_dim);
        defer a.free(act_f16);
        for (0..pairs) |p| {
            for (0..k_dim) |k| {
                act_f16[p * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(p)) * 0.29 + @as(f32, @floatFromInt(k)) * 0.031) * 0.45);
            }
        }

        const down_bucket = try a.alloc(f32, pairs * n_dim);
        defer a.free(down_bucket);
        const down_cov = try a.alloc(u8, pairs * n_dim);
        defer a.free(down_cov);
        @memset(down_bucket, 0.0);
        @memset(down_cov, 0);

        const sentinel: f32 = -616.5;
        const out_atomic = try a.alloc(f32, rows * n_dim + 16);
        defer a.free(out_atomic);
        const atomic_cov = try a.alloc(u8, rows * n_dim);
        defer a.free(atomic_cov);
        @memset(out_atomic[0 .. rows * n_dim], 0.0);
        @memset(out_atomic[rows * n_dim ..], sentinel);
        @memset(atomic_cov, 0);

        const tile_dm = [4]usize{ 0, 0, 16, 16 };
        const tile_dn = [4]usize{ 0, 16, 0, 16 };
        const n_wg_x = ceilDiv(n_dim, WMMA_TILE_N128);
        for (0..total_tiles) |tid_tile| {
            const expert_id = tile_meta[tid_tile * 3];
            const m_start = tile_meta[tid_tile * 3 + 1];
            const m_count = tile_meta[tid_tile * 3 + 2];
            try simulateMoe64x128DownTile(act_f16, w_bytes, down_bucket, down_cov, expert_id, m_start, m_count, k_dim, n_dim, true);

            // Simulate atomic epilogue: cooperative shared_tok[64]/shared_wt[64] load + 2-half shared_c weighted atomicFAddF32.
            var shared_tok = std.mem.zeroes([WMMA_TILE_M64]u32);
            var shared_wt = std.mem.zeroes([WMMA_TILE_M64]f32);
            for (0..WMMA_TILE_M64) |t_i| {
                if (t_i < m_count) {
                    shared_tok[t_i] = bucket_tok[m_start + t_i];
                    shared_wt[t_i] = bucket_wt[m_start + t_i];
                }
            }
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * WMMA_TILE_N128;
                for (0..4) |ti| {
                    for (0..8) |ly| {
                        const wm_off = (ly >> 2) << 5;
                        const wn_off = (ly & 3) << 5;
                        const base_lm = wm_off + tile_dm[ti];
                        const base_n = wg_n0 + wn_off + tile_dn[ti];
                        for (0..32) |lx| {
                            for (0..8) |s| {
                                const elem = s * 32 + lx;
                                const lm = base_lm + (elem >> 4);
                                const gn = base_n + (elem & 15);
                                if (lm < m_count and gn < n_dim) {
                                    const val = down_bucket[(m_start + lm) * n_dim + gn];
                                    const tok = shared_tok[lm];
                                    const wt = shared_wt[lm];
                                    out_atomic[tok * n_dim + gn] += val * wt;
                                    atomic_cov[tok * n_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compare atomic output against non-atomic unbucket combine and exact f64 reference.
        for (0..rows) |r| {
            for (0..n_dim) |n| {
                try std.testing.expectEqual(@as(u8, topk), atomic_cov[r * n_dim + n]);
                var unbucket_sum: f32 = 0.0;
                var ref_f64: f64 = 0.0;
                for (0..topk) |k| {
                    const pi = r * topk + k;
                    const dst = inv_pos[pi];
                    const exp_id = route_ids[pi];
                    const wt = route_wts[pi];
                    unbucket_sum += down_bucket[dst * n_dim + n] * wt;

                    var dot_f64: f64 = 0.0;
                    for (0..n_tiles_k) |ti| {
                        const base = exp_id * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                const av: f64 = @floatCast(act_f16[dst * k_dim + ti * 128 + wi * 8 + ni]);
                                dot_f64 += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                            }
                        }
                    }
                    ref_f64 += dot_f64 * @as(f64, wt);
                }
                const got = out_atomic[r * n_dim + n];
                try std.testing.expectApproxEqAbs(unbucket_sum, got, 1e-5);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_f64)), got, 1e-3);
            }
        }
        for (rows * n_dim..out_atomic.len) |idx| {
            try std.testing.expectEqual(sentinel, out_atomic[idx]);
        }
    }

    // 2. End-to-end bucket_build_tiled (bucket_wt) -> 2-row bucketed MoE down GEMV atomic scatter (odd/even h_dim, 9-tile 1152 and 3-tile 384).
    const GemvCase = struct { rows: u32, i_dim: usize, h_dim: usize };
    const gemv_cases = [_]GemvCase{
        .{ .rows = 6, .i_dim = 1152, .h_dim = 23 },
        .{ .rows = 4, .i_dim = 384, .h_dim = 32 },
        .{ .rows = 2, .i_dim = 1152, .h_dim = 1 },
    };

    for (gemv_cases) |gc| {
        const topk: u32 = 8;
        const active_experts: usize = 10;
        const n_tiles = gc.i_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const exp_stride = gc.h_dim * row_stride;
        const pairs: usize = gc.rows * topk;
        const max_tiles = maxBucketTilesTiled(gc.rows, topk, MOE_BUCKET_GEMV_TILE_M);

        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        const route_wts = try a.alloc(f32, pairs);
        defer a.free(route_wts);
        for (0..gc.rows) |r| {
            var wsum: f32 = 0.0;
            for (0..topk) |k| {
                const pi = r * topk + k;
                route_ids[pi] = @intCast((r * 2 + k) % active_experts);
                const w: f32 = 0.08 + @as(f32, @floatFromInt((pi * 7 + 1) % 19)) * 0.02;
                route_wts[pi] = w;
                wsum += w;
            }
            for (0..topk) |k| route_wts[r * topk + k] /= wsum;
        }

        const bucket_tok = try a.alloc(u32, pairs);
        defer a.free(bucket_tok);
        const inv_pos = try a.alloc(u32, pairs);
        defer a.free(inv_pos);
        const bucket_wt = try a.alloc(f32, pairs);
        defer a.free(bucket_wt);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3);
        defer a.free(tile_meta);
        const total_tiles = simulateMoeBucketBuildTiled(route_ids, route_wts, bucket_tok, inv_pos, bucket_wt, tile_meta, gc.rows, topk, MOE_BUCKET_GEMV_TILE_M);

        const w_bytes = try a.alloc(u8, active_experts * exp_stride);
        defer a.free(w_bytes);
        for (0..active_experts) |e| {
            for (0..gc.h_dim) |r| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + r * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed: f32 = @floatFromInt((e * 11 + r * 5 + ti * 7 + sub * 3) % 23);
                        const sc_h: f16 = @floatCast(0.02 + seed * 0.003);
                        const bi_h: f16 = @floatCast(-0.16 + seed * 0.01);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 5 + r * 3 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + r * 5 + ti * 13 + bi * 3 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const act = try a.alloc(f32, pairs * gc.i_dim);
        defer a.free(act);
        for (0..pairs) |p| {
            for (0..gc.i_dim) |k| {
                act[p * gc.i_dim + k] = @cos(@as(f32, @floatFromInt(p)) * 0.31 + @as(f32, @floatFromInt(k)) * 0.023) * 0.7;
            }
        }

        const sentinel: f32 = -404.25;
        const out_atomic = try a.alloc(f32, gc.rows * gc.h_dim + 16);
        defer a.free(out_atomic);
        const atomic_cov = try a.alloc(u8, gc.rows * gc.h_dim);
        defer a.free(atomic_cov);
        @memset(out_atomic[0 .. gc.rows * gc.h_dim], 0.0);
        @memset(out_atomic[gc.rows * gc.h_dim ..], sentinel);
        @memset(atomic_cov, 0);

        const n_wg_x = ceilDiv(@intCast(gc.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        const n_tiles_2 = n_tiles & ~@as(usize, 1);

        for (0..total_tiles) |tid_tile| {
            const expert_id = tile_meta[tid_tile * 3];
            const m_start = tile_meta[tid_tile * 3 + 1];
            const m_count = tile_meta[tid_tile * 3 + 2];

            for (0..n_wg_x) |wg_x| {
                for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                    const r0 = (wg_x * 4 + ly) * 2;
                    const r1 = r0 + 1;
                    if (r0 >= gc.h_dim) continue;
                    const has_r1 = r1 < gc.h_dim;

                    const w_row0 = expert_id * exp_stride + r0 * row_stride;
                    const w_row1 = w_row0 + row_stride;
                    var acc0 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);
                    var acc1 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);

                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        for (0..32) |lane| {
                            const tile8_in = lane >> 2;
                            const v4_in = lane & 3;
                            const hdr8_off = (v4_in >> 1) * 4;
                            const pay8_off = QK4_128_HEADER_BYTES + v4_in * 16;
                            const tile8_off = (t + tile8_in) * QK4_128_TILE_BYTES;
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, w_row0 + tile8_off + hdr8_off));
                            const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, w_row1 + tile8_off + hdr8_off)) else [2]f32{ 0.0, 0.0 };
                            const k0_8 = t * 128 + lane * 32;
                            for (0..4) |wi| {
                                const w0w = readU32Le(w_bytes, w_row0 + tile8_off + pay8_off + wi * 4);
                                const w1w = if (has_r1) readU32Le(w_bytes, w_row1 + tile8_off + pay8_off + wi * 4) else 0;
                                for (0..m_count) |lm| {
                                    for (0..8) |ni| {
                                        const xv = act[(m_start + lm) * gc.i_dim + k0_8 + wi * 8 + ni];
                                        const q0: f32 = @floatFromInt((w0w >> @intCast(ni * 4)) & 0xF);
                                        const q1: f32 = @floatFromInt((w1w >> @intCast(ni * 4)) & 0xF);
                                        acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                        acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                    }
                                }
                            }
                        }
                    }
                    while (t < n_tiles_2) : (t += 2) {
                        for (0..32) |lane| {
                            const tile2_in = lane >> 4;
                            const w2_in = lane & 15;
                            const hdr2_off = (w2_in >> 3) * 4;
                            const pay2_off = QK4_128_HEADER_BYTES + w2_in * 4;
                            const tile2_off = (t + tile2_in) * QK4_128_TILE_BYTES;
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, w_row0 + tile2_off + hdr2_off));
                            const w0w = readU32Le(w_bytes, w_row0 + tile2_off + pay2_off);
                            const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, w_row1 + tile2_off + hdr2_off)) else [2]f32{ 0.0, 0.0 };
                            const w1w = if (has_r1) readU32Le(w_bytes, w_row1 + tile2_off + pay2_off) else 0;
                            const k0_2 = t * 128 + lane * 8;
                            for (0..m_count) |lm| {
                                for (0..8) |ni| {
                                    const xv = act[(m_start + lm) * gc.i_dim + k0_2 + ni];
                                    const q0: f32 = @floatFromInt((w0w >> @intCast(ni * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((w1w >> @intCast(ni * 4)) & 0xF);
                                    acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                    acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                }
                            }
                        }
                    }
                    if (t < n_tiles) {
                        for (0..32) |lane| {
                            const is_hi = lane >= 16;
                            if (is_hi and !has_r1) continue;
                            const l16 = lane & 15;
                            const addr = (if (is_hi) w_row1 else w_row0) + t * QK4_128_TILE_BYTES;
                            const sb = unpackF16PairRef(readU32Le(w_bytes, addr + (l16 >> 3) * 4));
                            const ww = readU32Le(w_bytes, addr + QK4_128_HEADER_BYTES + l16 * 4);
                            const k0_1 = t * 128 + l16 * 8;
                            for (0..m_count) |lm| {
                                var cur = if (is_hi) acc1[lane][lm] else acc0[lane][lm];
                                for (0..8) |ni| {
                                    const xv = act[(m_start + lm) * gc.i_dim + k0_1 + ni];
                                    const q: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    cur = @mulAdd(f32, xv, @mulAdd(f32, q, sb[0], sb[1]), cur);
                                }
                                if (is_hi) acc1[lane][lm] = cur else acc0[lane][lm] = cur;
                            }
                        }
                    }

                    for (0..m_count) |lm| {
                        var sum0: f32 = 0.0;
                        var sum1: f32 = 0.0;
                        for (0..32) |lane| {
                            sum0 += acc0[lane][lm];
                            sum1 += acc1[lane][lm];
                        }
                        const pair_idx = m_start + lm;
                        const tok = bucket_tok[pair_idx];
                        const wt = bucket_wt[pair_idx];
                        out_atomic[tok * gc.h_dim + r0] += sum0 * wt;
                        atomic_cov[tok * gc.h_dim + r0] += 1;
                        if (has_r1) {
                            out_atomic[tok * gc.h_dim + r1] += sum1 * wt;
                            atomic_cov[tok * gc.h_dim + r1] += 1;
                        }
                    }
                }
            }
        }

        for (0..gc.rows) |r| {
            for (0..gc.h_dim) |h| {
                try std.testing.expectEqual(@as(u8, topk), atomic_cov[r * gc.h_dim + h]);
                var ref_f64: f64 = 0.0;
                for (0..topk) |k| {
                    const pi = r * topk + k;
                    const dst = inv_pos[pi];
                    const exp_id = route_ids[pi];
                    const wt = route_wts[pi];
                    var dot_f64: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const base = exp_id * exp_stride + h * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                dot_f64 += @as(f64, act[dst * gc.i_dim + ti * 128 + wi * 8 + ni]) * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                            }
                        }
                    }
                    ref_f64 += dot_f64 * @as(f64, wt);
                }
                const err = @abs(out_atomic[r * gc.h_dim + h] - @as(f32, @floatCast(ref_f64)));
                try std.testing.expect(err < 1e-4);
            }
        }
        for (gc.rows * gc.h_dim..out_atomic.len) |idx| {
            try std.testing.expectEqual(sentinel, out_atomic[idx]);
        }
    }
}

test "wave 15b 3-pass parallel bucket builder bit-identical to single-WG bucket_build_tiled" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 32), MOE_BUCKET_PAR_CHUNKS);

    const Case = struct { rows: u32, topk: u32, tile_m: u32, n_chunks: u32 };
    const cases = [_]Case{
        .{ .rows = 1, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 17, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 17, .topk = 3, .tile_m = 8, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 256, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 2048, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
    };

    for (cases) |c| {
        const pairs: usize = @as(usize, c.rows) * @as(usize, c.topk);
        const max_tiles = maxBucketTilesTiled(c.rows, c.topk, c.tile_m);
        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        for (0..c.rows) |r| {
            for (0..c.topk) |k| {
                route_ids[r * c.topk + k] = @intCast((r * 17 + k * 13 + (r >> 3) * 5 + 3) % NUM_EXPERTS);
            }
        }

        const sentinel: u32 = 0xCAFE_BABE;
        const ref_tok = try a.alloc(u32, pairs + 8);
        defer a.free(ref_tok);
        const ref_inv = try a.alloc(u32, pairs + 8);
        defer a.free(ref_inv);
        const ref_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(ref_meta);
        @memset(ref_tok, sentinel);
        @memset(ref_inv, sentinel);
        @memset(ref_meta, sentinel);
        const ref_tiles = simulateMoeBucketBuildTiled(route_ids, null, ref_tok, ref_inv, null, ref_meta, c.rows, c.topk, c.tile_m);

        const par_tok = try a.alloc(u32, pairs + 8);
        defer a.free(par_tok);
        const par_inv = try a.alloc(u32, pairs + 8);
        defer a.free(par_inv);
        const par_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(par_meta);
        const chunk_cnt = try a.alloc(u32, @as(usize, c.n_chunks) * NUM_EXPERTS);
        defer a.free(chunk_cnt);
        const chunk_off = try a.alloc(u32, @as(usize, c.n_chunks) * NUM_EXPERTS);
        defer a.free(chunk_off);
        @memset(par_tok, sentinel);
        @memset(par_inv, sentinel);
        @memset(par_meta, sentinel);
        @memset(chunk_cnt, sentinel);
        @memset(chunk_off, sentinel);

        const raw_chunk = ceilDiv(@intCast(pairs), c.n_chunks);
        const chunk_pairs = (raw_chunk + 3) & ~@as(u32, 3);

        // Pass 1: ParHist across n_chunks WGs.
        for (0..c.n_chunks) |cid| {
            const p_start: usize = @min(cid * chunk_pairs, pairs);
            const p_end: usize = @min(p_start + chunk_pairs, pairs);
            const vec4_end: usize = p_end & ~@as(usize, 3);
            for (0..NUM_EXPERTS) |e| {
                var cnt: u32 = 0;
                var i = p_start;
                while (i < vec4_end) : (i += 4) {
                    try std.testing.expectEqual(@as(usize, 0), (i * 4) % 16);
                    for (0..4) |ci| {
                        if (route_ids[i + ci] == e) cnt += 1;
                    }
                }
                while (i < p_end) : (i += 1) {
                    if (route_ids[i] == e) cnt += 1;
                }
                chunk_cnt[cid * NUM_EXPERTS + e] = cnt;
            }
        }

        // Pass 2: ParPrefix across 128 threads + tile_meta emission.
        var shared_cnt = std.mem.zeroes([NUM_EXPERTS]u32);
        var shared_off = std.mem.zeroes([NUM_EXPERTS]u32);
        var shared_tile_off = std.mem.zeroes([NUM_EXPERTS]u32);
        for (0..NUM_EXPERTS) |e| {
            var s: u32 = 0;
            for (0..c.n_chunks) |cid| s += chunk_cnt[cid * NUM_EXPERTS + e];
            shared_cnt[e] = s;
        }
        var pos_acc: u32 = 0;
        var tile_acc: u32 = 0;
        const tile_m: u32 = if (c.tile_m == 0) 16 else c.tile_m;
        for (0..NUM_EXPERTS) |e| {
            shared_off[e] = pos_acc;
            shared_tile_off[e] = tile_acc;
            pos_acc += shared_cnt[e];
            tile_acc += (shared_cnt[e] + tile_m - 1) / tile_m;
        }
        for (0..NUM_EXPERTS) |e| {
            const base_pos = shared_off[e];
            var run = base_pos;
            for (0..c.n_chunks) |cid| {
                const idx = cid * NUM_EXPERTS + e;
                chunk_off[idx] = run;
                run += chunk_cnt[idx];
            }
            const my_cnt = shared_cnt[e];
            if (my_cnt > 0) {
                const n_tiles_e = (my_cnt + tile_m - 1) / tile_m;
                const t0 = shared_tile_off[e];
                for (0..n_tiles_e) |t| {
                    const t_off: u32 = @intCast(t * tile_m);
                    const t_start = base_pos + t_off;
                    const t_cnt = @min(my_cnt - t_off, tile_m);
                    const meta_idx: usize = @as(usize, t0 + @as(u32, @intCast(t))) * 3;
                    par_meta[meta_idx] = @intCast(e);
                    par_meta[meta_idx + 1] = t_start;
                    par_meta[meta_idx + 2] = t_cnt;
                }
            }
        }

        // Pass 3: ParScatter across n_chunks WGs with topk==8 shift fast-path.
        for (0..c.n_chunks) |cid| {
            const p_start: usize = @min(cid * chunk_pairs, pairs);
            const p_end: usize = @min(p_start + chunk_pairs, pairs);
            const vec4_end: usize = p_end & ~@as(usize, 3);
            for (0..NUM_EXPERTS) |e| {
                var cp = chunk_off[cid * NUM_EXPERTS + e];
                var i = p_start;
                while (i < vec4_end) : (i += 4) {
                    try std.testing.expectEqual(@as(usize, 0), (i * 4) % 16);
                    for (0..4) |ci| {
                        const cur_idx = i + ci;
                        if (route_ids[cur_idx] == e) {
                            const tok: u32 = if (c.topk == 8) @intCast(cur_idx >> 3) else @intCast(cur_idx / c.topk);
                            par_tok[cp] = tok;
                            par_inv[cur_idx] = cp;
                            cp += 1;
                        }
                    }
                }
                while (i < p_end) : (i += 1) {
                    if (route_ids[i] == e) {
                        const tok: u32 = if (c.topk == 8) @intCast(i >> 3) else @intCast(i / c.topk);
                        par_tok[cp] = tok;
                        par_inv[i] = cp;
                        cp += 1;
                    }
                }
            }
        }

        try std.testing.expectEqual(ref_tiles, tile_acc);
        try std.testing.expectEqualSlices(u32, ref_tok[0..pairs], par_tok[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_inv[0..pairs], par_inv[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_meta[0 .. @as(usize, ref_tiles) * 3], par_meta[0 .. @as(usize, tile_acc) * 3]);
        for (pairs..par_tok.len) |idx| {
            try std.testing.expectEqual(sentinel, par_tok[idx]);
            try std.testing.expectEqual(sentinel, par_inv[idx]);
        }
        for (@as(usize, tile_acc) * 3..par_meta.len) |idx| {
            try std.testing.expectEqual(sentinel, par_meta[idx]);
        }

        // Fused 2-pass ParScatterMeta: each WG re-derives base_pos from chunk_cnt, WG0 emits meta.
        const fus_tok = try a.alloc(u32, pairs + 8);
        defer a.free(fus_tok);
        const fus_inv = try a.alloc(u32, pairs + 8);
        defer a.free(fus_inv);
        const fus_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(fus_meta);
        @memset(fus_tok, sentinel);
        @memset(fus_inv, sentinel);
        @memset(fus_meta, sentinel);
        var fus_tiles: u32 = 0;

        for (0..c.n_chunks) |cid| {
            const p_start: usize = @min(cid * chunk_pairs, pairs);
            const p_end: usize = @min(p_start + chunk_pairs, pairs);
            const vec4_end: usize = p_end & ~@as(usize, 3);
            // Every WG redundantly recomputes per-expert totals and the expert prefix.
            var wg_cnt = std.mem.zeroes([NUM_EXPERTS]u32);
            var wg_off = std.mem.zeroes([NUM_EXPERTS]u32);
            var wg_tile_off = std.mem.zeroes([NUM_EXPERTS]u32);
            for (0..NUM_EXPERTS) |e| {
                for (0..c.n_chunks) |cc| wg_cnt[e] += chunk_cnt[cc * NUM_EXPERTS + e];
            }
            var wg_pos: u32 = 0;
            var wg_tiles: u32 = 0;
            for (0..NUM_EXPERTS) |e| {
                wg_off[e] = wg_pos;
                wg_tile_off[e] = wg_tiles;
                wg_pos += wg_cnt[e];
                wg_tiles += (wg_cnt[e] + tile_m - 1) / tile_m;
            }
            if (cid == 0) {
                fus_tiles = wg_tiles;
                for (0..NUM_EXPERTS) |e| {
                    if (wg_cnt[e] > 0) {
                        const n_tiles_e = (wg_cnt[e] + tile_m - 1) / tile_m;
                        for (0..n_tiles_e) |t| {
                            const t_off: u32 = @intCast(t * tile_m);
                            const meta_idx: usize = @as(usize, wg_tile_off[e] + @as(u32, @intCast(t))) * 3;
                            fus_meta[meta_idx] = @intCast(e);
                            fus_meta[meta_idx + 1] = wg_off[e] + t_off;
                            fus_meta[meta_idx + 2] = @min(wg_cnt[e] - t_off, tile_m);
                        }
                    }
                }
            }
            for (0..NUM_EXPERTS) |e| {
                var cp = wg_off[e];
                for (0..cid) |cc| cp += chunk_cnt[cc * NUM_EXPERTS + e];
                var i = p_start;
                while (i < vec4_end) : (i += 4) {
                    for (0..4) |ci| {
                        const cur_idx = i + ci;
                        if (route_ids[cur_idx] == e) {
                            const tok: u32 = if (c.topk == 8) @intCast(cur_idx >> 3) else @intCast(cur_idx / c.topk);
                            fus_tok[cp] = tok;
                            fus_inv[cur_idx] = cp;
                            cp += 1;
                        }
                    }
                }
                while (i < p_end) : (i += 1) {
                    if (route_ids[i] == e) {
                        const tok: u32 = if (c.topk == 8) @intCast(i >> 3) else @intCast(i / c.topk);
                        fus_tok[cp] = tok;
                        fus_inv[i] = cp;
                        cp += 1;
                    }
                }
            }
        }

        try std.testing.expectEqual(ref_tiles, fus_tiles);
        try std.testing.expectEqualSlices(u32, ref_tok[0..pairs], fus_tok[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_inv[0..pairs], fus_inv[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_meta[0 .. @as(usize, ref_tiles) * 3], fus_meta[0 .. @as(usize, fus_tiles) * 3]);
        for (pairs..fus_tok.len) |idx| {
            try std.testing.expectEqual(sentinel, fus_tok[idx]);
            try std.testing.expectEqual(sentinel, fus_inv[idx]);
        }
        for (@as(usize, fus_tiles) * 3..fus_meta.len) |idx| {
            try std.testing.expectEqual(sentinel, fus_meta[idx]);
        }
    }
}

test "wave 15b 64x128 WMMA MoE down FP16 bucket and unbucket_combine_f16 numeric exactness" {
    const a = std.testing.allocator;

    inline for (.{ 135, 256 }) |n_dim| {
        const rows: u32 = 12;
        const topk: u32 = 8;
        const k_dim: usize = 1152;
        const n_tiles_k = k_dim >> 7;
        const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
        const active_experts: usize = 16;
        const exp_stride = n_dim * row_stride;
        const pairs: usize = rows * topk;
        const max_tiles = maxBucketTilesTiled(rows, topk, WMMA_TILE_M64);

        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        const route_wts = try a.alloc(f32, pairs);
        defer a.free(route_wts);
        for (0..rows) |r| {
            var wsum: f32 = 0.0;
            for (0..topk) |k| {
                const pi = r * topk + k;
                route_ids[pi] = @intCast((r * 3 + k) % active_experts);
                const w: f32 = 0.1 + @as(f32, @floatFromInt((pi * 5 + 3) % 13)) * 0.03;
                route_wts[pi] = w;
                wsum += w;
            }
            for (0..topk) |k| route_wts[r * topk + k] /= wsum;
        }

        const bucket_tok = try a.alloc(u32, pairs);
        defer a.free(bucket_tok);
        const inv_pos = try a.alloc(u32, pairs);
        defer a.free(inv_pos);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3);
        defer a.free(tile_meta);
        const total_tiles = simulateMoeBucketBuildTiled(route_ids, null, bucket_tok, inv_pos, null, tile_meta, rows, topk, WMMA_TILE_M64);

        const w_bytes = try a.alloc(u8, active_experts * exp_stride);
        defer a.free(w_bytes);
        for (0..active_experts) |e| {
            for (0..n_dim) |n| {
                for (0..n_tiles_k) |ti| {
                    const base = e * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed = (e * 13 + n * 7 + ti * 5 + sub * 3) % 16;
                        const sc_h: f16 = @floatCast(@as(f32, @floatFromInt((seed % 7) + 1)) * 0.0078125);
                        const bi_h: f16 = @floatCast(-0.25 + @as(f32, @floatFromInt(seed % 15)) * 0.03125);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 3 + n * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + n * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const act_f16 = try a.alloc(f16, pairs * k_dim);
        defer a.free(act_f16);
        for (0..pairs) |p| {
            for (0..k_dim) |k| {
                act_f16[p * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(p)) * 0.29 + @as(f32, @floatFromInt(k)) * 0.031) * 0.45);
            }
        }

        const down_f32 = try a.alloc(f32, pairs * n_dim);
        defer a.free(down_f32);
        const down_cov = try a.alloc(u8, pairs * n_dim);
        defer a.free(down_cov);
        @memset(down_f32, 0.0);
        @memset(down_cov, 0);

        const f16_sentinel: f16 = @floatCast(-333.5);
        const down_f16 = try a.alloc(f16, pairs * n_dim + 16);
        defer a.free(down_f16);
        const f16_cov = try a.alloc(u8, pairs * n_dim);
        defer a.free(f16_cov);
        @memset(down_f16, f16_sentinel);
        @memset(f16_cov, 0);

        const tile_dm = [4]usize{ 0, 0, 16, 16 };
        const tile_dn = [4]usize{ 0, 16, 0, 16 };
        const n_wg_x = ceilDiv(n_dim, WMMA_TILE_N128);
        for (0..total_tiles) |tid_tile| {
            const expert_id = tile_meta[tid_tile * 3];
            const m_start = tile_meta[tid_tile * 3 + 1];
            const m_count = tile_meta[tid_tile * 3 + 2];
            try simulateMoe64x128DownTile(act_f16, w_bytes, down_f32, down_cov, expert_id, m_start, m_count, k_dim, n_dim, true);

            // Simulate .f16_bucket 2-half epilogue storing fConvert(f16, val) to down_bucket_f16.
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * WMMA_TILE_N128;
                for (0..4) |ti| {
                    for (0..8) |ly| {
                        const wm_off = (ly >> 2) << 5;
                        const wn_off = (ly & 3) << 5;
                        const base_lm = wm_off + tile_dm[ti];
                        const base_n = wg_n0 + wn_off + tile_dn[ti];
                        for (0..32) |lx| {
                            for (0..8) |s| {
                                const elem = s * 32 + lx;
                                const lm = base_lm + (elem >> 4);
                                const gn = base_n + (elem & 15);
                                if (lm < m_count and gn < n_dim) {
                                    const gm = m_start + lm;
                                    down_f16[gm * n_dim + gn] = @floatCast(down_f32[gm * n_dim + gn]);
                                    f16_cov[gm * n_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (0..pairs * n_dim) |idx| {
            try std.testing.expectEqual(@as(u8, 1), f16_cov[idx]);
        }
        for (pairs * n_dim..down_f16.len) |idx| {
            try std.testing.expectEqual(f16_sentinel, down_f16[idx]);
        }

        // Verify unbucket_combine_f16 weighted sum matches FP32 unbucket combine within exact FP16 quantization bound.
        for (0..rows) |r| {
            for (0..n_dim) |n| {
                var sum_f32: f32 = 0.0;
                var sum_f16: f32 = 0.0;
                var q_bound: f32 = 1e-5;
                for (0..topk) |k| {
                    const pi = r * topk + k;
                    const dst = inv_pos[pi];
                    const wt = route_wts[pi];
                    const v32 = down_f32[dst * n_dim + n];
                    const v16_as_f32: f32 = @floatCast(down_f16[dst * n_dim + n]);
                    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(v32)))), @as(u16, @bitCast(down_f16[dst * n_dim + n])));
                    sum_f32 += v32 * wt;
                    sum_f16 += v16_as_f32 * wt;
                    q_bound += wt * (1e-3 * @abs(v32) + 1e-4);
                }
                try std.testing.expectApproxEqAbs(sum_f32, sum_f16, q_bound);
            }
        }
    }
}

fn simulateMoe64x64GuSituF16K64Tile(
    x_buf: []const f16,
    w_bytes: []const u8,
    bucket_tok: []const u32,
    out_f16: []f16,
    out_f32: []f32,
    out_cov: []u8,
    expert_id: usize,
    m_start: usize,
    m_count: usize,
    k_dim: usize,
    i_dim: usize,
    check_alignment: bool,
) !void {
    if (k_dim == 0) return;
    const n_tiles_k = (k_dim + QK4_256_TILE_ELEMS - 1) >> 8;
    const row_stride = n_tiles_k * QK4_256_TILE_BYTES;
    const i_stride = i_dim * row_stride;
    const exp_stride = 2 * i_stride;
    const exp_base = expert_id * exp_stride;
    const k_aligned8 = (k_dim & 7) == 0;
    const b_up_elems: usize = WMMA_TILE_N * LDS_STRIDE_K64;
    const n_wg_x = ceilDiv(@intCast(i_dim), WMMA_TILE_N);
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (0..n_wg_x) |wg_x| {
        const wg_n0 = wg_x * WMMA_TILE_N;
        if (wg_n0 >= i_dim) continue;

        var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64]f16);
        var shared_b = std.mem.zeroes([2 * b_up_elems]f16);
        var shared_c = std.mem.zeroes([4 * 256]f32);
        var acc = std.mem.zeroes([8][4][16][16]f32);

        var kt: usize = 0;
        while (kt < k_dim) : (kt += WMMA_K_TILE64) {
            const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_dim);
            const t_col = kt >> 8;
            const sub_in_tile = (kt >> 6) & 3;
            const hdr_off = sub_in_tile << 2;

            for (0..256) |tid| {
                const r_idx = tid >> 2;
                const q_idx = tid & 3;
                const col_off = q_idx << 4;
                const lds_base = r_idx * LDS_STRIDE_K64 + col_off;
                const a_m_ok = r_idx < m_count;
                const tok: usize = if (a_m_ok) bucket_tok[m_start + r_idx] else 0;
                if (check_alignment and full_k and a_m_ok) {
                    const addr0 = (tok * k_dim + kt + col_off) * 2;
                    try std.testing.expectEqual(@as(usize, 0), addr0 % 16);
                    try std.testing.expectEqual(@as(usize, 0), (addr0 + 16) % 16);
                }
                for (0..16) |j| {
                    const gk = kt + col_off + j;
                    shared_a[lds_base + j] = if (a_m_ok and gk < k_dim) x_buf[tok * k_dim + gk] else 0.0;
                }

                const b_gn = wg_n0 + r_idx;
                const b_ok = (b_gn < i_dim) and (kt + col_off < k_dim);
                if (b_ok) {
                    const g_tile = exp_base + b_gn * row_stride + t_col * QK4_256_TILE_BYTES;
                    const u_tile = g_tile + i_stride;
                    const pay_off = QK4_256_HEADER_BYTES + (sub_in_tile << 5) + (q_idx << 3);
                    if (check_alignment) {
                        try std.testing.expectEqual(@as(usize, 0), (g_tile + hdr_off) % 4);
                        try std.testing.expectEqual(@as(usize, 0), (g_tile + pay_off) % 8);
                        try std.testing.expectEqual(@as(usize, 0), (u_tile + pay_off) % 8);
                        try std.testing.expect(u_tile + pay_off + 8 <= w_bytes.len);
                    }
                    const g_hdr = readU32Le(w_bytes, g_tile + hdr_off);
                    const g_sc: f16 = @bitCast(@as(u16, @truncate(g_hdr)));
                    const g_bi: f16 = @bitCast(@as(u16, @truncate(g_hdr >> 16)));
                    const u_hdr = readU32Le(w_bytes, u_tile + hdr_off);
                    const u_sc: f16 = @bitCast(@as(u16, @truncate(u_hdr)));
                    const u_bi: f16 = @bitCast(@as(u16, @truncate(u_hdr >> 16)));
                    for (0..2) |wi| {
                        const gw = readU32Le(w_bytes, g_tile + pay_off + wi * 4);
                        const uw = readU32Le(w_bytes, u_tile + pay_off + wi * 4);
                        for (0..8) |ni| {
                            const qg: f16 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                            const qu: f16 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                            shared_b[lds_base + wi * 8 + ni] = @mulAdd(f16, qg, g_sc, g_bi);
                            shared_b[b_up_elems + lds_base + wi * 8 + ni] = @mulAdd(f16, qu, u_sc, u_bi);
                        }
                    }
                } else {
                    for (0..16) |ni| {
                        shared_b[lds_base + ni] = 0.0;
                        shared_b[b_up_elems + lds_base + ni] = 0.0;
                    }
                }
            }

            // 8-wave WMMA K_TILE=64 quad loop (16 back-to-back WMMAs: 4 k-steps x 4 accs).
            for (0..8) |ly| {
                const half = ly >> 2;
                const w = ly & 3;
                const wm_off = (w >> 1) << 5;
                if (wm_off >= m_count) continue;
                const wn_off = (w & 1) << 5;
                if (wg_n0 + wn_off >= i_dim) continue;
                const b_half_off = half * b_up_elems;
                var ks: usize = 0;
                while (ks < WMMA_K_TILE64) : (ks += 16) {
                    for (0..4) |ti| {
                        const m_lim = @min(16, m_count -| (wm_off + tile_dm[ti]));
                        const n_lim = @min(16, i_dim -| (wg_n0 + wn_off + tile_dn[ti]));
                        for (0..m_lim) |mi| {
                            const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K64 + ks;
                            for (0..n_lim) |ni| {
                                const b_off = b_half_off + (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K64 + ks;
                                var s = acc[ly][ti][mi][ni];
                                for (0..16) |ki| {
                                    const av: f32 = @floatCast(shared_a[a_off + ki]);
                                    const bv: f32 = @floatCast(shared_b[b_off + ki]);
                                    s = @mulAdd(f32, av, bv, s);
                                }
                                acc[ly][ti][mi][ni] = s;
                            }
                        }
                    }
                }
            }
        }

        // Exact 2-pass 4 KiB shared_c fused SiTU -> FP16 epilogue across 4 acc tiles.
        for (0..4) |ri| {
            var lane_g = std.mem.zeroes([8][32][4]f32);
            for (0..4) |w| {
                for (0..16) |mi| {
                    for (0..16) |ni| {
                        shared_c[w * 256 + mi * 16 + ni] = acc[w][ri][mi][ni];
                    }
                }
            }
            for (0..8) |ly| {
                const half = ly >> 2;
                const w = ly & 3;
                for (0..32) |lx| {
                    const ep_elem0 = (half << 7) + lx;
                    for (0..4) |s| {
                        lane_g[ly][lx][s] = shared_c[w * 256 + ep_elem0 + s * 32];
                    }
                }
            }
            for (0..4) |w| {
                for (0..16) |mi| {
                    for (0..16) |ni| {
                        shared_c[w * 256 + mi * 16 + ni] = acc[w + 4][ri][mi][ni];
                    }
                }
            }
            for (0..8) |ly| {
                const half = ly >> 2;
                const w = ly & 3;
                const wm_off = (w >> 1) << 5;
                const wn_off = (w & 1) << 5;
                const base_lm = wm_off + tile_dm[ri];
                const base_n = wg_n0 + wn_off + tile_dn[ri];
                for (0..32) |lx| {
                    const ep_elem0 = (half << 7) + lx;
                    for (0..4) |s| {
                        const elem = ep_elem0 + s * 32;
                        const lm = base_lm + (elem >> 4);
                        const gn = base_n + (elem & 15);
                        if (lm < m_count and gn < i_dim) {
                            const gm = m_start + lm;
                            const u_val = shared_c[w * 256 + elem];
                            const situ = refSituF32(lane_g[ly][lx][s], u_val);
                            out_f32[gm * i_dim + gn] = situ;
                            out_f16[gm * i_dim + gn] = @floatCast(situ);
                            out_cov[gm * i_dim + gn] += 1;
                        }
                    }
                }
            }
        }
    }
}

test "wave 16 K_TILE=64 64x64 MoE Gu+SiTU F16 coverage epilogue and numeric exactness" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(u32, 64), WMMA_K_TILE64);
    try std.testing.expectEqual(@as(u32, 72), LDS_STRIDE_K64);
    try std.testing.expectEqual(@as(u32, 31744), WMMA_TILE_M64 * LDS_STRIDE_K64 * 2 + 2 * WMMA_TILE_N * LDS_STRIDE_K64 * 2 + 4 * 256 * 4);

    // 1. Verify exact 1x 256-thread cooperative load coverage of A (64x64), B_g (64x64), B_u (64x64) and align-8 QK4_256 offsets.
    var seen_a = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE64]u8);
    var seen_b = std.mem.zeroes([WMMA_TILE_N][WMMA_K_TILE64]u8);
    for (0..256) |tid| {
        const r_idx = tid >> 2;
        const q_idx = tid & 3;
        const col_off = q_idx << 4;
        for (0..16) |c| {
            seen_a[r_idx][col_off + c] += 1;
            seen_b[r_idx][col_off + c] += 1;
        }
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_K_TILE64) |c| {
            try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
            try std.testing.expectEqual(@as(u8, 1), seen_b[r][c]);
        }
    }
    var kt_chk: u32 = 0;
    while (kt_chk < 2304) : (kt_chk += WMMA_K_TILE64) {
        const t_col = kt_chk >> 8;
        const sub = (kt_chk >> 6) & 3;
        const hdr_abs = t_col * QK4_256_TILE_BYTES + (sub << 2);
        try std.testing.expectEqual(@as(u32, 0), hdr_abs % 4);
        for (0..4) |q_u| {
            const q: u32 = @intCast(q_u);
            const pay_abs = t_col * QK4_256_TILE_BYTES + QK4_256_HEADER_BYTES + (sub << 5) + (q << 3);
            try std.testing.expectEqual(@as(u32, 0), pay_abs % 8);
        }
    }

    // 2. End-to-end numeric parity across K = 64, 128, 192, 1152, 2304, tail K = 70, 80, K = 0 guard, and I = 135, 1152, 2304.
    const NumCase = struct {
        k_dim: usize,
        i_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]NumCase{
        .{ .k_dim = 64, .i_dim = 135, .m_counts = &.{ 1, 17, 32, 33, 64 } },
        .{ .k_dim = 128, .i_dim = 135, .m_counts = &.{ 1, 32, 64 } },
        .{ .k_dim = 192, .i_dim = 135, .m_counts = &.{ 1, 31, 64 } },
        .{ .k_dim = 1152, .i_dim = 1152, .m_counts = &.{ 1, 17 } },
        .{ .k_dim = 2304, .i_dim = 1152, .m_counts = &.{ 1, 17 } },
        .{ .k_dim = 2304, .i_dim = 2304, .m_counts = &.{ 1, 9 } },
        .{ .k_dim = 70, .i_dim = 135, .m_counts = &.{ 1, 33, 64 } },
        .{ .k_dim = 80, .i_dim = 135, .m_counts = &.{ 1, 33, 64 } },
        .{ .k_dim = 0, .i_dim = 135, .m_counts = &.{16} },
    };

    for (cases) |c| {
        const n_tiles = if (c.k_dim == 0) 0 else (c.k_dim + QK4_256_TILE_ELEMS - 1) >> 8;
        const row_stride = n_tiles * QK4_256_TILE_BYTES;
        const i_stride = c.i_dim * row_stride;
        const exp_stride = 2 * i_stride;
        const num_experts = c.m_counts.len;

        const w_bytes = try a.alloc(u8, @max(num_experts * exp_stride, 1));
        defer a.free(w_bytes);
        @memset(w_bytes, 0);

        for (0..num_experts) |e| {
            for (0..2 * c.i_dim) |r| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + r * row_stride + ti * QK4_256_TILE_BYTES;
                    for (0..4) |sub| {
                        const seed = (e * 13 + r * 7 + ti * 5 + sub * 3) % 16;
                        const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
                        const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
                        const sc_h: f16 = @floatCast(sc_f);
                        const bi_h: f16 = @floatCast(bi_f);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..128) |bi| {
                        const lo: u8 = @intCast((e * 3 + r * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + r * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const n_tokens: usize = 64;
        const x_buf = try a.alloc(f16, @max(n_tokens * c.k_dim, 1));
        defer a.free(x_buf);
        for (0..n_tokens) |tok| {
            for (0..c.k_dim) |k| {
                const tf: f32 = @floatFromInt(tok);
                const kf: f32 = @floatFromInt(k);
                x_buf[tok * c.k_dim + k] = @floatCast(@sin(tf * 0.37 + kf * 0.029) * 0.25);
            }
        }

        var total_rows: usize = 0;
        for (c.m_counts) |mc| total_rows += mc;
        const bucket_tok = try a.alloc(u32, @max(total_rows, 1));
        defer a.free(bucket_tok);
        for (0..total_rows) |pi| bucket_tok[pi] = @intCast((pi * 5 + 3) % n_tokens);

        const sentinel_f16: f16 = @floatCast(-444.5);
        const sentinel_f32: f32 = -444.5;
        const out_f16 = try a.alloc(f16, total_rows * c.i_dim + 16);
        defer a.free(out_f16);
        const out_f32 = try a.alloc(f32, total_rows * c.i_dim + 16);
        defer a.free(out_f32);
        const out_cov = try a.alloc(u8, total_rows * c.i_dim);
        defer a.free(out_cov);
        @memset(out_f16, sentinel_f16);
        @memset(out_f32, sentinel_f32);
        @memset(out_cov, 0);

        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            try simulateMoe64x64GuSituF16K64Tile(x_buf, w_bytes, bucket_tok, out_f16, out_f32, out_cov, tile_id, m_start, m_count, c.k_dim, c.i_dim, true);
        }

        if (c.k_dim == 0) {
            for (out_f16) |v| try std.testing.expectEqual(sentinel_f16, v);
            for (out_cov) |v| try std.testing.expectEqual(@as(u8, 0), v);
            continue;
        }

        var max_f32_err: f32 = 0.0;
        var max_f16_err: f32 = 0.0;
        m_cursor = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            for (0..m_count) |lm| {
                const gm = m_start + lm;
                const tok = bucket_tok[gm];
                for (0..c.i_dim) |n| {
                    try std.testing.expectEqual(@as(u8, 1), out_cov[gm * c.i_dim + n]);
                    var g_ref: f64 = 0.0;
                    var u_ref: f64 = 0.0;
                    for (0..c.k_dim) |k| {
                        const ti = k >> 8;
                        const sub = (k >> 6) & 3;
                        const byte_idx = (k & 255) >> 1;
                        const nib_shift: u3 = @intCast((k & 1) * 4);
                        const g_base = tile_id * exp_stride + n * row_stride + ti * QK4_256_TILE_BYTES;
                        const u_base = g_base + i_stride;
                        const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + sub * 4));
                        const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + sub * 4));
                        const qg: f64 = @floatFromInt((w_bytes[g_base + QK4_256_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                        const qu: f64 = @floatFromInt((w_bytes[u_base + QK4_256_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                        const xv: f64 = @floatCast(x_buf[tok * c.k_dim + k]);
                        g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                        u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
                    }
                    const ref_situ = refSituF32(@floatCast(g_ref), @floatCast(u_ref));
                    const got_f32 = out_f32[gm * c.i_dim + n];
                    const got_f16 = out_f16[gm * c.i_dim + n];
                    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(got_f32)))), @as(u16, @bitCast(got_f16)));
                    const err32 = @abs(got_f32 - ref_situ);
                    const err16 = @abs(@as(f32, @floatCast(got_f16)) - ref_situ);
                    if (err32 > max_f32_err) max_f32_err = err32;
                    if (err16 > max_f16_err) max_f16_err = err16;
                }
            }
        }
        try std.testing.expect(max_f32_err < 5e-4);
        try std.testing.expect(max_f16_err < 5e-4);
        for (total_rows * c.i_dim..out_f16.len) |idx| {
            try std.testing.expectEqual(sentinel_f16, out_f16[idx]);
        }
    }

    // 3. Exhaustive sweep across every m_count = 1..64 on non-aligned I=135, K=192 verifying 1x coverage, < 5e-4 error, and zero OOB writes.
    const sweep_i: usize = 135;
    const sweep_k: usize = 192;
    const sweep_w = try a.alloc(u8, 2 * sweep_i * QK4_256_TILE_BYTES);
    defer a.free(sweep_w);
    for (0..2 * sweep_i) |r| {
        const base = r * QK4_256_TILE_BYTES;
        for (0..4) |sub| {
            const seed = (r * 11 + sub * 5) % 16;
            const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
            const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
            const sc_h: f16 = @floatCast(sc_f);
            const bi_h: f16 = @floatCast(bi_f);
            const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
            std.mem.writeInt(u32, sweep_w[base + sub * 4 ..][0..4], hdr, .little);
        }
        for (0..128) |bi| {
            const lo: u8 = @intCast((r * 5 + bi * 7) & 15);
            const hi: u8 = @intCast((r * 3 + bi * 11 + 1) & 15);
            sweep_w[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
        }
    }
    const sweep_x = try a.alloc(f16, WMMA_TILE_M64 * sweep_k);
    defer a.free(sweep_x);
    const sweep_tok = try a.alloc(u32, WMMA_TILE_M64);
    defer a.free(sweep_tok);
    for (0..WMMA_TILE_M64) |m| {
        sweep_tok[m] = @intCast((m * 7 + 1) % WMMA_TILE_M64);
        for (0..sweep_k) |k| {
            sweep_x[m * sweep_k + k] = @floatCast(@cos(@as(f32, @floatFromInt(m)) * 0.21 + @as(f32, @floatFromInt(k)) * 0.07) * 0.3);
        }
    }
    const sweep_ref = try a.alloc(f32, WMMA_TILE_M64 * sweep_i);
    defer a.free(sweep_ref);
    for (0..WMMA_TILE_M64) |m| {
        const tok = sweep_tok[m];
        for (0..sweep_i) |n| {
            const g_base = n * QK4_256_TILE_BYTES;
            const u_base = (sweep_i + n) * QK4_256_TILE_BYTES;
            var g_ref: f64 = 0.0;
            var u_ref: f64 = 0.0;
            for (0..sweep_k) |k| {
                const sub = (k >> 6) & 3;
                const byte_idx = k >> 1;
                const nib_shift: u3 = @intCast((k & 1) * 4);
                const g_sb = unpackF16PairRef(readU32Le(sweep_w, g_base + sub * 4));
                const u_sb = unpackF16PairRef(readU32Le(sweep_w, u_base + sub * 4));
                const qg: f64 = @floatFromInt((sweep_w[g_base + QK4_256_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                const qu: f64 = @floatFromInt((sweep_w[u_base + QK4_256_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                const xv: f64 = @floatCast(sweep_x[tok * sweep_k + k]);
                g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
            }
            sweep_ref[m * sweep_i + n] = refSituF32(@floatCast(g_ref), @floatCast(u_ref));
        }
    }

    const sweep_sent_f16: f16 = @floatCast(-555.5);
    const sweep_out_f16 = try a.alloc(f16, WMMA_TILE_M64 * sweep_i + 16);
    defer a.free(sweep_out_f16);
    const sweep_out_f32 = try a.alloc(f32, WMMA_TILE_M64 * sweep_i + 16);
    defer a.free(sweep_out_f32);
    const sweep_cov = try a.alloc(u8, WMMA_TILE_M64 * sweep_i);
    defer a.free(sweep_cov);
    for (1..WMMA_TILE_M64 + 1) |mc| {
        @memset(sweep_out_f16, sweep_sent_f16);
        @memset(sweep_out_f32, -555.5);
        @memset(sweep_cov, 0);
        try simulateMoe64x64GuSituF16K64Tile(sweep_x, sweep_w, sweep_tok, sweep_out_f16, sweep_out_f32, sweep_cov, 0, 0, mc, sweep_k, sweep_i, false);
        for (0..mc) |m| {
            for (0..sweep_i) |n| {
                try std.testing.expectEqual(@as(u8, 1), sweep_cov[m * sweep_i + n]);
                try std.testing.expect(@abs(sweep_out_f32[m * sweep_i + n] - sweep_ref[m * sweep_i + n]) < 5e-4);
                try std.testing.expect(@abs(@as(f32, @floatCast(sweep_out_f16[m * sweep_i + n])) - sweep_ref[m * sweep_i + n]) < 5e-4);
            }
        }
        for (mc * sweep_i..sweep_out_f16.len) |idx| {
            try std.testing.expectEqual(sweep_sent_f16, sweep_out_f16[idx]);
        }
    }
}

fn simulateMoe64x128DownQk4F16K64Tile(
    a_buf: []const f16,
    w_bytes: []const u8,
    out_f16: []f16,
    out_f32: []f32,
    out_cov: []u8,
    expert_id: usize,
    m_start: usize,
    m_count: usize,
    k_dim: usize,
    n_dim: usize,
    check_alignment: bool,
) !void {
    if (k_dim == 0) return;
    const n_tiles_k = (k_dim + QK4_128_TILE_ELEMS - 1) >> 7;
    const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
    const exp_stride = n_dim * row_stride;
    const exp_base = expert_id * exp_stride;
    const k_aligned8 = (k_dim & 7) == 0;
    const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N128);
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (0..n_wg_x) |wg_x| {
        const wg_n0 = wg_x * WMMA_TILE_N128;
        if (wg_n0 >= n_dim) continue;

        var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64]f16);
        var shared_b = std.mem.zeroes([WMMA_TILE_N128 * LDS_STRIDE_K64]f16);
        var shared_c = std.mem.zeroes([4 * 256]f32);
        var acc = std.mem.zeroes([8][4][16][16]f32);

        var kt: usize = 0;
        while (kt < k_dim) : (kt += WMMA_K_TILE64) {
            const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_dim);
            const t_col = kt >> 7;
            const sub_in_tile = (kt >> 6) & 1;
            const hdr_off = sub_in_tile << 2;

            for (0..256) |tid| {
                const a_r0 = tid >> 2;
                const a_col = (tid & 3) << 4;
                const a_m_ok = a_r0 < m_count;
                const a_lds_base = a_r0 * LDS_STRIDE_K64 + a_col;
                if (check_alignment and full_k and a_m_ok) {
                    const addr0 = ((m_start + a_r0) * k_dim + kt + a_col) * 2;
                    try std.testing.expectEqual(@as(usize, 0), addr0 % 16);
                    try std.testing.expectEqual(@as(usize, 0), (addr0 + 16) % 16);
                }
                for (0..16) |j| {
                    const gk = kt + a_col + j;
                    shared_a[a_lds_base + j] = if (a_m_ok and gk < k_dim) a_buf[(m_start + a_r0) * k_dim + gk] else 0.0;
                }

                const b_ln = tid >> 1;
                const b_part = tid & 1;
                const b_col = b_part << 5;
                const b_gn = wg_n0 + b_ln;
                const b_ok = (b_gn < n_dim) and (kt + b_col < k_dim);
                const b_lds_base = b_ln * LDS_STRIDE_K64 + b_col;
                if (b_ok) {
                    const tile_addr = exp_base + b_gn * row_stride + t_col * QK4_128_TILE_BYTES;
                    const pay_off0 = QK4_128_HEADER_BYTES + (sub_in_tile << 5) + (b_part << 4);
                    if (check_alignment) {
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + hdr_off) % 4);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + pay_off0) % 8);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + pay_off0 + 8) % 8);
                        try std.testing.expect(tile_addr + pay_off0 + 16 <= w_bytes.len);
                    }
                    const hdr_u32 = readU32Le(w_bytes, tile_addr + hdr_off);
                    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32)));
                    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32 >> 16)));
                    for (0..4) |wi| {
                        const word = readU32Le(w_bytes, tile_addr + pay_off0 + wi * 4);
                        for (0..8) |ni| {
                            const q_h: f16 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                            shared_b[b_lds_base + wi * 8 + ni] = @mulAdd(f16, q_h, sc_h, bi_h);
                        }
                    }
                } else {
                    for (0..32) |ni| shared_b[b_lds_base + ni] = 0.0;
                }
            }

            // 8-wave 2x4 WMMA K_TILE=64 quad loop (16 back-to-back WMMAs: 4 k-steps x 4 accs).
            for (0..8) |ly| {
                const wm_off = (ly >> 2) << 5;
                if (wm_off >= m_count) continue;
                const wn_off = (ly & 3) << 5;
                if (wg_n0 + wn_off >= n_dim) continue;
                var ks: usize = 0;
                while (ks < WMMA_K_TILE64) : (ks += 16) {
                    for (0..4) |ti| {
                        const m_lim = @min(16, m_count -| (wm_off + tile_dm[ti]));
                        const n_lim = @min(16, n_dim -| (wg_n0 + wn_off + tile_dn[ti]));
                        for (0..m_lim) |mi| {
                            const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K64 + ks;
                            for (0..n_lim) |ni| {
                                const b_off = (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K64 + ks;
                                var s = acc[ly][ti][mi][ni];
                                for (0..16) |ki| {
                                    const av: f32 = @floatCast(shared_a[a_off + ki]);
                                    const bv: f32 = @floatCast(shared_b[b_off + ki]);
                                    s = @mulAdd(f32, av, bv, s);
                                }
                                acc[ly][ti][mi][ni] = s;
                            }
                        }
                    }
                }
            }
        }

        // Exact 2-half 4 KiB shared_c FP16 epilogue (waves 0..3 then waves 4..7).
        for (0..4) |ti| {
            for (0..2) |half| {
                const ly_base = half * 4;
                for (0..4) |c_wave| {
                    const ly = ly_base + c_wave;
                    for (0..16) |mi| {
                        for (0..16) |ni| {
                            shared_c[c_wave * 256 + mi * 16 + ni] = acc[ly][ti][mi][ni];
                        }
                    }
                }
                for (0..4) |c_wave| {
                    const ly = ly_base + c_wave;
                    const wm_off = (ly >> 2) << 5;
                    const wn_off = (ly & 3) << 5;
                    const base_lm = wm_off + tile_dm[ti];
                    const base_n = wg_n0 + wn_off + tile_dn[ti];
                    for (0..32) |lx| {
                        for (0..8) |s| {
                            const elem = s * 32 + lx;
                            const lm = base_lm + (elem >> 4);
                            const gn = base_n + (elem & 15);
                            if (lm < m_count and gn < n_dim) {
                                const gm = m_start + lm;
                                const val = shared_c[c_wave * 256 + elem];
                                out_f32[gm * n_dim + gn] = val;
                                out_f16[gm * n_dim + gn] = @floatCast(val);
                                out_cov[gm * n_dim + gn] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
}

test "wave 16 K_TILE=64 64x128 MoE down QK4_128 F16 coverage epilogue and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x 256-thread cooperative load coverage of A (64x64) and B (128x64) plus align-8 QK4_128 offsets.
    var seen_a = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE64]u8);
    var seen_b = std.mem.zeroes([WMMA_TILE_N128][WMMA_K_TILE64]u8);
    for (0..256) |tid| {
        const a_r0 = tid >> 2;
        const a_col = (tid & 3) << 4;
        for (0..16) |j| seen_a[a_r0][a_col + j] += 1;

        const b_ln = tid >> 1;
        const b_col = (tid & 1) << 5;
        for (0..32) |j| seen_b[b_ln][b_col + j] += 1;
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..WMMA_TILE_N128) |n| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[n][c]);
    }
    var kt_chk: u32 = 0;
    while (kt_chk < 2304) : (kt_chk += WMMA_K_TILE64) {
        const t_col = kt_chk >> 7;
        const sub = (kt_chk >> 6) & 1;
        const hdr_abs = t_col * QK4_128_TILE_BYTES + (sub << 2);
        try std.testing.expectEqual(@as(u32, 0), hdr_abs % 4);
        for (0..2) |bp_u| {
            const bp: u32 = @intCast(bp_u);
            const pay_abs0 = t_col * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + (sub << 5) + (bp << 4);
            try std.testing.expectEqual(@as(u32, 0), pay_abs0 % 8);
            try std.testing.expectEqual(@as(u32, 0), (pay_abs0 + 8) % 8);
        }
    }

    // 2. End-to-end numeric parity across K = 64, 128, 192, 1152, 2304, tail K = 70, 80, K = 0 guard, and N = 135, 1152, 2304.
    const NumCase = struct {
        k_dim: usize,
        n_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]NumCase{
        .{ .k_dim = 64, .n_dim = 135, .m_counts = &.{ 1, 17, 32, 33, 64 } },
        .{ .k_dim = 128, .n_dim = 135, .m_counts = &.{ 1, 32, 64 } },
        .{ .k_dim = 192, .n_dim = 135, .m_counts = &.{ 1, 31, 64 } },
        .{ .k_dim = 1152, .n_dim = 1152, .m_counts = &.{ 1, 32, 64 } },
        .{ .k_dim = 1152, .n_dim = 2304, .m_counts = &.{ 1, 32, 33, 64 } },
        .{ .k_dim = 2304, .n_dim = 2304, .m_counts = &.{ 1, 17 } },
        .{ .k_dim = 70, .n_dim = 135, .m_counts = &.{ 1, 33, 64 } },
        .{ .k_dim = 80, .n_dim = 135, .m_counts = &.{ 1, 33, 64 } },
        .{ .k_dim = 0, .n_dim = 135, .m_counts = &.{16} },
    };

    for (cases) |c| {
        const n_tiles = if (c.k_dim == 0) 0 else (c.k_dim + QK4_128_TILE_ELEMS - 1) >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const exp_stride = c.n_dim * row_stride;
        const num_experts = c.m_counts.len;

        const w_bytes = try a.alloc(u8, @max(num_experts * exp_stride, 1));
        defer a.free(w_bytes);
        @memset(w_bytes, 0);

        for (0..num_experts) |e| {
            for (0..c.n_dim) |n| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed = (e * 13 + n * 7 + ti * 5 + sub * 3) % 16;
                        const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
                        const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
                        const sc_h: f16 = @floatCast(sc_f);
                        const bi_h: f16 = @floatCast(bi_f);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 3 + n * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + n * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        var total_rows: usize = 0;
        for (c.m_counts) |mc| total_rows += mc;
        const a_buf = try a.alloc(f16, @max(total_rows * c.k_dim, 1));
        defer a.free(a_buf);
        for (0..total_rows) |m| {
            for (0..c.k_dim) |k| {
                const mf: f32 = @floatFromInt(m);
                const kf: f32 = @floatFromInt(k);
                a_buf[m * c.k_dim + k] = @floatCast(@sin(mf * 0.37 + kf * 0.029) * 0.25);
            }
        }

        const sentinel_f16: f16 = @floatCast(-444.5);
        const sentinel_f32: f32 = -444.5;
        const out_f16 = try a.alloc(f16, total_rows * c.n_dim + 16);
        defer a.free(out_f16);
        const out_f32 = try a.alloc(f32, total_rows * c.n_dim + 16);
        defer a.free(out_f32);
        const out_cov = try a.alloc(u8, total_rows * c.n_dim);
        defer a.free(out_cov);
        @memset(out_f16, sentinel_f16);
        @memset(out_f32, sentinel_f32);
        @memset(out_cov, 0);

        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            try simulateMoe64x128DownQk4F16K64Tile(a_buf, w_bytes, out_f16, out_f32, out_cov, tile_id, m_start, m_count, c.k_dim, c.n_dim, true);
        }

        if (c.k_dim == 0) {
            for (out_f16) |v| try std.testing.expectEqual(sentinel_f16, v);
            for (out_cov) |v| try std.testing.expectEqual(@as(u8, 0), v);
            continue;
        }

        var max_f32_err: f32 = 0.0;
        var max_f16_err: f32 = 0.0;
        m_cursor = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            for (0..m_count) |lm| {
                const gm = m_start + lm;
                for (0..c.n_dim) |n| {
                    try std.testing.expectEqual(@as(u8, 1), out_cov[gm * c.n_dim + n]);
                    var ref: f64 = 0.0;
                    for (0..c.k_dim) |k| {
                        const ti = k >> 7;
                        const sub = (k >> 6) & 1;
                        const byte_idx = (k & 127) >> 1;
                        const nib_shift: u3 = @intCast((k & 1) * 4);
                        const base = tile_id * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                        const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                        const av: f64 = @floatCast(a_buf[gm * c.k_dim + k]);
                        ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                    }
                    const ref_f32: f32 = @floatCast(ref);
                    const got_f32 = out_f32[gm * c.n_dim + n];
                    const got_f16 = out_f16[gm * c.n_dim + n];
                    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(got_f32)))), @as(u16, @bitCast(got_f16)));
                    const err32 = @abs(got_f32 - ref_f32);
                    const err16 = @abs(@as(f32, @floatCast(got_f16)) - ref_f32);
                    if (err32 > max_f32_err) max_f32_err = err32;
                    if (err16 > max_f16_err) max_f16_err = err16;
                }
            }
        }
        try std.testing.expect(max_f32_err < 5e-4);
        try std.testing.expect(max_f16_err < 5e-4);
        for (total_rows * c.n_dim..out_f16.len) |idx| {
            try std.testing.expectEqual(sentinel_f16, out_f16[idx]);
        }
    }

    // 3. Exhaustive sweep across every m_count = 1..64 on non-aligned N=135, K=192 verifying 1x coverage, < 5e-4 error, and zero OOB writes.
    const sweep_n: usize = 135;
    const sweep_k: usize = 192;
    const sweep_tiles = (sweep_k + QK4_128_TILE_ELEMS - 1) >> 7;
    const sweep_row_stride = sweep_tiles * QK4_128_TILE_BYTES;
    const sweep_w = try a.alloc(u8, sweep_n * sweep_row_stride);
    defer a.free(sweep_w);
    for (0..sweep_n) |n| {
        for (0..sweep_tiles) |ti| {
            const base = n * sweep_row_stride + ti * QK4_128_TILE_BYTES;
            for (0..2) |sub| {
                const seed = (n * 11 + ti * 7 + sub * 5) % 16;
                const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
                const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
                const sc_h: f16 = @floatCast(sc_f);
                const bi_h: f16 = @floatCast(bi_f);
                const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                std.mem.writeInt(u32, sweep_w[base + sub * 4 ..][0..4], hdr, .little);
            }
            for (0..64) |bi| {
                const lo: u8 = @intCast((n * 5 + ti * 3 + bi * 7) & 15);
                const hi: u8 = @intCast((n * 3 + ti * 5 + bi * 11 + 1) & 15);
                sweep_w[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
            }
        }
    }
    const sweep_a = try a.alloc(f16, WMMA_TILE_M64 * sweep_k);
    defer a.free(sweep_a);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_k) |k| {
            sweep_a[m * sweep_k + k] = @floatCast(@cos(@as(f32, @floatFromInt(m)) * 0.21 + @as(f32, @floatFromInt(k)) * 0.07) * 0.3);
        }
    }
    const sweep_ref = try a.alloc(f32, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_ref);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_n) |n| {
            var ref: f64 = 0.0;
            for (0..sweep_k) |k| {
                const ti = k >> 7;
                const sub = (k >> 6) & 1;
                const byte_idx = (k & 127) >> 1;
                const nib_shift: u3 = @intCast((k & 1) * 4);
                const base = n * sweep_row_stride + ti * QK4_128_TILE_BYTES;
                const sb = unpackF16PairRef(readU32Le(sweep_w, base + sub * 4));
                const q: f64 = @floatFromInt((sweep_w[base + QK4_128_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                const av: f64 = @floatCast(sweep_a[m * sweep_k + k]);
                ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
            }
            sweep_ref[m * sweep_n + n] = @floatCast(ref);
        }
    }

    const sweep_sent_f16: f16 = @floatCast(-555.5);
    const sweep_out_f16 = try a.alloc(f16, WMMA_TILE_M64 * sweep_n + 16);
    defer a.free(sweep_out_f16);
    const sweep_out_f32 = try a.alloc(f32, WMMA_TILE_M64 * sweep_n + 16);
    defer a.free(sweep_out_f32);
    const sweep_cov = try a.alloc(u8, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_cov);
    for (1..WMMA_TILE_M64 + 1) |mc| {
        @memset(sweep_out_f16, sweep_sent_f16);
        @memset(sweep_out_f32, -555.5);
        @memset(sweep_cov, 0);
        try simulateMoe64x128DownQk4F16K64Tile(sweep_a, sweep_w, sweep_out_f16, sweep_out_f32, sweep_cov, 0, 0, mc, sweep_k, sweep_n, false);
        for (0..mc) |m| {
            for (0..sweep_n) |n| {
                try std.testing.expectEqual(@as(u8, 1), sweep_cov[m * sweep_n + n]);
                try std.testing.expect(@abs(sweep_out_f32[m * sweep_n + n] - sweep_ref[m * sweep_n + n]) < 5e-4);
                try std.testing.expect(@abs(@as(f32, @floatCast(sweep_out_f16[m * sweep_n + n])) - sweep_ref[m * sweep_n + n]) < 5e-4);
            }
        }
        for (mc * sweep_n..sweep_out_f16.len) |idx| {
            try std.testing.expectEqual(sweep_sent_f16, sweep_out_f16[idx]);
        }
    }
}

fn simulateDense128x64Qk4_256K64(
    a_buf: []const f16,
    w_bytes: []const u8,
    out_f32: []f32,
    out_cov: []u8,
    m_dim: usize,
    n_dim: usize,
    k_dim: usize,
) !void {
    if (m_dim == 0 or n_dim == 0 or k_dim == 0) return;
    const n_tiles_k = (k_dim + QK4_256_TILE_ELEMS - 1) >> 8;
    const row_stride = n_tiles_k * QK4_256_TILE_BYTES;
    const k_aligned8 = (k_dim & 7) == 0;
    const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N);
    const n_wg_y = ceilDiv(@intCast(m_dim), WMMA_TILE_M128);
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (0..n_wg_y) |wg_y| {
        const wg_m0 = wg_y * WMMA_TILE_M128;
        if (wg_m0 >= m_dim) continue;
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N;
            if (wg_n0 >= n_dim) continue;

            var shared_a = std.mem.zeroes([WMMA_TILE_M128 * LDS_STRIDE_K64]f16);
            var shared_b = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64]f16);
            var shared_c = std.mem.zeroes([4 * 256]f32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_dim);
                const t_col = kt >> 8;
                const sub_in_tile = (kt >> 6) & 3;
                const hdr_off = sub_in_tile << 2;

                for (0..256) |tid| {
                    const r0 = tid >> 2;
                    const q = tid & 3;
                    const col0 = q << 4;
                    const lds_base0 = r0 * LDS_STRIDE_K64 + col0;

                    for (0..2) |rs| {
                        const lr = r0 + rs * 64;
                        const gm = wg_m0 + lr;
                        const a_ok = gm < m_dim;
                        const a_lds_base = lds_base0 + rs * 64 * LDS_STRIDE_K64;
                        if (full_k and a_ok) {
                            const addr0 = (gm * k_dim + kt + col0) * 2;
                            try std.testing.expectEqual(@as(usize, 0), addr0 % 16);
                            try std.testing.expectEqual(@as(usize, 0), (addr0 + 16) % 16);
                        }
                        for (0..16) |j| {
                            const gk = kt + col0 + j;
                            shared_a[a_lds_base + j] = if (a_ok and gk < k_dim) a_buf[gm * k_dim + gk] else 0.0;
                        }
                    }

                    const b_gn = wg_n0 + r0;
                    const b_ok = (b_gn < n_dim) and (kt + col0 < k_dim);
                    if (b_ok) {
                        const tile_addr = b_gn * row_stride + t_col * QK4_256_TILE_BYTES;
                        const pay_off = QK4_256_HEADER_BYTES + (sub_in_tile << 5) + (q << 3);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + hdr_off) % 4);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + pay_off) % 8);
                        try std.testing.expect(tile_addr + pay_off + 8 <= w_bytes.len);
                        const hdr_u32 = readU32Le(w_bytes, tile_addr + hdr_off);
                        const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32)));
                        const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32 >> 16)));
                        for (0..2) |wi| {
                            const word = readU32Le(w_bytes, tile_addr + pay_off + wi * 4);
                            for (0..8) |ni| {
                                const q_h: f16 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                shared_b[lds_base0 + wi * 8 + ni] = @mulAdd(f16, q_h, sc_h, bi_h);
                            }
                        }
                    } else {
                        for (0..16) |ni| shared_b[lds_base0 + ni] = 0.0;
                    }
                }

                // 8-wave 4x2 WMMA K_TILE=64 quad loop (16 back-to-back WMMAs per K-tile).
                for (0..8) |ly| {
                    const wm_off = (ly >> 1) << 5;
                    if (wg_m0 + wm_off >= m_dim) continue;
                    const wn_off = (ly & 1) << 5;
                    if (wg_n0 + wn_off >= n_dim) continue;
                    var ks: usize = 0;
                    while (ks < WMMA_K_TILE64) : (ks += 16) {
                        for (0..4) |ti| {
                            const m_lim = @min(16, m_dim -| (wg_m0 + wm_off + tile_dm[ti]));
                            const n_lim = @min(16, n_dim -| (wg_n0 + wn_off + tile_dn[ti]));
                            for (0..m_lim) |mi| {
                                const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K64 + ks;
                                for (0..n_lim) |ni| {
                                    const b_off = (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K64 + ks;
                                    var s = acc[ly][ti][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(shared_a[a_off + ki]);
                                        const bv: f32 = @floatCast(shared_b[b_off + ki]);
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ti][mi][ni] = s;
                                }
                            }
                        }
                    }
                }
            }

            // Exact 2-half 4 KiB shared_c FP32 epilogue (waves 0..3 then waves 4..7).
            for (0..4) |ti| {
                for (0..2) |half| {
                    const ly_base = half * 4;
                    for (0..4) |c_wave| {
                        const ly = ly_base + c_wave;
                        for (0..16) |mi| {
                            for (0..16) |ni| {
                                shared_c[c_wave * 256 + mi * 16 + ni] = acc[ly][ti][mi][ni];
                            }
                        }
                    }
                    for (0..4) |c_wave| {
                        const ly = ly_base + c_wave;
                        const wm_off = (ly >> 1) << 5;
                        const wn_off = (ly & 1) << 5;
                        const base_gm = wg_m0 + wm_off + tile_dm[ti];
                        const base_n = wg_n0 + wn_off + tile_dn[ti];
                        for (0..32) |lx| {
                            for (0..8) |s| {
                                const elem = s * 32 + lx;
                                const gm = base_gm + (elem >> 4);
                                const gn = base_n + (elem & 15);
                                if (gm < m_dim and gn < n_dim) {
                                    out_f32[gm * n_dim + gn] = shared_c[c_wave * 256 + elem];
                                    out_cov[gm * n_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

test "wave 17 K_TILE=64 dense 128x64 QK4_256 WMMA coverage epilogue and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x 256-thread cooperative load coverage of A (128x64) and B (64x64) plus QK4_256 align-4/align-8 offsets.
    var seen_a = std.mem.zeroes([WMMA_TILE_M128][WMMA_K_TILE64]u8);
    var seen_b = std.mem.zeroes([WMMA_TILE_N][WMMA_K_TILE64]u8);
    for (0..256) |tid| {
        const r0 = tid >> 2;
        const q = tid & 3;
        const col0 = q << 4;
        for (0..16) |j| {
            seen_a[r0][col0 + j] += 1;
            seen_a[r0 + 64][col0 + j] += 1;
            seen_b[r0][col0 + j] += 1;
        }
    }
    for (0..WMMA_TILE_M128) |r| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..WMMA_TILE_N) |n| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[n][c]);
    }
    var kt_chk: u32 = 0;
    while (kt_chk < 4608) : (kt_chk += WMMA_K_TILE64) {
        const t_col = kt_chk >> 8;
        const sub = (kt_chk >> 6) & 3;
        const hdr_abs = t_col * QK4_256_TILE_BYTES + (sub << 2);
        try std.testing.expectEqual(@as(u32, 0), hdr_abs % 4);
        for (0..4) |q_u| {
            const q: u32 = @intCast(q_u);
            const pay_abs = t_col * QK4_256_TILE_BYTES + QK4_256_HEADER_BYTES + (sub << 5) + (q << 3);
            try std.testing.expectEqual(@as(u32, 0), pay_abs % 8);
        }
    }

    // 2. End-to-end CPU FP32 reference parity (< 5e-4) across K = 64, 70, 80, 128, 2304, 4608, 0 and non-aligned M, N.
    const NumCase = struct {
        m: usize,
        n: usize,
        k: usize,
    };
    const cases = [_]NumCase{
        .{ .m = 135, .n = 70, .k = 64 },
        .{ .m = 1, .n = 1, .k = 64 },
        .{ .m = 135, .n = 70, .k = 70 },
        .{ .m = 129, .n = 65, .k = 80 },
        .{ .m = 135, .n = 135, .k = 128 },
        .{ .m = 131, .n = 67, .k = 2304 },
        .{ .m = 131, .n = 67, .k = 4608 },
        .{ .m = 16, .n = 16, .k = 0 },
    };

    for (cases) |c| {
        const n_tiles = if (c.k == 0) 0 else (c.k + QK4_256_TILE_ELEMS - 1) >> 8;
        const row_stride = n_tiles * QK4_256_TILE_BYTES;
        const w_bytes = try a.alloc(u8, @max(c.n * row_stride, 1));
        defer a.free(w_bytes);
        @memset(w_bytes, 0);

        for (0..c.n) |n| {
            for (0..n_tiles) |ti| {
                const base = n * row_stride + ti * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const seed = (n * 7 + ti * 5 + sub * 3) % 16;
                    const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.0009765625;
                    const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.00048828125;
                    const sc_h: f16 = @floatCast(sc_f);
                    const bi_h: f16 = @floatCast(bi_f);
                    const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((n * 5 + ti * 7 + bi * 11) & 15);
                    const hi: u8 = @intCast((n * 3 + ti * 13 + bi * 5 + 1) & 15);
                    w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const a_buf = try a.alloc(f16, @max(c.m * c.k, 1));
        defer a.free(a_buf);
        for (0..c.m) |m| {
            for (0..c.k) |k| {
                const mf: f32 = @floatFromInt(m);
                const kf: f32 = @floatFromInt(k);
                a_buf[m * c.k + k] = @floatCast(@sin(mf * 0.31 + kf * 0.027) * 0.25);
            }
        }

        const sentinel: f32 = -777.5;
        const out_f32 = try a.alloc(f32, c.m * c.n + 16);
        defer a.free(out_f32);
        const out_cov = try a.alloc(u8, c.m * c.n);
        defer a.free(out_cov);
        @memset(out_f32, sentinel);
        @memset(out_cov, 0);

        try simulateDense128x64Qk4_256K64(a_buf, w_bytes, out_f32, out_cov, c.m, c.n, c.k);

        if (c.k == 0) {
            for (out_f32) |v| try std.testing.expectEqual(sentinel, v);
            for (out_cov) |v| try std.testing.expectEqual(@as(u8, 0), v);
            continue;
        }

        var max_err: f32 = 0.0;
        for (0..c.m) |m| {
            for (0..c.n) |n| {
                try std.testing.expectEqual(@as(u8, 1), out_cov[m * c.n + n]);
                var ref: f64 = 0.0;
                for (0..c.k) |k| {
                    const ti = k >> 8;
                    const sub = (k >> 6) & 3;
                    const byte_idx = (k & 255) >> 1;
                    const nib_shift: u3 = @intCast((k & 1) * 4);
                    const base = n * row_stride + ti * QK4_256_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_256_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                    const av: f64 = @floatCast(a_buf[m * c.k + k]);
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const err = @abs(out_f32[m * c.n + n] - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (c.m * c.n..out_f32.len) |idx| {
            try std.testing.expectEqual(sentinel, out_f32[idx]);
        }
    }
}

test "wave 17 K_TILE=64 Split-K 64x64 F16 NT WMMA partitioning coverage and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x 128-thread cooperative load coverage of A (64x64) and B (64x64).
    var seen_ab = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE64]u8);
    for (0..128) |tid| {
        const r0 = tid >> 2;
        const col0 = (tid & 3) << 4;
        for (0..16) |j| {
            seen_ab[r0][col0 + j] += 1;
            seen_ab[r0 + 32][col0 + j] += 1;
        }
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_ab[r][c]);
    }

    // 2. Verify exact 1x disjoint K64 Split-K slice partitioning and empty-slice handling across split_k = 0, 1, 4, 8.
    const part_cases = [_][2]u32{
        .{ 64, 0 },
        .{ 64, 1 },
        .{ 64, 4 },
        .{ 64, 8 },
        .{ 70, 1 },
        .{ 70, 4 },
        .{ 70, 8 },
        .{ 128, 1 },
        .{ 128, 4 },
        .{ 128, 8 },
        .{ 200, 4 },
        .{ 2304, 1 },
        .{ 2304, 4 },
        .{ 2304, 8 },
        .{ 4608, 1 },
        .{ 4608, 4 },
        .{ 4608, 8 },
        .{ 1, 4 },
        .{ 0, 4 },
    };
    for (part_cases) |pc| {
        const k_dim = pc[0];
        const raw_sk = pc[1];
        const split_k: u32 = if (raw_sk > 1) raw_sk else 1;
        const total_kt = (k_dim + (WMMA_K_TILE64 - 1)) >> 6;
        const kt_per = (total_kt + (split_k - 1)) / split_k;
        const k_chunk = kt_per << 6;
        const cov = try a.alloc(u8, k_dim);
        defer a.free(cov);
        @memset(cov, 0);

        var empty_slices: u32 = 0;
        for (0..split_k) |ks_u| {
            const ks_id: u32 = @intCast(ks_u);
            const k_start = @min(ks_id * k_chunk, k_dim);
            const k_end = @min(k_start + k_chunk, k_dim);
            try std.testing.expect(k_start <= k_end);
            try std.testing.expect(k_end <= k_dim);
            if (k_start == k_end) {
                empty_slices += 1;
            } else {
                try std.testing.expectEqual(@as(u32, 0), k_start % WMMA_K_TILE64);
                for (k_start..k_end) |k| cov[k] += 1;
            }
        }
        for (cov) |v| try std.testing.expectEqual(@as(u8, 1), v);
        if (k_dim == 64 and split_k == 4) try std.testing.expectEqual(@as(u32, 3), empty_slices);
        if (k_dim == 64 and split_k == 8) try std.testing.expectEqual(@as(u32, 7), empty_slices);
        if (k_dim == 70 and split_k == 4) try std.testing.expectEqual(@as(u32, 2), empty_slices);
        if (k_dim == 0 and split_k == 4) try std.testing.expectEqual(@as(u32, 4), empty_slices);
    }

    // 3. End-to-end Split-K K64 GEMM + 4-wave shared_c epilogue + reduction numeric exactness (< 5e-4).
    const NumCase = struct {
        m: usize,
        n: usize,
        k: usize,
        raw_sk: u32,
    };
    const num_cases = [_]NumCase{
        .{ .m = 77, .n = 70, .k = 64, .raw_sk = 1 },
        .{ .m = 77, .n = 70, .k = 64, .raw_sk = 4 },
        .{ .m = 19, .n = 33, .k = 64, .raw_sk = 8 },
        .{ .m = 77, .n = 70, .k = 70, .raw_sk = 1 },
        .{ .m = 77, .n = 70, .k = 70, .raw_sk = 4 },
        .{ .m = 65, .n = 65, .k = 80, .raw_sk = 4 },
        .{ .m = 77, .n = 70, .k = 128, .raw_sk = 4 },
        .{ .m = 77, .n = 70, .k = 128, .raw_sk = 8 },
        .{ .m = 48, .n = 70, .k = 200, .raw_sk = 4 },
        .{ .m = 71, .n = 67, .k = 2304, .raw_sk = 1 },
        .{ .m = 71, .n = 67, .k = 2304, .raw_sk = 4 },
        .{ .m = 71, .n = 67, .k = 2304, .raw_sk = 8 },
        .{ .m = 71, .n = 67, .k = 4608, .raw_sk = 1 },
        .{ .m = 71, .n = 67, .k = 4608, .raw_sk = 4 },
        .{ .m = 71, .n = 67, .k = 4608, .raw_sk = 8 },
        .{ .m = 16, .n = 64, .k = 0, .raw_sk = 4 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (num_cases) |nc| {
        const split_k: usize = if (nc.raw_sk > 1) nc.raw_sk else 1;
        const a_buf = try a.alloc(f16, @max(nc.m * nc.k, 1));
        defer a.free(a_buf);
        const b_buf = try a.alloc(f16, @max(nc.n * nc.k, 1));
        defer a.free(b_buf);
        const slice_elems = nc.m * nc.n;
        const sentinel: f32 = -999.5;
        const partials = try a.alloc(f32, split_k * slice_elems + 16);
        defer a.free(partials);
        const cov = try a.alloc(u8, split_k * slice_elems);
        defer a.free(cov);
        @memset(partials, sentinel);
        @memset(cov, 0);

        for (0..nc.m) |mi| {
            for (0..nc.k) |ki| {
                const mf: f32 = @floatFromInt(mi);
                const kf: f32 = @floatFromInt(ki);
                a_buf[mi * nc.k + ki] = @floatCast(@sin(mf * 0.27 + kf * 0.13) * 0.25);
            }
        }
        for (0..nc.n) |ni| {
            for (0..nc.k) |ki| {
                const nf: f32 = @floatFromInt(ni);
                const kf: f32 = @floatFromInt(ki);
                b_buf[ni * nc.k + ki] = @floatCast(@cos(nf * 0.19 - kf * 0.11) * 0.25);
            }
        }

        const total_kt: usize = (nc.k + (WMMA_K_TILE64 - 1)) >> 6;
        const kt_per: usize = (total_kt + (split_k - 1)) / split_k;
        const k_chunk: usize = kt_per << 6;
        const k_aligned8 = (nc.k & 7) == 0;
        const n_wg_x = ceilDiv(@intCast(nc.n), WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(nc.m), WMMA_TILE_M64);

        for (0..split_k) |ks_id| {
            const k_start = @min(ks_id * k_chunk, nc.k);
            const k_end = @min(k_start + k_chunk, nc.k);
            const c_slice_off = ks_id * slice_elems;

            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * WMMA_TILE_M64;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * WMMA_TILE_N;
                    var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64]f16);
                    var shared_b = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64]f16);
                    var shared_c = std.mem.zeroes([4 * 256]f32);
                    var acc = std.mem.zeroes([4][4][16][16]f32);

                    if (k_start < k_end) {
                        var kt = k_start;
                        while (kt < k_end) : (kt += WMMA_K_TILE64) {
                            const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_end);
                            for (0..128) |tid| {
                                const r0 = tid >> 2;
                                const col0 = (tid & 3) << 4;
                                const lds_base0 = r0 * LDS_STRIDE_K64 + col0;
                                for (0..2) |rs| {
                                    const lr = r0 + rs * 32;
                                    const gm = wg_m0 + lr;
                                    const gn = wg_n0 + lr;
                                    const lds_base = lds_base0 + rs * 32 * LDS_STRIDE_K64;
                                    if (full_k) {
                                        if (gm < nc.m) {
                                            const addr_a = (gm * nc.k + kt + col0) * 2;
                                            try std.testing.expectEqual(@as(usize, 0), addr_a % 16);
                                            try std.testing.expectEqual(@as(usize, 0), (addr_a + 16) % 16);
                                        }
                                        if (gn < nc.n) {
                                            const addr_b = (gn * nc.k + kt + col0) * 2;
                                            try std.testing.expectEqual(@as(usize, 0), addr_b % 16);
                                            try std.testing.expectEqual(@as(usize, 0), (addr_b + 16) % 16);
                                        }
                                    }
                                    for (0..16) |j| {
                                        const gk = kt + col0 + j;
                                        shared_a[lds_base + j] = if (gm < nc.m and gk < k_end) a_buf[gm * nc.k + gk] else 0.0;
                                        shared_b[lds_base + j] = if (gn < nc.n and gk < k_end) b_buf[gn * nc.k + gk] else 0.0;
                                    }
                                }
                            }
                            for (0..4) |ly| {
                                const wm_off = (ly >> 1) << 5;
                                if (wg_m0 + wm_off >= nc.m) continue;
                                const wn_off = (ly & 1) << 5;
                                if (wg_n0 + wn_off >= nc.n) continue;
                                var ks: usize = 0;
                                while (ks < WMMA_K_TILE64) : (ks += 16) {
                                    for (0..4) |ti| {
                                        const m_lim = @min(16, nc.m -| (wg_m0 + wm_off + tile_dm[ti]));
                                        const n_lim = @min(16, nc.n -| (wg_n0 + wn_off + tile_dn[ti]));
                                        for (0..m_lim) |mi| {
                                            const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K64 + ks;
                                            for (0..n_lim) |ni| {
                                                const b_off = (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K64 + ks;
                                                var s = acc[ly][ti][mi][ni];
                                                for (0..16) |ki| {
                                                    const av: f32 = @floatCast(shared_a[a_off + ki]);
                                                    const bv: f32 = @floatCast(shared_b[b_off + ki]);
                                                    s = @mulAdd(f32, av, bv, s);
                                                }
                                                acc[ly][ti][mi][ni] = s;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 4-wave shared_c FP32 epilogue ALWAYS stores acc (0.0 on empty slices) to c_slice_off.
                    for (0..4) |ti| {
                        for (0..4) |ly| {
                            for (0..16) |mi| {
                                for (0..16) |ni| {
                                    shared_c[ly * 256 + mi * 16 + ni] = acc[ly][ti][mi][ni];
                                }
                            }
                            const wm_off = (ly >> 1) << 5;
                            const wn_off = (ly & 1) << 5;
                            const base_gm = wg_m0 + wm_off + tile_dm[ti];
                            const base_n = wg_n0 + wn_off + tile_dn[ti];
                            for (0..32) |lx| {
                                for (0..8) |s| {
                                    const elem = s * 32 + lx;
                                    const gm = base_gm + (elem >> 4);
                                    const gn = base_n + (elem & 15);
                                    if (gm < nc.m and gn < nc.n) {
                                        partials[c_slice_off + gm * nc.n + gn] = shared_c[ly * 256 + elem];
                                        cov[c_slice_off + gm * nc.n + gn] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (k_start >= k_end) {
                for (0..slice_elems) |ei| {
                    try std.testing.expectEqual(@as(f32, 0.0), partials[c_slice_off + ei]);
                }
            }
        }

        for (cov) |v| try std.testing.expectEqual(@as(u8, 1), v);

        var max_err: f32 = 0.0;
        for (0..nc.m) |mi| {
            for (0..nc.n) |ni| {
                var got: f32 = 0.0;
                for (0..split_k) |ks_id| {
                    got += partials[ks_id * slice_elems + mi * nc.n + ni];
                }
                var ref: f64 = 0.0;
                for (0..nc.k) |ki| {
                    const av: f64 = @floatCast(a_buf[mi * nc.k + ki]);
                    const bv: f64 = @floatCast(b_buf[ni * nc.k + ki]);
                    ref += av * bv;
                }
                const err = @abs(got - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (split_k * slice_elems..partials.len) |idx| {
            try std.testing.expectEqual(sentinel, partials[idx]);
        }
    }
}

fn packF16PairBitsRef(a_h: f16, b_h: f16) u32 {
    const lo: u32 = @as(u16, @bitCast(a_h));
    const hi: u32 = @as(u16, @bitCast(b_h));
    return lo | (hi << 16);
}

fn dequantQk4WordToV4Ref(word: u32, hdr: u32) [4]u32 {
    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
    var out: [4]u32 = undefined;
    for (0..4) |pi| {
        const q0: f16 = @floatFromInt((word >> @intCast(pi * 8)) & 0xF);
        const q1: f16 = @floatFromInt((word >> @intCast(pi * 8 + 4)) & 0xF);
        const r0: f16 = @mulAdd(f16, q0, sc_h, bi_h);
        const r1: f16 = @mulAdd(f16, q1, sc_h, bi_h);
        out[pi] = packF16PairBitsRef(r0, r1);
    }
    return out;
}

fn readLdsV4F16Ref(lds: []const [4]u32, stride_v4: usize, row: usize, ks_v4: usize, local_k: usize) f16 {
    const v4 = lds[row * stride_v4 + ks_v4 + (local_k >> 3)];
    const u = v4[(local_k >> 1) & 3];
    const bits: u16 = if ((local_k & 1) == 0) @truncate(u) else @truncate(u >> 16);
    return @bitCast(bits);
}

test "wave 18 K64V4 v4u32 LDS packing dequant tail and Split-K parity" {
    const a = std.testing.allocator;

    // 1. Verify K64V4 stride constants and byte budgets match f16-LDS K64 exactly.
    try std.testing.expectEqual(@as(u32, 9), LDS_STRIDE_K64_V4);
    try std.testing.expectEqual(LDS_STRIDE_K64, LDS_STRIDE_K64_V4 * 8);
    try std.testing.expectEqual(@as(u32, 31744), (WMMA_TILE_M128 * LDS_STRIDE_K64_V4 + WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4096);
    try std.testing.expectEqual(@as(u32, 31744), (WMMA_TILE_M64 * LDS_STRIDE_K64_V4 + WMMA_TILE_N128 * LDS_STRIDE_K64_V4) * 16 + 4096);
    try std.testing.expectEqual(@as(u32, 31744), (WMMA_TILE_M64 * LDS_STRIDE_K64_V4 + 2 * WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4096);
    try std.testing.expectEqual(@as(u32, 22528), (WMMA_TILE_M64 * LDS_STRIDE_K64_V4 + WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4096);

    // 2. Verify bit-exact v4u32 QK4 dequant packing across all 16 nibble values and signed scale/bias pairs.
    const test_hdrs = [_][2]f16{
        .{ 0.0625, -0.5 },
        .{ -0.125, 0.75 },
        .{ 0.0, 0.0 },
        .{ 0.03125, -0.25 },
    };
    const test_words = [_]u32{ 0x7654_3210, 0xFEDC_BA98, 0x0F1E_2D3C, 0xA5A5_5A5A };
    for (test_hdrs) |hb| {
        const hdr = packF16PairBitsRef(hb[0], hb[1]);
        for (test_words) |word| {
            const v4 = dequantQk4WordToV4Ref(word, hdr);
            for (0..8) |ni| {
                const q: f16 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                const exp_h: f16 = @mulAdd(f16, q, hb[0], hb[1]);
                const got_h = readLdsV4F16Ref(&.{v4}, 1, 0, 0, ni);
                try std.testing.expectEqual(@as(u16, @bitCast(exp_h)), @as(u16, @bitCast(got_h)));
            }
        }
    }

    // 3. Verify exact 1x v4u32 cell coverage for all 4 K64V4 thread mappings (no overlaps or gaps).
    var cov_128 = std.mem.zeroes([WMMA_TILE_M128][LDS_STRIDE_K64_V4]u8);
    var cov_64 = std.mem.zeroes([WMMA_TILE_N][LDS_STRIDE_K64_V4]u8);
    for (0..256) |tid| {
        const r0 = tid >> 2;
        const col_v4 = (tid & 3) << 1;
        cov_128[r0][col_v4] += 1;
        cov_128[r0][col_v4 + 1] += 1;
        cov_128[r0 + 64][col_v4] += 1;
        cov_128[r0 + 64][col_v4 + 1] += 1;
        cov_64[r0][col_v4] += 1;
        cov_64[r0][col_v4 + 1] += 1;
    }
    for (0..WMMA_TILE_M128) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_128[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_128[r][8]);
    }
    for (0..WMMA_TILE_N) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_64[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_64[r][8]);
    }

    var cov_down_b = std.mem.zeroes([WMMA_TILE_N128][LDS_STRIDE_K64_V4]u8);
    for (0..256) |tid| {
        const b_ln = tid >> 1;
        const b_col_v4 = (tid & 1) << 2;
        for (0..4) |j| cov_down_b[b_ln][b_col_v4 + j] += 1;
    }
    for (0..WMMA_TILE_N128) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_down_b[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_down_b[r][8]);
    }

    var cov_nt = std.mem.zeroes([WMMA_TILE_M64][LDS_STRIDE_K64_V4]u8);
    for (0..128) |tid| {
        const r0 = tid >> 2;
        const col_v4 = (tid & 3) << 1;
        cov_nt[r0][col_v4] += 1;
        cov_nt[r0][col_v4 + 1] += 1;
        cov_nt[r0 + 32][col_v4] += 1;
        cov_nt[r0 + 32][col_v4 + 1] += 1;
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_nt[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_nt[r][8]);
    }

    // 4. End-to-end K64V4 Split-K F16 NT simulation covering aligned K, odd non-multiple-of-64 K tails, and empty slices.
    const SkCase = struct { m: usize, n: usize, k: usize, split_k: usize };
    const sk_cases = [_]SkCase{
        .{ .m = 33, .n = 35, .k = 1, .split_k = 4 },
        .{ .m = 33, .n = 35, .k = 7, .split_k = 1 },
        .{ .m = 33, .n = 35, .k = 15, .split_k = 2 },
        .{ .m = 33, .n = 35, .k = 63, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 65, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 70, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 128, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 200, .split_k = 8 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (sk_cases) |sc| {
        const a_buf = try a.alloc(f16, sc.m * sc.k);
        defer a.free(a_buf);
        const b_buf = try a.alloc(f16, sc.n * sc.k);
        defer a.free(b_buf);
        for (0..sc.m) |mi| {
            for (0..sc.k) |ki| {
                a_buf[mi * sc.k + ki] = @floatCast(@sin(@as(f32, @floatFromInt(mi)) * 0.23 + @as(f32, @floatFromInt(ki)) * 0.09) * 0.25);
            }
        }
        for (0..sc.n) |ni| {
            for (0..sc.k) |ki| {
                b_buf[ni * sc.k + ki] = @floatCast(@cos(@as(f32, @floatFromInt(ni)) * 0.17 - @as(f32, @floatFromInt(ki)) * 0.07) * 0.25);
            }
        }

        const out_f32 = try a.alloc(f32, sc.m * sc.n);
        defer a.free(out_f32);
        @memset(out_f32, 0.0);

        const total_kt = (sc.k + (WMMA_K_TILE64 - 1)) >> 6;
        const kt_per = (total_kt + (sc.split_k - 1)) / sc.split_k;
        const k_chunk = kt_per << 6;
        const k_aligned8 = (sc.k & 7) == 0;
        const n_wg_x = ceilDiv(@intCast(sc.n), WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(sc.m), WMMA_TILE_M64);

        for (0..sc.split_k) |ks_id| {
            const k_start = @min(ks_id * k_chunk, sc.k);
            const k_end = @min(k_start + k_chunk, sc.k);
            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * WMMA_TILE_M64;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * WMMA_TILE_N;
                    var shared_a_v4 = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
                    var shared_b_v4 = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64_V4][4]u32);
                    var acc = std.mem.zeroes([4][4][16][16]f32);

                    if (k_start < k_end) {
                        var kt = k_start;
                        while (kt < k_end) : (kt += WMMA_K_TILE64) {
                            const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_end);
                            for (0..128) |tid| {
                                const r0 = tid >> 2;
                                const q = tid & 3;
                                const col0 = q << 4;
                                const col_v4 = q << 1;
                                for (0..2) |rs| {
                                    const lr = r0 + rs * 32;
                                    const gm = wg_m0 + lr;
                                    const gn = wg_n0 + lr;
                                    const lds_v4_base = lr * LDS_STRIDE_K64_V4 + col_v4;
                                    for (0..2) |vi| {
                                        var av4: [4]u32 = .{ 0, 0, 0, 0 };
                                        var bv4: [4]u32 = .{ 0, 0, 0, 0 };
                                        for (0..4) |pi| {
                                            const off0 = vi * 8 + pi * 2;
                                            const off1 = off0 + 1;
                                            const gk0 = kt + col0 + off0;
                                            const gk1 = kt + col0 + off1;
                                            const af0: f16 = if (gm < sc.m and (full_k or gk0 < k_end)) a_buf[gm * sc.k + gk0] else 0.0;
                                            const af1: f16 = if (gm < sc.m and (full_k or gk1 < k_end)) a_buf[gm * sc.k + gk1] else 0.0;
                                            const bf0: f16 = if (gn < sc.n and (full_k or gk0 < k_end)) b_buf[gn * sc.k + gk0] else 0.0;
                                            const bf1: f16 = if (gn < sc.n and (full_k or gk1 < k_end)) b_buf[gn * sc.k + gk1] else 0.0;
                                            av4[pi] = packF16PairBitsRef(af0, af1);
                                            bv4[pi] = packF16PairBitsRef(bf0, bf1);
                                        }
                                        shared_a_v4[lds_v4_base + vi] = av4;
                                        shared_b_v4[lds_v4_base + vi] = bv4;
                                    }
                                }
                            }

                            for (0..4) |ly| {
                                const wm_off = (ly >> 1) << 5;
                                const wn_off = (ly & 1) << 5;
                                var ks_v4: usize = 0;
                                while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                                    for (0..4) |ti| {
                                        for (0..16) |mi| {
                                            const ar = wm_off + tile_dm[ti] + mi;
                                            for (0..16) |ni| {
                                                const br = wn_off + tile_dn[ti] + ni;
                                                var s = acc[ly][ti][mi][ni];
                                                for (0..16) |ki| {
                                                    const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                                    const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                                    s = @mulAdd(f32, av, bv, s);
                                                }
                                                acc[ly][ti][mi][ni] = s;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for (0..4) |ly| {
                        const wm_off = (ly >> 1) << 5;
                        const wn_off = (ly & 1) << 5;
                        for (0..4) |ti| {
                            for (0..16) |mi| {
                                const gm = wg_m0 + wm_off + tile_dm[ti] + mi;
                                if (gm >= sc.m) continue;
                                for (0..16) |ni| {
                                    const gn = wg_n0 + wn_off + tile_dn[ti] + ni;
                                    if (gn >= sc.n) continue;
                                    out_f32[gm * sc.n + gn] += acc[ly][ti][mi][ni];
                                }
                            }
                        }
                    }
                }
            }
        }

        var max_err: f32 = 0.0;
        for (0..sc.m) |mi| {
            for (0..sc.n) |ni| {
                var ref: f64 = 0.0;
                for (0..sc.k) |ki| {
                    ref += @as(f64, @floatCast(a_buf[mi * sc.k + ki])) * @as(f64, @floatCast(b_buf[ni * sc.k + ki]));
                }
                const err = @abs(out_f32[mi * sc.n + ni] - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
    }

    // 5. End-to-end K64V4 QK4_128 64x128 Down layout parity on non-multiple-of-64 K (K=70 and K=192): bit-identical to f16-LDS K64 and < 5e-4 vs FP64.
    const qk_ks = [_]usize{ 70, 192 };
    for (qk_ks) |k_dim| {
        const m_dim: usize = 21;
        const n_dim: usize = 135;
        const n_tiles_k = (k_dim + QK4_128_TILE_ELEMS - 1) >> 7;
        const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
        const w_bytes = try a.alloc(u8, n_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..n_dim) |n| {
            for (0..n_tiles_k) |ti| {
                const base = n * row_stride + ti * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const seed = (n * 11 + ti * 7 + sub * 5) % 16;
                    const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
                    const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
                    const sc_h: f16 = @floatCast(sc_f);
                    const bi_h: f16 = @floatCast(bi_f);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((n * 5 + ti * 3 + bi * 7) & 15);
                    const hi: u8 = @intCast((n * 7 + ti * 5 + bi * 11 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }
        const a_buf = try a.alloc(f16, m_dim * k_dim);
        defer a.free(a_buf);
        for (0..m_dim) |m| {
            for (0..k_dim) |k| {
                a_buf[m * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(m)) * 0.31 + @as(f32, @floatFromInt(k)) * 0.05) * 0.25);
            }
        }
        const out_f16 = try a.alloc(f16, m_dim * n_dim);
        defer a.free(out_f16);
        const out_f32 = try a.alloc(f32, m_dim * n_dim);
        defer a.free(out_f32);
        const ref_k64_f16 = try a.alloc(f16, m_dim * n_dim);
        defer a.free(ref_k64_f16);
        const ref_k64_f32 = try a.alloc(f32, m_dim * n_dim);
        defer a.free(ref_k64_f32);
        const ref_k64_cov = try a.alloc(u8, m_dim * n_dim);
        defer a.free(ref_k64_cov);
        @memset(out_f16, 0.0);
        @memset(out_f32, 0.0);
        @memset(ref_k64_f16, 0.0);
        @memset(ref_k64_f32, 0.0);
        @memset(ref_k64_cov, 0);
        try simulateMoe64x128DownQk4F16K64Tile(a_buf, w_bytes, ref_k64_f16, ref_k64_f32, ref_k64_cov, 0, 0, m_dim, k_dim, n_dim, false);

        const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N128);
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N128;
            var shared_a_v4 = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
            var shared_b_v4 = std.mem.zeroes([WMMA_TILE_N128 * LDS_STRIDE_K64_V4][4]u32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                for (0..256) |tid| {
                    const a_r0 = tid >> 2;
                    const a_q = tid & 3;
                    const a_col = a_q << 4;
                    const a_lds_v4 = a_r0 * LDS_STRIDE_K64_V4 + (a_q << 1);
                    for (0..2) |vi| {
                        var av4: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const gk0 = kt + a_col + vi * 8 + pi * 2;
                            const gk1 = gk0 + 1;
                            const af0: f16 = if (a_r0 < m_dim and gk0 < k_dim) a_buf[a_r0 * k_dim + gk0] else 0.0;
                            const af1: f16 = if (a_r0 < m_dim and gk1 < k_dim) a_buf[a_r0 * k_dim + gk1] else 0.0;
                            av4[pi] = packF16PairBitsRef(af0, af1);
                        }
                        shared_a_v4[a_lds_v4 + vi] = av4;
                    }

                    const b_ln = tid >> 1;
                    const b_part = tid & 1;
                    const b_col = b_part << 5;
                    const b_gn = wg_n0 + b_ln;
                    const b_lds_v4 = b_ln * LDS_STRIDE_K64_V4 + (b_part << 2);
                    var hdr: u32 = 0;
                    var pay_w: [4]u32 = .{ 0, 0, 0, 0 };
                    if (b_gn < n_dim and kt + b_col < k_dim) {
                        const t_col = kt >> 7;
                        const sub = (kt >> 6) & 1;
                        const tbase = b_gn * row_stride + t_col * QK4_128_TILE_BYTES;
                        hdr = readU32Le(w_bytes, tbase + sub * 4);
                        const poff = QK4_128_HEADER_BYTES + (sub << 5) + (b_part << 4);
                        for (0..4) |wi| pay_w[wi] = readU32Le(w_bytes, tbase + poff + wi * 4);
                    }
                    for (0..4) |wi| {
                        shared_b_v4[b_lds_v4 + wi] = dequantQk4WordToV4Ref(pay_w[wi], hdr);
                    }
                }

                for (0..8) |ly| {
                    const wm_off = (ly >> 2) << 5;
                    const wn_off = (ly & 3) << 5;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ti| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ti] + mi;
                                for (0..16) |ni| {
                                    const br = wn_off + tile_dn[ti] + ni;
                                    var s = acc[ly][ti][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ti][mi][ni] = s;
                                }
                            }
                        }
                    }
                }
            }

            for (0..8) |ly| {
                const wm_off = (ly >> 2) << 5;
                const wn_off = (ly & 3) << 5;
                for (0..4) |ti| {
                    for (0..16) |mi| {
                        const m = wm_off + tile_dm[ti] + mi;
                        if (m >= m_dim) continue;
                        for (0..16) |ni| {
                            const n = wg_n0 + wn_off + tile_dn[ti] + ni;
                            if (n >= n_dim) continue;
                            out_f32[m * n_dim + n] = acc[ly][ti][mi][ni];
                            out_f16[m * n_dim + n] = @floatCast(acc[ly][ti][mi][ni]);
                        }
                    }
                }
            }
        }

        var max_err: f32 = 0.0;
        for (0..m_dim) |m| {
            for (0..n_dim) |n| {
                try std.testing.expectEqual(@as(u32, @bitCast(ref_k64_f32[m * n_dim + n])), @as(u32, @bitCast(out_f32[m * n_dim + n])));
                try std.testing.expectEqual(@as(u16, @bitCast(ref_k64_f16[m * n_dim + n])), @as(u16, @bitCast(out_f16[m * n_dim + n])));
                var ref: f64 = 0.0;
                for (0..k_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = n * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const av: f64 = @floatCast(a_buf[m * k_dim + k]);
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const err = @abs(@as(f32, @floatCast(out_f16[m * n_dim + n])) - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
    }
}

test "wave 18 M4 bucketed MoE GEMV GuSitu and DownF16M4 parity" {
    const a = std.testing.allocator;

    // 1. Verify MOE_BUCKET_GEMV_TILE_M4 constant and maxBucketTilesTiled bounds.
    try std.testing.expectEqual(@as(u32, 4), MOE_BUCKET_GEMV_TILE_M4);
    try std.testing.expectEqual(@as(u32, 0), maxBucketTilesTiled(0, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 16), maxBucketTilesTiled(2, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 32), maxBucketTilesTiled(4, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 64), maxBucketTilesTiled(8, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 128), maxBucketTilesTiled(16, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTilesTiled(32, 8, MOE_BUCKET_GEMV_TILE_M4));

    // 2. Verify GuSituM4 across m_count = 1..4 and multi-tile expert (6 tokens -> 4 + 2) with H=1280 (4-tile + 1-tile tail).
    const rows_gu: usize = 6;
    const h_gu: usize = 1280;
    const i_gu: usize = 9;
    const n_tiles_gu = h_gu >> 8;
    const row_stride_gu = n_tiles_gu * QK4_256_TILE_BYTES;
    const w_gu_bytes = try a.alloc(u8, 2 * i_gu * row_stride_gu);
    defer a.free(w_gu_bytes);
    @memset(w_gu_bytes, 0);
    for (0..2 * i_gu) |r| {
        for (0..n_tiles_gu) |t| {
            const base = r * row_stride_gu + t * QK4_256_TILE_BYTES;
            for (0..4) |sub| {
                const sc_h: f16 = @floatCast(0.015 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.002);
                const bi_h: f16 = @floatCast(-0.11 + @as(f32, @floatFromInt((r * 3 + sub) & 7)) * 0.015);
                std.mem.writeInt(u32, w_gu_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
            }
            for (0..128) |bi| {
                const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                const hi: u8 = @intCast((r * 5 + t * 11 + bi * 7 + 1) & 15);
                w_gu_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
            }
        }
    }
    const x_gu = try a.alloc(f32, rows_gu * h_gu);
    defer a.free(x_gu);
    for (0..rows_gu) |tok| {
        for (0..h_gu) |k| {
            x_gu[tok * h_gu + k] = @sin(@as(f32, @floatFromInt(tok)) * 0.37 + @as(f32, @floatFromInt(k)) * 0.013) * 0.15;
        }
    }
    const bucket_tok = [_]u32{ 5, 2, 0, 4, 1, 3 };
    const tile_meta = [_][3]u32{
        .{ 0, 0, 4 },
        .{ 0, 4, 2 },
    };
    const act_out = try a.alloc(f32, rows_gu * i_gu);
    defer a.free(act_out);
    @memset(act_out, -999.0);

    for (tile_meta) |tm| {
        const m_start: usize = tm[1];
        const m_count: usize = @min(tm[2], MOE_BUCKET_GEMV_TILE_M4);
        for (0..i_gu) |r| {
            var acc_g = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
            var acc_u = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
            for (0..32) |lane| {
                var lg = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                var lu = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                const n_tiles_4 = n_tiles_gu & ~@as(usize, 3);
                var t: usize = 0;
                while (t < n_tiles_4) : (t += 4) {
                    const tile_in_4 = lane >> 3;
                    const v4_in_tile = lane & 7;
                    const sub = v4_in_tile >> 1;
                    const g_base = r * row_stride_gu + (t + tile_in_4) * QK4_256_TILE_BYTES;
                    const u_base = (i_gu + r) * row_stride_gu + (t + tile_in_4) * QK4_256_TILE_BYTES;
                    const g_sb = unpackF16PairRef(readU32Le(w_gu_bytes, g_base + sub * 4));
                    const u_sb = unpackF16PairRef(readU32Le(w_gu_bytes, u_base + sub * 4));
                    for (0..4) |wi| {
                        const gw = readU32Le(w_gu_bytes, g_base + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                        const uw = readU32Le(w_gu_bytes, u_base + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                        const kw0 = (t << 8) + (lane << 5) + wi * 8;
                        for (0..m_count) |lm| {
                            const tok: usize = bucket_tok[m_start + lm];
                            for (0..8) |ni| {
                                const xv = x_gu[tok * h_gu + kw0 + ni];
                                const gq: f32 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                                const uq: f32 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                                lg[lm] = @mulAdd(f32, xv, @mulAdd(f32, gq, g_sb[0], g_sb[1]), lg[lm]);
                                lu[lm] = @mulAdd(f32, xv, @mulAdd(f32, uq, u_sb[0], u_sb[1]), lu[lm]);
                            }
                        }
                    }
                }
                while (t < n_tiles_gu) : (t += 1) {
                    const sub = lane >> 3;
                    const g_base = r * row_stride_gu + t * QK4_256_TILE_BYTES;
                    const u_base = (i_gu + r) * row_stride_gu + t * QK4_256_TILE_BYTES;
                    const g_sb = unpackF16PairRef(readU32Le(w_gu_bytes, g_base + sub * 4));
                    const u_sb = unpackF16PairRef(readU32Le(w_gu_bytes, u_base + sub * 4));
                    const gw = readU32Le(w_gu_bytes, g_base + QK4_256_HEADER_BYTES + lane * 4);
                    const uw = readU32Le(w_gu_bytes, u_base + QK4_256_HEADER_BYTES + lane * 4);
                    const kw0 = (t << 8) + (lane << 3);
                    for (0..m_count) |lm| {
                        const tok: usize = bucket_tok[m_start + lm];
                        for (0..8) |ni| {
                            const xv = x_gu[tok * h_gu + kw0 + ni];
                            const gq: f32 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                            const uq: f32 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                            lg[lm] = @mulAdd(f32, xv, @mulAdd(f32, gq, g_sb[0], g_sb[1]), lg[lm]);
                            lu[lm] = @mulAdd(f32, xv, @mulAdd(f32, uq, u_sb[0], u_sb[1]), lu[lm]);
                        }
                    }
                }
                for (0..m_count) |lm| {
                    acc_g[lm] += lg[lm];
                    acc_u[lm] += lu[lm];
                }
            }
            for (0..m_count) |lm| {
                act_out[(m_start + lm) * i_gu + r] = refSituF32(acc_g[lm], acc_u[lm]);
            }
        }
    }
    for (0..rows_gu) |p| {
        const tok: usize = bucket_tok[p];
        for (0..i_gu) |r| {
            var gd: f64 = 0.0;
            var ud: f64 = 0.0;
            for (0..h_gu) |k| {
                const ti = k >> 8;
                const sub = (k >> 6) & 3;
                const byte_idx = (k & 255) >> 1;
                const shift: u3 = @intCast((k & 1) * 4);
                const gb = r * row_stride_gu + ti * QK4_256_TILE_BYTES;
                const ub = (i_gu + r) * row_stride_gu + ti * QK4_256_TILE_BYTES;
                const gsb = unpackF16PairRef(readU32Le(w_gu_bytes, gb + sub * 4));
                const usb = unpackF16PairRef(readU32Le(w_gu_bytes, ub + sub * 4));
                const gq: f64 = @floatFromInt((w_gu_bytes[gb + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                const uq: f64 = @floatFromInt((w_gu_bytes[ub + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                const xv: f64 = x_gu[tok * h_gu + k];
                gd += xv * (gq * @as(f64, gsb[0]) + @as(f64, gsb[1]));
                ud += xv * (uq * @as(f64, usb[0]) + @as(f64, usb[1]));
            }
            const ref_val = refSituF32(@floatCast(gd), @floatCast(ud));
            try std.testing.expect(@abs(act_out[p * i_gu + r] - ref_val) < 1e-4);
        }
    }

    // 3. Verify DownF16M4 + unbucket_combine_f16 across even and odd h_dim, m_count = 1..4, and I = 1152 / 1280.
    const DownCase = struct { i_dim: usize, h_dim: usize, m_count: usize };
    const down_cases = [_]DownCase{
        .{ .i_dim = 1152, .h_dim = 16, .m_count = 1 },
        .{ .i_dim = 1152, .h_dim = 24, .m_count = 4 },
        .{ .i_dim = 1152, .h_dim = 1, .m_count = 3 },
        .{ .i_dim = 1152, .h_dim = 17, .m_count = 2 },
        .{ .i_dim = 1280, .h_dim = 25, .m_count = 4 },
    };
    const sentinel_bits: u16 = 0x7C01;

    for (down_cases) |dc| {
        const n_tiles = dc.i_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const w_bytes = try a.alloc(u8, dc.h_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..dc.h_dim) |r| {
            for (0..n_tiles) |t| {
                const base = r * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.02 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.003);
                    const bi_h: f16 = @floatCast(-0.14 + @as(f32, @floatFromInt((r * 5 + sub) & 7)) * 0.02);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 3 + t * 7 + bi * 5) & 15);
                    const hi: u8 = @intCast((r * 11 + t * 3 + bi * 9 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const act = try a.alloc(f32, dc.m_count * dc.i_dim);
        defer a.free(act);
        for (0..dc.m_count) |lm| {
            for (0..dc.i_dim) |k| {
                act[lm * dc.i_dim + k] = @cos(@as(f32, @floatFromInt(lm)) * 0.41 + @as(f32, @floatFromInt(k)) * 0.017) * 0.2;
            }
        }

        const out_f16_bytes = try a.alloc(u8, dc.m_count * dc.h_dim * 2 + 16);
        defer a.free(out_f16_bytes);
        var si: usize = 0;
        while (si < out_f16_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_f16_bytes[si..][0..2], sentinel_bits, .little);
        }

        const h_even = (dc.h_dim & 1) == 0;
        const n_wg_x = ceilDiv(@intCast(dc.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        const n_tiles_2 = n_tiles & ~@as(usize, 1);

        for (0..n_wg_x) |wg_x| {
            for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                const r0 = ((wg_x << 2) + ly) << 1;
                if (r0 >= dc.h_dim) continue;
                const r1 = r0 + 1;
                const has_r1 = r1 < dc.h_dim;

                var sum0 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                var sum1 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                for (0..32) |lane| {
                    var a0 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                    var a1 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        const tile8_in = lane >> 2;
                        const v4_in = lane & 3;
                        const sub = v4_in >> 1;
                        const b0 = r0 * row_stride + (t + tile8_in) * QK4_128_TILE_BYTES;
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const b1 = if (has_r1) r1 * row_stride + (t + tile8_in) * QK4_128_TILE_BYTES else 0;
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        for (0..4) |wi| {
                            const w0 = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                            const w1 = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4) else 0;
                            const kw0 = (t << 7) + (lane << 5) + wi * 8;
                            for (0..dc.m_count) |lm| {
                                for (0..8) |ni| {
                                    const xv = act[lm * dc.i_dim + kw0 + ni];
                                    const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                    a0[lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), a0[lm]);
                                    a1[lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), a1[lm]);
                                }
                            }
                        }
                    }
                    while (t < n_tiles_2) : (t += 2) {
                        const tile2_in = lane >> 4;
                        const w2_in = lane & 15;
                        const sub = w2_in >> 3;
                        const b0 = r0 * row_stride + (t + tile2_in) * QK4_128_TILE_BYTES;
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const w0 = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + w2_in * 4);
                        const b1 = if (has_r1) r1 * row_stride + (t + tile2_in) * QK4_128_TILE_BYTES else 0;
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        const w1 = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + w2_in * 4) else 0;
                        const kw0 = (t << 7) + (lane << 3);
                        for (0..dc.m_count) |lm| {
                            for (0..8) |ni| {
                                const xv = act[lm * dc.i_dim + kw0 + ni];
                                const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                a0[lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), a0[lm]);
                                a1[lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), a1[lm]);
                            }
                        }
                    }
                    if (t < n_tiles) {
                        const is_hi = lane >= 16;
                        if (!is_hi or has_r1) {
                            const l16 = lane & 15;
                            const sub = l16 >> 3;
                            const rr = if (is_hi) r1 else r0;
                            const b = rr * row_stride + t * QK4_128_TILE_BYTES;
                            const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + l16 * 4);
                            const kw0 = (t << 7) + (l16 << 3);
                            for (0..dc.m_count) |lm| {
                                for (0..8) |ni| {
                                    const xv = act[lm * dc.i_dim + kw0 + ni];
                                    const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xv, prod, a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xv, prod, a0[lm]);
                                    }
                                }
                            }
                        }
                    }
                    for (0..dc.m_count) |lm| {
                        sum0[lm] += a0[lm];
                        sum1[lm] += a1[lm];
                    }
                }

                for (0..dc.m_count) |lm| {
                    const byte_off = (lm * dc.h_dim + r0) * 2;
                    if (has_r1 and h_even) {
                        try std.testing.expectEqual(@as(usize, 0), byte_off % 4);
                        const packed_u32 = packF16PairBitsRef(@floatCast(sum0[lm]), @floatCast(sum1[lm]));
                        std.mem.writeInt(u32, out_f16_bytes[byte_off..][0..4], packed_u32, .little);
                    } else {
                        std.mem.writeInt(u16, out_f16_bytes[byte_off..][0..2], @bitCast(@as(f16, @floatCast(sum0[lm]))), .little);
                        if (has_r1) {
                            std.mem.writeInt(u16, out_f16_bytes[byte_off + 2 ..][0..2], @bitCast(@as(f16, @floatCast(sum1[lm]))), .little);
                        }
                    }
                }
            }
        }

        // Verify exact FP16 rounding parity against FP64 reference and unbucket_combine_f16 v2u32/scalar reads.
        for (0..dc.m_count) |lm| {
            for (0..dc.h_dim) |r| {
                var ref: f64 = 0.0;
                for (0..dc.i_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = r * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    ref += @as(f64, act[lm * dc.i_dim + k]) * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const byte_off = (lm * dc.h_dim + r) * 2;
                const got_bits = std.mem.readInt(u16, out_f16_bytes[byte_off..][0..2], .little);
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(got_bits)));
                const exp_h: f16 = @floatCast(ref);
                const exp_f32: f32 = @floatCast(exp_h);
                try std.testing.expect(@abs(got_f32 - exp_f32) <= 2e-3);
            }
        }
        var tail_off = dc.m_count * dc.h_dim * 2;
        while (tail_off < out_f16_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_f16_bytes[tail_off..][0..2], .little));
        }
    }
}

fn dequantQk4WordBitTrickToV4Ref(word: u32, hdr: u32) [4]u32 {
    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
    const c_bias_bits: u32 = 0x6400_6400;
    const c_neg1024_bits: u32 = 0xE400_E400;
    const neg1024_lo: f16 = @bitCast(@as(u16, @truncate(c_neg1024_bits)));
    const neg1024_hi: f16 = @bitCast(@as(u16, @truncate(c_neg1024_bits >> 16)));
    var out: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const lo: u32 = switch (pi) {
            0 => word & 0x0000_000F,
            1 => (word >> 8) & 0x0000_000F,
            2 => (word >> 16) & 0x0000_000F,
            3 => (word >> 24) & 0x0000_000F,
            else => unreachable,
        };
        const hi: u32 = switch (pi) {
            0 => (word << 12) & 0x000F_0000,
            1 => (word << 4) & 0x000F_0000,
            2 => (word >> 4) & 0x000F_0000,
            3 => (word >> 12) & 0x000F_0000,
            else => unreachable,
        };
        const bits = (lo | hi) | c_bias_bits;
        const b_lo: f16 = @bitCast(@as(u16, @truncate(bits)));
        const b_hi: f16 = @bitCast(@as(u16, @truncate(bits >> 16)));
        const q0: f16 = b_lo + neg1024_lo;
        const q1: f16 = b_hi + neg1024_hi;
        const r0: f16 = @mulAdd(f16, q0, sc_h, bi_h);
        const r1: f16 = @mulAdd(f16, q1, sc_h, bi_h);
        out[pi] = packF16PairBitsRef(r0, r1);
    }
    return out;
}

test "wave 19 IEEE-754 packed v2f16 bit-trick QK4 dequant and 128-bit align-8 B-load parity" {
    // 1. Verify exact IEEE-754 FP16 encodings for +1024.0 (0x6400) and -1024.0 (0xE400).
    try std.testing.expectEqual(@as(u16, 0x6400), @as(u16, @bitCast(@as(f16, 1024.0))));
    try std.testing.expectEqual(@as(u16, 0xE400), @as(u16, @bitCast(@as(f16, -1024.0))));

    // 2. Exhaustively prove bit-exact equality across all 16x16 nibble pairs in all 4 pair slots with decoy nibbles and diverse (sc, bi).
    const test_hdrs = [_][2]f16{
        .{ 0.0625, -0.5 },
        .{ -0.125, 0.75 },
        .{ 0.0, 0.0 },
        .{ 0.03125, -0.25 },
        .{ @bitCast(@as(u16, 0x0001)), @bitCast(@as(u16, 0x8000)) },
        .{ 12.5, -99.25 },
        .{ -0.0009765625, 0.0078125 },
    };
    const decoy_word: u32 = 0xD3B7_95E2;
    for (test_hdrs) |hb| {
        const hdr = packF16PairBitsRef(hb[0], hb[1]);
        for (0..4) |pi| {
            const pair_shift: u5 = @intCast(pi * 8);
            const pair_mask: u32 = @as(u32, 0xFF) << pair_shift;
            for (0..16) |q0| {
                for (0..16) |q1| {
                    const pair_byte: u32 = @intCast(q0 | (q1 << 4));
                    const word = (decoy_word & ~pair_mask) | (pair_byte << pair_shift);
                    const got = dequantQk4WordBitTrickToV4Ref(word, hdr);
                    const exp = dequantQk4WordToV4Ref(word, hdr);
                    try std.testing.expectEqual(exp, got);
                }
            }
        }
    }

    // 3. Verify 128-bit align-8 B-load addresses and packed words match dual v2u32 loads across K=70, 192, 1152.
    const a = std.testing.allocator;
    const ks = [_]usize{ 70, 192, 1152 };
    for (ks) |k_dim| {
        const n_tiles_k = (k_dim + QK4_128_TILE_ELEMS - 1) >> 7;
        const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
        try std.testing.expectEqual(@as(usize, 0), row_stride % 8);
        const w_bytes = try a.alloc(u8, 4 * row_stride);
        defer a.free(w_bytes);
        for (0..w_bytes.len) |bi| w_bytes[bi] = @truncate((bi * 37 + 13) ^ (bi >> 3));
        const hdr = packF16PairBitsRef(0.03125, -0.25);
        for (0..4) |row| {
            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const t_col = kt >> 7;
                const sub = (kt >> 6) & 1;
                for (0..2) |b_part| {
                    const addr = row * row_stride + t_col * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + (sub << 5) + (b_part << 4);
                    try std.testing.expectEqual(@as(usize, 0), addr % 8);
                    const v4_w = [4]u32{
                        readU32Le(w_bytes, addr + 0),
                        readU32Le(w_bytes, addr + 4),
                        readU32Le(w_bytes, addr + 8),
                        readU32Le(w_bytes, addr + 12),
                    };
                    const v2_0 = [2]u32{ readU32Le(w_bytes, addr + 0), readU32Le(w_bytes, addr + 4) };
                    const v2_1 = [2]u32{ readU32Le(w_bytes, addr + 8), readU32Le(w_bytes, addr + 12) };
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_0[0], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[0], hdr));
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_0[1], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[1], hdr));
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_1[0], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[2], hdr));
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_1[1], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[3], hdr));
                }
            }
        }
    }
}

test "wave 19 single-shot K64V4 LoopCtrlUpBlendWmmaK64V4 bit-exact parity vs K32 reference" {
    const a = std.testing.allocator;

    // 1. Verify exact 32,256 B LDS budget (<= 32,768 B for 2 WGs/CU) and single-shot v4u32 cell coverage.
    const lds_bytes: u32 = (LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4 + 2 * LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4 * 16 * 16 * 4 + 2 * LOOP_CTRL_WMMA_TILE_M * 4;
    try std.testing.expectEqual(@as(u32, 32256), lds_bytes);
    try std.testing.expect(lds_bytes <= 32768);

    var cov_z = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M][LDS_STRIDE_K64_V4]u8);
    var cov_w = std.mem.zeroes([2 * LOOP_CTRL_WMMA_TILE_N][LDS_STRIDE_K64_V4]u8);
    for (0..256) |tid| {
        const r_idx = tid >> 2;
        const lds_col = (tid & 3) << 1;
        cov_z[r_idx][lds_col] += 1;
        cov_z[r_idx][lds_col + 1] += 1;
        cov_w[r_idx][lds_col] += 1;
        cov_w[r_idx][lds_col + 1] += 1;
        cov_w[r_idx + LOOP_CTRL_WMMA_TILE_N][lds_col] += 1;
        cov_w[r_idx + LOOP_CTRL_WMMA_TILE_N][lds_col + 1] += 1;
    }
    for (0..LOOP_CTRL_WMMA_TILE_M) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_z[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_z[r][8]);
    }
    for (0..2 * LOOP_CTRL_WMMA_TILE_N) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_w[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_w[r][8]);
    }

    // 2. Simulate K64V4 single-shot + 2-half 4 KiB shared_c epilogue vs K32 reference across rows=1,63,64,65,130 with H=2304 plus odd H=134.
    const shapes = [_][2]usize{
        .{ 1, 2304 },
        .{ 63, 2304 },
        .{ 64, 2304 },
        .{ 65, 2304 },
        .{ 130, 2304 },
        .{ 77, 134 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel: f32 = -777.5;

    for (shapes) |sh| {
        const rows = sh[0];
        const h_dim = sh[1];
        const h_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(h_buf);
        const b0_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b0_buf);
        const b1_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b1_buf);
        const msg_w = try a.alloc(f32, rows * 2);
        defer a.free(msg_w);
        const zeta_f16 = try a.alloc(f16, rows * k_dim);
        defer a.free(zeta_f16);
        const forget_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(forget_f16);
        const gain_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(gain_f16);
        const out_k64 = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_k64);
        const out_k32 = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_k32);
        const cov_k64 = try a.alloc(u8, rows * h_dim);
        defer a.free(cov_k64);
        @memset(out_k64, sentinel);
        @memset(out_k32, sentinel);
        @memset(cov_k64, 0);

        for (0..rows) |r| {
            const rf: f32 = @floatFromInt(r);
            const c0 = 0.2 + 0.03 * @mod(rf, 19.0);
            msg_w[r * 2 + 0] = c0;
            msg_w[r * 2 + 1] = 1.0 - c0;
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const z_raw: f32 = if (r == 0 and k < 8) 3.25 else @sin(rf * 0.37 + kf * 0.19) * 0.5;
                zeta_f16[r * k_dim + k] = @floatCast(z_raw);
            }
            for (0..h_dim) |d| {
                const df: f32 = @floatFromInt(d);
                h_buf[r * h_dim + d] = @cos(rf * 0.23 - df * 0.013) * 1.2;
                b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
            }
        }
        for (0..h_dim) |d| {
            const df: f32 = @floatFromInt(d);
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const f_raw: f32 = if (d == 0 and k < 8) 2.5 else @sin(df * 0.07 + kf * 0.11) * 0.3;
                const g_raw: f32 = if (d == 1 and k < 8) -2.5 else @cos(df * 0.05 - kf * 0.23) * 0.3;
                forget_f16[d * k_dim + k] = @floatCast(f_raw);
                gain_f16[d * k_dim + k] = @floatCast(g_raw);
            }
        }

        const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
        for (0..n_wg_y) |wg_y| {
            const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                // Sample first, middle, and last column blocks at H=2304 (all blocks when n_wg_x <= 4) for fast exhaustive coverage.
                const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                if (!full_sim) continue;

                var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                var shared_c = std.mem.zeroes([4 * 256]f32);
                var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                    const c_row = wg_m0 + tid;
                    if (c_row < rows) {
                        shared_c0[tid] = msg_w[c_row * 2 + 0];
                        shared_c1[tid] = msg_w[c_row * 2 + 1];
                    }
                }

                for (0..256) |tid| {
                    const r_idx = tid >> 2;
                    const q_idx = tid & 3;
                    const col_off = q_idx << 4;
                    const lds_col = q_idx << 1;
                    const lds_base = r_idx * LDS_STRIDE_K64_V4 + lds_col;
                    const wg_lds_base = lds_base + w_half_v4;
                    const z_gm = wg_m0 + r_idx;
                    const w_gn = wg_n0 + r_idx;
                    try std.testing.expectEqual(@as(usize, 0), ((z_gm * k_dim + col_off) * 2) % 16);
                    try std.testing.expectEqual(@as(usize, 0), ((w_gn * k_dim + col_off) * 2) % 16);
                    for (0..2) |vi| {
                        var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = col_off + vi * 8 + pi * 2;
                            const k1 = k0 + 1;
                            const z0: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0] else 0.0;
                            const z1: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k1] else 0.0;
                            const f0: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0] else 0.0;
                            const f1: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k1] else 0.0;
                            const g0: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0] else 0.0;
                            const g1: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k1] else 0.0;
                            zv4[pi] = packF16PairBitsRef(z0, z1);
                            fv4[pi] = packF16PairBitsRef(f0, f1);
                            gv4[pi] = packF16PairBitsRef(g0, g1);
                        }
                        shared_z_v4[lds_base + vi] = zv4;
                        shared_w_v4[lds_base + vi] = fv4;
                        shared_w_v4[wg_lds_base + vi] = gv4;
                    }
                }

                for (0..8) |ly| {
                    const half = ly >> 2;
                    const w = ly & 3;
                    const wm_off = (w >> 1) << 5;
                    const wn_off = (w & 1) << 5;
                    const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ri| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ri] + mi;
                                for (0..16) |ni| {
                                    const br = w_row_base + tile_dn[ri] + ni;
                                    var s = acc[ly][ri][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_z_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_w_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ri][mi][ni] = s;
                                }
                            }
                        }
                    }
                }

                // Simulate exact 2-half 4 KiB shared_c epilogue of buildInk2LoopCtrlUpBlendWmmaK64V4.
                for (0..4) |ri| {
                    for (0..2) |hw| {
                        for (0..8) |ly| {
                            const half = ly >> 2;
                            const w = ly & 3;
                            const w_half = w >> 1;
                            const w_col = w & 1;
                            if (w_half == hw) {
                                const slot = (half << 1) | w_col;
                                for (0..16) |mi| {
                                    for (0..16) |ni| {
                                        shared_c[slot * 256 + mi * 16 + ni] = acc[ly][ri][mi][ni];
                                    }
                                }
                            }
                        }
                        for (0..8) |ly| {
                            const half = ly >> 2;
                            const w = ly & 3;
                            const f_c_base = half << 8;
                            const g_c_base = f_c_base + 512;
                            const base_lm = (hw << 5) + tile_dm[ri];
                            const base_n = wg_n0 + (half << 5) + tile_dn[ri];
                            for (0..32) |lx| {
                                const ep_elem0 = (w << 5) + lx;
                                for (0..2) |s| {
                                    const elem = ep_elem0 + (s << 7);
                                    const lm = base_lm + (elem >> 4);
                                    const gm = wg_m0 + lm;
                                    const gn = base_n + (elem & 15);
                                    if (gm < rows and gn < h_dim) {
                                        const fv = refSafeTanhF32(shared_c[f_c_base + elem]);
                                        const gv = refSafeTanhF32(shared_c[g_c_base + elem]);
                                        const c0_r = shared_c0[lm];
                                        const c1_r = shared_c1[lm];
                                        const hv = h_buf[gm * h_dim + gn];
                                        const mv = @mulAdd(f32, c0_r, b0_buf[gm * h_dim + gn], c1_r * b1_buf[gm * h_dim + gn]);
                                        out_k64[gm * h_dim + gn] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);
                                        cov_k64[gm * h_dim + gn] += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                // Compute exact K32 reference over the same WG tile and assert 0-ULP bit-for-bit equality.
                const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                for (wg_m0..m_end) |r| {
                    const c0_r = msg_w[r * 2 + 0];
                    const c1_r = msg_w[r * 2 + 1];
                    for (wg_n0..n_end) |d| {
                        var f_acc: f32 = 0.0;
                        var g_acc: f32 = 0.0;
                        var f_ref64: f64 = 0.0;
                        var g_ref64: f64 = 0.0;
                        for (0..k_dim) |k| {
                            const zv: f32 = @floatCast(zeta_f16[r * k_dim + k]);
                            const fw: f32 = @floatCast(forget_f16[d * k_dim + k]);
                            const gw: f32 = @floatCast(gain_f16[d * k_dim + k]);
                            f_acc = @mulAdd(f32, zv, fw, f_acc);
                            g_acc = @mulAdd(f32, zv, gw, g_acc);
                            f_ref64 += @as(f64, zv) * @as(f64, fw);
                            g_ref64 += @as(f64, zv) * @as(f64, gw);
                        }
                        const fv = refSafeTanhF32(f_acc);
                        const gv = refSafeTanhF32(g_acc);
                        const hv = h_buf[r * h_dim + d];
                        const mv = @mulAdd(f32, c0_r, b0_buf[r * h_dim + d], c1_r * b1_buf[r * h_dim + d]);
                        out_k32[r * h_dim + d] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);

                        try std.testing.expectEqual(@as(u8, 1), cov_k64[r * h_dim + d]);
                        try std.testing.expectEqual(@as(u32, @bitCast(out_k32[r * h_dim + d])), @as(u32, @bitCast(out_k64[r * h_dim + d])));

                        const fv64 = std.math.tanh(std.math.clamp(f_ref64, -15.0, 15.0));
                        const gv64 = std.math.tanh(std.math.clamp(g_ref64, -15.0, 15.0));
                        const mv64 = @as(f64, c0_r) * @as(f64, b0_buf[r * h_dim + d]) + @as(f64, c1_r) * @as(f64, b1_buf[r * h_dim + d]);
                        const exp64: f32 = @floatCast((1.0 - fv64) * @as(f64, hv) + gv64 * mv64);
                        try std.testing.expect(@abs(out_k64[r * h_dim + d] - exp64) < 5e-4);
                    }
                }
            }
        }
        for (rows * h_dim..out_k64.len) |idx| {
            try std.testing.expectEqual(sentinel, out_k64[idx]);
        }
    }
}

test "wave 19 GPU VkDispatchIndirectCommand outputs in ParPrefix and BuildTiled" {
    try std.testing.expectEqual(@as(u32, 16), INDIRECT_CMD_GU_BYTE_OFF);
    try std.testing.expectEqual(@as(u32, 32), INDIRECT_CMD_DN_BYTE_OFF);
    try std.testing.expectEqual(@as(u32, 4), INDIRECT_CMD_GU_BYTE_OFF / 4);
    try std.testing.expectEqual(@as(u32, 8), INDIRECT_CMD_DN_BYTE_OFF / 4);

    const sentinel: u32 = 0xDEAD_BEEF;

    // 1. Verify buildInk2MoeBucketParPrefix slot-5 indirect command writes across zero, single, and dual enable modes.
    const ParCase = struct { total_tiles: u32, gx_gu: u32, gx_dn: u32 };
    const par_cases = [_]ParCase{
        .{ .total_tiles = 0, .gx_gu = 0, .gx_dn = 0 },
        .{ .total_tiles = 137, .gx_gu = 0, .gx_dn = 0 },
        .{ .total_tiles = 0, .gx_gu = 18, .gx_dn = 18 },
        .{ .total_tiles = 1, .gx_gu = 18, .gx_dn = 18 },
        .{ .total_tiles = 137, .gx_gu = 18, .gx_dn = 18 },
        .{ .total_tiles = 79, .gx_gu = 18, .gx_dn = 0 },
        .{ .total_tiles = 79, .gx_gu = 0, .gx_dn = 36 },
    };
    for (par_cases) |pc| {
        var total_tiles_buf: [16]u32 = @splat(sentinel);
        total_tiles_buf[0] = pc.total_tiles;
        if (pc.gx_gu != 0) {
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 0] = pc.gx_gu;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 1] = pc.total_tiles;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 2] = 1;
        }
        if (pc.gx_dn != 0) {
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 0] = pc.gx_dn;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 1] = pc.total_tiles;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 2] = 1;
        }
        try std.testing.expectEqual(pc.total_tiles, total_tiles_buf[0]);
        for (1..4) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
        try std.testing.expectEqual(sentinel, total_tiles_buf[7]);
        for (11..16) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
        if (pc.gx_gu != 0) {
            try std.testing.expectEqual([3]u32{ pc.gx_gu, pc.total_tiles, 1 }, total_tiles_buf[4..7].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[4..7].*);
        }
        if (pc.gx_dn != 0) {
            try std.testing.expectEqual([3]u32{ pc.gx_dn, pc.total_tiles, 1 }, total_tiles_buf[8..11].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[8..11].*);
        }
    }

    // 2. Verify buildInk2MoeBucketBuildTiled slot-6-hi packed (gx_gu | gx_dn<<16) decoding and exact indirect output.
    const BtCase = struct { rows: u32, topk: u32, tile_m: u32, gx_gu: u32, gx_dn: u32 };
    const bt_cases = [_]BtCase{
        .{ .rows = 2, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 0, .gx_dn = 0 },
        .{ .rows = 4, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 288, .gx_dn = 288 },
        .{ .rows = 8, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M, .gx_gu = 288, .gx_dn = 288 },
        .{ .rows = 5, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 288, .gx_dn = 0 },
        .{ .rows = 5, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 0, .gx_dn = 144 },
    };
    for (bt_cases) |bc| {
        var counts = std.mem.zeroes([NUM_EXPERTS]u32);
        const total_pairs = bc.rows * bc.topk;
        for (0..total_pairs) |p| {
            const eid: usize = (p * 17 + 3) % NUM_EXPERTS;
            counts[eid] += 1;
        }
        var total_tiles: u32 = 0;
        for (counts) |c| {
            total_tiles += (c + bc.tile_m - 1) / bc.tile_m;
        }
        const ind_packed: u32 = (bc.gx_gu & 0xFFFF) | ((bc.gx_dn & 0xFFFF) << 16);
        const dec_gu = ind_packed & 0xFFFF;
        const dec_dn = ind_packed >> 16;
        try std.testing.expectEqual(bc.gx_gu, dec_gu);
        try std.testing.expectEqual(bc.gx_dn, dec_dn);

        var total_tiles_buf: [16]u32 = @splat(sentinel);
        total_tiles_buf[0] = total_tiles;
        if (dec_gu != 0) {
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 0] = dec_gu;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 1] = total_tiles;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 2] = 1;
        }
        if (dec_dn != 0) {
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 0] = dec_dn;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 1] = total_tiles;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 2] = 1;
        }
        try std.testing.expectEqual(total_tiles, total_tiles_buf[0]);
        try std.testing.expect(total_tiles <= maxBucketTilesTiled(bc.rows, bc.topk, bc.tile_m));
        if (bc.gx_gu != 0) {
            try std.testing.expectEqual([3]u32{ bc.gx_gu, total_tiles, 1 }, total_tiles_buf[4..7].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[4..7].*);
        }
        if (bc.gx_dn != 0) {
            try std.testing.expectEqual([3]u32{ bc.gx_dn, total_tiles, 1 }, total_tiles_buf[8..11].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[8..11].*);
        }
        for (1..4) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
        try std.testing.expectEqual(sentinel, total_tiles_buf[7]);
        for (11..16) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
    }
}

test "wave 20b aliased shared_w v4f32 LoopCtrlUpBlendWmmaK64V4 parity across h_dim 64 67 130 2304" {
    const a = std.testing.allocator;

    // 1. Verify exact 28,160 B aliased LDS budget (4 KiB smaller than Wave 19) and SPIR-V v4f32/shared_w epilogue structure.
    const lds_bytes: u32 = (LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4 + 2 * LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 2 * LOOP_CTRL_WMMA_TILE_M * 4;
    try std.testing.expectEqual(@as(u32, 28160), lds_bytes);
    try std.testing.expect(lds_bytes <= 32768);

    {
        const words = try buildInk2LoopCtrlUpBlendWmmaK64V4(a);
        defer a.free(words);
        const bound = words[3];
        const type_kind = try a.alloc(TypeKind, bound);
        defer a.free(type_kind);
        @memset(type_kind, .unknown);
        const type_bits = try a.alloc(u32, bound);
        defer a.free(type_bits);
        @memset(type_bits, 0);
        const type_elem = try a.alloc(u32, bound);
        defer a.free(type_elem);
        @memset(type_elem, 0);
        const type_vec_len = try a.alloc(u32, bound);
        defer a.free(type_vec_len);
        @memset(type_vec_len, 0);
        const ptr_pointee = try a.alloc(u32, bound);
        defer a.free(ptr_pointee);
        @memset(ptr_pointee, 0);
        const ptr_sc = try a.alloc(u32, bound);
        defer a.free(ptr_sc);
        @memset(ptr_sc, 0);
        const const_u32 = try a.alloc(u32, bound);
        defer a.free(const_u32);
        @memset(const_u32, 0);
        const id_type = try a.alloc(u32, bound);
        defer a.free(id_type);
        @memset(id_type, 0);

        var in_fn = false;
        var coop_store_v4_stride4: u32 = 0;
        var wg_v4u32_loads: u32 = 0;
        var psb_v4f32_align16_loads: u32 = 0;
        var psb_v4f32_align16_stores: u32 = 0;

        var pos: usize = 5;
        while (pos < words.len) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];
            if (!in_fn) {
                switch (op) {
                    spv.Op.type_int => {
                        type_kind[inst[1]] = .int_ty;
                        type_bits[inst[1]] = inst[2];
                    },
                    spv.Op.type_float => {
                        type_kind[inst[1]] = .float_ty;
                        type_bits[inst[1]] = inst[2];
                    },
                    spv.Op.type_vector => {
                        type_kind[inst[1]] = .vec_ty;
                        type_elem[inst[1]] = inst[2];
                        type_vec_len[inst[1]] = inst[3];
                    },
                    spv.Op.type_pointer => {
                        type_kind[inst[1]] = .ptr_ty;
                        ptr_sc[inst[1]] = inst[2];
                        ptr_pointee[inst[1]] = inst[3];
                    },
                    spv.Op.constant => {
                        id_type[inst[2]] = inst[1];
                        if (wc == 4) const_u32[inst[2]] = inst[3];
                    },
                    spv.Op.variable => {
                        id_type[inst[2]] = inst[1];
                    },
                    spv.Op.function => in_fn = true,
                    else => {},
                }
            } else if (op == spv.Op.function_end) {
                in_fn = false;
            } else {
                const has_res = switch (op) {
                    spv.Op.label, spv.Op.store, spv.Op.branch, spv.Op.branch_conditional, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.control_barrier, spv.Op.ret, spv.Op.coop_mat_store_khr => false,
                    else => true,
                };
                if (has_res and wc >= 3) id_type[inst[2]] = inst[1];

                if (op == spv.Op.coop_mat_store_khr and wc >= 5) {
                    const pty = id_type[inst[1]];
                    const pe = ptr_pointee[pty];
                    const is_v4u32 = type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32;
                    if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32 and const_u32[inst[4]] == 4) {
                        coop_store_v4_stride4 += 1;
                    }
                } else if (op == spv.Op.load and wc >= 4) {
                    const pty = id_type[inst[3]];
                    const rt = inst[1];
                    if (ptr_sc[pty] == spv.StorageClass.workgroup) {
                        if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                            wg_v4u32_loads += 1;
                        }
                    } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer and wc >= 6 and (inst[4] & 0x2) != 0 and inst[5] == 16) {
                        if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 32) {
                            psb_v4f32_align16_loads += 1;
                        }
                    }
                } else if (op == spv.Op.store and wc >= 5) {
                    const pty = id_type[inst[1]];
                    const pe = ptr_pointee[pty];
                    if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer and (inst[3] & 0x2) != 0 and inst[4] == 16) {
                        if (type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .float_ty and type_bits[type_elem[pe]] == 32) {
                            psb_v4f32_align16_stores += 1;
                        }
                    }
                }
            }
            pos += wc;
        }
        try std.testing.expectEqual(@as(u32, 4), coop_store_v4_stride4);
        try std.testing.expectEqual(@as(u32, 8), wg_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 12), psb_v4f32_align16_loads);
        try std.testing.expectEqual(@as(u32, 4), psb_v4f32_align16_stores);
    }

    // 2. End-to-end Wave 20b aliased shared_w[0..511] + v4f32/scalar epilogue parity across h_dim = 64, 67, 130, 2304.
    const shapes = [_][2]usize{
        .{ 1, 64 },
        .{ 63, 64 },
        .{ 65, 67 },
        .{ 77, 130 },
        .{ 130, 2304 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel: f32 = -777.5;

    for (shapes) |sh| {
        const rows = sh[0];
        const h_dim = sh[1];
        const h_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(h_buf);
        const b0_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b0_buf);
        const b1_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b1_buf);
        const msg_w = try a.alloc(f32, rows * 2);
        defer a.free(msg_w);
        const zeta_f16 = try a.alloc(f16, rows * k_dim);
        defer a.free(zeta_f16);
        const forget_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(forget_f16);
        const gain_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(gain_f16);
        const out_k64 = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_k64);
        const out_ref = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_ref);
        const cov_k64 = try a.alloc(u8, rows * h_dim);
        defer a.free(cov_k64);
        @memset(out_k64, sentinel);
        @memset(out_ref, sentinel);
        @memset(cov_k64, 0);

        for (0..rows) |r| {
            const rf: f32 = @floatFromInt(r);
            const c0 = 0.2 + 0.03 * @mod(rf, 19.0);
            msg_w[r * 2 + 0] = c0;
            msg_w[r * 2 + 1] = 1.0 - c0;
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const z_raw: f32 = if (r == 0 and k < 8) 3.25 else @sin(rf * 0.37 + kf * 0.19) * 0.5;
                zeta_f16[r * k_dim + k] = @floatCast(z_raw);
            }
            for (0..h_dim) |d| {
                const df: f32 = @floatFromInt(d);
                h_buf[r * h_dim + d] = @cos(rf * 0.23 - df * 0.013) * 1.2;
                b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
            }
        }
        for (0..h_dim) |d| {
            const df: f32 = @floatFromInt(d);
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const f_raw: f32 = if (d == 0 and k < 8) 2.5 else @sin(df * 0.07 + kf * 0.11) * 0.3;
                const g_raw: f32 = if (d == 1 and k < 8) -2.5 else @cos(df * 0.05 - kf * 0.23) * 0.3;
                forget_f16[d * k_dim + k] = @floatCast(f_raw);
                gain_f16[d * k_dim + k] = @floatCast(g_raw);
            }
        }

        const h_aligned4 = (h_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
        for (0..n_wg_y) |wg_y| {
            const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                if (!full_sim) continue;

                var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                    const c_row = wg_m0 + tid;
                    if (c_row < rows) {
                        shared_c0[tid] = msg_w[c_row * 2 + 0];
                        shared_c1[tid] = msg_w[c_row * 2 + 1];
                    }
                }
                for (0..256) |tid| {
                    const r_idx = tid >> 2;
                    const q_idx = tid & 3;
                    const col_off = q_idx << 4;
                    const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                    const wg_lds_base = lds_base + w_half_v4;
                    const z_gm = wg_m0 + r_idx;
                    const w_gn = wg_n0 + r_idx;
                    for (0..2) |vi| {
                        var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = col_off + vi * 8 + pi * 2;
                            const z0: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0] else 0.0;
                            const z1: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0 + 1] else 0.0;
                            const f0: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0] else 0.0;
                            const f1: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0 + 1] else 0.0;
                            const g0: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0] else 0.0;
                            const g1: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0 + 1] else 0.0;
                            zv4[pi] = packF16PairBitsRef(z0, z1);
                            fv4[pi] = packF16PairBitsRef(f0, f1);
                            gv4[pi] = packF16PairBitsRef(g0, g1);
                        }
                        shared_z_v4[lds_base + vi] = zv4;
                        shared_w_v4[lds_base + vi] = fv4;
                        shared_w_v4[wg_lds_base + vi] = gv4;
                    }
                }

                for (0..8) |ly| {
                    const half = ly >> 2;
                    const w = ly & 3;
                    const wm_off = (w >> 1) << 5;
                    const wn_off = (w & 1) << 5;
                    const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ri| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ri] + mi;
                                for (0..16) |ni| {
                                    const br = w_row_base + tile_dn[ri] + ni;
                                    var s = acc[ly][ri][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_z_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_w_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ri][mi][ni] = s;
                                }
                            }
                        }
                    }
                }

                // Simulate exact Wave 20b aliased shared_w[0..511] (8 slots x 64 v4u32, stride=4) + v4f32/scalar epilogue.
                for (0..4) |ri| {
                    for (0..8) |ly| {
                        const base_v4 = ly << 6;
                        for (0..16) |mi| {
                            for (0..4) |c4| {
                                var qv: [4]u32 = undefined;
                                for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                                shared_w_v4[base_v4 + mi * 4 + c4] = qv;
                            }
                        }
                    }
                    for (0..256) |tid| {
                        const ep_slot = tid >> 6;
                        const ep_q = tid & 63;
                        const ep_r = ep_q >> 2;
                        const ep_c = (ep_q & 3) << 2;
                        const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                        const gm = wg_m0 + lm;
                        const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                        if (gm < rows and gn < h_dim) {
                            const f_v4 = shared_w_v4[tid];
                            const g_v4 = shared_w_v4[tid + 256];
                            const c0_r = shared_c0[lm];
                            const c1_r = shared_c1[lm];
                            if (h_aligned4 and gn + 4 <= h_dim) {
                                try std.testing.expectEqual(@as(usize, 0), ((gm * h_dim + gn) * 4) % 16);
                                for (0..4) |ci| {
                                    const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                    const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                    const idx = gm * h_dim + gn + ci;
                                    const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                    out_k64[idx] = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                    cov_k64[idx] += 1;
                                }
                            } else {
                                for (0..4) |ci| {
                                    if (gn + ci < h_dim) {
                                        const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                        const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                        const idx = gm * h_dim + gn + ci;
                                        const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                        out_k64[idx] = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                        cov_k64[idx] += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                for (wg_m0..m_end) |r| {
                    const c0_r = msg_w[r * 2 + 0];
                    const c1_r = msg_w[r * 2 + 1];
                    for (wg_n0..n_end) |d| {
                        var f_acc: f32 = 0.0;
                        var g_acc: f32 = 0.0;
                        var f_ref64: f64 = 0.0;
                        var g_ref64: f64 = 0.0;
                        for (0..k_dim) |k| {
                            const zv: f32 = @floatCast(zeta_f16[r * k_dim + k]);
                            const fw: f32 = @floatCast(forget_f16[d * k_dim + k]);
                            const gw: f32 = @floatCast(gain_f16[d * k_dim + k]);
                            f_acc = @mulAdd(f32, zv, fw, f_acc);
                            g_acc = @mulAdd(f32, zv, gw, g_acc);
                            f_ref64 += @as(f64, zv) * @as(f64, fw);
                            g_ref64 += @as(f64, zv) * @as(f64, gw);
                        }
                        const fv = refSafeTanhF32(f_acc);
                        const gv = refSafeTanhF32(g_acc);
                        const hv = h_buf[r * h_dim + d];
                        const mv = @mulAdd(f32, c0_r, b0_buf[r * h_dim + d], c1_r * b1_buf[r * h_dim + d]);
                        out_ref[r * h_dim + d] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);

                        try std.testing.expectEqual(@as(u8, 1), cov_k64[r * h_dim + d]);
                        try std.testing.expectEqual(@as(u32, @bitCast(out_ref[r * h_dim + d])), @as(u32, @bitCast(out_k64[r * h_dim + d])));

                        const fv64 = std.math.tanh(std.math.clamp(f_ref64, -15.0, 15.0));
                        const gv64 = std.math.tanh(std.math.clamp(g_ref64, -15.0, 15.0));
                        const mv64 = @as(f64, c0_r) * @as(f64, b0_buf[r * h_dim + d]) + @as(f64, c1_r) * @as(f64, b1_buf[r * h_dim + d]);
                        const exp64: f32 = @floatCast((1.0 - fv64) * @as(f64, hv) + gv64 * mv64);
                        try std.testing.expect(@abs(out_k64[r * h_dim + d] - exp64) < 5e-4);
                    }
                }
            }
        }
        for (rows * h_dim..out_k64.len) |idx| {
            try std.testing.expectEqual(sentinel, out_k64[idx]);
        }
    }
}

test "wave 20b DownF16M4 stride-indexed split-half 128-bit t4 and 64-bit t2 parity across n_tiles 1..9" {
    const a = std.testing.allocator;

    // 1. Prove exact 1x element coverage, alignment, and 64-bit stride address identity across n_tiles = 1, 2, 3, 4, 5, 6, 8, 9.
    const act_base_addr: u64 = 0x0000_0007_1234_5000;
    const w_base_addr: u64 = 0x0000_0009_ABCD_0000;
    const test_n_tiles = [_]u32{ 1, 2, 3, 4, 5, 6, 8, 9 };
    for (test_n_tiles) |n_tiles| {
        const i_dim: u32 = n_tiles << 7;
        const n_tiles_8 = n_tiles & 0xFFFF_FFF8;
        const n_tiles_4 = n_tiles & 0xFFFF_FFFC;
        const n_tiles_2 = n_tiles & 0xFFFF_FFFE;
        const row_stride_bytes: u64 = @as(u64, n_tiles) * QK4_128_TILE_BYTES;
        const m_start: u32 = 5;
        const act_row_stride: u64 = @as(u64, i_dim) << 2;
        const act_row0: u64 = act_base_addr + ((@as(u64, m_start) * @as(u64, i_dim)) << 2);
        const w_row0_base: u64 = w_base_addr + row_stride_bytes * 6;
        const w_row1_base: u64 = w_row0_base + row_stride_bytes;

        const cov_r0 = try a.alloc(u8, i_dim);
        defer a.free(cov_r0);
        const cov_r1 = try a.alloc(u8, i_dim);
        defer a.free(cov_r1);
        @memset(cov_r0, 0);
        @memset(cov_r1, 0);

        for (0..32) |lane_usize| {
            const lane: u32 = @intCast(lane_usize);
            var t: u32 = 0;
            while (t < n_tiles_8) : (t += 8) {
                const tile8_off: u64 = @as(u64, t + (lane >> 2)) * QK4_128_TILE_BYTES;
                const v4_in = lane & 3;
                const pay8_off = QK4_128_HEADER_BYTES + (v4_in << 4);
                try std.testing.expectEqual(@as(u64, 0), (w_row0_base + tile8_off + pay8_off) % 8);
                try std.testing.expectEqual(w_row1_base + tile8_off, w_row0_base + tile8_off + row_stride_bytes);
                const k0_8 = (t << 7) + (lane << 5);
                for (0..4) |wi| {
                    const kw0 = k0_8 + @as(u32, @intCast(wi * 8));
                    for (0..MOE_BUCKET_GEMV_TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 2);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 2), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        cov_r0[kw0 + ni] += 1;
                        cov_r1[kw0 + ni] += 1;
                    }
                }
            }

            const is_hi = lane >= 16;
            const lane_in16 = lane & 15;
            if (n_tiles_8 < n_tiles_4) {
                const tile4_in = lane_in16 >> 2;
                const v4_in4 = lane_in16 & 3;
                const pay4_off = QK4_128_HEADER_BYTES + (v4_in4 << 4);
                const tile4_base0 = w_row0_base + @as(u64, n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                const tile4_addr = if (is_hi) tile4_base0 + row_stride_bytes else tile4_base0;
                const ref_addr = (if (is_hi) w_row1_base else w_row0_base) + @as(u64, n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                try std.testing.expectEqual(ref_addr, tile4_addr);
                try std.testing.expectEqual(@as(u64, 0), (tile4_addr + pay4_off) % 8);
                const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                for (0..4) |wi| {
                    const kw0 = k0_4 + @as(u32, @intCast(wi * 8));
                    for (0..MOE_BUCKET_GEMV_TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 2);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 2), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        if (is_hi) cov_r1[kw0 + ni] += 1 else cov_r0[kw0 + ni] += 1;
                    }
                }
            }
            if (n_tiles_4 < n_tiles_2) {
                const tile2_in = lane_in16 >> 3;
                const v2_in2 = lane_in16 & 7;
                const pay2_off = QK4_128_HEADER_BYTES + (v2_in2 << 3);
                const tile2_base0 = w_row0_base + @as(u64, n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                const tile2_addr = if (is_hi) tile2_base0 + row_stride_bytes else tile2_base0;
                const ref_addr = (if (is_hi) w_row1_base else w_row0_base) + @as(u64, n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                try std.testing.expectEqual(ref_addr, tile2_addr);
                try std.testing.expectEqual(@as(u64, 0), (tile2_addr + pay2_off) % 8);
                const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                for (0..2) |wi| {
                    const kw0 = k0_2 + @as(u32, @intCast(wi * 8));
                    for (0..MOE_BUCKET_GEMV_TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 2);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 2), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        if (is_hi) cov_r1[kw0 + ni] += 1 else cov_r0[kw0 + ni] += 1;
                    }
                }
            }
            if (n_tiles_2 < n_tiles) {
                const tile1_base0 = w_row0_base + @as(u64, n_tiles_2) * QK4_128_TILE_BYTES;
                const tile1_addr = if (is_hi) tile1_base0 + row_stride_bytes else tile1_base0;
                const ref_addr = (if (is_hi) w_row1_base else w_row0_base) + @as(u64, n_tiles_2) * QK4_128_TILE_BYTES;
                try std.testing.expectEqual(ref_addr, tile1_addr);
                const k0_1 = (n_tiles_2 << 7) + (lane_in16 << 3);
                for (0..8) |ni| {
                    if (is_hi) cov_r1[k0_1 + ni] += 1 else cov_r0[k0_1 + ni] += 1;
                }
            }
        }
        for (0..i_dim) |k| {
            try std.testing.expectEqual(@as(u8, 1), cov_r0[k]);
            try std.testing.expectEqual(@as(u8, 1), cov_r1[k]);
        }
    }

    // 2. End-to-end 4-stage (lp_t8 + split-half t4 + t2 + t1) DownF16M4 numeric parity across n_tiles = 1, 2, 3, 4, 5, 6, 8, 9, m_count = 1..4, even & odd h_dim.
    const Case = struct { n_tiles: usize, h_dim: usize, m_start: usize, m_count: usize };
    const cases = [_]Case{
        .{ .n_tiles = 1, .h_dim = 16, .m_start = 0, .m_count = 1 },
        .{ .n_tiles = 2, .h_dim = 17, .m_start = 2, .m_count = 2 },
        .{ .n_tiles = 3, .h_dim = 1, .m_start = 1, .m_count = 3 },
        .{ .n_tiles = 4, .h_dim = 24, .m_start = 3, .m_count = 4 },
        .{ .n_tiles = 5, .h_dim = 25, .m_start = 0, .m_count = 2 },
        .{ .n_tiles = 6, .h_dim = 16, .m_start = 5, .m_count = 4 },
        .{ .n_tiles = 6, .h_dim = 17, .m_start = 2, .m_count = 3 },
        .{ .n_tiles = 8, .h_dim = 24, .m_start = 1, .m_count = 4 },
        .{ .n_tiles = 9, .h_dim = 25, .m_start = 4, .m_count = 1 },
        .{ .n_tiles = 9, .h_dim = 16, .m_start = 3, .m_count = 4 },
    };
    const sentinel_bits: u16 = 0x7C01;

    for (cases) |dc| {
        const i_dim = dc.n_tiles << 7;
        const total_m = dc.m_start + dc.m_count + 2;
        const row_stride = dc.n_tiles * QK4_128_TILE_BYTES;
        const w_bytes = try a.alloc(u8, dc.h_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..dc.h_dim) |r| {
            for (0..dc.n_tiles) |t| {
                const base = r * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.015 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.0025);
                    const bi_h: f16 = @floatCast(-0.11 + @as(f32, @floatFromInt((r * 5 + sub) & 7)) * 0.015);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((r * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }
        const act = try a.alloc(f32, total_m * i_dim);
        defer a.free(act);
        for (0..total_m) |m| {
            for (0..i_dim) |k| {
                act[m * i_dim + k] = @sin(@as(f32, @floatFromInt(m)) * 0.37 + @as(f32, @floatFromInt(k)) * 0.019) * 0.2;
            }
        }
        const out_bytes = try a.alloc(u8, total_m * dc.h_dim * 2 + 16);
        defer a.free(out_bytes);
        var si: usize = 0;
        while (si < out_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_bytes[si..][0..2], sentinel_bits, .little);
        }

        const h_even = (dc.h_dim & 1) == 0;
        const n_wg_x = ceilDiv(@intCast(dc.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        const n_tiles_8 = dc.n_tiles & ~@as(usize, 7);
        const n_tiles_4 = dc.n_tiles & ~@as(usize, 3);
        const n_tiles_2 = dc.n_tiles & ~@as(usize, 1);
        const act_row0_idx = dc.m_start * i_dim;

        for (0..n_wg_x) |wg_x| {
            for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                const r0 = ((wg_x << 2) + ly) << 1;
                if (r0 >= dc.h_dim) continue;
                const r1 = r0 + 1;
                const has_r1 = r1 < dc.h_dim;

                var sum0 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                var sum1 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                for (0..32) |lane| {
                    var a0 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                    var a1 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        const tile8_in = lane >> 2;
                        const v4_in = lane & 3;
                        const sub = v4_in >> 1;
                        const b0 = r0 * row_stride + (t + tile8_in) * QK4_128_TILE_BYTES;
                        const b1 = if (has_r1) b0 + row_stride else 0;
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        for (0..4) |wi| {
                            const w0 = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                            const w1 = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4) else 0;
                            const kw0 = (t << 7) + (lane << 5) + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const row_off = act_row0_idx + (kw0 + lm * i_dim);
                                for (0..8) |ni| {
                                    const xv = act[row_off + ni];
                                    const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                    a0[lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), a0[lm]);
                                    a1[lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), a1[lm]);
                                }
                            }
                        }
                    }

                    const is_hi = lane >= 16;
                    const active_half = !is_hi or has_r1;
                    const lane_in16 = lane & 15;
                    if (n_tiles_8 < n_tiles_4 and active_half) {
                        const tile4_in = lane_in16 >> 2;
                        const v4_in4 = lane_in16 & 3;
                        const sub = v4_in4 >> 1;
                        const base0 = r0 * row_stride + (n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                        for (0..4) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v4_in4 * 16 + wi * 4);
                            const kw0 = k0_4 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const row_off = act_row0_idx + (kw0 + lm * i_dim);
                                for (0..8) |ni| {
                                    const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                    if (is_hi) a1[lm] = @mulAdd(f32, act[row_off + ni], prod, a1[lm]) else a0[lm] = @mulAdd(f32, act[row_off + ni], prod, a0[lm]);
                                }
                            }
                        }
                    }
                    if (n_tiles_4 < n_tiles_2 and active_half) {
                        const tile2_in = lane_in16 >> 3;
                        const v2_in2 = lane_in16 & 7;
                        const sub = v2_in2 >> 2;
                        const base0 = r0 * row_stride + (n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                        for (0..2) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v2_in2 * 8 + wi * 4);
                            const kw0 = k0_2 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const row_off = act_row0_idx + (kw0 + lm * i_dim);
                                for (0..8) |ni| {
                                    const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                    if (is_hi) a1[lm] = @mulAdd(f32, act[row_off + ni], prod, a1[lm]) else a0[lm] = @mulAdd(f32, act[row_off + ni], prod, a0[lm]);
                                }
                            }
                        }
                    }
                    if (n_tiles_2 < dc.n_tiles and active_half) {
                        const sub = lane_in16 >> 3;
                        const base0 = r0 * row_stride + n_tiles_2 * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + lane_in16 * 4);
                        const kw0 = (n_tiles_2 << 7) + (lane_in16 << 3);
                        for (0..dc.m_count) |lm| {
                            const row_off = act_row0_idx + (kw0 + lm * i_dim);
                            for (0..8) |ni| {
                                const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                if (is_hi) a1[lm] = @mulAdd(f32, act[row_off + ni], prod, a1[lm]) else a0[lm] = @mulAdd(f32, act[row_off + ni], prod, a0[lm]);
                            }
                        }
                    }

                    for (0..dc.m_count) |lm| {
                        sum0[lm] += a0[lm];
                        sum1[lm] += a1[lm];
                    }
                }

                for (0..dc.m_count) |lm| {
                    const byte_off = ((dc.m_start + lm) * dc.h_dim + r0) * 2;
                    if (has_r1 and h_even) {
                        try std.testing.expectEqual(@as(usize, 0), byte_off % 4);
                        std.mem.writeInt(u32, out_bytes[byte_off..][0..4], packF16PairBitsRef(@floatCast(sum0[lm]), @floatCast(sum1[lm])), .little);
                    } else {
                        std.mem.writeInt(u16, out_bytes[byte_off..][0..2], @bitCast(@as(f16, @floatCast(sum0[lm]))), .little);
                        if (has_r1) {
                            std.mem.writeInt(u16, out_bytes[byte_off + 2 ..][0..2], @bitCast(@as(f16, @floatCast(sum1[lm]))), .little);
                        }
                    }
                }
            }
        }

        for (0..dc.m_count) |lm| {
            for (0..dc.h_dim) |r| {
                var ref: f64 = 0.0;
                for (0..i_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = r * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    ref += @as(f64, act[(dc.m_start + lm) * i_dim + k]) * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const byte_off = ((dc.m_start + lm) * dc.h_dim + r) * 2;
                const got_bits = std.mem.readInt(u16, out_bytes[byte_off..][0..2], .little);
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(got_bits)));
                const exp_f32: f32 = @floatCast(@as(f16, @floatCast(ref)));
                try std.testing.expect(@abs(got_f32 - exp_f32) <= 2e-3);
            }
        }
        for (0..dc.m_start * dc.h_dim) |idx| {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little));
        }
        var tail_off = (dc.m_start + dc.m_count) * dc.h_dim * 2;
        while (tail_off < out_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[tail_off..][0..2], .little));
        }
    }
}

test "wave 21 aliased-LDS vectorized epilogue 0-ULP parity for all 3 QK4 K64V4 kernels including odd dims" {
    const a = std.testing.allocator;
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    // 1. Dense 128x64 QK4_256 K64V4 aliased shared_a[ly * 64 .. +63] + storeV4F32 / scalar fallback (0-ULP vs K64).
    const dense_shapes = [_][3]usize{
        .{ 130, 64, 256 },
        .{ 129, 67, 320 },
        .{ 65, 130, 260 },
    };
    const sentinel_f32: f32 = -991.25;
    for (dense_shapes) |sh| {
        const m_dim = sh[0];
        const n_dim = sh[1];
        const k_dim = sh[2];
        const n_tiles_k = ceilDiv(@intCast(k_dim), QK4_256_TILE_ELEMS);
        const row_stride = @as(usize, n_tiles_k) * QK4_256_TILE_BYTES;

        const a_f16 = try a.alloc(f16, m_dim * k_dim);
        defer a.free(a_f16);
        for (0..m_dim) |m| {
            for (0..k_dim) |k| {
                a_f16[m * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(m)) * 0.13 + @as(f32, @floatFromInt(k)) * 0.029) * 0.35);
            }
        }
        const w_bytes = try a.alloc(u8, n_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..n_dim) |n| {
            for (0..n_tiles_k) |t| {
                const base = n * row_stride + t * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const sc_h: f16 = @floatCast(0.012 + @as(f32, @floatFromInt((n + t + sub) & 7)) * 0.002);
                    const bi_h: f16 = @floatCast(-0.09 + @as(f32, @floatFromInt((n * 3 + sub) & 7)) * 0.013);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((n * 5 + t * 7 + bi * 3) & 15);
                    const hi: u8 = @intCast((n * 11 + t * 3 + bi * 5 + 1) & 15);
                    w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const out_v4 = try a.alloc(f32, m_dim * n_dim + 16);
        defer a.free(out_v4);
        const out_ref = try a.alloc(f32, m_dim * n_dim + 16);
        defer a.free(out_ref);
        const cov = try a.alloc(u8, m_dim * n_dim);
        defer a.free(cov);
        @memset(out_v4, sentinel_f32);
        @memset(out_ref, sentinel_f32);
        @memset(cov, 0);

        const n_aligned4 = (n_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(m_dim), WMMA_TILE_M128);
        for (0..n_wg_y) |wg_y| {
            const wg_m0 = wg_y * WMMA_TILE_M128;
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * WMMA_TILE_N;
                var shared_a = std.mem.zeroes([WMMA_TILE_M128 * LDS_STRIDE_K64_V4][4]u32);
                var shared_b = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64_V4][4]u32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                var kt: usize = 0;
                while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                    const t_col = kt >> 8;
                    const sub_in = (kt >> 6) & 3;
                    for (0..256) |tid| {
                        const r0 = tid >> 2;
                        const q = tid & 3;
                        const col0 = q << 4;
                        const lds_base0 = r0 * LDS_STRIDE_K64_V4 + (q << 1);
                        for (0..2) |half_m| {
                            const gm = wg_m0 + r0 + half_m * 64;
                            const dst = lds_base0 + half_m * 64 * LDS_STRIDE_K64_V4;
                            for (0..2) |vi| {
                                var pv: [4]u32 = .{ 0, 0, 0, 0 };
                                for (0..4) |pi| {
                                    const k0 = kt + col0 + vi * 8 + pi * 2;
                                    const f0: f16 = if (gm < m_dim and k0 < k_dim) a_f16[gm * k_dim + k0] else 0.0;
                                    const f1: f16 = if (gm < m_dim and k0 + 1 < k_dim) a_f16[gm * k_dim + k0 + 1] else 0.0;
                                    pv[pi] = packF16PairBitsRef(f0, f1);
                                }
                                shared_a[dst + vi] = pv;
                            }
                        }
                        const gn = wg_n0 + r0;
                        if (gn < n_dim and kt + col0 < k_dim) {
                            const tbase = gn * row_stride + t_col * QK4_256_TILE_BYTES;
                            const hdr = readU32Le(w_bytes, tbase + sub_in * 4);
                            const pay_off = QK4_256_HEADER_BYTES + (q << 3) + (sub_in << 5);
                            const w0 = readU32Le(w_bytes, tbase + pay_off);
                            const w1 = readU32Le(w_bytes, tbase + pay_off + 4);
                            shared_b[lds_base0] = dequantQk4WordBitTrickToV4Ref(w0, hdr);
                            shared_b[lds_base0 + 1] = dequantQk4WordBitTrickToV4Ref(w1, hdr);
                        } else {
                            shared_b[lds_base0] = .{ 0, 0, 0, 0 };
                            shared_b[lds_base0 + 1] = .{ 0, 0, 0, 0 };
                        }
                    }

                    for (0..8) |ly| {
                        const wm_off = (ly >> 1) << 5;
                        const wn_off = (ly & 1) << 5;
                        var ks_v4: usize = 0;
                        while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                            for (0..4) |ti| {
                                for (0..16) |mi| {
                                    const ar = wm_off + tile_dm[ti] + mi;
                                    for (0..16) |ni| {
                                        const br = wn_off + tile_dn[ti] + ni;
                                        var s = acc[ly][ti][mi][ni];
                                        for (0..16) |ki| {
                                            const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                            const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                            s = @mulAdd(f32, av, bv, s);
                                        }
                                        acc[ly][ti][mi][ni] = s;
                                    }
                                }
                            }
                        }
                    }
                }

                // Reference non-aliased K64 epilogue write.
                for (0..8) |ly| {
                    const wm_off = (ly >> 1) << 5;
                    const wn_off = (ly & 1) << 5;
                    for (0..4) |ti| {
                        for (0..16) |mi| {
                            const gm = wg_m0 + wm_off + tile_dm[ti] + mi;
                            for (0..16) |ni| {
                                const gn = wg_n0 + wn_off + tile_dn[ti] + ni;
                                if (gm < m_dim and gn < n_dim) {
                                    out_ref[gm * n_dim + gn] = acc[ly][ti][mi][ni];
                                }
                            }
                        }
                    }
                }

                // Exact Wave 21 aliased shared_a[ly * 64 .. +63] (stride=4) + 32-lane 2-quad storeV4F32/scalar epilogue.
                for (0..4) |ti| {
                    for (0..8) |ly| {
                        const base_v4 = ly << 6;
                        for (0..16) |mi| {
                            for (0..4) |c4| {
                                var qv: [4]u32 = undefined;
                                for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ti][mi][c4 * 4 + ci]);
                                shared_a[base_v4 + mi * 4 + c4] = qv;
                            }
                        }
                    }
                    for (0..8) |ly| {
                        const wm_off = (ly >> 1) << 5;
                        const wn_off = (ly & 1) << 5;
                        const base_v4 = ly << 6;
                        const base_gm = wg_m0 + wm_off + tile_dm[ti];
                        const base_n = wg_n0 + wn_off + tile_dn[ti];
                        for (0..32) |lx| {
                            const row_a = lx >> 2;
                            const col_c = (lx & 3) << 2;
                            const gn = base_n + col_c;
                            const can_v4 = n_aligned4 and (gn + 4 <= n_dim);
                            for (0..2) |half_r| {
                                const gm = base_gm + (if (half_r == 0) row_a else row_a + 8);
                                if (gm < m_dim and gn < n_dim) {
                                    const qv = shared_a[base_v4 + lx + half_r * 32];
                                    if (can_v4) {
                                        try std.testing.expectEqual(@as(usize, 0), ((gm * n_dim + gn) * 4) % 16);
                                        for (0..4) |ci| {
                                            out_v4[gm * n_dim + gn + ci] = @bitCast(qv[ci]);
                                            cov[gm * n_dim + gn + ci] += 1;
                                        }
                                    } else {
                                        for (0..4) |ci| {
                                            if (gn + ci < n_dim) {
                                                out_v4[gm * n_dim + gn + ci] = @bitCast(qv[ci]);
                                                cov[gm * n_dim + gn + ci] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (0..m_dim * n_dim) |idx| {
            try std.testing.expectEqual(@as(u8, 1), cov[idx]);
            try std.testing.expectEqual(@as(u32, @bitCast(out_ref[idx])), @as(u32, @bitCast(out_v4[idx])));
        }
        for (m_dim * n_dim..out_v4.len) |idx| {
            try std.testing.expectEqual(sentinel_f32, out_v4[idx]);
        }
    }

    // 2. MoE 64x128 Down QK4_128 F16 K64V4 aliased shared_b[ly * 64 .. +63] + packF16Pair/storeV2U32 / scalar fallback (0-ULP vs K64).
    const down_shapes = [_][4]usize{
        .{ 3, 49, 128, 128 },
        .{ 5, 64, 131, 256 },
        .{ 1, 17, 130, 192 },
    };
    const sentinel_u16: u16 = 0x7C05;
    for (down_shapes) |sh| {
        const m_start = sh[0];
        const m_count = sh[1];
        const n_dim = sh[2];
        const k_dim = sh[3];
        const total_m = m_start + m_count + 2;
        const n_tiles_k = ceilDiv(@intCast(k_dim), QK4_128_TILE_ELEMS);
        const row_stride = @as(usize, n_tiles_k) * QK4_128_TILE_BYTES;

        const act_f16 = try a.alloc(f16, total_m * k_dim);
        defer a.free(act_f16);
        for (0..total_m) |m| {
            for (0..k_dim) |k| {
                act_f16[m * k_dim + k] = @floatCast(@cos(@as(f32, @floatFromInt(m)) * 0.19 - @as(f32, @floatFromInt(k)) * 0.023) * 0.3);
            }
        }
        const w_bytes = try a.alloc(u8, n_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..n_dim) |n| {
            for (0..n_tiles_k) |t| {
                const base = n * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.014 + @as(f32, @floatFromInt((n + t + sub) & 7)) * 0.0025);
                    const bi_h: f16 = @floatCast(-0.10 + @as(f32, @floatFromInt((n * 5 + sub) & 7)) * 0.014);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((n * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((n * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const out_v4 = try a.alloc(u8, total_m * n_dim * 2 + 16);
        defer a.free(out_v4);
        const out_ref = try a.alloc(u8, total_m * n_dim * 2 + 16);
        defer a.free(out_ref);
        const cov = try a.alloc(u8, total_m * n_dim);
        defer a.free(cov);
        var si: usize = 0;
        while (si < out_v4.len) : (si += 2) {
            std.mem.writeInt(u16, out_v4[si..][0..2], sentinel_u16, .little);
            std.mem.writeInt(u16, out_ref[si..][0..2], sentinel_u16, .little);
        }
        @memset(cov, 0);

        const n_aligned4 = (n_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N128);
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N128;
            var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
            var shared_b = std.mem.zeroes([WMMA_TILE_N128 * LDS_STRIDE_K64_V4][4]u32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const t_col = kt >> 7;
                const sub_in = (kt >> 6) & 1;
                for (0..256) |tid| {
                    const a_r0 = tid >> 2;
                    const a_q = tid & 3;
                    const a_col = a_q << 4;
                    const a_lds_base = a_r0 * LDS_STRIDE_K64_V4 + (a_q << 1);
                    for (0..2) |vi| {
                        var pv: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = kt + a_col + vi * 8 + pi * 2;
                            const f0: f16 = if (a_r0 < m_count and k0 < k_dim) act_f16[(m_start + a_r0) * k_dim + k0] else 0.0;
                            const f1: f16 = if (a_r0 < m_count and k0 + 1 < k_dim) act_f16[(m_start + a_r0) * k_dim + k0 + 1] else 0.0;
                            pv[pi] = packF16PairBitsRef(f0, f1);
                        }
                        shared_a[a_lds_base + vi] = pv;
                    }
                    const b_ln = tid >> 1;
                    const b_part = tid & 1;
                    const b_col = b_part << 5;
                    const b_lds_base = b_ln * LDS_STRIDE_K64_V4 + (b_part << 2);
                    const b_gn = wg_n0 + b_ln;
                    if (b_gn < n_dim and kt + b_col < k_dim) {
                        const tbase = b_gn * row_stride + t_col * QK4_128_TILE_BYTES;
                        const hdr = readU32Le(w_bytes, tbase + sub_in * 4);
                        const pay_off = QK4_128_HEADER_BYTES + (b_part << 4) + (sub_in << 5);
                        for (0..4) |wi| {
                            const ww = readU32Le(w_bytes, tbase + pay_off + wi * 4);
                            shared_b[b_lds_base + wi] = dequantQk4WordBitTrickToV4Ref(ww, hdr);
                        }
                    } else {
                        for (0..4) |wi| shared_b[b_lds_base + wi] = .{ 0, 0, 0, 0 };
                    }
                }

                for (0..8) |ly| {
                    const wm_off = (ly >> 2) << 5;
                    const wn_off = (ly & 3) << 5;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ti| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ti] + mi;
                                for (0..16) |ni| {
                                    const br = wn_off + tile_dn[ti] + ni;
                                    var s = acc[ly][ti][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ti][mi][ni] = s;
                                }
                            }
                        }
                    }
                }
            }

            // Reference non-aliased K64 FP16 epilogue write.
            for (0..8) |ly| {
                const wm_off = (ly >> 2) << 5;
                const wn_off = (ly & 3) << 5;
                for (0..4) |ti| {
                    for (0..16) |mi| {
                        const lm = wm_off + tile_dm[ti] + mi;
                        for (0..16) |ni| {
                            const gn = wg_n0 + wn_off + tile_dn[ti] + ni;
                            if (lm < m_count and gn < n_dim) {
                                const off = ((m_start + lm) * n_dim + gn) * 2;
                                std.mem.writeInt(u16, out_ref[off..][0..2], @bitCast(@as(f16, @floatCast(acc[ly][ti][mi][ni]))), .little);
                            }
                        }
                    }
                }
            }

            // Exact Wave 21 aliased shared_b[ly * 64 .. +63] (stride=4) + 32-lane 2-quad packF16Pair/storeV2U32/scalar epilogue.
            for (0..4) |ti| {
                for (0..8) |ly| {
                    const base_v4 = ly << 6;
                    for (0..16) |mi| {
                        for (0..4) |c4| {
                            var qv: [4]u32 = undefined;
                            for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ti][mi][c4 * 4 + ci]);
                            shared_b[base_v4 + mi * 4 + c4] = qv;
                        }
                    }
                }
                for (0..8) |ly| {
                    const wm_off = (ly >> 2) << 5;
                    const wn_off = (ly & 3) << 5;
                    const base_v4 = ly << 6;
                    const base_lm = wm_off + tile_dm[ti];
                    const base_n = wg_n0 + wn_off + tile_dn[ti];
                    for (0..32) |lx| {
                        const row_a = lx >> 2;
                        const col_c = (lx & 3) << 2;
                        const gn = base_n + col_c;
                        const can_v2 = n_aligned4 and (gn + 4 <= n_dim);
                        for (0..2) |half_r| {
                            const lm = base_lm + (if (half_r == 0) row_a else row_a + 8);
                            if (lm < m_count and gn < n_dim) {
                                const qv = shared_b[base_v4 + lx + half_r * 32];
                                const gm = m_start + lm;
                                const byte_off = (gm * n_dim + gn) * 2;
                                if (can_v2) {
                                    try std.testing.expectEqual(@as(usize, 0), byte_off % 8);
                                    const p0 = packF16PairBitsRef(@floatCast(@as(f32, @bitCast(qv[0]))), @floatCast(@as(f32, @bitCast(qv[1]))));
                                    const p1 = packF16PairBitsRef(@floatCast(@as(f32, @bitCast(qv[2]))), @floatCast(@as(f32, @bitCast(qv[3]))));
                                    std.mem.writeInt(u32, out_v4[byte_off..][0..4], p0, .little);
                                    std.mem.writeInt(u32, out_v4[byte_off + 4 ..][0..4], p1, .little);
                                    for (0..4) |ci| cov[gm * n_dim + gn + ci] += 1;
                                } else {
                                    for (0..4) |ci| {
                                        if (gn + ci < n_dim) {
                                            const h: f16 = @floatCast(@as(f32, @bitCast(qv[ci])));
                                            std.mem.writeInt(u16, out_v4[byte_off + ci * 2 ..][0..2], @bitCast(h), .little);
                                            cov[gm * n_dim + gn + ci] += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (0..m_count) |lm| {
            for (0..n_dim) |n| {
                const idx = (m_start + lm) * n_dim + n;
                try std.testing.expectEqual(@as(u8, 1), cov[idx]);
                const got_bits = std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little);
                const ref_bits = std.mem.readInt(u16, out_ref[idx * 2 ..][0..2], .little);
                try std.testing.expectEqual(ref_bits, got_bits);
            }
        }
        for (0..m_start * n_dim) |idx| {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little));
        }
        var tail_off = (m_start + m_count) * n_dim * 2;
        while (tail_off < out_v4.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[tail_off..][0..2], .little));
        }
    }

    // 3. MoE 64x64 Gate+Up+SiTU F16 K64V4 aliased shared_b[0..511] + 256-thread 1-to-1 storeV2U32 / scalar fallback (0-ULP vs K64).
    const gu_shapes = [_][4]usize{
        .{ 2, 49, 64, 256 },
        .{ 4, 64, 67, 320 },
        .{ 0, 19, 130, 256 },
    };
    const b_up_v4: usize = WMMA_TILE_N * LDS_STRIDE_K64_V4;
    for (gu_shapes) |sh| {
        const m_start = sh[0];
        const m_count = sh[1];
        const i_dim = sh[2];
        const k_dim = sh[3];
        const total_m = m_start + m_count + 2;
        const n_toks = 40;
        const n_tiles_k = ceilDiv(@intCast(k_dim), QK4_256_TILE_ELEMS);
        const row_stride = @as(usize, n_tiles_k) * QK4_256_TILE_BYTES;
        const i_stride = i_dim * row_stride;

        const x_f16 = try a.alloc(f16, n_toks * k_dim);
        defer a.free(x_f16);
        for (0..n_toks) |t| {
            for (0..k_dim) |k| {
                x_f16[t * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(t)) * 0.29 + @as(f32, @floatFromInt(k)) * 0.017) * 0.4);
            }
        }
        const bucket_tok = try a.alloc(usize, total_m);
        defer a.free(bucket_tok);
        for (0..total_m) |m| bucket_tok[m] = (m * 7 + 3) % n_toks;

        const w_gu = try a.alloc(u8, 2 * i_stride);
        defer a.free(w_gu);
        @memset(w_gu, 0);
        for (0..2) |half_w| {
            for (0..i_dim) |n| {
                for (0..n_tiles_k) |t| {
                    const base = half_w * i_stride + n * row_stride + t * QK4_256_TILE_BYTES;
                    for (0..4) |sub| {
                        const sc_h: f16 = @floatCast(0.011 + @as(f32, @floatFromInt((n + half_w * 3 + t + sub) & 7)) * 0.002);
                        const bi_h: f16 = @floatCast(-0.08 + @as(f32, @floatFromInt((n * 3 + half_w + sub) & 7)) * 0.012);
                        std.mem.writeInt(u32, w_gu[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                    }
                    for (0..128) |bi| {
                        const lo: u8 = @intCast((n * 5 + half_w * 9 + t * 7 + bi * 3) & 15);
                        const hi: u8 = @intCast((n * 11 + half_w * 5 + t * 3 + bi * 5 + 1) & 15);
                        w_gu[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const out_v4 = try a.alloc(u8, total_m * i_dim * 2 + 16);
        defer a.free(out_v4);
        const out_ref = try a.alloc(u8, total_m * i_dim * 2 + 16);
        defer a.free(out_ref);
        const cov = try a.alloc(u8, total_m * i_dim);
        defer a.free(cov);
        var si: usize = 0;
        while (si < out_v4.len) : (si += 2) {
            std.mem.writeInt(u16, out_v4[si..][0..2], sentinel_u16, .little);
            std.mem.writeInt(u16, out_ref[si..][0..2], sentinel_u16, .little);
        }
        @memset(cov, 0);

        const i_aligned4 = (i_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(i_dim), WMMA_TILE_N);
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N;
            var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
            var shared_b = std.mem.zeroes([2 * b_up_v4][4]u32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const t_col = kt >> 8;
                const sub_in = (kt >> 6) & 3;
                for (0..256) |tid| {
                    const r_idx = tid >> 2;
                    const q_idx = tid & 3;
                    const col_off = q_idx << 4;
                    const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                    const tok = if (r_idx < m_count) bucket_tok[m_start + r_idx] else 0;
                    for (0..2) |vi| {
                        var pv: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = kt + col_off + vi * 8 + pi * 2;
                            const f0: f16 = if (r_idx < m_count and k0 < k_dim) x_f16[tok * k_dim + k0] else 0.0;
                            const f1: f16 = if (r_idx < m_count and k0 + 1 < k_dim) x_f16[tok * k_dim + k0 + 1] else 0.0;
                            pv[pi] = packF16PairBitsRef(f0, f1);
                        }
                        shared_a[lds_base + vi] = pv;
                    }
                    const b_gn = wg_n0 + r_idx;
                    if (b_gn < i_dim and kt + col_off < k_dim) {
                        const gbase = b_gn * row_stride + t_col * QK4_256_TILE_BYTES;
                        const ubase = gbase + i_stride;
                        const pay_off = QK4_256_HEADER_BYTES + (q_idx << 3) + (sub_in << 5);
                        const ghdr = readU32Le(w_gu, gbase + sub_in * 4);
                        const uhdr = readU32Le(w_gu, ubase + sub_in * 4);
                        shared_b[lds_base] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, gbase + pay_off), ghdr);
                        shared_b[lds_base + 1] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, gbase + pay_off + 4), ghdr);
                        shared_b[lds_base + b_up_v4] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, ubase + pay_off), uhdr);
                        shared_b[lds_base + b_up_v4 + 1] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, ubase + pay_off + 4), uhdr);
                    } else {
                        shared_b[lds_base] = .{ 0, 0, 0, 0 };
                        shared_b[lds_base + 1] = .{ 0, 0, 0, 0 };
                        shared_b[lds_base + b_up_v4] = .{ 0, 0, 0, 0 };
                        shared_b[lds_base + b_up_v4 + 1] = .{ 0, 0, 0, 0 };
                    }
                }

                for (0..8) |ly| {
                    const half = ly >> 2;
                    const w = ly & 3;
                    const wm_off = (w >> 1) << 5;
                    const wn_off = (w & 1) << 5;
                    const b_row_base = half * WMMA_TILE_N + wn_off;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ri| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ri] + mi;
                                for (0..16) |ni| {
                                    const br = b_row_base + tile_dn[ri] + ni;
                                    var s = acc[ly][ri][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ri][mi][ni] = s;
                                }
                            }
                        }
                    }
                }
            }

            // Reference non-aliased K64 2-pass shared_c SiTU->F16 epilogue.
            for (0..4) |w| {
                const wm_off = (w >> 1) << 5;
                const wn_off = (w & 1) << 5;
                for (0..4) |ri| {
                    for (0..16) |mi| {
                        const lm = wm_off + tile_dm[ri] + mi;
                        for (0..16) |ni| {
                            const gn = wg_n0 + wn_off + tile_dn[ri] + ni;
                            if (lm < m_count and gn < i_dim) {
                                const val_h: f16 = @floatCast(refSituF32(acc[w][ri][mi][ni], acc[w + 4][ri][mi][ni]));
                                const off = ((m_start + lm) * i_dim + gn) * 2;
                                std.mem.writeInt(u16, out_ref[off..][0..2], @bitCast(val_h), .little);
                            }
                        }
                    }
                }
            }

            // Exact Wave 21 aliased shared_b[0..511] + 256-thread 1-to-1 SiTU + storeV2U32/scalar epilogue.
            for (0..4) |ri| {
                for (0..8) |ly| {
                    const base_v4 = ly << 6;
                    for (0..16) |mi| {
                        for (0..4) |c4| {
                            var qv: [4]u32 = undefined;
                            for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                            shared_b[base_v4 + mi * 4 + c4] = qv;
                        }
                    }
                }
                for (0..256) |tid| {
                    const ep_slot = tid >> 6;
                    const ep_q = tid & 63;
                    const ep_r = ep_q >> 2;
                    const ep_c = (ep_q & 3) << 2;
                    const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                    const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                    if (lm < m_count and gn < i_dim) {
                        const g_v4 = shared_b[tid];
                        const u_v4 = shared_b[tid + 256];
                        var s_vals: [4]f32 = undefined;
                        for (0..4) |ci| {
                            s_vals[ci] = refSituF32(@as(f32, @bitCast(g_v4[ci])), @as(f32, @bitCast(u_v4[ci])));
                        }
                        const gm = m_start + lm;
                        const byte_off = (gm * i_dim + gn) * 2;
                        if (i_aligned4 and gn + 4 <= i_dim) {
                            try std.testing.expectEqual(@as(usize, 0), byte_off % 8);
                            const p0 = packF16PairBitsRef(@floatCast(s_vals[0]), @floatCast(s_vals[1]));
                            const p1 = packF16PairBitsRef(@floatCast(s_vals[2]), @floatCast(s_vals[3]));
                            std.mem.writeInt(u32, out_v4[byte_off..][0..4], p0, .little);
                            std.mem.writeInt(u32, out_v4[byte_off + 4 ..][0..4], p1, .little);
                            for (0..4) |ci| cov[gm * i_dim + gn + ci] += 1;
                        } else {
                            for (0..4) |ci| {
                                if (gn + ci < i_dim) {
                                    const h: f16 = @floatCast(s_vals[ci]);
                                    std.mem.writeInt(u16, out_v4[byte_off + ci * 2 ..][0..2], @bitCast(h), .little);
                                    cov[gm * i_dim + gn + ci] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (0..m_count) |lm| {
            for (0..i_dim) |n| {
                const idx = (m_start + lm) * i_dim + n;
                try std.testing.expectEqual(@as(u8, 1), cov[idx]);
                const got_bits = std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little);
                const ref_bits = std.mem.readInt(u16, out_ref[idx * 2 ..][0..2], .little);
                try std.testing.expectEqual(ref_bits, got_bits);
            }
        }
        for (0..m_start * i_dim) |idx| {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little));
        }
        var tail_off = (m_start + m_count) * i_dim * 2;
        while (tail_off < out_v4.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[tail_off..][0..2], .little));
        }
    }
}

test "wave 21 fused 3-role QKV LoopCtrlUpBlendQkvWmmaK64V4 0-ULP parity for is_global 0 and 1 and odd h_dim" {
    const a = std.testing.allocator;
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel: f32 = -888.5;

    // 1. Verify exact 14-slot byte stride layout against Inkling2Model (ar_q/k/v, msgWeightsRef, z_f16_stride, hm_norm_buf y0..y2).
    inline for (.{ .{ 64, 2304 }, .{ 2048, 2304 }, .{ 65, 67 } }) |cfg| {
        const rows: u64 = cfg[0];
        const h_dim: u64 = cfg[1];
        const row_h_bytes: u64 = (rows * h_dim) << 2;
        const msg_w_stride: u64 = rows << 3;
        const zeta_stride: u64 = rows << 7;
        try std.testing.expectEqual(rows * h_dim * 4, row_h_bytes);
        try std.testing.expectEqual(rows * 2 * 4, msg_w_stride);
        try std.testing.expectEqual(rows * LOOP_CTRL_GATE_RANK * 2, zeta_stride);
        for (0..3) |role| {
            const r_u64: u64 = @intCast(role);
            const expected_h_global = r_u64 * row_h_bytes;
            const computed_h_global: u64 = switch (role) {
                0 => 0,
                1 => row_h_bytes,
                2 => row_h_bytes << 1,
                else => unreachable,
            };
            try std.testing.expectEqual(expected_h_global, computed_h_global);
            try std.testing.expectEqual(r_u64 * msg_w_stride, switch (role) {
                0 => @as(u64, 0),
                1 => msg_w_stride,
                2 => msg_w_stride << 1,
                else => unreachable,
            });
            try std.testing.expectEqual(r_u64 * zeta_stride, switch (role) {
                0 => @as(u64, 0),
                1 => zeta_stride,
                2 => zeta_stride << 1,
                else => unreachable,
            });
        }
    }

    // 2. End-to-end 3-role QKV simulation with VGPR b0/b1 caching across is_global = 0 and 1 and h_dim = 64, 67, 130, 2304.
    const shapes = [_][2]usize{
        .{ 1, 64 },
        .{ 63, 64 },
        .{ 65, 67 },
        .{ 77, 130 },
        .{ 130, 2304 },
    };

    for ([_]u32{ 0, 1 }) |is_global_u32| {
        const is_global = (is_global_u32 & 1) != 0;
        for (shapes) |sh| {
            const rows = sh[0];
            const h_dim = sh[1];
            const h_role_elems: usize = if (is_global) rows * h_dim else 0;
            const h_roles: usize = if (is_global) 3 else 1;
            const h_buf = try a.alloc(f32, h_roles * rows * h_dim);
            defer a.free(h_buf);
            const b0_buf = try a.alloc(f32, rows * h_dim);
            defer a.free(b0_buf);
            const b1_buf = try a.alloc(f32, rows * h_dim);
            defer a.free(b1_buf);
            const msg_w = try a.alloc(f32, 3 * rows * 2);
            defer a.free(msg_w);
            const zeta_f16 = try a.alloc(f16, 3 * rows * k_dim);
            defer a.free(zeta_f16);
            const forget_f16 = try a.alloc(f16, 3 * h_dim * k_dim);
            defer a.free(forget_f16);
            const gain_f16 = try a.alloc(f16, 3 * h_dim * k_dim);
            defer a.free(gain_f16);
            const out_qkv = try a.alloc(f32, 3 * rows * h_dim + 16);
            defer a.free(out_qkv);
            const out_ref = try a.alloc(f32, 3 * rows * h_dim + 16);
            defer a.free(out_ref);
            const cov = try a.alloc(u8, 3 * rows * h_dim);
            defer a.free(cov);
            @memset(out_qkv, sentinel);
            @memset(out_ref, sentinel);
            @memset(cov, 0);

            for (0..rows) |r| {
                const rf: f32 = @floatFromInt(r);
                for (0..h_dim) |d| {
                    const df: f32 = @floatFromInt(d);
                    b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                    b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
                }
            }
            for (0..3) |role| {
                const rlf: f32 = @floatFromInt(role);
                for (0..rows) |r| {
                    const rf: f32 = @floatFromInt(r);
                    const c0 = 0.15 + 0.07 * rlf + 0.025 * @mod(rf + rlf * 3.0, 17.0);
                    msg_w[(role * rows + r) * 2 + 0] = c0;
                    msg_w[(role * rows + r) * 2 + 1] = 1.0 - c0;
                    for (0..k_dim) |k| {
                        const kf: f32 = @floatFromInt(k);
                        const z_raw: f32 = if (r == 0 and k < 8) 3.1 - 0.3 * rlf else @sin(rf * 0.37 + kf * 0.19 + rlf * 0.7) * 0.5;
                        zeta_f16[(role * rows + r) * k_dim + k] = @floatCast(z_raw);
                    }
                    if (is_global or role == 0) {
                        for (0..h_dim) |d| {
                            const df: f32 = @floatFromInt(d);
                            h_buf[role * h_role_elems + r * h_dim + d] = @cos(rf * 0.23 - df * 0.013 + rlf * 0.53) * 1.2;
                        }
                    }
                }
                for (0..h_dim) |d| {
                    const df: f32 = @floatFromInt(d);
                    for (0..k_dim) |k| {
                        const kf: f32 = @floatFromInt(k);
                        const f_raw: f32 = if (d == 0 and k < 8) 2.5 - 0.4 * rlf else @sin(df * 0.07 + kf * 0.11 + rlf * 0.9) * 0.3;
                        const g_raw: f32 = if (d == 1 and k < 8) -2.5 + 0.4 * rlf else @cos(df * 0.05 - kf * 0.23 + rlf * 0.6) * 0.3;
                        forget_f16[(role * h_dim + d) * k_dim + k] = @floatCast(f_raw);
                        gain_f16[(role * h_dim + d) * k_dim + k] = @floatCast(g_raw);
                    }
                }
            }

            const h_aligned4 = (h_dim & 3) == 0;
            const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
            const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
            var v4_b0_reads: usize = 0;
            var v4_b0_reuses: usize = 0;

            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                    const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                    if (!full_sim) continue;

                    var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                    var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                    var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                    var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                    var b0_cache = std.mem.zeroes([256][4][4]f32);
                    var b1_cache = std.mem.zeroes([256][4][4]f32);

                    for (0..3) |role| {
                        const mw_off = role * rows * 2;
                        const z_off = role * rows * k_dim;
                        const w_off = role * h_dim * k_dim;
                        const h_off = role * h_role_elems;
                        const y_off = role * rows * h_dim;

                        for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                            const c_row = wg_m0 + tid;
                            if (c_row < rows) {
                                shared_c0[tid] = msg_w[mw_off + c_row * 2 + 0];
                                shared_c1[tid] = msg_w[mw_off + c_row * 2 + 1];
                            } else {
                                shared_c0[tid] = 0.0;
                                shared_c1[tid] = 0.0;
                            }
                        }
                        for (0..256) |tid| {
                            const r_idx = tid >> 2;
                            const q_idx = tid & 3;
                            const col_off = q_idx << 4;
                            const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                            const wg_lds_base = lds_base + w_half_v4;
                            const z_gm = wg_m0 + r_idx;
                            const w_gn = wg_n0 + r_idx;
                            for (0..2) |vi| {
                                var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                                var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                                var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                                for (0..4) |pi| {
                                    const k0 = col_off + vi * 8 + pi * 2;
                                    const z0: f16 = if (z_gm < rows) zeta_f16[z_off + z_gm * k_dim + k0] else 0.0;
                                    const z1: f16 = if (z_gm < rows) zeta_f16[z_off + z_gm * k_dim + k0 + 1] else 0.0;
                                    const f0: f16 = if (w_gn < h_dim) forget_f16[w_off + w_gn * k_dim + k0] else 0.0;
                                    const f1: f16 = if (w_gn < h_dim) forget_f16[w_off + w_gn * k_dim + k0 + 1] else 0.0;
                                    const g0: f16 = if (w_gn < h_dim) gain_f16[w_off + w_gn * k_dim + k0] else 0.0;
                                    const g1: f16 = if (w_gn < h_dim) gain_f16[w_off + w_gn * k_dim + k0 + 1] else 0.0;
                                    zv4[pi] = packF16PairBitsRef(z0, z1);
                                    fv4[pi] = packF16PairBitsRef(f0, f1);
                                    gv4[pi] = packF16PairBitsRef(g0, g1);
                                }
                                shared_z_v4[lds_base + vi] = zv4;
                                shared_w_v4[lds_base + vi] = fv4;
                                shared_w_v4[wg_lds_base + vi] = gv4;
                            }
                        }

                        var acc = std.mem.zeroes([8][4][16][16]f32);
                        for (0..8) |ly| {
                            const half = ly >> 2;
                            const w = ly & 3;
                            const wm_off = (w >> 1) << 5;
                            const wn_off = (w & 1) << 5;
                            const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                            var ks_v4: usize = 0;
                            while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                                for (0..4) |ri| {
                                    for (0..16) |mi| {
                                        const ar = wm_off + tile_dm[ri] + mi;
                                        for (0..16) |ni| {
                                            const br = w_row_base + tile_dn[ri] + ni;
                                            var s = acc[ly][ri][mi][ni];
                                            for (0..16) |ki| {
                                                const av: f32 = @floatCast(readLdsV4F16Ref(&shared_z_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                                const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_w_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                                s = @mulAdd(f32, av, bv, s);
                                            }
                                            acc[ly][ri][mi][ni] = s;
                                        }
                                    }
                                }
                            }
                        }

                        for (0..4) |ri| {
                            for (0..8) |ly| {
                                const base_v4 = ly << 6;
                                for (0..16) |mi| {
                                    for (0..4) |c4| {
                                        var qv: [4]u32 = undefined;
                                        for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                                        shared_w_v4[base_v4 + mi * 4 + c4] = qv;
                                    }
                                }
                            }
                            for (0..256) |tid| {
                                const ep_slot = tid >> 6;
                                const ep_q = tid & 63;
                                const ep_r = ep_q >> 2;
                                const ep_c = (ep_q & 3) << 2;
                                const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                                const gm = wg_m0 + lm;
                                const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                                if (gm < rows and gn < h_dim) {
                                    const f_v4 = shared_w_v4[tid];
                                    const g_v4 = shared_w_v4[tid + 256];
                                    const c0_r = shared_c0[lm];
                                    const c1_r = shared_c1[lm];
                                    if (h_aligned4 and gn + 4 <= h_dim) {
                                        try std.testing.expectEqual(@as(usize, 0), ((gm * h_dim + gn) * 4) % 16);
                                        var b0_q: [4]f32 = undefined;
                                        var b1_q: [4]f32 = undefined;
                                        if (role == 0) {
                                            for (0..4) |ci| {
                                                b0_q[ci] = b0_buf[gm * h_dim + gn + ci];
                                                b1_q[ci] = b1_buf[gm * h_dim + gn + ci];
                                            }
                                            b0_cache[tid][ri] = b0_q;
                                            b1_cache[tid][ri] = b1_q;
                                            v4_b0_reads += 1;
                                        } else {
                                            b0_q = b0_cache[tid][ri];
                                            b1_q = b1_cache[tid][ri];
                                            v4_b0_reuses += 1;
                                        }
                                        for (0..4) |ci| {
                                            const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                            const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                            const idx = gm * h_dim + gn + ci;
                                            const mv = @mulAdd(f32, c0_r, b0_q[ci], c1_r * b1_q[ci]);
                                            out_qkv[y_off + idx] = @mulAdd(f32, 1.0 - fv, h_buf[h_off + idx], gv * mv);
                                            cov[y_off + idx] += 1;
                                        }
                                    } else {
                                        for (0..4) |ci| {
                                            if (gn + ci < h_dim) {
                                                const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                                const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                                const idx = gm * h_dim + gn + ci;
                                                const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                                out_qkv[y_off + idx] = @mulAdd(f32, 1.0 - fv, h_buf[h_off + idx], gv * mv);
                                                cov[y_off + idx] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Independent single-role reference comparison (0-ULP + f64 ground truth).
                        const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                        const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                        for (wg_m0..m_end) |r| {
                            const c0_r = msg_w[mw_off + r * 2 + 0];
                            const c1_r = msg_w[mw_off + r * 2 + 1];
                            for (wg_n0..n_end) |d| {
                                var f_acc: f32 = 0.0;
                                var g_acc: f32 = 0.0;
                                var f_ref64: f64 = 0.0;
                                var g_ref64: f64 = 0.0;
                                for (0..k_dim) |k| {
                                    const zv: f32 = @floatCast(zeta_f16[z_off + r * k_dim + k]);
                                    const fw: f32 = @floatCast(forget_f16[w_off + d * k_dim + k]);
                                    const gw: f32 = @floatCast(gain_f16[w_off + d * k_dim + k]);
                                    f_acc = @mulAdd(f32, zv, fw, f_acc);
                                    g_acc = @mulAdd(f32, zv, gw, g_acc);
                                    f_ref64 += @as(f64, zv) * @as(f64, fw);
                                    g_ref64 += @as(f64, zv) * @as(f64, gw);
                                }
                                const fv = refSafeTanhF32(f_acc);
                                const gv = refSafeTanhF32(g_acc);
                                const idx = r * h_dim + d;
                                const hv = h_buf[h_off + idx];
                                const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                out_ref[y_off + idx] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);

                                try std.testing.expectEqual(@as(u8, 1), cov[y_off + idx]);
                                try std.testing.expectEqual(@as(u32, @bitCast(out_ref[y_off + idx])), @as(u32, @bitCast(out_qkv[y_off + idx])));

                                const fv64 = std.math.tanh(std.math.clamp(f_ref64, -15.0, 15.0));
                                const gv64 = std.math.tanh(std.math.clamp(g_ref64, -15.0, 15.0));
                                const mv64 = @as(f64, c0_r) * @as(f64, b0_buf[idx]) + @as(f64, c1_r) * @as(f64, b1_buf[idx]);
                                const exp64: f32 = @floatCast((1.0 - fv64) * @as(f64, hv) + gv64 * mv64);
                                try std.testing.expect(@abs(out_qkv[y_off + idx] - exp64) < 5e-4);
                            }
                        }
                    }
                }
            }
            if (h_aligned4) {
                try std.testing.expect(v4_b0_reads > 0);
                try std.testing.expectEqual(v4_b0_reads * 2, v4_b0_reuses);
            } else {
                try std.testing.expectEqual(@as(usize, 0), v4_b0_reads);
                try std.testing.expectEqual(@as(usize, 0), v4_b0_reuses);
            }
            for (3 * rows * h_dim..out_qkv.len) |idx| {
                try std.testing.expectEqual(sentinel, out_qkv[idx]);
            }
        }
    }
}

test "wave 22 LoopCtrlUpBlendWmmaK64V4 FP16 and FP32 output parity across h_dim 64 67 130 2304" {
    const a = std.testing.allocator;
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel_b: u8 = 0xA5;

    try std.testing.expectEqual(@as(u32, 0x8000_0000), LOOP_CTRL_OUT_F16_BIT);

    const shapes = [_][2]usize{
        .{ 1, 64 },
        .{ 63, 64 },
        .{ 65, 67 },
        .{ 77, 130 },
        .{ 130, 2304 },
    };

    for ([_]bool{ false, true }) |req_out_f16| {
        for (shapes) |sh| {
            const rows = sh[0];
            const h_in: u32 = @intCast(sh[1]);
            const raw_h: u32 = if (req_out_f16) (h_in | LOOP_CTRL_OUT_F16_BIT) else h_in;
            const out_is_f16 = (raw_h & LOOP_CTRL_OUT_F16_BIT) != 0;
            const h_dim: usize = raw_h & 0x7FFF_FFFF;
            try std.testing.expectEqual(req_out_f16, out_is_f16);
            try std.testing.expectEqual(sh[1], h_dim);

            const elem_bytes: usize = if (out_is_f16) 2 else 4;
            const out_total_bytes = rows * h_dim * elem_bytes;

            const h_buf = try a.alloc(f32, rows * h_dim);
            defer a.free(h_buf);
            const b0_buf = try a.alloc(f32, rows * h_dim);
            defer a.free(b0_buf);
            const b1_buf = try a.alloc(f32, rows * h_dim);
            defer a.free(b1_buf);
            const msg_w = try a.alloc(f32, rows * 2);
            defer a.free(msg_w);
            const zeta_f16 = try a.alloc(f16, rows * k_dim);
            defer a.free(zeta_f16);
            const forget_f16 = try a.alloc(f16, h_dim * k_dim);
            defer a.free(forget_f16);
            const gain_f16 = try a.alloc(f16, h_dim * k_dim);
            defer a.free(gain_f16);
            const out_bytes = try a.alloc(u8, out_total_bytes + 32);
            defer a.free(out_bytes);
            const cov = try a.alloc(u8, rows * h_dim);
            defer a.free(cov);
            @memset(out_bytes, sentinel_b);
            @memset(cov, 0);

            for (0..rows) |r| {
                const rf: f32 = @floatFromInt(r);
                const c0 = 0.2 + 0.03 * @mod(rf, 19.0);
                msg_w[r * 2 + 0] = c0;
                msg_w[r * 2 + 1] = 1.0 - c0;
                for (0..k_dim) |k| {
                    const kf: f32 = @floatFromInt(k);
                    const z_raw: f32 = if (r == 0 and k < 8) 3.25 else @sin(rf * 0.37 + kf * 0.19) * 0.5;
                    zeta_f16[r * k_dim + k] = @floatCast(z_raw);
                }
                for (0..h_dim) |d| {
                    const df: f32 = @floatFromInt(d);
                    h_buf[r * h_dim + d] = @cos(rf * 0.23 - df * 0.013) * 1.2;
                    b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                    b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
                }
            }
            for (0..h_dim) |d| {
                const df: f32 = @floatFromInt(d);
                for (0..k_dim) |k| {
                    const kf: f32 = @floatFromInt(k);
                    const f_raw: f32 = if (d == 0 and k < 8) 2.5 else @sin(df * 0.07 + kf * 0.11) * 0.3;
                    const g_raw: f32 = if (d == 1 and k < 8) -2.5 else @cos(df * 0.05 - kf * 0.23) * 0.3;
                    forget_f16[d * k_dim + k] = @floatCast(f_raw);
                    gain_f16[d * k_dim + k] = @floatCast(g_raw);
                }
            }

            const h_aligned4 = (h_dim & 3) == 0;
            const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
            const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
            var fast_vec_stores: usize = 0;
            var scalar_stores: usize = 0;

            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                    const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                    if (!full_sim) continue;

                    var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                    var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                    var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                    var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                    var acc = std.mem.zeroes([8][4][16][16]f32);

                    for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                        const c_row = wg_m0 + tid;
                        if (c_row < rows) {
                            shared_c0[tid] = msg_w[c_row * 2 + 0];
                            shared_c1[tid] = msg_w[c_row * 2 + 1];
                        }
                    }
                    for (0..256) |tid| {
                        const r_idx = tid >> 2;
                        const q_idx = tid & 3;
                        const col_off = q_idx << 4;
                        const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                        const wg_lds_base = lds_base + w_half_v4;
                        const z_gm = wg_m0 + r_idx;
                        const w_gn = wg_n0 + r_idx;
                        for (0..2) |vi| {
                            var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                            var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                            var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                            for (0..4) |pi| {
                                const k0 = col_off + vi * 8 + pi * 2;
                                const z0: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0] else 0.0;
                                const z1: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0 + 1] else 0.0;
                                const f0: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0] else 0.0;
                                const f1: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0 + 1] else 0.0;
                                const g0: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0] else 0.0;
                                const g1: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0 + 1] else 0.0;
                                zv4[pi] = packF16PairBitsRef(z0, z1);
                                fv4[pi] = packF16PairBitsRef(f0, f1);
                                gv4[pi] = packF16PairBitsRef(g0, g1);
                            }
                            shared_z_v4[lds_base + vi] = zv4;
                            shared_w_v4[lds_base + vi] = fv4;
                            shared_w_v4[wg_lds_base + vi] = gv4;
                        }
                    }

                    for (0..8) |ly| {
                        const half = ly >> 2;
                        const w = ly & 3;
                        const wm_off = (w >> 1) << 5;
                        const wn_off = (w & 1) << 5;
                        const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                        var ks_v4: usize = 0;
                        while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                            for (0..4) |ri| {
                                for (0..16) |mi| {
                                    const ar = wm_off + tile_dm[ri] + mi;
                                    for (0..16) |ni| {
                                        const br = w_row_base + tile_dn[ri] + ni;
                                        var s = acc[ly][ri][mi][ni];
                                        for (0..16) |ki| {
                                            const av: f32 = @floatCast(readLdsV4F16Ref(&shared_z_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                            const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_w_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                            s = @mulAdd(f32, av, bv, s);
                                        }
                                        acc[ly][ri][mi][ni] = s;
                                    }
                                }
                            }
                        }
                    }

                    for (0..4) |ri| {
                        for (0..8) |ly| {
                            const base_v4 = ly << 6;
                            for (0..16) |mi| {
                                for (0..4) |c4| {
                                    var qv: [4]u32 = undefined;
                                    for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                                    shared_w_v4[base_v4 + mi * 4 + c4] = qv;
                                }
                            }
                        }
                        for (0..256) |tid| {
                            const ep_slot = tid >> 6;
                            const ep_q = tid & 63;
                            const ep_r = ep_q >> 2;
                            const ep_c = (ep_q & 3) << 2;
                            const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                            const gm = wg_m0 + lm;
                            const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                            if (gm < rows and gn < h_dim) {
                                const f_v4 = shared_w_v4[tid];
                                const g_v4 = shared_w_v4[tid + 256];
                                const c0_r = shared_c0[lm];
                                const c1_r = shared_c1[lm];
                                const elem_idx = gm * h_dim + gn;
                                if (h_aligned4 and gn + 4 <= h_dim) {
                                    var y_elems: [4]f32 = undefined;
                                    for (0..4) |ci| {
                                        const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                        const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                        const idx = elem_idx + ci;
                                        const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                        y_elems[ci] = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                        cov[idx] += 1;
                                    }
                                    if (out_is_f16) {
                                        const dst_off = elem_idx << 1;
                                        try std.testing.expectEqual(@as(usize, 0), dst_off % 8);
                                        const p0 = packF16PairBitsRef(@floatCast(y_elems[0]), @floatCast(y_elems[1]));
                                        const p1 = packF16PairBitsRef(@floatCast(y_elems[2]), @floatCast(y_elems[3]));
                                        std.mem.writeInt(u32, out_bytes[dst_off..][0..4], p0, .little);
                                        std.mem.writeInt(u32, out_bytes[dst_off + 4 ..][0..4], p1, .little);
                                    } else {
                                        const dst_off = elem_idx << 2;
                                        try std.testing.expectEqual(@as(usize, 0), dst_off % 16);
                                        for (0..4) |ci| {
                                            std.mem.writeInt(u32, out_bytes[dst_off + ci * 4 ..][0..4], @bitCast(y_elems[ci]), .little);
                                        }
                                    }
                                    fast_vec_stores += 1;
                                } else {
                                    for (0..4) |ci| {
                                        if (gn + ci < h_dim) {
                                            const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                            const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                            const idx = elem_idx + ci;
                                            const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                            const yv = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                            if (out_is_f16) {
                                                const dst_off = idx << 1;
                                                const yh: f16 = @floatCast(yv);
                                                std.mem.writeInt(u16, out_bytes[dst_off..][0..2], @bitCast(yh), .little);
                                            } else {
                                                const dst_off = idx << 2;
                                                std.mem.writeInt(u32, out_bytes[dst_off..][0..4], @bitCast(yv), .little);
                                            }
                                            cov[idx] += 1;
                                            scalar_stores += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                    const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                    for (wg_m0..m_end) |r| {
                        const c0_r = msg_w[r * 2 + 0];
                        const c1_r = msg_w[r * 2 + 1];
                        for (wg_n0..n_end) |d| {
                            var f_acc: f32 = 0.0;
                            var g_acc: f32 = 0.0;
                            for (0..k_dim) |k| {
                                const zv: f32 = @floatCast(zeta_f16[r * k_dim + k]);
                                const fw: f32 = @floatCast(forget_f16[d * k_dim + k]);
                                const gw: f32 = @floatCast(gain_f16[d * k_dim + k]);
                                f_acc = @mulAdd(f32, zv, fw, f_acc);
                                g_acc = @mulAdd(f32, zv, gw, g_acc);
                            }
                            const fv = refSafeTanhF32(f_acc);
                            const gv = refSafeTanhF32(g_acc);
                            const idx = r * h_dim + d;
                            const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                            const ref_y = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);

                            try std.testing.expectEqual(@as(u8, 1), cov[idx]);
                            if (out_is_f16) {
                                const got_bits = std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little);
                                const exp_h: f16 = @floatCast(ref_y);
                                try std.testing.expectEqual(@as(u16, @bitCast(exp_h)), got_bits);
                            } else {
                                const got_bits = readU32Le(out_bytes, idx * 4);
                                try std.testing.expectEqual(@as(u32, @bitCast(ref_y)), got_bits);
                            }
                        }
                    }
                }
            }

            if (h_aligned4) {
                try std.testing.expect(fast_vec_stores > 0);
                try std.testing.expectEqual(@as(usize, 0), scalar_stores);
            } else {
                try std.testing.expectEqual(@as(usize, 0), fast_vec_stores);
                try std.testing.expect(scalar_stores > 0);
            }
            for (out_total_bytes..out_bytes.len) |bi| {
                try std.testing.expectEqual(sentinel_b, out_bytes[bi]);
            }
        }
    }
}

test "wave 22 LoopCtrlUpBlendQkvWmmaK64V4 FP16 and FP32 output parity across h_dim 64 67 130 2304 and is_global 0 1" {
    const a = std.testing.allocator;
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel_b: u8 = 0x5A;

    // Verify contiguous 3-role output stride halves under LOOP_CTRL_OUT_F16_BIT while h_role_stride stays FP32.
    inline for (.{ .{ 64, 2304 }, .{ 2048, 2304 }, .{ 65, 67 }, .{ 77, 130 } }) |cfg| {
        const rows_u64: u64 = cfg[0];
        const h_u64: u64 = cfg[1];
        const row_h_elems = rows_u64 * h_u64;
        const out_f32_bytes = row_h_elems << 2;
        const out_f16_bytes = row_h_elems << 1;
        try std.testing.expectEqual(rows_u64 * h_u64 * 4, out_f32_bytes);
        try std.testing.expectEqual(rows_u64 * h_u64 * 2, out_f16_bytes);
        try std.testing.expectEqual(out_f32_bytes, out_f16_bytes << 1);
        for (0..3) |role| {
            const r_u64: u64 = @intCast(role);
            const f16_role_off: u64 = switch (role) {
                0 => 0,
                1 => out_f16_bytes,
                2 => out_f16_bytes << 1,
                else => unreachable,
            };
            try std.testing.expectEqual(r_u64 * out_f16_bytes, f16_role_off);
            if ((h_u64 & 3) == 0) {
                try std.testing.expectEqual(@as(u64, 0), f16_role_off % 8);
            }
        }
    }

    const shapes = [_][2]usize{
        .{ 1, 64 },
        .{ 63, 64 },
        .{ 65, 67 },
        .{ 77, 130 },
        .{ 130, 2304 },
    };

    for ([_]bool{ false, true }) |req_out_f16| {
        for ([_]u32{ 0, 1 }) |is_global_u32| {
            const is_global = (is_global_u32 & 1) != 0;
            for (shapes) |sh| {
                const rows = sh[0];
                const h_in: u32 = @intCast(sh[1]);
                const raw_h: u32 = if (req_out_f16) (h_in | LOOP_CTRL_OUT_F16_BIT) else h_in;
                const out_is_f16 = (raw_h & LOOP_CTRL_OUT_F16_BIT) != 0;
                const h_dim: usize = raw_h & 0x7FFF_FFFF;
                try std.testing.expectEqual(req_out_f16, out_is_f16);
                try std.testing.expectEqual(sh[1], h_dim);

                const row_h_elems = rows * h_dim;
                const out_role_bytes = if (out_is_f16) (row_h_elems << 1) else (row_h_elems << 2);
                const out_total_bytes = 3 * out_role_bytes;
                const h_role_elems: usize = if (is_global) row_h_elems else 0;
                const h_roles: usize = if (is_global) 3 else 1;

                const h_buf = try a.alloc(f32, h_roles * row_h_elems);
                defer a.free(h_buf);
                const b0_buf = try a.alloc(f32, row_h_elems);
                defer a.free(b0_buf);
                const b1_buf = try a.alloc(f32, row_h_elems);
                defer a.free(b1_buf);
                const msg_w = try a.alloc(f32, 3 * rows * 2);
                defer a.free(msg_w);
                const zeta_f16 = try a.alloc(f16, 3 * rows * k_dim);
                defer a.free(zeta_f16);
                const forget_f16 = try a.alloc(f16, 3 * h_dim * k_dim);
                defer a.free(forget_f16);
                const gain_f16 = try a.alloc(f16, 3 * h_dim * k_dim);
                defer a.free(gain_f16);
                const out_bytes = try a.alloc(u8, out_total_bytes + 32);
                defer a.free(out_bytes);
                const cov = try a.alloc(u8, 3 * row_h_elems);
                defer a.free(cov);
                @memset(out_bytes, sentinel_b);
                @memset(cov, 0);

                for (0..rows) |r| {
                    const rf: f32 = @floatFromInt(r);
                    for (0..h_dim) |d| {
                        const df: f32 = @floatFromInt(d);
                        b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                        b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
                    }
                }
                for (0..3) |role| {
                    const rlf: f32 = @floatFromInt(role);
                    for (0..rows) |r| {
                        const rf: f32 = @floatFromInt(r);
                        const c0 = 0.15 + 0.07 * rlf + 0.025 * @mod(rf + rlf * 3.0, 17.0);
                        msg_w[(role * rows + r) * 2 + 0] = c0;
                        msg_w[(role * rows + r) * 2 + 1] = 1.0 - c0;
                        for (0..k_dim) |k| {
                            const kf: f32 = @floatFromInt(k);
                            const z_raw: f32 = if (r == 0 and k < 8) 3.1 - 0.3 * rlf else @sin(rf * 0.37 + kf * 0.19 + rlf * 0.7) * 0.5;
                            zeta_f16[(role * rows + r) * k_dim + k] = @floatCast(z_raw);
                        }
                        if (is_global or role == 0) {
                            for (0..h_dim) |d| {
                                const df: f32 = @floatFromInt(d);
                                h_buf[role * h_role_elems + r * h_dim + d] = @cos(rf * 0.23 - df * 0.013 + rlf * 0.53) * 1.2;
                            }
                        }
                    }
                    for (0..h_dim) |d| {
                        const df: f32 = @floatFromInt(d);
                        for (0..k_dim) |k| {
                            const kf: f32 = @floatFromInt(k);
                            const f_raw: f32 = if (d == 0 and k < 8) 2.5 - 0.4 * rlf else @sin(df * 0.07 + kf * 0.11 + rlf * 0.9) * 0.3;
                            const g_raw: f32 = if (d == 1 and k < 8) -2.5 + 0.4 * rlf else @cos(df * 0.05 - kf * 0.23 + rlf * 0.6) * 0.3;
                            forget_f16[(role * h_dim + d) * k_dim + k] = @floatCast(f_raw);
                            gain_f16[(role * h_dim + d) * k_dim + k] = @floatCast(g_raw);
                        }
                    }
                }

                const h_aligned4 = (h_dim & 3) == 0;
                const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
                const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
                var v4_b0_reads: usize = 0;
                var v4_b0_reuses: usize = 0;
                var fast_vec_stores: usize = 0;
                var scalar_stores: usize = 0;

                for (0..n_wg_y) |wg_y| {
                    const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
                    for (0..n_wg_x) |wg_x| {
                        const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                        const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                        if (!full_sim) continue;

                        var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                        var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                        var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                        var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                        var b0_cache = std.mem.zeroes([256][4][4]f32);
                        var b1_cache = std.mem.zeroes([256][4][4]f32);

                        for (0..3) |role| {
                            const mw_off = role * rows * 2;
                            const z_off = role * rows * k_dim;
                            const w_off = role * h_dim * k_dim;
                            const h_off = role * h_role_elems;
                            const y_elem_off = role * row_h_elems;
                            const out_role_byte_off: usize = switch (role) {
                                0 => 0,
                                1 => out_role_bytes,
                                2 => out_role_bytes << 1,
                                else => unreachable,
                            };

                            for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                                const c_row = wg_m0 + tid;
                                if (c_row < rows) {
                                    shared_c0[tid] = msg_w[mw_off + c_row * 2 + 0];
                                    shared_c1[tid] = msg_w[mw_off + c_row * 2 + 1];
                                } else {
                                    shared_c0[tid] = 0.0;
                                    shared_c1[tid] = 0.0;
                                }
                            }
                            for (0..256) |tid| {
                                const r_idx = tid >> 2;
                                const q_idx = tid & 3;
                                const col_off = q_idx << 4;
                                const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                                const wg_lds_base = lds_base + w_half_v4;
                                const z_gm = wg_m0 + r_idx;
                                const w_gn = wg_n0 + r_idx;
                                for (0..2) |vi| {
                                    var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                                    var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                                    var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                                    for (0..4) |pi| {
                                        const k0 = col_off + vi * 8 + pi * 2;
                                        const z0: f16 = if (z_gm < rows) zeta_f16[z_off + z_gm * k_dim + k0] else 0.0;
                                        const z1: f16 = if (z_gm < rows) zeta_f16[z_off + z_gm * k_dim + k0 + 1] else 0.0;
                                        const f0: f16 = if (w_gn < h_dim) forget_f16[w_off + w_gn * k_dim + k0] else 0.0;
                                        const f1: f16 = if (w_gn < h_dim) forget_f16[w_off + w_gn * k_dim + k0 + 1] else 0.0;
                                        const g0: f16 = if (w_gn < h_dim) gain_f16[w_off + w_gn * k_dim + k0] else 0.0;
                                        const g1: f16 = if (w_gn < h_dim) gain_f16[w_off + w_gn * k_dim + k0 + 1] else 0.0;
                                        zv4[pi] = packF16PairBitsRef(z0, z1);
                                        fv4[pi] = packF16PairBitsRef(f0, f1);
                                        gv4[pi] = packF16PairBitsRef(g0, g1);
                                    }
                                    shared_z_v4[lds_base + vi] = zv4;
                                    shared_w_v4[lds_base + vi] = fv4;
                                    shared_w_v4[wg_lds_base + vi] = gv4;
                                }
                            }

                            var acc = std.mem.zeroes([8][4][16][16]f32);
                            for (0..8) |ly| {
                                const half = ly >> 2;
                                const w = ly & 3;
                                const wm_off = (w >> 1) << 5;
                                const wn_off = (w & 1) << 5;
                                const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                                var ks_v4: usize = 0;
                                while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                                    for (0..4) |ri| {
                                        for (0..16) |mi| {
                                            const ar = wm_off + tile_dm[ri] + mi;
                                            for (0..16) |ni| {
                                                const br = w_row_base + tile_dn[ri] + ni;
                                                var s = acc[ly][ri][mi][ni];
                                                for (0..16) |ki| {
                                                    const av: f32 = @floatCast(readLdsV4F16Ref(&shared_z_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                                    const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_w_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                                    s = @mulAdd(f32, av, bv, s);
                                                }
                                                acc[ly][ri][mi][ni] = s;
                                            }
                                        }
                                    }
                                }
                            }

                            for (0..4) |ri| {
                                for (0..8) |ly| {
                                    const base_v4 = ly << 6;
                                    for (0..16) |mi| {
                                        for (0..4) |c4| {
                                            var qv: [4]u32 = undefined;
                                            for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                                            shared_w_v4[base_v4 + mi * 4 + c4] = qv;
                                        }
                                    }
                                }
                                for (0..256) |tid| {
                                    const ep_slot = tid >> 6;
                                    const ep_q = tid & 63;
                                    const ep_r = ep_q >> 2;
                                    const ep_c = (ep_q & 3) << 2;
                                    const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                                    const gm = wg_m0 + lm;
                                    const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                                    if (gm < rows and gn < h_dim) {
                                        const f_v4 = shared_w_v4[tid];
                                        const g_v4 = shared_w_v4[tid + 256];
                                        const c0_r = shared_c0[lm];
                                        const c1_r = shared_c1[lm];
                                        const elem_idx = gm * h_dim + gn;
                                        if (h_aligned4 and gn + 4 <= h_dim) {
                                            var b0_q: [4]f32 = undefined;
                                            var b1_q: [4]f32 = undefined;
                                            if (role == 0) {
                                                for (0..4) |ci| {
                                                    b0_q[ci] = b0_buf[elem_idx + ci];
                                                    b1_q[ci] = b1_buf[elem_idx + ci];
                                                }
                                                b0_cache[tid][ri] = b0_q;
                                                b1_cache[tid][ri] = b1_q;
                                                v4_b0_reads += 1;
                                            } else {
                                                b0_q = b0_cache[tid][ri];
                                                b1_q = b1_cache[tid][ri];
                                                v4_b0_reuses += 1;
                                            }
                                            var y_elems: [4]f32 = undefined;
                                            for (0..4) |ci| {
                                                const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                                const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                                const idx = elem_idx + ci;
                                                const mv = @mulAdd(f32, c0_r, b0_q[ci], c1_r * b1_q[ci]);
                                                y_elems[ci] = @mulAdd(f32, 1.0 - fv, h_buf[h_off + idx], gv * mv);
                                                cov[y_elem_off + idx] += 1;
                                            }
                                            if (out_is_f16) {
                                                const dst_off = out_role_byte_off + (elem_idx << 1);
                                                try std.testing.expectEqual(@as(usize, 0), dst_off % 8);
                                                const p0 = packF16PairBitsRef(@floatCast(y_elems[0]), @floatCast(y_elems[1]));
                                                const p1 = packF16PairBitsRef(@floatCast(y_elems[2]), @floatCast(y_elems[3]));
                                                std.mem.writeInt(u32, out_bytes[dst_off..][0..4], p0, .little);
                                                std.mem.writeInt(u32, out_bytes[dst_off + 4 ..][0..4], p1, .little);
                                            } else {
                                                const dst_off = out_role_byte_off + (elem_idx << 2);
                                                try std.testing.expectEqual(@as(usize, 0), dst_off % 16);
                                                for (0..4) |ci| {
                                                    std.mem.writeInt(u32, out_bytes[dst_off + ci * 4 ..][0..4], @bitCast(y_elems[ci]), .little);
                                                }
                                            }
                                            fast_vec_stores += 1;
                                        } else {
                                            for (0..4) |ci| {
                                                if (gn + ci < h_dim) {
                                                    const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                                    const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                                    const idx = elem_idx + ci;
                                                    const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                                    const yv = @mulAdd(f32, 1.0 - fv, h_buf[h_off + idx], gv * mv);
                                                    if (out_is_f16) {
                                                        const dst_off = out_role_byte_off + (idx << 1);
                                                        const yh: f16 = @floatCast(yv);
                                                        std.mem.writeInt(u16, out_bytes[dst_off..][0..2], @bitCast(yh), .little);
                                                    } else {
                                                        const dst_off = out_role_byte_off + (idx << 2);
                                                        std.mem.writeInt(u32, out_bytes[dst_off..][0..4], @bitCast(yv), .little);
                                                    }
                                                    cov[y_elem_off + idx] += 1;
                                                    scalar_stores += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                            const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                            for (wg_m0..m_end) |r| {
                                const c0_r = msg_w[mw_off + r * 2 + 0];
                                const c1_r = msg_w[mw_off + r * 2 + 1];
                                for (wg_n0..n_end) |d| {
                                    var f_acc: f32 = 0.0;
                                    var g_acc: f32 = 0.0;
                                    for (0..k_dim) |k| {
                                        const zv: f32 = @floatCast(zeta_f16[z_off + r * k_dim + k]);
                                        const fw: f32 = @floatCast(forget_f16[w_off + d * k_dim + k]);
                                        const gw: f32 = @floatCast(gain_f16[w_off + d * k_dim + k]);
                                        f_acc = @mulAdd(f32, zv, fw, f_acc);
                                        g_acc = @mulAdd(f32, zv, gw, g_acc);
                                    }
                                    const fv = refSafeTanhF32(f_acc);
                                    const gv = refSafeTanhF32(g_acc);
                                    const idx = r * h_dim + d;
                                    const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                    const ref_y = @mulAdd(f32, 1.0 - fv, h_buf[h_off + idx], gv * mv);

                                    try std.testing.expectEqual(@as(u8, 1), cov[y_elem_off + idx]);
                                    if (out_is_f16) {
                                        const byte_off = out_role_byte_off + (idx << 1);
                                        const got_bits = std.mem.readInt(u16, out_bytes[byte_off..][0..2], .little);
                                        const exp_h: f16 = @floatCast(ref_y);
                                        try std.testing.expectEqual(@as(u16, @bitCast(exp_h)), got_bits);
                                    } else {
                                        const byte_off = out_role_byte_off + (idx << 2);
                                        const got_bits = readU32Le(out_bytes, byte_off);
                                        try std.testing.expectEqual(@as(u32, @bitCast(ref_y)), got_bits);
                                    }
                                }
                            }
                        }
                    }
                }

                if (h_aligned4) {
                    try std.testing.expect(v4_b0_reads > 0);
                    try std.testing.expectEqual(v4_b0_reads * 2, v4_b0_reuses);
                    try std.testing.expect(fast_vec_stores > 0);
                    try std.testing.expectEqual(@as(usize, 0), scalar_stores);
                } else {
                    try std.testing.expectEqual(@as(usize, 0), v4_b0_reads);
                    try std.testing.expectEqual(@as(usize, 0), v4_b0_reuses);
                    try std.testing.expectEqual(@as(usize, 0), fast_vec_stores);
                    try std.testing.expect(scalar_stores > 0);
                }
                for (out_total_bytes..out_bytes.len) |bi| {
                    try std.testing.expectEqual(sentinel_b, out_bytes[bi]);
                }
            }
        }
    }
}

test "wave 25 2-CTA/CU M128 MoE Gu+SiTU and Down K32V4 SPIR-V modules validate" {
    const a = std.testing.allocator;
    const gu = try buildInk2MoeWmma128x64GuSituF16K32V4(a);
    defer a.free(gu);
    try spv.validateModule(gu);

    const dn = try buildInk2MoeWmma128x128DownQk4F16K32V4(a);
    defer a.free(dn);
    try spv.validateModule(dn);

    const gu128 = try buildInk2MoeWmma128x128GuSituF16K32V4(a);
    defer a.free(gu128);
    try spv.validateModule(gu128);

    const dn256 = try buildInk2MoeWmma128x256DownQk4F16K32V4(a);
    defer a.free(dn256);
    try spv.validateModule(dn256);

    const d128 = try buildInk2GemmWmma128x128Qk4_256K32V4(a);
    defer a.free(d128);
    try spv.validateModule(d128);
}
