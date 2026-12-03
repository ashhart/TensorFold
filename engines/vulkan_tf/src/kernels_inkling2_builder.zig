//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
pub const Builder = spv.Builder;

pub const QK4_256_TILE_ELEMS: u32 = 256;

pub const QK4_256_TILE_BYTES: u32 = 144;

pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const QK4_128_TILE_ELEMS: u32 = 128;

pub const QK4_128_TILE_BYTES: u32 = 72;

pub const QK4_128_HEADER_BYTES: u32 = 8;

pub const QK3_128_TILE_ELEMS: u32 = 128;

pub const QK3_128_TILE_BYTES: u32 = 56;

pub const QK3_128_HEADER_BYTES: u32 = 8;

pub const HIDDEN_SIZE: u32 = 2304;

pub const FFN_INTERMEDIATE: u32 = 1152;

pub const NUM_EXPERTS: u32 = 128;

pub const TOP_K: u32 = 8;

pub const NUM_HEADS: u32 = 24;

pub const NUM_KV_HEADS: u32 = 8;

pub const HEAD_DIM: u32 = 128;

pub const D_REL: u32 = 16;

pub const REL_EXTENT: u32 = 1024;

pub const SWA_WINDOW: u32 = 1024;

pub const GATE_RANK: u32 = 64;

pub const LOOP_MSG_COUNT: u32 = 48;

pub const ATTN_SPLIT_STRIDE: u32 = HEAD_DIM + 2;

pub const QGRS_STRIDE: u32 = 6552;

pub const QGRS_GATE_OFF: u32 = 3072;

pub const QGRS_REL_OFF: u32 = 6144;

pub const QGRS_SINK_OFF: u32 = 6528;

pub const MOE_GEMV_ROWS_PER_WG: u32 = 4;

pub const MOE_GU_GEMV_ROWS_PER_WG: u32 = 4;

pub const MOE_DOWN_GEMV_ROWS_PER_WG: u32 = 8;

pub const MOE_WMMA_TILE_M: u32 = 16;

pub const MOE_WMMA_TILE_N: u32 = 64;

pub const VEC_WG_SIZE: u32 = 256;

pub const SHORT_CONV_PREFILL_TILE_C: u32 = 128;

pub const SHORT_CONV_PREFILL_TILE_R: u32 = 32;

pub const ATTN_PREP_PREFILL_UNITS_PER_WG: u32 = 8;

pub const ATTN_PREFILL_TILE_M: u32 = 32;

pub const ATTN_PREFILL_BM64: u32 = 64;

pub const ATTN_PREFILL_OUT_F16_BIT: u32 = 0x8000_0000;

pub const ATTN_DECODE_OUT_F16_BIT: u32 = 0x8000_0000;

pub const ATTN_RES_NORM_F16: u32 = 2;

pub const ARGMAX_STAGE0_GROUPS: u32 = 64;

pub const LOG2E_F32: f32 = 1.4426950408889634;

pub const EPS_F32: f32 = 1e-6;

pub const QK_CLIP_F32: f32 = 22.627417;

pub const REL_CLIP_F32: f32 = 8.0;

pub const LOG_FLOOR_INV_F32: f32 = 1.0 / 8192.0;

pub const LOG_ALPHA_F32: f32 = 0.1;

pub const ROUTE_SCALE_F32: f32 = 8.0;

pub const SITU_BETA_F32: f32 = 4.0;

pub const SITU_BETA_INV_F32: f32 = 0.25;

pub const SITU_LIN_BETA_F32: f32 = 25.0;

pub const SITU_LIN_BETA_INV_F32: f32 = 0.04;

pub const LOGIT_CAP_F32: f32 = 30.0;

pub const INV_SQRT_HEAD_DIM_F32: f32 = 0.08838834764831845;

pub const CONV_STATIC_DIV_F32: f32 = 0.4472135954999579;

pub const CONV_DYN_DIV_F32: f32 = 0.3333333432674408;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

pub fn maxBucketTiles(rows: u32, topk: u32) u32 {
    const pairs = rows * topk;
    if (pairs == 0) return 0;
    return @min(pairs, ceilDiv(pairs, MOE_WMMA_TILE_M) + NUM_EXPERTS);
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

pub fn reduceWave32Max(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var m = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        m = b.fMax(m, b.subgroupShuffleXor(tf32, m, b.constU32(mask)));
    }
    return m;
}

pub fn emitWgSum256(b: *Builder, val_f32: u32, lid: u32, shared_red: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(256), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_red, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_red, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    return b.loadWorkgroup(shared_red, b.constU32(0));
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

pub fn extractNibbleF32(b: *Builder, word: u32, nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
    return b.uToF(b.typeF32(), q);
}

pub fn sumV4(b: *Builder, v: u32) u32 {
    const tf32 = b.typeF32();
    const s01 = b.fadd(b.compositeExtract(tf32, v, 0), b.compositeExtract(tf32, v, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, v, 2), b.compositeExtract(tf32, v, 3));
    return b.fadd(s01, s23);
}

pub fn dotQ4WordOnly(b: *Builder, word: u32, x0_v4: u32, x1_v4: u32, dot_q_in: u32) u32 {
    const tf32 = b.typeF32();
    var dq = dot_q_in;
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x0_v4, @intCast(i));
        dq = b.fma(xv, extractNibbleF32(b, word, @intCast(i)), dq);
    }
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x1_v4, @intCast(i));
        dq = b.fma(xv, extractNibbleF32(b, word, @intCast(i + 4)), dq);
    }
    return dq;
}

pub fn emitStoreRegV4ToLdsF16(b: *Builder, lds_arr: u32, lds_base: u32, reg_v4: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    inline for (0..4) |wi| {
        const pair = b.bitcast(tv2f16, b.compositeExtract(tu32, reg_v4, @intCast(wi)));
        b.storeWorkgroup(lds_arr, b.uadd(lds_base, b.constU32(@intCast(wi * 2))), b.compositeExtract(tf16, pair, 0));
        b.storeWorkgroup(lds_arr, b.uadd(lds_base, b.constU32(@intCast(wi * 2 + 1))), b.compositeExtract(tf16, pair, 1));
    }
}

pub fn loadWorkgroupV4Lane(b: *Builder, arr_var: u32, v4_idx: u32, sub_idx: u32) u32 {
    const tu32 = b.typeU32();
    const ptr_u32 = b.typePointer(spv.StorageClass.workgroup, tu32);
    const ptr = b.allocId();
    const ac_hdr = (@as(u32, 6) << 16) | spv.Op.access_chain;
    b.body.appendSlice(b.a, &.{ ac_hdr, ptr_u32, ptr, arr_var, v4_idx, sub_idx }) catch {
        b.oom = true;
    };
    const val = b.allocId();
    const ld_hdr = (@as(u32, 5) << 16) | spv.Op.load;
    b.body.appendSlice(b.a, &.{ ld_hdr, tu32, val, ptr, spv.MemoryOperands.non_private_pointer }) catch {
        b.oom = true;
    };
    return val;
}

pub fn emitTailLoad8F16(
    b: *Builder,
    src_base: u32,
    row_in_bounds: u32,
    row: u32,
    stride: u32,
    col0: u32,
    col_limit: u32,
    lds_arr: u32,
    lds_base: u32,
    i_var: u32,
    tmp_f16: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    b.storeVar(i_var, b.constU32(0));
    const lp = b.loopBegin();
    const i = b.loadVar(i_var, tu32);
    b.loopCond(lp, b.uLt(i, b.constU32(8)));
    const col = b.uadd(col0, i);
    b.storeVar(tmp_f16, b.constF16Bits(0));
    const ok = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(col, col_limit)));
    b.storeVar(tmp_f16, b.loadF16(b.addr2D(src_base, row, stride, col, 1)));
    b.ifEnd(ok);
    b.storeWorkgroup(lds_arr, b.uadd(lds_base, i), b.loadVar(tmp_f16, tf16));
    b.loopContinue(lp);
    b.storeVar(i_var, b.uadd(b.loadVar(i_var, tu32), b.constU32(1)));
    b.loopEnd(lp);
}

pub fn packV4F32ToV2U32(b: *Builder, v4: u32) u32 {
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4, 0), b.compositeExtract(tf32, v4, 1) }));
    const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4, 2), b.compositeExtract(tf32, v4, 3) }));
    return b.compositeConstruct(tv2u32, &.{ p0, p1 });
}

pub fn storeV4Out(b: *Builder, comptime out_f16: bool, row_base: u32, col: u32, val_v4: u32) void {
    if (out_f16) {
        b.storeV2U32(b.addrF16(row_base, col), packV4F32ToV2U32(b, val_v4));
    } else {
        b.storeV4F32(b.addrF32(row_base, col), val_v4);
    }
}

pub fn buildInk2EmbedNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);
    const ids_base = b.loadSlot(0);
    const embd_base = b.loadSlot(1);
    const norm_w_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const tok = b.loadU32(b.addrU32(ids_base, row));
    const n_tiles = b.shr32(h_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const tok_base = b.addrOff(embd_base, b.mulU64(b.u32ToU64(tok), row_stride_bytes));
    const out_row = b.addr2D(out_base, row, h_dim, b.constU32(0), 2);
    const sub_off = b.u32ToU64(b.shl32(b.shr32(lid, b.constU32(6)), b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b.shr32(lid, b.constU32(3)), b.constU32(2))));
    const nib_shift = b.shl32(b.and32(lid, b.constU32(7)), b.constU32(2));
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp1, b.uLt(t, n_tiles));
    const tile_addr = b.addrOff(tok_base, b.mulU64(b.u32ToU64(t), b.constU64(QK4_256_TILE_BYTES)));
    const sb = b.unpackF16Pair(b.loadU32(b.addrOff(tile_addr, sub_off)));
    const sc = b.compositeExtract(tf32, sb, 0);
    const bi = b.compositeExtract(tf32, sb, 1);
    const word = b.loadU32(b.addrOff(tile_addr, pay_off));
    const q = b.and32(b.shr32(word, nib_shift), b.constU32(0xF));
    const val = b.fma(b.uToF(tf32, q), sc, bi);
    const d = b.uadd(b.shl32(t, b.constU32(8)), lid);
    b.storeF32(b.addrF32(out_row, d), val);
    b.storeVar(sq_v, b.fma(val, val, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp1);
    const total_sq = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, h_dim)), b.constF32(EPS_F32)));
    const d_v = b.declVarInit(tu32, lid);
    const lp2 = b.loopBegin();
    const idx = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(idx, h_dim));
    const xv = b.loadF32(b.addrF32(out_row, idx));
    const wv = b.loadF32(b.addrF32(norm_w_base, idx));
    b.storeF32(b.addrF32(out_row, idx), b.fmul(b.fmul(xv, inv), wv));
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);
    return try b.finish();
}
