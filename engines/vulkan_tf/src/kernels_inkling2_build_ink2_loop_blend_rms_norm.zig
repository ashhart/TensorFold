//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const Builder = module_owner.Builder;
const EPS_F32 = module_owner.EPS_F32;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const MOE_GEMV_ROWS_PER_WG = module_owner.MOE_GEMV_ROWS_PER_WG;
const MOE_WMMA_TILE_M = module_owner.MOE_WMMA_TILE_M;
const MOE_WMMA_TILE_N = module_owner.MOE_WMMA_TILE_N;
const QK3_128_TILE_BYTES = module_owner.QK3_128_TILE_BYTES;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitSafeTanh = module_owner.emitSafeTanh;
const emitSitu = module_owner.emitSitu;
const emitStoreRegV4ToLdsF16 = module_owner.emitStoreRegV4ToLdsF16;
const emitTailLoad8F16 = module_owner.emitTailLoad8F16;
const emitWgSum256 = module_owner.emitWgSum256;
const reduceWave32 = module_owner.reduceWave32;
const sumV4 = module_owner.sumV4;
pub fn buildInk2LoopBlendRmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);
    const h_base = b.loadSlot(0);
    const bank0_base = b.loadSlot(1);
    const bank1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const f_base = b.loadSlot(4);
    const g_base = b.loadSlot(5);
    const norm_w_base = b.loadSlot(6);
    const out_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const h_dim = b.loadSlotU32Hi(8);
    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const h_row = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
    const b0_row = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
    const b1_row = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
    const mw_row = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
    const c0 = b.loadF32(mw_row);
    const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
    const f_row = b.addr2D(f_base, row, h_dim, b.constU32(0), 2);
    const g_row = b.addr2D(g_base, row, h_dim, b.constU32(0), 2);
    const out_row = b.addr2D(out_base, row, h_dim, b.constU32(0), 2);
    // Keep up to 9 blended values per thread (9*256 = 2304 = H) in pure VGPRs with zero intermediate traffic.
    var y_vars: [9]u32 = undefined;
    inline for (0..9) |ni| {
        y_vars[ni] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    inline for (0..9) |ni| {
        const d = if (ni == 0) lid else b.uadd(lid, b.constU32(@intCast(ni * VEC_WG_SIZE)));
        const if_in = b.ifBegin(b.uLt(d, h_dim));
        const hv = b.loadF32(b.addrF32(h_row, d));
        const mv = b.fma(c0, b.loadF32(b.addrF32(b0_row, d)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, d))));
        const fv = emitSafeTanh(&b, b.loadF32(b.addrF32(f_row, d)));
        const gv = emitSafeTanh(&b, b.loadF32(b.addrF32(g_row, d)));
        const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
        b.storeVar(y_vars[ni], yv);
        b.storeVar(sq_v, b.fma(yv, yv, b.loadVar(sq_v, tf32)));
        b.ifEnd(if_in);
    }
    const d_v = b.declVar(tu32);
    const if_ex1 = b.ifBegin(b.uGt(h_dim, b.constU32(9 * VEC_WG_SIZE)));
    b.storeVar(d_v, b.uadd(b.constU32(9 * VEC_WG_SIZE), lid));
    const lp_ex1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_ex1, b.uLt(d1, h_dim));
    const hv1 = b.loadF32(b.addrF32(h_row, d1));
    const mv1 = b.fma(c0, b.loadF32(b.addrF32(b0_row, d1)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, d1))));
    const fv1 = emitSafeTanh(&b, b.loadF32(b.addrF32(f_row, d1)));
    const gv1 = emitSafeTanh(&b, b.loadF32(b.addrF32(g_row, d1)));
    const yv1 = b.fma(b.fsub(b.constF32(1.0), fv1), hv1, b.fmul(gv1, mv1));
    b.storeVar(sq_v, b.fma(yv1, yv1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_ex1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_ex1);
    b.ifEnd(if_ex1);
    const total_sq = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, h_dim)), b.constF32(EPS_F32)));
    inline for (0..9) |ni| {
        const d = if (ni == 0) lid else b.uadd(lid, b.constU32(@intCast(ni * VEC_WG_SIZE)));
        const if_out = b.ifBegin(b.uLt(d, h_dim));
        const nw = b.loadF32(b.addrF32(norm_w_base, d));
        b.storeF32(b.addrF32(out_row, d), b.fmul(b.fmul(b.loadVar(y_vars[ni], tf32), inv), nw));
        b.ifEnd(if_out);
    }
    const if_ex2 = b.ifBegin(b.uGt(h_dim, b.constU32(9 * VEC_WG_SIZE)));
    b.storeVar(d_v, b.uadd(b.constU32(9 * VEC_WG_SIZE), lid));
    const lp_ex2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp_ex2, b.uLt(d2, h_dim));
    const hv2 = b.loadF32(b.addrF32(h_row, d2));
    const mv2 = b.fma(c0, b.loadF32(b.addrF32(b0_row, d2)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, d2))));
    const fv2 = emitSafeTanh(&b, b.loadF32(b.addrF32(f_row, d2)));
    const gv2 = emitSafeTanh(&b, b.loadF32(b.addrF32(g_row, d2)));
    const yv2 = b.fma(b.fsub(b.constF32(1.0), fv2), hv2, b.fmul(gv2, mv2));
    const nw2 = b.loadF32(b.addrF32(norm_w_base, d2));
    b.storeF32(b.addrF32(out_row, d2), b.fmul(b.fmul(yv2, inv), nw2));
    b.loopContinue(lp_ex2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_ex2);
    b.ifEnd(if_ex2);
    return try b.finish();
}

pub fn buildInk2Fwht128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const x_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const k_dim = b.loadSlotU32Hi(2);
    const blk = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const n_blks = b.shr32(k_dim, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(blk, n_blks), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const col0 = b.uadd(b.shl32(blk, b.constU32(7)), b.shl32(lane, b.constU32(2)));
    const xv = b.loadV4F32(b.addr2D(x_base, row, k_dim, col0, 2));
    const x0 = b.compositeExtract(tf32, xv, 0);
    const x1 = b.compositeExtract(tf32, xv, 1);
    const x2 = b.compositeExtract(tf32, xv, 2);
    const x3 = b.compositeExtract(tf32, xv, 3);
    // Stage 1 (stride 1) and Stage 2 (stride 2) in-lane butterflies.
    const a0 = b.fadd(x0, x1);
    const a1 = b.fsub(x0, x1);
    const a2 = b.fadd(x2, x3);
    const a3 = b.fsub(x2, x3);
    var v = [4]u32{
        b.fadd(a0, a2),
        b.fadd(a1, a3),
        b.fsub(a0, a2),
        b.fsub(a1, a3),
    };
    // Stages 3..7 (strides 4, 8, 16, 32, 64) via wave32 subgroupShuffleXor masks 1, 2, 4, 8, 16.
    inline for (.{ 1, 2, 4, 8, 16 }) |mask| {
        const is_hi = b.iNotEqual(b.and32(lane, b.constU32(mask)), b.constU32(0));
        const m_c = b.constU32(mask);
        inline for (0..4) |ci| {
            const p = b.subgroupShuffleXor(tf32, v[ci], m_c);
            v[ci] = b.select(tf32, is_hi, b.fsub(p, v[ci]), b.fadd(v[ci], p));
        }
    }
    const inv_s = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const out_v4 = b.vecTimesScalar(tv4f32, b.compositeConstruct(tv4f32, &v), inv_s);
    b.storeV4F32(b.addr2D(out_base, row, k_dim, col0, 2), out_v4);
    return try b.finish();
}

pub fn extractPackedQ3F32(b: *Builder, w0: u32, w1: u32, w2: u32, comptime idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (idx == 0)
        b.and32(w0, b.constU32(7))
    else if (idx < 10)
        b.bitFieldUExtract(tu32, w0, b.constU32(idx * 3), b.constU32(3))
    else if (idx == 10)
        b.and32(w1, b.constU32(7))
    else if (idx < 20)
        b.bitFieldUExtract(tu32, w1, b.constU32((idx - 10) * 3), b.constU32(3))
    else if (idx == 20)
        b.and32(w2, b.constU32(7))
    else if (idx < 30)
        b.bitFieldUExtract(tu32, w2, b.constU32((idx - 20) * 3), b.constU32(3))
    else if (idx == 30)
        b.or32(b.shr32(w0, b.constU32(30)), b.and32(b.shr32(w2, b.constU32(28)), b.constU32(4)))
    else
        b.or32(b.shr32(w1, b.constU32(30)), b.and32(b.shr32(w2, b.constU32(29)), b.constU32(4)));
    return b.uToF(b.typeF32(), q);
}

pub fn emitDotQk3ChunkSingle(b: *Builder, x_row: u32, k0: u32, hdr_raw: u32, w_v4: u32, acc_in: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sb = b.unpackF16Pair(hdr_raw);
    const sc = b.compositeExtract(tf32, sb, 0);
    const bi = b.compositeExtract(tf32, sb, 1);
    const w0 = b.compositeExtract(tu32, w_v4, 1);
    const w1 = b.compositeExtract(tu32, w_v4, 2);
    const w2 = b.compositeExtract(tu32, w_v4, 3);
    var dq = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..8) |vi| {
        const kv = if (vi == 0) k0 else b.uadd(k0, b.constU32(@intCast(vi * 4)));
        const xv = b.loadV4F32(b.addrF32(x_row, kv));
        sx = b.fadd(sx, sumV4(b, xv));
        inline for (0..4) |ci| {
            const w_i: u32 = @intCast(vi * 4 + ci);
            dq = b.fma(b.compositeExtract(tf32, xv, @intCast(ci)), extractPackedQ3F32(b, w0, w1, w2, w_i), dq);
        }
    }
    return b.fma(sc, dq, b.fma(bi, sx, acc_in));
}

pub fn buildInk2GemvQk3_128(a: std.mem.Allocator) ![]u32 {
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
    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);
    const n_tiles = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK3_128_TILE_BYTES));
    const row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(row), row_stride_bytes));
    const tile_in_8 = b.shr32(lane, b.constU32(2));
    const chunk_in_tile = b.and32(lane, b.constU32(3));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(b.shr32(chunk_in_tile, b.constU32(1)), b.constU32(28)), b.umul(b.and32(chunk_in_tile, b.constU32(1)), b.constU32(12))));
    const hdr_lane = b.and32(lane, b.constU32(0xFFFFFFFE));
    const lane_k = b.shl32(lane, b.constU32(5));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const w_v4_v = b.declVar(tv4u32);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp, b.uLt(t, n_tiles));
    const tile_idx = b.uadd(t, tile_in_8);
    const valid = b.uLt(tile_idx, n_tiles);
    b.storeVar(w_v4_v, b.constNull(tv4u32));
    const if_ld = b.ifBegin(valid);
    const tile_addr = b.addrOff(row_base, b.mulU64(b.u32ToU64(tile_idx), b.constU64(QK3_128_TILE_BYTES)));
    b.storeVar(w_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.ifEnd(if_ld);
    // Hoist subgroupShuffle outside lane-divergent guard for strict Wave32 convergence.
    const w_v4 = b.loadVar(w_v4_v, tv4u32);
    const hdr_raw = b.subgroupShuffle(tu32, b.compositeExtract(tu32, w_v4, 0), hdr_lane);
    const if_dot = b.ifBegin(valid);
    const k0 = b.uadd(b.shl32(t, b.constU32(7)), lane_k);
    b.storeVar(acc_v, emitDotQk3ChunkSingle(&b, x_base, k0, hdr_raw, w_v4, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_dot);
    b.loopContinue(lp);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp);
    const sum = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), sum);
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildInk2MoeGuSituQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();
    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const route_ids_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const i_dim = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const lane = b.localIdX();
    const r = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const k_slot = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const oob = b.ifBegin(b.logicalOr(b.uGe(r, i_dim), b.logicalOr(b.uGe(k_slot, topk), b.uGe(row, rows))));
    b.ret();
    b.ifEnd(oob);
    const slot_idx = b.uadd(b.umul(row, topk), k_slot);
    const exp_id = b.loadU32(b.addrU32(route_ids_base, slot_idx));
    const n_tiles = b.shr32(h_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(b.shl32(i_dim, b.constU32(1))), row_stride_bytes);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(exp_id), exp_stride_bytes));
    const g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r), row_stride_bytes));
    const u_row_base = b.addrOff(g_row_base, b.mulU64(b.u32ToU64(i_dim), row_stride_bytes));
    const x_row = b.addr2D(x_base, row, h_dim, b.constU32(0), 2);
    const tile_in_8 = b.shr32(lane, b.constU32(2));
    const chunk_in_tile = b.and32(lane, b.constU32(3));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(b.shr32(chunk_in_tile, b.constU32(1)), b.constU32(28)), b.umul(b.and32(chunk_in_tile, b.constU32(1)), b.constU32(12))));
    const hdr_lane = b.and32(lane, b.constU32(0xFFFFFFFE));
    const lane_k = b.shl32(lane, b.constU32(5));
    const acc_g_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc_u_v = b.declVarInit(tf32, b.constF32(0.0));
    const g_v4_v = b.declVar(tv4u32);
    const u_v4_v = b.declVar(tv4u32);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp, b.uLt(t, n_tiles));
    const tile_idx = b.uadd(t, tile_in_8);
    const valid = b.uLt(tile_idx, n_tiles);
    b.storeVar(g_v4_v, b.constNull(tv4u32));
    b.storeVar(u_v4_v, b.constNull(tv4u32));
    const if_ld = b.ifBegin(valid);
    const tile_off = b.mulU64(b.u32ToU64(tile_idx), b.constU64(QK3_128_TILE_BYTES));
    const g_addr = b.addrOff(b.addrOff(g_row_base, tile_off), chunk_off);
    const u_addr = b.addrOff(b.addrOff(u_row_base, tile_off), chunk_off);
    b.storeVar(g_v4_v, b.loadV4U32A(g_addr, 4));
    b.storeVar(u_v4_v, b.loadV4U32A(u_addr, 4));
    b.ifEnd(if_ld);
    const g_v4 = b.loadVar(g_v4_v, tv4u32);
    const u_v4 = b.loadVar(u_v4_v, tv4u32);
    const g_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, g_v4, 0), hdr_lane);
    const u_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, u_v4, 0), hdr_lane);
    const if_dot = b.ifBegin(valid);
    const g_sb = b.unpackF16Pair(g_hdr);
    const g_sc = b.compositeExtract(tf32, g_sb, 0);
    const g_bi = b.compositeExtract(tf32, g_sb, 1);
    const u_sb = b.unpackF16Pair(u_hdr);
    const u_sc = b.compositeExtract(tf32, u_sb, 0);
    const u_bi = b.compositeExtract(tf32, u_sb, 1);
    const gu0 = b.compositeExtract(tu32, g_v4, 1);
    const gu1 = b.compositeExtract(tu32, g_v4, 2);
    const gu2 = b.compositeExtract(tu32, g_v4, 3);
    const uu0 = b.compositeExtract(tu32, u_v4, 1);
    const uu1 = b.compositeExtract(tu32, u_v4, 2);
    const uu2 = b.compositeExtract(tu32, u_v4, 3);
    const k0 = b.uadd(b.shl32(t, b.constU32(7)), lane_k);
    var dq_g = b.constF32(0.0);
    var dq_u = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..8) |vi| {
        const kv = if (vi == 0) k0 else b.uadd(k0, b.constU32(@intCast(vi * 4)));
        const xv = b.loadV4F32(b.addrF32(x_row, kv));
        sx = b.fadd(sx, sumV4(&b, xv));
        inline for (0..4) |ci| {
            const w_i: u32 = @intCast(vi * 4 + ci);
            const xe = b.compositeExtract(tf32, xv, @intCast(ci));
            dq_g = b.fma(xe, extractPackedQ3F32(&b, gu0, gu1, gu2, w_i), dq_g);
            dq_u = b.fma(xe, extractPackedQ3F32(&b, uu0, uu1, uu2, w_i), dq_u);
        }
    }
    b.storeVar(acc_g_v, b.fma(g_sc, dq_g, b.fma(g_bi, sx, b.loadVar(acc_g_v, tf32))));
    b.storeVar(acc_u_v, b.fma(u_sc, dq_u, b.fma(u_bi, sx, b.loadVar(acc_u_v, tf32))));
    b.ifEnd(if_dot);
    b.loopContinue(lp);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp);
    const g_val = reduceWave32(&b, b.loadVar(acc_g_v, tf32));
    const u_val = reduceWave32(&b, b.loadVar(acc_u_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, slot_idx, i_dim, r, 2), emitSitu(&b, g_val, u_val));
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildInk2MoeDownCombineQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();
    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const route_ids_base = b.loadSlot(2);
    const route_w_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);
    const i_dim = b.loadSlotU32Lo(6);
    const topk = b.loadSlotU32Hi(6);
    const lane = b.localIdX();
    const r = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(r, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const n_tiles = b.shr32(i_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(h_dim), row_stride_bytes);
    const r_byte_off = b.mulU64(b.u32ToU64(r), row_stride_bytes);
    const tile_in_8 = b.shr32(lane, b.constU32(2));
    const chunk_in_tile = b.and32(lane, b.constU32(3));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(b.shr32(chunk_in_tile, b.constU32(1)), b.constU32(28)), b.umul(b.and32(chunk_in_tile, b.constU32(1)), b.constU32(12))));
    const hdr_lane = b.and32(lane, b.constU32(0xFFFFFFFE));
    const lane_k = b.shl32(lane, b.constU32(5));
    const total_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc_e_v = b.declVar(tf32);
    const w_v4_v = b.declVar(tv4u32);
    const t_v = b.declVar(tu32);
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const k_slot = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k_slot, topk));
    const slot_idx = b.uadd(b.umul(row, topk), k_slot);
    const exp_id = b.loadU32(b.addrU32(route_ids_base, slot_idx));
    const wt = b.loadF32(b.addrF32(route_w_base, slot_idx));
    const w_row_base = b.addrOff(b.addrOff(w_down_base, b.mulU64(b.u32ToU64(exp_id), exp_stride_bytes)), r_byte_off);
    const act_row = b.addr2D(act_base, slot_idx, i_dim, b.constU32(0), 2);
    b.storeVar(acc_e_v, b.constF32(0.0));
    b.storeVar(t_v, b.constU32(0));
    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, n_tiles));
    const tile_idx = b.uadd(t, tile_in_8);
    const valid = b.uLt(tile_idx, n_tiles);
    b.storeVar(w_v4_v, b.constNull(tv4u32));
    const if_ld = b.ifBegin(valid);
    const tile_addr = b.addrOff(w_row_base, b.mulU64(b.u32ToU64(tile_idx), b.constU64(QK3_128_TILE_BYTES)));
    b.storeVar(w_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.ifEnd(if_ld);
    const w_v4 = b.loadVar(w_v4_v, tv4u32);
    const hdr_raw = b.subgroupShuffle(tu32, b.compositeExtract(tu32, w_v4, 0), hdr_lane);
    const if_dot = b.ifBegin(valid);
    const k0 = b.uadd(b.shl32(t, b.constU32(7)), lane_k);
    b.storeVar(acc_e_v, emitDotQk3ChunkSingle(&b, act_row, k0, hdr_raw, w_v4, b.loadVar(acc_e_v, tf32)));
    b.ifEnd(if_dot);
    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp_t);
    b.storeVar(total_v, b.fma(wt, b.loadVar(acc_e_v, tf32), b.loadVar(total_v, tf32)));
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);
    const sum = reduceWave32(&b, b.loadVar(total_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, row, h_dim, r, 2), sum);
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn emitDequantQk3Chunk32ToLds(
    b: *Builder,
    shared_b: u32,
    b_lds_base: u32,
    b_hdr: u32,
    b_v4: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const sb_pair = b.unpackF16Pair(b_hdr);
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const w0 = b.compositeExtract(tu32, b_v4, 1);
    const w1 = b.compositeExtract(tu32, b_v4, 2);
    const w2 = b.compositeExtract(tu32, b_v4, 3);
    inline for (0..32) |ni| {
        const q = extractPackedQ3F32(b, w0, w1, w2, @intCast(ni));
        const dst_idx = if (ni == 0) b_lds_base else b.uadd(b_lds_base, b.constU32(@intCast(ni)));
        b.storeWorkgroup(shared_b, dst_idx, b.fConvert(tf16, b.fma(q, sc, bi)));
    }
}

pub fn buildInk2GemmWmmaQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();
    const sa_stride: u32 = 72;
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);
    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);
    const a_base = b.loadSlot(0);
    const qk3_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const split_k = b.uMax(tu32, b.loadSlotU32Hi(4), b.constU32(1));
    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(4));
    const sk = b.workgroupIdZ();
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)));
    b.ret();
    b.ifEnd(oob);
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK3_128_TILE_BYTES));
    const n_k64 = b.shr32(b.uadd(k_dim, b.constU32(63)), b.constU32(6));
    const blk_per_sk = b.udiv32(b.usub(b.uadd(n_k64, split_k), b.constU32(1)), split_k);
    const k_begin = b.shl32(b.umul(sk, blk_per_sk), b.constU32(6));
    const k_end = b.uMin(tu32, k_dim, b.shl32(b.umul(b.uadd(sk, b.constU32(1)), blk_per_sk), b.constU32(6)));
    const mn64 = b.mulU64(b.u32ToU64(m_dim), b.u32ToU64(n_dim));
    const c_slice = b.addrOff(c_base, b.shlU64(b.mulU64(b.u32ToU64(sk), mn64), 2));
    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, k_begin);
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const hdr_lane = b.and32(lx, b.constU32(0xFFFFFFFE));
    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_gm = b.uadd(wg_m0, a_lr);
    const a_gm_ok = b.uLt(a_gm, m_dim);
    const a_row_base = b.addr2D(a_base, a_gm, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);
    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(qk3_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_half_byte = b.umul(b_half, b.constU32(12));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);
    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_end));
    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));
    const t128 = b.shr32(kt, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK3_128_TILE_BYTES)));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(sub_in_tile, b.constU32(28)), b_half_byte));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(kt, k_dim));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_gm_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);
    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);
    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    const b_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, b_v4, 0), hdr_lane);
    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, a_base, a_gm_ok, a_gm, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);
    emitDequantQk3Chunk32ToLds(&b, shared_b, b_lds_base, b_hdr, b_v4);
    b.workgroupBarrier();
    inline for (0..4) |ks| {
        const k_off: u32 = @intCast(ks * 16);
        const b_idx = if (k_off == 0) b_wmma_row else b.uadd(b_wmma_row, b.constU32(k_off));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.constU32(k_off)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
    }
    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(64)));
    b.loopEnd(lp);
    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();
    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const gm = b.uadd(wg_m0, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
    b.storeF32(b.addr2D(c_slice, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
    return try b.finish();
}
