//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_SPLIT_STRIDE = module_owner.ATTN_SPLIT_STRIDE;
const Builder = module_owner.Builder;
const D_REL = module_owner.D_REL;
const HEAD_DIM = module_owner.HEAD_DIM;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const MOE_WMMA_TILE_M = module_owner.MOE_WMMA_TILE_M;
const MOE_WMMA_TILE_N = module_owner.MOE_WMMA_TILE_N;
const NUM_HEADS = module_owner.NUM_HEADS;
const NUM_KV_HEADS = module_owner.NUM_KV_HEADS;
const QK3_128_TILE_BYTES = module_owner.QK3_128_TILE_BYTES;
const REL_EXTENT = module_owner.REL_EXTENT;
const emitDequantQk3Chunk32ToLds = module_owner.emitDequantQk3Chunk32ToLds;
const emitStoreRegV4ToLdsF16 = module_owner.emitStoreRegV4ToLdsF16;
const emitTailLoad8F16 = module_owner.emitTailLoad8F16;
const reduceWave32 = module_owner.reduceWave32;
pub fn buildInk2MoeWmmaGuQk3_128(a: std.mem.Allocator) ![]u32 {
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
    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);
    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);
    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)));
    b.ret();
    b.ifEnd(oob);
    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk3_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const hdr_lane = b.and32(lx, b.constU32(0xFFFFFFFE));
    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_m_ok = b.uLt(a_lr, m_count);
    const tok_v = b.declVarInit(tu32, b.constU32(0));
    const if_tk = b.ifBegin(a_m_ok);
    b.storeVar(tok_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_lr))));
    b.ifEnd(if_tk);
    const a_tok = b.loadVar(tok_v, tu32);
    const a_row_base = b.addr2D(x_base, a_tok, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);
    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk3_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_half_byte = b.umul(b_half, b.constU32(12));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);
    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));
    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));
    const t128 = b.shr32(kt, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK3_128_TILE_BYTES)));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(sub_in_tile, b.constU32(28)), b_half_byte));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(kt, k_dim));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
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
    emitTailLoad8F16(&b, x_base, a_m_ok, a_tok, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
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
    const lm = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_start, lm);
    b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
    return try b.finish();
}

pub fn buildInk2MoeWmmaDownQk3_128(a: std.mem.Allocator) ![]u32 {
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
    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);
    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)));
    b.ret();
    b.ifEnd(oob);
    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk3_base = b.addrOff(w_down_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const hdr_lane = b.and32(lx, b.constU32(0xFFFFFFFE));
    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_m_ok = b.uLt(a_lr, m_count);
    const a_gm = b.uadd(m_start, a_lr);
    const a_row_base = b.addr2D(act_base, a_gm, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);
    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk3_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_half_byte = b.umul(b_half, b.constU32(12));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);
    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));
    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));
    const t128 = b.shr32(kt, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK3_128_TILE_BYTES)));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(sub_in_tile, b.constU32(28)), b_half_byte));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(kt, k_dim));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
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
    emitTailLoad8F16(&b, act_base, a_m_ok, a_gm, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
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
    const lm = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_start, lm);
    b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
    return try b.finish();
}

pub fn buildInk2AttnDecode(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const shared_r = b.declareWorkgroupArray(tf32, 3 * D_REL);
    const shared_acc = b.declareWorkgroupArray(tf32, 3 * 4 * HEAD_DIM);
    const shared_m = b.declareWorkgroupArray(tf32, 3 * 4);
    const shared_l = b.declareWorkgroupArray(tf32, 3 * 4);
    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const split_out_base = b.loadSlot(5);
    const pos0 = b.loadSlotU32Lo(6);
    const ring = b.loadSlotU32Hi(6);
    const swa = b.loadSlotU32Lo(7);
    const num_splits = b.loadSlotU32Hi(7);
    const kvh = b.workgroupIdX();
    const sp = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(kvh, b.constU32(NUM_KV_HEADS)), b.uGe(sp, num_splits)));
    b.ret();
    b.ifEnd(oob);
    const pos = b.uadd(pos0, row);
    const kv_hi = b.uadd(pos, b.constU32(1));
    const use_sw = b.logicalAnd(b.uGt(swa, b.constU32(0)), b.uGt(kv_hi, swa));
    const kv_lo = b.select(tu32, use_sw, b.usub(kv_hi, swa), b.constU32(0));
    const total_kv = b.usub(kv_hi, kv_lo);
    const chunk_v = b.declVarInit(tu32, total_kv);
    const if_multi_split = b.ifBegin(b.uGt(num_splits, b.constU32(1)));
    b.storeVar(chunk_v, b.udiv32(b.usub(b.uadd(total_kv, num_splits), b.constU32(1)), num_splits));
    b.ifEnd(if_multi_split);
    const chunk = b.loadVar(chunk_v, tu32);
    const sp_off = b.umul(sp, chunk);
    const sp_lo = b.uadd(kv_lo, b.uMin(tu32, sp_off, total_kv));
    const sp_hi = b.uadd(kv_lo, b.uMin(tu32, b.uadd(sp_off, chunk), total_kv));
    const dim0 = b.shl32(lane, b.constU32(2));
    const h0 = b.umul(kvh, b.constU32(3));
    const row_h_base = b.umul(row, b.constU32(NUM_HEADS));
    // Fast uniform exit for empty splits (sp_lo >= sp_hi) writing exact sentinel (o=0, m=-1e30, l=0).
    const if_empty = b.ifBegin(b.uGe(sp_lo, sp_hi));
    const if_ew = b.ifBegin(b.uLt(wy, b.constU32(3)));
    const e_hq = b.uadd(h0, wy);
    const e_row = b.uadd(b.umul(b.uadd(row_h_base, e_hq), num_splits), sp);
    const e_addr = b.addr2D(split_out_base, e_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    b.storeV4F32A(b.addrF32(e_addr, dim0), b.constNull(tv4f32), 8);
    const if_el0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM)), b.constF32(-1e30));
    b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM + 1)), b.constF32(0.0));
    b.ifEnd(if_el0);
    b.ifEnd(if_ew);
    b.ret();
    b.ifEnd(if_empty);
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    // Pre-scale all 3 grouped Q heads into registers and stage their 3x16 relative vectors in LDS.
    var q_regs: [3][4]u32 = undefined;
    inline for (0..3) |qi| {
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const hq_dim_off = b.uadd(b.shl32(hq, b.constU32(7)), dim0);
        const q_v2 = b.loadV2U32(b.addr2D(q_base, row, b.constU32(NUM_HEADS * HEAD_DIM), hq_dim_off, 1));
        const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
        const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
        q_regs[qi][0] = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
        q_regs[qi][1] = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
        q_regs[qi][2] = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
        q_regs[qi][3] = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);
    }
    const if_sr = b.ifBegin(b.logicalAnd(b.uLt(wy, b.constU32(3)), b.uLt(lane, b.constU32(D_REL))));
    const r_lds_idx = b.uadd(b.shl32(wy, b.constU32(4)), lane);
    var if_hr = b.ifBegin(has_rel_tbl);
    const r_off = b.uadd(b.shl32(b.uadd(h0, wy), b.constU32(4)), lane);
    b.storeWorkgroup(shared_r, r_lds_idx, b.loadF16AsF32(b.addr2D(r_base, row, b.constU32(NUM_HEADS * D_REL), r_off, 1)));
    b.elseBegin(&if_hr);
    b.storeWorkgroup(shared_r, r_lds_idx, b.constF32(0.0));
    b.ifEnd(if_hr);
    b.ifEnd(if_sr);
    b.workgroupBarrier();
    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const lane_base_off = b.addU64(b.shlU64(kvh_base_elems, 1), b.shlU64(b.u32ToU64(dim0), 1));
    const k_lane_base = b.addrOff(k_cache_base, lane_base_off);
    const v_lane_base = b.addrOff(v_cache_base, lane_base_off);
    var acc_vars: [3][4]u32 = undefined;
    var m_vars: [3]u32 = undefined;
    var l_vars: [3]u32 = undefined;
    var bias_lane_vars: [3]u32 = undefined;
    inline for (0..3) |qi| {
        inline for (0..4) |ci| {
            acc_vars[qi][ci] = b.declVarInit(tf32, b.constF32(0.0));
        }
        m_vars[qi] = b.declVarInit(tf32, b.constF32(-1e30));
        l_vars[qi] = b.declVarInit(tf32, b.constF32(0.0));
        bias_lane_vars[qi] = b.declVar(tf32);
    }
    const sp_len = b.usub(sp_hi, sp_lo);
    const sub_chunk = b.uMin(tu32, b.constU32(32), b.shr32(b.uadd(sp_len, b.constU32(3)), b.constU32(2)));
    const wave_stride = b.shl32(sub_chunk, b.constU32(2));
    const k0_init = b.uadd(sp_lo, b.umul(wy, sub_chunk));
    const step_v = b.declVar(tu32);
    const slot_v = b.declVar(tu32);
    const k0_v = b.declVarInit(tu32, k0_init);
    const k0_mod_v = b.declVarInit(tu32, k0_init);
    const if_k0_wrap = b.ifBegin(b.uGe(k0_init, ring));
    b.storeVar(k0_mod_v, b.umod32(k0_init, ring));
    b.ifEnd(if_k0_wrap);
    const stride_mod_v = b.declVarInit(tu32, wave_stride);
    const if_stride_wrap = b.ifBegin(b.uGe(wave_stride, ring));
    b.storeVar(stride_mod_v, b.umod32(wave_stride, ring));
    b.ifEnd(if_stride_wrap);
    const stride_mod = b.loadVar(stride_mod_v, tu32);
    // Process balanced sub_chunk-key tiles per wave (stride 4*sub_chunk <= 128) with zero OpUMod inside loops.
    const lp_tile = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    b.loopCond(lp_tile, b.uLt(k0, sp_hi));
    const tile_end = b.uMin(tu32, b.uadd(k0, sub_chunk), sp_hi);
    const tile_len = b.usub(tile_end, k0);
    const min_dist = b.usub(pos, b.usub(tile_end, b.constU32(1)));
    inline for (0..3) |qi| {
        b.storeVar(bias_lane_vars[qi], b.constF32(0.0));
    }
    const if_tile_rel = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(min_dist, b.constU32(REL_EXTENT))));
    const kp_l = b.uadd(k0, lane);
    const if_in_tile = b.ifBegin(b.uLt(kp_l, tile_end));
    const dist_l = b.usub(pos, kp_l);
    const if_in_ext = b.ifBegin(b.uLt(dist_l, b.constU32(REL_EXTENT)));
    const rb_row = b.addr2D(rel_bias_base, dist_l, b.constU32(D_REL), b.constU32(0), 1);
    const rb_lo = b.loadV4U32(rb_row);
    const rb_hi = b.loadV4U32(b.addrOff(rb_row, b.constU64(16)));
    var rb_vals: [D_REL]u32 = undefined;
    inline for (0..4) |wi| {
        const p_lo = b.unpackF16Pair(b.compositeExtract(tu32, rb_lo, @intCast(wi)));
        rb_vals[wi * 2] = b.compositeExtract(tf32, p_lo, 0);
        rb_vals[wi * 2 + 1] = b.compositeExtract(tf32, p_lo, 1);
    }
    inline for (0..4) |wi| {
        const p_hi = b.unpackF16Pair(b.compositeExtract(tu32, rb_hi, @intCast(wi)));
        rb_vals[8 + wi * 2] = b.compositeExtract(tf32, p_hi, 0);
        rb_vals[8 + wi * 2 + 1] = b.compositeExtract(tf32, p_hi, 1);
    }
    inline for (0..3) |qi| {
        var rb_dot = b.constF32(0.0);
        inline for (0..D_REL) |ri| {
            rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(qi * D_REL + ri))), rb_vals[ri], rb_dot);
        }
        b.storeVar(bias_lane_vars[qi], rb_dot);
    }
    b.ifEnd(if_in_ext);
    b.ifEnd(if_in_tile);
    b.ifEnd(if_tile_rel);
    var bias_lane: [3]u32 = undefined;
    inline for (0..3) |qi| {
        bias_lane[qi] = b.loadVar(bias_lane_vars[qi], tf32);
    }
    b.storeVar(slot_v, b.loadVar(k0_mod_v, tu32));
    b.storeVar(step_v, b.constU32(0));
    const lp_step = b.loopBegin();
    const step = b.loadVar(step_v, tu32);
    b.loopCond(lp_step, b.uLt(step, tile_len));
    const slot = b.loadVar(slot_v, tu32);
    const slot_byte_off = b.shlU64(b.u32ToU64(slot), 8);
    const k_v2 = b.loadV2U32(b.addrOff(k_lane_base, slot_byte_off));
    const v_v2 = b.loadV2U32(b.addrOff(v_lane_base, slot_byte_off));
    const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
    const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
    const k_s = [4]u32{
        b.compositeExtract(tf32, k_p0, 0),
        b.compositeExtract(tf32, k_p0, 1),
        b.compositeExtract(tf32, k_p1, 0),
        b.compositeExtract(tf32, k_p1, 1),
    };
    const v_p0 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 0));
    const v_p1 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 1));
    const v_s = [4]u32{
        b.compositeExtract(tf32, v_p0, 0),
        b.compositeExtract(tf32, v_p0, 1),
        b.compositeExtract(tf32, v_p1, 0),
        b.compositeExtract(tf32, v_p1, 1),
    };
    inline for (0..3) |qi| {
        var dot_p = b.fmul(q_regs[qi][0], k_s[0]);
        dot_p = b.fma(q_regs[qi][1], k_s[1], dot_p);
        dot_p = b.fma(q_regs[qi][2], k_s[2], dot_p);
        dot_p = b.fma(q_regs[qi][3], k_s[3], dot_p);
        const bias_step = b.subgroupShuffle(tf32, bias_lane[qi], step);
        const s2 = b.fmul(b.fadd(reduceWave32(&b, dot_p), bias_step), log2e);
        const cur_m = b.loadVar(m_vars[qi], tf32);
        const cur_l = b.loadVar(l_vars[qi], tf32);
        const has_prev = b.fGt(cur_l, b.constF32(0.0));
        const new_m = b.select(tf32, has_prev, b.fMax(cur_m, s2), s2);
        const a_exp = b.select(tf32, has_prev, b.fsub(cur_m, new_m), b.constF32(0.0));
        const p_exp = b.select(tf32, has_prev, b.fsub(s2, new_m), b.constF32(0.0));
        const alpha = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
        const prob = b.select(tf32, has_prev, b.exp2(p_exp), b.constF32(1.0));
        b.storeVar(m_vars[qi], new_m);
        b.storeVar(l_vars[qi], b.fma(cur_l, alpha, prob));
        inline for (0..4) |ci| {
            b.storeVar(acc_vars[qi][ci], b.fma(b.loadVar(acc_vars[qi][ci], tf32), alpha, b.fmul(prob, v_s[ci])));
        }
    }
    b.loopContinue(lp_step);
    const slot_next = b.uadd(b.loadVar(slot_v, tu32), b.constU32(1));
    b.storeVar(slot_v, b.select(tu32, b.uGe(slot_next, ring), b.constU32(0), slot_next));
    b.storeVar(step_v, b.uadd(b.loadVar(step_v, tu32), b.constU32(1)));
    b.loopEnd(lp_step);
    b.loopContinue(lp_tile);
    const k0_mod_next = b.uadd(b.loadVar(k0_mod_v, tu32), stride_mod);
    b.storeVar(k0_mod_v, b.select(tu32, b.uGe(k0_mod_next, ring), b.usub(k0_mod_next, ring), k0_mod_next));
    b.storeVar(k0_v, b.uadd(b.loadVar(k0_v, tu32), wave_stride));
    b.loopEnd(lp_tile);
    // Stage all 4 waves' partials in LDS and merge all 3 Q heads in parallel across waves 0..2.
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..3) |qi| {
        const m_idx = if (qi == 0) wy else b.uadd(b.constU32(@intCast(qi * 4)), wy);
        b.storeWorkgroup(shared_m, m_idx, b.loadVar(m_vars[qi], tf32));
        b.storeWorkgroup(shared_l, m_idx, b.loadVar(l_vars[qi], tf32));
    }
    b.ifEnd(if_l0);
    const wy_acc_off = b.shl32(wy, b.constU32(7));
    inline for (0..3) |qi| {
        const qi_off = b.uadd(b.constU32(@intCast(qi * 4 * HEAD_DIM)), wy_acc_off);
        inline for (0..4) |ci| {
            const idx = b.uadd(b.uadd(qi_off, b.constU32(@intCast(ci * 32))), lane);
            b.storeWorkgroup(shared_acc, idx, b.loadVar(acc_vars[qi][ci], tf32));
        }
    }
    b.workgroupBarrier();
    const if_merge = b.ifBegin(b.uLt(wy, b.constU32(3)));
    const hq_out = b.uadd(h0, wy);
    const qi_m_base = b.shl32(wy, b.constU32(2));
    const qi_acc_base = b.shl32(wy, b.constU32(9));
    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-1e30);
    var any_l = b.constBool(false);
    inline for (0..4) |s| {
        const m_idx = if (s == 0) qi_m_base else b.uadd(qi_m_base, b.constU32(@intCast(s)));
        ms[s] = b.loadWorkgroup(shared_m, m_idx);
        ls[s] = b.loadWorkgroup(shared_l, m_idx);
        const pos_s = b.fGt(ls[s], b.constF32(0.0));
        gm = b.select(tf32, pos_s, b.select(tf32, any_l, b.fMax(gm, ms[s]), ms[s]), gm);
        any_l = b.logicalOr(any_l, pos_s);
    }
    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_s = b.fGt(ls[s], b.constF32(0.0));
        const w_exp = b.select(tf32, pos_s, b.fsub(ms[s], gm), b.constF32(0.0));
        ws[s] = b.select(tf32, pos_s, b.exp2(w_exp), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    var out_s: [4]u32 = undefined;
    inline for (0..4) |ci| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.uadd(qi_acc_base, b.constU32(@intCast(ci * 32))), lane)), ws[0]);
        inline for (1..4) |s| {
            const idx_s = b.uadd(b.uadd(qi_acc_base, b.constU32(@intCast(s * HEAD_DIM + ci * 32))), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, idx_s), ws[s], o);
        }
        out_s[ci] = o;
    }
    const out_row = b.uadd(b.umul(b.uadd(row_h_base, hq_out), num_splits), sp);
    const out_row_addr = b.addr2D(split_out_base, out_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    b.storeV4F32A(b.addrF32(out_row_addr, dim0), b.compositeConstruct(tv4f32, &out_s), 8);
    const if_ml0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(out_row_addr, b.constU32(HEAD_DIM)), gm);
    b.storeF32(b.addrF32(out_row_addr, b.constU32(HEAD_DIM + 1)), gl);
    b.ifEnd(if_ml0);
    b.ifEnd(if_merge);
    return try b.finish();
}
