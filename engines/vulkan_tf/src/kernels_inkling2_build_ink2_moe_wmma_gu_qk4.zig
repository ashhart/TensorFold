//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const Builder = module_owner.Builder;
const LOGIT_CAP_F32 = module_owner.LOGIT_CAP_F32;
const MOE_WMMA_TILE_M = module_owner.MOE_WMMA_TILE_M;
const MOE_WMMA_TILE_N = module_owner.MOE_WMMA_TILE_N;
const QK4_128_HEADER_BYTES = module_owner.QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = module_owner.QK4_128_TILE_BYTES;
const QK4_256_HEADER_BYTES = module_owner.QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = module_owner.QK4_256_TILE_BYTES;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitSafeTanh = module_owner.emitSafeTanh;
const emitSitu = module_owner.emitSitu;
const emitStoreRegV4ToLdsF16 = module_owner.emitStoreRegV4ToLdsF16;
const emitTailLoad8F16 = module_owner.emitTailLoad8F16;
const extractNibbleF32 = module_owner.extractNibbleF32;
pub fn buildInk2MoeWmmaGuQk4(a: std.mem.Allocator) ![]u32 {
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
    const n_tiles_k = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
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
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_half_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(4)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);
    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));
    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));
    const t_col = b.shr32(kt, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(3));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_half_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt, b_col), k_dim));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);
    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_v4_v, b.loadV4U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);
    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, x_base, a_m_ok, a_tok, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);
    const sb_pair = b.unpackF16Pair(b.loadVar(b_hdr_v, tu32));
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    inline for (0..4) |wi| {
        const word = b.compositeExtract(tu32, b_v4, @intCast(wi));
        inline for (0..8) |ni| {
            const off: u32 = @intCast(wi * 8 + ni);
            const dst_idx = if (off == 0) b_lds_base else b.uadd(b_lds_base, b.constU32(off));
            const v = b.fConvert(tf16, b.fma(extractNibbleF32(&b, word, @intCast(ni)), sc, bi));
            b.storeWorkgroup(shared_b, dst_idx, v);
        }
    }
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

pub fn buildInk2SituToF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const gu_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const total_pairs = b.loadSlotU32Lo(2);
    const i_dim = b.loadSlotU32Hi(2);
    const gid = b.globalIdX();
    const total_elems = b.umul(total_pairs, i_dim);
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);
    const pair = b.udiv32(gid, i_dim);
    const col = b.umod32(gid, i_dim);
    const gu_stride = b.shl32(i_dim, b.constU32(1));
    const g = b.loadF32(b.addr2D(gu_base, pair, gu_stride, col, 2));
    const u = b.loadF32(b.addr2D(gu_base, pair, gu_stride, b.uadd(col, i_dim), 2));
    b.storeF32AsF16(b.addrF16(out_base, gid), emitSitu(&b, g, u));
    return try b.finish();
}

pub fn buildInk2MoeWmmaDownQk4_128(a: std.mem.Allocator) ![]u32 {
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
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_down_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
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
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_half_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_half, b.constU32(4)));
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
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK4_128_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_half_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt, b_col), k_dim));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);
    // QK4_128 tiles are 72B (8B aligned), so payload v4u32 uses explicit 8-byte alignment.
    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_v4_v, b.loadV4U32A(b.addrOff(tile_addr, pay_off), 8));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);
    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, act_base, a_m_ok, a_gm, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);
    const sb_pair = b.unpackF16Pair(b.loadVar(b_hdr_v, tu32));
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    inline for (0..4) |wi| {
        const word = b.compositeExtract(tu32, b_v4, @intCast(wi));
        inline for (0..8) |ni| {
            const off: u32 = @intCast(wi * 8 + ni);
            const dst_idx = if (off == 0) b_lds_base else b.uadd(b_lds_base, b.constU32(off));
            const v = b.fConvert(tf16, b.fma(extractNibbleF32(&b, word, @intCast(ni)), sc, bi));
            b.storeWorkgroup(shared_b, dst_idx, v);
        }
    }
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

pub fn emitInk2MoeUnbucketCombine(a: std.mem.Allocator, comptime in_f16: bool) ![]u32 {
    if (in_f16) {
        var b = Builder.init(a, VEC_WG_SIZE / 8, 1, 1);
        defer b.deinit();
        const tu32 = b.typeU32();
        const tf32 = b.typeF32();
        const tv2f32 = b.typeV2F32();
        const tv4f32 = b.typeV4F32();
        const down_base = b.loadSlot(0);
        const inv_pos_base = b.loadSlot(1);
        const route_w_base = b.loadSlot(2);
        const out_base = b.loadSlot(3);
        const rows = b.loadSlotU32Lo(4);
        const h_dim = b.loadSlotU32Hi(4);
        const topk = b.loadSlotU32Lo(5);
        const d0 = b.shl32(b.globalIdX(), b.constU32(3));
        const row = b.workgroupIdY();
        const oob = b.ifBegin(b.logicalOr(b.uGe(d0, h_dim), b.uGe(row, rows)));
        b.ret();
        b.ifEnd(oob);
        const base_k = b.umul(row, topk);
        const fast8_ok = b.logicalAnd(
            b.iEqual(topk, b.constU32(8)),
            b.logicalAnd(
                b.iEqual(b.and32(h_dim, b.constU32(7)), b.constU32(0)),
                b.uLe(b.uadd(d0, b.constU32(8)), h_dim),
            ),
        );
        var if_fast8 = b.ifBegin(fast8_ok);
        const inv_addr0 = b.addrU32(inv_pos_base, base_k);
        const pos03 = b.loadV4U32(inv_addr0);
        const pos47 = b.loadV4U32(b.addrOff(inv_addr0, b.constU64(16)));
        var pos: [8]u32 = undefined;
        inline for (0..8) |k| {
            pos[k] = b.compositeExtract(tu32, if (k < 4) pos03 else pos47, @intCast(k & 3));
        }
        const h_bytes = b.shlU64(b.u32ToU64(h_dim), 1);
        const down_d0 = b.addrF16(down_base, d0);
        var raw: [8]u32 = undefined;
        inline for (0..8) |k| {
            const row_off = b.mulU64(b.u32ToU64(pos[k]), h_bytes);
            raw[k] = b.loadV4U32(b.addU64(down_d0, row_off));
        }
        const rw_addr0 = b.addrF32(route_w_base, base_k);
        const wt03 = b.loadV4F32(rw_addr0);
        const wt47 = b.loadV4F32(b.addrOff(rw_addr0, b.constU64(16)));
        var wt: [8]u32 = undefined;
        inline for (0..8) |k| {
            wt[k] = b.compositeExtract(tf32, if (k < 4) wt03 else wt47, @intCast(k & 3));
        }
        var acc0 = b.constNull(tv2f32);
        var acc1 = b.constNull(tv2f32);
        var acc2 = b.constNull(tv2f32);
        var acc3 = b.constNull(tv2f32);
        inline for (0..8) |k| {
            const wtk = wt[k];
            const wt_v2 = b.compositeConstruct(tv2f32, &.{ wtk, wtk });
            acc0 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 0)), acc0);
            acc1 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 1)), acc1);
            acc2 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 2)), acc2);
            acc3 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 3)), acc3);
        }
        const acc_lo = b.compositeConstruct(tv4f32, &.{
            b.compositeExtract(tf32, acc0, 0),
            b.compositeExtract(tf32, acc0, 1),
            b.compositeExtract(tf32, acc1, 0),
            b.compositeExtract(tf32, acc1, 1),
        });
        const acc_hi = b.compositeConstruct(tv4f32, &.{
            b.compositeExtract(tf32, acc2, 0),
            b.compositeExtract(tf32, acc2, 1),
            b.compositeExtract(tf32, acc3, 0),
            b.compositeExtract(tf32, acc3, 1),
        });
        const out_row_base = b.addr2D(out_base, row, h_dim, b.constU32(0), 2);
        const out_addr0 = b.addrF32(out_row_base, d0);
        b.storeV4F32(out_addr0, acc_lo);
        b.storeV4F32(b.addrOff(out_addr0, b.constU64(16)), acc_hi);
        b.elseBegin(&if_fast8);
        const acc_s_v = b.declVar(tf32);
        const j_v = b.declVarInit(tu32, b.constU32(0));
        const k_v = b.declVar(tu32);
        const rem = b.uMin(tu32, b.constU32(8), b.usub(h_dim, d0));
        const lp_j = b.loopBegin();
        const j = b.loadVar(j_v, tu32);
        b.loopCond(lp_j, b.uLt(j, rem));
        const dj = b.uadd(d0, j);
        b.storeVar(acc_s_v, b.constF32(0.0));
        b.storeVar(k_v, b.constU32(0));
        const lp_ks = b.loopBegin();
        const ks = b.loadVar(k_v, tu32);
        b.loopCond(lp_ks, b.uLt(ks, topk));
        const idx_s = b.uadd(base_k, ks);
        const pos_s = b.loadU32(b.addrU32(inv_pos_base, idx_s));
        const wt_s = b.loadF32(b.addrF32(route_w_base, idx_s));
        const val_s = b.loadF16AsF32(b.addr2D(down_base, pos_s, h_dim, dj, 1));
        b.storeVar(acc_s_v, b.fma(wt_s, val_s, b.loadVar(acc_s_v, tf32)));
        b.loopContinue(lp_ks);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
        b.loopEnd(lp_ks);
        b.storeF32(b.addr2D(out_base, row, h_dim, dj, 2), b.loadVar(acc_s_v, tf32));
        b.loopContinue(lp_j);
        b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
        b.loopEnd(lp_j);
        b.ifEnd(if_fast8);
        return try b.finish();
    }
    var b = Builder.init(a, VEC_WG_SIZE / 4, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const down_base = b.loadSlot(0);
    const inv_pos_base = b.loadSlot(1);
    const route_w_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const topk = b.loadSlotU32Lo(5);
    const d0 = b.shl32(b.globalIdX(), b.constU32(2));
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d0, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const base_k = b.umul(row, topk);
    const k_v = b.declVar(tu32);
    const vec_ok = b.uLe(b.uadd(d0, b.constU32(4)), h_dim);
    var if_vec4 = b.ifBegin(vec_ok);
    const acc4_v = b.declVarInit(tv4f32, b.constNull(tv4f32));
    b.storeVar(k_v, b.constU32(0));
    const lp4 = b.loopBegin();
    const k4 = b.loadVar(k_v, tu32);
    b.loopCond(lp4, b.uLt(k4, topk));
    const idx4 = b.uadd(base_k, k4);
    const pos4 = b.loadU32(b.addrU32(inv_pos_base, idx4));
    const wt4 = b.loadF32(b.addrF32(route_w_base, idx4));
    const wt_v4 = b.compositeConstruct(tv4f32, &.{ wt4, wt4, wt4, wt4 });
    const val_v4 = b.loadV4F32A(b.addr2D(down_base, pos4, h_dim, d0, 2), 4);
    b.storeVar(acc4_v, b.fmaT(tv4f32, wt_v4, val_v4, b.loadVar(acc4_v, tv4f32)));
    b.loopContinue(lp4);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp4);
    b.storeV4F32A(b.addr2D(out_base, row, h_dim, d0, 2), b.loadVar(acc4_v, tv4f32), 4);
    b.elseBegin(&if_vec4);
    const acc_s_v = b.declVar(tf32);
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const rem = b.uMin(tu32, b.constU32(4), b.usub(h_dim, d0));
    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const dj = b.uadd(d0, j);
    b.storeVar(acc_s_v, b.constF32(0.0));
    b.storeVar(k_v, b.constU32(0));
    const lp_ks = b.loopBegin();
    const ks = b.loadVar(k_v, tu32);
    b.loopCond(lp_ks, b.uLt(ks, topk));
    const idx_s = b.uadd(base_k, ks);
    const pos_s = b.loadU32(b.addrU32(inv_pos_base, idx_s));
    const wt_s = b.loadF32(b.addrF32(route_w_base, idx_s));
    const val_s = b.loadF32(b.addr2D(down_base, pos_s, h_dim, dj, 2));
    b.storeVar(acc_s_v, b.fma(wt_s, val_s, b.loadVar(acc_s_v, tf32)));
    b.loopContinue(lp_ks);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_ks);
    b.storeF32(b.addr2D(out_base, row, h_dim, dj, 2), b.loadVar(acc_s_v, tf32));
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_vec4);
    return try b.finish();
}

pub fn buildInk2MoeUnbucketCombine(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeUnbucketCombine(a, false);
}

pub fn buildInk2MoeUnbucketCombineF16(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeUnbucketCombine(a, true);
}

pub fn buildInk2AttnPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const p_base = b.loadSlot(0);
    const attn_base = b.loadSlot(1);
    const blocks_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const boundary = b.loadSlotU32Lo(5);
    const d = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const pv = b.loadF32(b.addr2D(p_base, row, h_dim, d, 2));
    const ac = b.loadF32(b.addr2D(attn_base, row, h_dim, d, 2));
    var if_bnd = b.ifBegin(b.iNotEqual(boundary, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, row, h_dim, d, 2), ac);
    const b_slot = b.usub(boundary, b.constU32(1));
    const blk_row = b.uadd(b.shl32(row, b.constU32(2)), b_slot);
    b.storeF32(b.addr2D(blocks_base, blk_row, h_dim, d, 2), pv);
    b.elseBegin(&if_bnd);
    b.storeF32(b.addr2D(out_base, row, h_dim, d, 2), b.fadd(pv, ac));
    b.ifEnd(if_bnd);
    return try b.finish();
}

pub fn buildInk2MlpPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const partial_base = b.loadSlot(0);
    const mlp_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const total_elems = b.loadSlotU32Lo(3);
    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);
    const pv = b.loadF32(b.addrF32(partial_base, gid));
    const mv = b.loadF32(b.addrF32(mlp_base, gid));
    b.storeF32(b.addrF32(out_base, gid), b.fadd(pv, mv));
    return try b.finish();
}

pub fn buildInk2Softcap(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const logits_base = b.loadSlot(0);
    const count = b.loadSlotU32Lo(1);
    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);
    const addr = b.addrF32(logits_base, gid);
    const x = b.loadF32(addr);
    const scaled = b.fdiv(x, b.constF32(LOGIT_CAP_F32));
    b.storeF32(addr, b.fmul(b.constF32(LOGIT_CAP_F32), emitSafeTanh(&b, scaled)));
    return try b.finish();
}
