//! kernels math implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_math.zig");
const FWHT_BLOCK_SIZE = module_owner.FWHT_BLOCK_SIZE;
const WmmaBMode = module_owner.WmmaBMode;
const divByGroupSize = module_owner.divByGroupSize;
const emitTailLoad8Bf16ToF16 = module_owner.emitTailLoad8Bf16ToF16;
const emitTailLoad8Elem = module_owner.emitTailLoad8Elem;
const emitZero8F16Lds = module_owner.emitZero8F16Lds;
const extractByteF32 = module_owner.extractByteF32;
const extractNibbleF32 = module_owner.extractNibbleF32;
const loadScaleOrBias = module_owner.loadScaleOrBias;
const reduceWave32 = module_owner.reduceWave32;
const sumV4 = module_owner.sumV4;
pub fn emitWmmaGemm(a: std.mem.Allocator, comptime mode: WmmaBMode, group_size: u32, scale_is_bf16: bool) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const is_bf16_native = (mode == .bf16_native_nt);
    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const elem_ty = if (is_bf16_native) b.typeBf16() else b.typeF16();
    const vec2_ty = if (is_bf16_native) b.typeV2Bf16() else b.typeV2F16();
    const sa_stride: u32 = 40;
    const sb_stride: u32 = if (mode == .f16_nn) 72 else 40;
    const sb_elems: u32 = if (mode == .f16_nn) 32 * sb_stride else 64 * sb_stride;
    const shared_a = b.declareWorkgroupArray(elem_ty, 64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(elem_ty, sb_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);
    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);
    const is_quant = (mode == .q4_nt or mode == .q8_nt);
    const a_base = b.loadSlot(0);
    const b_base = b.loadSlot(1);
    const s_base = if (is_quant) b.loadSlot(2) else 0;
    const bi_base = if (is_quant) b.loadSlot(3) else 0;
    const c_base = b.loadSlot(if (is_quant) 4 else 2);
    const m_dim = b.loadSlotU32Lo(if (is_quant) 5 else 3);
    const n_dim = b.loadSlotU32Hi(if (is_quant) 5 else 3);
    const k_dim = b.loadSlotU32Lo(if (is_quant) 6 else 4);
    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const a_aligned16 = b.iEqual(b.bitAnd(tu64, a_base, b.constU64(15)), b.constU64(0));
    const b_aligned16 = b.iEqual(b.bitAnd(tu64, b_base, b.constU64(15)), b.constU64(0));
    const n_aligned8 = if (mode == .f16_nn) b.iEqual(b.and32(n_dim, b.constU32(7)), b.constU32(0)) else 0;
    const k_words = if (mode == .q4_nt) b.shr32(k_dim, b.constU32(3)) else if (mode == .q8_nt) b.shr32(k_dim, b.constU32(2)) else 0;
    const n_groups = if (is_quant) divByGroupSize(&b, k_dim, group_size) else 0;
    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc00_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc01_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc10_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc11_v = b.declVarInit(mat_c_ty, zero_mat);
    const tmp_elem = b.declVar(elem_ty);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    // Cooperative load A tile [64, 32] into shared_a[64][40]
    const row_base_a = b.shr32(tid, b.constU32(2));
    const col_a = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_gk0 = b.uadd(kt, col_a);
    const k_vec_ok = b.logicalAnd(k_aligned8, b.uLe(b.uadd(a_gk0, b.constU32(8)), k_dim));
    const a_k_ok = b.logicalAnd(a_aligned16, k_vec_ok);
    const b_k_ok = b.logicalAnd(b_aligned16, k_vec_ok);
    inline for (0..2) |p| {
        const lr = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
        const gm = b.uadd(wg_m0, lr);
        const lds_base = b.uadd(b.umul(lr, b.constU32(sa_stride)), col_a);
        const gm_ok = b.uLt(gm, m_dim);
        var a_if = b.ifBegin(b.logicalAnd(gm_ok, a_k_ok));
        const av = b.loadV4U32(b.addr2D(a_base, gm, k_dim, a_gk0, 1));
        inline for (0..4) |wi| {
            const pair = b.bitcast(vec2_ty, b.compositeExtract(tu32, av, wi));
            b.storeWorkgroup(shared_a, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(elem_ty, pair, 0));
            b.storeWorkgroup(shared_a, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(elem_ty, pair, 1));
        }
        b.elseBegin(&a_if);
        emitTailLoad8Elem(&b, is_bf16_native, a_base, gm_ok, gm, k_dim, a_gk0, k_dim, shared_a, lds_base, tmp_elem);
        b.ifEnd(a_if);
    }
    // Cooperative load B tile into shared_b with zero LDS transpose
    if (mode == .f16_nn) {
        const bk_base = b.shr32(tid, b.constU32(3));
        const bn_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
        const b_gn0 = b.uadd(wg_n0, bn_col);
        const b_n_ok = b.logicalAnd(b_aligned16, b.logicalAnd(n_aligned8, b.uLe(b.uadd(b_gn0, b.constU32(8)), n_dim)));
        inline for (0..2) |p| {
            const lk = if (p == 0) bk_base else b.uadd(bk_base, b.constU32(16));
            const gk = b.uadd(kt, lk);
            const lds_base = b.uadd(b.umul(lk, b.constU32(sb_stride)), bn_col);
            const gk_ok = b.uLt(gk, k_dim);
            var b_if = b.ifBegin(b.logicalAnd(gk_ok, b_n_ok));
            const bv = b.loadV4U32(b.addr2D(b_base, gk, n_dim, b_gn0, 1));
            inline for (0..4) |wi| {
                const pair = b.bitcast(vec2_ty, b.compositeExtract(tu32, bv, wi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(elem_ty, pair, 0));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(elem_ty, pair, 1));
            }
            b.elseBegin(&b_if);
            emitTailLoad8Elem(&b, false, b_base, gk_ok, gk, n_dim, b_gn0, n_dim, shared_b, lds_base, tmp_elem);
            b.ifEnd(b_if);
        }
    } else if (mode == .f16_nt or mode == .bf16_native_nt) {
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            const gn_ok = b.uLt(gn, n_dim);
            var b_if = b.ifBegin(b.logicalAnd(gn_ok, b_k_ok));
            const bv = b.loadV4U32(b.addr2D(b_base, gn, k_dim, a_gk0, 1));
            inline for (0..4) |wi| {
                const pair = b.bitcast(vec2_ty, b.compositeExtract(tu32, bv, wi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(elem_ty, pair, 0));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(elem_ty, pair, 1));
            }
            b.elseBegin(&b_if);
            emitTailLoad8Elem(&b, is_bf16_native, b_base, gn_ok, gn, k_dim, a_gk0, k_dim, shared_b, lds_base, tmp_elem);
            b.ifEnd(b_if);
        }
    } else if (mode == .bf16_nt) {
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            const gn_ok = b.uLt(gn, n_dim);
            var b_if = b.ifBegin(b.logicalAnd(gn_ok, b_k_ok));
            const bv = b.loadV4U32(b.addr2D(b_base, gn, k_dim, a_gk0, 1));
            inline for (0..4) |wi| {
                const w = b.compositeExtract(tu32, bv, wi);
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2)), b.fConvert(elem_ty, b.bf16FromU32Lo(w)));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.fConvert(elem_ty, b.bf16FromU32Hi(w)));
            }
            b.elseBegin(&b_if);
            emitTailLoad8Bf16ToF16(&b, b_base, gn_ok, gn, k_dim, a_gk0, k_dim, shared_b, lds_base, tmp_elem);
            b.ifEnd(b_if);
        }
    } else if (mode == .q4_nt) {
        const w_col = b.shr32(a_gk0, b.constU32(3));
        const g_idx = divByGroupSize(&b, a_gk0, group_size);
        const k_ok = b.uLt(a_gk0, k_dim);
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            var b_if = b.ifBegin(b.logicalAnd(b.uLt(gn, n_dim), k_ok));
            const word = b.loadU32(b.addr2D(b_base, gn, k_words, w_col, 2));
            const sc = loadScaleOrBias(&b, b.addr2D(s_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addr2D(bi_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            inline for (0..8) |i| {
                const v = b.fConvert(elem_ty, b.fma(extractNibbleF32(&b, word, i), sc, bi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(i)), v);
            }
            b.elseBegin(&b_if);
            emitZero8F16Lds(&b, shared_b, lds_base);
            b.ifEnd(b_if);
        }
    } else if (mode == .q8_nt) {
        const w_col = b.shr32(a_gk0, b.constU32(2));
        const g_idx = divByGroupSize(&b, a_gk0, group_size);
        const k_ok = b.uLt(a_gk0, k_dim);
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            var b_if = b.ifBegin(b.logicalAnd(b.uLt(gn, n_dim), k_ok));
            const w0 = b.loadU32(b.addr2D(b_base, gn, k_words, w_col, 2));
            const w1 = b.loadU32(b.addr2D(b_base, gn, k_words, b.uadd(w_col, b.constU32(1)), 2));
            const sc = loadScaleOrBias(&b, b.addr2D(s_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addr2D(bi_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            inline for (0..4) |i| {
                const v0 = b.fConvert(elem_ty, b.fma(extractByteF32(&b, w0, i), sc, bi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(i)), v0);
                const v1 = b.fConvert(elem_ty, b.fma(extractByteF32(&b, w1, i), sc, bi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(i + 4)), v1);
            }
            b.elseBegin(&b_if);
            emitZero8F16Lds(&b, shared_b, lds_base);
            b.ifEnd(b_if);
        }
    }
    b.workgroupBarrier();
    // Two 16x16x16 WMMA K-steps per barrier (8 WMMAs/barrier per wave)
    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b_layout: u32 = if (mode == .f16_nn) spv.CoopMatLayout.row_major else spv.CoopMatLayout.col_major;
    inline for (0..2) |ks| {
        const k_off: u32 = ks * 16;
        const a0_idx = if (k_off == 0) a0_row else b.uadd(a0_row, b.constU32(k_off));
        const a1_idx = if (k_off == 0) a1_row else b.uadd(a1_row, b.constU32(k_off));
        const b0_idx = if (mode == .f16_nn)
            (if (k_off == 0) wn_off else b.uadd(wn_off, b.constU32(k_off * sb_stride)))
        else
            b.uadd(b.umul(wn_off, b.constU32(sb_stride)), b.constU32(k_off));
        const b1_idx = if (mode == .f16_nn)
            b.uadd(b0_idx, b.constU32(16))
        else
            b.uadd(b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride)), b.constU32(k_off));
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b0_idx), b.constU32(sb_stride), b_layout);
        b.storeVar(acc00_v, b.coopMatMulAdd(mat_c_ty, ma0, mb0, b.loadVar(acc00_v, mat_c_ty), spv.CoopMatOperands.none));
        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b1_idx), b.constU32(sb_stride), b_layout);
        b.storeVar(acc01_v, b.coopMatMulAdd(mat_c_ty, ma0, mb1, b.loadVar(acc01_v, mat_c_ty), spv.CoopMatOperands.none));
        const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        b.storeVar(acc11_v, b.coopMatMulAdd(mat_c_ty, ma1, mb1, b.loadVar(acc11_v, mat_c_ty), spv.CoopMatOperands.none));
        b.storeVar(acc10_v, b.coopMatMulAdd(mat_c_ty, ma1, mb0, b.loadVar(acc10_v, mat_c_ty), spv.CoopMatOperands.none));
    }
    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(32)));
    b.loopEnd(lp);
    // Compact 4-tile bounds-checked LDS epilogue
    const ep_lane = b.localIdX();
    const ep_wave = b.localIdY();
    const ep_wm = b.shl32(b.shr32(ep_wave, b.constU32(1)), b.constU32(5));
    const ep_wn = b.shl32(b.and32(ep_wave, b.constU32(1)), b.constU32(5));
    const c_lds_base = b.shl32(ep_wave, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const tile_accs = [4]u32{ acc00_v, acc01_v, acc10_v, acc11_v };
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };
    inline for (0..4) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(tile_accs[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();
        const base_m = b.uadd(b.uadd(wg_m0, ep_wm), b.constU32(tile_dm[ti]));
        const base_n = b.uadd(b.uadd(wg_n0, ep_wn), b.constU32(tile_dn[ti]));
        b.storeVar(tail_i, b.constU32(0));
        const lp_ep = b.loopBegin();
        const s = b.loadVar(tail_i, tu32);
        b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
        const elem = b.uadd(b.shl32(s, b.constU32(5)), ep_lane);
        const gm = b.uadd(base_m, b.shr32(elem, b.constU32(4)));
        const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
        b.storeF32(b.addr2D(c_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
        b.ifEnd(in_c);
        b.loopContinue(lp_ep);
        b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);
        if (ti < 3) b.workgroupBarrier();
    }
    return try b.finish();
}

pub fn buildGemmWmmaF16NN(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .f16_nn, 0, false);
}

pub fn buildGemmWmmaF16NT(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .f16_nt, 0, false);
}

pub fn buildGemmWmmaF16(a: std.mem.Allocator) ![]u32 {
    return buildGemmWmmaF16NT(a);
}

pub fn buildGemmWmmaQ4(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    return emitWmmaGemm(a, .q4_nt, group_size, scale_is_bf16);
}

pub fn buildGemmWmmaQ8(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    return emitWmmaGemm(a, .q8_nt, group_size, scale_is_bf16);
}

pub fn buildGemmWmmaBf16(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .bf16_nt, 0, false);
}

pub fn buildGemmWmmaBf16Native(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .bf16_native_nt, 0, false);
}

pub fn buildGemmSimdF16(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 16, 16, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sa_stride: u32 = 17;
    const sb_stride: u32 = 65;
    const shared_a = b.declareWorkgroupArray(tf32, 64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf32, 16 * sb_stride);
    const a_base = b.loadSlot(0);
    const b_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const flags = b.loadSlotU32Hi(4);
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(4)), lx);
    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const b_is_trans = b.iNotEqual(b.and32(flags, b.constU32(1)), b.constU32(0));
    var acc: [4][4]u32 = undefined;
    inline for (0..4) |r| {
        inline for (0..4) |c| {
            acc[r][c] = b.declVarInit(tf32, b.constF32(0.0));
        }
    }
    const a_lr = b.shr32(tid, b.constU32(2));
    const a_lk0 = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(2));
    const a_gm = b.uadd(wg_m0, a_lr);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_lk0);
    const b_lk = b.shr32(tid, b.constU32(4));
    const b_ln0 = b.shl32(b.and32(tid, b.constU32(15)), b.constU32(2));
    const b_gn0 = b.uadd(wg_n0, b_ln0);
    const b_lds_base = b.uadd(b.umul(b_lk, b.constU32(sb_stride)), b_ln0);
    const bt_ln = b.shr32(tid, b.constU32(2));
    const bt_lk0 = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(2));
    const bt_gn = b.uadd(wg_n0, bt_ln);
    const th_m0 = b.shl32(ly, b.constU32(2));
    const th_n0 = b.shl32(lx, b.constU32(2));
    const tmp_f32 = b.declVar(tf32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));
    inline for (0..4) |i| {
        const gk = b.uadd(b.uadd(kt, a_lk0), b.constU32(i));
        b.storeVar(tmp_f32, b.constF32(0.0));
        const in_a = b.ifBegin(b.logicalAnd(b.uLt(a_gm, m_dim), b.uLt(gk, k_dim)));
        b.storeVar(tmp_f32, b.loadF16AsF32(b.addr2D(a_base, a_gm, k_dim, gk, 1)));
        b.ifEnd(in_a);
        b.storeWorkgroup(shared_a, b.uadd(a_lds_base, b.constU32(i)), b.loadVar(tmp_f32, tf32));
    }
    var bt_if = b.ifBegin(b_is_trans);
    inline for (0..4) |i| {
        const gk = b.uadd(b.uadd(kt, bt_lk0), b.constU32(i));
        b.storeVar(tmp_f32, b.constF32(0.0));
        const in_bt = b.ifBegin(b.logicalAnd(b.uLt(bt_gn, n_dim), b.uLt(gk, k_dim)));
        b.storeVar(tmp_f32, b.loadF16AsF32(b.addr2D(b_base, bt_gn, k_dim, gk, 1)));
        b.ifEnd(in_bt);
        const rr = b.uadd(bt_lk0, b.constU32(i));
        b.storeWorkgroup(shared_b, b.uadd(b.umul(rr, b.constU32(sb_stride)), bt_ln), b.loadVar(tmp_f32, tf32));
    }
    b.elseBegin(&bt_if);
    const b_gk = b.uadd(kt, b_lk);
    inline for (0..4) |i| {
        const gn = b.uadd(b_gn0, b.constU32(i));
        b.storeVar(tmp_f32, b.constF32(0.0));
        const in_b = b.ifBegin(b.logicalAnd(b.uLt(b_gk, k_dim), b.uLt(gn, n_dim)));
        b.storeVar(tmp_f32, b.loadF16AsF32(b.addr2D(b_base, b_gk, n_dim, gn, 1)));
        b.ifEnd(in_b);
        b.storeWorkgroup(shared_b, b.uadd(b_lds_base, b.constU32(i)), b.loadVar(tmp_f32, tf32));
    }
    b.ifEnd(bt_if);
    b.workgroupBarrier();
    const kk_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const kk = b.loadVar(kk_v, tu32);
    b.loopCond(lp_k, b.uLt(kk, b.constU32(16)));
    var av: [4]u32 = undefined;
    var bv: [4]u32 = undefined;
    inline for (0..4) |r| {
        const ar = b.uadd(th_m0, b.constU32(r));
        av[r] = b.loadWorkgroup(shared_a, b.uadd(b.umul(ar, b.constU32(sa_stride)), kk));
    }
    const b_row_off = b.umul(kk, b.constU32(sb_stride));
    inline for (0..4) |c| {
        const bc = b.uadd(th_n0, b.constU32(c));
        bv[c] = b.loadWorkgroup(shared_b, b.uadd(b_row_off, bc));
    }
    inline for (0..4) |r| {
        inline for (0..4) |c| {
            const cur = b.loadVar(acc[r][c], tf32);
            b.storeVar(acc[r][c], b.fma(av[r], bv[c], cur));
        }
    }
    b.loopContinue(lp_k);
    b.storeVar(kk_v, b.uadd(b.loadVar(kk_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);
    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(16)));
    b.loopEnd(lp);
    inline for (0..4) |r| {
        const gm = b.uadd(b.uadd(wg_m0, th_m0), b.constU32(r));
        inline for (0..4) |c| {
            const gn = b.uadd(b.uadd(wg_n0, th_n0), b.constU32(c));
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
            b.storeF32(b.addr2D(c_base, gm, n_dim, gn, 2), b.loadVar(acc[r][c], tf32));
            b.ifEnd(in_c);
        }
    }
    return try b.finish();
}

pub fn buildFwht128(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 64, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const lds = b.declareWorkgroupArray(tf32, FWHT_BLOCK_SIZE);
    const x_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const num_blocks = b.loadSlotU32Lo(2);
    const blk = b.workgroupIdX();
    const oob = b.ifBegin(b.uGe(blk, num_blocks));
    b.ret();
    b.ifEnd(oob);
    const tid = b.localIdX();
    const tid64 = b.uadd(tid, b.constU32(64));
    const blk_off = b.shl32(blk, b.constU32(7));
    b.storeWorkgroup(lds, tid, b.loadF32(b.addrF32(x_base, b.uadd(blk_off, tid))));
    b.storeWorkgroup(lds, tid64, b.loadF32(b.addrF32(x_base, b.uadd(blk_off, tid64))));
    b.workgroupBarrier();
    inline for (0..7) |stage| {
        const stride: u32 = @as(u32, 1) << stage;
        const mask: u32 = stride - 1;
        const block_idx = if (stage == 0) tid else b.shr32(tid, b.constU32(stage));
        const off = if (stage == 0) b.constU32(0) else b.and32(tid, b.constU32(mask));
        const idx0 = b.uadd(b.shl32(block_idx, b.constU32(stage + 1)), off);
        const idx1 = b.uadd(idx0, b.constU32(stride));
        const u = b.loadWorkgroup(lds, idx0);
        const v = b.loadWorkgroup(lds, idx1);
        b.storeWorkgroup(lds, idx0, b.fadd(u, v));
        b.storeWorkgroup(lds, idx1, b.fsub(u, v));
        b.workgroupBarrier();
    }
    const inv_sqrt_128 = b.constF32(0.08838834764831845);
    const y0 = b.fmul(b.loadWorkgroup(lds, tid), inv_sqrt_128);
    const y1 = b.fmul(b.loadWorkgroup(lds, tid64), inv_sqrt_128);
    b.storeF32(b.addrF32(out_base, b.uadd(blk_off, tid)), y0);
    b.storeF32(b.addrF32(out_base, b.uadd(blk_off, tid64)), y1);
    return try b.finish();
}

pub fn extractTfq3Bit(b: *spv.Builder, w0: u32, w1: u32, w2: u32, comptime i: u32) u32 {
    const tu32 = b.typeU32();
    const bit_pos: u32 = i * 3;
    const q_u32 = if (i < 10)
        (if (i == 0) b.and32(w0, b.constU32(7)) else b.bitFieldUExtract(tu32, w0, b.constU32(bit_pos), b.constU32(3)))
    else if (i == 10)
        b.or32(b.shr32(w0, b.constU32(30)), b.shl32(b.and32(w1, b.constU32(1)), b.constU32(2)))
    else if (i < 21)
        b.bitFieldUExtract(tu32, w1, b.constU32(bit_pos - 32), b.constU32(3))
    else if (i == 21)
        b.or32(b.shr32(w1, b.constU32(31)), b.shl32(b.and32(w2, b.constU32(3)), b.constU32(1)))
    else if (i == 31)
        b.shr32(w2, b.constU32(29))
    else
        b.bitFieldUExtract(tu32, w2, b.constU32(bit_pos - 64), b.constU32(3));
    return b.uToF(b.typeF32(), q_u32);
}

pub fn buildGemvTfq3(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const bi_base = b.loadSlot(3);
    const y_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);
    const n_blocks = b.shr32(k_dim, b.constU32(5));
    const row_words = b.umul(n_blocks, b.constU32(3));
    const w_row = b.addr2D(w_base, row, row_words, b.constU32(0), 2);
    const s_row = b.addr2D(s_base, row, n_blocks, b.constU32(0), 1);
    const bi_row = b.addr2D(bi_base, row, n_blocks, b.constU32(0), 1);
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const bi_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const b_idx = b.loadVar(bi_v, tu32);
    b.loopCond(lp, b.uLt(b_idx, n_blocks));
    const w_off = b.umul(b_idx, b.constU32(3));
    const w0 = b.loadU32(b.addrU32(w_row, w_off));
    const w1 = b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(1))));
    const w2 = b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(2))));
    const sc = b.loadF16AsF32(b.addrF16(s_row, b_idx));
    const bi = b.loadF16AsF32(b.addrF16(bi_row, b_idx));
    const k0 = b.shl32(b_idx, b.constU32(5));
    var xv: [8]u32 = undefined;
    inline for (0..8) |vi| {
        xv[vi] = b.loadV4F32(b.addrF32(x_base, b.uadd(k0, b.constU32(vi * 4))));
    }
    var dq = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..8) |vi| {
        sx = b.fadd(sx, sumV4(&b, xv[vi]));
        inline for (0..4) |ci| {
            const elem_i = vi * 4 + ci;
            const xe = b.compositeExtract(tf32, xv[vi], ci);
            dq = b.fma(xe, extractTfq3Bit(&b, w0, w1, w2, elem_i), dq);
        }
    }
    b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));
    b.loopContinue(lp);
    b.storeVar(bi_v, b.uadd(b.loadVar(bi_v, tu32), b.constU32(32)));
    b.loopEnd(lp);
    const total = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), total);
    b.ifEnd(is_l0);
    return try b.finish();
}
