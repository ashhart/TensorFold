//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const argmaxWave32 = @import("kernels_inkling2_argmax_wave32.zig").argmaxWave32;
const ARGMAX_STAGE0_GROUPS = module_owner.ARGMAX_STAGE0_GROUPS;
const ATTN_PREFILL_BM64 = module_owner.ATTN_PREFILL_BM64;
const ATTN_PREFILL_OUT_F16_BIT = module_owner.ATTN_PREFILL_OUT_F16_BIT;
const Builder = module_owner.Builder;
const D_REL = module_owner.D_REL;
const HEAD_DIM = module_owner.HEAD_DIM;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const NUM_HEADS = module_owner.NUM_HEADS;
const NUM_KV_HEADS = module_owner.NUM_KV_HEADS;
const QGRS_GATE_OFF = module_owner.QGRS_GATE_OFF;
const QGRS_SINK_OFF = module_owner.QGRS_SINK_OFF;
const QGRS_STRIDE = module_owner.QGRS_STRIDE;
const REL_EXTENT = module_owner.REL_EXTENT;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitSigmoid = module_owner.emitSigmoid;
const loopCondDontUnroll = module_owner.loopCondDontUnroll;
pub fn buildInk2AttnPrefillWmmaBm64(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();
    const kv_stride_v4: u32 = 17;
    const shared_k_v4 = b.declareWorkgroupArray(tv4u32, 16 * kv_stride_v4);
    const shared_v_v4 = b.declareWorkgroupArray(tv4u32, 16 * kv_stride_v4);
    const shared_p_v4 = b.declareWorkgroupArray(tv4u32, 4 * 32);
    const shared_r_v4 = b.declareWorkgroupArray(tv4u32, 64 * 2);
    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);
    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const qgrs_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const pos0 = b.loadSlotU32Hi(7);
    const ring = b.loadSlotU32Lo(8);
    const raw_win = b.loadSlotU32Hi(8);
    const window = b.and32(raw_win, b.constU32(0x7FFFFFFF));
    const out_is_f16 = b.iNotEqual(b.and32(raw_win, b.constU32(ATTN_PREFILL_OUT_F16_BIT)), b.constU32(0));
    const h = b.workgroupIdX();
    const q0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(NUM_HEADS)), b.uGe(q0, rows)));
    b.ret();
    b.ifEnd(oob);
    const q_count = b.uMin(tu32, b.constU32(ATTN_PREFILL_BM64), b.usub(rows, q0));
    const kvh = b.udiv32(h, b.constU32(NUM_HEADS / NUM_KV_HEADS));
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);
    const scale_log2e = b.constF32(INV_SQRT_HEAD_DIM_F32 * LOG2E_F32);
    const pos_first = b.uadd(pos0, q0);
    const kv_hi_first = b.uadd(pos_first, b.constU32(1));
    const use_sw_first = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_first, window));
    const kv_lo_min = b.select(tu32, use_sw_first, b.usub(kv_hi_first, window), b.constU32(0));
    const kv_hi_max = b.uadd(pos_first, q_count);
    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const k_head_base = b.addrOff(k_cache_base, b.shlU64(kvh_base_elems, 1));
    const v_head_base = b.addrOff(v_cache_base, b.shlU64(kvh_base_elems, 1));
    const qm_row0 = b.shl32(ly, b.constU32(4));
    const q_local = b.and32(lx, b.constU32(15));
    const half = b.shr32(lx, b.constU32(4));
    const qr_me = b.uadd(qm_row0, q_local);
    const qr_ok = b.uLt(qr_me, q_count);
    const pos_q = b.uadd(pos_first, qr_me);
    const kv_hi_q = b.uadd(pos_q, b.constU32(1));
    const use_sw_q = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_q, window));
    const kv_lo_q = b.select(tu32, use_sw_q, b.usub(kv_hi_q, window), b.constU32(0));
    const p_wave = b.shl32(ly, b.constU32(5));
    const p_col_v4 = b.shr32(q_local, b.constU32(3));
    const is_p_writer = b.iEqual(b.and32(q_local, b.constU32(7)), b.constU32(0));
    var q_reg_v: [8]u32 = undefined;
    var o_acc_v: [8]u32 = undefined;
    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    inline for (0..8) |di| {
        q_reg_v[di] = b.declVar(mat_b_ty);
        o_acc_v[di] = b.declVarInit(mat_c_ty, zero_mat);
    }
    const s_acc_v = b.declVar(mat_c_ty);
    const m_v = b.declVarInit(tf32, b.constF32(-1e30));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const tmp_v4_v = b.declVar(tv4u32);
    const tmp_f32_v = b.declVar(tf32);
    // Phase 1: Stage Q[0..63] into q_reg[0..7] (Q^T as mat_b_ty) in two 32-row passes reusing shared_k/shared_v, plus R[0..63] into shared_r_v4.
    const ld_row = b.shr32(tid, b.constU32(4));
    const ld_col_v4 = b.and32(tid, b.constU32(15));
    const h_col_off = b.uadd(b.shl32(h, b.constU32(7)), b.shl32(ld_col_v4, b.constU32(3)));
    const lds_r0 = b.uadd(b.umul(ld_row, b.constU32(kv_stride_v4)), ld_col_v4);
    const lds_r1 = b.uadd(lds_r0, b.constU32(8 * kv_stride_v4));
    inline for (0..2) |pass_i| {
        const base_r: u32 = @intCast(pass_i * 32);
        inline for (0..2) |half_q| {
            const sub_off: u32 = @intCast(half_q * 8);
            const r_k = b.uadd(ld_row, b.constU32(base_r + sub_off));
            const r_v = b.uadd(ld_row, b.constU32(base_r + 16 + sub_off));
            const dst = if (half_q == 0) lds_r0 else lds_r1;
            var if_qk = b.ifBegin(b.uLt(r_k, q_count));
            b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(q_base, b.uadd(q0, r_k), b.constU32(NUM_HEADS * HEAD_DIM), h_col_off, 1)));
            b.elseBegin(&if_qk);
            b.storeVar(tmp_v4_v, b.constNull(tv4u32));
            b.ifEnd(if_qk);
            b.storeWorkgroup(shared_k_v4, dst, b.loadVar(tmp_v4_v, tv4u32));
            var if_qv = b.ifBegin(b.uLt(r_v, q_count));
            b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(q_base, b.uadd(q0, r_v), b.constU32(NUM_HEADS * HEAD_DIM), h_col_off, 1)));
            b.elseBegin(&if_qv);
            b.storeVar(tmp_v4_v, b.constNull(tv4u32));
            b.ifEnd(if_qv);
            b.storeWorkgroup(shared_v_v4, dst, b.loadVar(tmp_v4_v, tv4u32));
        }
        if (pass_i == 0) {
            const rr = b.shr32(tid, b.constU32(1));
            const rh = b.and32(tid, b.constU32(1));
            var if_r = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(rr, q_count)));
            const r_col = b.uadd(b.shl32(h, b.constU32(4)), b.shl32(rh, b.constU32(3)));
            b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(r_base, b.uadd(q0, rr), b.constU32(NUM_HEADS * D_REL), r_col, 1)));
            b.elseBegin(&if_r);
            b.storeVar(tmp_v4_v, b.constNull(tv4u32));
            b.ifEnd(if_r);
            b.storeWorkgroup(shared_r_v4, tid, b.loadVar(tmp_v4_v, tv4u32));
        }
        b.workgroupBarrier();
        const w_k: u32 = @intCast(pass_i * 2);
        const w_v: u32 = w_k + 1;
        const if_wk = b.ifBegin(b.iEqual(ly, b.constU32(w_k)));
        inline for (0..8) |kd| {
            const ptr_k = b.workgroupElemPtr(shared_k_v4, b.constU32(@intCast(kd * 2)));
            b.storeVar(q_reg_v[kd], b.coopMatLoad(mat_b_ty, ptr_k, b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major));
        }
        b.ifEnd(if_wk);
        const if_wv = b.ifBegin(b.iEqual(ly, b.constU32(w_v)));
        inline for (0..8) |kd| {
            const ptr_v = b.workgroupElemPtr(shared_v_v4, b.constU32(@intCast(kd * 2)));
            b.storeVar(q_reg_v[kd], b.coopMatLoad(mat_b_ty, ptr_v, b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major));
        }
        b.ifEnd(if_wv);
        b.workgroupBarrier();
    }
    // Hoist ring modulo steps before KV loops (zero OpUMod inside KV loops).
    const k0_mod_v = b.declVarInit(tu32, b.umod32(kv_lo_min, ring));
    const step16_mod_v = b.declVarInit(tu32, b.constU32(16));
    const step8_mod_v = b.declVarInit(tu32, b.constU32(8));
    const kr0_mod_v = b.declVarInit(tu32, ld_row);
    const if_r16 = b.ifBegin(b.uLt(ring, b.constU32(16)));
    b.storeVar(step16_mod_v, b.umod32(b.constU32(16), ring));
    const if_r8 = b.ifBegin(b.uLt(ring, b.constU32(8)));
    b.storeVar(step8_mod_v, b.umod32(b.constU32(8), ring));
    b.storeVar(kr0_mod_v, b.umod32(ld_row, ring));
    b.ifEnd(if_r8);
    b.ifEnd(if_r16);
    const step16_mod = b.loadVar(step16_mod_v, tu32);
    const step8_mod = b.loadVar(step8_mod_v, tu32);
    const kr0_mod = b.loadVar(kr0_mod_v, tu32);
    const is_global = b.iEqual(window, b.constU32(0));
    const far_raw = b.select(tu32, b.uGe(pos_first, b.constU32(REL_EXTENT)), b.and32(b.usub(b.uadd(pos_first, b.constU32(1)), b.constU32(REL_EXTENT)), b.constU32(0xFFFFFFF0)), b.constU32(0));
    const far_end = b.select(tu32, is_global, far_raw, kv_lo_min);
    const k0_v = b.declVarInit(tu32, kv_lo_min);
    // Phase 2A: Global Far Phase (zero rel_bias, zero causal/window mask branches, full 16-key tiles).
    const lp_far = b.loopBegin();
    const k0_f = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_far, b.uLt(k0_f, far_end));
    {
        const k0_mod = b.loadVar(k0_mod_v, tu32);
        const s0_raw = b.uadd(k0_mod, kr0_mod);
        const sl0 = b.select(tu32, b.uGe(s0_raw, ring), b.usub(s0_raw, ring), s0_raw);
        const s1_raw = b.uadd(sl0, step8_mod);
        const sl1 = b.select(tu32, b.uGe(s1_raw, ring), b.usub(s1_raw, ring), s1_raw);
        const off0 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl0), 4), b.u32ToU64(ld_col_v4)), 4);
        const off1 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl1), 4), b.u32ToU64(ld_col_v4)), 4);
        b.storeWorkgroup(shared_k_v4, lds_r0, b.loadV4U32(b.addrOff(k_head_base, off0)));
        b.storeWorkgroup(shared_v_v4, lds_r0, b.loadV4U32(b.addrOff(v_head_base, off0)));
        b.storeWorkgroup(shared_k_v4, lds_r1, b.loadV4U32(b.addrOff(k_head_base, off1)));
        b.storeWorkgroup(shared_v_v4, lds_r1, b.loadV4U32(b.addrOff(v_head_base, off1)));
        b.workgroupBarrier();
        b.storeVar(s_acc_v, zero_mat);
        inline for (0..8) |kd| {
            const ak = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_k_v4, b.constU32(@intCast(kd * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
            b.storeVar(s_acc_v, b.coopMatMulAdd(mat_c_ty, ak, b.loadVar(q_reg_v[kd], mat_b_ty), b.loadVar(s_acc_v, mat_c_ty), spv.CoopMatOperands.none));
        }
        var mx = b.constF32(-1e30);
        inline for (0..8) |r| {
            const ri_c = b.constU32(@intCast(r));
            const sv = b.fmul(b.coopMatElemLoad(tf32, s_acc_v, ri_c), scale_log2e);
            b.coopMatElemStore(tf32, s_acc_v, ri_c, sv);
            mx = b.fMax(mx, sv);
        }
        mx = b.fMax(mx, b.subgroupShuffleXor(tf32, mx, b.constU32(16)));
        const old_m = b.loadVar(m_v, tf32);
        const old_l = b.loadVar(l_v, tf32);
        const has_prev = b.fGt(old_l, b.constF32(0.0));
        const cand_m = b.select(tf32, has_prev, b.fMax(old_m, mx), mx);
        const new_m = b.select(tf32, qr_ok, cand_m, old_m);
        const alpha = b.select(tf32, qr_ok, b.select(tf32, has_prev, b.exp2(b.fsub(old_m, cand_m)), b.constF32(0.0)), b.constF32(1.0));
        var ps = b.constF32(0.0);
        inline for (0..8) |r| {
            const sv = b.coopMatElemLoad(tf32, s_acc_v, b.constU32(@intCast(r)));
            const p_r = b.select(tf32, qr_ok, b.exp2(b.fsub(sv, new_m)), b.constF32(0.0));
            ps = b.fadd(ps, p_r);
            const p_peer = b.subgroupShuffleXor(tf32, p_r, b.constU32(1));
            const w0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ p_r, p_peer }));
            const w1 = b.subgroupShuffleXor(tu32, w0, b.constU32(2));
            const w2 = b.subgroupShuffleXor(tu32, w0, b.constU32(4));
            const w3 = b.subgroupShuffleXor(tu32, w1, b.constU32(4));
            const if_pw = b.ifBegin(is_p_writer);
            const k_row = b.uadd(half, b.constU32(@intCast(r * 2)));
            b.storeWorkgroup(shared_p_v4, b.uadd(b.uadd(p_wave, b.shl32(k_row, b.constU32(1))), p_col_v4), b.compositeConstruct(tv4u32, &.{ w0, w1, w2, w3 }));
            b.ifEnd(if_pw);
        }
        ps = b.fadd(ps, b.subgroupShuffleXor(tf32, ps, b.constU32(16)));
        b.storeVar(m_v, new_m);
        b.storeVar(l_v, b.select(tf32, qr_ok, b.fma(old_l, alpha, ps), old_l));
        const if_rs_f = b.ifBegin(b.logicalAnd(b.uGt(k0_f, kv_lo_min), b.subgroupAny(b.fLt(alpha, b.constF32(1.0)))));
        inline for (0..8) |dt| {
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                b.coopMatElemStore(tf32, o_acc_v[dt], ri_c, b.fmul(b.coopMatElemLoad(tf32, o_acc_v[dt], ri_c), alpha));
            }
        }
        b.ifEnd(if_rs_f);
        b.subgroupBarrier();
        const bp = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_p_v4, p_wave), b.constU32(2), spv.CoopMatLayout.row_major);
        inline for (0..8) |dt| {
            const av = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_v_v4, b.constU32(@intCast(dt * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major);
            b.storeVar(o_acc_v[dt], b.coopMatMulAdd(mat_c_ty, av, bp, b.loadVar(o_acc_v[dt], mat_c_ty), spv.CoopMatOperands.none));
        }
        b.workgroupBarrier();
        b.loopContinue(lp_far);
        b.storeVar(k0_v, b.uadd(k0_f, b.constU32(16)));
        const next_m_raw = b.uadd(k0_mod, step16_mod);
        b.storeVar(k0_mod_v, b.select(tu32, b.uGe(next_m_raw, ring), b.usub(next_m_raw, ring), next_m_raw));
        b.loopEnd(lp_far);
    }
    // Phase 2B: Near Phase (zero-branch full_interior fast path + boundary masked path, L1 dot16 rel_bias, register O rescale skip).
    const r_idx0 = b.shl32(qr_me, b.constU32(1));
    const q_full64 = b.iEqual(q_count, b.constU32(ATTN_PREFILL_BM64));
    const pos_last_wg = b.uadd(pos_first, b.constU32(63));
    const lp_near = b.loopBegin();
    const k0_n = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_near, b.uLt(k0_n, kv_hi_max));
    {
        const tile_end = b.uMin(tu32, b.uadd(k0_n, b.constU32(16)), kv_hi_max);
        const tile_len = b.usub(tile_end, k0_n);
        const k0_mod = b.loadVar(k0_mod_v, tu32);
        const s0_raw = b.uadd(k0_mod, kr0_mod);
        const sl0 = b.select(tu32, b.uGe(s0_raw, ring), b.usub(s0_raw, ring), s0_raw);
        const s1_raw = b.uadd(sl0, step8_mod);
        const sl1 = b.select(tu32, b.uGe(s1_raw, ring), b.usub(s1_raw, ring), s1_raw);
        var if_k0 = b.ifBegin(b.uLt(ld_row, tile_len));
        const off0 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl0), 4), b.u32ToU64(ld_col_v4)), 4);
        b.storeWorkgroup(shared_k_v4, lds_r0, b.loadV4U32(b.addrOff(k_head_base, off0)));
        b.storeWorkgroup(shared_v_v4, lds_r0, b.loadV4U32(b.addrOff(v_head_base, off0)));
        b.elseBegin(&if_k0);
        b.storeWorkgroup(shared_k_v4, lds_r0, b.constNull(tv4u32));
        b.storeWorkgroup(shared_v_v4, lds_r0, b.constNull(tv4u32));
        b.ifEnd(if_k0);
        var if_k1 = b.ifBegin(b.uLt(b.uadd(ld_row, b.constU32(8)), tile_len));
        const off1 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl1), 4), b.u32ToU64(ld_col_v4)), 4);
        b.storeWorkgroup(shared_k_v4, lds_r1, b.loadV4U32(b.addrOff(k_head_base, off1)));
        b.storeWorkgroup(shared_v_v4, lds_r1, b.loadV4U32(b.addrOff(v_head_base, off1)));
        b.elseBegin(&if_k1);
        b.storeWorkgroup(shared_k_v4, lds_r1, b.constNull(tv4u32));
        b.storeWorkgroup(shared_v_v4, lds_r1, b.constNull(tv4u32));
        b.ifEnd(if_k1);
        b.workgroupBarrier();
        b.storeVar(s_acc_v, zero_mat);
        inline for (0..8) |kd| {
            const ak = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_k_v4, b.constU32(@intCast(kd * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
            b.storeVar(s_acc_v, b.coopMatMulAdd(mat_c_ty, ak, b.loadVar(q_reg_v[kd], mat_b_ty), b.loadVar(s_acc_v, mat_c_ty), spv.CoopMatOperands.none));
        }
        const k_hi_ok = b.uLe(b.uadd(k0_n, b.constU32(15)), pos_first);
        const max_d = b.usub(pos_last_wg, k0_n);
        const d_ext_ok = b.uLt(max_d, b.constU32(REL_EXTENT));
        const d_win_ok = b.logicalOr(is_global, b.uLt(max_d, window));
        const full_int = b.logicalAnd(b.logicalAnd(q_full64, has_rel_tbl), b.logicalAnd(k_hi_ok, b.logicalAnd(d_ext_ok, d_win_ok)));
        const alpha_v = b.declVarInit(tf32, b.constF32(1.0));
        var if_fi = b.ifBegin(full_int);
        {
            const base_dist = b.usub(pos_q, b.uadd(k0_n, half));
            var mx_fi = b.constF32(-1e30);
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                const s_raw = b.fmul(b.coopMatElemLoad(tf32, s_acc_v, ri_c), scale_c);
                const dist = if (r == 0) base_dist else b.usub(base_dist, b.constU32(@intCast(r * 2)));
                const rb_addr = b.addr2D(rel_bias_base, dist, b.constU32(D_REL), b.constU32(0), 1);
                var rb_dot = b.constF32(0.0);
                inline for (0..2) |hi| {
                    const rv = b.loadWorkgroup(shared_r_v4, if (hi == 0) r_idx0 else b.uadd(r_idx0, b.constU32(1)));
                    const bv = b.loadV4U32(if (hi == 0) rb_addr else b.addrOff(rb_addr, b.constU64(16)));
                    inline for (0..4) |wi| {
                        const rp = b.unpackF16Pair(b.compositeExtract(tu32, rv, @intCast(wi)));
                        const bp = b.unpackF16Pair(b.compositeExtract(tu32, bv, @intCast(wi)));
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 0), b.compositeExtract(tf32, bp, 0), rb_dot);
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 1), b.compositeExtract(tf32, bp, 1), rb_dot);
                    }
                }
                const sv = b.fmul(b.fadd(s_raw, rb_dot), log2e);
                b.coopMatElemStore(tf32, s_acc_v, ri_c, sv);
                mx_fi = b.fMax(mx_fi, sv);
            }
            mx_fi = b.fMax(mx_fi, b.subgroupShuffleXor(tf32, mx_fi, b.constU32(16)));
            const old_m = b.loadVar(m_v, tf32);
            const old_l = b.loadVar(l_v, tf32);
            const has_prev = b.fGt(old_l, b.constF32(0.0));
            const new_m = b.select(tf32, has_prev, b.fMax(old_m, mx_fi), mx_fi);
            const a_fi = b.select(tf32, has_prev, b.exp2(b.fsub(old_m, new_m)), b.constF32(0.0));
            b.storeVar(alpha_v, a_fi);
            var ps = b.constF32(0.0);
            inline for (0..8) |r| {
                const sv = b.coopMatElemLoad(tf32, s_acc_v, b.constU32(@intCast(r)));
                const p_r = b.exp2(b.fsub(sv, new_m));
                ps = b.fadd(ps, p_r);
                const p_peer = b.subgroupShuffleXor(tf32, p_r, b.constU32(1));
                const w0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ p_r, p_peer }));
                const w1 = b.subgroupShuffleXor(tu32, w0, b.constU32(2));
                const w2 = b.subgroupShuffleXor(tu32, w0, b.constU32(4));
                const w3 = b.subgroupShuffleXor(tu32, w1, b.constU32(4));
                const if_pw = b.ifBegin(is_p_writer);
                const k_row = b.uadd(half, b.constU32(@intCast(r * 2)));
                b.storeWorkgroup(shared_p_v4, b.uadd(b.uadd(p_wave, b.shl32(k_row, b.constU32(1))), p_col_v4), b.compositeConstruct(tv4u32, &.{ w0, w1, w2, w3 }));
                b.ifEnd(if_pw);
            }
            ps = b.fadd(ps, b.subgroupShuffleXor(tf32, ps, b.constU32(16)));
            b.storeVar(m_v, new_m);
            b.storeVar(l_v, b.fma(old_l, a_fi, ps));
        }
        b.elseBegin(&if_fi);
        {
            const any_valid = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(k0_n, pos_q), b.uGt(tile_end, kv_lo_q)));
            var mx = b.constF32(-1e30);
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                const kp = b.uadd(k0_n, b.uadd(half, b.constU32(@intCast(r * 2))));
                const v_r = b.logicalAnd(qr_ok, b.logicalAnd(b.uLt(kp, tile_end), b.logicalAnd(b.uLe(kp, pos_q), b.uGe(kp, kv_lo_q))));
                const s_raw = b.fmul(b.coopMatElemLoad(tf32, s_acc_v, ri_c), scale_c);
                b.storeVar(tmp_f32_v, b.constF32(0.0));
                const if_rb = b.ifBegin(b.logicalAnd(v_r, has_rel_tbl));
                const dist = b.usub(pos_q, kp);
                const if_ext = b.ifBegin(b.uLt(dist, b.constU32(REL_EXTENT)));
                const rb_addr = b.addr2D(rel_bias_base, dist, b.constU32(D_REL), b.constU32(0), 1);
                var rb_dot = b.constF32(0.0);
                inline for (0..2) |hi| {
                    const rv = b.loadWorkgroup(shared_r_v4, if (hi == 0) r_idx0 else b.uadd(r_idx0, b.constU32(1)));
                    const bv = b.loadV4U32(if (hi == 0) rb_addr else b.addrOff(rb_addr, b.constU64(16)));
                    inline for (0..4) |wi| {
                        const rp = b.unpackF16Pair(b.compositeExtract(tu32, rv, @intCast(wi)));
                        const bp = b.unpackF16Pair(b.compositeExtract(tu32, bv, @intCast(wi)));
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 0), b.compositeExtract(tf32, bp, 0), rb_dot);
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 1), b.compositeExtract(tf32, bp, 1), rb_dot);
                    }
                }
                b.storeVar(tmp_f32_v, rb_dot);
                b.ifEnd(if_ext);
                b.ifEnd(if_rb);
                const s2 = b.fmul(b.fadd(s_raw, b.loadVar(tmp_f32_v, tf32)), log2e);
                const s_m = b.select(tf32, v_r, s2, b.constF32(-1e30));
                b.coopMatElemStore(tf32, s_acc_v, ri_c, s_m);
                mx = b.fMax(mx, s_m);
            }
            mx = b.fMax(mx, b.subgroupShuffleXor(tf32, mx, b.constU32(16)));
            const old_m = b.loadVar(m_v, tf32);
            const old_l = b.loadVar(l_v, tf32);
            const has_prev = b.fGt(old_l, b.constF32(0.0));
            const cand_m = b.select(tf32, has_prev, b.fMax(old_m, mx), mx);
            const new_m = b.select(tf32, any_valid, cand_m, old_m);
            const a_exp = b.select(tf32, has_prev, b.fsub(old_m, cand_m), b.constF32(0.0));
            const a_valid = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
            const a_bn = b.select(tf32, any_valid, a_valid, b.constF32(1.0));
            b.storeVar(alpha_v, a_bn);
            var ps = b.constF32(0.0);
            inline for (0..8) |r| {
                const sv = b.coopMatElemLoad(tf32, s_acc_v, b.constU32(@intCast(r)));
                const ok_r = b.fGt(sv, b.constF32(-1e29));
                const p_exp = b.select(tf32, ok_r, b.fsub(sv, new_m), b.constF32(0.0));
                const p_r = b.select(tf32, ok_r, b.exp2(p_exp), b.constF32(0.0));
                ps = b.fadd(ps, p_r);
                const p_peer = b.subgroupShuffleXor(tf32, p_r, b.constU32(1));
                const w0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ p_r, p_peer }));
                const w1 = b.subgroupShuffleXor(tu32, w0, b.constU32(2));
                const w2 = b.subgroupShuffleXor(tu32, w0, b.constU32(4));
                const w3 = b.subgroupShuffleXor(tu32, w1, b.constU32(4));
                const if_pw = b.ifBegin(is_p_writer);
                const k_row = b.uadd(half, b.constU32(@intCast(r * 2)));
                b.storeWorkgroup(shared_p_v4, b.uadd(b.uadd(p_wave, b.shl32(k_row, b.constU32(1))), p_col_v4), b.compositeConstruct(tv4u32, &.{ w0, w1, w2, w3 }));
                b.ifEnd(if_pw);
            }
            ps = b.fadd(ps, b.subgroupShuffleXor(tf32, ps, b.constU32(16)));
            b.storeVar(m_v, new_m);
            b.storeVar(l_v, b.select(tf32, any_valid, b.fma(old_l, a_bn, ps), old_l));
        }
        b.ifEnd(if_fi);
        const alpha_n = b.loadVar(alpha_v, tf32);
        const if_rs_n = b.ifBegin(b.logicalAnd(b.uGt(k0_n, kv_lo_min), b.subgroupAny(b.fLt(alpha_n, b.constF32(1.0)))));
        inline for (0..8) |dt| {
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                b.coopMatElemStore(tf32, o_acc_v[dt], ri_c, b.fmul(b.coopMatElemLoad(tf32, o_acc_v[dt], ri_c), alpha_n));
            }
        }
        b.ifEnd(if_rs_n);
        b.subgroupBarrier();
        const bp = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_p_v4, p_wave), b.constU32(2), spv.CoopMatLayout.row_major);
        inline for (0..8) |dt| {
            const av = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_v_v4, b.constU32(@intCast(dt * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major);
            b.storeVar(o_acc_v[dt], b.coopMatMulAdd(mat_c_ty, av, bp, b.loadVar(o_acc_v[dt], mat_c_ty), spv.CoopMatOperands.none));
        }
        b.workgroupBarrier();
        b.loopContinue(lp_near);
        b.storeVar(k0_v, b.uadd(k0_n, b.constU32(16)));
        const next_m_raw = b.uadd(k0_mod, step16_mod);
        b.storeVar(k0_mod_v, b.select(tu32, b.uGe(next_m_raw, ring), b.usub(next_m_raw, ring), next_m_raw));
        b.loopEnd(lp_near);
    }
    // Epilogue (0 WG barriers): register sink merge + col_major O^T->O transpose in shared_k_v4[ly*64] + coalesced gated store.
    b.storeVar(tmp_f32_v, b.constF32(0.0));
    const if_sk = b.ifBegin(qr_ok);
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, b.uadd(q0, qr_me), b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, log2e);
    const om = b.loadVar(m_v, tf32);
    const ol = b.loadVar(l_v, tf32);
    const has_ol = b.fGt(ol, b.constF32(0.0));
    const gm = b.select(tf32, has_ol, b.fMax(m_sink, om), m_sink);
    const w_o = b.select(tf32, has_ol, b.exp2(b.fsub(om, gm)), b.constF32(0.0));
    const gl = b.fma(ol, w_o, b.exp2(b.fsub(m_sink, gm)));
    b.storeVar(tmp_f32_v, b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(w_o, gl), b.constF32(0.0)));
    b.ifEnd(if_sk);
    const scale_o = b.loadVar(tmp_f32_v, tf32);
    const ep_wave = b.shl32(ly, b.constU32(6));
    const lr0 = b.shr32(lx, b.constU32(2));
    const c4_v4 = b.and32(lx, b.constU32(3));
    const c4 = b.shl32(c4_v4, b.constU32(2));
    const h_base_col = b.uadd(b.shl32(h, b.constU32(7)), c4);
    inline for (0..8) |dt| {
        inline for (0..8) |r| {
            const ri_c = b.constU32(@intCast(r));
            b.coopMatElemStore(tf32, o_acc_v[dt], ri_c, b.fmul(b.coopMatElemLoad(tf32, o_acc_v[dt], ri_c), scale_o));
        }
        b.coopMatStore(b.workgroupElemPtr(shared_k_v4, ep_wave), b.loadVar(o_acc_v[dt], mat_c_ty), b.constU32(4), spv.CoopMatLayout.col_major);
        b.subgroupBarrier();
        const h_dim_off = if (dt == 0) h_base_col else b.uadd(h_base_col, b.constU32(@intCast(dt * 16)));
        inline for (0..2) |es| {
            const lr = if (es == 0) lr0 else b.uadd(lr0, b.constU32(8));
            const qr = b.uadd(qm_row0, lr);
            const if_wr = b.ifBegin(b.uLt(qr, q_count));
            const row = b.uadd(q0, qr);
            const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
            const o_v4 = b.bitcast(tv4f32, b.loadWorkgroup(shared_k_v4, b.uadd(b.uadd(ep_wave, b.shl32(lr, b.constU32(2))), c4_v4)));
            var out_s: [4]u32 = undefined;
            inline for (0..4) |ci| {
                out_s[ci] = b.fmul(b.compositeExtract(tf32, o_v4, @intCast(ci)), emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(ci))));
            }
            var if_out_f16 = b.ifBegin(out_is_f16);
            const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
            const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
            b.storeV2U32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), b.compositeConstruct(tv2u32, &.{ p01, p23 }));
            b.elseBegin(&if_out_f16);
            b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
            b.ifEnd(if_out_f16);
            b.ifEnd(if_wr);
        }
        if (dt + 1 < 8) b.subgroupBarrier();
    }
    return try b.finish();
}

pub fn buildInk2ArgmaxStage0(a: std.mem.Allocator) ![]u32 {
    return argmaxStage0(a, false);
}

pub fn buildInk2ArgmaxStage0Wave32(a: std.mem.Allocator) ![]u32 {
    return argmaxStage0(a, true);
}

fn argmaxStage0(a: std.mem.Allocator, comptime wave32: bool) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const lds_rows = if (wave32) VEC_WG_SIZE / 32 else VEC_WG_SIZE;
    const shared_val = b.declareWorkgroupArray(tf32, lds_rows);
    const shared_idx = b.declareWorkgroupArray(tu32, lds_rows);
    const logits_base = b.loadSlot(0);
    const stage_vals_base = b.loadSlot(1);
    const stage_idxs_base = b.loadSlot(2);
    const vocab = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const wg_x = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_x, b.constU32(ARGMAX_STAGE0_GROUPS)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const row_base = b.addU64(logits_base, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(vocab)), 2));
    const neg_max = b.constF32(-3.4028234e38);
    const exp_mask = b.constU32(0x7F800000);
    const sentinel = b.constU32(0xFFFFFFFF);
    const stride_all = b.constU32(ARGMAX_STAGE0_GROUPS * VEC_WG_SIZE);
    const best_v = b.declVarInit(tf32, neg_max);
    const best_i = b.declVarInit(tu32, sentinel);
    const idx_v = b.declVarInit(tu32, b.uadd(b.shl32(wg_x, b.constU32(8)), lid));
    const lp = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    b.loopCond(lp, b.uLt(idx, vocab));
    const v = b.loadF32(b.addrF32(row_base, idx));
    const is_fin = b.iNotEqual(b.and32(b.bitcast(tu32, v), exp_mask), exp_mask);
    const cur_v = b.loadVar(best_v, tf32);
    const cur_i = b.loadVar(best_i, tu32);
    const is_empty = b.iEqual(cur_i, sentinel);
    const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_i))));
    const wins = b.logicalAnd(is_fin, better);
    b.storeVar(best_v, b.select(tf32, wins, v, cur_v));
    b.storeVar(best_i, b.select(tu32, wins, idx, cur_i));
    b.loopContinue(lp);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), stride_all));
    b.loopEnd(lp);
    if (wave32) {
        const best = argmaxWave32(&b, b.loadVar(best_v, tf32), b.loadVar(best_i, tu32), lds_rows, shared_val, shared_idx);
        const if_lid0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
        const out_off = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(row), 6), b.u32ToU64(wg_x)), 2);
        b.storeF32(b.addrOff(stage_vals_base, out_off), best.v);
        b.storeU32(b.addrOff(stage_idxs_base, out_off), best.i);
        b.ifEnd(if_lid0);
        return try b.finish();
    }
    b.storeWorkgroup(shared_val, lid, b.loadVar(best_v, tf32));
    b.storeWorkgroup(shared_idx, lid, b.loadVar(best_i, tu32));
    b.workgroupBarrier();
    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(shared_val, lid);
        const ai = b.loadWorkgroup(shared_idx, lid);
        const bv = b.loadWorkgroup(shared_val, other);
        const bi = b.loadWorkgroup(shared_idx, other);
        const b_valid = b.iNotEqual(bi, sentinel);
        const a_empty = b.iEqual(ai, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(shared_val, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(shared_idx, lid, b.select(tu32, b_wins, bi, ai));
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const out_off = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(row), 6), b.u32ToU64(wg_x)), 2);
    b.storeF32(b.addrOff(stage_vals_base, out_off), b.loadWorkgroup(shared_val, b.constU32(0)));
    b.storeU32(b.addrOff(stage_idxs_base, out_off), b.loadWorkgroup(shared_idx, b.constU32(0)));
    b.ifEnd(if_t0);
    return try b.finish();
}
