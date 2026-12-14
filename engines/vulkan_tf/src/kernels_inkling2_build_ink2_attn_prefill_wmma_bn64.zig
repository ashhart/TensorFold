//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREFILL_OUT_F16_BIT = module_owner.ATTN_PREFILL_OUT_F16_BIT;
const ATTN_PREFILL_TILE_M = module_owner.ATTN_PREFILL_TILE_M;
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
const emitSigmoid = module_owner.emitSigmoid;
const loadWorkgroupV4Lane = module_owner.loadWorkgroupV4Lane;
const loopCondDontUnroll = module_owner.loopCondDontUnroll;
const reduceWave32 = module_owner.reduceWave32;
const reduceWave32Max = module_owner.reduceWave32Max;
pub fn buildInk2AttnPrefillWmmaBn64(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const tv4f32 = b.typeV4F32();
    const q_stride_v4: u32 = 17;
    const kv_stride_v4: u32 = 17;
    const r_stride: u32 = 24;
    const p_stride: u32 = 72;
    const rb_base_v4: u32 = 768;
    const rb_stride_v4: u32 = 3;
    const rb_mat_stride_v4: u32 = 24;
    const shared_q = b.declareWorkgroupArray(tv4u32, ATTN_PREFILL_TILE_M * q_stride_v4);
    const shared_kv_v4 = b.declareWorkgroupArray(tv4u32, 64 * kv_stride_v4);
    const shared_r = b.declareWorkgroupArray(tf16, ATTN_PREFILL_TILE_M * r_stride);
    const shared_p = b.declareWorkgroupArray(tf16, ATTN_PREFILL_TILE_M * p_stride);
    const shared_m = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);
    const shared_l = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);
    const shared_alpha = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);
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
    const q0 = b.shl32(b.workgroupIdY(), b.constU32(5));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(NUM_HEADS)), b.uGe(q0, rows)));
    b.ret();
    b.ifEnd(oob);
    const q_count = b.uMin(tu32, b.constU32(ATTN_PREFILL_TILE_M), b.usub(rows, q0));
    const kvh = b.udiv32(h, b.constU32(NUM_HEADS / NUM_KV_HEADS));
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);
    // Compute union KV range [kv_lo_min, kv_hi_max) across all valid query rows in this 32-row tile.
    const pos_first = b.uadd(pos0, q0);
    const kv_hi_first = b.uadd(pos_first, b.constU32(1));
    const use_sw_first = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_first, window));
    const kv_lo_min = b.select(tu32, use_sw_first, b.usub(kv_hi_first, window), b.constU32(0));
    const kv_hi_max = b.uadd(pos_first, q_count);
    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const k_head_base = b.addrOff(k_cache_base, b.shlU64(kvh_base_elems, 1));
    const v_head_base = b.addrOff(v_cache_base, b.shlU64(kvh_base_elems, 1));
    const qm = b.shr32(ly, b.constU32(2));
    const qn = b.and32(ly, b.constU32(3));
    const qm_row0 = b.shl32(qm, b.constU32(4));
    const tmp_v4_v = b.declVar(tv4u32);
    const tmp_f16_v = b.declVar(tf16);
    const tmp_f32_v = b.declVar(tf32);
    const s_acc_v = b.declVar(mat_c_ty);
    const o_acc_v = [2]u32{
        b.declVar(mat_c_ty),
        b.declVar(mat_c_ty),
    };
    const s_lo_v = [4]u32{
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
    };
    const s_hi_v = [4]u32{
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
    };
    const i_v = b.declVar(tu32);
    const slot_v = b.declVar(tu32);
    // Phase 1: 256 threads load Q[32, 128] into shared_q (v4u32) and R[32, 16] into shared_r and init softmax state.
    {
        const ld_row0_q = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
        const ld_col_v4_q = b.and32(lx, b.constU32(15));
        const h_col_off = b.uadd(b.shl32(h, b.constU32(7)), b.shl32(ld_col_v4_q, b.constU32(3)));
        const h_r_off = b.uadd(b.shl32(h, b.constU32(4)), ld_col_v4_q);
        b.storeVar(i_v, b.constU32(0));
        const lp_qr = b.loopBegin();
        const qs = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_qr, b.uLt(qs, b.constU32(2)));
        const qr = b.uadd(ld_row0_q, b.shl32(qs, b.constU32(4)));
        const qr_ok = b.uLt(qr, q_count);
        var if_qok = b.ifBegin(qr_ok);
        const q_addr = b.addr2D(q_base, b.uadd(q0, qr), b.constU32(NUM_HEADS * HEAD_DIM), h_col_off, 1);
        b.storeVar(tmp_v4_v, b.loadV4U32(q_addr));
        b.elseBegin(&if_qok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_qok);
        b.storeWorkgroup(shared_q, b.uadd(b.umul(qr, b.constU32(q_stride_v4)), ld_col_v4_q), b.loadVar(tmp_v4_v, tv4u32));
        b.storeVar(tmp_f16_v, b.constF16Bits(0));
        const if_rok = b.ifBegin(b.logicalAnd(has_rel_tbl, qr_ok));
        b.storeVar(tmp_f16_v, b.loadF16(b.addr2D(r_base, b.uadd(q0, qr), b.constU32(NUM_HEADS * D_REL), h_r_off, 1)));
        b.ifEnd(if_rok);
        b.storeWorkgroup(shared_r, b.uadd(b.umul(qr, b.constU32(r_stride)), ld_col_v4_q), b.loadVar(tmp_f16_v, tf16));
        b.loopContinue(lp_qr);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_qr);
    }
    const if_init_ml = b.ifBegin(b.iEqual(ly, b.constU32(0)));
    b.storeWorkgroup(shared_m, lx, b.constF32(-1e30));
    b.storeWorkgroup(shared_l, lx, b.constF32(0.0));
    b.ifEnd(if_init_ml);
    b.workgroupBarrier();
    // Hoist all KV ring modulo divisions before lp_kv (exact for every ring >= 1 with zero OpUMod inside loops).
    const kr0_init = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
    const k0_mod_v = b.declVarInit(tu32, b.umod32(kv_lo_min, ring));
    const step64_mod_v = b.declVarInit(tu32, b.constU32(64));
    const step16_mod_v = b.declVarInit(tu32, b.constU32(16));
    const kr0_mod_v = b.declVarInit(tu32, kr0_init);
    const if_ring_lt64 = b.ifBegin(b.uLt(ring, b.constU32(64)));
    b.storeVar(step64_mod_v, b.umod32(b.constU32(64), ring));
    const if_ring_lt16 = b.ifBegin(b.uLt(ring, b.constU32(16)));
    b.storeVar(step16_mod_v, b.umod32(b.constU32(16), ring));
    b.storeVar(kr0_mod_v, b.umod32(kr0_init, ring));
    b.ifEnd(if_ring_lt16);
    b.ifEnd(if_ring_lt64);
    const step64_mod = b.loadVar(step64_mod_v, tu32);
    const step16_mod = b.loadVar(step16_mod_v, tu32);
    const kr0_mod = b.loadVar(kr0_mod_v, tu32);
    b.storeVar(o_acc_v[0], b.coopMatConstantZero(mat_c_ty));
    b.storeVar(o_acc_v[1], b.coopMatConstantZero(mat_c_ty));
    const k0_v = b.declVarInit(tu32, kv_lo_min);
    const lp_kv = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_kv, b.uLt(k0, kv_hi_max));
    const tile_end = b.uMin(tu32, b.uadd(k0, b.constU32(64)), kv_hi_max);
    const tile_len = b.usub(tile_end, k0);
    const k0_mod = b.loadVar(k0_mod_v, tu32);
    // Step 1: Cooperative load K[64, 128] FP16 into shared_kv_v4 (4x ds_store_b128, zero-padded past tile_len).
    {
        const ld_row0_k = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
        const ld_col_v4_k = b.and32(lx, b.constU32(15));
        const raw_slot_k0 = b.uadd(k0_mod, kr0_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(raw_slot_k0, ring), b.usub(raw_slot_k0, ring), raw_slot_k0));
        b.storeVar(i_v, b.constU32(0));
        const lp_k = b.loopBegin();
        const ks = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_k, b.uLt(ks, b.constU32(4)));
        const kr = b.uadd(ld_row0_k, b.shl32(ks, b.constU32(4)));
        var if_kok = b.ifBegin(b.uLt(kr, tile_len));
        const slot_k = b.loadVar(slot_v, tu32);
        const k_off_b = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot_k), 4), b.u32ToU64(ld_col_v4_k)), 4);
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addrOff(k_head_base, k_off_b)));
        b.elseBegin(&if_kok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_kok);
        b.storeWorkgroup(shared_kv_v4, b.uadd(b.umul(kr, b.constU32(kv_stride_v4)), ld_col_v4_k), b.loadVar(tmp_v4_v, tv4u32));
        b.loopContinue(lp_k);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        const next_sk_raw = b.uadd(b.loadVar(slot_v, tu32), step16_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(next_sk_raw, ring), b.usub(next_sk_raw, ring), next_sk_raw));
        b.loopEnd(lp_k);
    }
    b.workgroupBarrier();
    // Step 2: 8-wave zero-Split-K WMMA S[32, 64] = Q[32, 128] @ K[64, 128]^T, aliased into shared_kv_v4[0..511], then loaded via ds_load_b32 into VGPRs.
    {
        const qk_q_row0 = b.umul(qm_row0, b.constU32(q_stride_v4));
        const qk_k_row0 = b.umul(b.shl32(qn, b.constU32(4)), b.constU32(kv_stride_v4));
        b.storeVar(s_acc_v, b.coopMatConstantZero(mat_c_ty));
        b.storeVar(i_v, b.constU32(0));
        const lp_qk = b.loopBegin();
        const d_step = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_qk, b.uLt(d_step, b.constU32(8)));
        const d_off_v4 = b.shl32(d_step, b.constU32(1));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_q, b.uadd(qk_q_row0, d_off_v4)), b.constU32(q_stride_v4), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, b.uadd(qk_k_row0, d_off_v4)), b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major);
        b.storeVar(s_acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(s_acc_v, mat_c_ty), spv.CoopMatOperands.none));
        b.loopContinue(lp_qk);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_qk);
        b.workgroupBarrier();
        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, b.shl32(ly, b.constU32(6))), b.loadVar(s_acc_v, mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();
        const qn_lo = b.shr32(lx, b.constU32(4));
        const lc_v4 = b.and32(b.shr32(lx, b.constU32(2)), b.constU32(3));
        const lc_sub = b.and32(lx, b.constU32(3));
        const base_v4 = b.uadd(b.uadd(b.shl32(qm, b.constU32(8)), b.shl32(qn_lo, b.constU32(6))), b.uadd(b.shl32(qn, b.constU32(4)), lc_v4));
        inline for (0..4) |ri| {
            const slot_lo_v4 = if (ri == 0) base_v4 else b.uadd(base_v4, b.constU32(@intCast(ri * 4)));
            const slot_hi_v4 = b.uadd(base_v4, b.constU32(@intCast(128 + ri * 4)));
            b.storeVar(s_lo_v[ri], b.fmul(b.bitcast(tf32, loadWorkgroupV4Lane(&b, shared_kv_v4, slot_lo_v4, lc_sub)), scale_c));
            b.storeVar(s_hi_v[ri], b.fmul(b.bitcast(tf32, loadWorkgroupV4Lane(&b, shared_kv_v4, slot_hi_v4, lc_sub)), scale_c));
        }
    }
    // Step 2b: Conditional B_rel[0..95, 16] into upper shared_kv_v4[768..1055] (1x ds_store_b128) and M[32, 96] = R @ B_rel^T into lower [0..767].
    const max_k_pos = b.usub(tile_end, b.constU32(1));
    const d_lo = b.select(tu32, b.uGt(pos_first, max_k_pos), b.usub(pos_first, max_k_pos), b.constU32(0));
    const d_hi = b.usub(b.usub(kv_hi_max, b.constU32(1)), k0);
    const tile_has_rel = b.logicalAnd(has_rel_tbl, b.uLt(d_lo, b.constU32(REL_EXTENT)));
    const if_tile_rel = b.ifBegin(tile_has_rel);
    {
        const d_end = b.uMin(tu32, b.uadd(d_hi, b.constU32(1)), b.constU32(REL_EXTENT));
        const n_dist = b.usub(d_end, d_lo);
        const if_rb_t = b.ifBegin(b.uLt(ly, b.constU32(6)));
        const rb_r_idx = b.uadd(b.shl32(ly, b.constU32(4)), b.shr32(lx, b.constU32(1)));
        const rb_col_v4 = b.and32(lx, b.constU32(1));
        const rb_col = b.shl32(rb_col_v4, b.constU32(3));
        var if_rb_ok = b.ifBegin(b.uLt(rb_r_idx, n_dist));
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(rel_bias_base, b.uadd(d_lo, rb_r_idx), b.constU32(D_REL), rb_col, 1)));
        b.elseBegin(&if_rb_ok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_rb_ok);
        const rb_lds_v4 = b.uadd(b.constU32(rb_base_v4), b.uadd(b.umul(rb_r_idx, b.constU32(rb_stride_v4)), rb_col_v4));
        b.storeWorkgroup(shared_kv_v4, rb_lds_v4, b.loadVar(tmp_v4_v, tv4u32));
        b.ifEnd(if_rb_t);
        b.workgroupBarrier();
        const rb_ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_r, b.umul(qm_row0, b.constU32(r_stride))), b.constU32(r_stride), spv.CoopMatLayout.row_major);
        const rb_qm_dst_v4 = b.umul(qm_row0, b.constU32(rb_mat_stride_v4));
        const rb_b_base1 = b.uadd(b.constU32(rb_base_v4), b.umul(qn, b.constU32(16 * rb_stride_v4)));
        const rb_mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, rb_b_base1), b.constU32(rb_stride_v4), spv.CoopMatLayout.col_major);
        const rb_mc1 = b.coopMatMulAdd(mat_c_ty, rb_ma, rb_mb1, b.coopMatConstantZero(mat_c_ty), spv.CoopMatOperands.none);
        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, b.uadd(rb_qm_dst_v4, b.shl32(qn, b.constU32(2)))), rb_mc1, b.constU32(rb_mat_stride_v4), spv.CoopMatLayout.row_major);
        const if_rb_p2 = b.ifBegin(b.uLt(qn, b.constU32(2)));
        const nb2 = b.uadd(qn, b.constU32(4));
        const rb_b_base2 = b.uadd(b.constU32(rb_base_v4), b.umul(nb2, b.constU32(16 * rb_stride_v4)));
        const rb_mb2 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, rb_b_base2), b.constU32(rb_stride_v4), spv.CoopMatLayout.col_major);
        const rb_mc2 = b.coopMatMulAdd(mat_c_ty, rb_ma, rb_mb2, b.coopMatConstantZero(mat_c_ty), spv.CoopMatOperands.none);
        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, b.uadd(rb_qm_dst_v4, b.shl32(nb2, b.constU32(2)))), rb_mc2, b.constU32(rb_mat_stride_v4), spv.CoopMatLayout.row_major);
        b.ifEnd(if_rb_p2);
        b.workgroupBarrier();
    }
    b.ifEnd(if_tile_rel);
    // Step 3: Online softmax over 4 Q-rows/wave x 64 K-cols with scalar any_valid and ds_load_b32 rel bias reads (DontUnroll loop, zero subgroupAny).
    {
        const kp_c0 = b.uadd(k0, lx);
        const ly_row0 = b.shl32(ly, b.constU32(2));
        b.storeVar(i_v, b.constU32(0));
        const lp_sm = b.loopBegin();
        const ri = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_sm, b.uLt(ri, b.constU32(4)));
        const qr = b.uadd(ly_row0, ri);
        const qr_ok = b.uLt(qr, q_count);
        const pos_q = b.uadd(pos_first, qr);
        const kv_hi_q = b.uadd(pos_q, b.constU32(1));
        const use_sw_q = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_q, window));
        const kv_lo_q = b.select(tu32, use_sw_q, b.usub(kv_hi_q, window), b.constU32(0));
        const any_valid = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(k0, pos_q), b.uGt(tile_end, kv_lo_q)));
        const valid0 = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(kp_c0, pos_q), b.uGe(kp_c0, kv_lo_q)));
        const kp_c1_chk = b.uadd(kp_c0, b.constU32(32));
        const valid1 = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(kp_c1_chk, pos_q), b.uGe(kp_c1_chk, kv_lo_q)));
        b.storeVar(tmp_f32_v, b.constF32(0.0));
        const if_rb0 = b.ifBegin(b.logicalAnd(valid0, tile_has_rel));
        const dist0 = b.usub(pos_q, kp_c0);
        const if_ext0 = b.ifBegin(b.uLt(dist0, b.constU32(REL_EXTENT)));
        const d_off0 = b.usub(dist0, d_lo);
        const rb0_u = loadWorkgroupV4Lane(&b, shared_kv_v4, b.uadd(b.umul(qr, b.constU32(rb_mat_stride_v4)), b.shr32(d_off0, b.constU32(2))), b.and32(d_off0, b.constU32(3)));
        b.storeVar(tmp_f32_v, b.bitcast(tf32, rb0_u));
        b.ifEnd(if_ext0);
        b.ifEnd(if_rb0);
        const s0_01 = b.select(tf32, b.iEqual(ri, b.constU32(0)), b.loadVar(s_lo_v[0], tf32), b.loadVar(s_lo_v[1], tf32));
        const s0_23 = b.select(tf32, b.iEqual(ri, b.constU32(2)), b.loadVar(s_lo_v[2], tf32), b.loadVar(s_lo_v[3], tf32));
        const s_raw0 = b.select(tf32, b.uLt(ri, b.constU32(2)), s0_01, s0_23);
        const s2_0 = b.fmul(b.fadd(s_raw0, b.loadVar(tmp_f32_v, tf32)), log2e);
        b.storeVar(tmp_f32_v, b.constF32(0.0));
        const if_rb1 = b.ifBegin(b.logicalAnd(valid1, tile_has_rel));
        const dist1 = b.usub(pos_q, b.uadd(kp_c0, b.constU32(32)));
        const if_ext1 = b.ifBegin(b.uLt(dist1, b.constU32(REL_EXTENT)));
        const d_off1 = b.usub(dist1, d_lo);
        const rb1_u = loadWorkgroupV4Lane(&b, shared_kv_v4, b.uadd(b.umul(qr, b.constU32(rb_mat_stride_v4)), b.shr32(d_off1, b.constU32(2))), b.and32(d_off1, b.constU32(3)));
        b.storeVar(tmp_f32_v, b.bitcast(tf32, rb1_u));
        b.ifEnd(if_ext1);
        b.ifEnd(if_rb1);
        const s1_01 = b.select(tf32, b.iEqual(ri, b.constU32(0)), b.loadVar(s_hi_v[0], tf32), b.loadVar(s_hi_v[1], tf32));
        const s1_23 = b.select(tf32, b.iEqual(ri, b.constU32(2)), b.loadVar(s_hi_v[2], tf32), b.loadVar(s_hi_v[3], tf32));
        const s_raw1 = b.select(tf32, b.uLt(ri, b.constU32(2)), s1_01, s1_23);
        const s2_1 = b.fmul(b.fadd(s_raw1, b.loadVar(tmp_f32_v, tf32)), log2e);
        const s_masked0 = b.select(tf32, valid0, s2_0, b.constF32(-1e30));
        const s_masked1 = b.select(tf32, valid1, s2_1, b.constF32(-1e30));
        const row_m = reduceWave32Max(&b, b.fMax(s_masked0, s_masked1));
        const old_m = b.loadWorkgroup(shared_m, qr);
        const old_l = b.loadWorkgroup(shared_l, qr);
        const has_prev = b.fGt(old_l, b.constF32(0.0));
        const cand_m = b.select(tf32, has_prev, b.fMax(old_m, row_m), row_m);
        const new_m = b.select(tf32, any_valid, cand_m, old_m);
        const a_exp = b.select(tf32, has_prev, b.fsub(old_m, cand_m), b.constF32(0.0));
        const a_valid = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
        const alpha = b.select(tf32, any_valid, a_valid, b.constF32(1.0));
        const p_exp0 = b.select(tf32, valid0, b.fsub(s2_0, new_m), b.constF32(0.0));
        const p_val0 = b.select(tf32, valid0, b.exp2(p_exp0), b.constF32(0.0));
        const p_exp1 = b.select(tf32, valid1, b.fsub(s2_1, new_m), b.constF32(0.0));
        const p_val1 = b.select(tf32, valid1, b.exp2(p_exp1), b.constF32(0.0));
        const p_addr0 = b.uadd(b.umul(qr, b.constU32(p_stride)), lx);
        b.storeWorkgroup(shared_p, p_addr0, b.fConvert(tf16, p_val0));
        b.storeWorkgroup(shared_p, b.uadd(p_addr0, b.constU32(32)), b.fConvert(tf16, p_val1));
        const row_p = reduceWave32(&b, b.fadd(p_val0, p_val1));
        const if_sl0 = b.ifBegin(b.iEqual(lx, b.constU32(0)));
        b.storeWorkgroup(shared_m, qr, new_m);
        b.storeWorkgroup(shared_l, qr, b.select(tf32, any_valid, b.fma(old_l, alpha, row_p), old_l));
        b.storeWorkgroup(shared_alpha, qr, alpha);
        b.ifEnd(if_sl0);
        b.loopContinue(lp_sm);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_sm);
    }
    b.workgroupBarrier();
    // Step 4a: Wave-local 128-bit v4f32 O rescale skip using scalar alpha + vecTimesScalar before loading V (reusing wave-private shared_kv_v4[ly * 64]).
    const if_has_prev_tile = b.ifBegin(b.uGt(k0, kv_lo_min));
    {
        const in16 = b.uLt(lx, b.constU32(16));
        const a_idx = b.select(tu32, in16, b.uadd(qm_row0, lx), qm_row0);
        const a_lane = b.select(tf32, in16, b.loadWorkgroup(shared_alpha, a_idx), b.constF32(1.0));
        const need_f = b.select(tf32, b.fLt(a_lane, b.constF32(1.0)), b.constF32(1.0), b.constF32(0.0));
        const wave_needs_rescale = b.fGt(reduceWave32(&b, need_f), b.constF32(0.0));
        const if_rs = b.ifBegin(wave_needs_rescale);
        const ly_tmp_rs = b.shl32(ly, b.constU32(6));
        const rs_r0 = b.shr32(lx, b.constU32(2));
        const a_s0 = b.loadWorkgroup(shared_alpha, b.uadd(qm_row0, rs_r0));
        const a_s1 = b.loadWorkgroup(shared_alpha, b.uadd(qm_row0, b.uadd(rs_r0, b.constU32(8))));
        const rs_idx0 = b.uadd(ly_tmp_rs, lx);
        inline for (0..2) |ti| {
            b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, ly_tmp_rs), b.loadVar(o_acc_v[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const o0 = b.bitcast(tv4f32, b.loadWorkgroup(shared_kv_v4, rs_idx0));
            b.storeWorkgroup(shared_kv_v4, rs_idx0, b.bitcast(tv4u32, b.vecTimesScalar(tv4f32, o0, a_s0)));
            const rs_idx1 = b.uadd(rs_idx0, b.constU32(32));
            const o1 = b.bitcast(tv4f32, b.loadWorkgroup(shared_kv_v4, rs_idx1));
            b.storeWorkgroup(shared_kv_v4, rs_idx1, b.bitcast(tv4u32, b.vecTimesScalar(tv4f32, o1, a_s1)));
            b.subgroupBarrier();
            b.storeVar(o_acc_v[ti], b.coopMatLoad(mat_c_ty, b.workgroupElemPtr(shared_kv_v4, ly_tmp_rs), b.constU32(4), spv.CoopMatLayout.row_major));
            if (ti == 0) b.subgroupBarrier();
        }
        b.ifEnd(if_rs);
        b.workgroupBarrier();
    }
    b.ifEnd(if_has_prev_tile);
    // Step 4b: Cooperative load V[64, 128] into shared_kv_v4 (4x ds_store_b128) and 8-wave P[32, 64] @ V[64, 128].
    {
        const ld_row0_v = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
        const ld_col_v4_v = b.and32(lx, b.constU32(15));
        const raw_slot_v0 = b.uadd(k0_mod, kr0_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(raw_slot_v0, ring), b.usub(raw_slot_v0, ring), raw_slot_v0));
        b.storeVar(i_v, b.constU32(0));
        const lp_v = b.loopBegin();
        const vs = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_v, b.uLt(vs, b.constU32(4)));
        const kr = b.uadd(ld_row0_v, b.shl32(vs, b.constU32(4)));
        var if_vok = b.ifBegin(b.uLt(kr, tile_len));
        const slot_v_cur = b.loadVar(slot_v, tu32);
        const v_off_b = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot_v_cur), 4), b.u32ToU64(ld_col_v4_v)), 4);
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addrOff(v_head_base, v_off_b)));
        b.elseBegin(&if_vok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_vok);
        b.storeWorkgroup(shared_kv_v4, b.uadd(b.umul(kr, b.constU32(kv_stride_v4)), ld_col_v4_v), b.loadVar(tmp_v4_v, tv4u32));
        b.loopContinue(lp_v);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        const next_sv_raw = b.uadd(b.loadVar(slot_v, tu32), step16_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(next_sv_raw, ring), b.usub(next_sv_raw, ring), next_sv_raw));
        b.loopEnd(lp_v);
        b.workgroupBarrier();
        const p_row_base = b.umul(qm_row0, b.constU32(p_stride));
        const v_col0_v4 = b.shl32(qn, b.constU32(2));
        const v_col1_v4 = b.uadd(v_col0_v4, b.constU32(2));
        b.storeVar(i_v, b.constU32(0));
        const lp_pv = b.loopBegin();
        const pks = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_pv, b.uLt(pks, b.constU32(4)));
        const p_off = b.shl32(pks, b.constU32(4));
        const v_row_base_v4 = b.umul(p_off, b.constU32(kv_stride_v4));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_p, b.uadd(p_row_base, p_off)), b.constU32(p_stride), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, b.uadd(v_row_base_v4, v_col0_v4)), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
        b.storeVar(o_acc_v[0], b.coopMatMulAdd(mat_c_ty, ma, mb0, b.loadVar(o_acc_v[0], mat_c_ty), spv.CoopMatOperands.none));
        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, b.uadd(v_row_base_v4, v_col1_v4)), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
        b.storeVar(o_acc_v[1], b.coopMatMulAdd(mat_c_ty, ma, mb1, b.loadVar(o_acc_v[1], mat_c_ty), spv.CoopMatOperands.none));
        b.loopContinue(lp_pv);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_pv);
    }
    b.workgroupBarrier();
    b.loopContinue(lp_kv);
    b.storeVar(k0_v, b.uadd(b.loadVar(k0_v, tu32), b.constU32(64)));
    const next_k0_raw = b.uadd(b.loadVar(k0_mod_v, tu32), step64_mod);
    b.storeVar(k0_mod_v, b.select(tu32, b.uGe(next_k0_raw, ring), b.usub(next_k0_raw, ring), next_k0_raw));
    b.loopEnd(lp_kv);
    // Epilogue: merge attention sink logit into shared_alpha and write gated v4f32 or v2u32 FP16 outputs from o_acc[0..1] via 1x ds_load_b128 on wave-private shared_kv_v4.
    const if_sink = b.ifBegin(b.logicalAnd(b.iEqual(ly, b.constU32(0)), b.uLt(lx, q_count)));
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, b.uadd(q0, lx), b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, log2e);
    const om = b.loadWorkgroup(shared_m, lx);
    const ol = b.loadWorkgroup(shared_l, lx);
    const has_ol = b.fGt(ol, b.constF32(0.0));
    const gm = b.select(tf32, has_ol, b.fMax(m_sink, om), m_sink);
    const w_exp = b.select(tf32, has_ol, b.fsub(om, gm), b.constF32(0.0));
    const w_o = b.select(tf32, has_ol, b.exp2(w_exp), b.constF32(0.0));
    const gl = b.fma(ol, w_o, b.exp2(b.fsub(m_sink, gm)));
    const scale_o = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(w_o, gl), b.constF32(0.0));
    b.storeWorkgroup(shared_alpha, lx, scale_o);
    b.ifEnd(if_sink);
    b.workgroupBarrier();
    const ly_tmp_ep = b.shl32(ly, b.constU32(6));
    const lr0 = b.shr32(lx, b.constU32(2));
    const c4_v4 = b.and32(lx, b.constU32(3));
    const c4 = b.shl32(c4_v4, b.constU32(2));
    const h_base_col = b.uadd(b.uadd(b.shl32(h, b.constU32(7)), b.shl32(qn, b.constU32(5))), c4);
    inline for (0..2) |ti| {
        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, ly_tmp_ep), b.loadVar(o_acc_v[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        const h_dim_off = if (ti == 0) h_base_col else b.uadd(h_base_col, b.constU32(16));
        b.storeVar(i_v, b.constU32(0));
        const lp_ep = b.loopBegin();
        const es = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_ep, b.uLt(es, b.constU32(2)));
        const lr = b.uadd(lr0, b.shl32(es, b.constU32(3)));
        const qr = b.uadd(qm_row0, lr);
        const if_wr = b.ifBegin(b.uLt(qr, q_count));
        const row = b.uadd(q0, qr);
        const sc_o = b.loadWorkgroup(shared_alpha, qr);
        const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
        const o_v4 = b.bitcast(tv4f32, b.loadWorkgroup(shared_kv_v4, b.uadd(b.uadd(ly_tmp_ep, b.shl32(lr, b.constU32(2))), c4_v4)));
        const o_scaled = b.vecTimesScalar(tv4f32, o_v4, sc_o);
        var out_s: [4]u32 = undefined;
        inline for (0..4) |ci| {
            out_s[ci] = b.fmul(b.compositeExtract(tf32, o_scaled, @intCast(ci)), emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(ci))));
        }
        var if_out_f16 = b.ifBegin(out_is_f16);
        const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
        const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
        b.storeV2U32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), b.compositeConstruct(tv2u32, &.{ p01, p23 }));
        b.elseBegin(&if_out_f16);
        b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
        b.ifEnd(if_out_f16);
        b.ifEnd(if_wr);
        b.loopContinue(lp_ep);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);
        if (ti == 0) b.subgroupBarrier();
    }
    return try b.finish();
}
