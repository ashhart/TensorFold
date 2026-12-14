//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_DECODE_OUT_F16_BIT = module_owner.ATTN_DECODE_OUT_F16_BIT;
const ATTN_SPLIT_STRIDE = module_owner.ATTN_SPLIT_STRIDE;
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
const loopCondDontUnroll = module_owner.loopCondDontUnroll;
const reduceWave32 = module_owner.reduceWave32;
pub fn buildInk2AttnDecodeReduce(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv2f32 = b.typeV2F32();
    const tv4f32 = b.typeV4F32();
    const split_out_base = b.loadSlot(0);
    const qgrs_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const raw_splits = b.loadSlotU32Lo(3);
    const num_splits = b.and32(raw_splits, b.constU32(0x7FFFFFFF));
    const out_f16 = b.iNotEqual(b.and32(raw_splits, b.constU32(ATTN_DECODE_OUT_F16_BIT)), b.constU32(0));
    const h = b.workgroupIdX();
    const row = b.workgroupIdZ();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.uGe(h, b.constU32(NUM_HEADS)));
    b.ret();
    b.ifEnd(oob);
    const dim0 = b.shl32(lane, b.constU32(2));
    const h_dim_off = b.uadd(b.shl32(h, b.constU32(7)), dim0);
    const h_sp_base = b.umul(b.uadd(b.umul(row, b.constU32(NUM_HEADS)), h), num_splits);
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, b.constF32(LOG2E_F32));
    const gm_v = b.declVarInit(tf32, m_sink);
    const sp_v = b.declVarInit(tu32, b.constU32(0));
    const lp_max = b.loopBegin();
    const sp1 = b.loadVar(sp_v, tu32);
    b.loopCond(lp_max, b.uLt(sp1, num_splits));
    const row1_addr = b.addr2D(split_out_base, b.uadd(h_sp_base, sp1), b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    const m1 = b.loadF32(b.addrF32(row1_addr, b.constU32(HEAD_DIM)));
    const l1 = b.loadF32(b.addrF32(row1_addr, b.constU32(HEAD_DIM + 1)));
    const cur_gm = b.loadVar(gm_v, tf32);
    b.storeVar(gm_v, b.select(tf32, b.fGt(l1, b.constF32(0.0)), b.fMax(cur_gm, m1), cur_gm));
    b.loopContinue(lp_max);
    b.storeVar(sp_v, b.uadd(b.loadVar(sp_v, tu32), b.constU32(1)));
    b.loopEnd(lp_max);
    const gm = b.loadVar(gm_v, tf32);
    const gl_v = b.declVarInit(tf32, b.exp2(b.fsub(m_sink, gm)));
    const acc_v = b.declVarInit(tv4f32, b.constNull(tv4f32));
    b.storeVar(sp_v, b.constU32(0));
    const lp_acc = b.loopBegin();
    const sp2 = b.loadVar(sp_v, tu32);
    b.loopCond(lp_acc, b.uLt(sp2, num_splits));
    const row2_addr = b.addr2D(split_out_base, b.uadd(h_sp_base, sp2), b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    const l2 = b.loadF32(b.addrF32(row2_addr, b.constU32(HEAD_DIM + 1)));
    const if_pos = b.ifBegin(b.fGt(l2, b.constF32(0.0)));
    const m2 = b.loadF32(b.addrF32(row2_addr, b.constU32(HEAD_DIM)));
    const w2 = b.exp2(b.fsub(m2, gm));
    b.storeVar(gl_v, b.fma(l2, w2, b.loadVar(gl_v, tf32)));
    const sp_v4 = b.loadV4F32A(b.addrF32(row2_addr, dim0), 8);
    b.storeVar(acc_v, b.faddT(tv4f32, b.loadVar(acc_v, tv4f32), b.vecTimesScalar(tv4f32, sp_v4, w2)));
    b.ifEnd(if_pos);
    b.loopContinue(lp_acc);
    b.storeVar(sp_v, b.uadd(b.loadVar(sp_v, tu32), b.constU32(1)));
    b.loopEnd(lp_acc);
    const gl = b.loadVar(gl_v, tf32);
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    const acc = b.vecTimesScalar(tv4f32, b.loadVar(acc_v, tv4f32), inv_l);
    const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
    var out_s: [4]u32 = undefined;
    inline for (0..4) |ci| {
        out_s[ci] = b.fmul(b.compositeExtract(tf32, acc, @intCast(ci)), emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(ci))));
    }
    var if_out_f16 = b.ifBegin(out_f16);
    const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
    const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
    b.storeV2U32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), b.compositeConstruct(tv2u32, &.{ p01, p23 }));
    b.elseBegin(&if_out_f16);
    b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
    b.ifEnd(if_out_f16);
    return try b.finish();
}

pub fn buildInk2AttnDecodeMulti(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const shared_k = b.declareWorkgroupArray(tv2u32, 16 * 32);
    const shared_v = b.declareWorkgroupArray(tv2u32, 16 * 32);
    const shared_r = b.declareWorkgroupArray(tf32, 8 * 3 * D_REL);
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
    const rows = b.loadSlotU32Lo(8);
    const kvh = b.workgroupIdX();
    const sp = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(kvh, b.constU32(NUM_KV_HEADS)), b.uGe(sp, num_splits)));
    b.ret();
    b.ifEnd(oob);
    const kv_hi_max = b.uadd(pos0, rows);
    const kv_hi_first = b.uadd(pos0, b.constU32(1));
    const use_sw_first = b.logicalAnd(b.uGt(swa, b.constU32(0)), b.uGt(kv_hi_first, swa));
    const kv_lo_min = b.select(tu32, use_sw_first, b.usub(kv_hi_first, swa), b.constU32(0));
    const total_kv = b.usub(kv_hi_max, kv_lo_min);
    const chunk_v = b.declVarInit(tu32, total_kv);
    const if_ms = b.ifBegin(b.uGt(num_splits, b.constU32(1)));
    b.storeVar(chunk_v, b.udiv32(b.usub(b.uadd(total_kv, num_splits), b.constU32(1)), num_splits));
    b.ifEnd(if_ms);
    const chunk = b.loadVar(chunk_v, tu32);
    const sp_off = b.umul(sp, chunk);
    const sp_lo = b.uadd(kv_lo_min, b.uMin(tu32, sp_off, total_kv));
    const sp_hi = b.uadd(kv_lo_min, b.uMin(tu32, b.uadd(sp_off, chunk), total_kv));
    const row_active = b.uLt(wy, rows);
    const dim0 = b.shl32(lane, b.constU32(2));
    const h0 = b.umul(kvh, b.constU32(3));
    const row_h_base = b.umul(wy, b.constU32(NUM_HEADS));
    const if_empty = b.ifBegin(b.uGe(sp_lo, sp_hi));
    const if_ea = b.ifBegin(row_active);
    inline for (0..3) |qi| {
        const e_hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const e_row = b.uadd(b.umul(b.uadd(row_h_base, e_hq), num_splits), sp);
        const e_addr = b.addr2D(split_out_base, e_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
        b.storeV4F32A(b.addrF32(e_addr, dim0), b.constNull(tv4f32), 8);
        const if_el0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM)), b.constF32(-1e30));
        b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM + 1)), b.constF32(0.0));
        b.ifEnd(if_el0);
    }
    b.ifEnd(if_ea);
    b.ret();
    b.ifEnd(if_empty);
    const row_safe = b.uMin(tu32, wy, b.usub(rows, b.constU32(1)));
    const pos_r = b.uadd(pos0, row_safe);
    const kv_hi_r = b.uadd(pos_r, b.constU32(1));
    const use_sw_r = b.logicalAnd(b.uGt(swa, b.constU32(0)), b.uGt(kv_hi_r, swa));
    const kv_lo_r = b.select(tu32, use_sw_r, b.usub(kv_hi_r, swa), b.constU32(0));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    var q_regs: [3][4]u32 = undefined;
    inline for (0..3) |qi| {
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const hq_dim_off = b.uadd(b.shl32(hq, b.constU32(7)), dim0);
        const q_v2 = b.loadV2U32(b.addr2D(q_base, row_safe, b.constU32(NUM_HEADS * HEAD_DIM), hq_dim_off, 1));
        const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
        const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
        q_regs[qi][0] = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
        q_regs[qi][1] = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
        q_regs[qi][2] = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
        q_regs[qi][3] = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);
    }
    const r_wave_base = b.umul(wy, b.constU32(3 * D_REL));
    const if_sr = b.ifBegin(b.uLt(lane, b.constU32(D_REL)));
    inline for (0..3) |qi| {
        const r_lds_idx = b.uadd(b.uadd(r_wave_base, b.constU32(@intCast(qi * D_REL))), lane);
        var if_hr = b.ifBegin(has_rel_tbl);
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const r_off = b.uadd(b.shl32(hq, b.constU32(4)), lane);
        b.storeWorkgroup(shared_r, r_lds_idx, b.loadF16AsF32(b.addr2D(r_base, row_safe, b.constU32(NUM_HEADS * D_REL), r_off, 1)));
        b.elseBegin(&if_hr);
        b.storeWorkgroup(shared_r, r_lds_idx, b.constF32(0.0));
        b.ifEnd(if_hr);
    }
    b.ifEnd(if_sr);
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
    const k0_v = b.declVarInit(tu32, sp_lo);
    const k0_mod_v = b.declVarInit(tu32, sp_lo);
    const if_km = b.ifBegin(b.uGe(sp_lo, ring));
    b.storeVar(k0_mod_v, b.umod32(sp_lo, ring));
    b.ifEnd(if_km);
    const step_v = b.declVar(tu32);
    const lp_tile = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_tile, b.uLt(k0, sp_hi));
    const tile_end = b.uMin(tu32, b.uadd(k0, b.constU32(16)), sp_hi);
    const tile_len = b.usub(tile_end, k0);
    const k0_mod = b.loadVar(k0_mod_v, tu32);
    inline for (0..2) |ti| {
        const t_ld = b.uadd(b.shl32(wy, b.constU32(1)), b.constU32(@intCast(ti)));
        const if_ld = b.ifBegin(b.uLt(t_ld, tile_len));
        const s_raw = b.uadd(k0_mod, t_ld);
        const slot = b.select(tu32, b.uGe(s_raw, ring), b.usub(s_raw, ring), s_raw);
        const slot_off = b.shlU64(b.u32ToU64(slot), 8);
        const lds_idx = b.uadd(b.shl32(t_ld, b.constU32(5)), lane);
        b.storeWorkgroup(shared_k, lds_idx, b.loadV2U32(b.addrOff(k_lane_base, slot_off)));
        b.storeWorkgroup(shared_v, lds_idx, b.loadV2U32(b.addrOff(v_lane_base, slot_off)));
        b.ifEnd(if_ld);
    }
    b.workgroupBarrier();
    const if_act = b.ifBegin(row_active);
    const is_interior = b.logicalAnd(b.uGe(k0, kv_lo_r), b.uLe(tile_end, kv_hi_r));
    const min_dist = b.select(tu32, is_interior, b.usub(pos_r, b.usub(tile_end, b.constU32(1))), b.constU32(0));
    const is_fast_far = b.logicalAnd(is_interior, b.logicalOr(b.logicalNot(has_rel_tbl), b.uGe(min_dist, b.constU32(REL_EXTENT))));
    var if_far = b.ifBegin(is_fast_far);
    {
        b.storeVar(step_v, b.constU32(0));
        const lp_f = b.loopBegin();
        const st = b.loadVar(step_v, tu32);
        loopCondDontUnroll(&b, lp_f, b.uLt(st, tile_len));
        const lds_i = b.uadd(b.shl32(st, b.constU32(5)), lane);
        const k_v2 = b.loadWorkgroup(shared_k, lds_i);
        const v_v2 = b.loadWorkgroup(shared_v, lds_i);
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
            const s2 = b.fmul(reduceWave32(&b, dot_p), log2e);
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
        b.loopContinue(lp_f);
        b.storeVar(step_v, b.uadd(st, b.constU32(1)));
        b.loopEnd(lp_f);
    }
    b.elseBegin(&if_far);
    {
        inline for (0..3) |qi| {
            b.storeVar(bias_lane_vars[qi], b.constF32(0.0));
        }
        const if_rel = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(lane, tile_len)));
        const kp_l = b.uadd(k0, lane);
        const if_ok_l = b.ifBegin(b.logicalAnd(b.uGe(kp_l, kv_lo_r), b.uLt(kp_l, kv_hi_r)));
        const dist_l = b.usub(pos_r, kp_l);
        const if_ext = b.ifBegin(b.uLt(dist_l, b.constU32(REL_EXTENT)));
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
                const r_idx = b.uadd(r_wave_base, b.constU32(@intCast(qi * D_REL + ri)));
                rb_dot = b.fma(b.loadWorkgroup(shared_r, r_idx), rb_vals[ri], rb_dot);
            }
            b.storeVar(bias_lane_vars[qi], rb_dot);
        }
        b.ifEnd(if_ext);
        b.ifEnd(if_ok_l);
        b.ifEnd(if_rel);
        var bias_lane: [3]u32 = undefined;
        inline for (0..3) |qi| {
            bias_lane[qi] = b.loadVar(bias_lane_vars[qi], tf32);
        }
        b.storeVar(step_v, b.constU32(0));
        const lp_n = b.loopBegin();
        const st = b.loadVar(step_v, tu32);
        loopCondDontUnroll(&b, lp_n, b.uLt(st, tile_len));
        const kp = b.uadd(k0, st);
        const if_kv = b.ifBegin(b.logicalAnd(b.uGe(kp, kv_lo_r), b.uLt(kp, kv_hi_r)));
        const lds_i = b.uadd(b.shl32(st, b.constU32(5)), lane);
        const k_v2 = b.loadWorkgroup(shared_k, lds_i);
        const v_v2 = b.loadWorkgroup(shared_v, lds_i);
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
            const bias_step = b.subgroupShuffle(tf32, bias_lane[qi], st);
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
        b.ifEnd(if_kv);
        b.loopContinue(lp_n);
        b.storeVar(step_v, b.uadd(st, b.constU32(1)));
        b.loopEnd(lp_n);
    }
    b.ifEnd(if_far);
    b.ifEnd(if_act);
    b.workgroupBarrier();
    b.loopContinue(lp_tile);
    const km_next = b.uadd(k0_mod, b.constU32(16));
    b.storeVar(k0_mod_v, b.select(tu32, b.uGe(km_next, ring), b.usub(km_next, ring), km_next));
    b.storeVar(k0_v, b.uadd(k0, b.constU32(16)));
    b.loopEnd(lp_tile);
    const if_wr = b.ifBegin(row_active);
    inline for (0..3) |qi| {
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const out_row = b.uadd(b.umul(b.uadd(row_h_base, hq), num_splits), sp);
        const out_addr = b.addr2D(split_out_base, out_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
        const v4_out = b.compositeConstruct(tv4f32, &.{
            b.loadVar(acc_vars[qi][0], tf32),
            b.loadVar(acc_vars[qi][1], tf32),
            b.loadVar(acc_vars[qi][2], tf32),
            b.loadVar(acc_vars[qi][3], tf32),
        });
        b.storeV4F32A(b.addrF32(out_addr, dim0), v4_out, 8);
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        b.storeF32(b.addrF32(out_addr, b.constU32(HEAD_DIM)), b.loadVar(m_vars[qi], tf32));
        b.storeF32(b.addrF32(out_addr, b.constU32(HEAD_DIM + 1)), b.loadVar(l_vars[qi], tf32));
        b.ifEnd(if_l0);
    }
    b.ifEnd(if_wr);
    return try b.finish();
}
