//! GQA attention for decode and prefill as SPIR-V, with its packed-vector loads and stores.
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
const ATTN_FLAG_Q_STRIDED_GATE = kernels_ops.ATTN_FLAG_Q_STRIDED_GATE;
const Builder = kernels_ops.Builder;
const LOG2E_F32 = kernels_ops.LOG2E_F32;
const emitSigmoidFast = kernels_ops.emitSigmoidFast;
const emitWave32Sum = kernels_ops.emitWave32Sum;
const loadParamF32 = kernels_ops.loadParamF32;
const loadParamU32 = kernels_ops.loadParamU32;

pub fn emitLoadPackedF16Vec(b: *Builder, comptime elems_per_lane: u32, base_ptr: u32, lane: u32, out_vals: *[8]u32) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    if (elems_per_lane == 8) {
        const vec_addr = b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 4));
        const raw = b.loadV4U32A(vec_addr, 4);
        inline for (0..4) |pi| {
            const pair = b.unpackF16Pair(b.compositeExtract(tu32, raw, @intCast(pi)));
            out_vals[pi * 2] = b.compositeExtract(tf32, pair, 0);
            out_vals[pi * 2 + 1] = b.compositeExtract(tf32, pair, 1);
        }
    } else if (elems_per_lane == 4) {
        const vec_addr = b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 3));
        const raw = b.loadPsb(b.typeV2U32(), vec_addr, 4);
        inline for (0..2) |pi| {
            const pair = b.unpackF16Pair(b.compositeExtract(tu32, raw, @intCast(pi)));
            out_vals[pi * 2] = b.compositeExtract(tf32, pair, 0);
            out_vals[pi * 2 + 1] = b.compositeExtract(tf32, pair, 1);
        }
    } else if (elems_per_lane == 2) {
        const vec_addr = b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 2));
        const pair = b.unpackF16Pair(b.loadU32(vec_addr));
        out_vals[0] = b.compositeExtract(tf32, pair, 0);
        out_vals[1] = b.compositeExtract(tf32, pair, 1);
    }
}

pub fn emitLoadF32Vec(b: *Builder, comptime elems_per_lane: u32, base_ptr: u32, lane: u32, out_vals: *[8]u32) void {
    const tf32 = b.typeF32();
    if (elems_per_lane == 8) {
        const lane_off = b.shlU64(b.u32ToU64(lane), 5);
        const v0 = b.loadV4F32A(b.addU64(base_ptr, lane_off), 4);
        const v1 = b.loadV4F32A(b.addU64(base_ptr, b.addU64(lane_off, b.constU64(16))), 4);
        inline for (0..4) |i| {
            out_vals[i] = b.compositeExtract(tf32, v0, @intCast(i));
            out_vals[4 + i] = b.compositeExtract(tf32, v1, @intCast(i));
        }
    } else if (elems_per_lane == 4) {
        const v0 = b.loadV4F32A(b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 4)), 4);
        inline for (0..4) |i| {
            out_vals[i] = b.compositeExtract(tf32, v0, @intCast(i));
        }
    } else if (elems_per_lane == 2) {
        const v0 = b.loadPsb(b.typeV2F32(), b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 3)), 4);
        out_vals[0] = b.compositeExtract(tf32, v0, 0);
        out_vals[1] = b.compositeExtract(tf32, v0, 1);
    }
}

pub fn emitStoreF32Vec(b: *Builder, comptime elems_per_lane: u32, base_ptr: u32, lane: u32, vals: *const [8]u32) void {
    if (elems_per_lane == 8) {
        const tv4 = b.typeV4F32();
        const lane_off = b.shlU64(b.u32ToU64(lane), 5);
        const v0 = b.compositeConstruct(tv4, vals[0..4]);
        const v1 = b.compositeConstruct(tv4, vals[4..8]);
        b.storeV4F32A(b.addU64(base_ptr, lane_off), v0, 4);
        b.storeV4F32A(b.addU64(base_ptr, b.addU64(lane_off, b.constU64(16))), v1, 4);
    } else if (elems_per_lane == 4) {
        const tv4 = b.typeV4F32();
        const v0 = b.compositeConstruct(tv4, vals[0..4]);
        b.storeV4F32A(b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 4)), v0, 4);
    } else if (elems_per_lane == 2) {
        const tv2 = b.typeV2F32();
        const v0 = b.compositeConstruct(tv2, vals[0..2]);
        b.storePsb(tv2, b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 3)), v0, 4);
    }
}

pub fn emitGqaFastPath(
    b: *Builder,
    comptime elems_per_lane: u32,
    q_base: u32,
    k_cache: u32,
    v_cache: u32,
    out_base: u32,
    gate_addr: u32,
    gate_base: u32,
    scale: u32,
    softcap: u32,
    has_softcap: u32,
    sw_start: u32,
    eff_kv_len: u32,
    kv_row_stride64: u32,
    kh_off64: u32,
    lane: u32,
    wy: u32,
    shared_acc: u32,
    shared_m: u32,
    shared_l: u32,
    q_vars: *const [8]u32,
    acc_vars: *const [8]u32,
    m_v: u32,
    l_v: u32,
    t_v: u32,
    score_v: u32,
    alpha_v: u32,
    prob_v: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();
    const log2e = b.constF32(LOG2E_F32);

    var q_raw: [8]u32 = undefined;
    emitLoadF32Vec(b, elems_per_lane, q_base, lane, &q_raw);
    inline for (0..elems_per_lane) |i| {
        b.storeVar(q_vars[i], b.fmul(q_raw[i], scale));
        b.storeVar(acc_vars[i], b.constF32(0.0));
    }

    b.storeVar(m_v, b.constF32(-3.4028234e38));
    b.storeVar(l_v, b.constF32(0.0));
    b.storeVar(t_v, b.uadd(sw_start, wy));

    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, eff_kv_len));

    const kv_elem64 = b.addU64(b.mulU64(b.u32ToU64(t), kv_row_stride64), kh_off64);
    const k_ptr = b.addU64(k_cache, b.shlU64(kv_elem64, 1));
    const v_ptr = b.addU64(v_cache, b.shlU64(kv_elem64, 1));

    var k_vals: [8]u32 = undefined;
    emitLoadPackedF16Vec(b, elems_per_lane, k_ptr, lane, &k_vals);

    var dot = b.fmul(b.loadVar(q_vars[0], tf32), k_vals[0]);
    inline for (1..elems_per_lane) |i| {
        dot = b.fma(b.loadVar(q_vars[i], tf32), k_vals[i], dot);
    }

    b.storeVar(score_v, emitWave32Sum(b, dot));
    const if_sc = b.ifBegin(has_softcap);
    const raw_sc = b.loadVar(score_v, tf32);
    const clamped = b.fClamp(b.fdiv(raw_sc, softcap), b.constF32(-15.0), b.constF32(15.0));
    b.storeVar(score_v, b.fmul(softcap, b.tanh(clamped)));
    b.ifEnd(if_sc);

    const s2 = b.fmul(b.loadVar(score_v, tf32), log2e);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, s2);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, s2);
    const a_val = b.exp2(b.fsub(cur_m, new_m));
    const p_val = b.exp2(b.fsub(s2, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_first);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    var v_vals: [8]u32 = undefined;
    emitLoadPackedF16Vec(b, elems_per_lane, v_ptr, lane, &v_vals);
    inline for (0..elems_per_lane) |i| {
        const cur_a = b.loadVar(acc_vars[i], tf32);
        b.storeVar(acc_vars[i], b.fma(cur_a, alpha, b.fmul(prob, v_vals[i])));
    }

    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp_t);

    // Write each wave's final (m, l, acc) to LDS once in bank-conflict-free lane-contiguous layout
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);

    const wy_base = b.umul(wy, b.constU32(elems_per_lane * 32));
    inline for (0..elems_per_lane) |i| {
        const slot = b.uadd(b.uadd(wy_base, b.constU32(@intCast(i * 32))), lane);
        b.storeWorkgroup(shared_acc, slot, b.loadVar(acc_vars[i], tf32));
    }
    b.workgroupBarrier();

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [8]u32 = undefined;
    var ls: [8]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..8) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }

    var ws: [8]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..8) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const raw_w = b.exp2(b.fsub(ms[s], gm));
        ws[s] = b.select(tf32, pos_l, raw_w, b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..8) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    var out_vals: [8]u32 = undefined;
    inline for (0..elems_per_lane) |i| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(i * 32)), lane)), ws[0]);
        inline for (1..8) |s| {
            const slot = b.uadd(b.constU32(@intCast((s * elems_per_lane + i) * 32)), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, slot), ws[s], o);
        }
        b.storeVar(acc_vars[i], o);
    }

    const if_g = b.ifBegin(b.iNotEqual(gate_addr, b.constU64(0)));
    var g_vals: [8]u32 = undefined;
    emitLoadF32Vec(b, elems_per_lane, gate_base, lane, &g_vals);
    inline for (0..elems_per_lane) |i| {
        b.storeVar(acc_vars[i], b.fmul(b.loadVar(acc_vars[i], tf32), emitSigmoidFast(b, g_vals[i])));
    }
    b.ifEnd(if_g);

    inline for (0..elems_per_lane) |i| {
        out_vals[i] = b.loadVar(acc_vars[i], tf32);
    }
    emitStoreF32Vec(b, elems_per_lane, out_base, lane, &out_vals);
    b.ifEnd(if_w0);
}

pub fn buildGqaAttnImpl(a: std.mem.Allocator, comptime is_prefill: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_acc = b.declareWorkgroupArray(tf32, 2048);
    const shared_m = b.declareWorkgroupArray(tf32, 8);
    const shared_l = b.declareWorkgroupArray(tf32, 8);

    const q_addr = b.loadSlot(0);
    const k_cache = b.loadSlot(1);
    const v_cache = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const gate_addr = b.loadSlot(4);
    const params = b.loadSlot(5);
    const flags = b.loadSlotU32Lo(7);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const kv_len_param = loadParamU32(&b, params, 12);
    const max_seq = loadParamU32(&b, params, 16);
    const sliding_window = loadParamU32(&b, params, 20);
    const scale = loadParamF32(&b, params, 24);
    const softcap = loadParamF32(&b, params, 28);

    const head = b.workgroupIdX();
    const lane = b.localIdX();
    const wy = b.localIdY();

    var q_idx: u32 = undefined;
    var eff_kv_len: u32 = undefined;
    if (is_prefill) {
        q_idx = b.workgroupIdY();
        const start_pos = b.loadSlotU32Lo(6);
        const seq_guard = b.loadSlotU32Hi(6);
        const seq_oob = b.logicalAnd(b.iNotEqual(seq_guard, b.constU32(0)), b.uGe(q_idx, seq_guard));
        const oob = b.ifBegin(b.logicalOr(b.uGe(head, n_heads), seq_oob));
        b.ret();
        b.ifEnd(oob);
        const raw_kv_len = b.uadd(b.uadd(start_pos, q_idx), b.constU32(1));
        eff_kv_len = b.select(tu32, b.iNotEqual(max_seq, b.constU32(0)), b.uMin(tu32, raw_kv_len, max_seq), raw_kv_len);
    } else {
        q_idx = b.constU32(0);
        const oob = b.ifBegin(b.uGe(head, n_heads));
        b.ret();
        b.ifEnd(oob);
        eff_kv_len = kv_len_param;
    }

    const gqa_ratio = b.uMax(tu32, b.udiv32(n_heads, n_kv_heads), b.constU32(1));
    const kv_head = b.udiv32(head, gqa_ratio);
    const q_strided_gate = b.iNotEqual(b.and32(flags, b.constU32(ATTN_FLAG_Q_STRIDED_GATE)), b.constU32(0));
    const q_head_stride = b.select(tu32, q_strided_gate, b.shl32(head_dim, b.constU32(1)), head_dim);
    const head_linear = b.uadd(b.umul(q_idx, n_heads), head);

    const q_base = b.addU64(q_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));
    const out_base = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(head_dim)), 2));
    const gate_base = b.addU64(gate_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));

    const use_sw = b.logicalAnd(b.uGt(sliding_window, b.constU32(0)), b.uGt(eff_kv_len, sliding_window));
    const sw_start = b.select(tu32, use_sw, b.usub(eff_kv_len, sliding_window), b.constU32(0));
    const kv_row_stride64 = b.u32ToU64(b.umul(n_kv_heads, head_dim));
    const kh_off64 = b.u32ToU64(b.umul(kv_head, head_dim));
    const has_softcap = b.fGt(softcap, b.constF32(0.0));

    // Shared VGPR-backed function vars reused across all head_dim paths
    var q_vars: [8]u32 = undefined;
    var acc_vars: [8]u32 = undefined;
    inline for (0..8) |i| {
        q_vars[i] = b.declVar(tf32);
        acc_vars[i] = b.declVar(tf32);
    }
    const m_v = b.declVar(tf32);
    const l_v = b.declVar(tf32);
    const t_v = b.declVar(tu32);
    const score_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);

    var if_256 = b.ifBegin(b.iEqual(head_dim, b.constU32(256)));
    emitGqaFastPath(&b, 8, q_base, k_cache, v_cache, out_base, gate_addr, gate_base, scale, softcap, has_softcap, sw_start, eff_kv_len, kv_row_stride64, kh_off64, lane, wy, shared_acc, shared_m, shared_l, &q_vars, &acc_vars, m_v, l_v, t_v, score_v, alpha_v, prob_v);
    b.elseBegin(&if_256);

    var if_128 = b.ifBegin(b.iEqual(head_dim, b.constU32(128)));
    emitGqaFastPath(&b, 4, q_base, k_cache, v_cache, out_base, gate_addr, gate_base, scale, softcap, has_softcap, sw_start, eff_kv_len, kv_row_stride64, kh_off64, lane, wy, shared_acc, shared_m, shared_l, &q_vars, &acc_vars, m_v, l_v, t_v, score_v, alpha_v, prob_v);
    b.elseBegin(&if_128);

    var if_64 = b.ifBegin(b.iEqual(head_dim, b.constU32(64)));
    emitGqaFastPath(&b, 2, q_base, k_cache, v_cache, out_base, gate_addr, gate_base, scale, softcap, has_softcap, sw_start, eff_kv_len, kv_row_stride64, kh_off64, lane, wy, shared_acc, shared_m, shared_l, &q_vars, &acc_vars, m_v, l_v, t_v, score_v, alpha_v, prob_v);
    b.elseBegin(&if_64);

    // Generic fallback for non-standard head_dim up to 512
    const active_waves = b.select(tu32, b.uLe(head_dim, b.constU32(256)), b.constU32(8), b.constU32(4));
    const log2e = b.constF32(LOG2E_F32);
    const d_v = b.declVar(tu32);
    const dot_v = b.declVar(tf32);
    b.storeVar(m_v, b.constF32(-3.4028234e38));
    b.storeVar(l_v, b.constF32(0.0));

    const if_act = b.ifBegin(b.uLt(wy, active_waves));
    const acc_row_base = b.umul(wy, head_dim);
    b.storeVar(d_v, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(shared_acc, b.uadd(acc_row_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    b.storeVar(t_v, b.uadd(sw_start, wy));
    const lp_tg = b.loopBegin();
    const tg = b.loadVar(t_v, tu32);
    b.loopCond(lp_tg, b.uLt(tg, eff_kv_len));

    const kv_elem64 = b.addU64(b.mulU64(b.u32ToU64(tg), kv_row_stride64), kh_off64);
    const k_ptr = b.addU64(k_cache, b.shlU64(kv_elem64, 1));
    const v_ptr = b.addU64(v_cache, b.shlU64(kv_elem64, 1));

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_dg = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_dg, b.uLt(dd, head_dim));
    const qd = b.fmul(b.loadF32(b.addrF32(q_base, dd)), scale);
    const kd = b.loadF16AsF32(b.addrF16(k_ptr, dd));
    b.storeVar(dot_v, b.fma(qd, kd, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_dg);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_dg);

    b.storeVar(score_v, emitWave32Sum(&b, b.loadVar(dot_v, tf32)));
    const if_scg = b.ifBegin(has_softcap);
    const raw_sc = b.loadVar(score_v, tf32);
    const clamped = b.fClamp(b.fdiv(raw_sc, softcap), b.constF32(-15.0), b.constF32(15.0));
    b.storeVar(score_v, b.fmul(softcap, b.tanh(clamped)));
    b.ifEnd(if_scg);

    const s2 = b.fmul(b.loadVar(score_v, tf32), log2e);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_fg = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, s2);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_fg);
    const new_m = b.fMax(cur_m, s2);
    const a_val = b.exp2(b.fsub(cur_m, new_m));
    const p_val = b.exp2(b.fsub(s2, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_fg);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    b.storeVar(d_v, lane);
    const lp_vg = b.loopBegin();
    const dv_i = b.loadVar(d_v, tu32);
    b.loopCond(lp_vg, b.uLt(dv_i, head_dim));
    const acc_idx = b.uadd(acc_row_base, dv_i);
    const vv = b.loadF16AsF32(b.addrF16(v_ptr, dv_i));
    const prev_acc = b.loadWorkgroup(shared_acc, acc_idx);
    b.storeWorkgroup(shared_acc, acc_idx, b.fma(prev_acc, alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_vg);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_vg);

    b.loopContinue(lp_tg);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), active_waves));
    b.loopEnd(lp_tg);
    b.ifEnd(if_act);

    const if_gl0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_gl0);
    b.workgroupBarrier();

    const if_gw0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [8]u32 = undefined;
    var ls: [8]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..8) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }
    var ws: [8]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..8) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp2(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..8) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    const out_v = b.declVar(tf32);
    const has_gate = b.iNotEqual(gate_addr, b.constU64(0));
    b.storeVar(d_v, lane);
    const lp_og = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_og, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..8) |s| {
        const in_aw = b.uLt(b.constU32(@intCast(s)), active_waves);
        const s_off = b.select(tu32, in_aw, b.uadd(b.umul(b.constU32(@intCast(s)), head_dim), dout), b.constU32(0));
        o = b.fma(b.loadWorkgroup(shared_acc, s_off), ws[s], o);
    }
    b.storeVar(out_v, o);
    const if_gg = b.ifBegin(has_gate);
    const gv = b.loadF32(b.addrF32(gate_base, dout));
    b.storeVar(out_v, b.fmul(b.loadVar(out_v, tf32), emitSigmoidFast(&b, gv)));
    b.ifEnd(if_gg);
    b.storeF32(b.addrF32(out_base, dout), b.loadVar(out_v, tf32));
    b.loopContinue(lp_og);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_og);
    b.ifEnd(if_gw0);

    b.ifEnd(if_64);
    b.ifEnd(if_128);
    b.ifEnd(if_256);

    return try b.finish();
}

pub fn buildGqaDecodeAttn(a: std.mem.Allocator) ![]u32 {
    return buildGqaAttnImpl(a, false);
}

pub fn buildGqaPrefillAttn(a: std.mem.Allocator) ![]u32 {
    return buildGqaAttnImpl(a, true);
}
