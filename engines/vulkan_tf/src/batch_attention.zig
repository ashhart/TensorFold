const common = @import("batch_shader_common.zig");
const std = common.std;
const gpu = common.gpu;
const os = common.os;
const spv = common.spv;
const cfg_mod = common.cfg_mod;
const w_mod = common.w_mod;
const model_mod = common.model_mod;
const kops = common.kops;
const samp_mod = common.samp_mod;
const Builder = common.Builder;
const Buffer = common.Buffer;
const BufferRef = common.BufferRef;
const Pipeline = common.Pipeline;
const Model = common.Model;
const ModelConfig = common.ModelConfig;
const ModelWeights = common.ModelWeights;
const LinearWeight = common.LinearWeight;
const NormWeight = common.NormWeight;
const ceilDiv = common.ceilDiv;
const ForkRopeParams = common.ForkRopeParams;
const ForkAttnParams = common.ForkAttnParams;
const BatchGdnConvParams = common.BatchGdnConvParams;
const BatchGdnRecParams = common.BatchGdnRecParams;
const loadParamU32 = common.loadParamU32;
const loadParamF32 = common.loadParamF32;
const emitLoadWeightDynamic = common.emitLoadWeightDynamic;
const emitSilu = common.emitSilu;
const emitSigmoid = common.emitSigmoid;
const emitWave32Sum = common.emitWave32Sum;
const emitWgSum = common.emitWgSum;
const emitHeadNormRope = common.emitHeadNormRope;

pub fn buildGqaAttnForked(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);
    const shared_acc = b.declareWorkgroupArray(tf32, 2048);

    const q_addr = b.loadSlot(0);
    const k_prefix = b.loadSlot(1);
    const v_prefix = b.loadSlot(2);
    const k_suffix = b.loadSlot(3);
    const v_suffix = b.loadSlot(4);
    const seq_lens_u32 = b.loadSlot(5);
    const row_streams_u32 = b.loadSlot(6);
    const out_addr = b.loadSlot(7);
    const gate_addr = b.loadSlot(8);
    const params = b.loadSlot(9);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const rows = loadParamU32(&b, params, 12);
    const prefix_len = loadParamU32(&b, params, 16);
    const suffix_stream_elems = loadParamU32(&b, params, 20);
    const sliding_window = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);
    const scale = loadParamF32(&b, params, 32);
    const softcap = loadParamF32(&b, params, 36);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, n_heads), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const ratio = b.uMax(tu32, b.udiv32(n_heads, n_kv_heads), b.constU32(1));
    const kv_head = b.udiv32(head, ratio);
    const q_strided_gate = b.iNotEqual(b.and32(flags, b.constU32(kops.ATTN_FLAG_Q_STRIDED_GATE)), b.constU32(0));
    const q_head_stride = b.select(tu32, q_strided_gate, b.shl32(head_dim, b.constU32(1)), head_dim);
    const head_linear = b.uadd(b.umul(row, n_heads), head);

    const q_base = b.addU64(q_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));
    const out_base = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(head_dim)), 2));
    const gate_base = b.addU64(gate_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));

    const sid = b.loadU32(b.addrU32(row_streams_u32, row));
    const suffix_len = b.loadU32(b.addrU32(seq_lens_u32, row));
    const total_kv = b.uadd(prefix_len, suffix_len);
    const use_sw = b.logicalAnd(b.uGt(sliding_window, b.constU32(0)), b.uGt(total_kv, sliding_window));
    const sw_start = b.select(tu32, use_sw, b.usub(total_kv, sliding_window), b.constU32(0));

    const kv_row_stride64 = b.u32ToU64(b.umul(n_kv_heads, head_dim));
    const kh_off64 = b.u32ToU64(b.umul(kv_head, head_dim));
    const stream_byte_off = b.shlU64(b.mulU64(b.u32ToU64(sid), b.u32ToU64(suffix_stream_elems)), 1);
    const ks_stream = b.addU64(k_suffix, stream_byte_off);
    const vs_stream = b.addU64(v_suffix, stream_byte_off);
    const has_softcap = b.fGt(softcap, b.constF32(0.0));

    const wy_base = b.umul(wy, head_dim);
    const d_v = b.declVarInit(tu32, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(shared_acc, b.uadd(wy_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const dot_v = b.declVar(tf32);
    const score_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const kp_v = b.declVar(b.typeU64());
    const vp_v = b.declVar(b.typeU64());

    const t_v = b.declVarInit(tu32, b.uadd(sw_start, wy));
    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, total_kv));

    var if_p = b.ifBegin(b.uLt(t, prefix_len));
    const pe = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(t), kv_row_stride64), kh_off64), 1);
    b.storeVar(kp_v, b.addU64(k_prefix, pe));
    b.storeVar(vp_v, b.addU64(v_prefix, pe));
    b.elseBegin(&if_p);
    const st_idx = b.usub(t, prefix_len);
    const se = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(st_idx), kv_row_stride64), kh_off64), 1);
    b.storeVar(kp_v, b.addU64(ks_stream, se));
    b.storeVar(vp_v, b.addU64(vs_stream, se));
    b.ifEnd(if_p);

    const kp = b.loadVar(kp_v, b.typeU64());
    const vp = b.loadVar(vp_v, b.typeU64());

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_d = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(dd, head_dim));
    const qd = b.fmul(b.loadF32(b.addrF32(q_base, dd)), scale);
    const kd = b.loadF16AsF32(b.addrF16(kp, dd));
    b.storeVar(dot_v, b.fma(qd, kd, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_d);

    b.storeVar(score_v, emitWave32Sum(&b, b.loadVar(dot_v, tf32)));
    const if_sc = b.ifBegin(has_softcap);
    const raw_sc = b.loadVar(score_v, tf32);
    const clamped = b.fClamp(b.fdiv(raw_sc, softcap), b.constF32(-15.0), b.constF32(15.0));
    b.storeVar(score_v, b.fmul(softcap, b.tanh(clamped)));
    b.ifEnd(if_sc);

    const sc = b.loadVar(score_v, tf32);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, sc);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, sc);
    const a_val = b.exp(b.fsub(cur_m, new_m));
    const p_val = b.exp(b.fsub(sc, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_first);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    b.storeVar(d_v, lane);
    const lp_v = b.loopBegin();
    const dv = b.loadVar(d_v, tu32);
    b.loopCond(lp_v, b.uLt(dv, head_dim));
    const a_idx = b.uadd(wy_base, dv);
    const prev_a = b.loadWorkgroup(shared_acc, a_idx);
    const vv = b.loadF16AsF32(b.addrF16(vp, dv));
    b.storeWorkgroup(shared_acc, a_idx, b.fma(prev_a, alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_v);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_v);

    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_t);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..4) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }
    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..4) |s| ws[s] = b.fmul(ws[s], inv_l);

    const out_v = b.declVar(tf32);
    const has_gate = b.iNotEqual(gate_addr, b.constU64(0));
    b.storeVar(d_v, lane);
    const lp_o = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_o, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..4) |s| {
        const s_off = b.uadd(b.umul(b.constU32(@intCast(s)), head_dim), dout);
        o = b.fma(b.loadWorkgroup(shared_acc, s_off), ws[s], o);
    }
    b.storeVar(out_v, o);
    const if_g = b.ifBegin(has_gate);
    const gv = b.loadF32(b.addrF32(gate_base, dout));
    b.storeVar(out_v, b.fmul(b.loadVar(out_v, tf32), emitSigmoid(&b, gv)));
    b.ifEnd(if_g);
    b.storeF32(b.addrF32(out_base, dout), b.loadVar(out_v, tf32));
    b.loopContinue(lp_o);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_o);
    b.ifEnd(if_w0);

    return try b.finish();
}

// Batched 1-step GDN Conv1d + SiLU across active streams. Grid: (ceil(qkv_dim/256), rows, 1).
