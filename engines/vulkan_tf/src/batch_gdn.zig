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

pub fn buildGdnConv1dBatched(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const qkv_in = b.loadSlot(0);
    const conv_states = b.loadSlot(1);
    const conv_w = b.loadSlot(2);
    const qkv_out = b.loadSlot(3);
    const row_streams = b.loadSlot(4);
    const params = b.loadSlot(5);

    const qkv_dim = loadParamU32(&b, params, 0);
    const rows = loadParamU32(&b, params, 4);
    const conv_stream_elems = loadParamU32(&b, params, 8);
    const w_dtype = loadParamU32(&b, params, 12);

    const c = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(c, qkv_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const sid = b.loadU32(b.addrU32(row_streams, row));
    const st_base = b.addU64(conv_states, b.shlU64(b.mulU64(b.u32ToU64(sid), b.u32ToU64(conv_stream_elems)), 2));

    const w_base = b.shl32(c, b.constU32(2));
    const w0 = emitLoadWeightDynamic(&b, conv_w, w_base, w_dtype);
    const w1 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(1)), w_dtype);
    const w2 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(2)), w_dtype);
    const w3 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(3)), w_dtype);

    const st0 = b.addrF32(st_base, c);
    const st1 = b.addrF32(st_base, b.uadd(qkv_dim, c));
    const st2 = b.addrF32(st_base, b.uadd(b.shl32(qkv_dim, b.constU32(1)), c));
    const h0 = b.loadF32(st0);
    const h1 = b.loadF32(st1);
    const h2 = b.loadF32(st2);
    const x = b.loadF32(b.addr2D(qkv_in, row, qkv_dim, c, 2));

    const acc = b.fma(h0, w0, b.fma(h1, w1, b.fma(h2, w2, b.fmul(x, w3))));
    b.storeF32(b.addr2D(qkv_out, row, qkv_dim, c, 2), emitSilu(&b, acc));
    b.storeF32(st0, h1);
    b.storeF32(st1, h2);
    b.storeF32(st2, x);

    return try b.finish();
}

// Batched 1-step GDN recurrence across active streams. Grid: (ceil(dv/4), nv, rows).
pub fn buildGdnRecurrenceBatched(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const qkv_conv = b.loadSlot(0);
    const a_in = b.loadSlot(1);
    const b_in = b.loadSlot(2);
    const a_log = b.loadSlot(3);
    const dt_bias = b.loadSlot(4);
    const states_addr = b.loadSlot(5);
    const out_addr = b.loadSlot(6);
    const row_streams = b.loadSlot(7);
    const params = b.loadSlot(8);

    const nk = loadParamU32(&b, params, 0);
    const nv = loadParamU32(&b, params, 4);
    const dk = loadParamU32(&b, params, 8);
    const dv = loadParamU32(&b, params, 12);
    const rows = loadParamU32(&b, params, 16);
    const state_stream_elems = loadParamU32(&b, params, 20);
    const dt_bias_dtype = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);

    const first_v = b.shl32(b.workgroupIdX(), b.constU32(2));
    const vhead = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(vhead, nv), b.uGe(first_v, dv)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const sid = b.loadU32(b.addrU32(row_streams, row));
    const state_addr = b.addU64(states_addr, b.shlU64(b.mulU64(b.u32ToU64(sid), b.u32ToU64(state_stream_elems)), 2));

    const nk_dk = b.umul(nk, dk);
    const two_nk_dk = b.shl32(nk_dk, b.constU32(1));
    const qkv_stride = b.uadd(two_nk_dk, b.umul(nv, dv));
    const ratio = b.uMax(tu32, b.udiv32(nv, nk), b.constU32(1));
    const khead = b.udiv32(vhead, ratio);
    const do_l2 = b.iEqual(b.and32(flags, b.constU32(kops.GDN_FLAG_SKIP_L2_NORM)), b.constU32(0));
    const dk_f = b.uToF(tf32, dk);
    const inv_dk = b.fdiv(b.constF32(1.0), dk_f);
    const rsqrt_dk = b.inverseSqrt(dk_f);

    const exp_a_log = b.exp(b.loadF32(b.addrF32(a_log, vhead)));
    const dt_bias_val = emitLoadWeightDynamic(&b, dt_bias, vhead, dt_bias_dtype);

    const d_idx = [4]u32{
        lane,
        b.uadd(lane, b.constU32(32)),
        b.uadd(lane, b.constU32(64)),
        b.uadd(lane, b.constU32(96)),
    };
    const d_in = [4]u32{
        b.uLt(d_idx[0], dk),
        b.uLt(d_idx[1], dk),
        b.uLt(d_idx[2], dk),
        b.uLt(d_idx[3], dk),
    };

    const row_qkv_base = b.addU64(qkv_conv, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(qkv_stride)), 2));
    const q_row_ptr = b.addrF32(row_qkv_base, b.umul(khead, dk));
    const k_row_ptr = b.addrF32(row_qkv_base, b.uadd(nk_dk, b.umul(khead, dk)));
    const v_row_ptr = b.addrF32(row_qkv_base, b.uadd(two_nk_dk, b.umul(vhead, dv)));

    var q_vars: [4]u32 = undefined;
    var k_vars: [4]u32 = undefined;
    inline for (0..4) |pi| {
        q_vars[pi] = b.declVarInit(tf32, b.constF32(0.0));
        k_vars[pi] = b.declVarInit(tf32, b.constF32(0.0));
        const if_d = b.ifBegin(d_in[pi]);
        b.storeVar(q_vars[pi], b.loadF32(b.addrF32(q_row_ptr, d_idx[pi])));
        b.storeVar(k_vars[pi], b.loadF32(b.addrF32(k_row_ptr, d_idx[pi])));
        b.ifEnd(if_d);
    }

    const if_l2 = b.ifBegin(do_l2);
    const q0 = b.loadVar(q_vars[0], tf32);
    const q1 = b.loadVar(q_vars[1], tf32);
    const q2 = b.loadVar(q_vars[2], tf32);
    const q3 = b.loadVar(q_vars[3], tf32);
    const sq_q = emitWave32Sum(&b, b.fma(q0, q0, b.fma(q1, q1, b.fma(q2, q2, b.fmul(q3, q3)))));
    const scale_q = b.fmul(b.inverseSqrt(b.fadd(b.fdiv(sq_q, dk_f), b.constF32(1e-6))), inv_dk);
    b.storeVar(q_vars[0], b.fmul(q0, scale_q));
    b.storeVar(q_vars[1], b.fmul(q1, scale_q));
    b.storeVar(q_vars[2], b.fmul(q2, scale_q));
    b.storeVar(q_vars[3], b.fmul(q3, scale_q));

    const k0 = b.loadVar(k_vars[0], tf32);
    const k1 = b.loadVar(k_vars[1], tf32);
    const k2 = b.loadVar(k_vars[2], tf32);
    const k3 = b.loadVar(k_vars[3], tf32);
    const sq_k = emitWave32Sum(&b, b.fma(k0, k0, b.fma(k1, k1, b.fma(k2, k2, b.fmul(k3, k3)))));
    const scale_k = b.fmul(b.inverseSqrt(b.fadd(b.fdiv(sq_k, dk_f), b.constF32(1e-6))), rsqrt_dk);
    b.storeVar(k_vars[0], b.fmul(k0, scale_k));
    b.storeVar(k_vars[1], b.fmul(k1, scale_k));
    b.storeVar(k_vars[2], b.fmul(k2, scale_k));
    b.storeVar(k_vars[3], b.fmul(k3, scale_k));
    b.ifEnd(if_l2);

    const qv = [4]u32{
        b.loadVar(q_vars[0], tf32),
        b.loadVar(q_vars[1], tf32),
        b.loadVar(q_vars[2], tf32),
        b.loadVar(q_vars[3], tf32),
    };
    const kv = [4]u32{
        b.loadVar(k_vars[0], tf32),
        b.loadVar(k_vars[1], tf32),
        b.loadVar(k_vars[2], tf32),
        b.loadVar(k_vars[3], tf32),
    };

    const av = b.loadF32(b.addr2D(a_in, row, nv, vhead, 2));
    const bv = b.loadF32(b.addr2D(b_in, row, nv, vhead, 2));
    const shifted = b.fadd(av, dt_bias_val);
    const sp = b.fadd(b.fMax(shifted, b.constF32(0.0)), b.log(b.fadd(b.constF32(1.0), b.exp(b.fneg(b.fAbs(shifted))))));
    const forget = b.exp(b.fneg(b.fmul(exp_a_log, sp)));
    const mix = emitSigmoid(&b, bv);

    const out_row_ptr = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, nv), vhead)), b.u32ToU64(dv)), 2));
    const vh_dv = b.umul(vhead, dv);
    const is_lane0 = b.iEqual(lane, b.constU32(0));

    inline for (0..4) |ci| {
        const col = b.uadd(first_v, b.constU32(@intCast(ci)));
        const if_col = b.ifBegin(b.uLt(col, dv));
        const s_row_addr = b.addU64(state_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(vh_dv, col)), b.u32ToU64(dk)), 2));
        var sv: [4]u32 = undefined;
        inline for (0..4) |pi| {
            sv[pi] = b.declVarInit(tf32, b.constF32(0.0));
            const if_d = b.ifBegin(d_in[pi]);
            b.storeVar(sv[pi], b.loadF32(b.addrF32(s_row_addr, d_idx[pi])));
            b.ifEnd(if_d);
        }

        const t0 = b.fmul(b.loadVar(sv[0], tf32), forget);
        const t1 = b.fmul(b.loadVar(sv[1], tf32), forget);
        const t2 = b.fmul(b.loadVar(sv[2], tf32), forget);
        const t3 = b.fmul(b.loadVar(sv[3], tf32), forget);

        const dot_tk = b.fma(t0, kv[0], b.fma(t1, kv[1], b.fma(t2, kv[2], b.fmul(t3, kv[3]))));
        const remembered = emitWave32Sum(&b, dot_tk);
        const v_val = b.loadF32(b.addrF32(v_row_ptr, col));
        const corr = b.fmul(b.fsub(v_val, remembered), mix);

        const nt0 = b.fma(kv[0], corr, t0);
        const nt1 = b.fma(kv[1], corr, t1);
        const nt2 = b.fma(kv[2], corr, t2);
        const nt3 = b.fma(kv[3], corr, t3);

        const nts = [4]u32{ nt0, nt1, nt2, nt3 };
        inline for (0..4) |pi| {
            const if_d = b.ifBegin(d_in[pi]);
            b.storeF32(b.addrF32(s_row_addr, d_idx[pi]), nts[pi]);
            b.ifEnd(if_d);
        }

        const dot_tq = b.fma(nt0, qv[0], b.fma(nt1, qv[1], b.fma(nt2, qv[2], b.fmul(nt3, qv[3]))));
        const res = emitWave32Sum(&b, dot_tq);
        const if_w = b.ifBegin(is_lane0);
        b.storeF32(b.addrF32(out_row_ptr, col), res);
        b.ifEnd(if_w);
        b.ifEnd(if_col);
    }

    return try b.finish();
}
