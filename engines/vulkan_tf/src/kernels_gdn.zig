//! Gated DeltaNet kernels as SPIR-V: the causal conv with SiLU, the recurrence and the gated norm.
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
const Builder = kernels_ops.Builder;
const GDN_FLAG_NORM_PLUS_ONE = kernels_ops.GDN_FLAG_NORM_PLUS_ONE;
const GDN_FLAG_SKIP_L2_NORM = kernels_ops.GDN_FLAG_SKIP_L2_NORM;
const emitLoadWeightDynamic = kernels_ops.emitLoadWeightDynamic;
const emitSigmoid = kernels_ops.emitSigmoid;
const emitSilu = kernels_ops.emitSilu;
const emitWgSum32 = kernels_ops.emitWgSum32;
const loadParamF32 = kernels_ops.loadParamF32;
const loadParamU32 = kernels_ops.loadParamU32;

pub fn buildGdnConv1dSilu(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const qkv_in = b.loadSlot(0);
    const conv_state = b.loadSlot(1);
    const conv_w = b.loadSlot(2);
    const qkv_out = b.loadSlot(3);
    const qkv_dim = b.loadSlotU32Lo(4);
    const seq_len = b.loadSlotU32Hi(4);
    const raw_in_stride = b.loadSlotU32Lo(5);
    const w_dtype = b.loadSlotU32Hi(5);

    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, qkv_dim));
    b.ret();
    b.ifEnd(oob);

    const in_stride = b.select(tu32, b.iEqual(raw_in_stride, b.constU32(0)), qkv_dim, raw_in_stride);
    const w_base = b.shl32(c, b.constU32(2));
    const w0 = emitLoadWeightDynamic(&b, conv_w, w_base, w_dtype);
    const w1 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(1)), w_dtype);
    const w2 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(2)), w_dtype);
    const w3 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(3)), w_dtype);

    const st0_addr = b.addrF32(conv_state, c);
    const st1_addr = b.addrF32(conv_state, b.uadd(qkv_dim, c));
    const st2_addr = b.addrF32(conv_state, b.uadd(b.shl32(qkv_dim, b.constU32(1)), c));

    const h0_v = b.declVarInit(tf32, b.loadF32(st0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(st1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(st2_addr));
    const r_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, seq_len));

    const x = b.loadF32(b.addr2D(qkv_in, r, in_stride, c, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);
    const acc = b.fma(h0, w0, b.fma(h1, w1, b.fma(h2, w2, b.fmul(x, w3))));
    b.storeF32(b.addr2D(qkv_out, r, qkv_dim, c, 2), emitSilu(&b, acc));
    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, x);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    b.storeF32(st0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(st1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(st2_addr, b.loadVar(h2_v, tf32));

    return try b.finish();
}

pub fn buildGdnRecurrence(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 8);

    const qkv_conv = b.loadSlot(0);
    const a_in = b.loadSlot(1);
    const b_in = b.loadSlot(2);
    const a_log = b.loadSlot(3);
    const dt_bias = b.loadSlot(4);
    const state_addr = b.loadSlot(5);
    const out_addr = b.loadSlot(6);
    const params = b.loadSlot(7);

    const nk = loadParamU32(&b, params, 0);
    const nv = loadParamU32(&b, params, 4);
    const dk = loadParamU32(&b, params, 8);
    const dv = loadParamU32(&b, params, 12);
    const seq_len = loadParamU32(&b, params, 16);
    const raw_qkv_stride = loadParamU32(&b, params, 20);
    const raw_a_stride = loadParamU32(&b, params, 24);
    const raw_b_stride = loadParamU32(&b, params, 28);
    const dt_bias_dtype = loadParamU32(&b, params, 32);
    const flags = loadParamU32(&b, params, 36);

    const first_v = b.shl32(b.workgroupIdX(), b.constU32(2));
    const vhead = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(vhead, nv), b.uGe(first_v, dv)));
    b.ret();
    b.ifEnd(oob);

    const nk_dk = b.umul(nk, dk);
    const two_nk_dk = b.shl32(nk_dk, b.constU32(1));
    const default_qkv_stride = b.uadd(two_nk_dk, b.umul(nv, dv));
    const qkv_stride = b.select(tu32, b.iEqual(raw_qkv_stride, b.constU32(0)), default_qkv_stride, raw_qkv_stride);
    const a_stride = b.select(tu32, b.iEqual(raw_a_stride, b.constU32(0)), nv, raw_a_stride);
    const b_stride = b.select(tu32, b.iEqual(raw_b_stride, b.constU32(0)), nv, raw_b_stride);

    const ratio = b.uMax(tu32, b.udiv32(nv, nk), b.constU32(1));
    const khead = b.udiv32(vhead, ratio);
    const do_l2 = b.iEqual(b.and32(flags, b.constU32(GDN_FLAG_SKIP_L2_NORM)), b.constU32(0));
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

    var s_vars: [4][4]u32 = undefined;
    const vh_dv = b.umul(vhead, dv);
    inline for (0..4) |ci| {
        const col = b.uadd(first_v, b.constU32(@intCast(ci)));
        const col_ok = b.uLt(col, dv);
        inline for (0..4) |pi| {
            s_vars[ci][pi] = b.declVarInit(tf32, b.constF32(0.0));
        }
        const if_ld_c = b.ifBegin(col_ok);
        const s_row_addr = b.addU64(state_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(vh_dv, col)), b.u32ToU64(dk)), 2));
        inline for (0..4) |pi| {
            const if_d = b.ifBegin(d_in[pi]);
            b.storeVar(s_vars[ci][pi], b.loadF32(b.addrF32(s_row_addr, d_idx[pi])));
            b.ifEnd(if_d);
        }
        b.ifEnd(if_ld_c);
    }

    var q_vars: [4]u32 = undefined;
    var k_vars: [4]u32 = undefined;
    inline for (0..4) |pi| {
        q_vars[pi] = b.declVar(tf32);
        k_vars[pi] = b.declVar(tf32);
    }

    const q_head_off = b.umul(khead, dk);
    const k_head_off = b.uadd(nk_dk, q_head_off);
    const v_head_off = b.uadd(two_nk_dk, b.umul(vhead, dv));
    const is_lane0 = b.iEqual(lane, b.constU32(0));

    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp_r = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp_r, b.uLt(r, seq_len));

    const row_qkv_base = b.addU64(qkv_conv, b.shlU64(b.mulU64(b.u32ToU64(r), b.u32ToU64(qkv_stride)), 2));
    const q_row_ptr = b.addrF32(row_qkv_base, q_head_off);
    const k_row_ptr = b.addrF32(row_qkv_base, k_head_off);
    const v_row_ptr = b.addrF32(row_qkv_base, v_head_off);

    inline for (0..4) |pi| {
        var if_d = b.ifBegin(d_in[pi]);
        b.storeVar(q_vars[pi], b.loadF32(b.addrF32(q_row_ptr, d_idx[pi])));
        b.storeVar(k_vars[pi], b.loadF32(b.addrF32(k_row_ptr, d_idx[pi])));
        b.elseBegin(&if_d);
        b.storeVar(q_vars[pi], b.constF32(0.0));
        b.storeVar(k_vars[pi], b.constF32(0.0));
        b.ifEnd(if_d);
    }

    const if_l2 = b.ifBegin(do_l2);
    const q0 = b.loadVar(q_vars[0], tf32);
    const q1 = b.loadVar(q_vars[1], tf32);
    const q2 = b.loadVar(q_vars[2], tf32);
    const q3 = b.loadVar(q_vars[3], tf32);
    const sq_q = emitWgSum32(&b, b.fma(q0, q0, b.fma(q1, q1, b.fma(q2, q2, b.fmul(q3, q3)))), shared_red);
    const scale_q = b.fmul(b.inverseSqrt(b.fadd(b.fdiv(sq_q, dk_f), b.constF32(1e-6))), inv_dk);
    b.storeVar(q_vars[0], b.fmul(q0, scale_q));
    b.storeVar(q_vars[1], b.fmul(q1, scale_q));
    b.storeVar(q_vars[2], b.fmul(q2, scale_q));
    b.storeVar(q_vars[3], b.fmul(q3, scale_q));

    const k0 = b.loadVar(k_vars[0], tf32);
    const k1 = b.loadVar(k_vars[1], tf32);
    const k2 = b.loadVar(k_vars[2], tf32);
    const k3 = b.loadVar(k_vars[3], tf32);
    const sq_k = emitWgSum32(&b, b.fma(k0, k0, b.fma(k1, k1, b.fma(k2, k2, b.fmul(k3, k3)))), shared_red);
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

    const av = b.loadF32(b.addr2D(a_in, r, a_stride, vhead, 2));
    const bv = b.loadF32(b.addr2D(b_in, r, b_stride, vhead, 2));
    const shifted = b.fadd(av, dt_bias_val);
    const sp = b.fadd(b.fMax(shifted, b.constF32(0.0)), b.log(b.fadd(b.constF32(1.0), b.exp(b.fneg(b.fAbs(shifted))))));
    const forget = b.exp(b.fneg(b.fmul(exp_a_log, sp)));
    const mix = emitSigmoid(&b, bv);

    const out_cell = b.uadd(b.umul(r, nv), vhead);
    const out_row_ptr = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(out_cell), b.u32ToU64(dv)), 2));

    inline for (0..4) |ci| {
        const col = b.uadd(first_v, b.constU32(@intCast(ci)));
        const if_col = b.ifBegin(b.uLt(col, dv));
        const v_val = b.loadF32(b.addrF32(v_row_ptr, col));

        const t0 = b.fmul(b.loadVar(s_vars[ci][0], tf32), forget);
        const t1 = b.fmul(b.loadVar(s_vars[ci][1], tf32), forget);
        const t2 = b.fmul(b.loadVar(s_vars[ci][2], tf32), forget);
        const t3 = b.fmul(b.loadVar(s_vars[ci][3], tf32), forget);

        const dot_tk = b.fma(t0, kv[0], b.fma(t1, kv[1], b.fma(t2, kv[2], b.fmul(t3, kv[3]))));
        const remembered = emitWgSum32(&b, dot_tk, shared_red);
        const corr = b.fmul(b.fsub(v_val, remembered), mix);

        const nt0 = b.fma(kv[0], corr, t0);
        const nt1 = b.fma(kv[1], corr, t1);
        const nt2 = b.fma(kv[2], corr, t2);
        const nt3 = b.fma(kv[3], corr, t3);

        b.storeVar(s_vars[ci][0], nt0);
        b.storeVar(s_vars[ci][1], nt1);
        b.storeVar(s_vars[ci][2], nt2);
        b.storeVar(s_vars[ci][3], nt3);

        const dot_tq = b.fma(nt0, qv[0], b.fma(nt1, qv[1], b.fma(nt2, qv[2], b.fmul(nt3, qv[3]))));
        const res = emitWgSum32(&b, dot_tq, shared_red);
        const if_w = b.ifBegin(is_lane0);
        b.storeF32(b.addrF32(out_row_ptr, col), res);
        b.ifEnd(if_w);
        b.ifEnd(if_col);
    }

    b.loopContinue(lp_r);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp_r);

    inline for (0..4) |ci| {
        const col = b.uadd(first_v, b.constU32(@intCast(ci)));
        const if_st_c = b.ifBegin(b.uLt(col, dv));
        const s_row_addr = b.addU64(state_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(vh_dv, col)), b.u32ToU64(dk)), 2));
        inline for (0..4) |pi| {
            const if_d = b.ifBegin(d_in[pi]);
            b.storeF32(b.addrF32(s_row_addr, d_idx[pi]), b.loadVar(s_vars[ci][pi], tf32));
            b.ifEnd(if_d);
        }
        b.ifEnd(if_st_c);
    }

    return try b.finish();
}

pub fn buildGdnNormGate(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 8);

    const scan_out = b.loadSlot(0);
    const z_in = b.loadSlot(1);
    const norm_w = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const params = b.loadSlot(4);

    const nv = loadParamU32(&b, params, 0);
    const dv = loadParamU32(&b, params, 4);
    const seq_len = loadParamU32(&b, params, 8);
    const raw_z_stride = loadParamU32(&b, params, 12);
    const w_dtype = loadParamU32(&b, params, 16);
    const flags = loadParamU32(&b, params, 20);
    const eps = loadParamF32(&b, params, 24);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, nv), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const z_stride = b.select(tu32, b.iEqual(raw_z_stride, b.constU32(0)), b.umul(nv, dv), raw_z_stride);
    const cell_bytes = b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, nv), head)), b.u32ToU64(dv)), 2);
    const x_base = b.addU64(scan_out, cell_bytes);
    const out_base = b.addU64(out_addr, cell_bytes);
    const z_base = b.addr2D(z_in, row, z_stride, b.umul(head, dv), 2);

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lane);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, dv));
    const xv1 = b.loadF32(b.addrF32(x_base, d1));
    b.storeVar(sq_v, b.fma(xv1, xv1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum32(&b, b.loadVar(sq_v, tf32), shared_red);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dv)), eps));
    const plus_one = b.iNotEqual(b.and32(flags, b.constU32(GDN_FLAG_NORM_PLUS_ONE)), b.constU32(0));

    b.storeVar(d_v, lane);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(d2, dv));
    const xv2 = b.loadF32(b.addrF32(x_base, d2));
    const zv = b.loadF32(b.addrF32(z_base, d2));
    const wv = emitLoadWeightDynamic(&b, norm_w, d2, w_dtype);
    const w_eff = b.select(tf32, plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    const normed = b.fmul(b.fmul(xv2, inv), w_eff);
    b.storeF32(b.addrF32(out_base, d2), b.fmul(normed, emitSilu(&b, zv)));
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp2);

    return try b.finish();
}
