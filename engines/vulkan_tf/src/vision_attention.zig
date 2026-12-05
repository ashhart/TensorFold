//! Operations moved from vision.zig; bodies are unchanged.
const owner = @import("vision.zig");
const std = @import("std");
const Builder = owner.Builder;
const loadParamU32 = owner.loadParamU32;
const loadParamF32 = owner.loadParamF32;
const emitWave32Sum = owner.emitWave32Sum;
const emitWgSum = owner.emitWgSum;

pub fn buildVitBidirAttn(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);
    const shared_acc = b.declareWorkgroupArray(tf32, 1024);

    const qkv = b.loadSlot(0);
    const out_addr = b.loadSlot(1);
    const params = b.loadSlot(2);

    const seq_len = loadParamU32(&b, params, 0);
    const num_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const scale = loadParamF32(&b, params, 12);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, num_heads), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const dim = b.umul(num_heads, head_dim);
    const stride3 = b.umul(b.constU32(3), dim);
    const head_off = b.umul(head, head_dim);
    const q_ptr = b.addrF32(b.addU64(qkv, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(stride3)), 2)), head_off);

    const wy_base = b.shl32(wy, b.constU32(8));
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
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const t_v = b.declVarInit(tu32, wy);

    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, seq_len));

    const t_row = b.addU64(qkv, b.shlU64(b.mulU64(b.u32ToU64(t), b.u32ToU64(stride3)), 2));
    const k_ptr = b.addrF32(t_row, b.uadd(dim, head_off));
    const v_ptr = b.addrF32(k_ptr, dim);

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_d = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(dd, head_dim));
    const qv = b.fmul(b.loadF32(b.addrF32(q_ptr, dd)), scale);
    const kv = b.loadF32(b.addrF32(k_ptr, dd));
    b.storeVar(dot_v, b.fma(qv, kv, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_d);

    const score = emitWave32Sum(&b, b.loadVar(dot_v, tf32));
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, score);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, score);
    const a_val = b.exp(b.fsub(cur_m, new_m));
    const p_val = b.exp(b.fsub(score, new_m));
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
    const slot = b.uadd(wy_base, dv);
    const prev_a = b.loadWorkgroup(shared_acc, slot);
    const vv = b.loadF32(b.addrF32(v_ptr, dv));
    b.storeWorkgroup(shared_acc, slot, b.fma(prev_a, alpha, b.fmul(prob, vv)));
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

    const dst = b.addrF32(b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(dim)), 2)), head_off);
    b.storeVar(d_v, lane);
    const lp_o = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_o, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..4) |s| {
        o = b.fma(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(s * 256)), dout)), ws[s], o);
    }
    b.storeF32(b.addrF32(dst, dout), o);
    b.loopContinue(lp_o);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_o);
    b.ifEnd(if_w0);

    return try b.finish();
}

// Slots: 0=x_f32, 1=norm_w_plus1_bf16, 2=out_f32, 3=VitPoolNormParams*. Grid: (out_grid * out_grid, 1, 1).
pub fn buildVitGemma3PoolRmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const params = b.loadSlot(3);

    const in_grid = loadParamU32(&b, params, 0);
    const out_grid = loadParamU32(&b, params, 4);
    const k_pool = loadParamU32(&b, params, 8);
    const dim = loadParamU32(&b, params, 12);
    const eps = loadParamF32(&b, params, 16);

    const out_idx = b.workgroupIdX();
    const lid = b.localIdX();
    const n_out = b.umul(out_grid, out_grid);
    const oob = b.ifBegin(b.uGe(out_idx, n_out));
    b.ret();
    b.ifEnd(oob);

    const oy = b.udiv32(out_idx, out_grid);
    const ox = b.umod32(out_idx, out_grid);
    const inv_area = b.fdiv(b.constF32(1.0), b.uToF(tf32, b.umul(k_pool, k_pool)));
    const dst_row = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(out_idx), b.u32ToU64(dim)), 2));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const dy_v = b.declVar(tu32);
    const dx_v = b.declVar(tu32);
    const acc_v = b.declVar(tf32);

    const lp_d = b.loopBegin();
    const d = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(d, dim));

    b.storeVar(acc_v, b.constF32(0.0));
    b.storeVar(dy_v, b.constU32(0));
    const lp_y = b.loopBegin();
    const dy = b.loadVar(dy_v, tu32);
    b.loopCond(lp_y, b.uLt(dy, k_pool));

    const iy = b.uadd(b.umul(oy, k_pool), dy);
    b.storeVar(dx_v, b.constU32(0));
    const lp_x = b.loopBegin();
    const dx = b.loadVar(dx_v, tu32);
    b.loopCond(lp_x, b.uLt(dx, k_pool));

    const ix = b.uadd(b.umul(ox, k_pool), dx);
    const tok_idx = b.uadd(b.umul(iy, in_grid), ix);
    const xv = b.loadF32(b.addr2D(x_addr, tok_idx, dim, d, 2));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), xv));

    b.loopContinue(lp_x);
    b.storeVar(dx_v, b.uadd(b.loadVar(dx_v, tu32), b.constU32(1)));
    b.loopEnd(lp_x);

    b.loopContinue(lp_y);
    b.storeVar(dy_v, b.uadd(b.loadVar(dy_v, tu32), b.constU32(1)));
    b.loopEnd(lp_y);

    const avg = b.fmul(b.loadVar(acc_v, tf32), inv_area);
    b.storeF32(b.addrF32(dst_row, d), avg);
    b.storeVar(sq_v, b.fma(avg, avg, b.loadVar(sq_v, tf32)));

    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp_d);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));

    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, dim));
    const ptr = b.addrF32(dst_row, dn);
    const wv = b.loadBf16AsF32(b.addrU16(w_addr, dn));
    b.storeF32(ptr, b.fmul(b.fmul(b.loadF32(ptr), inv), wv));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp_n);

    return try b.finish();
}
