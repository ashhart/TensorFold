//! The vision tower's SPIR-V kernels: layer norm, linear with activation, add, 2D RoPE, attention and pooling.

const std = @import("std");
const spv = @import("spv.zig");
const Builder = spv.Builder;
const VitLinearParams = @import("vision.zig").VitLinearParams;
const VitAttnParams = @import("vision.zig").VitAttnParams;
const VitPoolNormParams = @import("vision.zig").VitPoolNormParams;

fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

fn emitWgSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_buf: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_buf, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_buf, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_buf, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_buf, b.constU32(0));
}

// 1-barrier workgroup sum for admitted full-wave32 pipelines (256 threads = 8 full subgroups).
fn emitWgSumWave32(b: *Builder, val_f32: u32, shared_buf: u32) u32 {
    const sg_sum = b.subgroupFAdd(val_f32);
    const if_l0 = b.ifBegin(b.iEqual(b.subgroupLocalId(), b.constU32(0)));
    b.storeWorkgroup(shared_buf, b.subgroupId(), sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();
    var acc = b.constF32(0.0);
    inline for (0..8) |s| acc = b.fadd(acc, b.loadWorkgroup(shared_buf, b.constU32(@intCast(s))));
    return acc;
}

fn emitWgSumMode(b: *Builder, val_f32: u32, lid: u32, shared_buf: u32, comptime full_wave32: bool) u32 {
    return if (full_wave32) emitWgSumWave32(b, val_f32, shared_buf) else emitWgSum(b, val_f32, 256, lid, shared_buf);
}

fn emitGeluTanh(b: *Builder, x: u32) u32 {
    const tf32 = b.typeF32();
    const x2 = b.fmul(x, x);
    const x3 = b.fmul(x2, x);
    const inner_raw = b.fmul(b.constF32(0.7978845608028654), b.fma(b.constF32(0.044715), x3, x));
    const inner = b.fClamp(inner_raw, b.constF32(-15.0), b.constF32(15.0));
    const g = b.fmul(b.fmul(b.constF32(0.5), x), b.fadd(b.constF32(1.0), b.tanh(inner)));
    const hi = b.select(tf32, b.fGe(x, b.constF32(10.0)), x, g);
    return b.select(tf32, b.fLe(x, b.constF32(-10.0)), b.constF32(0.0), hi);
}

fn emitGeluExact(b: *Builder, x: u32) u32 {
    const tf32 = b.typeF32();
    const z = b.fmul(x, b.constF32(0.7071067811865475));
    const sign = b.select(tf32, b.fLt(z, b.constF32(0.0)), b.constF32(-1.0), b.constF32(1.0));
    const a_val = b.fAbs(z);
    const t = b.fdiv(b.constF32(1.0), b.fma(b.constF32(0.3275911), a_val, b.constF32(1.0)));
    var poly = b.fma(b.constF32(1.061405429), t, b.constF32(-1.453152027));
    poly = b.fma(poly, t, b.constF32(1.421413741));
    poly = b.fma(poly, t, b.constF32(-0.284496736));
    poly = b.fma(poly, t, b.constF32(0.254829592));
    poly = b.fmul(poly, t);
    const neg_a2 = b.fneg(b.fmul(a_val, a_val));
    const y = b.fsub(b.constF32(1.0), b.fmul(poly, b.exp(neg_a2)));
    const erf_val = b.select(tf32, b.fGe(a_val, b.constF32(6.0)), sign, b.fmul(sign, y));
    return b.fmul(b.fmul(b.constF32(0.5), x), b.fadd(b.constF32(1.0), erf_val));
}

// Slots: 0=x_f32, 1=w_bf16, 2=b_bf16, 3=out_f32, 4=pack(rows, dim), 5=pack_f32_u32(eps, 0). Grid: (rows, 1, 1).
pub fn buildVitLayerNorm(a: std.mem.Allocator) ![]u32 {
    return buildVitLayerNormImpl(a, false);
}

pub fn buildVitLayerNormWave32(a: std.mem.Allocator) ![]u32 {
    return buildVitLayerNormImpl(a, true);
}

fn buildVitLayerNormImpl(a: std.mem.Allocator, comptime full_wave32: bool) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sum = b.declareWorkgroupArray(tf32, if (full_wave32) 8 else 64);
    // Its own array: subgroup 0's first variance partial must not hit shared_sum[0] while lanes still read the mean.
    const shared_var = b.declareWorkgroupArray(tf32, if (full_wave32) 8 else 64);
    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const b_addr = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const dim = b.loadSlotU32Hi(4);
    const eps = b.loadSlotF32Lo(5);
    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const row_off = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(dim)), 2);
    const x_row = b.addU64(x_addr, row_off);
    const y_row = b.addU64(out_addr, row_off);
    const sum_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, dim));
    b.storeVar(sum_v, b.fadd(b.loadVar(sum_v, tf32), b.loadF32(b.addrF32(x_row, d1))));
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);
    const dim_f = b.uToF(tf32, dim);
    const mean = b.fdiv(emitWgSumMode(&b, b.loadVar(sum_v, tf32), lid, shared_sum, full_wave32), dim_f);
    const var_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, lid);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(d2, dim));
    const diff = b.fsub(b.loadF32(b.addrF32(x_row, d2)), mean);
    b.storeVar(var_v, b.fma(diff, diff, b.loadVar(var_v, tf32)));
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);
    const total_var = emitWgSumMode(&b, b.loadVar(var_v, tf32), lid, shared_var, full_wave32);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_var, dim_f), eps));

    b.storeVar(d_v, lid);
    const lp3 = b.loopBegin();
    const d3 = b.loadVar(d_v, tu32);
    b.loopCond(lp3, b.uLt(d3, dim));
    const norm_x = b.fmul(b.fsub(b.loadF32(b.addrF32(x_row, d3)), mean), inv);
    const wv = b.loadBf16AsF32(b.addrU16(w_addr, d3));
    const bv = b.loadBf16AsF32(b.addrU16(b_addr, d3));
    b.storeF32(b.addrF32(y_row, d3), b.fma(norm_x, wv, bv));
    b.loopContinue(lp3);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp3);

    return try b.finish();
}

// Slots: 0=x_f32, 1=w_bf16, 2=bias_bf16, 3=y_f32, 4=VitLinearParams*. Grid: (ceil(N/4), ceil(rows/4), 1).
pub fn buildVitLinearAct(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const bias_addr = b.loadSlot(2);
    const y_addr = b.loadSlot(3);
    const params = b.loadSlot(4);

    const rows = loadParamU32(&b, params, 0);
    const n_dim = loadParamU32(&b, params, 4);
    const k_dim = loadParamU32(&b, params, 8);
    const has_bias = loadParamU32(&b, params, 12);
    const act = loadParamU32(&b, params, 16);
    const add_res = loadParamU32(&b, params, 20);

    const lane = b.localIdX();
    const wy = b.localIdY();
    const col = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), wy);
    const m0 = b.shl32(b.workgroupIdY(), b.constU32(2));

    const oob = b.ifBegin(b.logicalOr(b.uGe(col, n_dim), b.uGe(m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const nc = b.uMin(tu32, b.constU32(4), b.usub(rows, m0));
    const k64 = b.u32ToU64(k_dim);
    const w_row = b.addU64(w_addr, b.shlU64(b.mulU64(b.u32ToU64(col), k64), 1));

    var x_rows: [4]u32 = undefined;
    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |ri| {
        const r_clamped = b.uadd(m0, b.uMin(tu32, b.constU32(@intCast(ri)), b.usub(nc, b.constU32(1))));
        x_rows[ri] = b.addU64(x_addr, b.shlU64(b.mulU64(b.u32ToU64(r_clamped), k64), 2));
        acc_vars[ri] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const k_v = b.declVarInit(tu32, lane);
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, k_dim));
    const wv = b.loadBf16AsF32(b.addrU16(w_row, k));
    inline for (0..4) |ri| {
        const xv = b.loadF32(b.addrF32(x_rows[ri], k));
        b.storeVar(acc_vars[ri], b.fma(wv, xv, b.loadVar(acc_vars[ri], tf32)));
    }
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
    b.loopEnd(lp_k);

    var sums: [4]u32 = undefined;
    inline for (0..4) |ri| {
        sums[ri] = emitWave32Sum(&b, b.loadVar(acc_vars[ri], tf32));
    }

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const bval = b.select(tf32, b.iNotEqual(has_bias, b.constU32(0)), b.loadBf16AsF32(b.addrU16(bias_addr, col)), b.constF32(0.0));
    const is_act1 = b.iEqual(act, b.constU32(1));
    const is_act2 = b.iEqual(act, b.constU32(2));
    const do_res = b.iNotEqual(add_res, b.constU32(0));
    const n64 = b.u32ToU64(n_dim);
    const col64 = b.u32ToU64(col);

    inline for (0..4) |ri| {
        const if_r = b.ifBegin(b.uLt(b.constU32(@intCast(ri)), nc));
        const base_v = b.fadd(sums[ri], bval);
        const val_v = b.declVarInit(tf32, base_v);
        var if_a1 = b.ifBegin(is_act1);
        b.storeVar(val_v, emitGeluTanh(&b, base_v));
        b.elseBegin(&if_a1);
        const if_a2 = b.ifBegin(is_act2);
        b.storeVar(val_v, emitGeluExact(&b, base_v));
        b.ifEnd(if_a2);
        b.ifEnd(if_a1);

        const row_idx = b.uadd(m0, b.constU32(@intCast(ri)));
        const y_off = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(row_idx), n64), col64), 2);
        const y_ptr = b.addU64(y_addr, y_off);
        const out_v = b.declVarInit(tf32, b.loadVar(val_v, tf32));
        const if_res = b.ifBegin(do_res);
        b.storeVar(out_v, b.fadd(b.loadF32(y_ptr), b.loadVar(out_v, tf32)));
        b.ifEnd(if_res);
        b.storeF32(y_ptr, b.loadVar(out_v, tf32));
        b.ifEnd(if_r);
    }
    b.ifEnd(if_l0);

    return try b.finish();
}

// Slots: 0=dst_f32, 1=src_bf16, 2=pack(count, 0). Grid: (ceil(count/256), 1, 1).
pub fn buildVitAddBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const dst = b.loadSlot(0);
    const src = b.loadSlot(1);
    const count = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    const dptr = b.addrF32(dst, gid);
    const v = b.fadd(b.loadF32(dptr), b.loadBf16AsF32(b.addrU16(src, gid)));
    b.storeF32(dptr, v);

    return try b.finish();
}

// Slots 0..4: qkv_f32, cos_f32, sin_f32, pack(seq_len, heads), pack(head_dim, 0); grid=(heads, seq_len, 1).
pub fn buildVitApplyRopeQk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const qkv = b.loadSlot(0);
    const cos_tbl = b.loadSlot(1);
    const sin_tbl = b.loadSlot(2);
    const seq_len = b.loadSlotU32Lo(3);
    const num_heads = b.loadSlotU32Hi(3);
    const head_dim = b.loadSlotU32Lo(4);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, num_heads), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const dim = b.umul(num_heads, head_dim);
    const half_d = b.shr32(head_dim, b.constU32(1));
    const stride3 = b.umul(b.constU32(3), dim);
    const row_base = b.addU64(qkv, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(stride3)), 2));
    const q_ptr = b.addrF32(row_base, b.umul(head, head_dim));
    const k_ptr = b.addrF32(q_ptr, dim);
    const cs_off = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(half_d)), 2);
    const c_ptr = b.addU64(cos_tbl, cs_off);
    const s_ptr = b.addU64(sin_tbl, cs_off);

    const i_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, half_d));

    const c = b.loadF32(b.addrF32(c_ptr, i));
    const s = b.loadF32(b.addrF32(s_ptr, i));
    const ih = b.uadd(i, half_d);

    const q0 = b.loadF32(b.addrF32(q_ptr, i));
    const q1 = b.loadF32(b.addrF32(q_ptr, ih));
    b.storeF32(b.addrF32(q_ptr, i), b.fsub(b.fmul(q0, c), b.fmul(q1, s)));
    b.storeF32(b.addrF32(q_ptr, ih), b.fadd(b.fmul(q1, c), b.fmul(q0, s)));

    const k0 = b.loadF32(b.addrF32(k_ptr, i));
    const k1 = b.loadF32(b.addrF32(k_ptr, ih));
    b.storeF32(b.addrF32(k_ptr, i), b.fsub(b.fmul(k0, c), b.fmul(k1, s)));
    b.storeF32(b.addrF32(k_ptr, ih), b.fadd(b.fmul(k1, c), b.fmul(k0, s)));

    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    return try b.finish();
}

// Slots: 0=qkv_f32, 1=out_f32, 2=VitAttnParams*. Grid: (num_heads, seq_len, 1).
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
    return buildVitGemma3PoolRmsNormImpl(a, false);
}

pub fn buildVitGemma3PoolRmsNormWave32(a: std.mem.Allocator) ![]u32 {
    return buildVitGemma3PoolRmsNormImpl(a, true);
}

fn buildVitGemma3PoolRmsNormImpl(a: std.mem.Allocator, comptime full_wave32: bool) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, if (full_wave32) 8 else 64);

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

    const total_sq = emitWgSumMode(&b, b.loadVar(sq_v, tf32), lid, shared_sq, full_wave32);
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
