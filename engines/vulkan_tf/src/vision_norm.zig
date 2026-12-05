//! Operations moved from vision.zig; bodies are unchanged.
const owner = @import("vision.zig");
const std = @import("std");
const Builder = owner.Builder;

pub const VitLinearParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    act: u32,
    add_res: u32,
};

pub const VitAttnParams = extern struct {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
};

pub const VitPoolNormParams = extern struct {
    in_grid: u32,
    out_grid: u32,
    k_pool: u32,
    dim: u32,
    eps: f32,
    _pad: u32 = 0,
};

pub fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

pub fn emitWgSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_buf: u32) u32 {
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

pub fn emitGeluTanh(b: *Builder, x: u32) u32 {
    const tf32 = b.typeF32();
    const x2 = b.fmul(x, x);
    const x3 = b.fmul(x2, x);
    const inner_raw = b.fmul(b.constF32(0.7978845608028654), b.fma(b.constF32(0.044715), x3, x));
    const inner = b.fClamp(inner_raw, b.constF32(-15.0), b.constF32(15.0));
    const g = b.fmul(b.fmul(b.constF32(0.5), x), b.fadd(b.constF32(1.0), b.tanh(inner)));
    const hi = b.select(tf32, b.fGe(x, b.constF32(10.0)), x, g);
    return b.select(tf32, b.fLe(x, b.constF32(-10.0)), b.constF32(0.0), hi);
}

pub fn emitGeluExact(b: *Builder, x: u32) u32 {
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
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_buf = b.declareWorkgroupArray(tf32, 64);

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
    const mean = b.fdiv(emitWgSum(&b, b.loadVar(sum_v, tf32), 256, lid, shared_buf), dim_f);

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

    const total_var = emitWgSum(&b, b.loadVar(var_v, tf32), 256, lid, shared_buf);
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
