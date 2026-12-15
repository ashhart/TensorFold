pub const std = @import("std");
pub const gpu = @import("gpu.zig");
pub const os = @import("os.zig");
pub const spv = @import("spv.zig");
pub const cfg_mod = @import("config.zig");
pub const w_mod = @import("weights.zig");
pub const model_mod = @import("model.zig");
pub const kops = @import("kernels_ops.zig");
pub const samp_mod = @import("sampler.zig");

pub const Builder = spv.Builder;
pub const Buffer = gpu.Buffer;
pub const BufferRef = gpu.BufferRef;
pub const Pipeline = gpu.Pipeline;
pub const Model = model_mod.Model;
pub const ModelConfig = cfg_mod.ModelConfig;
pub const ModelWeights = w_mod.ModelWeights;
pub const LinearWeight = w_mod.LinearWeight;
pub const NormWeight = w_mod.NormWeight;
pub const ceilDiv = kops.ceilDiv;

pub const ForkRopeParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    rows: u32,
    max_suffix: u32,
    suffix_stream_elems: u32,
    flags: u32,
    eps: f32,
    norm_dtype: u32,
    rope_mscale: f32,
    _pad: u32 = 0,
};

pub const ForkAttnParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rows: u32,
    prefix_len: u32,
    suffix_stream_elems: u32,
    sliding_window: u32,
    flags: u32,
    scale: f32,
    softcap: f32,
};

pub const BatchGdnConvParams = extern struct {
    qkv_dim: u32,
    rows: u32,
    conv_stream_elems: u32,
    w_dtype: u32,
};

pub const BatchGdnRecParams = extern struct {
    nk: u32,
    nv: u32,
    dk: u32,
    dv: u32,
    rows: u32,
    state_stream_elems: u32,
    dt_bias_dtype: u32,
    flags: u32,
};

pub fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn emitLoadWeightDynamic(b: *Builder, base_addr: u32, idx_u32: u32, dtype_u32: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVar(tf32);
    var if0 = b.ifBegin(b.iEqual(dtype_u32, b.constU32(0)));
    b.storeVar(out_v, b.loadF32(b.addrF32(base_addr, idx_u32)));
    b.elseBegin(&if0);
    var if1 = b.ifBegin(b.iEqual(dtype_u32, b.constU32(1)));
    b.storeVar(out_v, b.loadF16AsF32(b.addrF16(base_addr, idx_u32)));
    b.elseBegin(&if1);
    b.storeVar(out_v, b.loadBf16AsF32(b.addrU16(base_addr, idx_u32)));
    b.ifEnd(if1);
    b.ifEnd(if0);
    return b.loadVar(out_v, tf32);
}

pub fn emitSilu(b: *Builder, x: u32) u32 {
    return b.fdiv(x, b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

pub fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

pub fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

pub fn emitWgSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_sq: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_sq, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_sq, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_sq, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_sq, b.constU32(0));
}

pub fn emitHeadNormRope(
    b: *Builder,
    shared_vec: u32,
    shared_sq: u32,
    lid: u32,
    vec_base: u32,
    norm_w: u32,
    inv_freq: u32,
    head_dim: u32,
    half_r: u32,
    token_pos: u32,
    eps: u32,
    norm_dtype: u32,
    mscale: u32,
    is_interleaved: u32,
    norm_plus_one: u32,
    do_rope: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const d_v = b.declVarInit(tu32, lid);
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));

    const lp_l = b.loopBegin();
    const dl = b.loadVar(d_v, tu32);
    b.loopCond(lp_l, b.uLt(dl, head_dim));
    const v = b.loadF32(b.addrF32(vec_base, dl));
    b.storeWorkgroup(shared_vec, dl, v);
    b.storeVar(sq_v, b.fma(v, v, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_l);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_l);

    const if_nm = b.ifBegin(b.iNotEqual(norm_w, b.constU64(0)));
    const tot_sq = emitWgSum(b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(tot_sq, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, head_dim));
    const wv = emitLoadWeightDynamic(b, norm_w, dn, norm_dtype);
    const we = b.select(tf32, norm_plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    b.storeWorkgroup(shared_vec, dn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dn), inv), we));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_n);
    b.ifEnd(if_nm);
    b.workgroupBarrier();

    const if_rp = b.ifBegin(do_rope);
    b.storeVar(d_v, lid);
    const lp_r = b.loopBegin();
    const dr = b.loadVar(d_v, tu32);
    b.loopCond(lp_r, b.uLt(dr, half_r));
    const ang = b.fmul(token_pos, b.loadF32(b.addrF32(inv_freq, dr)));
    const cs = b.fmul(b.cos(ang), mscale);
    const sn = b.fmul(b.sin(ang), mscale);
    const idx0 = b.select(tu32, is_interleaved, b.shl32(dr, b.constU32(1)), dr);
    const idx1 = b.select(tu32, is_interleaved, b.uadd(idx0, b.constU32(1)), b.uadd(dr, half_r));
    const x0 = b.loadWorkgroup(shared_vec, idx0);
    const x1 = b.loadWorkgroup(shared_vec, idx1);
    b.storeWorkgroup(shared_vec, idx0, b.fsub(b.fmul(x0, cs), b.fmul(x1, sn)));
    b.storeWorkgroup(shared_vec, idx1, b.fadd(b.fmul(x1, cs), b.fmul(x0, sn)));
    b.loopContinue(lp_r);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_r);
    b.ifEnd(if_rp);
    b.workgroupBarrier();
}

// Per-row forked RoPE + Q/K RMSNorm + per-stream suffix KV write. Grid: (n_heads + n_kv_heads, rows, 1).
