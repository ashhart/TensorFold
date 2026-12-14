//! Ergo shader layouts and shared emission helpers.
const std = @import("std");
const spv = @import("spv.zig");
const Builder = spv.Builder;

pub const WG_SIZE: u32 = 256;
pub const QK_WG_SIZE: u32 = 64;
pub const MAX_ROUTER_EXPERTS: u32 = 1024;
pub const MAX_ROUTER_TOPK: u32 = 32;
pub const MAX_HEAD_DIM: u32 = 512;

pub const ERGO_RES_FLAG_HAS_SHARED: u32 = 1 << 0;
pub const ERGO_RES_FLAG_OUT_BF16: u32 = 1 << 1;
pub const ERGO_RES_FLAG_ROUND_NEXT_BF16: u32 = 1 << 2;

pub const ERGO_QK_FLAG_IS_LOCAL: u32 = 1 << 0;
pub const ERGO_QK_FLAG_ROUND_BF16: u32 = 1 << 1;

pub const ERGO_RELU2_FLAG_ROUND_BF16: u32 = 1 << 0;

pub const ErgoResidualNormParams = extern struct {
    hidden: u32,
    rows: u32,
    eps: f32 = 1e-12,
    flags: u32 = ERGO_RES_FLAG_ROUND_NEXT_BF16,
    post_w_dtype: u32 = 2, // 0=f32, 1=f16, 2=bf16
    next_w_dtype: u32 = 2,
    shared_scale_dtype: u32 = 2,
    _pad0: u32 = 0,
};

pub const ErgoQkRopeParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos: u32,
    rows: u32,
    ring_size: u32, // 0 = linear KV cache (pos+row), >0 = ring buffer ((pos+row) % ring_size)
    flags: u32, // ERGO_QK_FLAG_*
    norm_dtype: u32 = 2,
    rope_theta: f32 = 1_000_000.0,
    eps: f32 = 1e-12,
    qk_scale: f32 = 1.0,
};

pub const ErgoRouterParams = extern struct {
    num_experts: u32,
    top_k: u32,
    rows: u32,
    bias_dtype: u32 = 0, // 0=f32, 1=f16, 2=bf16
    routed_scaling_factor: f32 = 2.8284271247461903,
    _pad0: u32 = 0,
};

pub const ErgoExpertSumParams = extern struct {
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    rows: u32,
    eps: f32 = 1e-12,
    scale_dtype: u32 = 2, // 0=f32, 1=f16, 2=bf16
    round_bf16: u32 = 1,
    _pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ErgoResidualNormParams) != 32 or @offsetOf(ErgoResidualNormParams, "shared_scale_dtype") != 24) @compileError("ErgoResidualNormParams layout mismatch");
    if (@sizeOf(ErgoQkRopeParams) != 44 or @offsetOf(ErgoQkRopeParams, "qk_scale") != 40) @compileError("ErgoQkRopeParams layout mismatch");
    if (@sizeOf(ErgoRouterParams) != 24 or @offsetOf(ErgoRouterParams, "routed_scaling_factor") != 16) @compileError("ErgoRouterParams layout mismatch");
    if (@sizeOf(ErgoExpertSumParams) != 32 or @offsetOf(ErgoExpertSumParams, "round_bf16") != 24) @compileError("ErgoExpertSumParams layout mismatch");
}

pub fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn emitBf16RoundF32(b: *Builder, x_f32: u32) u32 {
    return b.bf16ToF32(b.f32ToBf16(x_f32));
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

pub fn emitLdsSum256(b: *Builder, val_f32: u32, sm_red: u32, tid: u32) u32 {
    b.storeWorkgroup(sm_red, tid, val_f32);
    b.workgroupBarrier();
    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |step| {
        const if_lo = b.ifBegin(b.uLt(tid, b.constU32(step)));
        const a = b.loadWorkgroup(sm_red, tid);
        const c = b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(step)));
        b.storeWorkgroup(sm_red, tid, b.fadd(a, c));
        b.ifEnd(if_lo);
        b.workgroupBarrier();
    }
    return b.loadWorkgroup(sm_red, b.constU32(0));
}

pub fn emitLdsSum64(b: *Builder, val_f32: u32, sm_red: u32, tid: u32) u32 {
    b.storeWorkgroup(sm_red, tid, val_f32);
    b.workgroupBarrier();
    inline for (.{ 32, 16, 8, 4, 2, 1 }) |step| {
        const if_lo = b.ifBegin(b.uLt(tid, b.constU32(step)));
        const a = b.loadWorkgroup(sm_red, tid);
        const c = b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(step)));
        b.storeWorkgroup(sm_red, tid, b.fadd(a, c));
        b.ifEnd(if_lo);
        b.workgroupBarrier();
    }
    return b.loadWorkgroup(sm_red, b.constU32(0));
}
