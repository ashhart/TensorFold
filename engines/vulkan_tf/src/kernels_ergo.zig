// Exact Amazon-FMR/Ergo (ErgoForCausalLM) Vulkan SPIR-V compute kernels.
// Matches ERGO_TENSORFOLD_SPEC.md 1:1:
//   - rms_norm_eps = 1e-12
//   - FP32 residual stream with gated spherical ErgoResidual (precomputed alpha/beta)
//   - Per-head QK RMSNorm (BF16-rounded) + 3:1 local interleaved-pair (2i, 2i+1) FP32 RoPE / global NoPE
//   - Sigmoid + router_bias top-8 router with routed_scaling_factor = 2*sqrt(2)
//   - Non-gated ReLU^2 activation (L0 dense FFN & L1..63 shared expert)
//   - Per-expert output RMSNorm (eps=1e-12, BF16-rounded) BEFORE weighted top-8 FP32 sum
// All kernels are AMD Vulkan 1.2-1.4 wave32/wave64 safe via LDS reductions.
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
    if (@sizeOf(ErgoQkRopeParams) != 40 or @offsetOf(ErgoQkRopeParams, "eps") != 36) @compileError("ErgoQkRopeParams layout mismatch");
    if (@sizeOf(ErgoRouterParams) != 24 or @offsetOf(ErgoRouterParams, "routed_scaling_factor") != 16) @compileError("ErgoRouterParams layout mismatch");
    if (@sizeOf(ErgoExpertSumParams) != 32 or @offsetOf(ErgoExpertSumParams, "round_bf16") != 24) @compileError("ErgoExpertSumParams layout mismatch");
}

fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn emitBf16RoundF32(b: *Builder, x_f32: u32) u32 {
    return b.bf16ToF32(b.f32ToBf16(x_f32));
}

fn emitLoadWeightDynamic(b: *Builder, base_addr: u32, idx_u32: u32, dtype_u32: u32) u32 {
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

fn emitLdsSum256(b: *Builder, val_f32: u32, sm_red: u32, tid: u32) u32 {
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

fn emitLdsSum64(b: *Builder, val_f32: u32, sm_red: u32, tid: u32) u32 {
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

// ============================================================================
// 0. spvErgoRmsNormBf16: Entry RMSNorm keeping residual untouched in FP32
//    h = bf16(rms_norm_f32(x, w, eps))
//    Slots: 0=x_f32, 1=w, 2=out_f32, 3=pack(hidden, rows), 4=pack_f32_u32(eps, w_dtype)
//    Grid: (rows, 1, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvErgoRmsNormBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const hidden = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);
    const w_dtype = b.loadSlotU32Hi(4);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addr2D(x_base, row, hidden, b.constU32(0), 2);
    const out_row = b.addr2D(out_base, row, hidden, b.constU32(0), 2);

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const b1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(b1, hidden));
    const d1 = b.uadd(b1, tid);
    const if1 = b.ifBegin(b.uLt(d1, hidden));
    const xv = b.loadF32(b.addrF32(x_row, d1));
    b.storeVar(sq_v, b.fma(xv, xv, b.loadVar(sq_v, tf32)));
    b.ifEnd(if1);
    b.subgroupBarrier();
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp1);

    const total_sq = emitLdsSum256(&b, b.loadVar(sq_v, tf32), sm_red, tid);
    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, hidden)), eps));

    b.storeVar(d_v, b.constU32(0));
    const lp2 = b.loopBegin();
    const b2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(b2, hidden));
    const d2 = b.uadd(b2, tid);
    const if2 = b.ifBegin(b.uLt(d2, hidden));
    const x2 = b.loadF32(b.addrF32(x_row, d2));
    const w2 = emitLoadWeightDynamic(&b, w_base, d2, w_dtype);
    const y2 = emitBf16RoundF32(&b, b.fmul(b.fmul(x2, inv_rms), w2));
    b.storeF32(b.addrF32(out_row, d2), y2);
    b.ifEnd(if2);
    b.subgroupBarrier();
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp2);

    return try b.finish();
}

// ============================================================================
// 1. spvErgoResidualNorm: Fused Sublayer Boundary (ERGO_TENSORFOLD_SPEC.md §3.3)
//    1) Optional shared: s_norm = bf16(rms_norm_f32(shared, shared_scale, eps));
//                        branch = bf16(f32(branch) + f32(s_norm))
//    2) branch_norm = rms_norm_f32(branch, post_w, eps)
//    3) residual_out = alpha * branch_norm + beta * residual  (kept in FP32!)
//    4) next_input = bf16(rms_norm_f32(residual_out, next_w, eps))
//    Slots:
//      0=branch_f32, 1=residual_f32, 2=post_w, 3=alpha_f32, 4=beta_f32,
//      5=next_w, 6=next_in_out, 7=shared_f32(or 0), 8=shared_scale(or 0),
//      9=ErgoResidualNormParams*
//    Grid: (rows, 1, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvErgoResidualNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);

    const branch_base = b.loadSlot(0);
    const res_base = b.loadSlot(1);
    const post_w_base = b.loadSlot(2);
    const alpha_base = b.loadSlot(3);
    const beta_base = b.loadSlot(4);
    const next_w_base = b.loadSlot(5);
    const next_in_base = b.loadSlot(6);
    const shared_base = b.loadSlot(7);
    const shared_sc_base = b.loadSlot(8);
    const params = b.loadSlot(9);

    const hidden = loadParamU32(&b, params, 0);
    const rows = loadParamU32(&b, params, 4);
    const eps = loadParamF32(&b, params, 8);
    const flags = loadParamU32(&b, params, 12);
    const post_w_dtype = loadParamU32(&b, params, 16);
    const next_w_dtype = loadParamU32(&b, params, 20);
    const shared_sc_dtype = loadParamU32(&b, params, 24);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const has_shared = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(ERGO_RES_FLAG_HAS_SHARED)), b.constU32(0)),
        b.iNotEqual(shared_base, b.constU64(0)),
    );
    const out_bf16 = b.iNotEqual(b.and32(flags, b.constU32(ERGO_RES_FLAG_OUT_BF16)), b.constU32(0));
    const round_next = b.iNotEqual(b.and32(flags, b.constU32(ERGO_RES_FLAG_ROUND_NEXT_BF16)), b.constU32(0));

    const branch_row = b.addr2D(branch_base, row, hidden, b.constU32(0), 2);
    const res_row = b.addr2D(res_base, row, hidden, b.constU32(0), 2);
    const inv_h = b.fdiv(b.constF32(1.0), b.uToF(tf32, hidden));

    const sq_b_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);

    // Step 1: If shared provided, RMSNorm(shared, shared_scale, eps) -> bf16, merge into branch -> bf16,
    // accumulating sq_b simultaneously. Otherwise simply accumulate sq_b from branch.
    var if_sh = b.ifBegin(has_shared);
    const shared_row = b.addr2D(shared_base, row, hidden, b.constU32(0), 2);
    const sq_s_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, b.constU32(0));
    const lp_sh1 = b.loopBegin();
    const bs1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_sh1, b.uLt(bs1, hidden));
    const ds1 = b.uadd(bs1, tid);
    const if_s1 = b.ifBegin(b.uLt(ds1, hidden));
    const sv1 = b.loadF32(b.addrF32(shared_row, ds1));
    b.storeVar(sq_s_v, b.fma(sv1, sv1, b.loadVar(sq_s_v, tf32)));
    b.ifEnd(if_s1);
    b.subgroupBarrier();
    b.loopContinue(lp_sh1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_sh1);

    const total_sq_s = emitLdsSum256(&b, b.loadVar(sq_s_v, tf32), sm_red, tid);
    const inv_s = b.inverseSqrt(b.fma(total_sq_s, inv_h, eps));

    b.storeVar(d_v, b.constU32(0));
    const lp_sh2 = b.loopBegin();
    const bs2 = b.loadVar(d_v, tu32);
    b.loopCond(lp_sh2, b.uLt(bs2, hidden));
    const ds2 = b.uadd(bs2, tid);
    const if_s2 = b.ifBegin(b.uLt(ds2, hidden));
    const sv2 = b.loadF32(b.addrF32(shared_row, ds2));
    const sw2 = emitLoadWeightDynamic(&b, shared_sc_base, ds2, shared_sc_dtype);
    const s_norm = emitBf16RoundF32(&b, b.fmul(b.fmul(sv2, inv_s), sw2));
    const b_raw = b.loadF32(b.addrF32(branch_row, ds2));
    const b_merged = emitBf16RoundF32(&b, b.fadd(b_raw, s_norm));
    // Thread-owned store read back by the SAME thread tid in Step 2 (zero global sync needed)
    b.storeF32(b.addrF32(branch_row, ds2), b_merged);
    b.storeVar(sq_b_v, b.fma(b_merged, b_merged, b.loadVar(sq_b_v, tf32)));
    b.ifEnd(if_s2);
    b.subgroupBarrier();
    b.loopContinue(lp_sh2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_sh2);

    b.elseBegin(&if_sh);
    b.storeVar(d_v, b.constU32(0));
    const lp_b1 = b.loopBegin();
    const bb1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_b1, b.uLt(bb1, hidden));
    const db1 = b.uadd(bb1, tid);
    const if_b1 = b.ifBegin(b.uLt(db1, hidden));
    const bv1 = b.loadF32(b.addrF32(branch_row, db1));
    b.storeVar(sq_b_v, b.fma(bv1, bv1, b.loadVar(sq_b_v, tf32)));
    b.ifEnd(if_b1);
    b.subgroupBarrier();
    b.loopContinue(lp_b1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_b1);
    b.ifEnd(if_sh);

    // Step 2 & 3: branch_norm = rms_norm_f32(branch, post_w, eps)
    //             residual_out = alpha * branch_norm + beta * residual (FP32!)
    const total_sq_b = emitLdsSum256(&b, b.loadVar(sq_b_v, tf32), sm_red, tid);
    const inv_b = b.inverseSqrt(b.fma(total_sq_b, inv_h, eps));

    const sq_r_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, b.constU32(0));
    const lp_res = b.loopBegin();
    const br = b.loadVar(d_v, tu32);
    b.loopCond(lp_res, b.uLt(br, hidden));
    const dr = b.uadd(br, tid);
    const if_r = b.ifBegin(b.uLt(dr, hidden));
    const bv2 = b.loadF32(b.addrF32(branch_row, dr));
    const pw = emitLoadWeightDynamic(&b, post_w_base, dr, post_w_dtype);
    const b_norm = b.fmul(b.fmul(bv2, inv_b), pw);
    const alp = b.loadF32(b.addrF32(alpha_base, dr));
    const bet = b.loadF32(b.addrF32(beta_base, dr));
    const res_old = b.loadF32(b.addrF32(res_row, dr));
    const res_new = b.fma(alp, b_norm, b.fmul(bet, res_old));
    b.storeF32(b.addrF32(res_row, dr), res_new);
    b.storeVar(sq_r_v, b.fma(res_new, res_new, b.loadVar(sq_r_v, tf32)));
    b.ifEnd(if_r);
    b.subgroupBarrier();
    b.loopContinue(lp_res);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_res);

    // Step 4: next_input = bf16(rms_norm_f32(residual_out, next_w, eps))
    const total_sq_r = emitLdsSum256(&b, b.loadVar(sq_r_v, tf32), sm_red, tid);
    const inv_r = b.inverseSqrt(b.fma(total_sq_r, inv_h, eps));

    b.storeVar(d_v, b.constU32(0));
    const lp_nxt = b.loopBegin();
    const bn = b.loadVar(d_v, tu32);
    b.loopCond(lp_nxt, b.uLt(bn, hidden));
    const dn = b.uadd(bn, tid);
    const if_n = b.ifBegin(b.uLt(dn, hidden));
    const rv = b.loadF32(b.addrF32(res_row, dn));
    const nw = emitLoadWeightDynamic(&b, next_w_base, dn, next_w_dtype);
    const ny = b.fmul(b.fmul(rv, inv_r), nw);
    var if_obf = b.ifBegin(out_bf16);
    b.storeF32AsBf16(b.addr2D(next_in_base, row, hidden, dn, 1), ny);
    b.elseBegin(&if_obf);
    const ny_out = b.select(tf32, round_next, emitBf16RoundF32(&b, ny), ny);
    b.storeF32(b.addr2D(next_in_base, row, hidden, dn, 2), ny_out);
    b.ifEnd(if_obf);
    b.ifEnd(if_n);
    b.subgroupBarrier();
    b.loopContinue(lp_nxt);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_nxt);

    return try b.finish();
}

// ============================================================================
// 2. spvErgoQkNormInterleavedRope: Fused QKV Split + Q/K Per-Head RMSNorm
//    (eps=1e-12, BF16-rounded) + Interleaved-Pair (2i, 2i+1) FP32 RoPE (theta=1e6)
//    for local layers / NoPE for global layers + KV cache write (linear or ring).
//    Slots:
//      0=qkv_f32([rows, (n_heads+2*n_kv_heads)*head_dim]),
//      1=q_out_f32([rows, n_heads, head_dim]),
//      2=k_cache_f16, 3=v_cache_f16, 4=q_norm_w, 5=k_norm_w,
//      6=inv_freq_f32(or 0), 7=ErgoQkRopeParams*
//    Grid: (n_heads + n_kv_heads, rows, 1), Local: (64, 1, 1)
// ============================================================================
pub fn spvErgoQkNormInterleavedRope(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, QK_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_vec = b.declareWorkgroupArray(tf32, MAX_HEAD_DIM);
    const sm_red = b.declareWorkgroupArray(tf32, QK_WG_SIZE);

    const qkv_base = b.loadSlot(0);
    const q_out_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const q_norm_w = b.loadSlot(4);
    const k_norm_w = b.loadSlot(5);
    const inv_freq_addr = b.loadSlot(6);
    const params = b.loadSlot(7);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const pos = loadParamU32(&b, params, 12);
    const rows = loadParamU32(&b, params, 16);
    const ring_size = loadParamU32(&b, params, 20);
    const flags = loadParamU32(&b, params, 24);
    const norm_dtype = loadParamU32(&b, params, 28);
    const rope_theta = loadParamF32(&b, params, 32);
    const eps = loadParamF32(&b, params, 36);

    const head_idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const total_heads = b.uadd(n_heads, n_kv_heads);

    const oob = b.ifBegin(b.logicalOr(b.uGe(head_idx, total_heads), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const is_local = b.iNotEqual(b.and32(flags, b.constU32(ERGO_QK_FLAG_IS_LOCAL)), b.constU32(0));
    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(ERGO_QK_FLAG_ROUND_BF16)), b.constU32(0));
    const qkv_stride = b.umul(b.uadd(n_heads, b.shl32(n_kv_heads, b.constU32(1))), head_dim);
    const qkv_row_addr = b.addr2D(qkv_base, row, qkv_stride, b.constU32(0), 2);
    const is_q = b.uLt(head_idx, n_heads);
    const kv_h = b.usub(head_idx, n_heads);

    // Source pointer in fused qkv: Q at [0..n_heads*hd), K at [n_heads*hd..(n_heads+n_kv)*hd)
    const src_off_elems = b.umul(head_idx, head_dim);
    const src_head_addr = b.addrF32(qkv_row_addr, src_off_elems);
    const norm_w_addr = b.select(b.typeU64(), is_q, q_norm_w, k_norm_w);

    // 1. Load head vector into sm_vec and compute sum-of-squares
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, b.constU32(0));
    const lp_ld = b.loopBegin();
    const b0 = b.loadVar(d_v, tu32);
    b.loopCond(lp_ld, b.uLt(b0, head_dim));
    const d0 = b.uadd(b0, lid);
    const if_ld = b.ifBegin(b.uLt(d0, head_dim));
    const v0 = b.loadF32(b.addrF32(src_head_addr, d0));
    b.storeWorkgroup(sm_vec, d0, v0);
    b.storeVar(sq_v, b.fma(v0, v0, b.loadVar(sq_v, tf32)));
    b.ifEnd(if_ld);
    b.subgroupBarrier();
    b.loopContinue(lp_ld);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(QK_WG_SIZE)));
    b.loopEnd(lp_ld);

    const total_sq = emitLdsSum64(&b, b.loadVar(sq_v, tf32), sm_red, lid);
    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, head_dim)), eps));

    // 2. Apply per-head RMSNorm (eps=1e-12) and round to BF16
    b.storeVar(d_v, b.constU32(0));
    const lp_n = b.loopBegin();
    const bn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(bn, head_dim));
    const dn = b.uadd(bn, lid);
    const if_n = b.ifBegin(b.uLt(dn, head_dim));
    const wn = emitLoadWeightDynamic(&b, norm_w_addr, dn, norm_dtype);
    const normed = b.fmul(b.fmul(b.loadWorkgroup(sm_vec, dn), inv_rms), wn);
    const normed_r = b.select(tf32, round_bf16, emitBf16RoundF32(&b, normed), normed);
    b.storeWorkgroup(sm_vec, dn, normed_r);
    b.ifEnd(if_n);
    b.subgroupBarrier();
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(QK_WG_SIZE)));
    b.loopEnd(lp_n);
    b.workgroupBarrier();

    // 3. If local layer: apply interleaved-pair (2i, 2i+1) FP32 RoPE (theta = 1e6), then round back to BF16.
    //    If global layer: NoPE (skip RoPE completely!).
    const if_rope = b.ifBegin(is_local);
    const half_d = b.shr32(head_dim, b.constU32(1));
    const has_ifreq = b.iNotEqual(inv_freq_addr, b.constU64(0));
    const inv_hd = b.fdiv(b.constF32(1.0), b.uToF(tf32, head_dim));
    const neg_log_theta = b.fneg(b.log(rope_theta));
    const tok_pos = b.uToF(tf32, b.uadd(pos, row));
    const freq_v = b.declVar(tf32);

    b.storeVar(d_v, lid);
    const lp_r = b.loopBegin();
    const ri = b.loadVar(d_v, tu32);
    b.loopCond(lp_r, b.uLt(ri, half_d));

    var if_f = b.ifBegin(has_ifreq);
    b.storeVar(freq_v, b.loadF32(b.addrF32(inv_freq_addr, ri)));
    b.elseBegin(&if_f);
    const two_i = b.uToF(tf32, b.shl32(ri, b.constU32(1)));
    b.storeVar(freq_v, b.exp(b.fmul(b.fmul(neg_log_theta, two_i), inv_hd)));
    b.ifEnd(if_f);

    const angle = b.fmul(tok_pos, b.loadVar(freq_v, tf32));
    const cos_a = b.cos(angle);
    const sin_a = b.sin(angle);
    const idx0 = b.shl32(ri, b.constU32(1)); // 2*i
    const idx1 = b.uadd(idx0, b.constU32(1)); // 2*i + 1
    const a0 = b.loadWorkgroup(sm_vec, idx0);
    const a1 = b.loadWorkgroup(sm_vec, idx1);
    const r0 = b.fsub(b.fmul(a0, cos_a), b.fmul(a1, sin_a));
    const r1 = b.fadd(b.fmul(a1, cos_a), b.fmul(a0, sin_a));
    b.storeWorkgroup(sm_vec, idx0, b.select(tf32, round_bf16, emitBf16RoundF32(&b, r0), r0));
    b.storeWorkgroup(sm_vec, idx1, b.select(tf32, round_bf16, emitBf16RoundF32(&b, r1), r1));

    b.loopContinue(lp_r);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(QK_WG_SIZE)));
    b.loopEnd(lp_r);
    b.workgroupBarrier();
    b.ifEnd(if_rope);

    // 4. Write output: Q -> q_out_f32; KV -> k_cache_f16 & v_cache_f16
    var if_q_store = b.ifBegin(is_q);
    const q_linear_head = b.uadd(b.umul(row, n_heads), head_idx);
    const q_dst = b.addr2D(q_out_base, q_linear_head, head_dim, b.constU32(0), 2);
    b.storeVar(d_v, b.constU32(0));
    const lp_wq = b.loopBegin();
    const bq = b.loadVar(d_v, tu32);
    b.loopCond(lp_wq, b.uLt(bq, head_dim));
    const dq = b.uadd(bq, lid);
    const if_wq = b.ifBegin(b.uLt(dq, head_dim));
    b.storeF32(b.addrF32(q_dst, dq), b.loadWorkgroup(sm_vec, dq));
    b.ifEnd(if_wq);
    b.subgroupBarrier();
    b.loopContinue(lp_wq);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(QK_WG_SIZE)));
    b.loopEnd(lp_wq);

    b.elseBegin(&if_q_store);
    const abs_pos = b.uadd(pos, row);
    const kv_slot_v = b.declVarInit(tu32, abs_pos);
    const if_ring = b.ifBegin(b.uGt(ring_size, b.constU32(0)));
    b.storeVar(kv_slot_v, b.umod32(abs_pos, ring_size));
    b.ifEnd(if_ring);
    const kv_slot = b.loadVar(kv_slot_v, tu32);

    const kv_row_stride = b.umul(n_kv_heads, head_dim);
    const kh_off = b.umul(kv_h, head_dim);
    const k_dst = b.addr2D(k_cache_base, kv_slot, kv_row_stride, kh_off, 1);
    const v_dst = b.addr2D(v_cache_base, kv_slot, kv_row_stride, kh_off, 1);
    const v_src_off = b.umul(b.uadd(total_heads, kv_h), head_dim);
    const v_src = b.addrF32(qkv_row_addr, v_src_off);

    b.storeVar(d_v, b.constU32(0));
    const lp_wkv = b.loopBegin();
    const bkv = b.loadVar(d_v, tu32);
    b.loopCond(lp_wkv, b.uLt(bkv, head_dim));
    const dkv = b.uadd(bkv, lid);
    const if_wkv = b.ifBegin(b.uLt(dkv, head_dim));
    const kv_k = b.fClamp(b.loadWorkgroup(sm_vec, dkv), b.constF32(-65504.0), b.constF32(65504.0));
    b.storeF32AsF16(b.addrF16(k_dst, dkv), kv_k);
    const v_raw = b.loadF32(b.addrF32(v_src, dkv));
    const v_r = b.select(tf32, round_bf16, emitBf16RoundF32(&b, v_raw), v_raw);
    b.storeF32AsF16(b.addrF16(v_dst, dkv), b.fClamp(v_r, b.constF32(-65504.0), b.constF32(65504.0)));
    b.ifEnd(if_wkv);
    b.subgroupBarrier();
    b.loopContinue(lp_wkv);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(QK_WG_SIZE)));
    b.loopEnd(lp_wkv);
    b.ifEnd(if_q_store);

    return try b.finish();
}

// ============================================================================
// 3. spvErgoSigmoidTopkRouter: Sigmoid + DeepSeek router_bias Top-K Router
//    probs = sigmoid(logits)
//    sel_scores = probs + router_bias
//    top_ids = argtopk(sel_scores, top_k)  (smaller index wins exact ties)
//    w_k = (probs[top_ids[k]] / sum_{j=0..top_k-1} probs[top_ids[j]]) * routed_scaling_factor
//    Slots:
//      0=logits_f32([rows, E]), 1=router_bias([E]), 2=top_ids_u32([rows, top_k]),
//      3=top_weights_f32([rows, top_k]), 4=ErgoRouterParams*
//    Grid: (rows, 1, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvErgoSigmoidTopkRouter(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_prob = b.declareWorkgroupArray(tf32, MAX_ROUTER_EXPERTS);
    const sm_sel = b.declareWorkgroupArray(tf32, MAX_ROUTER_EXPERTS);
    const sm_top_p = b.declareWorkgroupArray(tf32, MAX_ROUTER_TOPK);

    const logits_base = b.loadSlot(0);
    const bias_base = b.loadSlot(1);
    const top_ids_base = b.loadSlot(2);
    const top_w_base = b.loadSlot(3);
    const params = b.loadSlot(4);

    const num_experts = loadParamU32(&b, params, 0);
    const top_k = loadParamU32(&b, params, 4);
    const rows = loadParamU32(&b, params, 8);
    const bias_dtype = loadParamU32(&b, params, 12);
    const routed_scale = loadParamF32(&b, params, 16);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const logits_row = b.addr2D(logits_base, row, num_experts, b.constU32(0), 2);
    const has_bias = b.iNotEqual(bias_base, b.constU64(0));

    // Step 1: Compute probs[e] = sigmoid(logits[e]) and sel[e] = probs[e] + bias[e]
    const e_v = b.declVarInit(tu32, b.constU32(0));
    const lp_p = b.loopBegin();
    const be = b.loadVar(e_v, tu32);
    b.loopCond(lp_p, b.uLt(be, num_experts));
    const e = b.uadd(be, tid);
    const if_e = b.ifBegin(b.uLt(e, num_experts));
    const lg = b.loadF32(b.addrF32(logits_row, e));
    // Clamp -lg to [-88, 88] for overflow-free exp
    const neg_lg = b.fClamp(b.fneg(lg), b.constF32(-88.0), b.constF32(88.0));
    const prob = b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(neg_lg)));
    b.storeWorkgroup(sm_prob, e, prob);

    const sel_v = b.declVarInit(tf32, prob);
    const if_b = b.ifBegin(has_bias);
    const bv = emitLoadWeightDynamic(&b, bias_base, e, bias_dtype);
    b.storeVar(sel_v, b.fadd(prob, bv));
    b.ifEnd(if_b);
    b.storeWorkgroup(sm_sel, e, b.loadVar(sel_v, tf32));
    b.ifEnd(if_e);
    b.subgroupBarrier();

    b.loopContinue(lp_p);
    b.storeVar(e_v, b.uadd(b.loadVar(e_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_p);
    b.workgroupBarrier();

    // Step 2: Thread 0 extracts deterministic top-k by sel_scores, normalizes probs[top_ids] * routed_scale
    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    const ids_row = b.addr2D(top_ids_base, row, top_k, b.constU32(0), 2);
    const w_row = b.addr2D(top_w_base, row, top_k, b.constU32(0), 2);

    const sum_p_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const ki = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(ki, top_k));

    const best_s_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const best_i_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_j = b.loopBegin();
    const ji = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(ji, num_experts));
    const sc = b.loadWorkgroup(sm_sel, ji);
    // Strict > ensures smaller index wins exact ties deterministically
    const if_gt = b.ifBegin(b.fGt(sc, b.loadVar(best_s_v, tf32)));
    b.storeVar(best_s_v, sc);
    b.storeVar(best_i_v, ji);
    b.ifEnd(if_gt);
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);

    const best_e = b.loadVar(best_i_v, tu32);
    b.storeWorkgroup(sm_sel, best_e, b.constF32(-3.4028234e38));
    b.storeU32(b.addrU32(ids_row, ki), best_e);
    const bp = b.loadWorkgroup(sm_prob, best_e);
    b.storeWorkgroup(sm_top_p, ki, bp);
    b.storeVar(sum_p_v, b.fadd(b.loadVar(sum_p_v, tf32), bp));

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    const sum_p = b.loadVar(sum_p_v, tf32);
    const scale_mult = b.select(
        tf32,
        b.fGt(sum_p, b.constF32(1.0e-20)),
        b.fdiv(routed_scale, sum_p),
        b.constF32(0.0),
    );

    b.storeVar(k_v, b.constU32(0));
    const lp_w = b.loopBegin();
    const kw = b.loadVar(k_v, tu32);
    b.loopCond(lp_w, b.uLt(kw, top_k));
    const wk = b.fmul(b.loadWorkgroup(sm_top_p, kw), scale_mult);
    b.storeF32(b.addrF32(w_row, kw), wk);
    b.loopContinue(lp_w);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_w);

    b.ifEnd(if_t0);

    return try b.finish();
}

// ============================================================================
// 4. spvErgoRelu2: Non-Gated ReLU(x)^2 Activation (+ optional BF16 round)
//    Slots: 0=x_f32, 1=out_f32, 2=pack(n_elems, flags)
//    Grid: (ceilDiv(n_elems, 256), 1, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvErgoRelu2(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);
    const flags = b.loadSlotU32Hi(2);

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, n_elems));
    b.ret();
    b.ifEnd(oob);

    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(ERGO_RELU2_FLAG_ROUND_BF16)), b.constU32(0));
    const x = b.loadF32(b.addrF32(x_base, gid));
    const r = b.fMax(x, b.constF32(0.0));
    const sq = b.fmul(r, r);
    const y = b.select(tf32, round_bf16, emitBf16RoundF32(&b, sq), sq);
    b.storeF32(b.addrF32(out_base, gid), y);

    return try b.finish();
}

// ============================================================================
// 5. spvErgoExpertRmsNormSum: Per-Expert Output RMSNorm (eps=1e-12, BF16-rounded)
//    BEFORE Weighted Top-K FP32 Accumulation!
//    y_norm_k = bf16(rms_norm_f32(ey[row, k], expert_output_norm.scale[top_ids[row, k]], eps))
//    out[row] = bf16(sum_{k=0..top_k-1} top_weights[row, k] * f32(y_norm_k))
//    Slots:
//      0=ey_f32([rows, top_k, hidden]), 1=expert_norm_scales([E, hidden]),
//      2=top_ids_u32([rows, top_k]), 3=top_weights_f32([rows, top_k]),
//      4=out_f32([rows, hidden]), 5=ErgoExpertSumParams*
//    Grid: (rows, 1, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvErgoExpertRmsNormSum(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_inv_rms = b.declareWorkgroupArray(tf32, MAX_ROUTER_TOPK);

    const ey_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const top_ids_base = b.loadSlot(2);
    const top_w_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const params = b.loadSlot(5);

    const hidden = loadParamU32(&b, params, 0);
    const num_experts = loadParamU32(&b, params, 4);
    const top_k = loadParamU32(&b, params, 8);
    const rows = loadParamU32(&b, params, 12);
    const eps = loadParamF32(&b, params, 16);
    const scale_dtype = loadParamU32(&b, params, 20);
    const round_bf16_u = loadParamU32(&b, params, 24);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const round_bf16 = b.iNotEqual(round_bf16_u, b.constU32(0));
    const inv_h = b.fdiv(b.constF32(1.0), b.uToF(tf32, hidden));
    const d_v = b.declVar(tu32);

    // Pass 1: Compute per-slot inv_rms over all `hidden` elements for each slot s = 0..top_k-1
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp_s1 = b.loopBegin();
    const s1 = b.loadVar(s_v, tu32);
    b.loopCond(lp_s1, b.uLt(s1, top_k));

    const sf1 = b.uadd(b.umul(row, top_k), s1);
    const ey_row = b.addr2D(ey_base, sf1, hidden, b.constU32(0), 2);
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, b.constU32(0));
    const lp_sq = b.loopBegin();
    const bs = b.loadVar(d_v, tu32);
    b.loopCond(lp_sq, b.uLt(bs, hidden));
    const ds = b.uadd(bs, tid);
    const if_sq = b.ifBegin(b.uLt(ds, hidden));
    const yv = b.loadF32(b.addrF32(ey_row, ds));
    b.storeVar(sq_v, b.fma(yv, yv, b.loadVar(sq_v, tf32)));
    b.ifEnd(if_sq);
    b.subgroupBarrier();
    b.loopContinue(lp_sq);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_sq);

    const total_sq = emitLdsSum256(&b, b.loadVar(sq_v, tf32), sm_red, tid);
    const inv_rms = b.inverseSqrt(b.fma(total_sq, inv_h, eps));
    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    b.storeWorkgroup(sm_inv_rms, s1, inv_rms);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    b.loopContinue(lp_s1);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    // Pass 2: Normalize each expert output with expert_output_norm.scale[eid], round to BF16,
    // and accumulate weighted FP32 sum across top_k slots.
    const out_row = b.addr2D(out_base, row, hidden, b.constU32(0), 2);
    const norm_shift = b.select(tu32, b.iEqual(scale_dtype, b.constU32(0)), b.constU32(2), b.constU32(1));
    const norm_shift64 = b.u32ToU64(norm_shift);

    const acc_v = b.declVar(tf32);
    b.storeVar(d_v, b.constU32(0));
    const lp_d = b.loopBegin();
    const bd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(bd, hidden));
    const d = b.uadd(bd, tid);
    const if_d = b.ifBegin(b.uLt(d, hidden));

    b.storeVar(acc_v, b.constF32(0.0));
    b.storeVar(s_v, b.constU32(0));
    const lp_s2 = b.loopBegin();
    const s2 = b.loadVar(s_v, tu32);
    b.loopCond(lp_s2, b.uLt(s2, top_k));

    const sf2 = b.uadd(b.umul(row, top_k), s2);
    const eid = b.loadU32(b.addrU32(top_ids_base, sf2));
    const if_ve = b.ifBegin(b.uLt(eid, num_experts));
    const wk = b.loadF32(b.addrF32(top_w_base, sf2));
    const ir = b.loadWorkgroup(sm_inv_rms, s2);
    const y_raw = b.loadF32(b.addr2D(ey_base, sf2, hidden, d, 2));
    const sc_row = b.addU64(scales_base, b.shl(tu64, b.mulU64(b.u32ToU64(eid), b.u32ToU64(hidden)), norm_shift64));
    const sc_w = emitLoadWeightDynamic(&b, sc_row, d, scale_dtype);
    const y_norm = emitBf16RoundF32(&b, b.fmul(b.fmul(y_raw, ir), sc_w));
    b.storeVar(acc_v, b.fma(wk, y_norm, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_ve);

    b.loopContinue(lp_s2);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s2);

    const sum_f32 = b.loadVar(acc_v, tf32);
    const out_val = b.select(tf32, round_bf16, emitBf16RoundF32(&b, sum_f32), sum_f32);
    b.storeF32(b.addrF32(out_row, d), out_val);
    b.ifEnd(if_d);
    b.subgroupBarrier();

    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_d);

    return try b.finish();
}

// ============================================================================
// Unit Tests: Validate Every Generated Ergo SPIR-V Binary
// ============================================================================
fn verifyErgoSpirv(words: []const u32, expected_lx: u32) !void {
    try std.testing.expect(words.len >= 5);
    try std.testing.expectEqual(spv.MAGIC, words[0]);
    try std.testing.expectEqual(spv.VERSION_1_5, words[1]);
    try std.testing.expect(words[3] > 1);
    try spv.validateModule(words);

    var saw_lx = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        try std.testing.expect(wc >= 1 and pos + wc <= words.len);
        if (op == spv.Op.execution_mode and wc == 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
            if (words[pos + 3] == expected_lx and words[pos + 4] == 1 and words[pos + 5] == 1) saw_lx = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_lx);
}

test "kernels_ergo validate all 6 Ergo SPIR-V shaders structurally" {
    const a = std.testing.allocator;

    const k_rms = try spvErgoRmsNormBf16(a);
    defer a.free(k_rms);
    try verifyErgoSpirv(k_rms, WG_SIZE);

    const k_res = try spvErgoResidualNorm(a);
    defer a.free(k_res);
    try verifyErgoSpirv(k_res, WG_SIZE);

    const k_qk = try spvErgoQkNormInterleavedRope(a);
    defer a.free(k_qk);
    try verifyErgoSpirv(k_qk, QK_WG_SIZE);

    const k_rt = try spvErgoSigmoidTopkRouter(a);
    defer a.free(k_rt);
    try verifyErgoSpirv(k_rt, WG_SIZE);

    const k_relu2 = try spvErgoRelu2(a);
    defer a.free(k_relu2);
    try verifyErgoSpirv(k_relu2, WG_SIZE);

    const k_esum = try spvErgoExpertRmsNormSum(a);
    defer a.free(k_esum);
    try verifyErgoSpirv(k_esum, WG_SIZE);
}
