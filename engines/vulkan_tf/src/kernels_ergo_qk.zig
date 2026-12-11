//! Ergo qk shader emission.
const std = @import("std");
const spv = @import("spv.zig");
const Builder = spv.Builder;
const common = @import("kernels_ergo_common.zig");
const phase = @import("ergo_rope64.zig");
const WG_SIZE = common.WG_SIZE;
const QK_WG_SIZE = common.QK_WG_SIZE;
const MAX_ROUTER_EXPERTS = common.MAX_ROUTER_EXPERTS;
const MAX_ROUTER_TOPK = common.MAX_ROUTER_TOPK;
const MAX_HEAD_DIM = common.MAX_HEAD_DIM;
const ERGO_RES_FLAG_HAS_SHARED = common.ERGO_RES_FLAG_HAS_SHARED;
const ERGO_RES_FLAG_OUT_BF16 = common.ERGO_RES_FLAG_OUT_BF16;
const ERGO_RES_FLAG_ROUND_NEXT_BF16 = common.ERGO_RES_FLAG_ROUND_NEXT_BF16;
const ERGO_QK_FLAG_IS_LOCAL = common.ERGO_QK_FLAG_IS_LOCAL;
const ERGO_QK_FLAG_ROUND_BF16 = common.ERGO_QK_FLAG_ROUND_BF16;
const ERGO_RELU2_FLAG_ROUND_BF16 = common.ERGO_RELU2_FLAG_ROUND_BF16;
const ErgoResidualNormParams = common.ErgoResidualNormParams;
const ErgoQkRopeParams = common.ErgoQkRopeParams;
const ErgoRouterParams = common.ErgoRouterParams;
const ErgoExpertSumParams = common.ErgoExpertSumParams;
const loadParamU32 = common.loadParamU32;
const loadParamF32 = common.loadParamF32;
const emitBf16RoundF32 = common.emitBf16RoundF32;
const emitLoadWeightDynamic = common.emitLoadWeightDynamic;
const emitLdsSum256 = common.emitLdsSum256;
const emitLdsSum64 = common.emitLdsSum64;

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
    const qk_scale = emitBf16RoundF32(&b, loadParamF32(&b, params, 40));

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

    // 3. Local RoPE uses FP64 trig, FP32 coefficients and rotation, then BF16 Q/K.
    //    If global layer: NoPE (skip RoPE completely!).
    const if_rope = b.ifBegin(is_local);
    const half_d = b.shr32(head_dim, b.constU32(1));
    const has_ifreq = b.iNotEqual(inv_freq_addr, b.constU64(0));
    const inv_hd = b.fdiv(b.constF32(1.0), b.uToF(tf32, head_dim));
    const neg_log_theta = b.fneg(b.log(rope_theta));
    const fp64 = phase.Shader.init(&b);
    const tok_pos = b.uToF(fp64.ty, b.uadd(pos, row));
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

    const angle = fp64.mul(tok_pos, b.fConvert(fp64.ty, b.loadVar(freq_v, tf32)));
    const cs = phase.scaledTrig(fp64, angle, fp64.constant(phase.default_attention_scaling));
    const cos_a = b.fConvert(tf32, cs.cos);
    const sin_a = b.fConvert(tf32, cs.sin);
    const idx0 = b.shl32(ri, b.constU32(1)); // 2*i
    const idx1 = b.uadd(idx0, b.constU32(1)); // 2*i + 1
    const a0 = b.loadWorkgroup(sm_vec, idx0);
    const a1 = b.loadWorkgroup(sm_vec, idx1);
    const r0 = phase.noContraction(&b, b.fsub(phase.noContraction(&b, b.fmul(a0, cos_a)), phase.noContraction(&b, b.fmul(a1, sin_a))));
    const r1 = phase.noContraction(&b, b.fadd(phase.noContraction(&b, b.fmul(a1, cos_a)), phase.noContraction(&b, b.fmul(a0, sin_a))));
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
    const q_scaled = b.fmul(b.loadWorkgroup(sm_vec, dq), qk_scale);
    b.storeF32(b.addrF32(q_dst, dq), b.select(tf32, round_bf16, emitBf16RoundF32(&b, q_scaled), q_scaled));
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
    const k_scaled = b.fmul(b.loadWorkgroup(sm_vec, dkv), qk_scale);
    const k_rounded = b.select(tf32, round_bf16, emitBf16RoundF32(&b, k_scaled), k_scaled);
    const kv_k = b.fClamp(k_rounded, b.constF32(-65504.0), b.constF32(65504.0));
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
