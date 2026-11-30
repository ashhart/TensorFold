// Sparse MoE, Mamba-2 SSD, ShortConv, and MLA SPIR-V compute kernels.
const std = @import("std");
const spv = @import("spv.zig");
const kops = @import("kernels_ops.zig");

const Builder = spv.Builder;

pub const WeightDType = kops.WeightDType;
pub const ceilDiv = kops.ceilDiv;

pub const MOE_GEMV_ROWS_PER_WG: u32 = 4;
pub const QK4_TILE_ELEMS: u32 = 256;
pub const QK4_TILE_BYTES: u32 = 144;
pub const VEC_WG_SIZE: u32 = 256;

pub const MOE_ROUTE_FLAG_SIGMOID: u32 = 1 << 0;
pub const MOE_ROUTE_FLAG_NORM_TOPK: u32 = 1 << 1;

pub const MOE_GEMV_FLAG_PER_SLOT_X: u32 = 1 << 0;

pub const MOE_ACT_SWIGLU: u32 = 0;
pub const MOE_ACT_GEGLU: u32 = 1;
pub const MOE_ACT_RELU2: u32 = 2;

pub const MOE_COMBINE_FLAG_PREACTIVATED_GATE: u32 = 1 << 0;
pub const MOE_COMBINE_FLAG_ADD_RESIDUAL: u32 = 1 << 1;

pub const MAMBA2_FLAG_NO_COMMIT: u32 = 1 << 0;
pub const MAMBA2_FLAG_CONV_AT_ZERO: u32 = 1 << 1;

pub const SHORTCONV_FLAG_NO_COMMIT: u32 = 1 << 0;

pub const MLA_FLAG_ABSORBED: u32 = 1 << 0;
pub const MLA_FLAG_CACHE_F32: u32 = 1 << 1;
pub const MLA_FLAG_ROPE_INTERLEAVED: u32 = 1 << 2;

const LOG2E_F32: f32 = 1.4426950408889634;

pub const MoeRouteParams = extern struct {
    m: u32,
    n_experts: u32,
    top_k: u32,
    flags: u32,
    n_group: u32 = 0,
    topk_group: u32 = 0,
    routed_scaling_factor: f32 = 1.0,
    bias_dtype: u32 = 0,
};

pub const Mamba2Params = extern struct {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    n_groups: u32,
    ssm_state_size: u32,
    in_proj_stride: u32,
    conv_dim: u32,
    flags: u32 = 0,
    dt_min: f32 = 0.0,
    dt_max: f32 = std.math.inf(f32),
    eps: f32 = 1e-5,
    conv_w_dtype: u32 = 2,
    dt_bias_dtype: u32 = 2,
    d_skip_dtype: u32 = 2,
    norm_w_dtype: u32 = 2,
    a_log_dtype: u32 = 0,
};

pub const ShortConvParams = extern struct {
    seq_len: u32,
    hidden: u32,
    l_cache: u32,
    flags: u32 = 0,
    in_bias_dtype: u32 = 2,
    conv_w_dtype: u32 = 2,
    conv_bias_dtype: u32 = 2,
    _pad: u32 = 0,
};

pub const MlaParams = extern struct {
    n_heads: u32,
    qk_nope_dim: u32,
    qk_rope_dim: u32,
    v_head_dim: u32,
    kv_lora_rank: u32,
    kv_len: u32,
    kv_row_stride: u32,
    seq_len: u32 = 1,
    start_pos: u32 = 0,
    flags: u32 = 0,
    scale: f32 = 0.0,
    rope_mscale: f32 = 1.0,
};

comptime {
    if (@sizeOf(MoeRouteParams) != 32 or @offsetOf(MoeRouteParams, "bias_dtype") != 28) @compileError("MoeRouteParams layout mismatch");
    if (@sizeOf(Mamba2Params) != 64 or @offsetOf(Mamba2Params, "a_log_dtype") != 60) @compileError("Mamba2Params layout mismatch");
    if (@sizeOf(ShortConvParams) != 32 or @offsetOf(ShortConvParams, "conv_bias_dtype") != 24) @compileError("ShortConvParams layout mismatch");
    if (@sizeOf(MlaParams) != 48 or @offsetOf(MlaParams, "rope_mscale") != 44) @compileError("MlaParams layout mismatch");
}

fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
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

fn emitLoadCacheElem(b: *Builder, base_addr: u32, idx_u32: u32, cache_is_f32: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVar(tf32);
    var if_f32 = b.ifBegin(cache_is_f32);
    b.storeVar(out_v, b.loadF32(b.addrF32(base_addr, idx_u32)));
    b.elseBegin(&if_f32);
    b.storeVar(out_v, b.loadF16AsF32(b.addrF16(base_addr, idx_u32)));
    b.ifEnd(if_f32);
    return b.loadVar(out_v, tf32);
}

fn emitStoreCacheElem(b: *Builder, base_addr: u32, idx_u32: u32, val_f32: u32, cache_is_f32: u32) void {
    var if_f32 = b.ifBegin(cache_is_f32);
    b.storeF32(b.addrF32(base_addr, idx_u32), val_f32);
    b.elseBegin(&if_f32);
    b.storeF32AsF16(b.addrF16(base_addr, idx_u32), val_f32);
    b.ifEnd(if_f32);
}

fn emitSilu(b: *Builder, x: u32) u32 {
    return b.fdiv(x, b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitSoftplus(b: *Builder, x: u32) u32 {
    const pos = b.fMax(x, b.constF32(0.0));
    const tail = b.log(b.fadd(b.constF32(1.0), b.exp(b.fneg(b.fAbs(x)))));
    return b.fadd(pos, tail);
}

fn reduceWave32(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(mask)));
    }
    return s;
}

fn emitWgTreeMax256(b: *Builder, val_f32: u32, lid: u32, shared_v: u32) u32 {
    b.storeWorkgroup(shared_v, lid, val_f32);
    b.workgroupBarrier();
    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_r = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const a = b.loadWorkgroup(shared_v, lid);
        const o = b.loadWorkgroup(shared_v, b.uadd(lid, b.constU32(stride)));
        b.storeWorkgroup(shared_v, lid, b.fMax(a, o));
        b.ifEnd(if_r);
        b.workgroupBarrier();
    }
    return b.loadWorkgroup(shared_v, b.constU32(0));
}

fn emitWgTreeSum256(b: *Builder, val_f32: u32, lid: u32, shared_v: u32) u32 {
    b.storeWorkgroup(shared_v, lid, val_f32);
    b.workgroupBarrier();
    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_r = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const a = b.loadWorkgroup(shared_v, lid);
        const o = b.loadWorkgroup(shared_v, b.uadd(lid, b.constU32(stride)));
        b.storeWorkgroup(shared_v, lid, b.fadd(a, o));
        b.ifEnd(if_r);
        b.workgroupBarrier();
    }
    return b.loadWorkgroup(shared_v, b.constU32(0));
}

fn loadScaleOrBias(b: *Builder, addr_u64: u32, is_bf16: bool) u32 {
    return if (is_bf16) b.loadBf16AsF32(addr_u64) else b.loadF16AsF32(addr_u64);
}

fn divByGroupSize(b: *Builder, x: u32, group_size: u32) u32 {
    if (group_size > 0 and std.math.isPowerOfTwo(group_size)) {
        const shift: u32 = @ctz(group_size);
        return b.shr32(x, b.constU32(shift));
    }
    return b.udiv32(x, b.constU32(group_size));
}

fn extractNibbleF32(b: *Builder, word: u32, nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
    return b.uToF(b.typeF32(), q);
}

fn sumV4(b: *Builder, v: u32) u32 {
    const tf32 = b.typeF32();
    const s01 = b.fadd(b.compositeExtract(tf32, v, 0), b.compositeExtract(tf32, v, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, v, 2), b.compositeExtract(tf32, v, 3));
    return b.fadd(s01, s23);
}

fn dotQ4WordOnly(b: *Builder, word: u32, x0_v4: u32, x1_v4: u32, dot_q_in: u32) u32 {
    const tf32 = b.typeF32();
    var dq = dot_q_in;
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x0_v4, @intCast(i));
        dq = b.fma(xv, extractNibbleF32(b, word, @intCast(i)), dq);
    }
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x1_v4, @intCast(i));
        dq = b.fma(xv, extractNibbleF32(b, word, @intCast(i + 4)), dq);
    }
    return dq;
}

// 1. Generalized MoE router top-K (softmax/sigmoid, optional bias, optional grouped top-K, norm_topk_prob, scaling). Grid=(M,1,1), local=(256,1,1).
pub fn buildMoeRouterTopK(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const orig_s = b.declareWorkgroupArray(tf32, 512);
    const score_s = b.declareWorkgroupArray(tf32, 512);
    const active_s = b.declareWorkgroupArray(tu32, 512);
    const red_v = b.declareWorkgroupArray(tf32, 256);
    const red_i = b.declareWorkgroupArray(tu32, 256);
    const sel_idx = b.declareWorkgroupArray(tu32, 64);
    const sel_w = b.declareWorkgroupArray(tf32, 64);
    const g_score = b.declareWorkgroupArray(tf32, 64);
    const g_keep = b.declareWorkgroupArray(tu32, 64);

    const logits_addr = b.loadSlot(0);
    const bias_addr = b.loadSlot(1);
    const out_ids_addr = b.loadSlot(2);
    const out_weights_addr = b.loadSlot(3);
    const params_addr = b.loadSlot(4);

    const m_dim = loadParamU32(&b, params_addr, 0);
    const n_experts_raw = loadParamU32(&b, params_addr, 4);
    const top_k_raw = loadParamU32(&b, params_addr, 8);
    const flags = loadParamU32(&b, params_addr, 12);
    const n_group_raw = loadParamU32(&b, params_addr, 16);
    const topk_group = loadParamU32(&b, params_addr, 20);
    const routed_scale = loadParamF32(&b, params_addr, 24);
    const bias_dtype = loadParamU32(&b, params_addr, 28);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, m_dim));
    b.ret();
    b.ifEnd(oob);

    const n_experts = b.uMin(tu32, n_experts_raw, b.constU32(512));
    const top_k = b.uMin(tu32, top_k_raw, b.constU32(64));
    const n_group = b.uMin(tu32, n_group_raw, b.constU32(64));
    const use_sigmoid = b.iNotEqual(b.and32(flags, b.constU32(MOE_ROUTE_FLAG_SIGMOID)), b.constU32(0));
    const norm_topk = b.iNotEqual(b.and32(flags, b.constU32(MOE_ROUTE_FLAG_NORM_TOPK)), b.constU32(0));
    const has_bias = b.iNotEqual(bias_addr, b.constU64(0));

    const lrow = b.addr2D(logits_addr, row, n_experts_raw, b.constU32(0), 2);
    const neg_max = b.constF32(-3.4028234e38);
    const sentinel = b.constU32(0xFFFFFFFF);

    const e_v = b.declVar(tu32);
    const tmp_f = b.declVar(tf32);
    const loc_max_v = b.declVar(tf32);
    const loc_sum_v = b.declVar(tf32);

    var if_sig = b.ifBegin(use_sigmoid);
    {
        b.storeVar(e_v, lid);
        const lp_sig = b.loopBegin();
        const e = b.loadVar(e_v, tu32);
        b.loopCond(lp_sig, b.uLt(e, n_experts));
        const lv = b.loadF32(b.addrF32(lrow, e));
        const sig = emitSigmoid(&b, lv);
        b.storeWorkgroup(orig_s, e, sig);
        b.storeVar(tmp_f, sig);
        const if_sb = b.ifBegin(has_bias);
        const bv = emitLoadWeightDynamic(&b, bias_addr, e, bias_dtype);
        b.storeVar(tmp_f, b.fadd(sig, bv));
        b.ifEnd(if_sb);
        b.storeWorkgroup(score_s, e, b.loadVar(tmp_f, tf32));
        b.storeWorkgroup(active_s, e, b.constU32(1));
        b.loopContinue(lp_sig);
        b.storeVar(e_v, b.uadd(b.loadVar(e_v, tu32), b.constU32(256)));
        b.loopEnd(lp_sig);
    }
    b.elseBegin(&if_sig);
    {
        b.storeVar(loc_max_v, neg_max);
        b.storeVar(e_v, lid);
        const lp_mx = b.loopBegin();
        const em = b.loadVar(e_v, tu32);
        b.loopCond(lp_mx, b.uLt(em, n_experts));
        const lv = b.loadF32(b.addrF32(lrow, em));
        b.storeVar(loc_max_v, b.fMax(b.loadVar(loc_max_v, tf32), lv));
        b.loopContinue(lp_mx);
        b.storeVar(e_v, b.uadd(b.loadVar(e_v, tu32), b.constU32(256)));
        b.loopEnd(lp_mx);

        const gmax = emitWgTreeMax256(&b, b.loadVar(loc_max_v, tf32), lid, red_v);

        b.storeVar(loc_sum_v, b.constF32(0.0));
        b.storeVar(e_v, lid);
        const lp_ex = b.loopBegin();
        const ee = b.loadVar(e_v, tu32);
        b.loopCond(lp_ex, b.uLt(ee, n_experts));
        const ex = b.exp(b.fsub(b.loadF32(b.addrF32(lrow, ee)), gmax));
        b.storeWorkgroup(orig_s, ee, ex);
        b.storeVar(loc_sum_v, b.fadd(b.loadVar(loc_sum_v, tf32), ex));
        b.loopContinue(lp_ex);
        b.storeVar(e_v, b.uadd(b.loadVar(e_v, tu32), b.constU32(256)));
        b.loopEnd(lp_ex);

        const gsum = emitWgTreeSum256(&b, b.loadVar(loc_sum_v, tf32), lid, red_v);
        const inv_sum = b.fdiv(b.constF32(1.0), b.fadd(gsum, b.constF32(1e-20)));

        b.storeVar(e_v, lid);
        const lp_pr = b.loopBegin();
        const ep = b.loadVar(e_v, tu32);
        b.loopCond(lp_pr, b.uLt(ep, n_experts));
        const pr = b.fmul(b.loadWorkgroup(orig_s, ep), inv_sum);
        b.storeWorkgroup(orig_s, ep, pr);
        b.storeVar(tmp_f, pr);
        const if_pb = b.ifBegin(has_bias);
        const bv = emitLoadWeightDynamic(&b, bias_addr, ep, bias_dtype);
        b.storeVar(tmp_f, b.fadd(pr, bv));
        b.ifEnd(if_pb);
        b.storeWorkgroup(score_s, ep, b.loadVar(tmp_f, tf32));
        b.storeWorkgroup(active_s, ep, b.constU32(1));
        b.loopContinue(lp_pr);
        b.storeVar(e_v, b.uadd(b.loadVar(e_v, tu32), b.constU32(256)));
        b.loopEnd(lp_pr);
    }
    b.ifEnd(if_sig);
    b.workgroupBarrier();

    // Optional DeepSeek-V3 / GLM-5 grouped top-K masking
    const do_group = b.logicalAnd(b.uGt(n_group, b.constU32(1)), b.logicalAnd(b.uGt(topk_group, b.constU32(0)), b.uLt(topk_group, n_group)));
    const if_grp = b.ifBegin(do_group);
    {
        const if_t0g = b.ifBegin(b.iEqual(lid, b.constU32(0)));
        const gsz = b.udiv32(n_experts, n_group);
        const g_v = b.declVarInit(tu32, b.constU32(0));
        const j_v = b.declVar(tu32);
        const m1_v = b.declVar(tf32);
        const m2_v = b.declVar(tf32);
        const f1_v = b.declVar(tu32);
        const f2_v = b.declVar(tu32);

        const lp_gs = b.loopBegin();
        const g = b.loadVar(g_v, tu32);
        b.loopCond(lp_gs, b.uLt(g, n_group));
        b.storeVar(m1_v, neg_max);
        b.storeVar(m2_v, neg_max);
        b.storeVar(f1_v, b.constU32(0));
        b.storeVar(f2_v, b.constU32(0));
        const gbase = b.umul(g, gsz);

        b.storeVar(j_v, b.constU32(0));
        const lp_gj = b.loopBegin();
        const j = b.loadVar(j_v, tu32);
        b.loopCond(lp_gj, b.uLt(j, gsz));
        const sv = b.loadWorkgroup(score_s, b.uadd(gbase, j));
        const cm1 = b.loadVar(m1_v, tf32);
        const cf1 = b.loadVar(f1_v, tu32);
        var if_m1 = b.ifBegin(b.logicalOr(b.iEqual(cf1, b.constU32(0)), b.fGt(sv, cm1)));
        b.storeVar(m2_v, cm1);
        b.storeVar(f2_v, cf1);
        b.storeVar(m1_v, sv);
        b.storeVar(f1_v, b.constU32(1));
        b.elseBegin(&if_m1);
        const cm2 = b.loadVar(m2_v, tf32);
        const cf2 = b.loadVar(f2_v, tu32);
        const if_m2 = b.ifBegin(b.logicalOr(b.iEqual(cf2, b.constU32(0)), b.fGt(sv, cm2)));
        b.storeVar(m2_v, sv);
        b.storeVar(f2_v, b.constU32(1));
        b.ifEnd(if_m2);
        b.ifEnd(if_m1);
        b.loopContinue(lp_gj);
        b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
        b.loopEnd(lp_gj);

        const fm1 = b.loadVar(m1_v, tf32);
        const fm2 = b.select(tf32, b.uGt(gsz, b.constU32(1)), b.loadVar(m2_v, tf32), b.constF32(0.0));
        b.storeWorkgroup(g_score, g, b.fadd(fm1, fm2));
        b.storeWorkgroup(g_keep, g, b.constU32(0));
        b.loopContinue(lp_gs);
        b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(1)));
        b.loopEnd(lp_gs);

        const kg_v = b.declVarInit(tu32, b.constU32(0));
        const bv_v = b.declVar(tf32);
        const bi_v = b.declVar(tu32);
        const bf_v = b.declVar(tu32);
        const lp_kg = b.loopBegin();
        const kg = b.loadVar(kg_v, tu32);
        b.loopCond(lp_kg, b.uLt(kg, topk_group));
        b.storeVar(bv_v, neg_max);
        b.storeVar(bi_v, b.constU32(0));
        b.storeVar(bf_v, b.constU32(0));
        b.storeVar(g_v, b.constU32(0));
        const lp_gk = b.loopBegin();
        const gg = b.loadVar(g_v, tu32);
        b.loopCond(lp_gk, b.uLt(gg, n_group));
        const unkept = b.iEqual(b.loadWorkgroup(g_keep, gg), b.constU32(0));
        const gs_val = b.loadWorkgroup(g_score, gg);
        const better_g = b.logicalAnd(unkept, b.logicalOr(b.iEqual(b.loadVar(bf_v, tu32), b.constU32(0)), b.fGt(gs_val, b.loadVar(bv_v, tf32))));
        const if_bg = b.ifBegin(better_g);
        b.storeVar(bv_v, gs_val);
        b.storeVar(bi_v, gg);
        b.storeVar(bf_v, b.constU32(1));
        b.ifEnd(if_bg);
        b.loopContinue(lp_gk);
        b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(1)));
        b.loopEnd(lp_gk);
        b.storeWorkgroup(g_keep, b.loadVar(bi_v, tu32), b.constU32(1));
        b.loopContinue(lp_kg);
        b.storeVar(kg_v, b.uadd(b.loadVar(kg_v, tu32), b.constU32(1)));
        b.loopEnd(lp_kg);

        b.storeVar(g_v, b.constU32(0));
        const lp_gm = b.loopBegin();
        const gm = b.loadVar(g_v, tu32);
        b.loopCond(lp_gm, b.uLt(gm, n_group));
        const if_drop = b.ifBegin(b.iEqual(b.loadWorkgroup(g_keep, gm), b.constU32(0)));
        const dbase = b.umul(gm, gsz);
        b.storeVar(j_v, b.constU32(0));
        const lp_dj = b.loopBegin();
        const dj = b.loadVar(j_v, tu32);
        b.loopCond(lp_dj, b.uLt(dj, gsz));
        b.storeWorkgroup(active_s, b.uadd(dbase, dj), b.constU32(0));
        b.loopContinue(lp_dj);
        b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
        b.loopEnd(lp_dj);
        b.ifEnd(if_drop);
        b.loopContinue(lp_gm);
        b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(1)));
        b.loopEnd(lp_gm);

        b.ifEnd(if_t0g);
        b.workgroupBarrier();
    }
    b.ifEnd(if_grp);

    // Exact iterative parallel argmax for top_k experts
    const best_v = b.declVar(tf32);
    const best_i = b.declVar(tu32);
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, top_k));

    b.storeVar(best_v, neg_max);
    b.storeVar(best_i, sentinel);
    b.storeVar(e_v, lid);
    const lp_sc = b.loopBegin();
    const es = b.loadVar(e_v, tu32);
    b.loopCond(lp_sc, b.uLt(es, n_experts));
    const is_act = b.iNotEqual(b.loadWorkgroup(active_s, es), b.constU32(0));
    const sv = b.loadWorkgroup(score_s, es);
    const cv = b.loadVar(best_v, tf32);
    const ci = b.loadVar(best_i, tu32);
    const is_empty = b.iEqual(ci, sentinel);
    const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(sv, cv), b.logicalAnd(b.fEq(sv, cv), b.uLt(es, ci))));
    const wins = b.logicalAnd(is_act, better);
    b.storeVar(best_v, b.select(tf32, wins, sv, cv));
    b.storeVar(best_i, b.select(tu32, wins, es, ci));
    b.loopContinue(lp_sc);
    b.storeVar(e_v, b.uadd(b.loadVar(e_v, tu32), b.constU32(256)));
    b.loopEnd(lp_sc);

    b.storeWorkgroup(red_v, lid, b.loadVar(best_v, tf32));
    b.storeWorkgroup(red_i, lid, b.loadVar(best_i, tu32));
    b.workgroupBarrier();

    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(red_v, lid);
        const ai = b.loadWorkgroup(red_i, lid);
        const bv = b.loadWorkgroup(red_v, other);
        const bi = b.loadWorkgroup(red_i, other);
        const b_valid = b.iNotEqual(bi, sentinel);
        const a_empty = b.iEqual(ai, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(red_v, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(red_i, lid, b.select(tu32, b_wins, bi, ai));
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }

    const if_pick = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const raw_fi = b.loadWorkgroup(red_i, b.constU32(0));
    const has_fi = b.iNotEqual(raw_fi, sentinel);
    const fi = b.select(tu32, has_fi, raw_fi, b.constU32(0));
    const fw = b.select(tf32, has_fi, b.loadWorkgroup(orig_s, fi), b.constF32(0.0));
    b.storeWorkgroup(sel_idx, k, fi);
    b.storeWorkgroup(sel_w, k, fw);
    const if_clr = b.ifBegin(has_fi);
    b.storeWorkgroup(active_s, fi, b.constU32(0));
    b.ifEnd(if_clr);
    b.ifEnd(if_pick);
    b.workgroupBarrier();

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    const if_out = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const denom_v = b.declVarInit(tf32, b.constF32(1.0));
    const if_norm = b.ifBegin(b.logicalAnd(b.uGt(top_k, b.constU32(1)), norm_topk));
    const sum_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(k_v, b.constU32(0));
    const lp_sum = b.loopBegin();
    const ks = b.loadVar(k_v, tu32);
    b.loopCond(lp_sum, b.uLt(ks, top_k));
    b.storeVar(sum_v, b.fadd(b.loadVar(sum_v, tf32), b.loadWorkgroup(sel_w, ks)));
    b.loopContinue(lp_sum);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sum);
    b.storeVar(denom_v, b.fadd(b.loadVar(sum_v, tf32), b.constF32(1e-20)));
    b.ifEnd(if_norm);

    const inv_denom = b.fdiv(routed_scale, b.loadVar(denom_v, tf32));
    b.storeVar(k_v, b.constU32(0));
    const lp_wr = b.loopBegin();
    const kw = b.loadVar(k_v, tu32);
    b.loopCond(lp_wr, b.uLt(kw, top_k));
    b.storeU32(b.addr2D(out_ids_addr, row, top_k_raw, kw, 2), b.loadWorkgroup(sel_idx, kw));
    b.storeF32(b.addr2D(out_weights_addr, row, top_k_raw, kw, 2), b.fmul(b.loadWorkgroup(sel_w, kw), inv_denom));
    b.loopContinue(lp_wr);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_wr);
    b.ifEnd(if_out);

    return try b.finish();
}

// 2. GPU-indexed Sparse MoE Q4 affine GEMV (high-MLP burst X loads). Grid=(ceil(N/4), top_k, M), local=(32,4,1).
pub fn buildMoeGemvQ4(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const bi_base = b.loadSlot(3);
    const expert_ids_base = b.loadSlot(4);
    const y_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);
    const top_k = b.loadSlotU32Lo(7);
    const flags = b.loadSlotU32Hi(7);

    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const slot = b.workgroupIdY();
    const m = b.workgroupIdZ();

    const oob = b.ifBegin(b.logicalOr(b.uGe(row, n_dim), b.uGe(slot, top_k)));
    b.ret();
    b.ifEnd(oob);

    const slot_idx = b.uadd(b.umul(m, top_k), slot);
    const expert_id = b.loadU32(b.addrU32(expert_ids_base, slot_idx));
    const per_slot_x = b.iNotEqual(b.and32(flags, b.constU32(MOE_GEMV_FLAG_PER_SLOT_X)), b.constU32(0));
    const x_row_idx = b.select(tu32, per_slot_x, slot_idx, m);
    const x_row = b.addr2D(x_base, x_row_idx, k_dim, b.constU32(0), 2);
    const y_row = b.addr2D(y_base, slot_idx, n_dim, b.constU32(0), 2);

    const k_words = b.shr32(k_dim, b.constU32(3));
    const n_groups = divByGroupSize(&b, k_dim, group_size);
    const global_row64 = b.addU64(b.mulU64(b.u32ToU64(expert_id), b.u32ToU64(n_dim)), b.u32ToU64(row));
    const w_row = b.addU64(w_base, b.shlU64(b.mulU64(global_row64, b.u32ToU64(k_words)), 2));
    const s_row = b.addU64(s_base, b.shlU64(b.mulU64(global_row64, b.u32ToU64(n_groups)), 1));
    const bi_row = b.addU64(bi_base, b.shlU64(b.mulU64(global_row64, b.u32ToU64(n_groups)), 1));

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);

    if (group_size >= 32 and (group_size % 32) == 0) {
        var fast_if = b.ifBegin(b.iEqual(b.and32(k_dim, b.constU32(31)), b.constU32(0)));
        {
            b.storeVar(k_v, b.shl32(lane, b.constU32(5)));
            const lp_fast = b.loopBegin();
            const kf = b.loadVar(k_v, tu32);
            b.loopCond(lp_fast, b.uLt(kf, k_dim));

            const w_v4 = b.loadV4U32A(b.addrU32(w_row, b.shr32(kf, b.constU32(3))), 4);
            const g_idx = divByGroupSize(&b, kf, group_size);
            const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);

            var xv: [8]u32 = undefined;
            inline for (0..8) |vi| {
                xv[vi] = b.loadV4F32A(b.addrF32(x_row, b.uadd(kf, b.constU32(@intCast(vi * 4)))), 4);
            }

            var dq = b.constF32(0.0);
            var sx = b.constF32(0.0);
            inline for (0..4) |wi| {
                const word = b.compositeExtract(tu32, w_v4, @intCast(wi));
                dq = dotQ4WordOnly(&b, word, xv[wi * 2], xv[wi * 2 + 1], dq);
                sx = b.fadd(sx, b.fadd(sumV4(&b, xv[wi * 2]), sumV4(&b, xv[wi * 2 + 1])));
            }

            b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));

            b.loopContinue(lp_fast);
            b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1024)));
            b.loopEnd(lp_fast);
        }
        b.elseBegin(&fast_if);
        {
            b.storeVar(k_v, b.shl32(lane, b.constU32(3)));
            const lp_slow = b.loopBegin();
            const ks = b.loadVar(k_v, tu32);
            b.loopCond(lp_slow, b.uLt(ks, k_dim));

            const word = b.loadU32(b.addrU32(w_row, b.shr32(ks, b.constU32(3))));
            const g_idx = divByGroupSize(&b, ks, group_size);
            const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);
            const x0 = b.loadV4F32A(b.addrF32(x_row, ks), 4);
            const x1 = b.loadV4F32A(b.addrF32(x_row, b.uadd(ks, b.constU32(4))), 4);
            const sx = b.fadd(sumV4(&b, x0), sumV4(&b, x1));
            const dq = dotQ4WordOnly(&b, word, x0, x1, b.constF32(0.0));
            b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));

            b.loopContinue(lp_slow);
            b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(256)));
            b.loopEnd(lp_slow);
        }
        b.ifEnd(fast_if);
    } else {
        b.storeVar(k_v, b.shl32(lane, b.constU32(3)));
        const lp_s = b.loopBegin();
        const ks = b.loadVar(k_v, tu32);
        b.loopCond(lp_s, b.uLt(ks, k_dim));

        const word = b.loadU32(b.addrU32(w_row, b.shr32(ks, b.constU32(3))));
        const g_idx = divByGroupSize(&b, ks, group_size);
        const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
        const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);
        const x0 = b.loadV4F32A(b.addrF32(x_row, ks), 4);
        const x1 = b.loadV4F32A(b.addrF32(x_row, b.uadd(ks, b.constU32(4))), 4);
        const sx = b.fadd(sumV4(&b, x0), sumV4(&b, x1));
        const dq = dotQ4WordOnly(&b, word, x0, x1, b.constF32(0.0));
        b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));

        b.loopContinue(lp_s);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(256)));
        b.loopEnd(lp_s);
    }

    const total = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_row, row), total);
    b.ifEnd(is_l0);

    return try b.finish();
}

// 3. GPU-indexed Sparse MoE QK4 GEMV over 144-byte qk4_256 tiles [E, N, K/256]. Grid=(ceil(N/4), top_k, M), local=(32,4,1).
pub fn buildMoeGemvQk4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const qk4_base = b.loadSlot(1);
    const expert_ids_base = b.loadSlot(2);
    const y_base = b.loadSlot(3);
    const k_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);
    const top_k = b.loadSlotU32Lo(5);
    const flags = b.loadSlotU32Hi(5);

    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const slot = b.workgroupIdY();
    const m = b.workgroupIdZ();

    const oob = b.ifBegin(b.logicalOr(b.uGe(row, n_dim), b.uGe(slot, top_k)));
    b.ret();
    b.ifEnd(oob);

    const slot_idx = b.uadd(b.umul(m, top_k), slot);
    const expert_id = b.loadU32(b.addrU32(expert_ids_base, slot_idx));
    const per_slot_x = b.iNotEqual(b.and32(flags, b.constU32(MOE_GEMV_FLAG_PER_SLOT_X)), b.constU32(0));
    const x_row_idx = b.select(tu32, per_slot_x, slot_idx, m);
    const x_row = b.addr2D(x_base, x_row_idx, k_dim, b.constU32(0), 2);
    const y_row = b.addr2D(y_base, slot_idx, n_dim, b.constU32(0), 2);

    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const global_row64 = b.addU64(b.mulU64(b.u32ToU64(expert_id), b.u32ToU64(n_dim)), b.u32ToU64(row));
    const row_tiles64 = b.mulU64(global_row64, b.u32ToU64(n_tiles));
    const row_base = b.addU64(qk4_base, b.mulU64(row_tiles64, b.constU64(QK4_TILE_BYTES)));

    const tile_lane = b.shr32(lane, b.constU32(3));
    const chunk = b.and32(lane, b.constU32(7));
    const g_in_tile = b.shr32(chunk, b.constU32(1));
    const hdr_off64 = b.u32ToU64(b.shl32(g_in_tile, b.constU32(2)));
    const pay_off64 = b.u32ToU64(b.uadd(b.constU32(16), b.shl32(chunk, b.constU32(4))));
    const k_in_tile = b.shl32(chunk, b.constU32(5));

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const t_v = b.declVarInit(tu32, tile_lane);

    const lp = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp, b.uLt(t, n_tiles));

    const tile_addr = b.addU64(row_base, b.mulU64(b.u32ToU64(t), b.constU64(QK4_TILE_BYTES)));
    const sb_pair = b.unpackF16Pair(b.loadU32(b.addU64(tile_addr, hdr_off64)));
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const w_v4 = b.loadV4U32A(b.addU64(tile_addr, pay_off64), 4);

    const k0 = b.uadd(b.shl32(t, b.constU32(8)), k_in_tile);
    var xv: [8]u32 = undefined;
    inline for (0..8) |vi| {
        xv[vi] = b.loadV4F32A(b.addrF32(x_row, b.uadd(k0, b.constU32(@intCast(vi * 4)))), 4);
    }

    var dq = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..4) |wi| {
        const word = b.compositeExtract(tu32, w_v4, @intCast(wi));
        dq = dotQ4WordOnly(&b, word, xv[wi * 2], xv[wi * 2 + 1], dq);
        sx = b.fadd(sx, b.fadd(sumV4(&b, xv[wi * 2]), sumV4(&b, xv[wi * 2 + 1])));
    }
    b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));

    b.loopContinue(lp);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp);

    const total = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_row, row), total);
    b.ifEnd(is_l0);

    return try b.finish();
}

// 3b. GPU-indexed Sparse MoE BF16 GEMV for unquantized MoE experts [E, N, K]. Grid=(ceil(N/4), top_k, M), local=(32,4,1).
pub fn buildMoeGemvBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const expert_ids_base = b.loadSlot(2);
    const y_base = b.loadSlot(3);
    const k_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);
    const top_k = b.loadSlotU32Lo(5);
    const flags = b.loadSlotU32Hi(5);

    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const slot = b.workgroupIdY();
    const m = b.workgroupIdZ();

    const oob = b.ifBegin(b.logicalOr(b.uGe(row, n_dim), b.uGe(slot, top_k)));
    b.ret();
    b.ifEnd(oob);

    const slot_idx = b.uadd(b.umul(m, top_k), slot);
    const expert_id = b.loadU32(b.addrU32(expert_ids_base, slot_idx));
    const per_slot_x = b.iNotEqual(b.and32(flags, b.constU32(MOE_GEMV_FLAG_PER_SLOT_X)), b.constU32(0));
    const x_row_idx = b.select(tu32, per_slot_x, slot_idx, m);
    const x_row = b.addr2D(x_base, x_row_idx, k_dim, b.constU32(0), 2);
    const y_row = b.addr2D(y_base, slot_idx, n_dim, b.constU32(0), 2);

    const global_row64 = b.addU64(b.mulU64(b.u32ToU64(expert_id), b.u32ToU64(n_dim)), b.u32ToU64(row));
    const w_row = b.addU64(w_base, b.shlU64(b.mulU64(global_row64, b.u32ToU64(k_dim)), 1));

    const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);

    var fast_if = b.ifBegin(b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0)));
    {
        b.storeVar(k_v, b.shl32(lane, b.constU32(3)));
        const lp_fast = b.loopBegin();
        const kf = b.loadVar(k_v, tu32);
        b.loopCond(lp_fast, b.uLt(kf, k_dim));

        const w_v4 = b.loadV4U32A(b.addrU16(w_row, kf), 4);
        const x0 = b.loadV4F32A(b.addrF32(x_row, kf), 4);
        const x1 = b.loadV4F32A(b.addrF32(x_row, b.uadd(kf, b.constU32(4))), 4);

        var a0 = b.loadVar(acc0_v, tf32);
        var a1 = b.loadVar(acc1_v, tf32);
        const w0 = b.compositeExtract(tu32, w_v4, 0);
        const w1 = b.compositeExtract(tu32, w_v4, 1);
        const w2 = b.compositeExtract(tu32, w_v4, 2);
        const w3 = b.compositeExtract(tu32, w_v4, 3);

        a0 = b.fma(b.bf16FromU32Lo(w0), b.compositeExtract(tf32, x0, 0), a0);
        a1 = b.fma(b.bf16FromU32Hi(w0), b.compositeExtract(tf32, x0, 1), a1);
        a0 = b.fma(b.bf16FromU32Lo(w1), b.compositeExtract(tf32, x0, 2), a0);
        a1 = b.fma(b.bf16FromU32Hi(w1), b.compositeExtract(tf32, x0, 3), a1);
        a0 = b.fma(b.bf16FromU32Lo(w2), b.compositeExtract(tf32, x1, 0), a0);
        a1 = b.fma(b.bf16FromU32Hi(w2), b.compositeExtract(tf32, x1, 1), a1);
        a0 = b.fma(b.bf16FromU32Lo(w3), b.compositeExtract(tf32, x1, 2), a0);
        a1 = b.fma(b.bf16FromU32Hi(w3), b.compositeExtract(tf32, x1, 3), a1);
        b.storeVar(acc0_v, a0);
        b.storeVar(acc1_v, a1);

        b.loopContinue(lp_fast);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(256)));
        b.loopEnd(lp_fast);
    }
    b.elseBegin(&fast_if);
    {
        b.storeVar(k_v, lane);
        const lp_slow = b.loopBegin();
        const ks = b.loadVar(k_v, tu32);
        b.loopCond(lp_slow, b.uLt(ks, k_dim));
        const wv = b.loadBf16AsF32(b.addrU16(w_row, ks));
        const xv = b.loadF32(b.addrF32(x_row, ks));
        b.storeVar(acc0_v, b.fma(wv, xv, b.loadVar(acc0_v, tf32)));
        b.loopContinue(lp_slow);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
        b.loopEnd(lp_slow);
    }
    b.ifEnd(fast_if);

    const total = reduceWave32(&b, b.fadd(b.loadVar(acc0_v, tf32), b.loadVar(acc1_v, tf32)));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_row, row), total);
    b.ifEnd(is_l0);

    return try b.finish();
}

// 4. Fused MoE activation: SwiGLU (mode=0), GeGLU (mode=1), ReLU^2 (mode=2). Grid=(ceil(n_elems,256),1,1), local=(256,1,1).
pub fn buildMoeActMul(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();

    const gate_addr = b.loadSlot(0);
    const up_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const n_elems = b.loadSlotU32Lo(3);
    const mode = b.loadSlotU32Hi(3);

    const idx = b.globalIdX();
    const oob = b.ifBegin(b.uGe(idx, n_elems));
    b.ret();
    b.ifEnd(oob);

    const g = b.loadF32(b.addrF32(gate_addr, idx));
    const res_v = b.declVar(tf32);

    var if_swi = b.ifBegin(b.iEqual(mode, b.constU32(MOE_ACT_SWIGLU)));
    {
        const u = b.loadF32(b.addrF32(up_addr, idx));
        b.storeVar(res_v, b.fmul(emitSilu(&b, g), u));
    }
    b.elseBegin(&if_swi);
    {
        var if_ge = b.ifBegin(b.iEqual(mode, b.constU32(MOE_ACT_GEGLU)));
        {
            const u = b.loadF32(b.addrF32(up_addr, idx));
            const c0 = b.constF32(0.7978845608028654);
            const c1 = b.constF32(0.044715);
            const g3 = b.fmul(b.fmul(g, g), g);
            const inner = b.fClamp(b.fmul(c0, b.fma(c1, g3, g)), b.constF32(-15.0), b.constF32(15.0));
            const ge_mid = b.fmul(b.fmul(b.constF32(0.5), g), b.fadd(b.constF32(1.0), b.tanh(inner)));
            const ge_lo = b.select(tf32, b.fLe(g, b.constF32(-10.0)), b.constF32(0.0), ge_mid);
            const ge = b.select(tf32, b.fGe(g, b.constF32(10.0)), g, ge_lo);
            b.storeVar(res_v, b.fmul(ge, u));
        }
        b.elseBegin(&if_ge);
        {
            const pos = b.fMax(g, b.constF32(0.0));
            b.storeVar(res_v, b.fmul(pos, pos));
        }
        b.ifEnd(if_ge);
    }
    b.ifEnd(if_swi);

    b.storeF32(b.addrF32(out_addr, idx), b.loadVar(res_v, tf32));
    return try b.finish();
}

// 5. Weighted reduction of expert_out[M, top_k, H] + optional (gated) shared_out[M, H]. Grid=(ceil(H,256), M, 1), local=(256,1,1).
pub fn buildMoeWeightedCombine(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const expert_out_addr = b.loadSlot(0);
    const weights_addr = b.loadSlot(1);
    const shared_out_addr = b.loadSlot(2);
    const shared_gate_addr = b.loadSlot(3);
    const out_addr = b.loadSlot(4);
    const h_dim = b.loadSlotU32Lo(5);
    const top_k = b.loadSlotU32Hi(5);
    const m_dim = b.loadSlotU32Lo(6);
    const flags = b.loadSlotU32Hi(6);

    const col = b.globalIdX();
    const m = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, h_dim), b.uGe(m, m_dim)));
    b.ret();
    b.ifEnd(oob);

    const base_slot = b.umul(m, top_k);
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, top_k));
    const slot = b.uadd(base_slot, k);
    const w = b.loadF32(b.addrF32(weights_addr, slot));
    const v = b.loadF32(b.addr2D(expert_out_addr, slot, h_dim, col, 2));
    b.storeVar(acc_v, b.fma(v, w, b.loadVar(acc_v, tf32)));
    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    const if_sh = b.ifBegin(b.iNotEqual(shared_out_addr, b.constU64(0)));
    const sv = b.loadF32(b.addr2D(shared_out_addr, m, h_dim, col, 2));
    const preact = b.iNotEqual(b.and32(flags, b.constU32(MOE_COMBINE_FLAG_PREACTIVATED_GATE)), b.constU32(0));
    var if_sg = b.ifBegin(b.iNotEqual(shared_gate_addr, b.constU64(0)));
    const g_raw = b.loadF32(b.addrF32(shared_gate_addr, m));
    const g_eff = b.select(tf32, preact, g_raw, emitSigmoid(&b, g_raw));
    b.storeVar(acc_v, b.fma(sv, g_eff, b.loadVar(acc_v, tf32)));
    b.elseBegin(&if_sg);
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), sv));
    b.ifEnd(if_sg);
    b.ifEnd(if_sh);

    const out_ptr = b.addr2D(out_addr, m, h_dim, col, 2);
    const if_res = b.ifBegin(b.iNotEqual(b.and32(flags, b.constU32(MOE_COMBINE_FLAG_ADD_RESIDUAL)), b.constU32(0)));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadF32(out_ptr)));
    b.ifEnd(if_res);

    b.storeF32(out_ptr, b.loadVar(acc_v, tf32));
    return try b.finish();
}

// 6a. Mamba-2 4-tap depthwise causal conv1d + bias + SiLU + in-place conv_state update. Grid=(ceil(conv_dim,256),1,1), local=(256,1,1).
pub fn buildMamba2ConvSilu(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const in_proj_addr = b.loadSlot(0);
    const conv_w_addr = b.loadSlot(1);
    const conv_b_addr = b.loadSlot(2);
    const conv_state_addr = b.loadSlot(3);
    const conv_out_addr = b.loadSlot(4);
    const params_addr = b.loadSlot(5);

    const seq_len = loadParamU32(&b, params_addr, 0);
    const num_heads = loadParamU32(&b, params_addr, 4);
    const head_dim = loadParamU32(&b, params_addr, 8);
    const n_groups = loadParamU32(&b, params_addr, 12);
    const d_state = loadParamU32(&b, params_addr, 16);
    const raw_in_stride = loadParamU32(&b, params_addr, 20);
    const raw_conv_dim = loadParamU32(&b, params_addr, 24);
    const flags = loadParamU32(&b, params_addr, 28);
    const conv_w_dtype = loadParamU32(&b, params_addr, 44);

    const inter_dim = b.umul(num_heads, head_dim);
    const calc_conv_dim = b.uadd(inter_dim, b.shl32(b.umul(n_groups, d_state), b.constU32(1)));
    const conv_dim = b.select(tu32, b.iEqual(raw_conv_dim, b.constU32(0)), calc_conv_dim, raw_conv_dim);
    const calc_in_stride = b.uadd(b.uadd(inter_dim, conv_dim), num_heads);
    const in_stride = b.select(tu32, b.iEqual(raw_in_stride, b.constU32(0)), calc_in_stride, raw_in_stride);

    const ch = b.globalIdX();
    const oob = b.ifBegin(b.uGe(ch, conv_dim));
    b.ret();
    b.ifEnd(oob);

    const w_base = b.shl32(ch, b.constU32(2));
    const w0 = emitLoadWeightDynamic(&b, conv_w_addr, w_base, conv_w_dtype);
    const w1 = emitLoadWeightDynamic(&b, conv_w_addr, b.uadd(w_base, b.constU32(1)), conv_w_dtype);
    const w2 = emitLoadWeightDynamic(&b, conv_w_addr, b.uadd(w_base, b.constU32(2)), conv_w_dtype);
    const w3 = emitLoadWeightDynamic(&b, conv_w_addr, b.uadd(w_base, b.constU32(3)), conv_w_dtype);

    const bias_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_cb = b.ifBegin(b.iNotEqual(conv_b_addr, b.constU64(0)));
    b.storeVar(bias_v, emitLoadWeightDynamic(&b, conv_b_addr, ch, conv_w_dtype));
    b.ifEnd(if_cb);
    const bias = b.loadVar(bias_v, tf32);

    const st0_addr = b.addrF32(conv_state_addr, ch);
    const st1_addr = b.addrF32(conv_state_addr, b.uadd(conv_dim, ch));
    const st2_addr = b.addrF32(conv_state_addr, b.uadd(b.shl32(conv_dim, b.constU32(1)), ch));

    const h0_v = b.declVarInit(tf32, b.loadF32(st0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(st1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(st2_addr));

    const conv_at_zero = b.iNotEqual(b.and32(flags, b.constU32(MAMBA2_FLAG_CONV_AT_ZERO)), b.constU32(0));
    const x_col = b.select(tu32, conv_at_zero, ch, b.uadd(inter_dim, ch));

    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, seq_len));

    const cur = b.loadF32(b.addr2D(in_proj_addr, r, in_stride, x_col, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);
    const acc = b.fma(h0, w0, b.fma(h1, w1, b.fma(h2, w2, b.fma(cur, w3, bias))));
    b.storeF32(b.addr2D(conv_out_addr, r, conv_dim, ch, 2), emitSilu(&b, acc));
    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, cur);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    const do_commit = b.iEqual(b.and32(flags, b.constU32(MAMBA2_FLAG_NO_COMMIT)), b.constU32(0));
    const if_cm = b.ifBegin(do_commit);
    b.storeF32(st0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(st1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(st2_addr, b.loadVar(h2_v, tf32));
    b.ifEnd(if_cm);

    return try b.finish();
}

// 6b. Fused Mamba-2 SSD recurrence + in-place state update + per-group gated RMSNorm. Grid=(n_groups,1,1), local=(32,8,1).
pub fn buildMamba2ScanNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const shared_sq = b.declareWorkgroupArray(tf32, 8);
    const shared_v = b.declareWorkgroupArray(tf32, 4096);

    const conv_out_addr = b.loadSlot(0);
    const in_proj_addr = b.loadSlot(1);
    const a_log_addr = b.loadSlot(2);
    const dt_bias_addr = b.loadSlot(3);
    const d_skip_addr = b.loadSlot(4);
    const norm_w_addr = b.loadSlot(5);
    const state_addr = b.loadSlot(6);
    const out_addr = b.loadSlot(7);
    const params_addr = b.loadSlot(8);

    const seq_len = loadParamU32(&b, params_addr, 0);
    const num_heads = loadParamU32(&b, params_addr, 4);
    const head_dim = loadParamU32(&b, params_addr, 8);
    const n_groups = loadParamU32(&b, params_addr, 12);
    const d_state = loadParamU32(&b, params_addr, 16);
    const raw_in_stride = loadParamU32(&b, params_addr, 20);
    const raw_conv_dim = loadParamU32(&b, params_addr, 24);
    const flags = loadParamU32(&b, params_addr, 28);
    const dt_min = loadParamF32(&b, params_addr, 32);
    const dt_max = loadParamF32(&b, params_addr, 36);
    const eps = loadParamF32(&b, params_addr, 40);
    const dt_bias_dtype = loadParamU32(&b, params_addr, 48);
    const d_skip_dtype = loadParamU32(&b, params_addr, 52);
    const norm_w_dtype = loadParamU32(&b, params_addr, 56);
    const a_log_dtype = loadParamU32(&b, params_addr, 60);

    const g = b.workgroupIdX();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const tid = b.uadd(b.shl32(wy, b.constU32(5)), lane);

    const oob = b.ifBegin(b.uGe(g, n_groups));
    b.ret();
    b.ifEnd(oob);

    const inter_dim = b.umul(num_heads, head_dim);
    const calc_conv_dim = b.uadd(inter_dim, b.shl32(b.umul(n_groups, d_state), b.constU32(1)));
    const conv_dim = b.select(tu32, b.iEqual(raw_conv_dim, b.constU32(0)), calc_conv_dim, raw_conv_dim);
    const calc_in_stride = b.uadd(b.uadd(inter_dim, conv_dim), num_heads);
    const in_stride = b.select(tu32, b.iEqual(raw_in_stride, b.constU32(0)), calc_in_stride, raw_in_stride);
    const dt_offset = b.uadd(inter_dim, conv_dim);

    const heads_per_group = b.uMax(tu32, b.udiv32(num_heads, n_groups), b.constU32(1));
    const group_size = b.umul(heads_per_group, head_dim);
    const group_ch_base = b.umul(g, group_size);
    const group_h_base = b.umul(g, heads_per_group);

    const b_col_base = b.uadd(inter_dim, b.umul(g, d_state));
    const c_col_base = b.uadd(b.uadd(inter_dim, b.umul(n_groups, d_state)), b.umul(g, d_state));
    const has_dt_bias = b.iNotEqual(dt_bias_addr, b.constU64(0));
    const has_d_skip = b.iNotEqual(d_skip_addr, b.constU64(0));
    const has_norm_w = b.iNotEqual(norm_w_addr, b.constU64(0));
    const do_commit = b.logicalOr(b.iEqual(b.and32(flags, b.constU32(MAMBA2_FLAG_NO_COMMIT)), b.constU32(0)), b.uGt(seq_len, b.constU32(1)));
    const is_dstate_128 = b.iEqual(d_state, b.constU32(128));
    const is_l0 = b.iEqual(lane, b.constU32(0));
    const use_lds_v = b.uLe(group_size, b.constU32(4096));
    const lane_vec_off64 = b.shlU64(b.u32ToU64(lane), 4);
    const d_state64 = b.u32ToU64(d_state);

    const r_v = b.declVarInit(tu32, b.constU32(0));
    const ho_v = b.declVar(tu32);
    const d_v = b.declVar(tu32);
    const s_v = b.declVar(tu32);
    const lc_v = b.declVar(tu32);
    const sq_v = b.declVar(tf32);
    const dtb_v = b.declVar(tf32);
    const dskip_v = b.declVar(tf32);
    const ypart_v = b.declVar(tf32);
    const nw_v = b.declVar(tf32);

    const lp_r = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp_r, b.uLt(r, seq_len));

    const crow = b.addr2D(conv_out_addr, r, conv_dim, b.constU32(0), 2);
    const irow = b.addr2D(in_proj_addr, r, in_stride, b.constU32(0), 2);
    const orow = b.addr2D(out_addr, r, inter_dim, b.constU32(0), 2);
    const b_ptr = b.addrF32(crow, b_col_base);
    const c_ptr = b.addrF32(crow, c_col_base);

    b.storeVar(sq_v, b.constF32(0.0));
    b.storeVar(ho_v, b.constU32(0));
    const lp_h = b.loopBegin();
    const ho = b.loadVar(ho_v, tu32);
    b.loopCond(lp_h, b.uLt(ho, heads_per_group));

    const h = b.uadd(group_h_base, ho);
    const neg_a = b.fneg(b.exp(emitLoadWeightDynamic(&b, a_log_addr, h, a_log_dtype)));
    b.storeVar(dtb_v, b.constF32(0.0));
    const if_dtb = b.ifBegin(has_dt_bias);
    b.storeVar(dtb_v, emitLoadWeightDynamic(&b, dt_bias_addr, h, dt_bias_dtype));
    b.ifEnd(if_dtb);

    b.storeVar(dskip_v, b.constF32(0.0));
    const if_dsk = b.ifBegin(has_d_skip);
    b.storeVar(dskip_v, emitLoadWeightDynamic(&b, d_skip_addr, h, d_skip_dtype));
    b.ifEnd(if_dsk);

    const dt_raw = b.fadd(b.loadF32(b.addrF32(irow, b.uadd(dt_offset, h))), b.loadVar(dtb_v, tf32));
    const dt_sp = emitSoftplus(&b, dt_raw);
    const dt_lo = b.fMax(dt_sp, dt_min);
    const dt = b.select(tf32, b.fGt(dt_max, b.constF32(0.0)), b.fMin(dt_lo, dt_max), dt_lo);
    const decay = b.exp(b.fmul(dt, neg_a));
    const d_val = b.loadVar(dskip_v, tf32);

    b.storeVar(d_v, wy);
    const lp_d = b.loopBegin();
    const d = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(d, head_dim));

    const ch = b.uadd(b.umul(h, head_dim), d);
    const x_val = b.loadF32(b.addrF32(crow, ch));
    const dtx = b.fmul(dt, x_val);
    const st_row = b.addU64(state_addr, b.shlU64(b.mulU64(b.u32ToU64(ch), d_state64), 2));

    var if_128 = b.ifBegin(is_dstate_128);
    {
        const st_ptr = b.addU64(st_row, lane_vec_off64);
        const s_old = b.loadV4F32A(st_ptr, 4);
        const b4 = b.loadV4F32A(b.addU64(b_ptr, lane_vec_off64), 4);
        const c4 = b.loadV4F32A(b.addU64(c_ptr, lane_vec_off64), 4);

        var sn: [4]u32 = undefined;
        var yp = b.constF32(0.0);
        inline for (0..4) |ci| {
            const so_i = b.compositeExtract(tf32, s_old, @intCast(ci));
            const b_i = b.compositeExtract(tf32, b4, @intCast(ci));
            const c_i = b.compositeExtract(tf32, c4, @intCast(ci));
            sn[ci] = b.fma(so_i, decay, b.fmul(b_i, dtx));
            yp = b.fma(sn[ci], c_i, yp);
        }
        const if_st4 = b.ifBegin(do_commit);
        b.storeV4F32A(st_ptr, b.compositeConstruct(tv4f32, &sn), 4);
        b.ifEnd(if_st4);
        b.storeVar(ypart_v, yp);
    }
    b.elseBegin(&if_128);
    {
        b.storeVar(ypart_v, b.constF32(0.0));
        b.storeVar(s_v, lane);
        const lp_s = b.loopBegin();
        const s = b.loadVar(s_v, tu32);
        b.loopCond(lp_s, b.uLt(s, d_state));
        const st_p = b.addrF32(st_row, s);
        const s_old = b.loadF32(st_p);
        const bv = b.loadF32(b.addrF32(b_ptr, s));
        const cv = b.loadF32(b.addrF32(c_ptr, s));
        const s_new = b.fma(s_old, decay, b.fmul(bv, dtx));
        const if_sts = b.ifBegin(do_commit);
        b.storeF32(st_p, s_new);
        b.ifEnd(if_sts);
        b.storeVar(ypart_v, b.fma(s_new, cv, b.loadVar(ypart_v, tf32)));
        b.loopContinue(lp_s);
        b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(32)));
        b.loopEnd(lp_s);
    }
    b.ifEnd(if_128);

    const y_sum = reduceWave32(&b, b.loadVar(ypart_v, tf32));
    const if_w = b.ifBegin(is_l0);
    const y = b.fma(d_val, x_val, y_sum);
    const z_val = b.loadF32(b.addrF32(irow, ch));
    const v = b.fmul(y, emitSilu(&b, z_val));
    const local_ch = b.uadd(b.umul(ho, head_dim), d);
    var if_sv = b.ifBegin(use_lds_v);
    b.storeWorkgroup(shared_v, local_ch, v);
    b.elseBegin(&if_sv);
    b.storeF32(b.addrF32(orow, ch), v);
    b.ifEnd(if_sv);
    b.storeVar(sq_v, b.fma(v, v, b.loadVar(sq_v, tf32)));
    b.ifEnd(if_w);

    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(8)));
    b.loopEnd(lp_d);

    b.loopContinue(lp_h);
    b.storeVar(ho_v, b.uadd(b.loadVar(ho_v, tu32), b.constU32(1)));
    b.loopEnd(lp_h);

    const if_sq = b.ifBegin(is_l0);
    b.storeWorkgroup(shared_sq, wy, b.loadVar(sq_v, tf32));
    b.ifEnd(if_sq);
    b.workgroupBarrier();

    var total_sq = b.loadWorkgroup(shared_sq, b.constU32(0));
    inline for (1..8) |si| {
        total_sq = b.fadd(total_sq, b.loadWorkgroup(shared_sq, b.constU32(@intCast(si))));
    }
    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, group_size)), eps));

    var if_nl = b.ifBegin(use_lds_v);
    {
        b.storeVar(lc_v, tid);
        const lp_n = b.loopBegin();
        const lc = b.loadVar(lc_v, tu32);
        b.loopCond(lp_n, b.uLt(lc, group_size));
        const nch = b.uadd(group_ch_base, lc);
        const nv = b.loadWorkgroup(shared_v, lc);
        b.storeVar(nw_v, b.constF32(1.0));
        const if_nw = b.ifBegin(has_norm_w);
        b.storeVar(nw_v, emitLoadWeightDynamic(&b, norm_w_addr, nch, norm_w_dtype));
        b.ifEnd(if_nw);
        b.storeF32(b.addrF32(orow, nch), b.fmul(b.fmul(nv, inv_rms), b.loadVar(nw_v, tf32)));
        b.loopContinue(lp_n);
        b.storeVar(lc_v, b.uadd(b.loadVar(lc_v, tu32), b.constU32(256)));
        b.loopEnd(lp_n);
    }
    b.elseBegin(&if_nl);
    {
        const if_nl0 = b.ifBegin(is_l0);
        b.storeVar(ho_v, b.constU32(0));
        const lp_nh = b.loopBegin();
        const nho = b.loadVar(ho_v, tu32);
        b.loopCond(lp_nh, b.uLt(nho, heads_per_group));
        const nh = b.uadd(group_h_base, nho);
        b.storeVar(d_v, wy);
        const lp_nd = b.loopBegin();
        const nd = b.loadVar(d_v, tu32);
        b.loopCond(lp_nd, b.uLt(nd, head_dim));
        const nch = b.uadd(b.umul(nh, head_dim), nd);
        const nptr = b.addrF32(orow, nch);
        const nv = b.loadF32(nptr);
        b.storeVar(nw_v, b.constF32(1.0));
        const if_nw2 = b.ifBegin(has_norm_w);
        b.storeVar(nw_v, emitLoadWeightDynamic(&b, norm_w_addr, nch, norm_w_dtype));
        b.ifEnd(if_nw2);
        b.storeF32(nptr, b.fmul(b.fmul(nv, inv_rms), b.loadVar(nw_v, tf32)));
        b.loopContinue(lp_nd);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(8)));
        b.loopEnd(lp_nd);
        b.loopContinue(lp_nh);
        b.storeVar(ho_v, b.uadd(b.loadVar(ho_v, tu32), b.constU32(1)));
        b.loopEnd(lp_nh);
        b.ifEnd(if_nl0);
    }
    b.ifEnd(if_nl);
    b.workgroupBarrier();

    b.loopContinue(lp_r);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp_r);

    return try b.finish();
}

// 7. LiquidAI LFM2 / LFM2.5 gated causal depthwise ShortConv (L_cache <= 8) with in-place state ring. Grid=(ceil(H,256),1,1), local=(256,1,1).
pub fn buildShortConvStep(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const bcx_addr = b.loadSlot(0);
    const in_bias_addr = b.loadSlot(1);
    const conv_w_addr = b.loadSlot(2);
    const conv_bias_addr = b.loadSlot(3);
    const conv_state_addr = b.loadSlot(4);
    const out_addr = b.loadSlot(5);
    const params_addr = b.loadSlot(6);

    const seq_len = loadParamU32(&b, params_addr, 0);
    const hidden = loadParamU32(&b, params_addr, 4);
    const l_cache_raw = loadParamU32(&b, params_addr, 8);
    const flags = loadParamU32(&b, params_addr, 12);
    const in_bias_dtype = loadParamU32(&b, params_addr, 16);
    const conv_w_dtype = loadParamU32(&b, params_addr, 20);
    const conv_bias_dtype = loadParamU32(&b, params_addr, 24);

    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, hidden));
    b.ret();
    b.ifEnd(oob);

    const l_cache = b.uMin(tu32, b.uMax(tu32, l_cache_raw, b.constU32(1)), b.constU32(8));
    const h_hist = b.usub(l_cache, b.constU32(1));
    const two_h = b.shl32(hidden, b.constU32(1));
    const stride3 = b.uadd(two_h, hidden);

    var w_vars: [8]u32 = undefined;
    const w_row_base = b.umul(c, l_cache);
    inline for (0..8) |k| {
        w_vars[k] = b.declVarInit(tf32, b.constF32(0.0));
        const if_wk = b.ifBegin(b.uLt(b.constU32(@intCast(k)), l_cache));
        b.storeVar(w_vars[k], emitLoadWeightDynamic(&b, conv_w_addr, b.uadd(w_row_base, b.constU32(@intCast(k))), conv_w_dtype));
        b.ifEnd(if_wk);
    }

    const cb_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_cb = b.ifBegin(b.iNotEqual(conv_bias_addr, b.constU64(0)));
    b.storeVar(cb_v, emitLoadWeightDynamic(&b, conv_bias_addr, c, conv_bias_dtype));
    b.ifEnd(if_cb);
    const cb = b.loadVar(cb_v, tf32);

    const ib_b_v = b.declVarInit(tf32, b.constF32(0.0));
    const ib_c_v = b.declVarInit(tf32, b.constF32(0.0));
    const ib_x_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_ib = b.ifBegin(b.iNotEqual(in_bias_addr, b.constU64(0)));
    b.storeVar(ib_b_v, emitLoadWeightDynamic(&b, in_bias_addr, c, in_bias_dtype));
    b.storeVar(ib_c_v, emitLoadWeightDynamic(&b, in_bias_addr, b.uadd(hidden, c), in_bias_dtype));
    b.storeVar(ib_x_v, emitLoadWeightDynamic(&b, in_bias_addr, b.uadd(two_h, c), in_bias_dtype));
    b.ifEnd(if_ib);
    const ib_b = b.loadVar(ib_b_v, tf32);
    const ib_c = b.loadVar(ib_c_v, tf32);
    const ib_x = b.loadVar(ib_x_v, tf32);

    var ring_vars: [7]u32 = undefined;
    inline for (0..7) |k| {
        ring_vars[k] = b.declVarInit(tf32, b.constF32(0.0));
        const if_rk = b.ifBegin(b.uLt(b.constU32(@intCast(k)), h_hist));
        b.storeVar(ring_vars[k], b.loadF32(b.addr2D(conv_state_addr, b.constU32(@intCast(k)), hidden, c, 2)));
        b.ifEnd(if_rk);
    }

    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, seq_len));

    const row_bcx = b.addr2D(bcx_addr, r, stride3, b.constU32(0), 2);
    const b_val = b.fadd(b.loadF32(b.addrF32(row_bcx, c)), ib_b);
    const c_val = b.fadd(b.loadF32(b.addrF32(row_bcx, b.uadd(hidden, c))), ib_c);
    const x_val = b.fadd(b.loadF32(b.addrF32(row_bcx, b.uadd(two_h, c))), ib_x);
    const bx = b.fmul(b_val, x_val);

    var acc = cb;
    inline for (0..8) |k| {
        const ck = b.constU32(@intCast(k));
        const tap_val = if (k == 7)
            bx
        else
            b.select(tf32, b.iEqual(ck, h_hist), bx, b.loadVar(ring_vars[k], tf32));
        const w_eff = b.select(tf32, b.uLt(ck, l_cache), b.loadVar(w_vars[k], tf32), b.constF32(0.0));
        acc = b.fma(tap_val, w_eff, acc);
    }

    b.storeF32(b.addr2D(out_addr, r, hidden, c, 2), b.fmul(c_val, acc));

    inline for (0..7) |k| {
        const ck = b.constU32(@intCast(k));
        const ck1 = b.constU32(@intCast(k + 1));
        const nxt = if (k == 6)
            bx
        else
            b.select(tf32, b.iEqual(ck1, h_hist), bx, b.loadVar(ring_vars[k + 1], tf32));
        b.storeVar(ring_vars[k], b.select(tf32, b.uLt(ck, h_hist), nxt, b.loadVar(ring_vars[k], tf32)));
    }

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    const do_commit = b.iEqual(b.and32(flags, b.constU32(SHORTCONV_FLAG_NO_COMMIT)), b.constU32(0));
    const if_cm = b.ifBegin(do_commit);
    inline for (0..7) |k| {
        const if_sk = b.ifBegin(b.uLt(b.constU32(@intCast(k)), h_hist));
        b.storeF32(b.addr2D(conv_state_addr, b.constU32(@intCast(k)), hidden, c, 2), b.loadVar(ring_vars[k], tf32));
        b.ifEnd(if_sk);
    }
    b.ifEnd(if_cm);

    return try b.finish();
}

// 8. DeepSeek-V2/V3/GLM-5 Multi-Head Latent Attention (absorbed latent cache or expanded K/V cache). Grid=(n_heads, seq_len, 1), local=(32,4,1).
pub fn buildMlaDecodeAttn(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_q = b.declareWorkgroupArray(tf32, 1024);
    const shared_acc = b.declareWorkgroupArray(tf32, 4096);
    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);

    const q_addr = b.loadSlot(0);
    const k_cache = b.loadSlot(1);
    const v_cache = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const params_addr = b.loadSlot(4);

    const n_heads = loadParamU32(&b, params_addr, 0);
    const qk_nope_dim = loadParamU32(&b, params_addr, 4);
    const qk_rope_dim = loadParamU32(&b, params_addr, 8);
    const v_head_dim = loadParamU32(&b, params_addr, 12);
    const kv_lora_rank = loadParamU32(&b, params_addr, 16);
    const kv_len_param = loadParamU32(&b, params_addr, 20);
    const kv_row_stride_param = loadParamU32(&b, params_addr, 24);
    const seq_len_raw = loadParamU32(&b, params_addr, 28);
    const start_pos = loadParamU32(&b, params_addr, 32);
    const flags = loadParamU32(&b, params_addr, 36);
    const raw_scale = loadParamF32(&b, params_addr, 40);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const tid = b.uadd(b.shl32(wy, b.constU32(5)), lane);
    const eff_seq = b.uMax(tu32, seq_len_raw, b.constU32(1));

    const oob = b.ifBegin(b.logicalOr(b.uGe(head, n_heads), b.uGe(row, eff_seq)));
    b.ret();
    b.ifEnd(oob);

    const is_absorbed = b.iNotEqual(b.and32(flags, b.constU32(MLA_FLAG_ABSORBED)), b.constU32(0));
    const cache_is_f32 = b.iNotEqual(b.and32(flags, b.constU32(MLA_FLAG_CACHE_F32)), b.constU32(0));
    const elem_shift = b.select(tu32, cache_is_f32, b.constU32(2), b.constU32(1));

    const exp_qk_dim = b.uadd(qk_nope_dim, qk_rope_dim);
    const abs_qk_dim = b.uadd(kv_lora_rank, qk_rope_dim);
    const qk_dim = b.select(tu32, is_absorbed, abs_qk_dim, exp_qk_dim);
    const v_dim = b.select(tu32, is_absorbed, kv_lora_rank, v_head_dim);

    const default_scale = b.inverseSqrt(b.uToF(tf32, b.uMax(tu32, exp_qk_dim, b.constU32(1))));
    const scale = b.select(tf32, b.fEq(raw_scale, b.constF32(0.0)), default_scale, raw_scale);

    const raw_causal_len = b.uadd(b.uadd(start_pos, row), b.constU32(1));
    const clamped_causal = b.select(tu32, b.uGt(kv_len_param, b.constU32(0)), b.uMin(tu32, raw_causal_len, kv_len_param), raw_causal_len);
    const eff_kv_len = b.select(tu32, b.uGt(eff_seq, b.constU32(1)), clamped_causal, kv_len_param);

    const tight_k_stride = b.select(tu32, is_absorbed, qk_dim, b.umul(n_heads, qk_dim));
    const tight_v_stride = b.select(tu32, is_absorbed, qk_dim, b.umul(n_heads, v_dim));
    const has_stride = b.iNotEqual(kv_row_stride_param, b.constU32(0));
    const k_row_stride64 = b.u32ToU64(b.select(tu32, has_stride, kv_row_stride_param, tight_k_stride));
    const v_row_stride64 = b.u32ToU64(b.select(tu32, has_stride, kv_row_stride_param, tight_v_stride));

    const k_head_off64 = b.u32ToU64(b.select(tu32, is_absorbed, b.constU32(0), b.umul(head, qk_dim)));
    const v_head_off64 = b.u32ToU64(b.select(tu32, is_absorbed, b.constU32(0), b.umul(head, v_dim)));
    const v_base_addr = b.select(b.typeU64(), b.logicalAnd(is_absorbed, b.iEqual(v_cache, b.constU64(0))), k_cache, v_cache);

    const head_linear = b.uadd(b.umul(row, n_heads), head);
    const q_base = b.addr2D(q_addr, head_linear, qk_dim, b.constU32(0), 2);
    const out_base = b.addr2D(out_addr, head_linear, v_dim, b.constU32(0), 2);

    // Load scaled Q into LDS once for all 4 waves
    const d_v = b.declVarInit(tu32, tid);
    const lp_lq = b.loopBegin();
    const dq = b.loadVar(d_v, tu32);
    b.loopCond(lp_lq, b.uLt(dq, qk_dim));
    b.storeWorkgroup(shared_q, dq, b.fmul(b.loadF32(b.addrF32(q_base, dq)), scale));
    b.loopContinue(lp_lq);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(128)));
    b.loopEnd(lp_lq);
    b.workgroupBarrier();

    const use_reg_acc = b.uLe(v_dim, b.constU32(512));
    const use_reg_small = b.uLe(v_dim, b.constU32(128));
    var acc_vars: [16]u32 = undefined;
    inline for (0..16) |bi| {
        acc_vars[bi] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const acc_row_base = b.umul(wy, v_dim);
    const if_zlds = b.ifBegin(b.logicalNot(use_reg_acc));
    b.storeVar(d_v, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, v_dim));
    b.storeWorkgroup(shared_acc, b.uadd(acc_row_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);
    b.ifEnd(if_zlds);

    const log2e = b.constF32(LOG2E_F32);
    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const dot_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const t_v = b.declVarInit(tu32, wy);

    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, eff_kv_len));

    const t64 = b.u32ToU64(t);
    const shift64 = b.u32ToU64(elem_shift);
    const k_elem64 = b.addU64(b.mulU64(t64, k_row_stride64), k_head_off64);
    const v_elem64 = b.addU64(b.mulU64(t64, v_row_stride64), v_head_off64);
    const k_ptr = b.addU64(k_cache, b.shl(b.typeU64(), k_elem64, shift64));
    const v_ptr = b.addU64(v_base_addr, b.shl(b.typeU64(), v_elem64, shift64));

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_dot = b.loopBegin();
    const dk = b.loadVar(d_v, tu32);
    b.loopCond(lp_dot, b.uLt(dk, qk_dim));
    const kv = emitLoadCacheElem(&b, k_ptr, dk, cache_is_f32);
    b.storeVar(dot_v, b.fma(b.loadWorkgroup(shared_q, dk), kv, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_dot);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_dot);

    const score = reduceWave32(&b, b.loadVar(dot_v, tf32));
    const s2 = b.fmul(score, log2e);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, s2);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, s2);
    const a_val = b.exp2(b.fsub(cur_m, new_m));
    const p_val = b.exp2(b.fsub(s2, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_first);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);

    var if_r128 = b.ifBegin(use_reg_small);
    inline for (0..4) |bi| {
        const dv_i = b.uadd(lane, b.constU32(@intCast(bi * 32)));
        const if_dv = b.ifBegin(b.uLt(dv_i, v_dim));
        const vv = emitLoadCacheElem(&b, v_ptr, dv_i, cache_is_f32);
        b.storeVar(acc_vars[bi], b.fma(b.loadVar(acc_vars[bi], tf32), alpha, b.fmul(prob, vv)));
        b.ifEnd(if_dv);
    }
    b.elseBegin(&if_r128);
    var if_r512 = b.ifBegin(use_reg_acc);
    inline for (0..16) |bi| {
        const dv_i = b.uadd(lane, b.constU32(@intCast(bi * 32)));
        const if_dv = b.ifBegin(b.uLt(dv_i, v_dim));
        const vv = emitLoadCacheElem(&b, v_ptr, dv_i, cache_is_f32);
        b.storeVar(acc_vars[bi], b.fma(b.loadVar(acc_vars[bi], tf32), alpha, b.fmul(prob, vv)));
        b.ifEnd(if_dv);
    }
    b.elseBegin(&if_r512);
    b.storeVar(d_v, lane);
    const lp_vl = b.loopBegin();
    const dvl = b.loadVar(d_v, tu32);
    b.loopCond(lp_vl, b.uLt(dvl, v_dim));
    const slot = b.uadd(acc_row_base, dvl);
    const vv = emitLoadCacheElem(&b, v_ptr, dvl, cache_is_f32);
    b.storeWorkgroup(shared_acc, slot, b.fma(b.loadWorkgroup(shared_acc, slot), alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_vl);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_vl);
    b.ifEnd(if_r512);
    b.ifEnd(if_r128);

    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_t);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);

    const if_flush = b.ifBegin(use_reg_acc);
    inline for (0..16) |bi| {
        const dv_i = b.uadd(lane, b.constU32(@intCast(bi * 32)));
        const if_dv = b.ifBegin(b.uLt(dv_i, v_dim));
        b.storeWorkgroup(shared_acc, b.uadd(acc_row_base, dv_i), b.loadVar(acc_vars[bi], tf32));
        b.ifEnd(if_dv);
    }
    b.ifEnd(if_flush);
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
        ws[s] = b.select(tf32, pos_l, b.exp2(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..4) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    b.storeVar(d_v, lane);
    const lp_out = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_out, b.uLt(dout, v_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..4) |s| {
        o = b.fma(b.loadWorkgroup(shared_acc, b.uadd(b.umul(b.constU32(@intCast(s)), v_dim), dout)), ws[s], o);
    }
    b.storeF32(b.addrF32(out_base, dout), o);
    b.loopContinue(lp_out);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_out);
    b.ifEnd(if_w0);

    return try b.finish();
}

// 8b. MLA in-place Q tail-RoPE over [qk_nope .. qk_nope + qk_rope]. Grid=(n_heads, seq_len, 1), local=(32,1,1).
pub fn buildMlaQRope(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const q_addr = b.loadSlot(0);
    const inv_freq_addr = b.loadSlot(1);
    const params_addr = b.loadSlot(2);

    const n_heads = loadParamU32(&b, params_addr, 0);
    const qk_nope_dim = loadParamU32(&b, params_addr, 4);
    const qk_rope_dim = loadParamU32(&b, params_addr, 8);
    const seq_len_raw = loadParamU32(&b, params_addr, 28);
    const start_pos = loadParamU32(&b, params_addr, 32);
    const flags = loadParamU32(&b, params_addr, 36);
    const raw_mscale = loadParamF32(&b, params_addr, 44);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const eff_seq = b.uMax(tu32, seq_len_raw, b.constU32(1));

    const oob = b.ifBegin(b.logicalOr(b.uGe(head, n_heads), b.uGe(row, eff_seq)));
    b.ret();
    b.ifEnd(oob);

    const q_hd = b.uadd(qk_nope_dim, qk_rope_dim);
    const head_linear = b.uadd(b.umul(row, n_heads), head);
    const q_pe = b.addr2D(q_addr, head_linear, q_hd, qk_nope_dim, 2);
    const half_r = b.shr32(qk_rope_dim, b.constU32(1));
    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(MLA_FLAG_ROPE_INTERLEAVED)), b.constU32(0));
    const mscale = b.select(tf32, b.fEq(raw_mscale, b.constF32(0.0)), b.constF32(1.0), raw_mscale);
    const token_pos = b.uToF(tf32, b.uadd(start_pos, row));

    const i_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, half_r));

    const freq = b.loadF32(b.addrF32(inv_freq_addr, i));
    const angle = b.fmul(token_pos, freq);
    const c = b.fmul(b.cos(angle), mscale);
    const s = b.fmul(b.sin(angle), mscale);

    const idx0 = b.select(tu32, is_interleaved, b.shl32(i, b.constU32(1)), i);
    const idx1 = b.select(tu32, is_interleaved, b.uadd(b.shl32(i, b.constU32(1)), b.constU32(1)), b.uadd(i, half_r));
    const p0 = b.addrF32(q_pe, idx0);
    const p1 = b.addrF32(q_pe, idx1);
    const a_val = b.loadF32(p0);
    const b_val = b.loadF32(p1);
    b.storeF32(p0, b.fsub(b.fmul(a_val, c), b.fmul(b_val, s)));
    b.storeF32(p1, b.fadd(b.fmul(b_val, c), b.fmul(a_val, s)));

    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    return try b.finish();
}

// 8c. MLA kv_a RMSNorm + shared k_pe RoPE + optional compressed latent cache write. Grid=(seq_len,1,1), local=(256,1,1).
pub fn buildMlaKvPrep(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 256);

    const kv_a_addr = b.loadSlot(0);
    const kv_a_bias_addr = b.loadSlot(1);
    const kv_norm_w_addr = b.loadSlot(2);
    const inv_freq_addr = b.loadSlot(3);
    const kv_lat_out_addr = b.loadSlot(4);
    const kpe_out_addr = b.loadSlot(5);
    const kv_lat_cache_addr = b.loadSlot(6);
    const eps = b.loadSlotF32Lo(7);
    const w_dtype = b.loadSlotU32Hi(7);
    const params_addr = b.loadSlot(8);

    const qk_rope_dim = loadParamU32(&b, params_addr, 8);
    const kv_lora_rank = loadParamU32(&b, params_addr, 16);
    const kv_row_stride_param = loadParamU32(&b, params_addr, 24);
    const seq_len_raw = loadParamU32(&b, params_addr, 28);
    const start_pos = loadParamU32(&b, params_addr, 32);
    const flags = loadParamU32(&b, params_addr, 36);
    const raw_mscale = loadParamF32(&b, params_addr, 44);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const eff_seq = b.uMax(tu32, seq_len_raw, b.constU32(1));
    const oob = b.ifBegin(b.uGe(row, eff_seq));
    b.ret();
    b.ifEnd(oob);

    const kv_a_stride = b.uadd(kv_lora_rank, qk_rope_dim);
    const cache_stride = b.select(tu32, b.iNotEqual(kv_row_stride_param, b.constU32(0)), kv_row_stride_param, kv_a_stride);
    const cache_is_f32 = b.iNotEqual(b.and32(flags, b.constU32(MLA_FLAG_CACHE_F32)), b.constU32(0));
    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(MLA_FLAG_ROPE_INTERLEAVED)), b.constU32(0));
    const mscale = b.select(tf32, b.fEq(raw_mscale, b.constF32(0.0)), b.constF32(1.0), raw_mscale);
    const has_bias = b.iNotEqual(kv_a_bias_addr, b.constU64(0));
    const write_lat = b.iNotEqual(kv_lat_out_addr, b.constU64(0));
    const write_kpe = b.iNotEqual(kpe_out_addr, b.constU64(0));
    const write_cache = b.iNotEqual(kv_lat_cache_addr, b.constU64(0));

    const row_in = b.addr2D(kv_a_addr, row, kv_a_stride, b.constU32(0), 2);
    const lat_dst = b.addr2D(kv_lat_out_addr, row, kv_lora_rank, b.constU32(0), 2);
    const kpe_dst = b.addr2D(kpe_out_addr, row, qk_rope_dim, b.constU32(0), 2);
    const dst_pos = b.uadd(start_pos, row);
    const cache_elem_off64 = b.mulU64(b.u32ToU64(dst_pos), b.u32ToU64(cache_stride));
    const elem_shift64 = b.u32ToU64(b.select(tu32, cache_is_f32, b.constU32(2), b.constU32(1)));
    const cache_row = b.addU64(kv_lat_cache_addr, b.shl(b.typeU64(), cache_elem_off64, elem_shift64));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const val_v = b.declVar(tf32);

    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, kv_lora_rank));
    b.storeVar(val_v, b.loadF32(b.addrF32(row_in, d1)));
    const if_b1 = b.ifBegin(has_bias);
    b.storeVar(val_v, b.fadd(b.loadVar(val_v, tf32), emitLoadWeightDynamic(&b, kv_a_bias_addr, d1, w_dtype)));
    b.ifEnd(if_b1);
    const vv1 = b.loadVar(val_v, tf32);
    b.storeVar(sq_v, b.fma(vv1, vv1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const total_sq = emitWgTreeSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, kv_lora_rank)), eps));

    b.storeVar(d_v, lid);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(d2, kv_lora_rank));
    b.storeVar(val_v, b.loadF32(b.addrF32(row_in, d2)));
    const if_b2 = b.ifBegin(has_bias);
    b.storeVar(val_v, b.fadd(b.loadVar(val_v, tf32), emitLoadWeightDynamic(&b, kv_a_bias_addr, d2, w_dtype)));
    b.ifEnd(if_b2);
    const wv = emitLoadWeightDynamic(&b, kv_norm_w_addr, d2, w_dtype);
    const normed = b.fmul(b.fmul(b.loadVar(val_v, tf32), inv), wv);
    const if_wl = b.ifBegin(write_lat);
    b.storeF32(b.addrF32(lat_dst, d2), normed);
    b.ifEnd(if_wl);
    const if_wc = b.ifBegin(write_cache);
    emitStoreCacheElem(&b, cache_row, d2, normed, cache_is_f32);
    b.ifEnd(if_wc);
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    const half_r = b.shr32(qk_rope_dim, b.constU32(1));
    const token_pos = b.uToF(tf32, dst_pos);
    const a_v = b.declVar(tf32);
    const b_v = b.declVar(tf32);

    b.storeVar(d_v, lid);
    const lp3 = b.loopBegin();
    const ri = b.loadVar(d_v, tu32);
    b.loopCond(lp3, b.uLt(ri, half_r));
    const freq = b.loadF32(b.addrF32(inv_freq_addr, ri));
    const angle = b.fmul(token_pos, freq);
    const cv = b.fmul(b.cos(angle), mscale);
    const sv = b.fmul(b.sin(angle), mscale);
    const idx0 = b.select(tu32, is_interleaved, b.shl32(ri, b.constU32(1)), ri);
    const idx1 = b.select(tu32, is_interleaved, b.uadd(b.shl32(ri, b.constU32(1)), b.constU32(1)), b.uadd(ri, half_r));
    const s0 = b.uadd(kv_lora_rank, idx0);
    const s1 = b.uadd(kv_lora_rank, idx1);
    b.storeVar(a_v, b.loadF32(b.addrF32(row_in, s0)));
    b.storeVar(b_v, b.loadF32(b.addrF32(row_in, s1)));
    const if_b3 = b.ifBegin(has_bias);
    b.storeVar(a_v, b.fadd(b.loadVar(a_v, tf32), emitLoadWeightDynamic(&b, kv_a_bias_addr, s0, w_dtype)));
    b.storeVar(b_v, b.fadd(b.loadVar(b_v, tf32), emitLoadWeightDynamic(&b, kv_a_bias_addr, s1, w_dtype)));
    b.ifEnd(if_b3);
    const av = b.loadVar(a_v, tf32);
    const bv = b.loadVar(b_v, tf32);
    const r0 = b.fsub(b.fmul(av, cv), b.fmul(bv, sv));
    const r1 = b.fadd(b.fmul(bv, cv), b.fmul(av, sv));
    const if_wk = b.ifBegin(write_kpe);
    b.storeF32(b.addrF32(kpe_dst, idx0), r0);
    b.storeF32(b.addrF32(kpe_dst, idx1), r1);
    b.ifEnd(if_wk);
    const if_wcp = b.ifBegin(write_cache);
    emitStoreCacheElem(&b, cache_row, s0, r0, cache_is_f32);
    emitStoreCacheElem(&b, cache_row, s1, r1, cache_is_f32);
    b.ifEnd(if_wcp);
    b.loopContinue(lp3);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp3);

    return try b.finish();
}

// 8d. MLA expanded kv_b + shared k_pe scatter into K/V caches. Grid=(n_heads, seq_len, 1), local=(32,1,1).
pub fn buildMlaKvScatter(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();

    const kv_b_addr = b.loadSlot(0);
    const kpe_addr = b.loadSlot(1);
    const k_cache = b.loadSlot(2);
    const v_cache = b.loadSlot(3);
    const params_addr = b.loadSlot(4);

    const n_heads = loadParamU32(&b, params_addr, 0);
    const qk_nope_dim = loadParamU32(&b, params_addr, 4);
    const qk_rope_dim = loadParamU32(&b, params_addr, 8);
    const v_head_dim = loadParamU32(&b, params_addr, 12);
    const kv_row_stride_param = loadParamU32(&b, params_addr, 24);
    const seq_len_raw = loadParamU32(&b, params_addr, 28);
    const start_pos = loadParamU32(&b, params_addr, 32);
    const flags = loadParamU32(&b, params_addr, 36);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const eff_seq = b.uMax(tu32, seq_len_raw, b.constU32(1));
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, n_heads), b.uGe(row, eff_seq)));
    b.ret();
    b.ifEnd(oob);

    const cache_is_f32 = b.iNotEqual(b.and32(flags, b.constU32(MLA_FLAG_CACHE_F32)), b.constU32(0));
    const elem_shift64 = b.u32ToU64(b.select(tu32, cache_is_f32, b.constU32(2), b.constU32(1)));
    const q_hd = b.uadd(qk_nope_dim, qk_rope_dim);
    const kvb_hd = b.uadd(qk_nope_dim, v_head_dim);
    const has_stride = b.iNotEqual(kv_row_stride_param, b.constU32(0));
    const k_stride64 = b.u32ToU64(b.select(tu32, has_stride, kv_row_stride_param, b.umul(n_heads, q_hd)));
    const v_stride64 = b.u32ToU64(b.select(tu32, has_stride, kv_row_stride_param, b.umul(n_heads, v_head_dim)));

    const head_linear = b.uadd(b.umul(row, n_heads), head);
    const src = b.addr2D(kv_b_addr, head_linear, kvb_hd, b.constU32(0), 2);
    const kpe = b.addr2D(kpe_addr, row, qk_rope_dim, b.constU32(0), 2);

    const dst_pos64 = b.u32ToU64(b.uadd(start_pos, row));
    const k_off64 = b.addU64(b.mulU64(dst_pos64, k_stride64), b.u32ToU64(b.umul(head, q_hd)));
    const v_off64 = b.addU64(b.mulU64(dst_pos64, v_stride64), b.u32ToU64(b.umul(head, v_head_dim)));
    const k_dst = b.addU64(k_cache, b.shl(b.typeU64(), k_off64, elem_shift64));
    const v_dst = b.addU64(v_cache, b.shl(b.typeU64(), v_off64, elem_shift64));

    const d_v = b.declVarInit(tu32, lane);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, qk_nope_dim));
    emitStoreCacheElem(&b, k_dst, d1, b.loadF32(b.addrF32(src, d1)), cache_is_f32);
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp1);

    b.storeVar(d_v, lane);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(d2, qk_rope_dim));
    emitStoreCacheElem(&b, k_dst, b.uadd(qk_nope_dim, d2), b.loadF32(b.addrF32(kpe, d2)), cache_is_f32);
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp2);

    b.storeVar(d_v, lane);
    const lp3 = b.loopBegin();
    const d3 = b.loadVar(d_v, tu32);
    b.loopCond(lp3, b.uLt(d3, v_head_dim));
    emitStoreCacheElem(&b, v_dst, d3, b.loadF32(b.addrF32(src, b.uadd(qk_nope_dim, d3))), cache_is_f32);
    b.loopContinue(lp3);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp3);

    return try b.finish();
}

fn verifyKernelModule(words: []const u32) !void {
    try spv.validateModule(words);
    const a = std.testing.allocator;
    const bound = words[3];

    var id_type = std.AutoHashMap(u32, u32).init(a);
    defer id_type.deinit();
    var ptr_pointee = std.AutoHashMap(u32, u32).init(a);
    defer ptr_pointee.deinit();
    var ptr_sc = std.AutoHashMap(u32, u32).init(a);
    defer ptr_sc.deinit();
    var global_defs = std.AutoHashMap(u32, void).init(a);
    defer global_defs.deinit();
    var iface_vars = std.AutoHashMap(u32, void).init(a);
    defer iface_vars.deinit();
    var global_vars = std.AutoHashMap(u32, u32).init(a);
    defer global_vars.deinit();
    var bool_ty_id: u32 = 0;

    const Block = struct {
        label: u32,
        start_word: usize,
        end_word: usize,
        succs: [2]u32 = .{ 0, 0 },
        succ_count: u8 = 0,
    };
    var blocks: std.ArrayList(Block) = .empty;
    defer blocks.deinit(a);
    var lbl_to_blk = std.AutoHashMap(u32, usize).init(a);
    defer lbl_to_blk.deinit();

    var pos: usize = 5;
    var in_func = false;
    var cur_blk: ?usize = null;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        if (!in_func) {
            switch (op) {
                spv.Op.entry_point => {
                    var idx: usize = 3;
                    while (idx < wc) : (idx += 1) {
                        const w = inst[idx];
                        if ((w & 0xFF) == 0 or ((w >> 8) & 0xFF) == 0 or ((w >> 16) & 0xFF) == 0 or ((w >> 24) & 0xFF) == 0) {
                            idx += 1;
                            break;
                        }
                    }
                    while (idx < wc) : (idx += 1) {
                        try iface_vars.put(inst[idx], {});
                    }
                },
                spv.Op.type_bool => {
                    const id = inst[1];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    bool_ty_id = id;
                },
                spv.Op.ext_inst_import,
                spv.Op.type_void,
                spv.Op.type_int,
                spv.Op.type_float,
                spv.Op.type_vector,
                spv.Op.type_array,
                spv.Op.type_runtime_array,
                spv.Op.type_struct,
                spv.Op.type_function,
                => {
                    const id = inst[1];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                },
                spv.Op.type_pointer => {
                    const id = inst[1];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    try ptr_sc.put(id, inst[2]);
                    try ptr_pointee.put(id, inst[3]);
                },
                spv.Op.constant_true,
                spv.Op.constant_false,
                spv.Op.constant,
                spv.Op.constant_composite,
                spv.Op.constant_null,
                => {
                    const id = inst[2];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    try id_type.put(id, inst[1]);
                },
                spv.Op.variable => {
                    const id = inst[2];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    try id_type.put(id, inst[1]);
                    try global_vars.put(id, inst[3]);
                },
                spv.Op.function => {
                    const id = inst[2];
                    try std.testing.expect(id > 0 and id < bound);
                    try global_defs.put(id, {});
                    in_func = true;
                },
                else => {},
            }
        } else {
            if (op == spv.Op.function_end) {
                if (cur_blk) |bi| blocks.items[bi].end_word = pos;
                cur_blk = null;
                in_func = false;
            } else if (op == spv.Op.label) {
                if (cur_blk) |bi| blocks.items[bi].end_word = pos;
                const bi = blocks.items.len;
                try blocks.append(a, .{ .label = inst[1], .start_word = pos + wc, .end_word = pos + wc });
                try std.testing.expect(!lbl_to_blk.contains(inst[1]));
                try lbl_to_blk.put(inst[1], bi);
                cur_blk = bi;
            } else if (cur_blk) |bi| {
                if (op == spv.Op.branch) {
                    blocks.items[bi].succs[0] = inst[1];
                    blocks.items[bi].succ_count = 1;
                } else if (op == spv.Op.branch_conditional) {
                    blocks.items[bi].succs[0] = inst[2];
                    blocks.items[bi].succs[1] = inst[3];
                    blocks.items[bi].succ_count = 2;
                }
            }
        }
        pos += wc;
    }

    const nblk = blocks.items.len;
    try std.testing.expect(nblk > 0);
    for (blocks.items) |blk| {
        for (0..blk.succ_count) |si| {
            try std.testing.expect(lbl_to_blk.contains(blk.succs[si]));
        }
    }

    const words_per_set = (nblk + 63) / 64;
    const dom = try a.alloc(u64, nblk * words_per_set);
    defer a.free(dom);
    const reach = try a.alloc(bool, nblk);
    defer a.free(reach);
    @memset(reach, false);

    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(a);
    reach[0] = true;
    try queue.append(a, 0);
    var qh: usize = 0;
    while (qh < queue.items.len) : (qh += 1) {
        const bi = queue.items[qh];
        for (0..blocks.items[bi].succ_count) |si| {
            const nxt = lbl_to_blk.get(blocks.items[bi].succs[si]).?;
            if (!reach[nxt]) {
                reach[nxt] = true;
                try queue.append(a, nxt);
            }
        }
    }

    for (0..nblk) |bi| {
        const row = dom[bi * words_per_set ..][0..words_per_set];
        if (bi == 0) {
            @memset(row, 0);
            row[0] = 1;
        } else {
            @memset(row, ~@as(u64, 0));
        }
    }

    const tmp_set = try a.alloc(u64, words_per_set);
    defer a.free(tmp_set);
    var changed = true;
    while (changed) {
        changed = false;
        for (1..nblk) |bi| {
            if (!reach[bi]) continue;
            @memset(tmp_set, ~@as(u64, 0));
            var has_pred = false;
            for (0..nblk) |pi| {
                if (!reach[pi]) continue;
                var is_pred = false;
                for (0..blocks.items[pi].succ_count) |si| {
                    if (lbl_to_blk.get(blocks.items[pi].succs[si]).? == bi) is_pred = true;
                }
                if (is_pred) {
                    has_pred = true;
                    const prow = dom[pi * words_per_set ..][0..words_per_set];
                    for (0..words_per_set) |wi| tmp_set[wi] &= prow[wi];
                }
            }
            if (!has_pred) continue;
            tmp_set[bi / 64] |= (@as(u64, 1) << @intCast(bi % 64));
            const row = dom[bi * words_per_set ..][0..words_per_set];
            for (0..words_per_set) |wi| {
                if (row[wi] != tmp_set[wi]) {
                    row[wi] = tmp_set[wi];
                    changed = true;
                }
            }
        }
    }

    const DefSite = struct { blk: usize, ord: usize };
    var def_site = std.AutoHashMap(u32, DefSite).init(a);
    defer def_site.deinit();

    for (blocks.items, 0..) |blk, bi| {
        var wp = blk.start_word;
        var ord: usize = 0;
        while (wp < blk.end_word) : (ord += 1) {
            const hdr = words[wp];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[wp .. wp + wc];
            const has_res = switch (op) {
                spv.Op.store,
                spv.Op.control_barrier,
                spv.Op.memory_barrier,
                spv.Op.loop_merge,
                spv.Op.selection_merge,
                spv.Op.branch,
                spv.Op.branch_conditional,
                spv.Op.ret,
                spv.Op.unreachable_op,
                => false,
                else => true,
            };
            if (has_res) {
                const ty_id = inst[1];
                const res_id = inst[2];
                try std.testing.expect(global_defs.contains(ty_id));
                try std.testing.expect(res_id > 0 and res_id < bound);
                try std.testing.expect(!global_defs.contains(res_id));
                try std.testing.expect(!def_site.contains(res_id));
                try def_site.put(res_id, .{ .blk = bi, .ord = ord });
                try id_type.put(res_id, ty_id);
            }
            wp += wc;
        }
    }

    for (blocks.items, 0..) |blk, bi| {
        if (!reach[bi]) continue;
        const dom_row = dom[bi * words_per_set ..][0..words_per_set];
        var wp = blk.start_word;
        var ord: usize = 0;
        while (wp < blk.end_word) : (ord += 1) {
            const hdr = words[wp];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[wp .. wp + wc];

            var ops_buf: [16]u32 = undefined;
            var ops_len: usize = 0;
            switch (op) {
                spv.Op.variable, spv.Op.ret, spv.Op.unreachable_op, spv.Op.branch => {},
                spv.Op.selection_merge => try std.testing.expect(lbl_to_blk.contains(inst[1])),
                spv.Op.loop_merge => {
                    try std.testing.expect(lbl_to_blk.contains(inst[1]));
                    try std.testing.expect(lbl_to_blk.contains(inst[2]));
                },
                spv.Op.branch_conditional => {
                    ops_buf[0] = inst[1];
                    ops_len = 1;
                    try std.testing.expectEqual(id_type.get(inst[1]).?, bool_ty_id);
                },
                spv.Op.load => {
                    ops_buf[0] = inst[3];
                    ops_len = 1;
                    const pty = id_type.get(inst[3]).?;
                    try std.testing.expectEqual(ptr_pointee.get(pty).?, inst[1]);
                    if (ptr_sc.get(pty).? == spv.StorageClass.physical_storage_buffer) {
                        try std.testing.expect(wc >= 6);
                        try std.testing.expect((inst[4] & spv.MemoryOperands.aligned) != 0);
                        try std.testing.expect(inst[5] >= 2);
                    }
                },
                spv.Op.store => {
                    ops_buf[0] = inst[1];
                    ops_buf[1] = inst[2];
                    ops_len = 2;
                    const pty = id_type.get(inst[1]).?;
                    try std.testing.expectEqual(ptr_pointee.get(pty).?, id_type.get(inst[2]).?);
                    if (ptr_sc.get(pty).? == spv.StorageClass.physical_storage_buffer) {
                        try std.testing.expect(wc >= 5);
                        try std.testing.expect((inst[3] & spv.MemoryOperands.aligned) != 0);
                        try std.testing.expect(inst[4] >= 2);
                    }
                },
                spv.Op.control_barrier => {
                    ops_buf[0] = inst[1];
                    ops_buf[1] = inst[2];
                    ops_buf[2] = inst[3];
                    ops_len = 3;
                },
                spv.Op.ext_inst => {
                    try std.testing.expect(global_defs.contains(inst[3]));
                    for (inst[5..]) |arg| {
                        ops_buf[ops_len] = arg;
                        ops_len += 1;
                    }
                },
                spv.Op.composite_extract => {
                    ops_buf[0] = inst[3];
                    ops_len = 1;
                },
                spv.Op.bit_field_u_extract => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_buf[2] = inst[5];
                    ops_len = 3;
                },
                spv.Op.group_non_uniform_shuffle_xor => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_buf[2] = inst[5];
                    ops_len = 3;
                    try std.testing.expectEqual(id_type.get(inst[4]).?, inst[1]);
                },
                spv.Op.select => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_buf[2] = inst[5];
                    ops_len = 3;
                    try std.testing.expectEqual(id_type.get(inst[3]).?, bool_ty_id);
                    try std.testing.expectEqual(id_type.get(inst[4]).?, inst[1]);
                    try std.testing.expectEqual(id_type.get(inst[5]).?, inst[1]);
                },
                spv.Op.i_add,
                spv.Op.i_sub,
                spv.Op.i_mul,
                spv.Op.u_div,
                spv.Op.u_mod,
                spv.Op.f_add,
                spv.Op.f_sub,
                spv.Op.f_mul,
                spv.Op.f_div,
                spv.Op.shift_left_logical,
                spv.Op.shift_right_logical,
                spv.Op.bitwise_and,
                spv.Op.bitwise_or,
                spv.Op.bitwise_xor,
                => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_len = 2;
                    try std.testing.expectEqual(id_type.get(inst[3]).?, inst[1]);
                    try std.testing.expectEqual(id_type.get(inst[4]).?, inst[1]);
                },
                spv.Op.i_equal,
                spv.Op.i_not_equal,
                spv.Op.u_less_than,
                spv.Op.u_less_than_equal,
                spv.Op.u_greater_than,
                spv.Op.u_greater_than_equal,
                spv.Op.f_ord_equal,
                spv.Op.f_ord_not_equal,
                spv.Op.f_ord_less_than,
                spv.Op.f_ord_less_than_equal,
                spv.Op.f_ord_greater_than,
                spv.Op.f_ord_greater_than_equal,
                spv.Op.logical_and,
                spv.Op.logical_or,
                => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_len = 2;
                    try std.testing.expectEqual(id_type.get(inst[3]).?, id_type.get(inst[4]).?);
                },
                else => {
                    for (inst[3..]) |arg| {
                        ops_buf[ops_len] = arg;
                        ops_len += 1;
                    }
                },
            }

            for (ops_buf[0..ops_len]) |op_id| {
                if (global_vars.get(op_id)) |_| {
                    try std.testing.expect(iface_vars.contains(op_id));
                }
                if (global_defs.contains(op_id)) continue;
                const ds = def_site.get(op_id) orelse return error.UndefinedOperand;
                if (ds.blk == bi) {
                    try std.testing.expect(ds.ord < ord);
                } else {
                    const is_dom = ((dom_row[ds.blk / 64] >> @intCast(ds.blk % 64)) & 1) != 0;
                    try std.testing.expect(is_dom);
                }
            }
            wp += wc;
        }
    }
}

test "kernels_moe all spirv modules validate" {
    const a = std.testing.allocator;

    inline for (.{ 32, 64, 128 }) |gs| {
        inline for (.{ false, true }) |is_bf16| {
            const w = try buildMoeGemvQ4(a, gs, is_bf16);
            defer a.free(w);
            try verifyKernelModule(w);
        }
    }

    const builders = .{
        buildMoeRouterTopK,
        buildMoeGemvQk4,
        buildMoeGemvBf16,
        buildMoeActMul,
        buildMoeWeightedCombine,
        buildMamba2ConvSilu,
        buildMamba2ScanNorm,
        buildShortConvStep,
        buildMlaDecodeAttn,
        buildMlaQRope,
        buildMlaKvPrep,
        buildMlaKvScatter,
    };
    inline for (builders) |func| {
        const w = try func(a);
        defer a.free(w);
        try verifyKernelModule(w);
    }
}
