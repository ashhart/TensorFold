const std = @import("std");
const spv = @import("spv.zig");

const Builder = spv.Builder;

pub const WeightDType = enum(u32) {
    f32 = 0,
    f16 = 1,
    bf16 = 2,
};

pub const EmbedMode = enum {
    bf16,
    f16,
    f32,
    q4_g64_bf16,
    q4_g64_f16,
    q8_g64_bf16,
    q8_g64_f16,
};

pub const RMS_FLAG_PLUS_ONE: u32 = 1 << 0;
pub const RMS_FLAG_OUT_F16: u32 = 2;

pub const ROPE_FLAG_INTERLEAVED: u32 = 1 << 0;
pub const ROPE_FLAG_NORM_PLUS_ONE: u32 = 1 << 1;
pub const ROPE_FLAG_Q_STRIDED_GATE: u32 = 1 << 2;
pub const ROPE_FLAG_V_NORM: u32 = 1 << 3;
pub const ROPE_FLAG_NO_ROPE: u32 = 1 << 4;

pub const ATTN_FLAG_Q_STRIDED_GATE: u32 = 1 << 0;

pub const GDN_FLAG_SKIP_L2_NORM: u32 = 1 << 0;
pub const GDN_FLAG_NORM_PLUS_ONE: u32 = 1 << 1;

pub const vec_wg_size: u32 = 256;
pub const conv_elems_per_wg: u32 = 1024;

pub const RopeParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    pos: u32,
    seq_len: u32,
    max_seq: u32,
    flags: u32,
    rope_theta: f32,
    eps: f32,
    norm_dtype: u32,
    rope_mscale: f32,
};

pub const AttnParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_len: u32,
    max_seq: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
};

pub const GdnRecurrenceParams = extern struct {
    nk: u32,
    nv: u32,
    dk: u32,
    dv: u32,
    seq_len: u32,
    qkv_stride: u32,
    a_stride: u32,
    b_stride: u32,
    dt_bias_dtype: u32,
    flags: u32,
};

pub const GdnNormGateParams = extern struct {
    nv: u32,
    dv: u32,
    seq_len: u32,
    z_stride: u32,
    w_dtype: u32,
    flags: u32,
    eps: f32,
    _pad: u32 = 0,
};

comptime {
    if (@sizeOf(RopeParams) != 48 or @offsetOf(RopeParams, "rope_mscale") != 44) @compileError("RopeParams layout mismatch");
    if (@sizeOf(AttnParams) != 32 or @offsetOf(AttnParams, "softcap") != 28) @compileError("AttnParams layout mismatch");
    if (@sizeOf(GdnRecurrenceParams) != 40 or @offsetOf(GdnRecurrenceParams, "flags") != 36) @compileError("GdnRecurrenceParams layout mismatch");
    if (@sizeOf(GdnNormGateParams) != 32 or @offsetOf(GdnNormGateParams, "eps") != 24) @compileError("GdnNormGateParams layout mismatch");
}

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn emitLoadWeight(b: *Builder, base_addr: u32, idx_u32: u32, dtype: WeightDType) u32 {
    return switch (dtype) {
        .f32 => b.loadF32(b.addrF32(base_addr, idx_u32)),
        .f16 => b.loadF16AsF32(b.addrF16(base_addr, idx_u32)),
        .bf16 => b.loadBf16AsF32(b.addrU16(base_addr, idx_u32)),
    };
}

fn emitLoadWeightV4(b: *Builder, base_addr: u32, idx_u32: u32, dtype: WeightDType) [4]u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    return switch (dtype) {
        .f32 => blk: {
            const v = b.loadV4F32A(b.addrF32(base_addr, idx_u32), 4);
            break :blk .{
                b.compositeExtract(tf32, v, 0),
                b.compositeExtract(tf32, v, 1),
                b.compositeExtract(tf32, v, 2),
                b.compositeExtract(tf32, v, 3),
            };
        },
        .f16 => blk: {
            const raw = b.loadPsb(b.typeV2U32(), b.addrF16(base_addr, idx_u32), 4);
            const p0 = b.unpackF16Pair(b.compositeExtract(tu32, raw, 0));
            const p1 = b.unpackF16Pair(b.compositeExtract(tu32, raw, 1));
            break :blk .{
                b.compositeExtract(tf32, p0, 0),
                b.compositeExtract(tf32, p0, 1),
                b.compositeExtract(tf32, p1, 0),
                b.compositeExtract(tf32, p1, 1),
            };
        },
        .bf16 => blk: {
            const raw = b.loadPsb(b.typeV2U32(), b.addrU16(base_addr, idx_u32), 4);
            const w0 = b.compositeExtract(tu32, raw, 0);
            const w1 = b.compositeExtract(tu32, raw, 1);
            break :blk .{
                b.bf16FromU32Lo(w0),
                b.bf16FromU32Hi(w0),
                b.bf16FromU32Lo(w1),
                b.bf16FromU32Hi(w1),
            };
        },
    };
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

// Subgroup-size-agnostic workgroup sum reduction via subgroupFAdd + LDS
fn emitWgSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_sq: u32) u32 {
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

// 32-lane workgroup sum with zero LDS traffic on wave32/wave64 and exact fallback on wave16
fn emitWgSum32(b: *Builder, val_f32: u32, shared_red: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const res_v = b.declVarInit(tf32, sg_sum);
    const sg_size = b.subgroupSize();

    const if_small = b.ifBegin(b.uLt(sg_size, b.constU32(32)));
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(32), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_red, k)));
    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeVar(res_v, b.loadVar(acc_v, tf32));
    b.workgroupBarrier();
    b.ifEnd(if_small);

    return b.loadVar(res_v, tf32);
}

// 64-lane workgroup sum with zero LDS traffic or barriers on wave64 and exact fallback on wave32/wave16
fn emitWgSum64(b: *Builder, val_f32: u32, shared_red: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const res_v = b.declVarInit(tf32, sg_sum);
    const sg_size = b.subgroupSize();

    const if_small = b.ifBegin(b.uLt(sg_size, b.constU32(64)));
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(64), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_red, k)));
    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeVar(res_v, b.loadVar(acc_v, tf32));
    b.ifEnd(if_small);

    return b.loadVar(res_v, tf32);
}

fn emitSilu(b: *Builder, x: u32) u32 {
    return b.fdiv(x, b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

const LOG2E_F32: f32 = 1.4426950408889634;

fn emitExp2Fast(b: *Builder, x: u32) u32 {
    return b.exp2(b.fmul(x, b.constF32(LOG2E_F32)));
}

fn emitSigmoidFast(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), emitExp2Fast(b, b.fneg(x))));
}

// 32-lane reduction via shuffle-xor works identically on wave32 and fallback wave64 GPUs
fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

// Slots: 0=x_f32, 1=w, 2=out_f32_or_f16, 3=pack(dim, rows), 4=pack_f32_u32(eps, flags). Grid: (rows, 1, 1).
pub fn buildRmsNorm(a: std.mem.Allocator, weight_dtype: WeightDType) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);
    const flags = b.loadSlotU32Hi(4);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_OUT_F16)), b.constU32(0));
    const row_elems = b.mulU64(b.u32ToU64(row), b.u32ToU64(dim));
    const row_bytes = b.shlU64(row_elems, 2);
    const row_bytes_out = b.select(tu64, out_f16, b.shlU64(row_elems, 1), row_bytes);
    const x_row = b.addU64(x_addr, row_bytes);
    const out_row = b.addU64(out_addr, row_bytes_out);

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(idx1, dim));
    const xv1 = b.loadF32(b.addrF32(x_row, idx1));
    b.storeVar(sq_v, b.fma(xv1, xv1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));
    const plus_one = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_PLUS_ONE)), b.constU32(0));

    b.storeVar(i_v, lid);
    const lp2 = b.loopBegin();
    const idx2 = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(idx2, dim));
    const xv2 = b.loadF32(b.addrF32(x_row, idx2));
    const wv = emitLoadWeight(&b, w_addr, idx2, weight_dtype);
    const w_eff = b.select(tf32, plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    const y = b.fmul(b.fmul(xv2, inv), w_eff);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF16(b.addrF16(out_row, idx2), b.fConvert(tf16, y));
    b.elseBegin(&if_f16);
    b.storeF32(b.addrF32(out_row, idx2), y);
    b.ifEnd(if_f16);
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

// Single-wave64 vectorized RMSNorm (0 LDS barriers on wave64, 128-bit v4f32 fast path + scalar tail, identical 5-slot ABI to buildRmsNorm). Grid: (rows, 1, 1), local: (64, 1, 1).
pub fn buildRmsNormWave(a: std.mem.Allocator, weight_dtype: WeightDType) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv2f32 = b.typeV2F32();
    const tv4f32 = b.typeV4F32();
    const shared_sq = b.declareWorkgroupArray(tf32, 16);

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);
    const flags = b.loadSlotU32Hi(4);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_OUT_F16)), b.constU32(0));
    const is_vec4 = b.iEqual(b.and32(dim, b.constU32(3)), b.constU32(0));
    const row_elems = b.mulU64(b.u32ToU64(row), b.u32ToU64(dim));
    const row_bytes = b.shlU64(row_elems, 2);
    const row_bytes_out = b.select(tu64, out_f16, b.shlU64(row_elems, 1), row_bytes);
    const x_row = b.addU64(x_addr, row_bytes);
    const out_row = b.addU64(out_addr, row_bytes_out);

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const sq_v4 = b.declVarInit(tv4f32, b.constNull(tv4f32));
    const i_v = b.declVar(tu32);
    const lid4 = b.shl32(lid, b.constU32(2));

    var if_p1_v4 = b.ifBegin(is_vec4);
    b.storeVar(i_v, lid4);
    const lp1_v4 = b.loopBegin();
    const idx1_v4 = b.loadVar(i_v, tu32);
    b.loopCond(lp1_v4, b.uLt(idx1_v4, dim));
    const xv1_v4 = b.loadV4F32A(b.addrF32(x_row, idx1_v4), 4);
    b.storeVar(sq_v4, b.fmaT(tv4f32, xv1_v4, xv1_v4, b.loadVar(sq_v4, tv4f32)));
    b.loopContinue(lp1_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1_v4);
    const sv = b.loadVar(sq_v4, tv4f32);
    const s01 = b.fadd(b.compositeExtract(tf32, sv, 0), b.compositeExtract(tf32, sv, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, sv, 2), b.compositeExtract(tf32, sv, 3));
    b.storeVar(sq_v, b.fadd(s01, s23));
    b.elseBegin(&if_p1_v4);
    b.storeVar(i_v, lid);
    const lp1_s = b.loopBegin();
    const idx1_s = b.loadVar(i_v, tu32);
    b.loopCond(lp1_s, b.uLt(idx1_s, dim));
    const xv1_s = b.loadF32(b.addrF32(x_row, idx1_s));
    b.storeVar(sq_v, b.fma(xv1_s, xv1_s, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1_s);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(64)));
    b.loopEnd(lp1_s);
    b.ifEnd(if_p1_v4);

    const total_sq = emitWgSum64(&b, b.loadVar(sq_v, tf32), shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));
    const plus_one = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_PLUS_ONE)), b.constU32(0));

    var if_p2_v4 = b.ifBegin(is_vec4);
    b.storeVar(i_v, lid4);
    const lp2_v4 = b.loopBegin();
    const idx2_v4 = b.loadVar(i_v, tu32);
    b.loopCond(lp2_v4, b.uLt(idx2_v4, dim));
    const xv2_v4 = b.loadV4F32A(b.addrF32(x_row, idx2_v4), 4);
    const wv_v4 = emitLoadWeightV4(&b, w_addr, idx2_v4, weight_dtype);
    var ys: [4]u32 = undefined;
    inline for (0..4) |ci| {
        const w_eff = b.select(tf32, plus_one, b.fadd(wv_v4[ci], b.constF32(1.0)), wv_v4[ci]);
        ys[ci] = b.fmul(b.fmul(b.compositeExtract(tf32, xv2_v4, @intCast(ci)), inv), w_eff);
    }
    var if_f16_v4 = b.ifBegin(out_f16);
    const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ ys[0], ys[1] }));
    const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ ys[2], ys[3] }));
    b.storePsb(tv2u32, b.addrF16(out_row, idx2_v4), b.compositeConstruct(tv2u32, &.{ p01, p23 }), 4);
    b.elseBegin(&if_f16_v4);
    b.storeV4F32A(b.addrF32(out_row, idx2_v4), b.compositeConstruct(tv4f32, &ys), 4);
    b.ifEnd(if_f16_v4);
    b.loopContinue(lp2_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2_v4);
    b.elseBegin(&if_p2_v4);
    b.storeVar(i_v, lid);
    const lp2_s = b.loopBegin();
    const idx2_s = b.loadVar(i_v, tu32);
    b.loopCond(lp2_s, b.uLt(idx2_s, dim));
    const xv2_s = b.loadF32(b.addrF32(x_row, idx2_s));
    const wv_s = emitLoadWeight(&b, w_addr, idx2_s, weight_dtype);
    const w_eff_s = b.select(tf32, plus_one, b.fadd(wv_s, b.constF32(1.0)), wv_s);
    const y_s = b.fmul(b.fmul(xv2_s, inv), w_eff_s);
    var if_f16_s = b.ifBegin(out_f16);
    b.storeF16(b.addrF16(out_row, idx2_s), b.fConvert(tf16, y_s));
    b.elseBegin(&if_f16_s);
    b.storeF32(b.addrF32(out_row, idx2_s), y_s);
    b.ifEnd(if_f16_s);
    b.loopContinue(lp2_s);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(64)));
    b.loopEnd(lp2_s);
    b.ifEnd(if_p2_v4);

    return try b.finish();
}

// Slots: 0=a_f32, 1=b_f32, 2=w, 3=out_norm_f32, 4=out_sum_f32, 5=pack(dim, rows), 6=pack_f32_u32(eps, flags). Grid: (rows, 1, 1).
pub fn buildAddRmsNorm(a: std.mem.Allocator, weight_dtype: WeightDType) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const a_addr = b.loadSlot(0);
    const b_addr = b.loadSlot(1);
    const w_addr = b.loadSlot(2);
    const out_norm_addr = b.loadSlot(3);
    const out_sum_addr = b.loadSlot(4);
    const dim = b.loadSlotU32Lo(5);
    const rows = b.loadSlotU32Hi(5);
    const eps = b.loadSlotF32Lo(6);
    const flags = b.loadSlotU32Hi(6);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const row_bytes = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(dim)), 2);
    const a_row = b.addU64(a_addr, row_bytes);
    const b_row = b.addU64(b_addr, row_bytes);
    const norm_row = b.addU64(out_norm_addr, row_bytes);
    const sum_row = b.addU64(out_sum_addr, row_bytes);
    const has_out_sum = b.iNotEqual(out_sum_addr, b.constU64(0));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(idx1, dim));
    const s1 = b.fadd(b.loadF32(b.addrF32(a_row, idx1)), b.loadF32(b.addrF32(b_row, idx1)));
    const if_ws = b.ifBegin(has_out_sum);
    b.storeF32(b.addrF32(sum_row, idx1), s1);
    b.ifEnd(if_ws);
    b.storeVar(sq_v, b.fma(s1, s1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));
    const plus_one = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_PLUS_ONE)), b.constU32(0));

    const s_cur_v = b.declVar(tf32);
    b.storeVar(i_v, lid);
    const lp2 = b.loopBegin();
    const idx2 = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(idx2, dim));
    var if_rs = b.ifBegin(has_out_sum);
    b.storeVar(s_cur_v, b.loadF32(b.addrF32(sum_row, idx2)));
    b.elseBegin(&if_rs);
    b.storeVar(s_cur_v, b.fadd(b.loadF32(b.addrF32(a_row, idx2)), b.loadF32(b.addrF32(b_row, idx2))));
    b.ifEnd(if_rs);
    const wv = emitLoadWeight(&b, w_addr, idx2, weight_dtype);
    const w_eff = b.select(tf32, plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    b.storeF32(b.addrF32(norm_row, idx2), b.fmul(b.fmul(b.loadVar(s_cur_v, tf32), inv), w_eff));
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

// Slots: 0=tok_ids_u32, 1=table_w, 2=scales, 3=biases, 4=out_f32, 5=pack(hidden_size, seq_len), 6=pack_f32_u32(scale_mult, 0). Grid: (ceil(H/256), seq_len, 1).
pub fn buildEmbedLookup(a: std.mem.Allocator, mode: EmbedMode) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const tok_ids = b.loadSlot(0);
    const table_w = b.loadSlot(1);
    const scales = b.loadSlot(2);
    const biases = b.loadSlot(3);
    const out_f32 = b.loadSlot(4);
    const hidden = b.loadSlotU32Lo(5);
    const seq_len = b.loadSlotU32Hi(5);
    const raw_scale = b.loadSlotF32Lo(6);
    const scale_mult = b.select(tf32, b.fEq(raw_scale, b.constF32(0.0)), b.constF32(1.0), raw_scale);

    const col = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, hidden), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const tok = b.loadU32(b.addrU32(tok_ids, row));
    const tok64 = b.u32ToU64(tok);
    const h64 = b.u32ToU64(hidden);
    const col64 = b.u32ToU64(col);

    const val: u32 = switch (mode) {
        .bf16 => blk: {
            const idx64 = b.addU64(b.mulU64(tok64, h64), col64);
            break :blk b.loadBf16AsF32(b.addU64(table_w, b.shlU64(idx64, 1)));
        },
        .f16 => blk: {
            const idx64 = b.addU64(b.mulU64(tok64, h64), col64);
            break :blk b.loadF16AsF32(b.addU64(table_w, b.shlU64(idx64, 1)));
        },
        .f32 => blk: {
            const idx64 = b.addU64(b.mulU64(tok64, h64), col64);
            break :blk b.loadF32(b.addU64(table_w, b.shlU64(idx64, 2)));
        },
        .q4_g64_bf16, .q4_g64_f16 => blk: {
            const wpr64 = b.shrU(tu64, h64, b.constU64(3));
            const w_idx64 = b.addU64(b.mulU64(tok64, wpr64), b.u32ToU64(b.shr32(col, b.constU32(3))));
            const packed_w = b.loadU32(b.addU64(table_w, b.shlU64(w_idx64, 2)));
            const shift = b.shl32(b.and32(col, b.constU32(7)), b.constU32(2));
            const q = b.and32(b.shr32(packed_w, shift), b.constU32(0xF));
            const groups64 = b.shrU(tu64, h64, b.constU64(6));
            const sb_idx64 = b.addU64(b.mulU64(tok64, groups64), b.u32ToU64(b.shr32(col, b.constU32(6))));
            const sb_off = b.shlU64(sb_idx64, 1);
            const sc = if (mode == .q4_g64_bf16) b.loadBf16AsF32(b.addU64(scales, sb_off)) else b.loadF16AsF32(b.addU64(scales, sb_off));
            const bi = if (mode == .q4_g64_bf16) b.loadBf16AsF32(b.addU64(biases, sb_off)) else b.loadF16AsF32(b.addU64(biases, sb_off));
            break :blk b.fma(b.uToF(tf32, q), sc, bi);
        },
        .q8_g64_bf16, .q8_g64_f16 => blk: {
            const wpr64 = b.shrU(tu64, h64, b.constU64(2));
            const w_idx64 = b.addU64(b.mulU64(tok64, wpr64), b.u32ToU64(b.shr32(col, b.constU32(2))));
            const packed_w = b.loadU32(b.addU64(table_w, b.shlU64(w_idx64, 2)));
            const shift = b.shl32(b.and32(col, b.constU32(3)), b.constU32(3));
            const q = b.and32(b.shr32(packed_w, shift), b.constU32(0xFF));
            const groups64 = b.shrU(tu64, h64, b.constU64(6));
            const sb_idx64 = b.addU64(b.mulU64(tok64, groups64), b.u32ToU64(b.shr32(col, b.constU32(6))));
            const sb_off = b.shlU64(sb_idx64, 1);
            const sc = if (mode == .q8_g64_bf16) b.loadBf16AsF32(b.addU64(scales, sb_off)) else b.loadF16AsF32(b.addU64(scales, sb_off));
            const bi = if (mode == .q8_g64_bf16) b.loadBf16AsF32(b.addU64(biases, sb_off)) else b.loadF16AsF32(b.addU64(biases, sb_off));
            break :blk b.fma(b.uToF(tf32, q), sc, bi);
        },
    };

    const out_idx64 = b.addU64(b.mulU64(b.u32ToU64(row), h64), col64);
    b.storeF32(b.addU64(out_f32, b.shlU64(out_idx64, 2)), b.fmul(val, scale_mult));
    return try b.finish();
}

fn emitHeadRmsNormAndRope(
    b: *Builder,
    shared_vec: u32,
    shared_sq: u32,
    lid: u32,
    src_base: u32,
    norm_w_addr: u32,
    inv_freq_addr: u32,
    head_dim: u32,
    rope_dims: u32,
    half_r: u32,
    token_pos: u32,
    rope_theta: u32,
    eps: u32,
    norm_dtype: u32,
    mscale: u32,
    is_interleaved: u32,
    norm_plus_one: u32,
    do_rope: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const lp_ld = b.loopBegin();
    const d0 = b.loadVar(d_v, tu32);
    b.loopCond(lp_ld, b.uLt(d0, head_dim));
    const v0 = b.loadF32(b.addrF32(src_base, d0));
    b.storeWorkgroup(shared_vec, d0, v0);
    b.storeVar(sq_v, b.fma(v0, v0, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_ld);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_ld);

    const if_norm = b.ifBegin(b.iNotEqual(norm_w_addr, b.constU64(0)));
    const total_sq = emitWgSum(b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, head_dim));
    const wv = emitLoadWeightDynamic(b, norm_w_addr, dn, norm_dtype);
    const w_eff = b.select(tf32, norm_plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    b.storeWorkgroup(shared_vec, dn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dn), inv), w_eff));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_n);
    b.ifEnd(if_norm);

    b.workgroupBarrier();

    const if_rope = b.ifBegin(do_rope);
    const has_inv_freq = b.iNotEqual(inv_freq_addr, b.constU64(0));
    const inv_rope_dims = b.fdiv(b.constF32(1.0), b.uToF(tf32, rope_dims));
    const freq_v = b.declVar(tf32);

    b.storeVar(d_v, lid);
    const lp_r = b.loopBegin();
    const ri = b.loadVar(d_v, tu32);
    b.loopCond(lp_r, b.uLt(ri, half_r));
    var if_ifreq = b.ifBegin(has_inv_freq);
    b.storeVar(freq_v, b.loadF32(b.addrF32(inv_freq_addr, ri)));
    b.elseBegin(&if_ifreq);
    const neg_log_theta = b.fneg(b.log(rope_theta));
    const two_i = b.uToF(tf32, b.shl32(ri, b.constU32(1)));
    b.storeVar(freq_v, b.exp(b.fmul(b.fmul(neg_log_theta, two_i), inv_rope_dims)));
    b.ifEnd(if_ifreq);

    const angle = b.fmul(token_pos, b.loadVar(freq_v, tf32));
    const c = b.fmul(b.cos(angle), mscale);
    const s = b.fmul(b.sin(angle), mscale);
    const idx0 = b.select(tu32, is_interleaved, b.shl32(ri, b.constU32(1)), ri);
    const idx1 = b.select(tu32, is_interleaved, b.uadd(b.shl32(ri, b.constU32(1)), b.constU32(1)), b.uadd(ri, half_r));
    const a_val = b.loadWorkgroup(shared_vec, idx0);
    const b_val = b.loadWorkgroup(shared_vec, idx1);
    b.storeWorkgroup(shared_vec, idx0, b.fsub(b.fmul(a_val, c), b.fmul(b_val, s)));
    b.storeWorkgroup(shared_vec, idx1, b.fadd(b.fmul(b_val, c), b.fmul(a_val, s)));
    b.loopContinue(lp_r);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_r);
    b.workgroupBarrier();
    b.ifEnd(if_rope);
}

// Slots: 0=q_f32, 1=k_f32, 2=v_f32, 3=k_cache_f16, 4=v_cache_f16, 5=q_norm_w, 6=k_norm_w, 7=RopeParams*, 8=inv_freq_f32*. Grid: (n_heads + n_kv_heads, seq_len, 1).
pub fn buildRopeKvWrite(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_vec = b.declareWorkgroupArray(tf32, 512);
    const shared_sq = b.declareWorkgroupArray(tf32, 16);

    const q_addr = b.loadSlot(0);
    const k_addr = b.loadSlot(1);
    const v_addr = b.loadSlot(2);
    const k_cache = b.loadSlot(3);
    const v_cache = b.loadSlot(4);
    const q_norm_w = b.loadSlot(5);
    const k_norm_w = b.loadSlot(6);
    const params = b.loadSlot(7);
    const inv_freq_addr = b.loadSlot(8);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const rope_dims = loadParamU32(&b, params, 12);
    const pos = loadParamU32(&b, params, 16);
    const seq_len = loadParamU32(&b, params, 20);
    const max_seq = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);
    const rope_theta = loadParamF32(&b, params, 32);
    const eps = loadParamF32(&b, params, 36);
    const norm_dtype = loadParamU32(&b, params, 40);
    const raw_mscale = loadParamF32(&b, params, 44);

    const idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const total_heads = b.uadd(n_heads, n_kv_heads);
    const oob = b.ifBegin(b.logicalOr(b.uGe(row, seq_len), b.uGe(idx, total_heads)));
    b.ret();
    b.ifEnd(oob);

    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_INTERLEAVED)), b.constU32(0));
    const norm_plus_one = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_NORM_PLUS_ONE)), b.constU32(0));
    const q_strided_gate = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_Q_STRIDED_GATE)), b.constU32(0));
    const has_v_norm = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_V_NORM)), b.constU32(0));
    const no_rope = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_NO_ROPE)), b.constU32(0));
    const mscale = b.select(tf32, b.fEq(raw_mscale, b.constF32(0.0)), b.constF32(1.0), raw_mscale);
    const token_pos = b.uToF(tf32, b.uadd(pos, row));
    const half_r = b.shr32(rope_dims, b.constU32(1));
    const do_rope = b.logicalAnd(b.logicalNot(no_rope), b.uGt(half_r, b.constU32(0)));

    var if_q = b.ifBegin(b.uLt(idx, n_heads));
    const q_stride = b.select(tu32, q_strided_gate, b.shl32(head_dim, b.constU32(1)), head_dim);
    const q_head_idx = b.uadd(b.umul(row, n_heads), idx);
    const q_base = b.addU64(q_addr, b.shlU64(b.mulU64(b.u32ToU64(q_head_idx), b.u32ToU64(q_stride)), 2));

    emitHeadRmsNormAndRope(
        &b,
        shared_vec,
        shared_sq,
        lid,
        q_base,
        q_norm_w,
        inv_freq_addr,
        head_dim,
        rope_dims,
        half_r,
        token_pos,
        rope_theta,
        eps,
        norm_dtype,
        mscale,
        is_interleaved,
        norm_plus_one,
        do_rope,
    );

    const dq_v = b.declVarInit(tu32, lid);
    const lp_wq = b.loopBegin();
    const dq = b.loadVar(dq_v, tu32);
    b.loopCond(lp_wq, b.uLt(dq, head_dim));
    b.storeF32(b.addrF32(q_base, dq), b.loadWorkgroup(shared_vec, dq));
    b.loopContinue(lp_wq);
    b.storeVar(dq_v, b.uadd(b.loadVar(dq_v, tu32), b.constU32(64)));
    b.loopEnd(lp_wq);

    b.elseBegin(&if_q);

    const kh = b.usub(idx, n_heads);
    const kv_in_idx = b.mulU64(b.u32ToU64(b.uadd(b.umul(row, n_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_base = b.addU64(k_addr, b.shlU64(kv_in_idx, 2));
    const v_base = b.addU64(v_addr, b.shlU64(kv_in_idx, 2));

    emitHeadRmsNormAndRope(
        &b,
        shared_vec,
        shared_sq,
        lid,
        k_base,
        k_norm_w,
        inv_freq_addr,
        head_dim,
        rope_dims,
        half_r,
        token_pos,
        rope_theta,
        eps,
        norm_dtype,
        mscale,
        is_interleaved,
        norm_plus_one,
        do_rope,
    );

    const dst_pos = b.uadd(pos, row);
    const in_cache = b.logicalOr(b.iEqual(max_seq, b.constU32(0)), b.uLt(dst_pos, max_seq));
    const if_in_cache = b.ifBegin(in_cache);
    const cache_idx = b.mulU64(b.u32ToU64(b.uadd(b.umul(dst_pos, n_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_dst = b.addU64(k_cache, b.shlU64(cache_idx, 1));
    const v_dst = b.addU64(v_cache, b.shlU64(cache_idx, 1));

    const dk_v = b.declVarInit(tu32, lid);
    const lp_wk = b.loopBegin();
    const dkw = b.loadVar(dk_v, tu32);
    b.loopCond(lp_wk, b.uLt(dkw, head_dim));
    b.storeF32AsF16(b.addrF16(k_dst, dkw), b.loadWorkgroup(shared_vec, dkw));
    b.loopContinue(lp_wk);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_wk);

    var if_vn = b.ifBegin(has_v_norm);
    b.workgroupBarrier();
    const vsq_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(dk_v, lid);
    const lp_vl = b.loopBegin();
    const dvl = b.loadVar(dk_v, tu32);
    b.loopCond(lp_vl, b.uLt(dvl, head_dim));
    const vv = b.loadF32(b.addrF32(v_base, dvl));
    b.storeWorkgroup(shared_vec, dvl, vv);
    b.storeVar(vsq_v, b.fma(vv, vv, b.loadVar(vsq_v, tf32)));
    b.loopContinue(lp_vl);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vl);
    const total_vsq = emitWgSum(&b, b.loadVar(vsq_v, tf32), 64, lid, shared_sq);
    const vinv = b.inverseSqrt(b.fadd(b.fdiv(total_vsq, b.uToF(tf32, head_dim)), eps));
    b.storeVar(dk_v, lid);
    const lp_vs = b.loopBegin();
    const dvs = b.loadVar(dk_v, tu32);
    b.loopCond(lp_vs, b.uLt(dvs, head_dim));
    b.storeF32AsF16(b.addrF16(v_dst, dvs), b.fmul(b.loadWorkgroup(shared_vec, dvs), vinv));
    b.loopContinue(lp_vs);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vs);
    b.elseBegin(&if_vn);
    b.storeVar(dk_v, lid);
    const lp_vc = b.loopBegin();
    const dvc = b.loadVar(dk_v, tu32);
    b.loopCond(lp_vc, b.uLt(dvc, head_dim));
    b.storeF32AsF16(b.addrF16(v_dst, dvc), b.loadF32(b.addrF32(v_base, dvc)));
    b.loopContinue(lp_vc);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vc);
    b.ifEnd(if_vn);
    b.ifEnd(if_in_cache);

    b.ifEnd(if_q);
    return try b.finish();
}

fn emitLoadPackedF16Vec(b: *Builder, comptime elems_per_lane: u32, base_ptr: u32, lane: u32, out_vals: *[8]u32) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    if (elems_per_lane == 8) {
        const vec_addr = b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 4));
        const raw = b.loadV4U32A(vec_addr, 4);
        inline for (0..4) |pi| {
            const pair = b.unpackF16Pair(b.compositeExtract(tu32, raw, @intCast(pi)));
            out_vals[pi * 2] = b.compositeExtract(tf32, pair, 0);
            out_vals[pi * 2 + 1] = b.compositeExtract(tf32, pair, 1);
        }
    } else if (elems_per_lane == 4) {
        const vec_addr = b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 3));
        const raw = b.loadPsb(b.typeV2U32(), vec_addr, 4);
        inline for (0..2) |pi| {
            const pair = b.unpackF16Pair(b.compositeExtract(tu32, raw, @intCast(pi)));
            out_vals[pi * 2] = b.compositeExtract(tf32, pair, 0);
            out_vals[pi * 2 + 1] = b.compositeExtract(tf32, pair, 1);
        }
    } else if (elems_per_lane == 2) {
        const vec_addr = b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 2));
        const pair = b.unpackF16Pair(b.loadU32(vec_addr));
        out_vals[0] = b.compositeExtract(tf32, pair, 0);
        out_vals[1] = b.compositeExtract(tf32, pair, 1);
    }
}

fn emitLoadF32Vec(b: *Builder, comptime elems_per_lane: u32, base_ptr: u32, lane: u32, out_vals: *[8]u32) void {
    const tf32 = b.typeF32();
    if (elems_per_lane == 8) {
        const lane_off = b.shlU64(b.u32ToU64(lane), 5);
        const v0 = b.loadV4F32A(b.addU64(base_ptr, lane_off), 4);
        const v1 = b.loadV4F32A(b.addU64(base_ptr, b.addU64(lane_off, b.constU64(16))), 4);
        inline for (0..4) |i| {
            out_vals[i] = b.compositeExtract(tf32, v0, @intCast(i));
            out_vals[4 + i] = b.compositeExtract(tf32, v1, @intCast(i));
        }
    } else if (elems_per_lane == 4) {
        const v0 = b.loadV4F32A(b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 4)), 4);
        inline for (0..4) |i| {
            out_vals[i] = b.compositeExtract(tf32, v0, @intCast(i));
        }
    } else if (elems_per_lane == 2) {
        const v0 = b.loadPsb(b.typeV2F32(), b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 3)), 4);
        out_vals[0] = b.compositeExtract(tf32, v0, 0);
        out_vals[1] = b.compositeExtract(tf32, v0, 1);
    }
}

fn emitStoreF32Vec(b: *Builder, comptime elems_per_lane: u32, base_ptr: u32, lane: u32, vals: *const [8]u32) void {
    if (elems_per_lane == 8) {
        const tv4 = b.typeV4F32();
        const lane_off = b.shlU64(b.u32ToU64(lane), 5);
        const v0 = b.compositeConstruct(tv4, vals[0..4]);
        const v1 = b.compositeConstruct(tv4, vals[4..8]);
        b.storeV4F32A(b.addU64(base_ptr, lane_off), v0, 4);
        b.storeV4F32A(b.addU64(base_ptr, b.addU64(lane_off, b.constU64(16))), v1, 4);
    } else if (elems_per_lane == 4) {
        const tv4 = b.typeV4F32();
        const v0 = b.compositeConstruct(tv4, vals[0..4]);
        b.storeV4F32A(b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 4)), v0, 4);
    } else if (elems_per_lane == 2) {
        const tv2 = b.typeV2F32();
        const v0 = b.compositeConstruct(tv2, vals[0..2]);
        b.storePsb(tv2, b.addU64(base_ptr, b.shlU64(b.u32ToU64(lane), 3)), v0, 4);
    }
}

fn emitGqaFastPath(
    b: *Builder,
    comptime elems_per_lane: u32,
    q_base: u32,
    k_cache: u32,
    v_cache: u32,
    out_base: u32,
    gate_addr: u32,
    gate_base: u32,
    scale: u32,
    softcap: u32,
    has_softcap: u32,
    sw_start: u32,
    eff_kv_len: u32,
    kv_row_stride64: u32,
    kh_off64: u32,
    lane: u32,
    wy: u32,
    shared_acc: u32,
    shared_m: u32,
    shared_l: u32,
    q_vars: *const [8]u32,
    acc_vars: *const [8]u32,
    m_v: u32,
    l_v: u32,
    t_v: u32,
    score_v: u32,
    alpha_v: u32,
    prob_v: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();
    const log2e = b.constF32(LOG2E_F32);

    var q_raw: [8]u32 = undefined;
    emitLoadF32Vec(b, elems_per_lane, q_base, lane, &q_raw);
    inline for (0..elems_per_lane) |i| {
        b.storeVar(q_vars[i], b.fmul(q_raw[i], scale));
        b.storeVar(acc_vars[i], b.constF32(0.0));
    }

    b.storeVar(m_v, b.constF32(-3.4028234e38));
    b.storeVar(l_v, b.constF32(0.0));
    b.storeVar(t_v, b.uadd(sw_start, wy));

    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, eff_kv_len));

    const kv_elem64 = b.addU64(b.mulU64(b.u32ToU64(t), kv_row_stride64), kh_off64);
    const k_ptr = b.addU64(k_cache, b.shlU64(kv_elem64, 1));
    const v_ptr = b.addU64(v_cache, b.shlU64(kv_elem64, 1));

    var k_vals: [8]u32 = undefined;
    emitLoadPackedF16Vec(b, elems_per_lane, k_ptr, lane, &k_vals);

    var dot = b.fmul(b.loadVar(q_vars[0], tf32), k_vals[0]);
    inline for (1..elems_per_lane) |i| {
        dot = b.fma(b.loadVar(q_vars[i], tf32), k_vals[i], dot);
    }

    b.storeVar(score_v, emitWave32Sum(b, dot));
    const if_sc = b.ifBegin(has_softcap);
    const raw_sc = b.loadVar(score_v, tf32);
    const clamped = b.fClamp(b.fdiv(raw_sc, softcap), b.constF32(-15.0), b.constF32(15.0));
    b.storeVar(score_v, b.fmul(softcap, b.tanh(clamped)));
    b.ifEnd(if_sc);

    const s2 = b.fmul(b.loadVar(score_v, tf32), log2e);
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
    var v_vals: [8]u32 = undefined;
    emitLoadPackedF16Vec(b, elems_per_lane, v_ptr, lane, &v_vals);
    inline for (0..elems_per_lane) |i| {
        const cur_a = b.loadVar(acc_vars[i], tf32);
        b.storeVar(acc_vars[i], b.fma(cur_a, alpha, b.fmul(prob, v_vals[i])));
    }

    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp_t);

    // Write each wave's final (m, l, acc) to LDS once in bank-conflict-free lane-contiguous layout
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);

    const wy_base = b.umul(wy, b.constU32(elems_per_lane * 32));
    inline for (0..elems_per_lane) |i| {
        const slot = b.uadd(b.uadd(wy_base, b.constU32(@intCast(i * 32))), lane);
        b.storeWorkgroup(shared_acc, slot, b.loadVar(acc_vars[i], tf32));
    }
    b.workgroupBarrier();

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [8]u32 = undefined;
    var ls: [8]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..8) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }

    var ws: [8]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..8) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const raw_w = b.exp2(b.fsub(ms[s], gm));
        ws[s] = b.select(tf32, pos_l, raw_w, b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..8) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    var out_vals: [8]u32 = undefined;
    inline for (0..elems_per_lane) |i| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(i * 32)), lane)), ws[0]);
        inline for (1..8) |s| {
            const slot = b.uadd(b.constU32(@intCast((s * elems_per_lane + i) * 32)), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, slot), ws[s], o);
        }
        b.storeVar(acc_vars[i], o);
    }

    const if_g = b.ifBegin(b.iNotEqual(gate_addr, b.constU64(0)));
    var g_vals: [8]u32 = undefined;
    emitLoadF32Vec(b, elems_per_lane, gate_base, lane, &g_vals);
    inline for (0..elems_per_lane) |i| {
        b.storeVar(acc_vars[i], b.fmul(b.loadVar(acc_vars[i], tf32), emitSigmoidFast(b, g_vals[i])));
    }
    b.ifEnd(if_g);

    inline for (0..elems_per_lane) |i| {
        out_vals[i] = b.loadVar(acc_vars[i], tf32);
    }
    emitStoreF32Vec(b, elems_per_lane, out_base, lane, &out_vals);
    b.ifEnd(if_w0);
}

fn buildGqaAttnImpl(a: std.mem.Allocator, comptime is_prefill: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_acc = b.declareWorkgroupArray(tf32, 2048);
    const shared_m = b.declareWorkgroupArray(tf32, 8);
    const shared_l = b.declareWorkgroupArray(tf32, 8);

    const q_addr = b.loadSlot(0);
    const k_cache = b.loadSlot(1);
    const v_cache = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const gate_addr = b.loadSlot(4);
    const params = b.loadSlot(5);
    const flags = b.loadSlotU32Lo(7);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const kv_len_param = loadParamU32(&b, params, 12);
    const max_seq = loadParamU32(&b, params, 16);
    const sliding_window = loadParamU32(&b, params, 20);
    const scale = loadParamF32(&b, params, 24);
    const softcap = loadParamF32(&b, params, 28);

    const head = b.workgroupIdX();
    const lane = b.localIdX();
    const wy = b.localIdY();

    var q_idx: u32 = undefined;
    var eff_kv_len: u32 = undefined;
    if (is_prefill) {
        q_idx = b.workgroupIdY();
        const start_pos = b.loadSlotU32Lo(6);
        const seq_guard = b.loadSlotU32Hi(6);
        const seq_oob = b.logicalAnd(b.iNotEqual(seq_guard, b.constU32(0)), b.uGe(q_idx, seq_guard));
        const oob = b.ifBegin(b.logicalOr(b.uGe(head, n_heads), seq_oob));
        b.ret();
        b.ifEnd(oob);
        const raw_kv_len = b.uadd(b.uadd(start_pos, q_idx), b.constU32(1));
        eff_kv_len = b.select(tu32, b.iNotEqual(max_seq, b.constU32(0)), b.uMin(tu32, raw_kv_len, max_seq), raw_kv_len);
    } else {
        q_idx = b.constU32(0);
        const oob = b.ifBegin(b.uGe(head, n_heads));
        b.ret();
        b.ifEnd(oob);
        eff_kv_len = kv_len_param;
    }

    const gqa_ratio = b.uMax(tu32, b.udiv32(n_heads, n_kv_heads), b.constU32(1));
    const kv_head = b.udiv32(head, gqa_ratio);
    const q_strided_gate = b.iNotEqual(b.and32(flags, b.constU32(ATTN_FLAG_Q_STRIDED_GATE)), b.constU32(0));
    const q_head_stride = b.select(tu32, q_strided_gate, b.shl32(head_dim, b.constU32(1)), head_dim);
    const head_linear = b.uadd(b.umul(q_idx, n_heads), head);

    const q_base = b.addU64(q_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));
    const out_base = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(head_dim)), 2));
    const gate_base = b.addU64(gate_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));

    const use_sw = b.logicalAnd(b.uGt(sliding_window, b.constU32(0)), b.uGt(eff_kv_len, sliding_window));
    const sw_start = b.select(tu32, use_sw, b.usub(eff_kv_len, sliding_window), b.constU32(0));
    const kv_row_stride64 = b.u32ToU64(b.umul(n_kv_heads, head_dim));
    const kh_off64 = b.u32ToU64(b.umul(kv_head, head_dim));
    const has_softcap = b.fGt(softcap, b.constF32(0.0));

    // Shared VGPR-backed function vars reused across all head_dim paths
    var q_vars: [8]u32 = undefined;
    var acc_vars: [8]u32 = undefined;
    inline for (0..8) |i| {
        q_vars[i] = b.declVar(tf32);
        acc_vars[i] = b.declVar(tf32);
    }
    const m_v = b.declVar(tf32);
    const l_v = b.declVar(tf32);
    const t_v = b.declVar(tu32);
    const score_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);

    var if_256 = b.ifBegin(b.iEqual(head_dim, b.constU32(256)));
    emitGqaFastPath(&b, 8, q_base, k_cache, v_cache, out_base, gate_addr, gate_base, scale, softcap, has_softcap, sw_start, eff_kv_len, kv_row_stride64, kh_off64, lane, wy, shared_acc, shared_m, shared_l, &q_vars, &acc_vars, m_v, l_v, t_v, score_v, alpha_v, prob_v);
    b.elseBegin(&if_256);

    var if_128 = b.ifBegin(b.iEqual(head_dim, b.constU32(128)));
    emitGqaFastPath(&b, 4, q_base, k_cache, v_cache, out_base, gate_addr, gate_base, scale, softcap, has_softcap, sw_start, eff_kv_len, kv_row_stride64, kh_off64, lane, wy, shared_acc, shared_m, shared_l, &q_vars, &acc_vars, m_v, l_v, t_v, score_v, alpha_v, prob_v);
    b.elseBegin(&if_128);

    var if_64 = b.ifBegin(b.iEqual(head_dim, b.constU32(64)));
    emitGqaFastPath(&b, 2, q_base, k_cache, v_cache, out_base, gate_addr, gate_base, scale, softcap, has_softcap, sw_start, eff_kv_len, kv_row_stride64, kh_off64, lane, wy, shared_acc, shared_m, shared_l, &q_vars, &acc_vars, m_v, l_v, t_v, score_v, alpha_v, prob_v);
    b.elseBegin(&if_64);

    // Generic fallback for non-standard head_dim up to 512
    const active_waves = b.select(tu32, b.uLe(head_dim, b.constU32(256)), b.constU32(8), b.constU32(4));
    const log2e = b.constF32(LOG2E_F32);
    const d_v = b.declVar(tu32);
    const dot_v = b.declVar(tf32);
    b.storeVar(m_v, b.constF32(-3.4028234e38));
    b.storeVar(l_v, b.constF32(0.0));

    const if_act = b.ifBegin(b.uLt(wy, active_waves));
    const acc_row_base = b.umul(wy, head_dim);
    b.storeVar(d_v, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(shared_acc, b.uadd(acc_row_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    b.storeVar(t_v, b.uadd(sw_start, wy));
    const lp_tg = b.loopBegin();
    const tg = b.loadVar(t_v, tu32);
    b.loopCond(lp_tg, b.uLt(tg, eff_kv_len));

    const kv_elem64 = b.addU64(b.mulU64(b.u32ToU64(tg), kv_row_stride64), kh_off64);
    const k_ptr = b.addU64(k_cache, b.shlU64(kv_elem64, 1));
    const v_ptr = b.addU64(v_cache, b.shlU64(kv_elem64, 1));

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_dg = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_dg, b.uLt(dd, head_dim));
    const qd = b.fmul(b.loadF32(b.addrF32(q_base, dd)), scale);
    const kd = b.loadF16AsF32(b.addrF16(k_ptr, dd));
    b.storeVar(dot_v, b.fma(qd, kd, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_dg);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_dg);

    b.storeVar(score_v, emitWave32Sum(&b, b.loadVar(dot_v, tf32)));
    const if_scg = b.ifBegin(has_softcap);
    const raw_sc = b.loadVar(score_v, tf32);
    const clamped = b.fClamp(b.fdiv(raw_sc, softcap), b.constF32(-15.0), b.constF32(15.0));
    b.storeVar(score_v, b.fmul(softcap, b.tanh(clamped)));
    b.ifEnd(if_scg);

    const s2 = b.fmul(b.loadVar(score_v, tf32), log2e);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_fg = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, s2);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_fg);
    const new_m = b.fMax(cur_m, s2);
    const a_val = b.exp2(b.fsub(cur_m, new_m));
    const p_val = b.exp2(b.fsub(s2, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_fg);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    b.storeVar(d_v, lane);
    const lp_vg = b.loopBegin();
    const dv_i = b.loadVar(d_v, tu32);
    b.loopCond(lp_vg, b.uLt(dv_i, head_dim));
    const acc_idx = b.uadd(acc_row_base, dv_i);
    const vv = b.loadF16AsF32(b.addrF16(v_ptr, dv_i));
    const prev_acc = b.loadWorkgroup(shared_acc, acc_idx);
    b.storeWorkgroup(shared_acc, acc_idx, b.fma(prev_acc, alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_vg);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_vg);

    b.loopContinue(lp_tg);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), active_waves));
    b.loopEnd(lp_tg);
    b.ifEnd(if_act);

    const if_gl0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_gl0);
    b.workgroupBarrier();

    const if_gw0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [8]u32 = undefined;
    var ls: [8]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..8) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }
    var ws: [8]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..8) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp2(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..8) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    const out_v = b.declVar(tf32);
    const has_gate = b.iNotEqual(gate_addr, b.constU64(0));
    b.storeVar(d_v, lane);
    const lp_og = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_og, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..8) |s| {
        const in_aw = b.uLt(b.constU32(@intCast(s)), active_waves);
        const s_off = b.select(tu32, in_aw, b.uadd(b.umul(b.constU32(@intCast(s)), head_dim), dout), b.constU32(0));
        o = b.fma(b.loadWorkgroup(shared_acc, s_off), ws[s], o);
    }
    b.storeVar(out_v, o);
    const if_gg = b.ifBegin(has_gate);
    const gv = b.loadF32(b.addrF32(gate_base, dout));
    b.storeVar(out_v, b.fmul(b.loadVar(out_v, tf32), emitSigmoidFast(&b, gv)));
    b.ifEnd(if_gg);
    b.storeF32(b.addrF32(out_base, dout), b.loadVar(out_v, tf32));
    b.loopContinue(lp_og);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_og);
    b.ifEnd(if_gw0);

    b.ifEnd(if_64);
    b.ifEnd(if_128);
    b.ifEnd(if_256);

    return try b.finish();
}

// Slots: 0=q_f32, 1=k_cache_f16, 2=v_cache_f16, 3=out_f32, 4=gate_f32, 5=AttnParams*, 7=flags. Grid: (n_heads, 1, 1).
pub fn buildGqaDecodeAttn(a: std.mem.Allocator) ![]u32 {
    return buildGqaAttnImpl(a, false);
}

// Slots: 0=q_f32, 1=k_cache_f16, 2=v_cache_f16, 3=out_f32, 4=gate_f32, 5=AttnParams*, 6=pack(start_pos, seq_len_opt), 7=flags. Grid: (n_heads, seq_len, 1).
pub fn buildGqaPrefillAttn(a: std.mem.Allocator) ![]u32 {
    return buildGqaAttnImpl(a, true);
}

fn buildGatedActImpl(a: std.mem.Allocator, comptime is_geglu: bool) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const gate_addr = b.loadSlot(0);
    const up_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const n_elems = b.loadSlotU32Lo(3);
    const inter_opt = b.loadSlotU32Hi(3);

    const idx = b.globalIdX();
    const oob = b.ifBegin(b.uGe(idx, n_elems));
    b.ret();
    b.ifEnd(oob);

    const src_idx_v = b.declVarInit(tu32, idx);
    const if_strided = b.ifBegin(b.iNotEqual(inter_opt, b.constU32(0)));
    const row = b.udiv32(idx, inter_opt);
    const col = b.umod32(idx, inter_opt);
    b.storeVar(src_idx_v, b.uadd(b.umul(row, b.shl32(inter_opt, b.constU32(1))), col));
    b.ifEnd(if_strided);

    const src_idx = b.loadVar(src_idx_v, tu32);
    const g = b.loadF32(b.addrF32(gate_addr, src_idx));
    const u = b.loadF32(b.addrF32(up_addr, src_idx));

    const act: u32 = if (is_geglu) blk: {
        const c0 = b.constF32(0.7978845608028654);
        const c1 = b.constF32(0.044715);
        const g3 = b.fmul(b.fmul(g, g), g);
        const inner = b.fClamp(b.fmul(c0, b.fma(c1, g3, g)), b.constF32(-15.0), b.constF32(15.0));
        const ge_mid = b.fmul(b.fmul(b.constF32(0.5), g), b.fadd(b.constF32(1.0), b.tanh(inner)));
        const ge_low = b.select(tf32, b.fLe(g, b.constF32(-10.0)), b.constF32(0.0), ge_mid);
        break :blk b.select(tf32, b.fGe(g, b.constF32(10.0)), g, ge_low);
    } else emitSilu(&b, g);

    b.storeF32(b.addrF32(out_addr, idx), b.fmul(act, u));
    return try b.finish();
}

// Slots: 0=gate_f32, 1=up_f32, 2=out_f32, 3=pack(n_elems, inter_opt). Grid: (ceil(n_elems/256), 1, 1).
pub fn buildSwiGlu(a: std.mem.Allocator) ![]u32 {
    return buildGatedActImpl(a, false);
}

// Slots: 0=gate_f32, 1=up_f32, 2=out_f32, 3=pack(n_elems, inter_opt). Grid: (ceil(n_elems/256), 1, 1).
pub fn buildGeGlu(a: std.mem.Allocator) ![]u32 {
    return buildGatedActImpl(a, true);
}

// Slots: 0=a_f32, 1=b_f32, 2=out_f32, 3=pack(n_elems, 0). Grid: (ceil(n_elems/256), 1, 1).
pub fn buildResidualAdd(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const a_addr = b.loadSlot(0);
    const b_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const n_elems = b.loadSlotU32Lo(3);

    const idx = b.globalIdX();
    const oob = b.ifBegin(b.uGe(idx, n_elems));
    b.ret();
    b.ifEnd(oob);

    const av = b.loadF32(b.addrF32(a_addr, idx));
    const bv = b.loadF32(b.addrF32(b_addr, idx));
    b.storeF32(b.addrF32(out_addr, idx), b.fadd(av, bv));
    return try b.finish();
}

// Slots: 0=x_f32, 1=bias, 2=pack(cols, rows), 3=pack(dtype_flag, 0). Grid: (ceil(cols/256), rows, 1).
pub fn buildBiasAdd(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const x_addr = b.loadSlot(0);
    const bias_addr = b.loadSlot(1);
    const cols = b.loadSlotU32Lo(2);
    const rows = b.loadSlotU32Hi(2);
    const dtype_flag = b.loadSlotU32Lo(3);

    const c = b.globalIdX();
    const r = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(c, cols), b.uGe(r, rows)));
    b.ret();
    b.ifEnd(oob);

    const elem_addr = b.addr2D(x_addr, r, cols, c, 2);
    const xv = b.loadF32(elem_addr);
    const bv = emitLoadWeightDynamic(&b, bias_addr, c, dtype_flag);
    b.storeF32(elem_addr, b.fadd(xv, bv));
    return try b.finish();
}

// Slots: 0=qkv_in_f32, 1=conv_state_f32[3, qkv_dim], 2=conv_w[qkv_dim, 4], 3=qkv_out_f32, 4=pack(qkv_dim, seq_len), 5=pack(in_stride, w_dtype). Grid: (ceil(qkv_dim/256), 1, 1).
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

// Slots: 0=qkv_conv_f32, 1=a_in_f32, 2=b_in_f32, 3=a_log_f32, 4=dt_bias, 5=state_f32[nv,dv,dk], 6=out_f32[seq,nv,dv], 7=GdnRecurrenceParams*. Grid: (ceil(dv/4), nv, 1).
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

// Slots: 0=scan_out_f32, 1=z_in_f32, 2=norm_w, 3=out_f32, 4=GdnNormGateParams*. Grid: (nv, seq_len, 1).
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

// Slots: 0=logits_f32, 1=out_u32, 2=pack(vocab_size, rows_opt). Grid: (1, rows, 1) with rows=1 for single decode.
pub fn buildArgmaxF32(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_v = b.declareWorkgroupArray(tf32, 256);
    const shared_i = b.declareWorkgroupArray(tu32, 256);

    const logits = b.loadSlot(0);
    const out_u32 = b.loadSlot(1);
    const vocab_size = b.loadSlotU32Lo(2);
    const rows_opt = b.loadSlotU32Hi(2);

    const lid = b.localIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalAnd(b.iNotEqual(rows_opt, b.constU32(0)), b.uGe(row, rows_opt)));
    b.ret();
    b.ifEnd(oob);

    const row_base = b.addU64(logits, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(vocab_size)), 2));
    const neg_max = b.constF32(-3.4028234e38);
    const exp_mask = b.constU32(0x7F800000);
    const sentinel = b.constU32(0xFFFFFFFF);

    const best_v = b.declVarInit(tf32, neg_max);
    const best_i = b.declVarInit(tu32, sentinel);
    const idx_v = b.declVarInit(tu32, lid);

    const lp = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    b.loopCond(lp, b.uLt(idx, vocab_size));
    const v = b.loadF32(b.addrF32(row_base, idx));
    const is_fin = b.iNotEqual(b.and32(b.bitcast(tu32, v), exp_mask), exp_mask);
    const cur_v = b.loadVar(best_v, tf32);
    const cur_i = b.loadVar(best_i, tu32);
    const is_empty = b.iEqual(cur_i, sentinel);
    const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_i))));
    const wins = b.logicalAnd(is_fin, better);
    b.storeVar(best_v, b.select(tf32, wins, v, cur_v));
    b.storeVar(best_i, b.select(tu32, wins, idx, cur_i));
    b.loopContinue(lp);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), b.constU32(256)));
    b.loopEnd(lp);

    b.storeWorkgroup(shared_v, lid, b.loadVar(best_v, tf32));
    b.storeWorkgroup(shared_i, lid, b.loadVar(best_i, tu32));
    b.workgroupBarrier();

    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(shared_v, lid);
        const ai = b.loadWorkgroup(shared_i, lid);
        const bv = b.loadWorkgroup(shared_v, other);
        const bi = b.loadWorkgroup(shared_i, other);
        const b_valid = b.iNotEqual(bi, sentinel);
        const a_empty = b.iEqual(ai, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(shared_v, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(shared_i, lid, b.select(tu32, b_wins, bi, ai));
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const winner = b.loadWorkgroup(shared_i, b.constU32(0));
    const final_id = b.select(tu32, b.iEqual(winner, sentinel), b.constU32(0), winner);
    b.storeU32(b.addrU32(out_u32, row), final_id);
    b.ifEnd(if_t0);

    return try b.finish();
}

// Slots: 0=src_f32, 1=dst_f16, 2=pack(n_elems, 0). Grid: (ceil(n_elems/1024), 1, 1).
pub fn buildF32ToF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();

    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);

    const base = b.shl32(b.globalIdX(), b.constU32(2));
    const oob = b.ifBegin(b.uGe(base, n_elems));
    b.ret();
    b.ifEnd(oob);

    var if_vec = b.ifBegin(b.uLe(b.uadd(base, b.constU32(4)), n_elems));
    const v4 = b.loadV4F32A(b.addU64(src, b.shlU64(b.u32ToU64(base), 2)), 4);
    const x0 = b.compositeExtract(tf32, v4, 0);
    const x1 = b.compositeExtract(tf32, v4, 1);
    const x2 = b.compositeExtract(tf32, v4, 2);
    const x3 = b.compositeExtract(tf32, v4, 3);
    const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ x0, x1 }));
    const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ x2, x3 }));
    const dst_addr = b.addU64(dst, b.shlU64(b.u32ToU64(base), 1));
    b.storePsb(tv2u32, dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }), 4);
    b.elseBegin(&if_vec);
    const i_v = b.declVarInit(tu32, base);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, n_elems));
    b.storeF32AsF16(b.addrF16(dst, i), b.loadF32(b.addrF32(src, i)));
    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.ifEnd(if_vec);

    return try b.finish();
}

// Slots: 0=src_f16, 1=dst_f32, 2=pack(n_elems, 0). Grid: (ceil(n_elems/1024), 1, 1).
pub fn buildF16ToF32(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();

    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);

    const base = b.shl32(b.globalIdX(), b.constU32(2));
    const oob = b.ifBegin(b.uGe(base, n_elems));
    b.ret();
    b.ifEnd(oob);

    var if_vec = b.ifBegin(b.uLe(b.uadd(base, b.constU32(4)), n_elems));
    const src_addr = b.addU64(src, b.shlU64(b.u32ToU64(base), 1));
    const pair = b.loadPsb(tv2u32, src_addr, 4);
    const lo = b.unpackF16Pair(b.compositeExtract(tu32, pair, 0));
    const hi = b.unpackF16Pair(b.compositeExtract(tu32, pair, 1));
    const v4 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, lo, 0),
        b.compositeExtract(tf32, lo, 1),
        b.compositeExtract(tf32, hi, 0),
        b.compositeExtract(tf32, hi, 1),
    });
    b.storeV4F32A(b.addU64(dst, b.shlU64(b.u32ToU64(base), 2)), v4, 4);
    b.elseBegin(&if_vec);
    const i_v = b.declVarInit(tu32, base);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, n_elems));
    b.storeF32(b.addrF32(dst, i), b.loadF16AsF32(b.addrF16(src, i)));
    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.ifEnd(if_vec);

    return try b.finish();
}

// Slots: 0=logits_f32, 1=pack(n_elems, 0), 2=pack_f32_u32(cap, 0). Grid: (ceil(n_elems/256), 1, 1).
pub fn buildLogitSoftcap(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const logits = b.loadSlot(0);
    const n_elems = b.loadSlotU32Lo(1);
    const cap = b.loadSlotF32Lo(2);

    const idx = b.globalIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(idx, n_elems), b.fLe(cap, b.constF32(0.0))));
    b.ret();
    b.ifEnd(oob);

    const addr = b.addrF32(logits, idx);
    const v = b.loadF32(addr);
    const clamped = b.fClamp(b.fdiv(v, cap), b.constF32(-15.0), b.constF32(15.0));
    b.storeF32(addr, b.fmul(cap, b.tanh(clamped)));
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

    // Compute reachable blocks and dominator bitsets via Cooper-Harvey-Kennedy fixed point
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

    // Pass 1 over function blocks: record every SSA def block, instruction index, and result type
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

    // Pass 2 over reachable blocks: verify every SSA operand is dominated and type-consistent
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
                spv.Op.group_non_uniform_f_add => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[5];
                    ops_len = 2;
                    try std.testing.expectEqual(id_type.get(inst[5]).?, inst[1]);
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

test "kernels_ops all spirv modules validate" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 2), RMS_FLAG_OUT_F16);

    const dtypes = [_]WeightDType{ .f32, .f16, .bf16 };
    for (dtypes) |dt| {
        const w1 = try buildRmsNorm(a, dt);
        defer a.free(w1);
        try verifyKernelModule(w1);

        const w1w = try buildRmsNormWave(a, dt);
        defer a.free(w1w);
        try verifyKernelModule(w1w);

        const w2 = try buildAddRmsNorm(a, dt);
        defer a.free(w2);
        try verifyKernelModule(w2);
    }

    const embed_modes = [_]EmbedMode{ .bf16, .f16, .f32, .q4_g64_bf16, .q4_g64_f16, .q8_g64_bf16, .q8_g64_f16 };
    for (embed_modes) |em| {
        const w = try buildEmbedLookup(a, em);
        defer a.free(w);
        try verifyKernelModule(w);
    }

    const builders = .{
        buildRopeKvWrite,
        buildGqaDecodeAttn,
        buildGqaPrefillAttn,
        buildSwiGlu,
        buildGeGlu,
        buildResidualAdd,
        buildBiasAdd,
        buildGdnConv1dSilu,
        buildGdnRecurrence,
        buildGdnNormGate,
        buildArgmaxF32,
        buildF32ToF16,
        buildF16ToF32,
        buildLogitSoftcap,
    };
    inline for (builders) |func| {
        const w = try func(a);
        defer a.free(w);
        try verifyKernelModule(w);
    }
}

test "wave17 rms norm wave spirv structure and numeric parity" {
    const a = std.testing.allocator;
    const dtypes = [_]WeightDType{ .f32, .f16, .bf16 };
    for (dtypes) |dt| {
        const words = try buildRmsNormWave(a, dt);
        defer a.free(words);
        try verifyKernelModule(words);

        var lx: u32 = 0;
        var ly: u32 = 0;
        var lz: u32 = 0;
        var barrier_count: u32 = 0;
        var sg_fadd_count: u32 = 0;
        var pack_f16_count: u32 = 0;
        var has_sg_size = false;
        var pos: usize = 5;
        while (pos < words.len) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            if (op == spv.Op.execution_mode and wc >= 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
                lx = words[pos + 3];
                ly = words[pos + 4];
                lz = words[pos + 5];
            } else if (op == spv.Op.control_barrier) {
                barrier_count += 1;
            } else if (op == spv.Op.group_non_uniform_f_add) {
                sg_fadd_count += 1;
            } else if (op == spv.Op.ext_inst and wc >= 5 and words[pos + 4] == spv.Glsl.pack_half_2x16) {
                pack_f16_count += 1;
            } else if (op == spv.Op.decorate and wc >= 4 and words[pos + 2] == spv.Decoration.built_in and words[pos + 3] == spv.BuiltIn.subgroup_size) {
                has_sg_size = true;
            }
            pos += wc;
        }
        try std.testing.expectEqual(@as(u32, 64), lx);
        try std.testing.expectEqual(@as(u32, 1), ly);
        try std.testing.expectEqual(@as(u32, 1), lz);
        try std.testing.expectEqual(@as(u32, 1), barrier_count);
        try std.testing.expectEqual(@as(u32, 1), sg_fadd_count);
        try std.testing.expectEqual(@as(u32, 2), pack_f16_count);
        try std.testing.expect(has_sg_size);
    }

    var rng: u32 = 0x2468ACE1;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return ((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 2.0;
        }
    }.f;

    const eps: f32 = 1e-6;
    const dims = [_]usize{ 13, 128, 259, 2304 };
    const sg_sizes = [_]usize{ 64, 32, 16 };
    const flag_sets = [_]u32{ 0, RMS_FLAG_PLUS_ONE, RMS_FLAG_OUT_F16, RMS_FLAG_PLUS_ONE | RMS_FLAG_OUT_F16 };

    for (dims) |dim| {
        const rows: usize = 3;
        const x = try a.alloc(f32, rows * dim);
        defer a.free(x);
        const w_f32 = try a.alloc(f32, dim);
        defer a.free(w_f32);
        const w_f16 = try a.alloc(f16, dim);
        defer a.free(w_f16);
        const w_bf16 = try a.alloc(u16, dim);
        defer a.free(w_bf16);
        const ref_f32 = try a.alloc(f32, rows * dim);
        defer a.free(ref_f32);
        const wave_f32 = try a.alloc(f32, rows * dim);
        defer a.free(wave_f32);
        const wave_f16 = try a.alloc(u16, rows * dim);
        defer a.free(wave_f16);

        for (0..x.len) |i| x[i] = nextF32(&rng);
        for (0..dim) |d| {
            const v = nextF32(&rng);
            w_f32[d] = v;
            w_f16[d] = @floatCast(v);
            w_bf16[d] = @truncate(@as(u32, @bitCast(v)) >> 16);
        }

        for (dtypes) |dt| {
            for (flag_sets) |flags| {
                const plus_one = (flags & RMS_FLAG_PLUS_ONE) != 0;
                const out_f16 = (flags & RMS_FLAG_OUT_F16) != 0;

                for (0..rows) |r| {
                    var sum_sq: f64 = 0.0;
                    for (0..dim) |d| {
                        const xv: f64 = x[r * dim + d];
                        sum_sq += xv * xv;
                    }
                    const inv_ref: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(dim)) + @as(f64, eps)));
                    for (0..dim) |d| {
                        const wv: f32 = switch (dt) {
                            .f32 => w_f32[d],
                            .f16 => @floatCast(w_f16[d]),
                            .bf16 => @bitCast(@as(u32, w_bf16[d]) << 16),
                        };
                        const w_eff = if (plus_one) wv + 1.0 else wv;
                        ref_f32[r * dim + d] = (x[r * dim + d] * inv_ref) * w_eff;
                    }
                }

                for (sg_sizes) |sg_size| {
                    const num_sg = @max(64 / sg_size, 1);
                    for (0..rows) |r| {
                        var lane_sq: [64]f32 = @splat(0.0);
                        if ((dim & 3) == 0) {
                            for (0..64) |lid| {
                                var sq4: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
                                var idx = lid * 4;
                                while (idx < dim) : (idx += 256) {
                                    for (0..4) |ci| {
                                        const xv = x[r * dim + idx + ci];
                                        sq4[ci] = @mulAdd(f32, xv, xv, sq4[ci]);
                                    }
                                }
                                lane_sq[lid] = (sq4[0] + sq4[1]) + (sq4[2] + sq4[3]);
                            }
                        } else {
                            for (0..64) |lid| {
                                var sq: f32 = 0.0;
                                var idx = lid;
                                while (idx < dim) : (idx += 64) {
                                    const xv = x[r * dim + idx];
                                    sq = @mulAdd(f32, xv, xv, sq);
                                }
                                lane_sq[lid] = sq;
                            }
                        }

                        var shared_red: [16]f32 = @splat(0.0);
                        var sg_sums: [16]f32 = @splat(0.0);
                        for (0..num_sg) |sg| {
                            var acc: f32 = 0.0;
                            for (0..sg_size) |l| acc += lane_sq[sg * sg_size + l];
                            sg_sums[sg] = acc;
                            shared_red[sg] = acc;
                        }
                        var total_sq: f32 = sg_sums[0];
                        if (sg_size < 64) {
                            total_sq = 0.0;
                            for (0..num_sg) |k| total_sq += shared_red[k];
                        }
                        const inv: f32 = 1.0 / @sqrt(total_sq / @as(f32, @floatFromInt(dim)) + eps);

                        if ((dim & 3) == 0) {
                            for (0..64) |lid| {
                                var idx = lid * 4;
                                while (idx < dim) : (idx += 256) {
                                    for (0..4) |ci| {
                                        const d = idx + ci;
                                        const wv: f32 = switch (dt) {
                                            .f32 => w_f32[d],
                                            .f16 => @floatCast(w_f16[d]),
                                            .bf16 => @bitCast(@as(u32, w_bf16[d]) << 16),
                                        };
                                        const w_eff = if (plus_one) wv + 1.0 else wv;
                                        const y = (x[r * dim + d] * inv) * w_eff;
                                        if (out_f16) {
                                            wave_f16[r * dim + d] = @bitCast(@as(f16, @floatCast(y)));
                                        } else {
                                            wave_f32[r * dim + d] = y;
                                        }
                                    }
                                }
                            }
                        } else {
                            for (0..64) |lid| {
                                var idx = lid;
                                while (idx < dim) : (idx += 64) {
                                    const wv: f32 = switch (dt) {
                                        .f32 => w_f32[idx],
                                        .f16 => @floatCast(w_f16[idx]),
                                        .bf16 => @bitCast(@as(u32, w_bf16[idx]) << 16),
                                    };
                                    const w_eff = if (plus_one) wv + 1.0 else wv;
                                    const y = (x[r * dim + idx] * inv) * w_eff;
                                    if (out_f16) {
                                        wave_f16[r * dim + idx] = @bitCast(@as(f16, @floatCast(y)));
                                    } else {
                                        wave_f32[r * dim + idx] = y;
                                    }
                                }
                            }
                        }
                    }

                    for (0..ref_f32.len) |i| {
                        if (out_f16) {
                            const got: f32 = @floatCast(@as(f16, @bitCast(wave_f16[i])));
                            const exp: f32 = @floatCast(@as(f16, @floatCast(ref_f32[i])));
                            try std.testing.expect(@abs(got - exp) <= 1e-2);
                        } else {
                            try std.testing.expect(@abs(wave_f32[i] - ref_f32[i]) <= 1e-5);
                        }
                    }
                }
            }
        }
    }
}
