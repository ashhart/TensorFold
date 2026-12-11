const std = @import("std");
const spv = @import("spv.zig");
const kernels_attn = @import("kernels_attn.zig");
const kernels_gdn = @import("kernels_gdn.zig");
const kernels_norm = @import("kernels_norm.zig");
const kernels_rope = @import("kernels_rope.zig");
const kernels_head = @import("kernels_head.zig");
pub const buildArgmaxF32 = kernels_head.buildArgmaxF32;
pub const buildF32ToF16 = kernels_head.buildF32ToF16;
pub const buildF32ToBf16 = kernels_head.buildF32ToBf16;
pub const buildF16ToF32 = kernels_head.buildF16ToF32;
pub const buildLogitSoftcap = kernels_head.buildLogitSoftcap;
pub const buildEmbedLookup = kernels_rope.buildEmbedLookup;
pub const buildRopeKvWrite = kernels_rope.buildRopeKvWrite;
pub const buildRmsNorm = kernels_norm.buildRmsNorm;
pub const buildRmsNormWave = kernels_norm.buildRmsNormWave;
pub const buildAddRmsNorm = kernels_norm.buildAddRmsNorm;
pub const buildGdnConv1dSilu = kernels_gdn.buildGdnConv1dSilu;
pub const buildGdnRecurrence = kernels_gdn.buildGdnRecurrence;
pub const buildGdnNormGate = kernels_gdn.buildGdnNormGate;
pub const buildGqaDecodeAttn = kernels_attn.buildGqaDecodeAttn;
pub const buildGqaPrefillAttn = kernels_attn.buildGqaPrefillAttn;

pub const Builder = spv.Builder;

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

pub fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn emitLoadWeight(b: *Builder, base_addr: u32, idx_u32: u32, dtype: WeightDType) u32 {
    return switch (dtype) {
        .f32 => b.loadF32(b.addrF32(base_addr, idx_u32)),
        .f16 => b.loadF16AsF32(b.addrF16(base_addr, idx_u32)),
        .bf16 => b.loadBf16AsF32(b.addrU16(base_addr, idx_u32)),
    };
}

pub fn emitLoadWeightV4(b: *Builder, base_addr: u32, idx_u32: u32, dtype: WeightDType) [4]u32 {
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

// Subgroup-size-agnostic workgroup sum reduction via subgroupFAdd + LDS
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

// 32-lane workgroup sum with zero LDS traffic on wave32/wave64 and exact fallback on wave16
pub fn emitWgSum32(b: *Builder, val_f32: u32, shared_red: u32) u32 {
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
pub fn emitWgSum64(b: *Builder, val_f32: u32, shared_red: u32) u32 {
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

pub fn emitSilu(b: *Builder, x: u32) u32 {
    return b.fdiv(x, b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

pub fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

pub const LOG2E_F32: f32 = 1.4426950408889634;

fn emitExp2Fast(b: *Builder, x: u32) u32 {
    return b.exp2(b.fmul(x, b.constF32(LOG2E_F32)));
}

pub fn emitSigmoidFast(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), emitExp2Fast(b, b.fneg(x))));
}

// 32-lane reduction via shuffle-xor works identically on wave32 and fallback wave64 GPUs
pub fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

// Slots: 0=x_f32, 1=w, 2=out_f32_or_f16, 3=pack(dim, rows), 4=pack_f32_u32(eps, flags). Grid: (rows, 1, 1).

// Single-wave64 vectorized RMSNorm (0 LDS barriers on wave64, 128-bit v4f32 fast path + scalar tail, identical 5-slot ABI to buildRmsNorm). Grid: (rows, 1, 1), local: (64, 1, 1).

// Slots: 0=a_f32, 1=b_f32, 2=w, 3=out_norm_f32, 4=out_sum_f32, 5=pack(dim, rows), 6=pack_f32_u32(eps, flags). Grid: (rows, 1, 1).

// Slots: 0=tok_ids_u32, 1=table_w, 2=scales, 3=biases, 4=out_f32, 5=pack(hidden_size, seq_len), 6=pack_f32_u32(scale_mult, 0). Grid: (ceil(H/256), seq_len, 1).

// Slots: 0=q_f32, 1=k_f32, 2=v_f32, 3=k_cache_f16, 4=v_cache_f16, 5=q_norm_w, 6=k_norm_w, 7=RopeParams*, 8=inv_freq_f32*. Grid: (n_heads + n_kv_heads, seq_len, 1).

// Slots: 0=q_f32, 1=k_cache_f16, 2=v_cache_f16, 3=out_f32, 4=gate_f32, 5=AttnParams*, 7=flags. Grid: (n_heads, 1, 1).

// Slots: 0=q_f32, 1=k_cache_f16, 2=v_cache_f16, 3=out_f32, 4=gate_f32, 5=AttnParams*, 6=pack(start_pos, seq_len_opt), 7=flags. Grid: (n_heads, seq_len, 1).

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

// Slots: 0=qkv_conv_f32, 1=a_in_f32, 2=b_in_f32, 3=a_log_f32, 4=dt_bias, 5=state_f32[nv,dv,dk], 6=out_f32[seq,nv,dv], 7=GdnRecurrenceParams*. Grid: (ceil(dv/4), nv, 1).

// Slots: 0=scan_out_f32, 1=z_in_f32, 2=norm_w, 3=out_f32, 4=GdnNormGateParams*. Grid: (nv, seq_len, 1).

// Slots: 0=logits_f32, 1=out_u32, 2=pack(vocab_size, rows_opt). Grid: (1, rows, 1) with rows=1 for single decode.

// Slots: 0=src_f32, 1=dst_f16, 2=pack(n_elems, 0). Grid: (ceil(n_elems/1024), 1, 1).

// Slots: 0=src_f16, 1=dst_f32, 2=pack(n_elems, 0). Grid: (ceil(n_elems/1024), 1, 1).

// Slots: 0=logits_f32, 1=pack(n_elems, 0), 2=pack_f32_u32(cap, 0). Grid: (ceil(n_elems/256), 1, 1).
