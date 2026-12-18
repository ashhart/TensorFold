// Inkling 2 Mini DSpark speculative drafter SPIR-V 1.5 compute kernels for Vulkan BDA.
const std = @import("std");
const spv = @import("spv.zig");

pub const Builder = spv.Builder;

pub const QK4_256_TILE_ELEMS: u32 = 256;
pub const QK4_256_TILE_BYTES: u32 = 144;
pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const HIDDEN_SIZE: u32 = 2304;
pub const Q_DIM: u32 = 3072;
pub const KV_DIM: u32 = 1024;
pub const NUM_HEADS: u32 = 24;
pub const NUM_KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const INTER_SIZE: u32 = 9216;
pub const BLOCK_ROWS: u32 = 8;
pub const RANK: u32 = 256;
pub const RNN_WIDTH: u32 = 768;
pub const SWA_WINDOW: u32 = 1024;
pub const UNPADDED_VOCAB: u32 = 200058;
pub const VOCAB_PADDED: u32 = 201024;
pub const MAX_DRAFT_DEPTH: u32 = 7;

pub const NUM_VISITS: u32 = 48;
pub const CONV_VISIT_SITE_COLS: u32 = 6656;
pub const CONV_VISIT_STRIDE_ELEMS: u32 = 19968;
pub const VEC_WG_SIZE: u32 = 256;
pub const LOGITS_ROWS_PER_WG: u32 = 8;
pub const LOGITS_STAGE0_GROUPS: u32 = 320;
pub const RECURRENT_GROUPS: u32 = 16;
pub const GROUP_STAT_FLOATS: u32 = 4;
pub const GROUP_STAT_BYTES: u32 = 16;

pub const RESID_NORM_FLAG_INIT: u32 = 1;
pub const RESID_NORM_FLAG_OUT_F16: u32 = 2;
pub const BLOCK_QKV_FLAG_INTERLEAVED: u32 = 0x1;
pub const ATTN_FLAG_LOCAL: u32 = 1;
pub const ATTN_FLAG_OUT_F16: u32 = 2;
pub const SWIGLU_FLAG_OUT_F16: u32 = 1;
pub const SWIGLU_FLAG_INTERLEAVED: u32 = 0x2;
pub const FUSE_TAPS_OUT_F16_BIT: u32 = 0x8000_0000;

pub const EPS_F32: f32 = 1e-6;
pub const ROPE_THETA_F32: f32 = 1_000_000.0;
pub const ATTN_SCALE_F32: f32 = 0.08838834764831845;
pub const LOGIT_CAP_F32: f32 = 30.0;
pub const LOG2E_F32: f32 = 1.4426950408889634;
pub const REACH_EARLY_EXIT_THRESH_F32: f32 = 0.05;

pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_NUM_HEADS: u32 = 32;
pub const DFLASH2_Q_DIM: u32 = DFLASH2_NUM_HEADS * HEAD_DIM;
pub const DFLASH2_INTER_SIZE: u32 = 6912;
pub const DFLASH2_SWA_WINDOW: u32 = 2048;
pub const DFLASH2_ROPE_THETA_F32: f32 = 10_000.0;
pub const DFLASH2_MASK_TOKEN_ID: u32 = 200056;
pub const DFLASH2_TOP_K: u32 = 16;
pub const DFLASH2_CONV_GROUP_SIZE: u32 = 16;
pub const DFLASH2_CONV_GROUPS: u32 = HIDDEN_SIZE / DFLASH2_CONV_GROUP_SIZE;
pub const DFLASH2_CONV_PROJ_DIM: u32 = 2 * 2 * DFLASH2_CONV_GROUPS;
pub const DFLASH2_TOP16_GROUPS: u32 = 64;
pub const DFLASH2_CONV_FLAG_SIDE1: u32 = 1;
pub const DFLASH2_CONV_FLAG_OUT_F16: u32 = 2;
pub const DFLASH2_CONVNORM_FLAG_SHIFT_ROW1: u32 = 1;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

pub fn loopCondDontUnroll(b: *Builder, lp: spv.LoopBlock, cond_bool: u32) void {
    const idx = b.body.items.len;
    b.loopCond(lp, cond_bool);
    if (idx + 3 < b.body.items.len and (b.body.items[idx] & 0xFFFF) == spv.Op.loop_merge) {
        b.body.items[idx + 3] = 0x2;
    }
}

pub fn reduceWave32(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(mask)));
    }
    return s;
}

pub fn emitWgSum(b: *Builder, comptime wg_size: u32, val_f32: u32, lid: u32, shared_red: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_red, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_red, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_red, b.constU32(0));
}

pub fn emitWgSum256(b: *Builder, val_f32: u32, lid: u32, shared_red: u32) u32 {
    return emitWgSum(b, 256, val_f32, lid, shared_red);
}

pub fn emitWgSum128(b: *Builder, val_f32: u32, lid: u32, shared_red: u32) u32 {
    return emitWgSum(b, 128, val_f32, lid, shared_red);
}

pub fn emitSafeTanh(b: *Builder, x: u32) u32 {
    return b.tanh(b.fClamp(x, b.constF32(-15.0), b.constF32(15.0)));
}

pub fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

pub fn emitRotateHalfRopeTheta(b: *Builder, norm_x: u32, other: u32, d: u32, pos: u32, comptime theta: f32) u32 {
    const tf32 = b.typeF32();
    const d_mod = b.and32(d, b.constU32(63));
    const exp_arg = b.fmul(b.uToF(tf32, d_mod), b.constF32(-1.0 / 64.0));
    const inv_freq = b.pow(b.constF32(theta), exp_arg);
    const angle = b.fmul(b.uToF(tf32, pos), inv_freq);
    const cs = b.cos(angle);
    const sn = b.sin(angle);
    const rot_lo = b.fsub(b.fmul(norm_x, cs), b.fmul(other, sn));
    const rot_hi = b.fadd(b.fmul(other, sn), b.fmul(norm_x, cs));
    return b.select(tf32, b.uLt(d, b.constU32(64)), rot_lo, rot_hi);
}

pub fn emitRotateHalfRope(b: *Builder, norm_x: u32, other: u32, d: u32, pos: u32) u32 {
    return emitRotateHalfRopeTheta(b, norm_x, other, d, pos, ROPE_THETA_F32);
}

pub fn extractNibbleF32(b: *Builder, word: u32, nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
    return b.uToF(b.typeF32(), q);
}

pub fn sumV4(b: *Builder, v: u32) u32 {
    const tf32 = b.typeF32();
    const s01 = b.fadd(b.compositeExtract(tf32, v, 0), b.compositeExtract(tf32, v, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, v, 2), b.compositeExtract(tf32, v, 3));
    return b.fadd(s01, s23);
}

pub fn dotQ4WordOnly(b: *Builder, word: u32, x0_v4: u32, x1_v4: u32, dot_q_in: u32) u32 {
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

// 1. Copy [rows, H] F32 into taps_f32[(row * 4 + ch) * H + d]. Slots: 0=src_f32, 1=taps_f32, 2=pack(rows, H)
