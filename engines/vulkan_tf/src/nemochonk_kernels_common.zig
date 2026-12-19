//! Shared SPIR-V building blocks for NemoChonk (Mistral 5 Nano)
const std = @import("std");
const spv = @import("spv.zig");

pub const Builder = spv.Builder;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

pub fn loopCondDontUnroll(b: *Builder, lp: spv.LoopBlock, cond_bool: u32) void {
    const idx = b.body.items.len;
    b.loopCond(lp, cond_bool);
    if (idx + 3 < b.body.items.len and (b.body.items[idx] & 0xFFFF) == spv.Op.loop_merge) {
        b.body.items[idx + 3] = 0x2; // DontUnroll
    }
}

pub fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

pub fn emitSilu(b: *Builder, x: u32) u32 {
    return b.fmul(x, emitSigmoid(b, x));
}

pub fn emitSoftplus(b: *Builder, x: u32) u32 {
    const clamped = b.fMin(x, b.constF32(20.0));
    const sp = b.log(b.fadd(b.constF32(1.0), b.exp(clamped)));
    return b.select(b.typeF32(), b.fLe(x, b.constF32(20.0)), sp, x);
}

/// Round f32 to exact BF16 value (RTNE) and widen back to f32.
pub fn emitRoundBf16(b: *Builder, x: u32) u32 {
    const tu32 = b.typeU32();
    const bits = b.bitcast(tu32, x);
    const lsb = b.and32(b.shr32(bits, b.constU32(16)), b.constU32(1));
    const rounded = b.uadd(bits, b.uadd(b.constU32(0x7FFF), lsb));
    return b.bitcast(b.typeF32(), b.and32(rounded, b.constU32(0xFFFF0000)));
}

/// Clamped squared ReLU matching Mistral 5 reference (NaN-proof tanh input clamp + BF16 round).
pub fn emitClampedRelu2(b: *Builder, x: u32, clamp_scale: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_pos = b.ifBegin(b.fGt(x, b.constF32(0.0)));
    const safe_cs = b.fMax(clamp_scale, b.constF32(1e-6));
    const ratio = b.fMin(b.fdiv(x, safe_cs), b.constF32(15.0));
    const t = b.fmul(safe_cs, b.tanh(ratio));
    const c = emitRoundBf16(b, t);
    b.storeVar(out_v, b.fmul(c, c));
    b.ifEnd(if_pos);
    return b.loadVar(out_v, tf32);
}

/// Uniformly guarded optional clamped ReLU^2: skips activation completely when do_act == false!
pub fn emitOptClampedRelu2(b: *Builder, x: u32, clamp_scale: u32, do_act: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVarInit(tf32, x);
    const if_act = b.ifBegin(do_act);
    b.storeVar(out_v, emitClampedRelu2(b, x, clamp_scale));
    b.ifEnd(if_act);
    return b.loadVar(out_v, tf32);
}

/// Pack two f32 values into one u32 containing two BF16 values (lo, hi).
pub fn emitPackBf16x2(b: *Builder, a: u32, c: u32) u32 {
    const tu32 = b.typeU32();
    const lo = b.uConvert(tu32, b.f32ToBf16(a));
    const hi = b.uConvert(tu32, b.f32ToBf16(c));
    return b.or32(lo, b.shl32(hi, b.constU32(16)));
}

/// Pack four f32 values into v2u32 containing four BF16 values.
pub fn emitPackBf16x4(b: *Builder, x0: u32, x1: u32, x2: u32, x3: u32) u32 {
    const p0 = emitPackBf16x2(b, x0, x1);
    const p1 = emitPackBf16x2(b, x2, x3);
    return b.compositeConstruct(b.typeV2U32(), &.{ p0, p1 });
}

/// Pack eight f32 values into v4u32 containing eight BF16 values.
pub fn emitPackBf16x8(b: *Builder, v: [8]u32) u32 {
    const p0 = emitPackBf16x2(b, v[0], v[1]);
    const p1 = emitPackBf16x2(b, v[2], v[3]);
    const p2 = emitPackBf16x2(b, v[4], v[5]);
    const p3 = emitPackBf16x2(b, v[6], v[7]);
    return b.compositeConstruct(b.typeV4U32(), &.{ p0, p1, p2, p3 });
}

/// Unpack a u32 of two BF16 values into [2]f32 ids.
pub fn emitUnpackBf16x2(b: *Builder, word: u32) [2]u32 {
    return .{ b.bf16FromU32Lo(word), b.bf16FromU32Hi(word) };
}

/// Unpack a v2u32 of four BF16 values into [4]f32 ids.
pub fn emitUnpackBf16x4(b: *Builder, v2: u32) [4]u32 {
    const tu32 = b.typeU32();
    const w0 = b.compositeExtract(tu32, v2, 0);
    const w1 = b.compositeExtract(tu32, v2, 1);
    return .{
        b.bf16FromU32Lo(w0),
        b.bf16FromU32Hi(w0),
        b.bf16FromU32Lo(w1),
        b.bf16FromU32Hi(w1),
    };
}

/// Unpack a v4u32 of eight BF16 values into [8]f32 ids.
pub fn emitUnpackBf16x8(b: *Builder, v4: u32) [8]u32 {
    const tu32 = b.typeU32();
    const w0 = b.compositeExtract(tu32, v4, 0);
    const w1 = b.compositeExtract(tu32, v4, 1);
    const w2 = b.compositeExtract(tu32, v4, 2);
    const w3 = b.compositeExtract(tu32, v4, 3);
    return .{
        b.bf16FromU32Lo(w0),
        b.bf16FromU32Hi(w0),
        b.bf16FromU32Lo(w1),
        b.bf16FromU32Hi(w1),
        b.bf16FromU32Lo(w2),
        b.bf16FromU32Hi(w2),
        b.bf16FromU32Lo(w3),
        b.bf16FromU32Hi(w3),
    };
}

/// Wave32 full sum reduction via butterfly shuffles.
pub fn reduceWave32Sum(b: *Builder, val: u32) u32 {
    const tf32 = b.typeF32();
    var s = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |m| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(m)));
    }
    return s;
}

/// Wave32 full max reduction via butterfly shuffles.
pub fn reduceWave32Max(b: *Builder, val: u32) u32 {
    const tf32 = b.typeF32();
    var s = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |m| {
        s = b.fMax(s, b.subgroupShuffleXor(tf32, s, b.constU32(m)));
    }
    return s;
}

/// 8-lane sub-wave sum reduction (lanes 0..7, 8..15, 16..23, 24..31).
pub fn reduceTree8Sum(b: *Builder, val: u32) u32 {
    const tf32 = b.typeF32();
    var s = val;
    inline for (.{ 4, 2, 1 }) |m| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(m)));
    }
    return s;
}

/// UE8M0 scale 2^(e - 127) * 2^14 undoing emitFp4Decode8 2^-14 factor.
pub fn emitE8m0Fp4(b: *Builder, e_u32: u32) u32 {
    const tf32 = b.typeF32();
    const normal = b.bitcast(tf32, b.shl32(b.uadd(e_u32, b.constU32(14)), b.constU32(23)));
    return b.select(tf32, b.iEqual(e_u32, b.constU32(0)), b.constF32(0.0), normal);
}

/// UE8M0 scale 2^(e - 127) as f32.
pub fn emitE8m0(b: *Builder, e_u32: u32) u32 {
    const tf32 = b.typeF32();
    const bits = b.select(b.typeU32(), b.iEqual(e_u32, b.constU32(0)), b.constU32(0x00400000), b.shl32(e_u32, b.constU32(23)));
    return b.bitcast(tf32, bits);
}

/// Decode 8 OCP E2M1 FP4 nibbles in `word_u32` into [8]f32 (scaled by 2^-14) using
pub fn emitFp4Decode8(b: *Builder, word_u32: u32) [8]u32 {
    const tf32 = b.typeF32();
    const p04 = b.unpackF16Pair(b.or32(
        b.shl32(b.and32(word_u32, b.constU32(0x00070007)), b.constU32(9)),
        b.shl32(b.and32(word_u32, b.constU32(0x00080008)), b.constU32(12)),
    ));
    const p15 = b.unpackF16Pair(b.or32(
        b.shl32(b.and32(word_u32, b.constU32(0x00700070)), b.constU32(5)),
        b.shl32(b.and32(word_u32, b.constU32(0x00800080)), b.constU32(8)),
    ));
    const p26 = b.unpackF16Pair(b.or32(
        b.shl32(b.and32(word_u32, b.constU32(0x07000700)), b.constU32(1)),
        b.shl32(b.and32(word_u32, b.constU32(0x08000800)), b.constU32(4)),
    ));
    const p37 = b.unpackF16Pair(b.or32(
        b.shr32(b.and32(word_u32, b.constU32(0x70007000)), b.constU32(3)),
        b.and32(word_u32, b.constU32(0x80008000)),
    ));
    return .{
        b.compositeExtract(tf32, p04, 0),
        b.compositeExtract(tf32, p15, 0),
        b.compositeExtract(tf32, p26, 0),
        b.compositeExtract(tf32, p37, 0),
        b.compositeExtract(tf32, p04, 1),
        b.compositeExtract(tf32, p15, 1),
        b.compositeExtract(tf32, p26, 1),
        b.compositeExtract(tf32, p37, 1),
    };
}

/// Unscaled dot of 8 OCP FP4 weights in `word_u32` against 8 f32 activations (result scaled by 2^-14).
pub fn emitFp4Dot8(b: *Builder, word_u32: u32, x: [8]u32, acc_in: u32) u32 {
    const fv = emitFp4Decode8(b, word_u32);
    var acc = acc_in;
    inline for (0..8) |i| acc = b.fma(x[i], fv[i], acc);
    return acc;
}

/// Dequantize a single E4M3FN byte `code_u32` multiplied by `sc256 = scale * 256.0`.
pub fn emitE4m3Scalar(b: *Builder, code_u32: u32, sc256: u32) u32 {
    const hbits = b.or32(
        b.shl32(b.and32(code_u32, b.constU32(0x7F)), b.constU32(7)),
        b.shl32(b.and32(code_u32, b.constU32(0x80)), b.constU32(8)),
    );
    const pair = b.unpackF16Pair(hbits);
    return b.fmul(b.compositeExtract(b.typeF32(), pair, 0), sc256);
}

/// Dequantize 4 E4M3FN bytes packed in `word_u32` multiplied by `sc256 = scale * 256.0` -> [4]f32.
pub fn emitE4m3x4(b: *Builder, word_u32: u32, sc256: u32) [4]u32 {
    const tf32 = b.typeF32();
    const ha_bits = b.or32(
        b.shl32(b.and32(word_u32, b.constU32(0x007F007F)), b.constU32(7)),
        b.shl32(b.and32(word_u32, b.constU32(0x00800080)), b.constU32(8)),
    );
    const w_hi = b.shr32(word_u32, b.constU32(8));
    const hb_bits = b.or32(
        b.shl32(b.and32(w_hi, b.constU32(0x007F007F)), b.constU32(7)),
        b.shl32(b.and32(w_hi, b.constU32(0x00800080)), b.constU32(8)),
    );
    const a = b.unpackF16Pair(ha_bits);
    const c = b.unpackF16Pair(hb_bits);
    return .{
        b.fmul(b.compositeExtract(tf32, a, 0), sc256),
        b.fmul(b.compositeExtract(tf32, c, 0), sc256),
        b.fmul(b.compositeExtract(tf32, a, 1), sc256),
        b.fmul(b.compositeExtract(tf32, c, 1), sc256),
    };
}

/// Upward power-of-two UE8M0 exponent from amax * (1/448) matching nc_amax_to_e8m0.
pub fn emitAmaxToE8m0(b: *Builder, amax: u32) u32 {
    const tu32 = b.typeU32();
    const scaled = b.fmul(amax, b.constF32(1.0 / 448.0));
    const is_zero = b.fLe(scaled, b.constF32(0.0));
    const bits = b.bitcast(tu32, scaled);
    const exp_raw = b.and32(b.shr32(bits, b.constU32(23)), b.constU32(0xFF));
    const mant = b.and32(bits, b.constU32(0x7FFFFF));
    const round_cond = b.logicalAnd(
        b.iNotEqual(mant, b.constU32(0)),
        b.logicalOr(b.iNotEqual(exp_raw, b.constU32(0)), b.uGt(mant, b.constU32(0x400000))),
    );
    const bump = b.select(tu32, round_cond, b.constU32(1), b.constU32(0));
    const e = b.uMin(tu32, b.uadd(exp_raw, bump), b.constU32(254));
    return b.select(tu32, is_zero, b.constU32(0), e);
}

/// Quantize finite f32 `x` (pre-scaled into [-448, 448]) to OCP E4M3FN byte (RTNE, returned as u8).
pub fn emitFp8Quant(b: *Builder, x: u32) u32 {
    const tu32 = b.typeU32();
    const bits = b.bitcast(tu32, x);
    const sign = b.and32(b.shr32(bits, b.constU32(24)), b.constU32(0x80));
    const mag = b.and32(bits, b.constU32(0x7FFFFFFF));
    const ax = b.bitcast(b.typeF32(), mag);

    const is_sat = b.fGe(ax, b.constF32(448.0));
    const sat_code = b.or32(sign, b.constU32(0x7E));

    const is_sub = b.fLt(ax, b.constF32(0.015625));
    const m_sub = b.uMin(tu32, b.fToU(tu32, b.roundEven(b.fmul(ax, b.constF32(512.0)))), b.constU32(8));
    const sub_code = b.or32(sign, m_sub);

    const exp_u = b.and32(b.shr32(mag, b.constU32(23)), b.constU32(0xFF));
    const r = b.and32(b.shr32(mag, b.constU32(20)), b.constU32(7));
    const rem = b.and32(mag, b.constU32(0xFFFFF));
    const tie_up = b.logicalAnd(b.iEqual(rem, b.constU32(0x80000)), b.iNotEqual(b.and32(r, b.constU32(1)), b.constU32(0)));
    const up = b.select(tu32, b.logicalOr(b.uGt(rem, b.constU32(0x80000)), tie_up), b.constU32(1), b.constU32(0));
    const e_biased = b.usub(b.uMax(tu32, exp_u, b.constU32(120)), b.constU32(120));
    const norm_mag = b.uMin(tu32, b.uadd(b.uadd(b.shl32(e_biased, b.constU32(3)), r), up), b.constU32(0x7E));
    const norm_code = b.or32(sign, norm_mag);

    const non_sat = b.select(tu32, is_sub, sub_code, norm_code);
    return b.uConvert(b.typeU8(), b.select(tu32, is_sat, sat_code, non_sat));
}
