//! kernels math implementation.
const std = @import("std");
const spv = @import("spv.zig");
pub const GEMV_ROWS_PER_WG: u32 = 4;

pub const GEMM_Q4_TILE_N: u32 = 4;

pub const GEMM_Q4_TILE_M: u32 = 4;

pub const DEQUANT_WG_SIZE: u32 = 256;

pub const GEMM_F16_TILE_M: u32 = 64;

pub const GEMM_F16_TILE_N: u32 = 64;

pub const FWHT_BLOCK_SIZE: u32 = 128;

pub const TFQ3_BLOCK_SIZE: u32 = 32;

pub const WmmaBMode = enum { f16_nn, f16_nt, bf16_nt, bf16_native_nt, q4_nt, q8_nt };

pub fn reduceWave32(b: *spv.Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(16)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(8)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(4)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(2)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(1)));
    return s;
}

pub fn loadScaleOrBias(b: *spv.Builder, addr_u64: u32, is_bf16: bool) u32 {
    return if (is_bf16) b.loadBf16AsF32(addr_u64) else b.loadF16AsF32(addr_u64);
}

pub fn divByGroupSize(b: *spv.Builder, x: u32, group_size: u32) u32 {
    if (group_size > 0 and std.math.isPowerOfTwo(group_size)) {
        const shift: u32 = @ctz(group_size);
        return b.shr32(x, b.constU32(shift));
    }
    return b.udiv32(x, b.constU32(group_size));
}

pub fn extractNibbleF32(b: *spv.Builder, word: u32, nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
    return b.uToF(b.typeF32(), q);
}

pub fn extractByteF32(b: *spv.Builder, word: u32, byte_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (byte_idx == 0)
        b.and32(word, b.constU32(0xFF))
    else if (byte_idx == 3)
        b.shr32(word, b.constU32(24))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(byte_idx * 8), b.constU32(8));
    return b.uToF(b.typeF32(), q);
}

pub fn sumV4(b: *spv.Builder, v: u32) u32 {
    const tf32 = b.typeF32();
    const s01 = b.fadd(b.compositeExtract(tf32, v, 0), b.compositeExtract(tf32, v, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, v, 2), b.compositeExtract(tf32, v, 3));
    return b.fadd(s01, s23);
}

pub fn dotQ4WordOnly(b: *spv.Builder, word: u32, x0_v4: u32, x1_v4: u32, dot_q_in: u32) u32 {
    const tf32 = b.typeF32();
    var dq = dot_q_in;
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x0_v4, i);
        dq = b.fma(xv, extractNibbleF32(b, word, i), dq);
    }
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x1_v4, i);
        dq = b.fma(xv, extractNibbleF32(b, word, i + 4), dq);
    }
    return dq;
}

pub fn dotQ8WordOnly(b: *spv.Builder, word: u32, x_v4: u32, dot_q_in: u32) u32 {
    const tf32 = b.typeF32();
    var dq = dot_q_in;
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x_v4, i);
        dq = b.fma(xv, extractByteF32(b, word, i), dq);
    }
    return dq;
}

pub fn buildGemvF16(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);
    const w_row = b.addr2D(w_base, row, k_dim, b.constU32(0), 1);
    const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);
    var fast_if = b.ifBegin(b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0)));
    {
        b.storeVar(k_v, b.shl32(lane, b.constU32(3)));
        const lp_fast = b.loopBegin();
        const kf = b.loadVar(k_v, tu32);
        b.loopCond(lp_fast, b.uLt(kf, k_dim));
        const w_v4 = b.loadV4U32(b.addrF16(w_row, kf));
        const x0 = b.loadV4F32(b.addrF32(x_base, kf));
        const x1 = b.loadV4F32(b.addrF32(x_base, b.uadd(kf, b.constU32(4))));
        var a0 = b.loadVar(acc0_v, tf32);
        var a1 = b.loadVar(acc1_v, tf32);
        const p0 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 0));
        const p1 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 1));
        const p2 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 2));
        const p3 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 3));
        a0 = b.fma(b.compositeExtract(tf32, p0, 0), b.compositeExtract(tf32, x0, 0), a0);
        a1 = b.fma(b.compositeExtract(tf32, p0, 1), b.compositeExtract(tf32, x0, 1), a1);
        a0 = b.fma(b.compositeExtract(tf32, p1, 0), b.compositeExtract(tf32, x0, 2), a0);
        a1 = b.fma(b.compositeExtract(tf32, p1, 1), b.compositeExtract(tf32, x0, 3), a1);
        a0 = b.fma(b.compositeExtract(tf32, p2, 0), b.compositeExtract(tf32, x1, 0), a0);
        a1 = b.fma(b.compositeExtract(tf32, p2, 1), b.compositeExtract(tf32, x1, 1), a1);
        a0 = b.fma(b.compositeExtract(tf32, p3, 0), b.compositeExtract(tf32, x1, 2), a0);
        a1 = b.fma(b.compositeExtract(tf32, p3, 1), b.compositeExtract(tf32, x1, 3), a1);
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
        const wv = b.loadF16AsF32(b.addrF16(w_row, ks));
        const xv = b.loadF32(b.addrF32(x_base, ks));
        b.storeVar(acc0_v, b.fma(wv, xv, b.loadVar(acc0_v, tf32)));
        b.loopContinue(lp_slow);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
        b.loopEnd(lp_slow);
    }
    b.ifEnd(fast_if);
    const total = reduceWave32(&b, b.fadd(b.loadVar(acc0_v, tf32), b.loadVar(acc1_v, tf32)));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), total);
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildGemvBf16(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);
    const w_row = b.addr2D(w_base, row, k_dim, b.constU32(0), 1);
    const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);
    var fast_if = b.ifBegin(b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0)));
    {
        b.storeVar(k_v, b.shl32(lane, b.constU32(3)));
        const lp_fast = b.loopBegin();
        const kf = b.loadVar(k_v, tu32);
        b.loopCond(lp_fast, b.uLt(kf, k_dim));
        const w_v4 = b.loadV4U32(b.addrU16(w_row, kf));
        const x0 = b.loadV4F32(b.addrF32(x_base, kf));
        const x1 = b.loadV4F32(b.addrF32(x_base, b.uadd(kf, b.constU32(4))));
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
        const xv = b.loadF32(b.addrF32(x_base, ks));
        b.storeVar(acc0_v, b.fma(wv, xv, b.loadVar(acc0_v, tf32)));
        b.loopContinue(lp_slow);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
        b.loopEnd(lp_slow);
    }
    b.ifEnd(fast_if);
    const total = reduceWave32(&b, b.fadd(b.loadVar(acc0_v, tf32), b.loadVar(acc1_v, tf32)));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), total);
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildGemvQ4(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const bi_base = b.loadSlot(3);
    const y_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);
    const k_words = b.shr32(k_dim, b.constU32(3));
    const n_groups = divByGroupSize(&b, k_dim, group_size);
    const w_row = b.addr2D(w_base, row, k_words, b.constU32(0), 2);
    const s_row = b.addr2D(s_base, row, n_groups, b.constU32(0), 1);
    const bi_row = b.addr2D(bi_base, row, n_groups, b.constU32(0), 1);
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);
    if (group_size >= 32 and (group_size % 32) == 0) {
        var fast_if = b.ifBegin(b.iEqual(b.and32(k_dim, b.constU32(31)), b.constU32(0)));
        {
            b.storeVar(k_v, b.shl32(lane, b.constU32(5)));
            const lp_fast = b.loopBegin();
            const kf = b.loadVar(k_v, tu32);
            b.loopCond(lp_fast, b.uLt(kf, k_dim));
            const w_v4 = b.loadV4U32(b.addrU32(w_row, b.shr32(kf, b.constU32(3))));
            const g_idx = divByGroupSize(&b, kf, group_size);
            const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);
            var xv: [8]u32 = undefined;
            inline for (0..8) |vi| {
                xv[vi] = b.loadV4F32(b.addrF32(x_base, b.uadd(kf, b.constU32(vi * 4))));
            }
            var dq = b.constF32(0.0);
            var sx = b.constF32(0.0);
            inline for (0..4) |wi| {
                const word = b.compositeExtract(tu32, w_v4, wi);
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
            const x0 = b.loadV4F32(b.addrF32(x_base, ks));
            const x1 = b.loadV4F32(b.addrF32(x_base, b.uadd(ks, b.constU32(4))));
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
        const x0 = b.loadV4F32(b.addrF32(x_base, ks));
        const x1 = b.loadV4F32(b.addrF32(x_base, b.uadd(ks, b.constU32(4))));
        const sx = b.fadd(sumV4(&b, x0), sumV4(&b, x1));
        const dq = dotQ4WordOnly(&b, word, x0, x1, b.constF32(0.0));
        b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));
        b.loopContinue(lp_s);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(256)));
        b.loopEnd(lp_s);
    }
    const total = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), total);
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildGemvQ8(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const bi_base = b.loadSlot(3);
    const y_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);
    const k_words = b.shr32(k_dim, b.constU32(2));
    const n_groups = divByGroupSize(&b, k_dim, group_size);
    const w_row = b.addr2D(w_base, row, k_words, b.constU32(0), 2);
    const s_row = b.addr2D(s_base, row, n_groups, b.constU32(0), 1);
    const bi_row = b.addr2D(bi_base, row, n_groups, b.constU32(0), 1);
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);
    if (group_size >= 16 and (group_size % 16) == 0) {
        var fast_if = b.ifBegin(b.iEqual(b.and32(k_dim, b.constU32(15)), b.constU32(0)));
        {
            b.storeVar(k_v, b.shl32(lane, b.constU32(4)));
            const lp_fast = b.loopBegin();
            const kf = b.loadVar(k_v, tu32);
            b.loopCond(lp_fast, b.uLt(kf, k_dim));
            const w_v4 = b.loadV4U32(b.addrU32(w_row, b.shr32(kf, b.constU32(2))));
            const g_idx = divByGroupSize(&b, kf, group_size);
            const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);
            var xv: [4]u32 = undefined;
            inline for (0..4) |vi| {
                xv[vi] = b.loadV4F32(b.addrF32(x_base, b.uadd(kf, b.constU32(vi * 4))));
            }
            var dq = b.constF32(0.0);
            var sx = b.constF32(0.0);
            inline for (0..4) |wi| {
                const word = b.compositeExtract(tu32, w_v4, wi);
                dq = dotQ8WordOnly(&b, word, xv[wi], dq);
                sx = b.fadd(sx, sumV4(&b, xv[wi]));
            }
            b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));
            b.loopContinue(lp_fast);
            b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(512)));
            b.loopEnd(lp_fast);
        }
        b.elseBegin(&fast_if);
        {
            b.storeVar(k_v, b.shl32(lane, b.constU32(2)));
            const lp_slow = b.loopBegin();
            const ks = b.loadVar(k_v, tu32);
            b.loopCond(lp_slow, b.uLt(ks, k_dim));
            const word = b.loadU32(b.addrU32(w_row, b.shr32(ks, b.constU32(2))));
            const g_idx = divByGroupSize(&b, ks, group_size);
            const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);
            const xv = b.loadV4F32(b.addrF32(x_base, ks));
            const sx = sumV4(&b, xv);
            const dq = dotQ8WordOnly(&b, word, xv, b.constF32(0.0));
            b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));
            b.loopContinue(lp_slow);
            b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(128)));
            b.loopEnd(lp_slow);
        }
        b.ifEnd(fast_if);
    } else {
        b.storeVar(k_v, b.shl32(lane, b.constU32(2)));
        const lp_s = b.loopBegin();
        const ks = b.loadVar(k_v, tu32);
        b.loopCond(lp_s, b.uLt(ks, k_dim));
        const word = b.loadU32(b.addrU32(w_row, b.shr32(ks, b.constU32(2))));
        const g_idx = divByGroupSize(&b, ks, group_size);
        const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
        const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);
        const xv = b.loadV4F32(b.addrF32(x_base, ks));
        const sx = sumV4(&b, xv);
        const dq = dotQ8WordOnly(&b, word, xv, b.constF32(0.0));
        b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));
        b.loopContinue(lp_s);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(128)));
        b.loopEnd(lp_s);
    }
    const total = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), total);
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildGemmQ4(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const bi_base = b.loadSlot(3);
    const y_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const m_dim = b.loadSlotU32Lo(6);
    const lane = b.localIdX();
    const n_row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const m0 = b.shl32(b.workgroupIdY(), b.constU32(2));
    const oob = b.ifBegin(b.logicalOr(b.uGe(n_row, n_dim), b.uGe(m0, m_dim)));
    b.ret();
    b.ifEnd(oob);
    const m_last = b.usub(m_dim, b.constU32(1));
    var x_rows: [4]u32 = undefined;
    inline for (0..4) |r| {
        const mr = b.uMin(tu32, b.uadd(m0, b.constU32(r)), m_last);
        x_rows[r] = b.addr2D(x_base, mr, k_dim, b.constU32(0), 2);
    }
    const k_words = b.shr32(k_dim, b.constU32(3));
    const n_groups = divByGroupSize(&b, k_dim, group_size);
    const w_row = b.addr2D(w_base, n_row, k_words, b.constU32(0), 2);
    const s_row = b.addr2D(s_base, n_row, n_groups, b.constU32(0), 1);
    const bi_row = b.addr2D(bi_base, n_row, n_groups, b.constU32(0), 1);
    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |r| {
        acc_vars[r] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, k_dim));
    const word = b.loadU32(b.addrU32(w_row, b.shr32(k, b.constU32(3))));
    const g_idx = divByGroupSize(&b, k, group_size);
    const sc = loadScaleOrBias(&b, b.addrU16(s_row, g_idx), scale_is_bf16);
    const bi = loadScaleOrBias(&b, b.addrU16(bi_row, g_idx), scale_is_bf16);
    var w_deq: [8]u32 = undefined;
    inline for (0..8) |i| {
        w_deq[i] = b.fma(extractNibbleF32(&b, word, i), sc, bi);
    }
    const k_plus4 = b.uadd(k, b.constU32(4));
    inline for (0..4) |r| {
        const x0 = b.loadV4F32(b.addrF32(x_rows[r], k));
        const x1 = b.loadV4F32(b.addrF32(x_rows[r], k_plus4));
        var ac = b.loadVar(acc_vars[r], tf32);
        inline for (0..4) |i| {
            ac = b.fma(b.compositeExtract(tf32, x0, i), w_deq[i], ac);
        }
        inline for (0..4) |i| {
            ac = b.fma(b.compositeExtract(tf32, x1, i), w_deq[i + 4], ac);
        }
        b.storeVar(acc_vars[r], ac);
    }
    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(256)));
    b.loopEnd(lp);
    var sums: [4]u32 = undefined;
    inline for (0..4) |r| {
        sums[r] = reduceWave32(&b, b.loadVar(acc_vars[r], tf32));
    }
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..4) |r| {
        const mr = b.uadd(m0, b.constU32(r));
        const in_m = b.ifBegin(b.uLt(mr, m_dim));
        b.storeF32(b.addr2D(y_base, mr, n_dim, n_row, 2), sums[r]);
        b.ifEnd(in_m);
    }
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildQ4DequantF16(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    var b = spv.Builder.init(a, DEQUANT_WG_SIZE, 1, 1);
    defer b.deinit();
    const tf16 = b.typeF16();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const w_base = b.loadSlot(0);
    const s_base = b.loadSlot(1);
    const bi_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const k_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);
    const transpose_flag = b.loadSlotU32Lo(5);
    const k_words = b.shr32(k_dim, b.constU32(3));
    const total_words = b.umul(n_dim, k_words);
    const tid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(tid, total_words));
    b.ret();
    b.ifEnd(oob);
    const row = b.udiv32(tid, k_words);
    const word_col = b.umod32(tid, k_words);
    const k0 = b.shl32(word_col, b.constU32(3));
    const n_groups = divByGroupSize(&b, k_dim, group_size);
    const g_idx = divByGroupSize(&b, k0, group_size);
    const word = b.loadU32(b.addr2D(w_base, row, k_words, word_col, 2));
    const sc = loadScaleOrBias(&b, b.addr2D(s_base, row, n_groups, g_idx, 1), scale_is_bf16);
    const bi = loadScaleOrBias(&b, b.addr2D(bi_base, row, n_groups, g_idx, 1), scale_is_bf16);
    var vals: [8]u32 = undefined;
    inline for (0..8) |i| {
        vals[i] = b.fma(extractNibbleF32(&b, word, i), sc, bi);
    }
    var tr_if = b.ifBegin(b.iEqual(transpose_flag, b.constU32(0)));
    const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ vals[0], vals[1] }));
    const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ vals[2], vals[3] }));
    const p2 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ vals[4], vals[5] }));
    const p3 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ vals[6], vals[7] }));
    const packed_v4 = b.compositeConstruct(tv4u32, &.{ p0, p1, p2, p3 });
    b.storeV4U32(b.addr2D(out_base, row, k_dim, k0, 1), packed_v4);
    b.elseBegin(&tr_if);
    inline for (0..8) |i| {
        const ki = b.uadd(k0, b.constU32(i));
        b.storeF16(b.addr2D(out_base, ki, n_dim, row, 1), b.fConvert(tf16, vals[i]));
    }
    b.ifEnd(tr_if);
    return try b.finish();
}

pub fn emitTailLoad8Elem(b: *spv.Builder, comptime is_bf16_native: bool, src_base: u32, row_in_bounds: u32, row: u32, stride: u32, col0: u32, col_limit: u32, lds_arr: u32, lds_base: u32, tmp_elem: u32) void {
    const elem_ty = if (is_bf16_native) b.typeBf16() else b.typeF16();
    const zero_v = if (is_bf16_native) b.constNull(elem_ty) else b.constF16Bits(0);
    inline for (0..8) |i| {
        const col = if (i == 0) col0 else b.uadd(col0, b.constU32(i));
        b.storeVar(tmp_elem, zero_v);
        const ok = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(col, col_limit)));
        const loaded = if (is_bf16_native)
            b.bitcast(elem_ty, b.loadU16(b.addr2D(src_base, row, stride, col, 1)))
        else
            b.loadF16(b.addr2D(src_base, row, stride, col, 1));
        b.storeVar(tmp_elem, loaded);
        b.ifEnd(ok);
        const dst_idx = if (i == 0) lds_base else b.uadd(lds_base, b.constU32(i));
        b.storeWorkgroup(lds_arr, dst_idx, b.loadVar(tmp_elem, elem_ty));
    }
}

pub fn emitTailLoad8Bf16ToF16(b: *spv.Builder, src_base: u32, row_in_bounds: u32, row: u32, stride: u32, col0: u32, col_limit: u32, lds_arr: u32, lds_base: u32, tmp_f16: u32) void {
    const tf16 = b.typeF16();
    inline for (0..8) |i| {
        const col = if (i == 0) col0 else b.uadd(col0, b.constU32(i));
        b.storeVar(tmp_f16, b.constF16Bits(0));
        const ok = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(col, col_limit)));
        b.storeVar(tmp_f16, b.fConvert(tf16, b.loadBf16AsF32(b.addr2D(src_base, row, stride, col, 1))));
        b.ifEnd(ok);
        const dst_idx = if (i == 0) lds_base else b.uadd(lds_base, b.constU32(i));
        b.storeWorkgroup(lds_arr, dst_idx, b.loadVar(tmp_f16, tf16));
    }
}

pub fn emitZero8F16Lds(b: *spv.Builder, lds_arr: u32, lds_base: u32) void {
    inline for (0..8) |i| {
        const dst_idx = if (i == 0) lds_base else b.uadd(lds_base, b.constU32(i));
        b.storeWorkgroup(lds_arr, dst_idx, b.constF16Bits(0));
    }
}
