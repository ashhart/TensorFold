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

const WmmaBMode = enum { f16_nn, f16_nt, bf16_nt, bf16_native_nt, q4_nt, q8_nt };

// 32-lane butterfly reduction valid in both wave32 and wave64
fn reduceWave32(b: *spv.Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(16)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(8)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(4)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(2)));
    s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(1)));
    return s;
}

fn loadScaleOrBias(b: *spv.Builder, addr_u64: u32, is_bf16: bool) u32 {
    return if (is_bf16) b.loadBf16AsF32(addr_u64) else b.loadF16AsF32(addr_u64);
}

fn divByGroupSize(b: *spv.Builder, x: u32, group_size: u32) u32 {
    if (group_size > 0 and std.math.isPowerOfTwo(group_size)) {
        const shift: u32 = @ctz(group_size);
        return b.shr32(x, b.constU32(shift));
    }
    return b.udiv32(x, b.constU32(group_size));
}

fn extractNibbleF32(b: *spv.Builder, word: u32, nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
    return b.uToF(b.typeF32(), q);
}

fn extractByteF32(b: *spv.Builder, word: u32, byte_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (byte_idx == 0)
        b.and32(word, b.constU32(0xFF))
    else if (byte_idx == 3)
        b.shr32(word, b.constU32(24))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(byte_idx * 8), b.constU32(8));
    return b.uToF(b.typeF32(), q);
}

fn sumV4(b: *spv.Builder, v: u32) u32 {
    const tf32 = b.typeF32();
    const s01 = b.fadd(b.compositeExtract(tf32, v, 0), b.compositeExtract(tf32, v, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, v, 2), b.compositeExtract(tf32, v, 3));
    return b.fadd(s01, s23);
}

fn dotQ4WordOnly(b: *spv.Builder, word: u32, x0_v4: u32, x1_v4: u32, dot_q_in: u32) u32 {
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

fn dotQ8WordOnly(b: *spv.Builder, word: u32, x_v4: u32, dot_q_in: u32) u32 {
    const tf32 = b.typeF32();
    var dq = dot_q_in;
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x_v4, i);
        dq = b.fma(xv, extractByteF32(b, word, i), dq);
    }
    return dq;
}

// 1. FP16 GEMV (1 row/wave32, 4 rows/WG): grid=(ceil(N/4), 1, 1), local=(32, 4, 1)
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

// 2. BF16 GEMV (1 row/wave32, 4 rows/WG): grid=(ceil(N/4), 1, 1), local=(32, 4, 1)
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

// 3. MLX Q4 affine GEMV (1 row/wave32, v4u32 + 8x v4f32 burst X for max LPDDR5X MLP): grid=(ceil(N/4), 1, 1), local=(32, 4, 1)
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

// 4. MLX Q8 affine GEMV (1 row/wave32, v4u32 + 4x v4f32 burst X): grid=(ceil(N/4), 1, 1), local=(32, 4, 1)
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

// 5. Batched Q4 affine GEMM (4 M-rows x 4 N-rows per WG): grid=(ceil(N/4), ceil(M/4), 1), local=(32, 4, 1)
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

// 6. Fast Q4 [N,K] -> FP16 [N,K] or transposed [K,N] dequantizer: grid=(ceil(N*(K/8)/256), 1, 1), local=(256, 1, 1)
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

// Unrolled runtime tail loader for 8 f16 or native bf16 elements into LDS
fn emitTailLoad8Elem(b: *spv.Builder, comptime is_bf16_native: bool, src_base: u32, row_in_bounds: u32, row: u32, stride: u32, col0: u32, col_limit: u32, lds_arr: u32, lds_base: u32, tmp_elem: u32) void {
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

// Unrolled runtime tail loader for 8 bf16 elements converted to f16 into LDS
fn emitTailLoad8Bf16ToF16(b: *spv.Builder, src_base: u32, row_in_bounds: u32, row: u32, stride: u32, col0: u32, col_limit: u32, lds_arr: u32, lds_base: u32, tmp_f16: u32) void {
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

fn emitZero8F16Lds(b: *spv.Builder, lds_arr: u32, lds_base: u32) void {
    inline for (0..8) |i| {
        const dst_idx = if (i == 0) lds_base else b.uadd(lds_base, b.constU32(i));
        b.storeWorkgroup(lds_arr, dst_idx, b.constF16Bits(0));
    }
}

// High-throughput 4-wave32 K_TILE=32 2x2-accumulator WMMA 16x16x16 GEMM (8 WMMAs per barrier, zero LDS transpose)
fn emitWmmaGemm(a: std.mem.Allocator, comptime mode: WmmaBMode, group_size: u32, scale_is_bf16: bool) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const is_bf16_native = (mode == .bf16_native_nt);
    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const elem_ty = if (is_bf16_native) b.typeBf16() else b.typeF16();
    const vec2_ty = if (is_bf16_native) b.typeV2Bf16() else b.typeV2F16();

    const sa_stride: u32 = 40;
    const sb_stride: u32 = if (mode == .f16_nn) 72 else 40;
    const sb_elems: u32 = if (mode == .f16_nn) 32 * sb_stride else 64 * sb_stride;
    const shared_a = b.declareWorkgroupArray(elem_ty, 64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(elem_ty, sb_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const is_quant = (mode == .q4_nt or mode == .q8_nt);
    const a_base = b.loadSlot(0);
    const b_base = b.loadSlot(1);
    const s_base = if (is_quant) b.loadSlot(2) else 0;
    const bi_base = if (is_quant) b.loadSlot(3) else 0;
    const c_base = b.loadSlot(if (is_quant) 4 else 2);
    const m_dim = b.loadSlotU32Lo(if (is_quant) 5 else 3);
    const n_dim = b.loadSlotU32Hi(if (is_quant) 5 else 3);
    const k_dim = b.loadSlotU32Lo(if (is_quant) 6 else 4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const a_aligned16 = b.iEqual(b.bitAnd(tu64, a_base, b.constU64(15)), b.constU64(0));
    const b_aligned16 = b.iEqual(b.bitAnd(tu64, b_base, b.constU64(15)), b.constU64(0));
    const n_aligned8 = if (mode == .f16_nn) b.iEqual(b.and32(n_dim, b.constU32(7)), b.constU32(0)) else 0;
    const k_words = if (mode == .q4_nt) b.shr32(k_dim, b.constU32(3)) else if (mode == .q8_nt) b.shr32(k_dim, b.constU32(2)) else 0;
    const n_groups = if (is_quant) divByGroupSize(&b, k_dim, group_size) else 0;

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc00_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc01_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc10_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc11_v = b.declVarInit(mat_c_ty, zero_mat);

    const tmp_elem = b.declVar(elem_ty);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative load A tile [64, 32] into shared_a[64][40]
    const row_base_a = b.shr32(tid, b.constU32(2));
    const col_a = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_gk0 = b.uadd(kt, col_a);
    const k_vec_ok = b.logicalAnd(k_aligned8, b.uLe(b.uadd(a_gk0, b.constU32(8)), k_dim));
    const a_k_ok = b.logicalAnd(a_aligned16, k_vec_ok);
    const b_k_ok = b.logicalAnd(b_aligned16, k_vec_ok);

    inline for (0..2) |p| {
        const lr = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
        const gm = b.uadd(wg_m0, lr);
        const lds_base = b.uadd(b.umul(lr, b.constU32(sa_stride)), col_a);
        const gm_ok = b.uLt(gm, m_dim);
        var a_if = b.ifBegin(b.logicalAnd(gm_ok, a_k_ok));
        const av = b.loadV4U32(b.addr2D(a_base, gm, k_dim, a_gk0, 1));
        inline for (0..4) |wi| {
            const pair = b.bitcast(vec2_ty, b.compositeExtract(tu32, av, wi));
            b.storeWorkgroup(shared_a, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(elem_ty, pair, 0));
            b.storeWorkgroup(shared_a, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(elem_ty, pair, 1));
        }
        b.elseBegin(&a_if);
        emitTailLoad8Elem(&b, is_bf16_native, a_base, gm_ok, gm, k_dim, a_gk0, k_dim, shared_a, lds_base, tmp_elem);
        b.ifEnd(a_if);
    }

    // Cooperative load B tile into shared_b with zero LDS transpose
    if (mode == .f16_nn) {
        const bk_base = b.shr32(tid, b.constU32(3));
        const bn_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
        const b_gn0 = b.uadd(wg_n0, bn_col);
        const b_n_ok = b.logicalAnd(b_aligned16, b.logicalAnd(n_aligned8, b.uLe(b.uadd(b_gn0, b.constU32(8)), n_dim)));

        inline for (0..2) |p| {
            const lk = if (p == 0) bk_base else b.uadd(bk_base, b.constU32(16));
            const gk = b.uadd(kt, lk);
            const lds_base = b.uadd(b.umul(lk, b.constU32(sb_stride)), bn_col);
            const gk_ok = b.uLt(gk, k_dim);
            var b_if = b.ifBegin(b.logicalAnd(gk_ok, b_n_ok));
            const bv = b.loadV4U32(b.addr2D(b_base, gk, n_dim, b_gn0, 1));
            inline for (0..4) |wi| {
                const pair = b.bitcast(vec2_ty, b.compositeExtract(tu32, bv, wi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(elem_ty, pair, 0));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(elem_ty, pair, 1));
            }
            b.elseBegin(&b_if);
            emitTailLoad8Elem(&b, false, b_base, gk_ok, gk, n_dim, b_gn0, n_dim, shared_b, lds_base, tmp_elem);
            b.ifEnd(b_if);
        }
    } else if (mode == .f16_nt or mode == .bf16_native_nt) {
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            const gn_ok = b.uLt(gn, n_dim);
            var b_if = b.ifBegin(b.logicalAnd(gn_ok, b_k_ok));
            const bv = b.loadV4U32(b.addr2D(b_base, gn, k_dim, a_gk0, 1));
            inline for (0..4) |wi| {
                const pair = b.bitcast(vec2_ty, b.compositeExtract(tu32, bv, wi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(elem_ty, pair, 0));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(elem_ty, pair, 1));
            }
            b.elseBegin(&b_if);
            emitTailLoad8Elem(&b, is_bf16_native, b_base, gn_ok, gn, k_dim, a_gk0, k_dim, shared_b, lds_base, tmp_elem);
            b.ifEnd(b_if);
        }
    } else if (mode == .bf16_nt) {
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            const gn_ok = b.uLt(gn, n_dim);
            var b_if = b.ifBegin(b.logicalAnd(gn_ok, b_k_ok));
            const bv = b.loadV4U32(b.addr2D(b_base, gn, k_dim, a_gk0, 1));
            inline for (0..4) |wi| {
                const w = b.compositeExtract(tu32, bv, wi);
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2)), b.fConvert(elem_ty, b.bf16FromU32Lo(w)));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.fConvert(elem_ty, b.bf16FromU32Hi(w)));
            }
            b.elseBegin(&b_if);
            emitTailLoad8Bf16ToF16(&b, b_base, gn_ok, gn, k_dim, a_gk0, k_dim, shared_b, lds_base, tmp_elem);
            b.ifEnd(b_if);
        }
    } else if (mode == .q4_nt) {
        const w_col = b.shr32(a_gk0, b.constU32(3));
        const g_idx = divByGroupSize(&b, a_gk0, group_size);
        const k_ok = b.uLt(a_gk0, k_dim);
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            var b_if = b.ifBegin(b.logicalAnd(b.uLt(gn, n_dim), k_ok));
            const word = b.loadU32(b.addr2D(b_base, gn, k_words, w_col, 2));
            const sc = loadScaleOrBias(&b, b.addr2D(s_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addr2D(bi_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            inline for (0..8) |i| {
                const v = b.fConvert(elem_ty, b.fma(extractNibbleF32(&b, word, i), sc, bi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(i)), v);
            }
            b.elseBegin(&b_if);
            emitZero8F16Lds(&b, shared_b, lds_base);
            b.ifEnd(b_if);
        }
    } else if (mode == .q8_nt) {
        const w_col = b.shr32(a_gk0, b.constU32(2));
        const g_idx = divByGroupSize(&b, a_gk0, group_size);
        const k_ok = b.uLt(a_gk0, k_dim);
        inline for (0..2) |p| {
            const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
            const gn = b.uadd(wg_n0, ln);
            const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
            var b_if = b.ifBegin(b.logicalAnd(b.uLt(gn, n_dim), k_ok));
            const w0 = b.loadU32(b.addr2D(b_base, gn, k_words, w_col, 2));
            const w1 = b.loadU32(b.addr2D(b_base, gn, k_words, b.uadd(w_col, b.constU32(1)), 2));
            const sc = loadScaleOrBias(&b, b.addr2D(s_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addr2D(bi_base, gn, n_groups, g_idx, 1), scale_is_bf16);
            inline for (0..4) |i| {
                const v0 = b.fConvert(elem_ty, b.fma(extractByteF32(&b, w0, i), sc, bi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(i)), v0);
                const v1 = b.fConvert(elem_ty, b.fma(extractByteF32(&b, w1, i), sc, bi));
                b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(i + 4)), v1);
            }
            b.elseBegin(&b_if);
            emitZero8F16Lds(&b, shared_b, lds_base);
            b.ifEnd(b_if);
        }
    }

    b.workgroupBarrier();

    // Two 16x16x16 WMMA K-steps per barrier (8 WMMAs/barrier per wave)
    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b_layout: u32 = if (mode == .f16_nn) spv.CoopMatLayout.row_major else spv.CoopMatLayout.col_major;

    inline for (0..2) |ks| {
        const k_off: u32 = ks * 16;
        const a0_idx = if (k_off == 0) a0_row else b.uadd(a0_row, b.constU32(k_off));
        const a1_idx = if (k_off == 0) a1_row else b.uadd(a1_row, b.constU32(k_off));
        const b0_idx = if (mode == .f16_nn)
            (if (k_off == 0) wn_off else b.uadd(wn_off, b.constU32(k_off * sb_stride)))
        else
            b.uadd(b.umul(wn_off, b.constU32(sb_stride)), b.constU32(k_off));
        const b1_idx = if (mode == .f16_nn)
            b.uadd(b0_idx, b.constU32(16))
        else
            b.uadd(b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride)), b.constU32(k_off));

        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b0_idx), b.constU32(sb_stride), b_layout);
        b.storeVar(acc00_v, b.coopMatMulAdd(mat_c_ty, ma0, mb0, b.loadVar(acc00_v, mat_c_ty), spv.CoopMatOperands.none));

        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b1_idx), b.constU32(sb_stride), b_layout);
        b.storeVar(acc01_v, b.coopMatMulAdd(mat_c_ty, ma0, mb1, b.loadVar(acc01_v, mat_c_ty), spv.CoopMatOperands.none));

        const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        b.storeVar(acc11_v, b.coopMatMulAdd(mat_c_ty, ma1, mb1, b.loadVar(acc11_v, mat_c_ty), spv.CoopMatOperands.none));
        b.storeVar(acc10_v, b.coopMatMulAdd(mat_c_ty, ma1, mb0, b.loadVar(acc10_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    // Compact 4-tile bounds-checked LDS epilogue
    const ep_lane = b.localIdX();
    const ep_wave = b.localIdY();
    const ep_wm = b.shl32(b.shr32(ep_wave, b.constU32(1)), b.constU32(5));
    const ep_wn = b.shl32(b.and32(ep_wave, b.constU32(1)), b.constU32(5));
    const c_lds_base = b.shl32(ep_wave, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const tile_accs = [4]u32{ acc00_v, acc01_v, acc10_v, acc11_v };
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(tile_accs[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();
        const base_m = b.uadd(b.uadd(wg_m0, ep_wm), b.constU32(tile_dm[ti]));
        const base_n = b.uadd(b.uadd(wg_n0, ep_wn), b.constU32(tile_dn[ti]));

        b.storeVar(tail_i, b.constU32(0));
        const lp_ep = b.loopBegin();
        const s = b.loadVar(tail_i, tu32);
        b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
        const elem = b.uadd(b.shl32(s, b.constU32(5)), ep_lane);
        const gm = b.uadd(base_m, b.shr32(elem, b.constU32(4)));
        const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
        b.storeF32(b.addr2D(c_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
        b.ifEnd(in_c);
        b.loopContinue(lp_ep);
        b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);

        if (ti < 3) b.workgroupBarrier();
    }

    return try b.finish();
}

// 7a. Hardware WMMA FP16 NN GEMM: C[M,N] = A[M,K] * B[K,N], grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1)
pub fn buildGemmWmmaF16NN(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .f16_nn, 0, false);
}

// 7b. Hardware WMMA FP16 NT GEMM: C[M,N] = A[M,K] * B[N,K]^T, grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1)
pub fn buildGemmWmmaF16NT(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .f16_nt, 0, false);
}

// 7c. Hardware WMMA FP16 GEMM default alias to NT (B is [N,K])
pub fn buildGemmWmmaF16(a: std.mem.Allocator) ![]u32 {
    return buildGemmWmmaF16NT(a);
}

// 7d. Fused Q4 -> FP16 -> Hardware WMMA GEMM (zero temp FP16 buffer): grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1)
pub fn buildGemmWmmaQ4(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    return emitWmmaGemm(a, .q4_nt, group_size, scale_is_bf16);
}

// 7e. Fused Q8 -> FP16 -> Hardware WMMA GEMM (zero temp FP16 buffer): grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1)
pub fn buildGemmWmmaQ8(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    return emitWmmaGemm(a, .q8_nt, group_size, scale_is_bf16);
}

// 7e. Fused BF16 -> FP16 -> Hardware WMMA GEMM fallback (for GPUs without BFloat16CooperativeMatrixKHR)
pub fn buildGemmWmmaBf16(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .bf16_nt, 0, false);
}

// 7f. Native VK_KHR_shader_bfloat16 16x16x16 BF16xBF16->F32 Hardware WMMA GEMM: grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1)
pub fn buildGemmWmmaBf16Native(a: std.mem.Allocator) ![]u32 {
    return emitWmmaGemm(a, .bf16_native_nt, 0, false);
}

// 8. Universal non-WMMA 64x64 tiled FP16 GEMM fallback: grid=(ceil(N/64), ceil(M/64), 1), local=(16, 16, 1)
pub fn buildGemmSimdF16(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 16, 16, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sa_stride: u32 = 17;
    const sb_stride: u32 = 65;
    const shared_a = b.declareWorkgroupArray(tf32, 64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf32, 16 * sb_stride);

    const a_base = b.loadSlot(0);
    const b_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const flags = b.loadSlotU32Hi(4);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(4)), lx);
    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const b_is_trans = b.iNotEqual(b.and32(flags, b.constU32(1)), b.constU32(0));

    var acc: [4][4]u32 = undefined;
    inline for (0..4) |r| {
        inline for (0..4) |c| {
            acc[r][c] = b.declVarInit(tf32, b.constF32(0.0));
        }
    }

    const a_lr = b.shr32(tid, b.constU32(2));
    const a_lk0 = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(2));
    const a_gm = b.uadd(wg_m0, a_lr);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_lk0);

    const b_lk = b.shr32(tid, b.constU32(4));
    const b_ln0 = b.shl32(b.and32(tid, b.constU32(15)), b.constU32(2));
    const b_gn0 = b.uadd(wg_n0, b_ln0);
    const b_lds_base = b.uadd(b.umul(b_lk, b.constU32(sb_stride)), b_ln0);

    const bt_ln = b.shr32(tid, b.constU32(2));
    const bt_lk0 = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(2));
    const bt_gn = b.uadd(wg_n0, bt_ln);

    const th_m0 = b.shl32(ly, b.constU32(2));
    const th_n0 = b.shl32(lx, b.constU32(2));
    const tmp_f32 = b.declVar(tf32);

    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    inline for (0..4) |i| {
        const gk = b.uadd(b.uadd(kt, a_lk0), b.constU32(i));
        b.storeVar(tmp_f32, b.constF32(0.0));
        const in_a = b.ifBegin(b.logicalAnd(b.uLt(a_gm, m_dim), b.uLt(gk, k_dim)));
        b.storeVar(tmp_f32, b.loadF16AsF32(b.addr2D(a_base, a_gm, k_dim, gk, 1)));
        b.ifEnd(in_a);
        b.storeWorkgroup(shared_a, b.uadd(a_lds_base, b.constU32(i)), b.loadVar(tmp_f32, tf32));
    }

    var bt_if = b.ifBegin(b_is_trans);
    inline for (0..4) |i| {
        const gk = b.uadd(b.uadd(kt, bt_lk0), b.constU32(i));
        b.storeVar(tmp_f32, b.constF32(0.0));
        const in_bt = b.ifBegin(b.logicalAnd(b.uLt(bt_gn, n_dim), b.uLt(gk, k_dim)));
        b.storeVar(tmp_f32, b.loadF16AsF32(b.addr2D(b_base, bt_gn, k_dim, gk, 1)));
        b.ifEnd(in_bt);
        const rr = b.uadd(bt_lk0, b.constU32(i));
        b.storeWorkgroup(shared_b, b.uadd(b.umul(rr, b.constU32(sb_stride)), bt_ln), b.loadVar(tmp_f32, tf32));
    }
    b.elseBegin(&bt_if);
    const b_gk = b.uadd(kt, b_lk);
    inline for (0..4) |i| {
        const gn = b.uadd(b_gn0, b.constU32(i));
        b.storeVar(tmp_f32, b.constF32(0.0));
        const in_b = b.ifBegin(b.logicalAnd(b.uLt(b_gk, k_dim), b.uLt(gn, n_dim)));
        b.storeVar(tmp_f32, b.loadF16AsF32(b.addr2D(b_base, b_gk, n_dim, gn, 1)));
        b.ifEnd(in_b);
        b.storeWorkgroup(shared_b, b.uadd(b_lds_base, b.constU32(i)), b.loadVar(tmp_f32, tf32));
    }
    b.ifEnd(bt_if);

    b.workgroupBarrier();

    const kk_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const kk = b.loadVar(kk_v, tu32);
    b.loopCond(lp_k, b.uLt(kk, b.constU32(16)));

    var av: [4]u32 = undefined;
    var bv: [4]u32 = undefined;
    inline for (0..4) |r| {
        const ar = b.uadd(th_m0, b.constU32(r));
        av[r] = b.loadWorkgroup(shared_a, b.uadd(b.umul(ar, b.constU32(sa_stride)), kk));
    }
    const b_row_off = b.umul(kk, b.constU32(sb_stride));
    inline for (0..4) |c| {
        const bc = b.uadd(th_n0, b.constU32(c));
        bv[c] = b.loadWorkgroup(shared_b, b.uadd(b_row_off, bc));
    }
    inline for (0..4) |r| {
        inline for (0..4) |c| {
            const cur = b.loadVar(acc[r][c], tf32);
            b.storeVar(acc[r][c], b.fma(av[r], bv[c], cur));
        }
    }

    b.loopContinue(lp_k);
    b.storeVar(kk_v, b.uadd(b.loadVar(kk_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(16)));
    b.loopEnd(lp);

    inline for (0..4) |r| {
        const gm = b.uadd(b.uadd(wg_m0, th_m0), b.constU32(r));
        inline for (0..4) |c| {
            const gn = b.uadd(b.uadd(wg_n0, th_n0), b.constU32(c));
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
            b.storeF32(b.addr2D(c_base, gm, n_dim, gn, 2), b.loadVar(acc[r][c], tf32));
            b.ifEnd(in_c);
        }
    }

    return try b.finish();
}

// 9. Orthonormal 128-point FWHT in LDS (1/sqrt(128) scaled): grid=(num_blocks, 1, 1), local=(64, 1, 1)
pub fn buildFwht128(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const lds = b.declareWorkgroupArray(tf32, FWHT_BLOCK_SIZE);

    const x_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const num_blocks = b.loadSlotU32Lo(2);

    const blk = b.workgroupIdX();
    const oob = b.ifBegin(b.uGe(blk, num_blocks));
    b.ret();
    b.ifEnd(oob);

    const tid = b.localIdX();
    const tid64 = b.uadd(tid, b.constU32(64));
    const blk_off = b.shl32(blk, b.constU32(7));

    b.storeWorkgroup(lds, tid, b.loadF32(b.addrF32(x_base, b.uadd(blk_off, tid))));
    b.storeWorkgroup(lds, tid64, b.loadF32(b.addrF32(x_base, b.uadd(blk_off, tid64))));
    b.workgroupBarrier();

    inline for (0..7) |stage| {
        const stride: u32 = @as(u32, 1) << stage;
        const mask: u32 = stride - 1;
        const block_idx = if (stage == 0) tid else b.shr32(tid, b.constU32(stage));
        const off = if (stage == 0) b.constU32(0) else b.and32(tid, b.constU32(mask));
        const idx0 = b.uadd(b.shl32(block_idx, b.constU32(stage + 1)), off);
        const idx1 = b.uadd(idx0, b.constU32(stride));
        const u = b.loadWorkgroup(lds, idx0);
        const v = b.loadWorkgroup(lds, idx1);
        b.storeWorkgroup(lds, idx0, b.fadd(u, v));
        b.storeWorkgroup(lds, idx1, b.fsub(u, v));
        b.workgroupBarrier();
    }

    const inv_sqrt_128 = b.constF32(0.08838834764831845);
    const y0 = b.fmul(b.loadWorkgroup(lds, tid), inv_sqrt_128);
    const y1 = b.fmul(b.loadWorkgroup(lds, tid64), inv_sqrt_128);
    b.storeF32(b.addrF32(out_base, b.uadd(blk_off, tid)), y0);
    b.storeF32(b.addrF32(out_base, b.uadd(blk_off, tid64)), y1);

    return try b.finish();
}

fn extractTfq3Bit(b: *spv.Builder, w0: u32, w1: u32, w2: u32, comptime i: u32) u32 {
    const tu32 = b.typeU32();
    const bit_pos: u32 = i * 3;
    const q_u32 = if (i < 10)
        (if (i == 0) b.and32(w0, b.constU32(7)) else b.bitFieldUExtract(tu32, w0, b.constU32(bit_pos), b.constU32(3)))
    else if (i == 10)
        b.or32(b.shr32(w0, b.constU32(30)), b.shl32(b.and32(w1, b.constU32(1)), b.constU32(2)))
    else if (i < 21)
        b.bitFieldUExtract(tu32, w1, b.constU32(bit_pos - 32), b.constU32(3))
    else if (i == 21)
        b.or32(b.shr32(w1, b.constU32(31)), b.shl32(b.and32(w2, b.constU32(3)), b.constU32(1)))
    else if (i == 31)
        b.shr32(w2, b.constU32(29))
    else
        b.bitFieldUExtract(tu32, w2, b.constU32(bit_pos - 64), b.constU32(3));
    return b.uToF(b.typeF32(), q_u32);
}

// 10. Native 3-bit packed block GEMV (1 row/wave32, 8x v4f32 burst X): grid=(ceil(N/4), 1, 1), local=(32, 4, 1)
pub fn buildGemvTfq3(a: std.mem.Allocator) ![]u32 {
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

    const n_blocks = b.shr32(k_dim, b.constU32(5));
    const row_words = b.umul(n_blocks, b.constU32(3));
    const w_row = b.addr2D(w_base, row, row_words, b.constU32(0), 2);
    const s_row = b.addr2D(s_base, row, n_blocks, b.constU32(0), 1);
    const bi_row = b.addr2D(bi_base, row, n_blocks, b.constU32(0), 1);

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const bi_v = b.declVarInit(tu32, lane);

    const lp = b.loopBegin();
    const b_idx = b.loadVar(bi_v, tu32);
    b.loopCond(lp, b.uLt(b_idx, n_blocks));

    const w_off = b.umul(b_idx, b.constU32(3));
    const w0 = b.loadU32(b.addrU32(w_row, w_off));
    const w1 = b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(1))));
    const w2 = b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(2))));
    const sc = b.loadF16AsF32(b.addrF16(s_row, b_idx));
    const bi = b.loadF16AsF32(b.addrF16(bi_row, b_idx));

    const k0 = b.shl32(b_idx, b.constU32(5));
    var xv: [8]u32 = undefined;
    inline for (0..8) |vi| {
        xv[vi] = b.loadV4F32(b.addrF32(x_base, b.uadd(k0, b.constU32(vi * 4))));
    }

    var dq = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..8) |vi| {
        sx = b.fadd(sx, sumV4(&b, xv[vi]));
        inline for (0..4) |ci| {
            const elem_i = vi * 4 + ci;
            const xe = b.compositeExtract(tf32, xv[vi], ci);
            dq = b.fma(xe, extractTfq3Bit(&b, w0, w1, w2, elem_i), dq);
        }
    }

    b.storeVar(acc_v, b.fma(sc, dq, b.fma(bi, sx, b.loadVar(acc_v, tf32))));

    b.loopContinue(lp);
    b.storeVar(bi_v, b.uadd(b.loadVar(bi_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    const total = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), total);
    b.ifEnd(is_l0);

    return try b.finish();
}

test "validate all math kernels spirv modules" {
    const a = std.testing.allocator;

    const k1 = try buildGemvF16(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildGemvBf16(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    inline for (.{ 32, 64, 128 }) |gs| {
        inline for (.{ false, true }) |is_bf16| {
            const k3 = try buildGemvQ4(a, gs, is_bf16);
            defer a.free(k3);
            try spv.validateModule(k3);

            const k4 = try buildGemvQ8(a, gs, is_bf16);
            defer a.free(k4);
            try spv.validateModule(k4);

            const k5 = try buildGemmQ4(a, gs, is_bf16);
            defer a.free(k5);
            try spv.validateModule(k5);

            const k6 = try buildQ4DequantF16(a, gs, is_bf16);
            defer a.free(k6);
            try spv.validateModule(k6);

            const kwq = try buildGemmWmmaQ4(a, gs, is_bf16);
            defer a.free(kwq);
            try spv.validateModule(kwq);

            const kwq8 = try buildGemmWmmaQ8(a, gs, is_bf16);
            defer a.free(kwq8);
            try spv.validateModule(kwq8);
        }
    }

    const k7a = try buildGemmWmmaF16NN(a);
    defer a.free(k7a);
    try spv.validateModule(k7a);

    const k7b = try buildGemmWmmaF16NT(a);
    defer a.free(k7b);
    try spv.validateModule(k7b);

    const k7c = try buildGemmWmmaF16(a);
    defer a.free(k7c);
    try spv.validateModule(k7c);

    const k7d = try buildGemmWmmaBf16(a);
    defer a.free(k7d);
    try spv.validateModule(k7d);

    const k8 = try buildGemmSimdF16(a);
    defer a.free(k8);
    try spv.validateModule(k8);

    const k9 = try buildFwht128(a);
    defer a.free(k9);
    try spv.validateModule(k9);

    const k10 = try buildGemvTfq3(a);
    defer a.free(k10);
    try spv.validateModule(k10);
}

test "buildGemmWmmaBf16Native emits BFloat16CooperativeMatrixKHR and NonPrivatePointer" {
    const a = std.testing.allocator;
    const words = try buildGemmWmmaBf16Native(a);
    defer a.free(words);
    try spv.validateModule(words);

    var saw_bf16_type = false;
    var saw_bf16_cm = false;
    var saw_cm_load_np = false;
    var saw_cm_store_np = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos]);
        if (op == spv.Op.capability and wc >= 2) {
            if (words[pos + 1] == spv.Cap.bfloat16_type_khr) saw_bf16_type = true;
            if (words[pos + 1] == spv.Cap.bfloat16_coop_mat_khr) saw_bf16_cm = true;
        } else if (op == spv.Op.coop_mat_load_khr and wc >= 7) {
            if ((words[pos + 6] & spv.MemoryOperands.non_private_pointer) != 0) saw_cm_load_np = true;
        } else if (op == spv.Op.coop_mat_store_khr and wc >= 6) {
            if ((words[pos + 5] & spv.MemoryOperands.non_private_pointer) != 0) saw_cm_store_np = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_bf16_type);
    try std.testing.expect(saw_bf16_cm);
    try std.testing.expect(saw_cm_load_np);
    try std.testing.expect(saw_cm_store_np);
}
