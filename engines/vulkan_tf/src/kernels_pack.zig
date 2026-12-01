// Pre-packed QK4 tile, TFQ3 block quantizer, and double-buffered WMMA SPIR-V compute kernels.
const std = @import("std");
const spv = @import("spv.zig");

pub const QK4_TILE_ELEMS: u32 = 256;
pub const QK4_TILE_BYTES: u32 = 144;
pub const QK4_HEADER_BYTES: u32 = 16;
pub const QK4_PAYLOAD_BYTES: u32 = 128;
pub const QK4_ROWS_PER_WG: u32 = 4;
pub const QK4_ROW2_ROWS_PER_WG: u32 = 8;
pub const QK4_GEMM_M_TILE: u32 = 8;
pub const PACK_WG_SIZE: u32 = 256;
pub const TFQ3_BLOCK_SIZE: u32 = 32;
pub const TFQ3_QUANT_WG_SIZE: u32 = 256;
pub const WMMA_TILE_M: u32 = 64;
pub const WMMA_TILE_N: u32 = 64;
pub const WMMA_M16_TILE_M: u32 = 16;
pub const SPLITK_REDUCE_WG_SIZE: u32 = 256;
pub const SPLITK_OUT_F16_BIT: u32 = 0x8000_0000;
pub const CAST_WG_SIZE: u32 = 256;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

pub fn canPackQk4(k: usize, group_size: u32) bool {
    return k > 0 and (k % QK4_TILE_ELEMS) == 0 and (group_size == 32 or group_size == 64 or group_size == 128);
}

pub fn qk4TileCount(n: usize, k: usize) usize {
    return n * (k / QK4_TILE_ELEMS);
}

pub fn qk4ByteSize(n: usize, k: usize) usize {
    return qk4TileCount(n, k) * QK4_TILE_BYTES;
}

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

fn loopCondDontUnroll(b: *spv.Builder, lp: spv.LoopBlock, cond_bool: u32) void {
    const idx = b.body.items.len;
    b.loopCond(lp, cond_bool);
    if (idx + 3 < b.body.items.len and (b.body.items[idx] & 0xFFFF) == spv.Op.loop_merge) {
        b.body.items[idx + 3] = 0x2;
    }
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

fn emitZero8F16Lds(b: *spv.Builder, lds_arr: u32, lds_base: u32, i_var: u32) void {
    const tu32 = b.typeU32();
    b.storeVar(i_var, b.constU32(0));
    const lp = b.loopBegin();
    const i = b.loadVar(i_var, tu32);
    b.loopCond(lp, b.uLt(i, b.constU32(8)));
    b.storeWorkgroup(lds_arr, b.uadd(lds_base, i), b.constF16Bits(0));
    b.loopContinue(lp);
    b.storeVar(i_var, b.uadd(b.loadVar(i_var, tu32), b.constU32(1)));
    b.loopEnd(lp);
}

fn emitTailLoad8F16(b: *spv.Builder, src_base: u32, row_in_bounds: u32, row: u32, stride: u32, col0: u32, col_limit: u32, lds_arr: u32, lds_base: u32, i_var: u32, tmp_f16: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    b.storeVar(i_var, b.constU32(0));
    const lp = b.loopBegin();
    const i = b.loadVar(i_var, tu32);
    b.loopCond(lp, b.uLt(i, b.constU32(8)));
    const col = b.uadd(col0, i);
    b.storeVar(tmp_f16, b.constF16Bits(0));
    const ok = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(col, col_limit)));
    b.storeVar(tmp_f16, b.loadF16(b.addr2D(src_base, row, stride, col, 1)));
    b.ifEnd(ok);
    b.storeWorkgroup(lds_arr, b.uadd(lds_base, i), b.loadVar(tmp_f16, tf16));
    b.loopContinue(lp);
    b.storeVar(i_var, b.uadd(b.loadVar(i_var, tu32), b.constU32(1)));
    b.loopEnd(lp);
}

// Pack raw MLX Q4 (w_u32, scales, biases) [N, K] into contiguous 144-byte qk4_256 tiles [N, K/256]: grid=(ceil(N*(K/256)/256), 1, 1), local=(256, 1, 1)
pub fn buildPackQk4(a: std.mem.Allocator, group_size: u32, scale_is_bf16: bool) ![]u32 {
    if (group_size != 32 and group_size != 64 and group_size != 128) return error.UnsupportedGroupSize;

    var b = spv.Builder.init(a, PACK_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();

    const w_base = b.loadSlot(0);
    const s_base = b.loadSlot(1);
    const bi_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const k_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);

    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const total_tiles = b.umul(n_dim, n_tiles);
    const tid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(tid, total_tiles));
    b.ret();
    b.ifEnd(oob);

    const row = b.udiv32(tid, n_tiles);
    const t_col = b.umod32(tid, n_tiles);
    const k_words = b.shr32(k_dim, b.constU32(3));
    const n_groups = divByGroupSize(&b, k_dim, group_size);

    const w_row = b.addr2D(w_base, row, k_words, b.constU32(0), 2);
    const s_row = b.addr2D(s_base, row, n_groups, b.constU32(0), 1);
    const bi_row = b.addr2D(bi_base, row, n_groups, b.constU32(0), 1);
    const out_tile = b.addrOff(out_base, b.mulU64(b.u32ToU64(tid), b.constU64(QK4_TILE_BYTES)));
    const w_off0 = b.shl32(t_col, b.constU32(5));

    if (group_size == 64) {
        const g0 = b.shl32(t_col, b.constU32(2));
        var hdr_words: [4]u32 = undefined;
        inline for (0..4) |sub| {
            const gi = if (sub == 0) g0 else b.uadd(g0, b.constU32(sub));
            const sc = loadScaleOrBias(&b, b.addrU16(s_row, gi), scale_is_bf16);
            const bi = loadScaleOrBias(&b, b.addrU16(bi_row, gi), scale_is_bf16);
            hdr_words[sub] = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ sc, bi }));
        }
        b.storeV4U32(out_tile, b.compositeConstruct(tv4u32, &hdr_words));

        inline for (0..8) |vi| {
            const v4 = b.loadV4U32(b.addrU32(w_row, b.uadd(w_off0, b.constU32(vi * 4))));
            b.storeV4U32(b.addrOff(out_tile, b.constU64(QK4_HEADER_BYTES + vi * 16)), v4);
        }
    } else if (group_size == 128) {
        const g0 = b.shl32(t_col, b.constU32(1));
        const sc0 = loadScaleOrBias(&b, b.addrU16(s_row, g0), scale_is_bf16);
        const bi0 = loadScaleOrBias(&b, b.addrU16(bi_row, g0), scale_is_bf16);
        const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ sc0, bi0 }));
        const sc1 = loadScaleOrBias(&b, b.addrU16(s_row, b.uadd(g0, b.constU32(1))), scale_is_bf16);
        const bi1 = loadScaleOrBias(&b, b.addrU16(bi_row, b.uadd(g0, b.constU32(1))), scale_is_bf16);
        const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ sc1, bi1 }));
        b.storeV4U32(out_tile, b.compositeConstruct(tv4u32, &.{ p0, p0, p1, p1 }));

        inline for (0..8) |vi| {
            const v4 = b.loadV4U32(b.addrU32(w_row, b.uadd(w_off0, b.constU32(vi * 4))));
            b.storeV4U32(b.addrOff(out_tile, b.constU64(QK4_HEADER_BYTES + vi * 16)), v4);
        }
    } else {
        // Merge each pair of g32 sub-groups into one g64 sub-group inside the 256-weight tile.
        const g0 = b.shl32(t_col, b.constU32(3));
        const sub_v = b.declVarInit(tu32, b.constU32(0));
        const lp_sub = b.loopBegin();
        const sub = b.loadVar(sub_v, tu32);
        b.loopCond(lp_sub, b.uLt(sub, b.constU32(4)));

        const ga = b.uadd(g0, b.shl32(sub, b.constU32(1)));
        const gb = b.uadd(ga, b.constU32(1));
        const sc_a = loadScaleOrBias(&b, b.addrU16(s_row, ga), scale_is_bf16);
        const bi_a = loadScaleOrBias(&b, b.addrU16(bi_row, ga), scale_is_bf16);
        const sc_b = loadScaleOrBias(&b, b.addrU16(s_row, gb), scale_is_bf16);
        const bi_b = loadScaleOrBias(&b, b.addrU16(bi_row, gb), scale_is_bf16);

        const wa_off = b.uadd(w_off0, b.shl32(sub, b.constU32(3)));
        const w_a = b.loadV4U32(b.addrU32(w_row, wa_off));
        const w_b = b.loadV4U32(b.addrU32(w_row, b.uadd(wa_off, b.constU32(4))));

        var vmin = b.constF32(3.402823466e+38);
        var vmax = b.constF32(-3.402823466e+38);
        inline for (0..4) |wi| {
            const word_a = b.compositeExtract(tu32, w_a, wi);
            const word_b = b.compositeExtract(tu32, w_b, wi);
            inline for (0..8) |ni| {
                const va = b.fma(extractNibbleF32(&b, word_a, ni), sc_a, bi_a);
                vmin = b.fMin(vmin, va);
                vmax = b.fMax(vmax, va);
                const vb = b.fma(extractNibbleF32(&b, word_b, ni), sc_b, bi_b);
                vmin = b.fMin(vmin, vb);
                vmax = b.fMax(vmax, vb);
            }
        }

        const raw_sc = b.fmul(b.fsub(vmax, vmin), b.constF32(1.0 / 15.0));
        const sc_h = b.fConvert(tf16, raw_sc);
        const bi_h = b.fConvert(tf16, vmin);
        const sc_new = b.fConvert(tf32, sc_h);
        const bi_new = b.fConvert(tf32, bi_h);
        const inv_sc = b.select(tf32, b.fGt(sc_new, b.constF32(0.0)), b.fdiv(b.constF32(1.0), sc_new), b.constF32(0.0));

        const hdr_word = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ sc_new, bi_new }));
        b.storeU32(b.addrOffU32(out_tile, b.shl32(sub, b.constU32(2))), hdr_word);

        var out_a: [4]u32 = undefined;
        var out_b: [4]u32 = undefined;
        inline for (0..4) |wi| {
            const word_a = b.compositeExtract(tu32, w_a, wi);
            const word_b = b.compositeExtract(tu32, w_b, wi);
            var pa = b.constU32(0);
            var pb = b.constU32(0);
            inline for (0..8) |ni| {
                const va = b.fma(extractNibbleF32(&b, word_a, ni), sc_a, bi_a);
                const qa = b.fToU(tu32, b.fClamp(b.roundEven(b.fmul(b.fsub(va, bi_new), inv_sc)), b.constF32(0.0), b.constF32(15.0)));
                pa = if (ni == 0) qa else b.or32(pa, b.shl32(qa, b.constU32(ni * 4)));

                const vb = b.fma(extractNibbleF32(&b, word_b, ni), sc_b, bi_b);
                const qb = b.fToU(tu32, b.fClamp(b.roundEven(b.fmul(b.fsub(vb, bi_new), inv_sc)), b.constF32(0.0), b.constF32(15.0)));
                pb = if (ni == 0) qb else b.or32(pb, b.shl32(qb, b.constU32(ni * 4)));
            }
            out_a[wi] = pa;
            out_b[wi] = pb;
        }
        const pay_a_off = b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(sub, b.constU32(5)));
        b.storeV4U32(b.addrOffU32(out_tile, pay_a_off), b.compositeConstruct(tv4u32, &out_a));
        b.storeV4U32(b.addrOffU32(out_tile, b.uadd(pay_a_off, b.constU32(16))), b.compositeConstruct(tv4u32, &out_b));

        b.loopContinue(lp_sub);
        b.storeVar(sub_v, b.uadd(b.loadVar(sub_v, tu32), b.constU32(1)));
        b.loopEnd(lp_sub);
    }

    return try b.finish();
}

// High-MLP burst-load wave32 GEMV over 144-byte qk4_256 tiles (4 rows/WG, zero separate scale/bias chase, optional Nontemporal MALL-preserving weight loads): grid=(ceil(N/4), 1, 1), local=(32, 4, 1)
pub fn buildGemvQk4(a: std.mem.Allocator) ![]u32 {
    return buildGemvQk4Ex(a, false);
}

pub fn buildGemvQk4Nt(a: std.mem.Allocator) ![]u32 {
    return buildGemvQk4Ex(a, true);
}

fn buildGemvQk4Ex(a: std.mem.Allocator, comptime nontemporal: bool) ![]u32 {
    var b = spv.Builder.init(a, 32, QK4_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const qk4_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);

    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());

    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);

    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_TILE_BYTES));
    const row_base = b.addrOff(qk4_base, b.mulU64(b.u32ToU64(row), row_stride_bytes));

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const t_v = b.declVarInit(tu32, b.constU32(0));

    // Fast path: 4 tiles (1024 weights) per wave32 step via coalesced 128-bit v4u32 loads (32 nibbles/lane).
    const tile_in_4 = b.shr32(lane, b.constU32(3));
    const v4_in_tile = b.and32(lane, b.constU32(7));
    const sub_fast = b.shr32(v4_in_tile, b.constU32(1));
    const hdr_off_fast = b.u32ToU64(b.shl32(sub_fast, b.constU32(2)));
    const pay_off_fast = b.u32ToU64(b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4))));
    const lane_k_fast = b.shl32(lane, b.constU32(5));

    const lp_fast = b.loopBegin();
    const tf = b.loadVar(t_v, tu32);
    b.loopCond(lp_fast, b.uLt(tf, n_tiles_4));

    const tile_idx = b.uadd(tf, tile_in_4);
    const tile_addr = b.addrOff(row_base, b.mulU64(b.u32ToU64(tile_idx), b.constU64(QK4_TILE_BYTES)));
    const hdr_u32 = if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr, hdr_off_fast)) else b.loadU32(b.addrOff(tile_addr, hdr_off_fast));
    const sb = b.unpackF16Pair(hdr_u32);
    const sc = b.compositeExtract(tf32, sb, 0);
    const bi = b.compositeExtract(tf32, sb, 1);
    const w_v4 = if (nontemporal) b.loadV4U32Nt(b.addrOff(tile_addr, pay_off_fast)) else b.loadV4U32(b.addrOff(tile_addr, pay_off_fast));

    const k0 = b.uadd(b.shl32(tf, b.constU32(8)), lane_k_fast);
    var xv: [8]u32 = undefined;
    inline for (0..8) |vi| {
        xv[vi] = b.loadV4F32(b.addrF32(x_base, b.uadd(k0, b.constU32(vi * 4))));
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
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_fast);

    // Tail path: 1 tile (256 weights) per wave32 step (8 nibbles/lane, 128-byte coalesced payload).
    const hdr_off_tail = b.u32ToU64(b.shl32(tile_in_4, b.constU32(2)));
    const pay_off_tail = b.u32ToU64(b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
    const lane_k_tail = b.shl32(lane, b.constU32(3));

    const lp_tail = b.loopBegin();
    const tt = b.loadVar(t_v, tu32);
    b.loopCond(lp_tail, b.uLt(tt, n_tiles));

    const tile_addr_t = b.addrOff(row_base, b.mulU64(b.u32ToU64(tt), b.constU64(QK4_TILE_BYTES)));
    const hdr_t = if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr_t, hdr_off_tail)) else b.loadU32(b.addrOff(tile_addr_t, hdr_off_tail));
    const sb_t = b.unpackF16Pair(hdr_t);
    const sc_t = b.compositeExtract(tf32, sb_t, 0);
    const bi_t = b.compositeExtract(tf32, sb_t, 1);
    const word_t = if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr_t, pay_off_tail)) else b.loadU32(b.addrOff(tile_addr_t, pay_off_tail));

    const k0_t = b.uadd(b.shl32(tt, b.constU32(8)), lane_k_tail);
    const x0 = b.loadV4F32(b.addrF32(x_base, k0_t));
    const x1 = b.loadV4F32(b.addrF32(x_base, b.uadd(k0_t, b.constU32(4))));
    const dq_t = dotQ4WordOnly(&b, word_t, x0, x1, b.constF32(0.0));
    const sx_t = b.fadd(sumV4(&b, x0), sumV4(&b, x1));
    b.storeVar(acc_v, b.fma(sc_t, dq_t, b.fma(bi_t, sx_t, b.loadVar(acc_v, tf32))));

    b.loopContinue(lp_tail);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tail);

    const total = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), total);
    b.ifEnd(is_l0);

    return try b.finish();
}

// 2-row-per-wave32 burst-load QK4_256 GEMV (8 rows/WG, 2x x-reuse, DontUnroll K-loops for <=64 VGPRs, 0B LDS, 0 barriers, optional Nontemporal weights): grid=(ceil(N/8), 1, 1), local=(32, 4, 1)
pub fn buildGemvQk4Row2(a: std.mem.Allocator) ![]u32 {
    return buildGemvQk4Row2Ex(a, false);
}

pub fn buildGemvQk4Row2Nt(a: std.mem.Allocator) ![]u32 {
    return buildGemvQk4Row2Ex(a, true);
}

fn buildGemvQk4Row2Ex(a: std.mem.Allocator, comptime nontemporal: bool) ![]u32 {
    var b = spv.Builder.init(a, 32, QK4_ROW2_ROWS_PER_WG / 2, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();

    const x_base = b.loadSlot(0);
    const qk4_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);

    const lane = b.localIdX();
    const r0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(3)), b.shl32(b.localIdY(), b.constU32(1)));
    const r1 = b.uadd(r0, b.constU32(1));

    const oob = b.ifBegin(b.uGe(r0, n_dim));
    b.ret();
    b.ifEnd(oob);

    const r1_ok = b.uLt(r1, n_dim);
    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_TILE_BYTES));
    const row0_base = b.addrOff(qk4_base, b.mulU64(b.u32ToU64(r0), row_stride_bytes));
    const row1_base = b.addrOff(row0_base, row_stride_bytes);

    const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
    const sb1_v = b.declVar(tv2f32);
    const w1_v4_v = b.declVar(tv4u32);
    const w1_u32_v = b.declVar(tu32);
    const t_v = b.declVarInit(tu32, b.constU32(0));

    // Fast path: 4 tiles (1024 weights) per step via 128-bit v4u32 weight bursts, loading each x[k..k+7] once for both r0 and r1.
    const tile_in_4 = b.shr32(lane, b.constU32(3));
    const v4_in_tile = b.and32(lane, b.constU32(7));
    const sub_fast = b.shr32(v4_in_tile, b.constU32(1));
    const hdr_off_fast = b.u32ToU64(b.shl32(sub_fast, b.constU32(2)));
    const pay_off_fast = b.u32ToU64(b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4))));
    const lane_k_fast = b.shl32(lane, b.constU32(5));

    const lp_fast = b.loopBegin();
    const tf = b.loadVar(t_v, tu32);
    loopCondDontUnroll(&b, lp_fast, b.uLt(tf, n_tiles_4));

    const tile_off = b.mulU64(b.u32ToU64(b.uadd(tf, tile_in_4)), b.constU64(QK4_TILE_BYTES));
    const tile_addr0 = b.addrOff(row0_base, tile_off);
    const sb0 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr0, hdr_off_fast)) else b.loadU32(b.addrOff(tile_addr0, hdr_off_fast)));
    const w0_v4 = if (nontemporal) b.loadV4U32Nt(b.addrOff(tile_addr0, pay_off_fast)) else b.loadV4U32(b.addrOff(tile_addr0, pay_off_fast));

    var if_r1_f = b.ifBegin(r1_ok);
    const tile_addr1 = b.addrOff(row1_base, tile_off);
    b.storeVar(sb1_v, b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr1, hdr_off_fast)) else b.loadU32(b.addrOff(tile_addr1, hdr_off_fast))));
    b.storeVar(w1_v4_v, if (nontemporal) b.loadV4U32Nt(b.addrOff(tile_addr1, pay_off_fast)) else b.loadV4U32(b.addrOff(tile_addr1, pay_off_fast)));
    b.elseBegin(&if_r1_f);
    b.storeVar(sb1_v, b.constNull(tv2f32));
    b.storeVar(w1_v4_v, b.constNull(tv4u32));
    b.ifEnd(if_r1_f);

    const sb1 = b.loadVar(sb1_v, tv2f32);
    const w1_v4 = b.loadVar(w1_v4_v, tv4u32);
    const k0 = b.uadd(b.shl32(tf, b.constU32(8)), lane_k_fast);

    var dq0 = b.constF32(0.0);
    var dq1 = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..4) |wi| {
        const kw = if (wi == 0) k0 else b.uadd(k0, b.constU32(wi * 8));
        const x0 = b.loadV4F32(b.addrF32(x_base, kw));
        const x1 = b.loadV4F32(b.addrF32(x_base, b.uadd(kw, b.constU32(4))));
        sx = b.fadd(sx, b.fadd(sumV4(&b, x0), sumV4(&b, x1)));
        dq0 = dotQ4WordOnly(&b, b.compositeExtract(tu32, w0_v4, wi), x0, x1, dq0);
        dq1 = dotQ4WordOnly(&b, b.compositeExtract(tu32, w1_v4, wi), x0, x1, dq1);
    }
    b.storeVar(acc0_v, b.fma(b.compositeExtract(tf32, sb0, 0), dq0, b.fma(b.compositeExtract(tf32, sb0, 1), sx, b.loadVar(acc0_v, tf32))));
    b.storeVar(acc1_v, b.fma(b.compositeExtract(tf32, sb1, 0), dq1, b.fma(b.compositeExtract(tf32, sb1, 1), sx, b.loadVar(acc1_v, tf32))));

    b.loopContinue(lp_fast);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_fast);

    // Tail path: 1 tile (256 weights) per step (8 nibbles/lane, 128-byte coalesced payload), loading x[k..k+7] once for both r0 and r1.
    const hdr_off_tail = b.u32ToU64(b.shl32(tile_in_4, b.constU32(2)));
    const pay_off_tail = b.u32ToU64(b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
    const lane_k_tail = b.shl32(lane, b.constU32(3));

    const lp_tail = b.loopBegin();
    const tt = b.loadVar(t_v, tu32);
    loopCondDontUnroll(&b, lp_tail, b.uLt(tt, n_tiles));

    const tile_off_t = b.mulU64(b.u32ToU64(tt), b.constU64(QK4_TILE_BYTES));
    const tile_addr0_t = b.addrOff(row0_base, tile_off_t);
    const sb0_t = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr0_t, hdr_off_tail)) else b.loadU32(b.addrOff(tile_addr0_t, hdr_off_tail)));
    const w0_t = if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr0_t, pay_off_tail)) else b.loadU32(b.addrOff(tile_addr0_t, pay_off_tail));

    var if_r1_t = b.ifBegin(r1_ok);
    const tile_addr1_t = b.addrOff(row1_base, tile_off_t);
    b.storeVar(sb1_v, b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr1_t, hdr_off_tail)) else b.loadU32(b.addrOff(tile_addr1_t, hdr_off_tail))));
    b.storeVar(w1_u32_v, if (nontemporal) b.loadU32Nt(b.addrOff(tile_addr1_t, pay_off_tail)) else b.loadU32(b.addrOff(tile_addr1_t, pay_off_tail)));
    b.elseBegin(&if_r1_t);
    b.storeVar(sb1_v, b.constNull(tv2f32));
    b.storeVar(w1_u32_v, b.constU32(0));
    b.ifEnd(if_r1_t);

    const sb1_t = b.loadVar(sb1_v, tv2f32);
    const w1_t = b.loadVar(w1_u32_v, tu32);
    const k0_t = b.uadd(b.shl32(tt, b.constU32(8)), lane_k_tail);
    const x0_t = b.loadV4F32(b.addrF32(x_base, k0_t));
    const x1_t = b.loadV4F32(b.addrF32(x_base, b.uadd(k0_t, b.constU32(4))));
    const sx_t = b.fadd(sumV4(&b, x0_t), sumV4(&b, x1_t));
    const dq0_t = dotQ4WordOnly(&b, w0_t, x0_t, x1_t, b.constF32(0.0));
    const dq1_t = dotQ4WordOnly(&b, w1_t, x0_t, x1_t, b.constF32(0.0));
    b.storeVar(acc0_v, b.fma(b.compositeExtract(tf32, sb0_t, 0), dq0_t, b.fma(b.compositeExtract(tf32, sb0_t, 1), sx_t, b.loadVar(acc0_v, tf32))));
    b.storeVar(acc1_v, b.fma(b.compositeExtract(tf32, sb1_t, 0), dq1_t, b.fma(b.compositeExtract(tf32, sb1_t, 1), sx_t, b.loadVar(acc1_v, tf32))));

    b.loopContinue(lp_tail);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tail);

    const sum0 = reduceWave32(&b, b.loadVar(acc0_v, tf32));
    const sum1 = reduceWave32(&b, b.loadVar(acc1_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, r0), sum0);
    const if_wr1 = b.ifBegin(r1_ok);
    b.storeF32(b.addrF32(y_base, r1), sum1);
    b.ifEnd(if_wr1);
    b.ifEnd(is_l0);

    return try b.finish();
}

// Low-VGPR small-M QK4 GEMM (8 M-rows x 4 N-rows/WG, 1 tile/step, 0 scratch spills): grid=(ceil(N/4), ceil(M/8), 1), local=(32, 4, 1)
pub fn buildGemmQk4M8(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, QK4_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const qk4_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const m_dim = b.loadSlotU32Lo(4);

    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const m0 = b.shl32(b.workgroupIdY(), b.constU32(3));

    const oob = b.ifBegin(b.logicalOr(b.uGe(row, n_dim), b.uGe(m0, m_dim)));
    b.ret();
    b.ifEnd(oob);

    var acc_vars: [QK4_GEMM_M_TILE]u32 = undefined;
    inline for (0..QK4_GEMM_M_TILE) |r| {
        acc_vars[r] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const m_rem = b.usub(m_dim, m0);
    const x_row_stride = b.shlU64(b.u32ToU64(k_dim), 2);
    const x_base_m0 = b.addr2D(x_base, m0, k_dim, b.constU32(0), 2);
    const x_m0_ptr_v = b.declVarInit(tu64, b.addrF32(x_base_m0, b.shl32(lane, b.constU32(3))));

    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_TILE_BYTES));
    const tile_ptr_v = b.declVarInit(tu64, b.addrOff(qk4_base, b.mulU64(b.u32ToU64(row), row_stride_bytes)));
    const t_v = b.declVarInit(tu32, b.constU32(0));

    const hdr_off = b.u32ToU64(b.shl32(b.shr32(lane, b.constU32(3)), b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
    const c_zero64 = b.constU64(0);
    const c_16 = b.constU64(16);

    const lp = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp, b.uLt(t, n_tiles));

    const tile_ptr = b.loadVar(tile_ptr_v, tu64);
    const sb = b.unpackF16Pair(b.loadU32(b.addrOff(tile_ptr, hdr_off)));
    const sc = b.compositeExtract(tf32, sb, 0);
    const bi = b.compositeExtract(tf32, sb, 1);
    const word = b.loadU32(b.addrOff(tile_ptr, pay_off));

    var w_deq: [8]u32 = undefined;
    inline for (0..8) |i| {
        w_deq[i] = b.fma(extractNibbleF32(&b, word, i), sc, bi);
    }

    // Walk X across up to 8 rows using one running 64-bit pointer to minimize live VGPRs.
    var x_cur = b.loadVar(x_m0_ptr_v, tu64);
    inline for (0..QK4_GEMM_M_TILE) |r| {
        if (r > 0) {
            const adv = b.select(tu64, b.uLt(b.constU32(r), m_rem), x_row_stride, c_zero64);
            x_cur = b.addU64(x_cur, adv);
        }
        const x0 = b.loadV4F32(x_cur);
        const x1 = b.loadV4F32(b.addrOff(x_cur, c_16));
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
    b.storeVar(tile_ptr_v, b.addU64(tile_ptr, b.constU64(QK4_TILE_BYTES)));
    b.storeVar(x_m0_ptr_v, b.addU64(b.loadVar(x_m0_ptr_v, tu64), b.constU64(QK4_TILE_ELEMS * 4)));
    b.storeVar(t_v, b.uadd(t, b.constU32(1)));
    b.loopEnd(lp);

    var sums: [QK4_GEMM_M_TILE]u32 = undefined;
    inline for (0..QK4_GEMM_M_TILE) |r| {
        sums[r] = reduceWave32(&b, b.loadVar(acc_vars[r], tf32));
    }

    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..QK4_GEMM_M_TILE) |r| {
        const mr = if (r == 0) m0 else b.uadd(m0, b.constU32(r));
        const in_m = b.ifBegin(b.uLt(mr, m_dim));
        b.storeF32(b.addr2D(y_base, mr, n_dim, row, 2), sums[r]);
        b.ifEnd(in_m);
    }
    b.ifEnd(is_l0);

    return try b.finish();
}

// Fused qk4_256 -> LDS FP16 -> 16x16x16 WMMA GEMM (ColumnMajor MatrixB, 64x64 C tile, K_TILE=32): grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1)
pub fn buildGemmWmmaQk4(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f16 = b.typeV2F16();

    const sa_stride: u32 = 40;
    const sb_stride: u32 = 40;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const qk4_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const n_tiles_64 = b.u32ToU64(n_tiles);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc00_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc01_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc10_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc11_v = b.declVarInit(mat_c_ty, zero_mat);

    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const row_base_a = b.shr32(tid, b.constU32(2));
    const col_a = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const a_gk0 = b.uadd(kt, col_a);
    const a_k_ok = b.logicalAnd(k_aligned8, b.uLe(b.uadd(a_gk0, b.constU32(8)), k_dim));

    // Cooperative load A tile [64, 32] into shared_a[64][40].
    inline for (0..2) |p| {
        const lr = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
        const gm = b.uadd(wg_m0, lr);
        const lds_base = b.uadd(b.umul(lr, b.constU32(sa_stride)), col_a);
        const gm_ok = b.uLt(gm, m_dim);
        var a_if = b.ifBegin(b.logicalAnd(gm_ok, a_k_ok));
        const av = b.loadV4U32(b.addr2D(a_base, gm, k_dim, a_gk0, 1));
        inline for (0..4) |wi| {
            const pair = b.bitcast(tv2f16, b.compositeExtract(tu32, av, wi));
            b.storeWorkgroup(shared_a, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(tf16, pair, 0));
            b.storeWorkgroup(shared_a, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(tf16, pair, 1));
        }
        b.elseBegin(&a_if);
        emitTailLoad8F16(&b, a_base, gm_ok, gm, k_dim, a_gk0, k_dim, shared_a, lds_base, tail_i, tmp_f16);
        b.ifEnd(a_if);
    }

    // Cooperative fused qk4_256 dequantize [64, 32] into shared_b[64][40].
    const t_col = b.shr32(a_gk0, b.constU32(8));
    const in_tile_k = b.and32(a_gk0, b.constU32(255));
    const sub_in_tile = b.shr32(in_tile_k, b.constU32(6));
    const word_in_tile = b.shr32(in_tile_k, b.constU32(3));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(word_in_tile, b.constU32(2))));
    const k_ok = b.uLt(a_gk0, k_dim);

    inline for (0..2) |p| {
        const ln = if (p == 0) row_base_a else b.uadd(row_base_a, b.constU32(32));
        const gn = b.uadd(wg_n0, ln);
        const lds_base = b.uadd(b.umul(ln, b.constU32(sb_stride)), col_a);
        var b_if = b.ifBegin(b.logicalAnd(b.uLt(gn, n_dim), k_ok));
        const tile_idx = b.addU64(b.mulU64(b.u32ToU64(gn), n_tiles_64), b.u32ToU64(t_col));
        const tile_addr = b.addrOff(qk4_base, b.mulU64(tile_idx, b.constU64(QK4_TILE_BYTES)));
        const sb_pair = b.unpackF16Pair(b.loadU32(b.addrOff(tile_addr, hdr_off)));
        const sc = b.compositeExtract(tf32, sb_pair, 0);
        const bi = b.compositeExtract(tf32, sb_pair, 1);
        const word = b.loadU32(b.addrOff(tile_addr, pay_off));
        inline for (0..8) |i| {
            const v = b.fConvert(tf16, b.fma(extractNibbleF32(&b, word, i), sc, bi));
            b.storeWorkgroup(shared_b, b.uadd(lds_base, b.constU32(i)), v);
        }
        b.elseBegin(&b_if);
        emitZero8F16Lds(&b, shared_b, lds_base, tail_i);
        b.ifEnd(b_if);
    }

    b.workgroupBarrier();

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    inline for (0..2) |ks| {
        const k_off: u32 = ks * 16;
        const a0_idx = if (k_off == 0) a0_row else b.uadd(a0_row, b.constU32(k_off));
        const a1_idx = if (k_off == 0) a1_row else b.uadd(a1_row, b.constU32(k_off));
        const b0_idx = if (k_off == 0) b0_row else b.uadd(b0_row, b.constU32(k_off));
        const b1_idx = if (k_off == 0) b1_row else b.uadd(b1_row, b.constU32(k_off));

        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b0_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc00_v, b.coopMatMulAdd(mat_c_ty, ma0, mb0, b.loadVar(acc00_v, mat_c_ty), spv.CoopMatOperands.none));

        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b1_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc01_v, b.coopMatMulAdd(mat_c_ty, ma0, mb1, b.loadVar(acc01_v, mat_c_ty), spv.CoopMatOperands.none));

        const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        b.storeVar(acc11_v, b.coopMatMulAdd(mat_c_ty, ma1, mb1, b.loadVar(acc11_v, mat_c_ty), spv.CoopMatOperands.none));
        b.storeVar(acc10_v, b.coopMatMulAdd(mat_c_ty, ma1, mb0, b.loadVar(acc10_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    emitWmmaEpilogue(&b, shared_c, mat_c_ty, c_base, wg_m0, wg_n0, m_dim, n_dim, .{ acc00_v, acc01_v, acc10_v, acc11_v }, tail_i);
    return try b.finish();
}

// Split-K 16x64 fused qk4_256 -> LDS FP16 -> 16x16x16 WMMA GEMM (K_TILE=64, 128-bit burst loads, slot4=pack(K,split_k)): grid=(ceil(N/64), ceil(M/16), split_k), local=(32, 4, 1)
pub fn buildGemmWmmaQk4M16(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = 72;
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_M16_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const qk4_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const split_k = b.uMax(tu32, b.loadSlotU32Hi(4), b.constU32(1));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(4));
    const sk = b.workgroupIdZ();
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_TILE_BYTES));

    const n_k64 = b.shr32(b.uadd(k_dim, b.constU32(63)), b.constU32(6));
    const blk_per_sk = b.udiv32(b.usub(b.uadd(n_k64, split_k), b.constU32(1)), split_k);
    const k_begin = b.shl32(b.umul(sk, blk_per_sk), b.constU32(6));
    const k_end = b.uMin(tu32, k_dim, b.shl32(b.umul(b.uadd(sk, b.constU32(1)), blk_per_sk), b.constU32(6)));
    const mn64 = b.mulU64(b.u32ToU64(m_dim), b.u32ToU64(n_dim));
    const c_slice = b.addrOff(c_base, b.shlU64(b.mulU64(b.u32ToU64(sk), mn64), 2));

    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, k_begin);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_gm = b.uadd(wg_m0, a_lr);
    const a_gm_ok = b.uLt(a_gm, m_dim);
    const a_row_base = b.addr2D(a_base, a_gm, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_half_off = b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(b_half, b.constU32(4)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_end));

    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));

    const t_col = b.shr32(kt, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(3));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_half_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt, b_col), k_dim));

    // Issue all three global loads upfront (128-bit A, 32-bit B header, 128-bit B payload) before any dequant or LDS store.
    var a_ld_if = b.ifBegin(b.logicalAnd(a_gm_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_v4_v, b.loadV4U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);

    // Unpack and store A [16, 64] into shared_a[16][72] (8 f16 per thread).
    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLds(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, a_base, a_gm_ok, a_gm, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    // Unpack B header and dequantize all 4 u32 words (32 nibbles) of B into shared_b[64][72].
    const sb_pair = b.unpackF16Pair(b.loadVar(b_hdr_v, tu32));
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    inline for (0..4) |wi| {
        const word = b.compositeExtract(tu32, b_v4, wi);
        inline for (0..8) |ni| {
            const off: u32 = wi * 8 + ni;
            const dst_idx = if (off == 0) b_lds_base else b.uadd(b_lds_base, b.constU32(off));
            const v = b.fConvert(tf16, b.fma(extractNibbleF32(&b, word, ni), sc, bi));
            b.storeWorkgroup(shared_b, dst_idx, v);
        }
    }

    b.workgroupBarrier();

    // Four 16x16x16 hardware WMMA steps per K_TILE=64 into 1 accumulator per wave32.
    inline for (0..4) |ks| {
        const k_off: u32 = ks * 16;
        const b_idx = if (k_off == 0) b_wmma_row else b.uadd(b_wmma_row, b.constU32(k_off));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.constU32(k_off)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(kt, b.constU32(64)));
    b.loopEnd(lp);

    // Compact single-tile bounds-checked LDS epilogue (16x16 per wave32) to Split-K output slice.
    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const gm = b.uadd(wg_m0, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
    b.storeF32(b.addr2D(c_slice, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(s, b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

fn emitTailLoad8F16ToLdsV4(
    b: *spv.Builder,
    row_col_kt_addr: u32,
    row_in_bounds: u32,
    col0: u32,
    col_limit: u32,
    lds_arr: u32,
    lds_v4_idx: u32,
    tmp_f16: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const tv4u32 = b.typeV4U32();
    const zero_f16 = b.constF16Bits(0);

    var words: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const off0: u32 = @intCast(pi * 2);
        const off1: u32 = off0 + 1;
        const c0 = if (off0 == 0) col0 else b.uadd(col0, b.constU32(off0));
        const c1 = b.uadd(col0, b.constU32(off1));

        b.storeVar(tmp_f16, zero_f16);
        const ok0 = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(c0, col_limit)));
        const addr0 = if (off0 == 0) row_col_kt_addr else b.addrF16(row_col_kt_addr, b.constU32(off0));
        b.storeVar(tmp_f16, b.loadF16(addr0));
        b.ifEnd(ok0);
        const f0 = b.loadVar(tmp_f16, tf16);

        b.storeVar(tmp_f16, zero_f16);
        const ok1 = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(c1, col_limit)));
        b.storeVar(tmp_f16, b.loadF16(b.addrF16(row_col_kt_addr, b.constU32(off1))));
        b.ifEnd(ok1);
        const f1 = b.loadVar(tmp_f16, tf16);

        words[pi] = b.bitcast(tu32, b.compositeConstruct(tv2f16, &.{ f0, f1 }));
    }
    b.storeWorkgroup(lds_arr, lds_v4_idx, b.compositeConstruct(tv4u32, &words));
}

fn emitDequantQk4WordToV4(b: *spv.Builder, word: u32, sc_v2: u32, bi_v2: u32, c_bias: u32, c_neg1024: u32, c_m_lo: u32, c_m_hi: u32) u32 {
    const tu32 = b.typeU32();
    const tv2f16 = b.typeV2F16();
    const tv4u32 = b.typeV4U32();
    var u_words: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const lo = switch (pi) {
            0 => b.and32(word, c_m_lo),
            1 => b.and32(b.shr32(word, b.constU32(8)), c_m_lo),
            2 => b.and32(b.shr32(word, b.constU32(16)), c_m_lo),
            3 => b.and32(b.shr32(word, b.constU32(24)), c_m_lo),
            else => unreachable,
        };
        const hi = switch (pi) {
            0 => b.and32(b.shl32(word, b.constU32(12)), c_m_hi),
            1 => b.and32(b.shl32(word, b.constU32(4)), c_m_hi),
            2 => b.and32(b.shr32(word, b.constU32(4)), c_m_hi),
            3 => b.and32(b.shr32(word, b.constU32(12)), c_m_hi),
            else => unreachable,
        };
        const bits = b.or32(b.or32(lo, hi), c_bias);
        const q_v2 = b.faddT(tv2f16, b.bitcast(tv2f16, bits), c_neg1024);
        const res_v2 = b.fmaT(tv2f16, q_v2, sc_v2, bi_v2);
        u_words[pi] = b.bitcast(tu32, res_v2);
    }
    return b.compositeConstruct(tv4u32, &u_words);
}

fn emitDequantQk4V4ToLdsV4(b: *spv.Builder, shared_b: u32, b_lds_v4_base: u32, b_hdr: u32, b_v4: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const c_bias = b.constU32(0x6400_6400);
    const c_neg1024 = b.bitcast(tv2f16, b.constU32(0xE400_E400));
    const c_m_lo = b.constU32(0x0000_000F);
    const c_m_hi = b.constU32(0x000F_0000);
    const hdr_v2 = b.bitcast(tv2f16, b_hdr);
    const sc_h = b.compositeExtract(tf16, hdr_v2, 0);
    const bi_h = b.compositeExtract(tf16, hdr_v2, 1);
    const sc_v2 = b.compositeConstruct(tv2f16, &.{ sc_h, sc_h });
    const bi_v2 = b.compositeConstruct(tv2f16, &.{ bi_h, bi_h });
    inline for (0..4) |wi| {
        const v = emitDequantQk4WordToV4(b, b.compositeExtract(tu32, b_v4, @intCast(wi)), sc_v2, bi_v2, c_bias, c_neg1024, c_m_lo, c_m_hi);
        const dst = if (wi == 0) b_lds_v4_base else b.uadd(b_lds_v4_base, b.constU32(@intCast(wi)));
        b.storeWorkgroup(shared_b, dst, v);
    }
}

fn emitLoadQk4M16TileRegs(
    b: *spv.Builder,
    a_row_base: u32,
    a_gm_ok: u32,
    full_k: u32,
    b_row_base: u32,
    b_gn_ok: u32,
    b_col: u32,
    b_pay_half_off: u32,
    kt_val: u32,
    k_dim: u32,
    a_v4_v: u32,
    b_hdr_v: u32,
    b_v4_v: u32,
) void {
    const tv4u32 = b.typeV4U32();
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_val), 1));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_gm_ok, full_k));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    const t_col = b.shr32(kt_val, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_val, b.constU32(6)), b.constU32(3));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_half_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_val, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_v4_v, b.loadV4U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);
}

fn emitCommitQk4M16TileToLdsV4(
    b: *spv.Builder,
    shared_a: u32,
    shared_b: u32,
    a_row_base: u32,
    a_gm_ok: u32,
    full_k: u32,
    a_col: u32,
    kt_val: u32,
    k_dim: u32,
    a_lds_v4_idx: u32,
    b_lds_v4_base: u32,
    a_v4_v: u32,
    b_hdr_v: u32,
    b_v4_v: u32,
    tmp_f16: u32,
) void {
    const tu32 = b.typeU32();
    const tv4u32 = b.typeV4U32();
    var a_st_if = b.ifBegin(full_k);
    b.storeWorkgroup(shared_a, a_lds_v4_idx, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_val), 1));
    emitTailLoad8F16ToLdsV4(b, a_tail_addr, a_gm_ok, b.uadd(kt_val, a_col), k_dim, shared_a, a_lds_v4_idx, tmp_f16);
    b.ifEnd(a_st_if);

    emitDequantQk4V4ToLdsV4(b, shared_b, b_lds_v4_base, b.loadVar(b_hdr_v, tu32), b.loadVar(b_v4_v, tv4u32));
}

// Pipelined V4-LDS Split-K 16x64 fused qk4_256 -> v4u32 LDS -> 16x16x16 WMMA GEMM (K_TILE=64, 15616 B LDS, v2f16 bit-trick dequant, 5 ds_store_b128/tile): grid=(ceil(N/64), ceil(M/16), split_k), local=(32, 4, 1)
pub fn buildGemmWmmaQk4M16V4(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride_v4: u32 = 9;
    const sb_stride_v4: u32 = 9;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_M16_TILE_M * sa_stride_v4);
    const shared_b = b.declareWorkgroupArray(tv4u32, WMMA_TILE_N * sb_stride_v4);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const qk4_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const split_k = b.uMax(tu32, b.loadSlotU32Hi(4), b.constU32(1));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(4));
    const sk = b.workgroupIdZ();
    const oob_wg = b.ifBegin(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)));
    b.ret();
    b.ifEnd(oob_wg);

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_TILE_BYTES));

    const n_k64 = b.shr32(b.uadd(k_dim, b.constU32(63)), b.constU32(6));
    const blk_per_sk = b.udiv32(b.usub(b.uadd(n_k64, split_k), b.constU32(1)), split_k);
    const k_begin = b.shl32(b.umul(sk, blk_per_sk), b.constU32(6));
    const k_end = b.uMin(tu32, k_dim, b.shl32(b.umul(b.uadd(sk, b.constU32(1)), blk_per_sk), b.constU32(6)));
    const mn64 = b.mulU64(b.u32ToU64(m_dim), b.u32ToU64(n_dim));
    const c_slice = b.addrOff(c_base, b.shlU64(b.mulU64(b.u32ToU64(sk), mn64), 2));

    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, k_begin);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col_v4 = b.and32(tid, b.constU32(7));
    const a_col = b.shl32(a_col_v4, b.constU32(3));
    const a_gm = b.uadd(wg_m0, a_lr);
    const a_gm_ok = b.uLt(a_gm, m_dim);
    const a_row_base = b.addr2D(a_base, a_gm, k_dim, a_col, 1);
    const a_lds_v4_idx = b.uadd(b.umul(a_lr, b.constU32(sa_stride_v4)), a_col_v4);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_col_v4 = b.shl32(b_half, b.constU32(2));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_half_off = b.uadd(b.constU32(QK4_HEADER_BYTES), b.shl32(b_half, b.constU32(4)));
    const b_lds_v4_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride_v4)), b_col_v4);

    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row_v4 = b.umul(wn_off, b.constU32(sb_stride_v4));

    // Guard entire software-pipelined K64 loop so empty Split-K slices skip DRAM/LDS and write zero in the epilogue.
    const has_k = b.ifBegin(b.uLt(k_begin, k_end));
    {
        const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.uadd(k_begin, b.constU32(64)), k_dim));
        emitLoadQk4M16TileRegs(&b, a_row_base, a_gm_ok, full_k_0, b_row_base, b_gn_ok, b_col, b_pay_half_off, k_begin, k_dim, a_v4_v, b_hdr_v, b_v4_v);
        emitCommitQk4M16TileToLdsV4(&b, shared_a, shared_b, a_row_base, a_gm_ok, full_k_0, a_col, k_begin, k_dim, a_lds_v4_idx, b_lds_v4_base, a_v4_v, b_hdr_v, b_v4_v, tmp_f16);
        b.workgroupBarrier();

        const lp = b.loopBegin();
        const kt = b.loadVar(kt_v, tu32);
        b.loopCond(lp, b.uLt(kt, k_end));

        const kt_next = b.uadd(kt, b.constU32(64));
        const has_next = b.uLt(kt_next, k_end);
        const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(64)), k_dim));

        // Issue next K64 tile DRAM prefetches into registers before executing the 4 hardware WMMAs on the current LDS tile.
        const if_pf = b.ifBegin(has_next);
        emitLoadQk4M16TileRegs(&b, a_row_base, a_gm_ok, full_k_next, b_row_base, b_gn_ok, b_col, b_pay_half_off, kt_next, k_dim, a_v4_v, b_hdr_v, b_v4_v);
        b.ifEnd(if_pf);

        // Four 16x16x16 hardware WMMA steps over v4u32 LDS arrays (DontUnroll ks_v4=0,2,4,6, stride 9).
        b.storeVar(tail_i, b.constU32(0));
        const lp_ks = b.loopBegin();
        const ks_v4 = b.loadVar(tail_i, tu32);
        loopCondDontUnroll(&b, lp_ks, b.uLt(ks_v4, b.constU32(8)));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, ks_v4), b.constU32(sa_stride_v4), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b_wmma_row_v4, ks_v4)), b.constU32(sb_stride_v4), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
        b.loopContinue(lp_ks);
        b.storeVar(tail_i, b.uadd(ks_v4, b.constU32(2)));
        b.loopEnd(lp_ks);

        // Commit prefetched A and fast-dequantized B for kt_next into v4u32 LDS between workgroup barriers.
        const if_unp = b.ifBegin(has_next);
        b.workgroupBarrier();
        emitCommitQk4M16TileToLdsV4(&b, shared_a, shared_b, a_row_base, a_gm_ok, full_k_next, a_col, kt_next, k_dim, a_lds_v4_idx, b_lds_v4_base, a_v4_v, b_hdr_v, b_v4_v, tmp_f16);
        b.workgroupBarrier();
        b.ifEnd(if_unp);

        b.loopContinue(lp);
        b.storeVar(kt_v, kt_next);
        b.loopEnd(lp);
    }
    b.ifEnd(has_k);

    // Compact single-tile bounds-checked LDS epilogue (16x16 per wave32) to Split-K output slice.
    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const gm = b.uadd(wg_m0, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
    b.storeF32(b.addr2D(c_slice, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(s, b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

fn emitStoreF32OrF16(b: *spv.Builder, out_base: u32, gid: u32, out_f16: u32, sum: u32) void {
    const tf16 = b.typeF16();
    var if_f16 = b.ifBegin(out_f16);
    b.storeF16(b.addrF16(out_base, gid), b.fConvert(tf16, sum));
    b.elseBegin(&if_f16);
    b.storeF32(b.addrF32(out_base, gid), sum);
    b.ifEnd(if_f16);
}

// Deterministic Split-K partial reduction out[i] = sum_{s=0..split_k-1} partials[s*total_elems + i]: grid=(ceil(total_elems/256), 1, 1), local=(256, 1, 1)
pub fn buildSplitKReduce(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, SPLITK_REDUCE_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const partials_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const total_elems = b.loadSlotU32Lo(2);
    const raw_sk = b.loadSlotU32Hi(2);
    const split_k = b.and32(raw_sk, b.constU32(0x7FFFFFFF));
    const out_f16 = b.iNotEqual(b.and32(raw_sk, b.constU32(SPLITK_OUT_F16_BIT)), b.constU32(0));
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);

    const p0 = b.addrF32(partials_base, gid);
    const slice_stride = b.shlU64(b.u32ToU64(total_elems), 2);

    const is_sk4 = b.ifBegin(b.iEqual(split_k, b.constU32(4)));
    const p1_4 = b.addU64(p0, slice_stride);
    const p2_4 = b.addU64(p1_4, slice_stride);
    const p3_4 = b.addU64(p2_4, slice_stride);
    const v0_4 = b.loadF32(p0);
    const v1_4 = b.loadF32(p1_4);
    const v2_4 = b.loadF32(p2_4);
    const v3_4 = b.loadF32(p3_4);
    emitStoreF32OrF16(&b, out_base, gid, out_f16, b.fadd(b.fadd(b.fadd(v0_4, v1_4), v2_4), v3_4));
    b.ret();
    b.ifEnd(is_sk4);

    const is_sk2 = b.ifBegin(b.iEqual(split_k, b.constU32(2)));
    const p1_2 = b.addU64(p0, slice_stride);
    const v0_2 = b.loadF32(p0);
    const v1_2 = b.loadF32(p1_2);
    emitStoreF32OrF16(&b, out_base, gid, out_f16, b.fadd(v0_2, v1_2));
    b.ret();
    b.ifEnd(is_sk2);

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const ptr_v = b.declVarInit(tu64, p0);
    const s_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, split_k));
    const cur_p = b.loadVar(ptr_v, tu64);
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadF32(cur_p)));
    b.loopContinue(lp);
    b.storeVar(ptr_v, b.addU64(cur_p, slice_stride));
    b.storeVar(s_v, b.uadd(s, b.constU32(1)));
    b.loopEnd(lp);

    emitStoreF32OrF16(&b, out_base, gid, out_f16, b.loadVar(acc_v, tf32));
    return try b.finish();
}

fn emitWmmaEpilogue(
    b: *spv.Builder,
    shared_c: u32,
    mat_c_ty: u32,
    c_base: u32,
    wg_m0: u32,
    wg_n0: u32,
    m_dim: u32,
    n_dim: u32,
    tile_accs: [4]u32,
    tail_i: u32,
) void {
    const tu32 = b.typeU32();
    const ep_lane = b.localIdX();
    const ep_wave = b.localIdY();
    const ep_wm = b.shl32(b.shr32(ep_wave, b.constU32(1)), b.constU32(5));
    const ep_wn = b.shl32(b.and32(ep_wave, b.constU32(1)), b.constU32(5));
    const c_lds_base = b.shl32(ep_wave, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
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
}

fn emitLoad8F16ToRegV4(
    b: *spv.Builder,
    src_base: u32,
    row_ok: u32,
    row: u32,
    stride: u32,
    col0: u32,
    col_limit: u32,
    fast_k_ok: u32,
    dst_v4_var: u32,
    tmp_u32: u32,
) void {
    const tu32 = b.typeU32();
    const tv4u32 = b.typeV4U32();

    var fast_if = b.ifBegin(b.logicalAnd(row_ok, fast_k_ok));
    b.storeVar(dst_v4_var, b.loadV4U32(b.addr2D(src_base, row, stride, col0, 1)));
    b.elseBegin(&fast_if);
    b.storeVar(dst_v4_var, b.constNull(tv4u32));
    const r_if = b.ifBegin(row_ok);
    var words: [4]u32 = undefined;
    inline for (0..4) |wi| {
        const c_lo = if (wi == 0) col0 else b.uadd(col0, b.constU32(wi * 2));
        const c_hi = b.uadd(col0, b.constU32(wi * 2 + 1));

        b.storeVar(tmp_u32, b.constU32(0));
        const ok_lo = b.ifBegin(b.uLt(c_lo, col_limit));
        b.storeVar(tmp_u32, b.uConvert(tu32, b.loadU16(b.addr2D(src_base, row, stride, c_lo, 1))));
        b.ifEnd(ok_lo);
        const lo_val = b.loadVar(tmp_u32, tu32);

        b.storeVar(tmp_u32, b.constU32(0));
        const ok_hi = b.ifBegin(b.uLt(c_hi, col_limit));
        b.storeVar(tmp_u32, b.uConvert(tu32, b.loadU16(b.addr2D(src_base, row, stride, c_hi, 1))));
        b.ifEnd(ok_hi);
        const hi_val = b.loadVar(tmp_u32, tu32);

        words[wi] = b.or32(lo_val, b.shl32(hi_val, b.constU32(16)));
    }
    b.storeVar(dst_v4_var, b.compositeConstruct(tv4u32, &words));
    b.ifEnd(r_if);
    b.ifEnd(fast_if);
}

fn emitStoreRegV4ToLds(b: *spv.Builder, lds_arr: u32, lds_base: u32, reg_v4: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    inline for (0..4) |wi| {
        const pair = b.bitcast(tv2f16, b.compositeExtract(tu32, reg_v4, wi));
        b.storeWorkgroup(lds_arr, b.uadd(lds_base, b.constU32(wi * 2)), b.compositeExtract(tf16, pair, 0));
        b.storeWorkgroup(lds_arr, b.uadd(lds_base, b.constU32(wi * 2 + 1)), b.compositeExtract(tf16, pair, 1));
    }
}

// Double-buffered ping-pong LDS FP16 NT WMMA GEMM (overlapped register prefetch + 1 barrier/K_TILE=32): grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1)
pub fn buildGemmWmmaF16DoubleBuf(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = 40;
    const sb_stride: u32 = 40;
    const plane_elems: u32 = WMMA_TILE_M * sa_stride;
    const shared_a = b.declareWorkgroupArray(tf16, 2 * plane_elems);
    const shared_b = b.declareWorkgroupArray(tf16, 2 * plane_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const b_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc00_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc01_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc10_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc11_v = b.declVarInit(mat_c_ty, zero_mat);

    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const pf_b0_v = b.declVar(tv4u32);
    const pf_b1_v = b.declVar(tv4u32);
    const tmp_u32 = b.declVar(tu32);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const buf_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const lr0 = b.shr32(tid, b.constU32(2));
    const lr1 = b.uadd(lr0, b.constU32(32));
    const col_a = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));

    const gm0 = b.uadd(wg_m0, lr0);
    const gm1 = b.uadd(wg_m0, lr1);
    const gm0_ok = b.uLt(gm0, m_dim);
    const gm1_ok = b.uLt(gm1, m_dim);

    const gn0 = b.uadd(wg_n0, lr0);
    const gn1 = b.uadd(wg_n0, lr1);
    const gn0_ok = b.uLt(gn0, n_dim);
    const gn1_ok = b.uLt(gn1, n_dim);

    const lds_off0 = b.uadd(b.umul(lr0, b.constU32(sa_stride)), col_a);
    const lds_off1 = b.uadd(b.umul(lr1, b.constU32(sa_stride)), col_a);

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load K-tile 0 into ping buffer 0 and synchronize.
    const has_k = b.ifBegin(b.uGt(k_dim, b.constU32(0)));
    {
        const k0_ok = b.logicalAnd(k_aligned8, b.uLe(b.uadd(col_a, b.constU32(8)), k_dim));
        emitLoad8F16ToRegV4(&b, a_base, gm0_ok, gm0, k_dim, col_a, k_dim, k0_ok, pf_a0_v, tmp_u32);
        emitLoad8F16ToRegV4(&b, a_base, gm1_ok, gm1, k_dim, col_a, k_dim, k0_ok, pf_a1_v, tmp_u32);
        emitLoad8F16ToRegV4(&b, b_base, gn0_ok, gn0, k_dim, col_a, k_dim, k0_ok, pf_b0_v, tmp_u32);
        emitLoad8F16ToRegV4(&b, b_base, gn1_ok, gn1, k_dim, col_a, k_dim, k0_ok, pf_b1_v, tmp_u32);

        emitStoreRegV4ToLds(&b, shared_a, lds_off0, b.loadVar(pf_a0_v, tv4u32));
        emitStoreRegV4ToLds(&b, shared_a, lds_off1, b.loadVar(pf_a1_v, tv4u32));
        emitStoreRegV4ToLds(&b, shared_b, lds_off0, b.loadVar(pf_b0_v, tv4u32));
        emitStoreRegV4ToLds(&b, shared_b, lds_off1, b.loadVar(pf_b1_v, tv4u32));
        b.workgroupBarrier();

        const lp = b.loopBegin();
        const kt = b.loadVar(kt_v, tu32);
        b.loopCond(lp, b.uLt(kt, k_dim));

        const cur_buf = b.loadVar(buf_v, tu32);
        const cur_base = b.select(tu32, b.iEqual(cur_buf, b.constU32(0)), b.constU32(0), b.constU32(plane_elems));
        const nxt_base = b.select(tu32, b.iEqual(cur_buf, b.constU32(0)), b.constU32(plane_elems), b.constU32(0));
        const next_kt = b.uadd(kt, b.constU32(32));
        const has_next = b.uLt(next_kt, k_dim);

        // Issue global prefetch for next K-tile into VGPRs while WMMA runs on current LDS tile.
        const pf_if = b.ifBegin(has_next);
        const nxt_gk0 = b.uadd(next_kt, col_a);
        const nxt_k_ok = b.logicalAnd(k_aligned8, b.uLe(b.uadd(nxt_gk0, b.constU32(8)), k_dim));
        emitLoad8F16ToRegV4(&b, a_base, gm0_ok, gm0, k_dim, nxt_gk0, k_dim, nxt_k_ok, pf_a0_v, tmp_u32);
        emitLoad8F16ToRegV4(&b, a_base, gm1_ok, gm1, k_dim, nxt_gk0, k_dim, nxt_k_ok, pf_a1_v, tmp_u32);
        emitLoad8F16ToRegV4(&b, b_base, gn0_ok, gn0, k_dim, nxt_gk0, k_dim, nxt_k_ok, pf_b0_v, tmp_u32);
        emitLoad8F16ToRegV4(&b, b_base, gn1_ok, gn1, k_dim, nxt_gk0, k_dim, nxt_k_ok, pf_b1_v, tmp_u32);
        b.ifEnd(pf_if);

        // Compute 8 hardware 16x16x16 WMMA ops on current ping/pong LDS plane.
        inline for (0..2) |ks| {
            const k_off: u32 = ks * 16;
            const a0_idx = b.uadd(cur_base, if (k_off == 0) a0_row else b.uadd(a0_row, b.constU32(k_off)));
            const a1_idx = b.uadd(cur_base, if (k_off == 0) a1_row else b.uadd(a1_row, b.constU32(k_off)));
            const b0_idx = b.uadd(cur_base, if (k_off == 0) b0_row else b.uadd(b0_row, b.constU32(k_off)));
            const b1_idx = b.uadd(cur_base, if (k_off == 0) b1_row else b.uadd(b1_row, b.constU32(k_off)));

            const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
            const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b0_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(acc00_v, b.coopMatMulAdd(mat_c_ty, ma0, mb0, b.loadVar(acc00_v, mat_c_ty), spv.CoopMatOperands.none));

            const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b1_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(acc01_v, b.coopMatMulAdd(mat_c_ty, ma0, mb1, b.loadVar(acc01_v, mat_c_ty), spv.CoopMatOperands.none));

            const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
            b.storeVar(acc11_v, b.coopMatMulAdd(mat_c_ty, ma1, mb1, b.loadVar(acc11_v, mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(acc10_v, b.coopMatMulAdd(mat_c_ty, ma1, mb0, b.loadVar(acc10_v, mat_c_ty), spv.CoopMatOperands.none));
        }

        // Commit prefetched VGPR tile to alternate LDS plane before single barrier.
        const st_if = b.ifBegin(has_next);
        emitStoreRegV4ToLds(&b, shared_a, b.uadd(nxt_base, lds_off0), b.loadVar(pf_a0_v, tv4u32));
        emitStoreRegV4ToLds(&b, shared_a, b.uadd(nxt_base, lds_off1), b.loadVar(pf_a1_v, tv4u32));
        emitStoreRegV4ToLds(&b, shared_b, b.uadd(nxt_base, lds_off0), b.loadVar(pf_b0_v, tv4u32));
        emitStoreRegV4ToLds(&b, shared_b, b.uadd(nxt_base, lds_off1), b.loadVar(pf_b1_v, tv4u32));
        b.ifEnd(st_if);

        b.workgroupBarrier();

        b.loopContinue(lp);
        b.storeVar(kt_v, next_kt);
        b.storeVar(buf_v, b.xor32(cur_buf, b.constU32(1)));
        b.loopEnd(lp);
    }
    b.ifEnd(has_k);

    emitWmmaEpilogue(&b, shared_c, mat_c_ty, c_base, wg_m0, wg_n0, m_dim, n_dim, .{ acc00_v, acc01_v, acc10_v, acc11_v }, tail_i);
    return try b.finish();
}

fn emitTfqQuantizeBits(a: std.mem.Allocator, comptime bits: u32) ![]u32 {
    var b = spv.Builder.init(a, TFQ3_QUANT_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const max_q_u: u32 = (@as(u32, 1) << bits) - 1;
    const max_q_f: f32 = @floatFromInt(max_q_u);
    const inv_max_q: f32 = 1.0 / max_q_f;

    const w_rot_base = b.loadSlot(0);
    const out_w_base = b.loadSlot(1);
    const out_s_base = b.loadSlot(2);
    const out_bi_base = b.loadSlot(3);
    const k_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);

    const n_blocks = b.shr32(k_dim, b.constU32(5));
    const total_blocks = b.umul(n_dim, n_blocks);
    const tid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(tid, total_blocks));
    b.ret();
    b.ifEnd(oob);

    const tid64 = b.u32ToU64(tid);
    const in_base = b.addrOff(w_rot_base, b.shlU64(tid64, 7));

    var xv: [8]u32 = undefined;
    var vmin = b.constF32(3.402823466e+38);
    var vmax = b.constF32(-3.402823466e+38);
    inline for (0..8) |vi| {
        xv[vi] = b.loadV4F32(b.addrOff(in_base, b.constU64(vi * 16)));
        inline for (0..4) |ci| {
            const val = b.compositeExtract(tf32, xv[vi], ci);
            vmin = b.fMin(vmin, val);
            vmax = b.fMax(vmax, val);
        }
    }

    const raw_scale = b.fmul(b.fsub(vmax, vmin), b.constF32(inv_max_q));
    const sc_h = b.fConvert(tf16, raw_scale);
    const bi_h = b.fConvert(tf16, vmin);
    const sc_f = b.fConvert(tf32, sc_h);
    const bi_f = b.fConvert(tf32, bi_h);
    const inv_sc = b.select(tf32, b.fGt(sc_f, b.constF32(0.0)), b.fdiv(b.constF32(1.0), sc_f), b.constF32(0.0));

    var words: [bits]u32 = undefined;
    inline for (0..bits) |wi| words[wi] = b.constU32(0);

    inline for (0..32) |i| {
        const val = b.compositeExtract(tf32, xv[i / 4], i % 4);
        const qf = b.fClamp(b.roundEven(b.fmul(b.fsub(val, bi_f), inv_sc)), b.constF32(0.0), b.constF32(max_q_f));
        const q = b.fToU(tu32, qf);

        const bit_pos: u32 = i * bits;
        const wi: u32 = bit_pos / 32;
        const sh: u32 = bit_pos % 32;
        if (sh + bits <= 32) {
            const shifted = if (sh == 0) q else b.shl32(q, b.constU32(sh));
            words[wi] = if (sh == 0) shifted else b.or32(words[wi], shifted);
        } else {
            const lo_bits: u32 = 32 - sh;
            const lo_mask: u32 = (@as(u32, 1) << lo_bits) - 1;
            const lo_part = b.shl32(b.and32(q, b.constU32(lo_mask)), b.constU32(sh));
            words[wi] = b.or32(words[wi], lo_part);
            words[wi + 1] = b.shr32(q, b.constU32(lo_bits));
        }
    }

    const out_w_addr = b.addrOff(out_w_base, b.mulU64(tid64, b.constU64(bits * 4)));
    inline for (0..bits) |wi| {
        b.storeU32(b.addrOff(out_w_addr, b.constU64(wi * 4)), words[wi]);
    }
    b.storeF16(b.addrOff(out_s_base, b.shlU64(tid64, 1)), sc_h);
    b.storeF16(b.addrOff(out_bi_base, b.shlU64(tid64, 1)), bi_h);

    return try b.finish();
}

// GPU data-free TFQ3 3-bit block quantizer (32 weights -> 3 u32 + f16 scale + f16 bias matching buildGemvTfq3): grid=(ceil(N*(K/32)/256), 1, 1), local=(256, 1, 1)
pub fn buildTfq3QuantizeBlock(a: std.mem.Allocator) ![]u32 {
    return emitTfqQuantizeBits(a, 3);
}

// Parameterized TFQ3 block quantizer supporting 3-bit, 4-bit, and 5-bit profiles: grid=(ceil(N*(K/32)/256), 1, 1), local=(256, 1, 1)
pub fn buildTfq3QuantizeBlockBits(a: std.mem.Allocator, bits: u32) ![]u32 {
    return switch (bits) {
        3 => emitTfqQuantizeBits(a, 3),
        4 => emitTfqQuantizeBits(a, 4),
        5 => emitTfqQuantizeBits(a, 5),
        else => error.UnsupportedBitWidth,
    };
}

fn extractTfqBits(b: *spv.Builder, words: []const u32, comptime bits: u32, comptime i: u32) u32 {
    const tu32 = b.typeU32();
    const bit_pos: u32 = i * bits;
    const wi: u32 = bit_pos / 32;
    const sh: u32 = bit_pos % 32;
    const mask: u32 = (@as(u32, 1) << bits) - 1;
    const q_u32 = if (sh + bits <= 32) blk: {
        if (sh == 0) {
            break :blk b.and32(words[wi], b.constU32(mask));
        } else if (sh + bits == 32) {
            break :blk b.shr32(words[wi], b.constU32(sh));
        } else {
            break :blk b.bitFieldUExtract(tu32, words[wi], b.constU32(sh), b.constU32(bits));
        }
    } else blk: {
        const lo_bits: u32 = 32 - sh;
        const hi_bits: u32 = bits - lo_bits;
        const hi_mask: u32 = (@as(u32, 1) << hi_bits) - 1;
        break :blk b.or32(
            b.shr32(words[wi], b.constU32(sh)),
            b.shl32(b.and32(words[wi + 1], b.constU32(hi_mask)), b.constU32(lo_bits)),
        );
    };
    return b.uToF(b.typeF32(), q_u32);
}

fn emitGemvTfqBits(a: std.mem.Allocator, comptime bits: u32) ![]u32 {
    var b = spv.Builder.init(a, 32, QK4_ROWS_PER_WG, 1);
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
    const row_words = b.umul(n_blocks, b.constU32(bits));
    const w_row = b.addr2D(w_base, row, row_words, b.constU32(0), 2);
    const s_row = b.addr2D(s_base, row, n_blocks, b.constU32(0), 1);
    const bi_row = b.addr2D(bi_base, row, n_blocks, b.constU32(0), 1);

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const bi_v = b.declVarInit(tu32, lane);

    const lp = b.loopBegin();
    const b_idx = b.loadVar(bi_v, tu32);
    b.loopCond(lp, b.uLt(b_idx, n_blocks));

    const w_off = b.umul(b_idx, b.constU32(bits));
    var w_arr: [bits]u32 = undefined;
    inline for (0..bits) |wi| {
        const w_idx = if (wi == 0) w_off else b.uadd(w_off, b.constU32(wi));
        w_arr[wi] = b.loadU32(b.addrU32(w_row, w_idx));
    }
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
            dq = b.fma(xe, extractTfqBits(&b, &w_arr, bits, elem_i), dq);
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

// Parameterized wave32 TFQ3 GEMV supporting 3-bit, 4-bit, and 5-bit block-32 streams: grid=(ceil(N/4), 1, 1), local=(32, 4, 1)
pub fn buildGemvTfq3Bits(a: std.mem.Allocator, bits: u32) ![]u32 {
    return switch (bits) {
        3 => emitGemvTfqBits(a, 3),
        4 => emitGemvTfqBits(a, 4),
        5 => emitGemvTfqBits(a, 5),
        else => error.UnsupportedBitWidth,
    };
}

// Convert BF16 (0), FP16 (1), or F32 (2) weight tensor chunk to F32 for GPU FWHT-128: grid=(ceil(count/256), 1, 1), local=(256, 1, 1)
pub fn buildCastToF32(a: std.mem.Allocator, src_dtype: u32) ![]u32 {
    if (src_dtype > 2) return error.UnsupportedDType;

    var b = spv.Builder.init(a, CAST_WG_SIZE, 1, 1);
    defer b.deinit();

    const src_base = b.loadSlot(0);
    const dst_base = b.loadSlot(1);
    const count = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    const val = if (src_dtype == 0)
        b.loadBf16AsF32(b.addrU16(src_base, gid))
    else if (src_dtype == 1)
        b.loadF16AsF32(b.addrF16(src_base, gid))
    else
        b.loadF32(b.addrF32(src_base, gid));

    b.storeF32(b.addrF32(dst_base, gid), val);
    return try b.finish();
}

test "validate all pack and double-buf wmma spirv modules" {
    const a = std.testing.allocator;

    inline for (.{ 32, 64, 128 }) |gs| {
        inline for (.{ false, true }) |is_bf16| {
            const kp = try buildPackQk4(a, gs, is_bf16);
            defer a.free(kp);
            try spv.validateModule(kp);
        }
    }

    const kgv = try buildGemvQk4(a);
    defer a.free(kgv);
    try spv.validateModule(kgv);

    const kgv2 = try buildGemvQk4Row2(a);
    defer a.free(kgv2);
    try spv.validateModule(kgv2);

    const kgm8 = try buildGemmQk4M8(a);
    defer a.free(kgm8);
    try spv.validateModule(kgm8);

    const kwq = try buildGemmWmmaQk4(a);
    defer a.free(kwq);
    try spv.validateModule(kwq);

    const kwq16 = try buildGemmWmmaQk4M16(a);
    defer a.free(kwq16);
    try spv.validateModule(kwq16);

    const kwq16_v4 = try buildGemmWmmaQk4M16V4(a);
    defer a.free(kwq16_v4);
    try spv.validateModule(kwq16_v4);

    const kskr = try buildSplitKReduce(a);
    defer a.free(kskr);
    try spv.validateModule(kskr);

    const kdb = try buildGemmWmmaF16DoubleBuf(a);
    defer a.free(kdb);
    try spv.validateModule(kdb);

    const kt3 = try buildTfq3QuantizeBlock(a);
    defer a.free(kt3);
    try spv.validateModule(kt3);

    inline for (.{ 3, 4, 5 }) |bits| {
        const kqb = try buildTfq3QuantizeBlockBits(a, bits);
        defer a.free(kqb);
        try spv.validateModule(kqb);

        const kgb = try buildGemvTfq3Bits(a, bits);
        defer a.free(kgb);
        try spv.validateModule(kgb);
    }

    inline for (.{ 0, 1, 2 }) |dt| {
        const kc = try buildCastToF32(a, dt);
        defer a.free(kc);
        try spv.validateModule(kc);
    }

    try std.testing.expectEqual(@as(u32, 0x8000_0000), SPLITK_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 8), QK4_ROW2_ROWS_PER_WG);
    try std.testing.expectEqual(@as(usize, 144), qk4ByteSize(1, 256));
    try std.testing.expectEqual(@as(usize, 4096 * 16 * 144), qk4ByteSize(4096, 4096));
    try std.testing.expect(canPackQk4(256, 64));
    try std.testing.expect(!canPackQk4(128, 64));
}

test "wave17 gemv qk4 row2 spirv invariants and bit-identical parity" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 8), QK4_ROW2_ROWS_PER_WG);

    const words = try buildGemvQk4Row2(a);
    defer a.free(words);
    try spv.validateModule(words);

    var lx: u32 = 0;
    var ly: u32 = 0;
    var lz: u32 = 0;
    var wg_vars: u32 = 0;
    var barriers: u32 = 0;
    var total_loops: u32 = 0;
    var dont_unroll_loops: u32 = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (op == spv.Op.execution_mode and wc >= 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
            lx = words[pos + 3];
            ly = words[pos + 4];
            lz = words[pos + 5];
        } else if (op == spv.Op.variable and wc >= 4 and words[pos + 3] == spv.StorageClass.workgroup) {
            wg_vars += 1;
        } else if (op == spv.Op.control_barrier) {
            barriers += 1;
        } else if (op == spv.Op.loop_merge and wc >= 4) {
            total_loops += 1;
            if ((words[pos + 3] & 0x2) != 0) dont_unroll_loops += 1;
        }
        pos += wc;
    }
    try std.testing.expectEqual(@as(u32, 32), lx);
    try std.testing.expectEqual(@as(u32, 4), ly);
    try std.testing.expectEqual(@as(u32, 1), lz);
    try std.testing.expectEqual(@as(u32, 0), wg_vars);
    try std.testing.expectEqual(@as(u32, 0), barriers);
    try std.testing.expectEqual(@as(u32, 2), total_loops);
    try std.testing.expectEqual(total_loops, dont_unroll_loops);

    var rng: u32 = 0x73519BD3;
    const nextU32 = struct {
        fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.*;
        }
    }.f;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            const u = nextU32(s);
            return ((@as(f32, @floatFromInt(u >> 8)) / 16777216.0) * 2.0 - 1.0) * 1.25;
        }
    }.f;

    const k_dims = [_]usize{ 256, 1024, 2304, 3072 };
    const n_dims = [_]usize{ 1, 2, 7, 8, 9, 15, 16, 17 };

    for (k_dims) |k_dim| {
        const n_tiles = k_dim / QK4_TILE_ELEMS;
        const n_tiles_4 = n_tiles & ~@as(usize, 3);
        const x = try a.alloc(f32, k_dim);
        defer a.free(x);
        for (0..k_dim) |k| x[k] = nextF32(&rng);

        for (n_dims) |n_dim| {
            const hdrs = try a.alloc([4][2]f32, n_dim * n_tiles);
            defer a.free(hdrs);
            const payload = try a.alloc([32]u32, n_dim * n_tiles);
            defer a.free(payload);

            for (0..n_dim * n_tiles) |ti| {
                for (0..4) |s| {
                    const sc_h: f16 = @floatCast(@abs(nextF32(&rng)) * 0.25 + 0.01);
                    const bi_h: f16 = @floatCast(nextF32(&rng) * 0.5);
                    hdrs[ti][s] = .{ @floatCast(sc_h), @floatCast(bi_h) };
                }
                for (0..32) |w| payload[ti][w] = nextU32(&rng);
            }

            const y_ref = try a.alloc(f32, n_dim);
            defer a.free(y_ref);
            const y_row1 = try a.alloc(f32, n_dim);
            defer a.free(y_row1);
            const y_row2 = try a.alloc(f32, n_dim);
            defer a.free(y_row2);
            @memset(y_row2, -9999.0);

            for (0..n_dim) |r| {
                var sum: f64 = 0.0;
                for (0..n_tiles) |t| {
                    const ti = r * n_tiles + t;
                    for (0..32) |w| {
                        const sb = hdrs[ti][w / 8];
                        const word = payload[ti][w];
                        for (0..8) |ni| {
                            const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                            const wval: f64 = @as(f64, q) * @as(f64, sb[0]) + @as(f64, sb[1]);
                            sum += wval * @as(f64, x[t * QK4_TILE_ELEMS + w * 8 + ni]);
                        }
                    }
                }
                y_ref[r] = @floatCast(sum);
            }

            // Simulate exact lane-level execution of 1-row buildGemvQk4 for bit-for-bit comparison.
            for (0..n_dim) |r| {
                var lane_acc: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    var acc: f32 = 0.0;
                    const tile_in_4 = lane >> 3;
                    const v4_in_tile = lane & 7;
                    const sub_fast = v4_in_tile >> 1;
                    var tf: usize = 0;
                    while (tf < n_tiles_4) : (tf += 4) {
                        const ti = r * n_tiles + tf + tile_in_4;
                        const sb = hdrs[ti][sub_fast];
                        var dq: f32 = 0.0;
                        var sx: f32 = 0.0;
                        const k0 = tf * 256 + lane * 32;
                        for (0..4) |wi| {
                            const word = payload[ti][v4_in_tile * 4 + wi];
                            const kw = k0 + wi * 8;
                            for (0..8) |ni| {
                                const xv = x[kw + ni];
                                const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                dq = @mulAdd(f32, xv, q, dq);
                            }
                            const s0 = (x[kw] + x[kw + 1]) + (x[kw + 2] + x[kw + 3]);
                            const s1 = (x[kw + 4] + x[kw + 5]) + (x[kw + 6] + x[kw + 7]);
                            sx += s0 + s1;
                        }
                        acc = @mulAdd(f32, sb[0], dq, @mulAdd(f32, sb[1], sx, acc));
                    }
                    var tt = tf;
                    while (tt < n_tiles) : (tt += 1) {
                        const ti = r * n_tiles + tt;
                        const sb = hdrs[ti][tile_in_4];
                        const word = payload[ti][lane];
                        const kw = tt * 256 + lane * 8;
                        var dq: f32 = 0.0;
                        for (0..8) |ni| {
                            const xv = x[kw + ni];
                            const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                            dq = @mulAdd(f32, xv, q, dq);
                        }
                        const s0 = (x[kw] + x[kw + 1]) + (x[kw + 2] + x[kw + 3]);
                        const s1 = (x[kw + 4] + x[kw + 5]) + (x[kw + 6] + x[kw + 7]);
                        acc = @mulAdd(f32, sb[0], dq, @mulAdd(f32, sb[1], s0 + s1, acc));
                    }
                    lane_acc[lane] = acc;
                }
                for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
                    var next_acc: [32]f32 = undefined;
                    for (0..32) |l| next_acc[l] = lane_acc[l] + lane_acc[l ^ mask];
                    lane_acc = next_acc;
                }
                y_row1[r] = lane_acc[0];
            }

            // Simulate exact workgroup/wave execution of 2-row-per-wave buildGemvQk4Row2.
            const grid_x = ceilDiv(@intCast(n_dim), QK4_ROW2_ROWS_PER_WG);
            for (0..grid_x) |wg_x| {
                for (0..4) |wave_y| {
                    const r0 = wg_x * 8 + wave_y * 2;
                    const r1 = r0 + 1;
                    if (r0 >= n_dim) continue;
                    const r1_ok = r1 < n_dim;
                    var lane_acc0: [32]f32 = @splat(0.0);
                    var lane_acc1: [32]f32 = @splat(0.0);
                    for (0..32) |lane| {
                        var acc0: f32 = 0.0;
                        var acc1: f32 = 0.0;
                        const tile_in_4 = lane >> 3;
                        const v4_in_tile = lane & 7;
                        const sub_fast = v4_in_tile >> 1;
                        var tf: usize = 0;
                        while (tf < n_tiles_4) : (tf += 4) {
                            const ti0 = r0 * n_tiles + tf + tile_in_4;
                            const sb0 = hdrs[ti0][sub_fast];
                            const sb1 = if (r1_ok) hdrs[r1 * n_tiles + tf + tile_in_4][sub_fast] else .{ 0.0, 0.0 };
                            var dq0: f32 = 0.0;
                            var dq1: f32 = 0.0;
                            var sx: f32 = 0.0;
                            const k0 = tf * 256 + lane * 32;
                            for (0..4) |wi| {
                                const w0 = payload[ti0][v4_in_tile * 4 + wi];
                                const w1 = if (r1_ok) payload[r1 * n_tiles + tf + tile_in_4][v4_in_tile * 4 + wi] else 0;
                                const kw = k0 + wi * 8;
                                const s0 = (x[kw] + x[kw + 1]) + (x[kw + 2] + x[kw + 3]);
                                const s1 = (x[kw + 4] + x[kw + 5]) + (x[kw + 6] + x[kw + 7]);
                                sx += s0 + s1;
                                for (0..8) |ni| {
                                    const xv = x[kw + ni];
                                    const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                    dq0 = @mulAdd(f32, xv, q0, dq0);
                                    dq1 = @mulAdd(f32, xv, q1, dq1);
                                }
                            }
                            acc0 = @mulAdd(f32, sb0[0], dq0, @mulAdd(f32, sb0[1], sx, acc0));
                            acc1 = @mulAdd(f32, sb1[0], dq1, @mulAdd(f32, sb1[1], sx, acc1));
                        }
                        var tt = tf;
                        while (tt < n_tiles) : (tt += 1) {
                            const ti0 = r0 * n_tiles + tt;
                            const sb0 = hdrs[ti0][tile_in_4];
                            const w0 = payload[ti0][lane];
                            const sb1 = if (r1_ok) hdrs[r1 * n_tiles + tt][tile_in_4] else .{ 0.0, 0.0 };
                            const w1 = if (r1_ok) payload[r1 * n_tiles + tt][lane] else 0;
                            const kw = tt * 256 + lane * 8;
                            const s0 = (x[kw] + x[kw + 1]) + (x[kw + 2] + x[kw + 3]);
                            const s1 = (x[kw + 4] + x[kw + 5]) + (x[kw + 6] + x[kw + 7]);
                            const sx = s0 + s1;
                            var dq0: f32 = 0.0;
                            var dq1: f32 = 0.0;
                            for (0..8) |ni| {
                                const xv = x[kw + ni];
                                const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                dq0 = @mulAdd(f32, xv, q0, dq0);
                                dq1 = @mulAdd(f32, xv, q1, dq1);
                            }
                            acc0 = @mulAdd(f32, sb0[0], dq0, @mulAdd(f32, sb0[1], sx, acc0));
                            acc1 = @mulAdd(f32, sb1[0], dq1, @mulAdd(f32, sb1[1], sx, acc1));
                        }
                        lane_acc0[lane] = acc0;
                        lane_acc1[lane] = acc1;
                    }
                    for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
                        var n0: [32]f32 = undefined;
                        var n1: [32]f32 = undefined;
                        for (0..32) |l| {
                            n0[l] = lane_acc0[l] + lane_acc0[l ^ mask];
                            n1[l] = lane_acc1[l] + lane_acc1[l ^ mask];
                        }
                        lane_acc0 = n0;
                        lane_acc1 = n1;
                    }
                    y_row2[r0] = lane_acc0[0];
                    if (r1_ok) y_row2[r1] = lane_acc1[0];
                }
            }

            for (0..n_dim) |r| {
                try std.testing.expectEqual(@as(u32, @bitCast(y_row1[r])), @as(u32, @bitCast(y_row2[r])));
                try std.testing.expect(@abs(y_row2[r] - y_ref[r]) <= 1e-3);
            }
        }
    }
}

const PackWmmaSpvStats = struct {
    local_x: u32 = 0,
    local_y: u32 = 0,
    local_z: u32 = 0,
    lds_bytes: u32 = 0,
    wg_v4u32_arr_count: u32 = 0,
    wg_f16_arr_count: u32 = 0,
    wg_f32_arr_count: u32 = 0,
    wg_v4u32_store_count: u32 = 0,
    wg_f16_store_count: u32 = 0,
    u_to_f_count: u32 = 0,
    has_const_6400: bool = false,
    has_const_e400: bool = false,
    v2f16_fadd_count: u32 = 0,
    v2f16_fma_count: u32 = 0,
    dont_unroll_loops: u32 = 0,
    coop_load_count: u32 = 0,
    coop_load_stride9_count: u32 = 0,
    coop_load_row_major: u32 = 0,
    coop_load_col_major: u32 = 0,
    coop_mul_count: u32 = 0,
    coop_store_count: u32 = 0,
    barrier_count: u32 = 0,
    v4u32_align16_loads: u32 = 0,
    max_push_slot: u32 = 0,
};

fn inspectPackWmmaModule(a: std.mem.Allocator, words: []const u32) !PackWmmaSpvStats {
    try spv.validateModule(words);
    const bound: usize = words[3];
    const TypeKind = enum(u8) { none, int_ty, float_ty, vec_ty, arr_ty, ptr_ty, coop_mat_ty, other };

    const type_kind = try a.alloc(TypeKind, bound);
    defer a.free(type_kind);
    @memset(type_kind, .none);
    const type_bits = try a.alloc(u32, bound);
    defer a.free(type_bits);
    @memset(type_bits, 0);
    const type_elem = try a.alloc(u32, bound);
    defer a.free(type_elem);
    @memset(type_elem, 0);
    const type_vec_len = try a.alloc(u32, bound);
    defer a.free(type_vec_len);
    @memset(type_vec_len, 0);
    const type_size = try a.alloc(u32, bound);
    defer a.free(type_size);
    @memset(type_size, 0);
    const ptr_sc = try a.alloc(u32, bound);
    defer a.free(ptr_sc);
    @memset(ptr_sc, 0);
    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);
    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);
    const id_type = try a.alloc(u32, bound);
    defer a.free(id_type);
    @memset(id_type, 0);
    const global_def = try a.alloc(bool, bound);
    defer a.free(global_def);
    @memset(global_def, false);
    const label_to_blk = try a.alloc(i32, bound);
    defer a.free(label_to_blk);
    @memset(label_to_blk, -1);

    var stats: PackWmmaSpvStats = .{};
    var push_var_id: u32 = 0;
    var fn_start_pos: usize = 0;
    var fn_end_pos: usize = 0;
    var in_fn = false;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u32 = hdr & 0xFFFF;
        const inst = words[pos .. pos + wc];

        if (!in_fn) {
            switch (op) {
                spv.Op.ext_inst_import => global_def[inst[1]] = true,
                spv.Op.execution_mode => {
                    if (wc >= 6 and inst[2] == spv.ExecutionMode.local_size) {
                        stats.local_x = inst[3];
                        stats.local_y = inst[4];
                        stats.local_z = inst[5];
                    }
                },
                spv.Op.type_void, spv.Op.type_bool, spv.Op.type_struct, spv.Op.type_function => {
                    type_kind[inst[1]] = .other;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_int => {
                    type_kind[inst[1]] = .int_ty;
                    type_bits[inst[1]] = inst[2];
                    type_size[inst[1]] = inst[2] / 8;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_float => {
                    type_kind[inst[1]] = .float_ty;
                    type_bits[inst[1]] = inst[2];
                    type_size[inst[1]] = inst[2] / 8;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_vector => {
                    type_kind[inst[1]] = .vec_ty;
                    type_elem[inst[1]] = inst[2];
                    type_vec_len[inst[1]] = inst[3];
                    type_size[inst[1]] = type_size[inst[2]] * inst[3];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_array => {
                    type_kind[inst[1]] = .arr_ty;
                    type_elem[inst[1]] = inst[2];
                    type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_pointer => {
                    type_kind[inst[1]] = .ptr_ty;
                    ptr_sc[inst[1]] = inst[2];
                    ptr_pointee[inst[1]] = inst[3];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_coop_mat_khr => {
                    type_kind[inst[1]] = .coop_mat_ty;
                    type_elem[inst[1]] = inst[2];
                    global_def[inst[1]] = true;
                },
                spv.Op.constant => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (wc == 4) {
                        const_u32[inst[2]] = inst[3];
                        if (type_kind[inst[1]] == .int_ty and type_bits[inst[1]] == 32) {
                            if (inst[3] == 0x6400_6400) stats.has_const_6400 = true;
                            if (inst[3] == 0xE400_E400) stats.has_const_e400 = true;
                        }
                    }
                },
                spv.Op.constant_true, spv.Op.constant_false, spv.Op.constant_composite, spv.Op.constant_null => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                },
                spv.Op.variable => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (inst[3] == spv.StorageClass.workgroup) {
                        const pt = ptr_pointee[inst[1]];
                        stats.lds_bytes += type_size[pt];
                        if (type_kind[pt] == .arr_ty) {
                            const et = type_elem[pt];
                            if (type_kind[et] == .vec_ty and type_vec_len[et] == 4 and type_kind[type_elem[et]] == .int_ty and type_bits[type_elem[et]] == 32) {
                                stats.wg_v4u32_arr_count += 1;
                            } else if (type_kind[et] == .float_ty and type_bits[et] == 16) {
                                stats.wg_f16_arr_count += 1;
                            } else if (type_kind[et] == .float_ty and type_bits[et] == 32) {
                                stats.wg_f32_arr_count += 1;
                            }
                        }
                    } else if (inst[3] == spv.StorageClass.push_constant) {
                        push_var_id = inst[2];
                    }
                },
                spv.Op.function => {
                    global_def[inst[2]] = true;
                    in_fn = true;
                    fn_start_pos = pos + wc;
                },
                else => {},
            }
        } else if (op == spv.Op.function_end) {
            fn_end_pos = pos;
            in_fn = false;
        }
        pos += wc;
    }
    if (fn_start_pos == 0 or fn_end_pos <= fn_start_pos) return error.MissingFunctionBody;

    var blk_starts: std.ArrayList(usize) = .empty;
    defer blk_starts.deinit(a);
    var blk_ends: std.ArrayList(usize) = .empty;
    defer blk_ends.deinit(a);
    var blk_succ0: std.ArrayList(i32) = .empty;
    defer blk_succ0.deinit(a);
    var blk_succ1: std.ArrayList(i32) = .empty;
    defer blk_succ1.deinit(a);

    var cur_blk: i32 = -1;
    var blk_terminated = true;
    pos = fn_start_pos;
    while (pos < fn_end_pos) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u32 = hdr & 0xFFFF;
        const inst = words[pos .. pos + wc];
        if (op == spv.Op.label) {
            if (!blk_terminated) return error.MissingBlockTerminator;
            if (cur_blk >= 0) blk_ends.items[@intCast(cur_blk)] = pos;
            cur_blk = @intCast(blk_starts.items.len);
            if (inst[1] >= bound or label_to_blk[inst[1]] != -1) return error.BadLabel;
            label_to_blk[inst[1]] = cur_blk;
            try blk_starts.append(a, pos);
            try blk_ends.append(a, fn_end_pos);
            try blk_succ0.append(a, -1);
            try blk_succ1.append(a, -1);
            blk_terminated = false;
        } else {
            if (cur_blk < 0 or blk_terminated) return error.InstructionOutsideBlock;
            switch (op) {
                spv.Op.branch => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[1]);
                    blk_terminated = true;
                },
                spv.Op.branch_conditional => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[2]);
                    blk_succ1.items[@intCast(cur_blk)] = @intCast(inst[3]);
                    blk_terminated = true;
                },
                spv.Op.ret => blk_terminated = true,
                else => {},
            }
        }
        pos += wc;
    }
    if (!blk_terminated or blk_starts.items.len == 0) return error.UnterminatedFunction;
    blk_ends.items[@intCast(cur_blk)] = fn_end_pos;

    const num_blks = blk_starts.items.len;
    for (0..num_blks) |bi| {
        if (blk_succ0.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ0.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ0.items[bi] = label_to_blk[lid];
        }
        if (blk_succ1.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ1.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ1.items[bi] = label_to_blk[lid];
        }
    }

    const visited = try a.alloc(bool, num_blks);
    defer a.free(visited);
    @memset(visited, false);
    const preds_lists = try a.alloc(std.ArrayList(usize), num_blks);
    defer {
        for (preds_lists) |*l| l.deinit(a);
        a.free(preds_lists);
    }
    for (preds_lists) |*l| l.* = .empty;

    var dfs_stack: std.ArrayList(usize) = .empty;
    defer dfs_stack.deinit(a);
    try dfs_stack.append(a, 0);
    visited[0] = true;
    while (dfs_stack.items.len > 0) {
        const u = dfs_stack.pop().?;
        for ([_]i32{ blk_succ0.items[u], blk_succ1.items[u] }) |sv| {
            if (sv >= 0) {
                const v: usize = @intCast(sv);
                try preds_lists[v].append(a, u);
                if (!visited[v]) {
                    visited[v] = true;
                    try dfs_stack.append(a, v);
                }
            }
        }
    }

    const dom_words = (num_blks + 63) / 64;
    const dom = try a.alloc(u64, num_blks * dom_words);
    defer a.free(dom);
    @memset(dom, ~@as(u64, 0));
    @memset(dom[0..dom_words], 0);
    dom[0] = 1;
    var changed = true;
    while (changed) {
        changed = false;
        for (1..num_blks) |bi| {
            if (!visited[bi] or preds_lists[bi].items.len == 0) continue;
            for (0..dom_words) |wi| {
                var inter: u64 = ~@as(u64, 0);
                for (preds_lists[bi].items) |p| inter &= dom[p * dom_words + wi];
                if (wi == bi / 64) inter |= (@as(u64, 1) << @intCast(bi & 63));
                if (dom[bi * dom_words + wi] != inter) {
                    dom[bi * dom_words + wi] = inter;
                    changed = true;
                }
            }
        }
    }

    const def_blk = try a.alloc(i32, bound);
    defer a.free(def_blk);
    @memset(def_blk, -1);
    const def_pos = try a.alloc(usize, bound);
    defer a.free(def_pos);
    @memset(def_pos, 0);

    for (0..num_blks) |bi| {
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];

            if (op == spv.Op.loop_merge) {
                if (wc >= 4 and (inst[3] & 0x2) != 0) stats.dont_unroll_loops += 1;
            } else if (op == spv.Op.control_barrier) {
                stats.barrier_count += 1;
            } else if (op == spv.Op.convert_u_to_f) {
                stats.u_to_f_count += 1;
            } else if (op == spv.Op.coop_mat_load_khr) {
                stats.coop_load_count += 1;
                if (const_u32[inst[4]] == spv.CoopMatLayout.row_major) stats.coop_load_row_major += 1;
                if (const_u32[inst[4]] == spv.CoopMatLayout.col_major) stats.coop_load_col_major += 1;
                if (const_u32[inst[5]] == 9) stats.coop_load_stride9_count += 1;
            } else if (op == spv.Op.coop_mat_store_khr) {
                stats.coop_store_count += 1;
            } else if (op == spv.Op.coop_mat_mul_add_khr) {
                stats.coop_mul_count += 1;
            } else if (op == spv.Op.f_add) {
                const rt = inst[1];
                if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 2 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 16) {
                    stats.v2f16_fadd_count += 1;
                }
            } else if (op == spv.Op.ext_inst and wc >= 5 and inst[4] == spv.Glsl.fma) {
                const rt = inst[1];
                if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 2 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 16) {
                    stats.v2f16_fma_count += 1;
                }
            } else if (op == spv.Op.access_chain and push_var_id != 0 and wc >= 6 and inst[3] == push_var_id) {
                const slot_val = const_u32[inst[5]];
                if (slot_val > stats.max_push_slot) stats.max_push_slot = slot_val;
            } else if (op == spv.Op.load) {
                const rt = inst[1];
                if (wc >= 6 and (inst[4] & 0x2) != 0 and inst[5] == 16) {
                    if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                        stats.v4u32_align16_loads += 1;
                    }
                }
            }

            const has_res = switch (op) {
                spv.Op.label, spv.Op.store, spv.Op.branch, spv.Op.branch_conditional, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.control_barrier, spv.Op.ret, spv.Op.coop_mat_store_khr => false,
                else => true,
            };
            if (has_res) {
                const rid = inst[2];
                if (rid >= bound or global_def[rid] or def_blk[rid] != -1) return error.DuplicateResultId;
                def_blk[rid] = @intCast(bi);
                def_pos[rid] = pos;
                id_type[rid] = inst[1];
            }
            pos += wc;
        }
    }

    for (0..num_blks) |bi| {
        if (!visited[bi]) continue;
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];

            var first_op: usize = 0;
            var last_op: usize = 0;
            switch (op) {
                spv.Op.label, spv.Op.branch, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.ret, spv.Op.variable => {},
                spv.Op.branch_conditional => {
                    first_op = 1;
                    last_op = 2;
                },
                spv.Op.store => {
                    first_op = 1;
                    last_op = 3;
                    const pty = id_type[inst[1]];
                    if (type_kind[pty] == .ptr_ty and ptr_sc[pty] == spv.StorageClass.workgroup) {
                        const pe = ptr_pointee[pty];
                        if (type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32) {
                            stats.wg_v4u32_store_count += 1;
                        } else if (type_kind[pe] == .float_ty and type_bits[pe] == 16) {
                            stats.wg_f16_store_count += 1;
                        }
                    }
                },
                spv.Op.load => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.control_barrier => {
                    first_op = 1;
                    last_op = 4;
                },
                spv.Op.coop_mat_load_khr => {
                    first_op = 3;
                    last_op = 6;
                },
                spv.Op.coop_mat_store_khr => {
                    first_op = 1;
                    last_op = 5;
                },
                spv.Op.coop_mat_mul_add_khr => {
                    first_op = 3;
                    last_op = 6;
                },
                spv.Op.composite_extract => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.ext_inst => {
                    first_op = 5;
                    last_op = wc;
                },
                else => {
                    first_op = 3;
                    last_op = wc;
                },
            }

            var oi = first_op;
            while (oi < last_op) : (oi += 1) {
                const oid = inst[oi];
                if (oid >= bound) return error.OperandOutOfBound;
                if (global_def[oid]) continue;
                const db = def_blk[oid];
                if (db < 0) return error.UndefinedOperand;
                const dbu: usize = @intCast(db);
                if (dbu == bi) {
                    if (def_pos[oid] >= pos) return error.SsaUseBeforeDef;
                } else {
                    if (((dom[bi * dom_words + (dbu / 64)] >> @intCast(dbu & 63)) & 1) == 0) return error.SsaNotDominated;
                }
            }
            pos += wc;
        }
    }
    return stats;
}

fn packF16PairU32Ref(lo: f16, hi: f16) u32 {
    const lo_u: u32 = @as(u16, @bitCast(lo));
    const hi_u: u32 = @as(u16, @bitCast(hi));
    return lo_u | (hi_u << 16);
}

fn dequantQk4WordScalarRef(word: u32, hdr: u32) [4]u32 {
    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
    var out: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const q0: f16 = @floatFromInt((word >> @intCast(pi * 8)) & 0xF);
        const q1: f16 = @floatFromInt((word >> @intCast(pi * 8 + 4)) & 0xF);
        const r0: f16 = @mulAdd(f16, q0, sc_h, bi_h);
        const r1: f16 = @mulAdd(f16, q1, sc_h, bi_h);
        out[pi] = packF16PairU32Ref(r0, r1);
    }
    return out;
}

fn dequantQk4WordBitTrickRef(word: u32, hdr: u32) [4]u32 {
    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
    const c_bias: u32 = 0x6400_6400;
    const neg1024_lo: f16 = @bitCast(@as(u16, @truncate(@as(u32, 0xE400_E400))));
    const neg1024_hi: f16 = @bitCast(@as(u16, @truncate(@as(u32, 0xE400_E400) >> 16)));
    var out: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const lo: u32 = switch (pi) {
            0 => word & 0x0000_000F,
            1 => (word >> 8) & 0x0000_000F,
            2 => (word >> 16) & 0x0000_000F,
            3 => (word >> 24) & 0x0000_000F,
            else => unreachable,
        };
        const hi: u32 = switch (pi) {
            0 => (word << 12) & 0x000F_0000,
            1 => (word << 4) & 0x000F_0000,
            2 => (word >> 4) & 0x000F_0000,
            3 => (word >> 12) & 0x000F_0000,
            else => unreachable,
        };
        const bits = (lo | hi) | c_bias;
        const b_lo: f16 = @bitCast(@as(u16, @truncate(bits)));
        const b_hi: f16 = @bitCast(@as(u16, @truncate(bits >> 16)));
        const q0: f16 = b_lo + neg1024_lo;
        const q1: f16 = b_hi + neg1024_hi;
        const r0: f16 = @mulAdd(f16, q0, sc_h, bi_h);
        const r1: f16 = @mulAdd(f16, q1, sc_h, bi_h);
        out[pi] = packF16PairU32Ref(r0, r1);
    }
    return out;
}

fn readLdsV4F16Ref(lds: []const [4]u32, stride_v4: usize, row: usize, ks_v4: usize, ki: usize) f16 {
    const v4 = lds[row * stride_v4 + ks_v4 + (ki >> 3)];
    const u = v4[(ki >> 1) & 3];
    const h_bits: u16 = if ((ki & 1) == 0) @truncate(u) else @truncate(u >> 16);
    return @bitCast(h_bits);
}

fn simulateGemmWmmaQk4M16V4(
    a_f16: []const f16,
    w_hdr: []const [4]u32,
    w_pay: []const [32]u32,
    c_partials: []f32,
    m_dim: usize,
    n_dim: usize,
    k_dim: usize,
    split_k: usize,
    n_tiles_stride: usize,
) void {
    const sa_stride_v4: usize = 9;
    const sb_stride_v4: usize = 9;
    const grid_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N);
    const grid_y = ceilDiv(@intCast(m_dim), WMMA_M16_TILE_M);
    const eff_sk = @max(split_k, 1);
    const k_aligned8 = (k_dim & 7) == 0;
    const n_k64 = (k_dim + 63) >> 6;
    const blk_per_sk = (n_k64 + eff_sk - 1) / eff_sk;

    const loadTileRegs = struct {
        fn run(
            a_buf: []const f16,
            hdr_buf: []const [4]u32,
            pay_buf: []const [32]u32,
            m_d: usize,
            n_d: usize,
            k_d: usize,
            nt_stride: usize,
            wg_m0: usize,
            wg_n0: usize,
            kt_val: usize,
            full_k: bool,
            reg_a: *[128][4]u32,
            reg_hdr: *[128]u32,
            reg_b: *[128][4]u32,
        ) void {
            for (0..128) |tid| {
                const a_lr = tid >> 3;
                const a_col = (tid & 7) << 3;
                const a_gm = wg_m0 + a_lr;
                if (a_gm < m_d and full_k) {
                    var v4: [4]u32 = undefined;
                    for (0..4) |wi| {
                        const c0 = kt_val + a_col + wi * 2;
                        v4[wi] = packF16PairU32Ref(a_buf[a_gm * k_d + c0], a_buf[a_gm * k_d + c0 + 1]);
                    }
                    reg_a[tid] = v4;
                } else {
                    reg_a[tid] = .{ 0, 0, 0, 0 };
                }

                const b_ln = tid >> 1;
                const b_half = tid & 1;
                const b_col = b_half << 5;
                const b_gn = wg_n0 + b_ln;
                if (b_gn < n_d and kt_val + b_col < k_d) {
                    const t_col = kt_val >> 8;
                    const sub = (kt_val >> 6) & 3;
                    const ti = b_gn * nt_stride + t_col;
                    reg_hdr[tid] = hdr_buf[ti][sub];
                    const w_base = sub * 8 + b_half * 4;
                    reg_b[tid] = .{ pay_buf[ti][w_base], pay_buf[ti][w_base + 1], pay_buf[ti][w_base + 2], pay_buf[ti][w_base + 3] };
                } else {
                    reg_hdr[tid] = 0;
                    reg_b[tid] = .{ 0, 0, 0, 0 };
                }
            }
        }
    }.run;

    const commitTileLds = struct {
        fn run(
            a_buf: []const f16,
            m_d: usize,
            k_d: usize,
            wg_m0: usize,
            kt_val: usize,
            full_k: bool,
            reg_a: *const [128][4]u32,
            reg_hdr: *const [128]u32,
            reg_b: *const [128][4]u32,
            shared_a: *[WMMA_M16_TILE_M * sa_stride_v4][4]u32,
            shared_b: *[WMMA_TILE_N * sb_stride_v4][4]u32,
        ) void {
            for (0..128) |tid| {
                const a_lr = tid >> 3;
                const a_col_v4 = tid & 7;
                const a_col = a_col_v4 << 3;
                const a_gm = wg_m0 + a_lr;
                const a_idx = a_lr * sa_stride_v4 + a_col_v4;
                if (full_k) {
                    shared_a[a_idx] = reg_a[tid];
                } else {
                    var words: [4]u32 = undefined;
                    for (0..4) |pi| {
                        const c0 = kt_val + a_col + pi * 2;
                        const c1 = c0 + 1;
                        const f0: f16 = if (a_gm < m_d and c0 < k_d) a_buf[a_gm * k_d + c0] else 0.0;
                        const f1: f16 = if (a_gm < m_d and c1 < k_d) a_buf[a_gm * k_d + c1] else 0.0;
                        words[pi] = packF16PairU32Ref(f0, f1);
                    }
                    shared_a[a_idx] = words;
                }

                const b_ln = tid >> 1;
                const b_half = tid & 1;
                const b_lds_base = b_ln * sb_stride_v4 + (b_half << 2);
                const hdr = reg_hdr[tid];
                for (0..4) |wi| {
                    shared_b[b_lds_base + wi] = dequantQk4WordBitTrickRef(reg_b[tid][wi], hdr);
                }
            }
        }
    }.run;

    for (0..eff_sk) |sk| {
        const k_begin = (sk * blk_per_sk) << 6;
        const k_end = @min(k_dim, ((sk + 1) * blk_per_sk) << 6);
        const slice_off = sk * m_dim * n_dim;

        for (0..grid_y) |wg_y| {
            const wg_m0 = wg_y * WMMA_M16_TILE_M;
            for (0..grid_x) |wg_x| {
                const wg_n0 = wg_x * WMMA_TILE_N;
                if (wg_n0 >= n_dim or wg_m0 >= m_dim) continue;

                var shared_a = std.mem.zeroes([WMMA_M16_TILE_M * sa_stride_v4][4]u32);
                var shared_b = std.mem.zeroes([WMMA_TILE_N * sb_stride_v4][4]u32);
                var shared_c = std.mem.zeroes([4 * 16 * 16]f32);
                var acc = std.mem.zeroes([4][16][16]f32);
                var reg_a: [128][4]u32 = undefined;
                var reg_hdr: [128]u32 = undefined;
                var reg_b: [128][4]u32 = undefined;

                if (k_begin < k_end) {
                    const full_k_0 = k_aligned8 and (k_begin + 64 <= k_dim);
                    loadTileRegs(a_f16, w_hdr, w_pay, m_dim, n_dim, k_dim, n_tiles_stride, wg_m0, wg_n0, k_begin, full_k_0, &reg_a, &reg_hdr, &reg_b);
                    commitTileLds(a_f16, m_dim, k_dim, wg_m0, k_begin, full_k_0, &reg_a, &reg_hdr, &reg_b, &shared_a, &shared_b);

                    var kt = k_begin;
                    while (kt < k_end) {
                        const kt_next = kt + 64;
                        const has_next = kt_next < k_end;
                        const full_k_next = k_aligned8 and (kt_next + 64 <= k_dim);
                        if (has_next) {
                            loadTileRegs(a_f16, w_hdr, w_pay, m_dim, n_dim, k_dim, n_tiles_stride, wg_m0, wg_n0, kt_next, full_k_next, &reg_a, &reg_hdr, &reg_b);
                        }

                        var ks_v4: usize = 0;
                        while (ks_v4 < 8) : (ks_v4 += 2) {
                            for (0..4) |ly| {
                                const wn_off = ly * 16;
                                for (0..16) |mi| {
                                    for (0..16) |ni| {
                                        var sum = acc[ly][mi][ni];
                                        for (0..16) |ki| {
                                            const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a, sa_stride_v4, mi, ks_v4, ki));
                                            const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b, sb_stride_v4, wn_off + ni, ks_v4, ki));
                                            sum = @mulAdd(f32, av, bv, sum);
                                        }
                                        acc[ly][mi][ni] = sum;
                                    }
                                }
                            }
                        }

                        if (has_next) {
                            commitTileLds(a_f16, m_dim, k_dim, wg_m0, kt_next, full_k_next, &reg_a, &reg_hdr, &reg_b, &shared_a, &shared_b);
                        }
                        kt = kt_next;
                    }
                }

                for (0..4) |ly| {
                    const c_lds_base = ly * 256;
                    for (0..16) |mi| {
                        for (0..16) |ni| {
                            shared_c[c_lds_base + mi * 16 + ni] = acc[ly][mi][ni];
                        }
                    }
                    const base_n = wg_n0 + ly * 16;
                    for (0..8) |s| {
                        for (0..32) |lx| {
                            const elem = s * 32 + lx;
                            const gm = wg_m0 + (elem >> 4);
                            const gn = base_n + (elem & 15);
                            if (gm < m_dim and gn < n_dim) {
                                c_partials[slice_off + gm * n_dim + gn] = shared_c[c_lds_base + elem];
                            }
                        }
                    }
                }
            }
        }
    }
}

test "wave20 gemm wmma qk4 m16 v4 spirv structure and ssa dominance" {
    const a = std.testing.allocator;

    const v4_words = try buildGemmWmmaQk4M16V4(a);
    defer a.free(v4_words);
    const v4 = try inspectPackWmmaModule(a, v4_words);

    try std.testing.expectEqual(@as(u32, 32), v4.local_x);
    try std.testing.expectEqual(@as(u32, 4), v4.local_y);
    try std.testing.expectEqual(@as(u32, 1), v4.local_z);
    try std.testing.expectEqual(@as(u32, 15616), v4.lds_bytes);
    try std.testing.expectEqual(@as(u32, 2), v4.wg_v4u32_arr_count);
    try std.testing.expectEqual(@as(u32, 0), v4.wg_f16_arr_count);
    try std.testing.expectEqual(@as(u32, 1), v4.wg_f32_arr_count);
    try std.testing.expectEqual(@as(u32, 0), v4.wg_f16_store_count);
    try std.testing.expectEqual(@as(u32, 12), v4.wg_v4u32_store_count);
    try std.testing.expectEqual(@as(u32, 0), v4.u_to_f_count);
    try std.testing.expect(v4.has_const_6400);
    try std.testing.expect(v4.has_const_e400);
    try std.testing.expectEqual(@as(u32, 32), v4.v2f16_fadd_count);
    try std.testing.expectEqual(@as(u32, 32), v4.v2f16_fma_count);
    try std.testing.expectEqual(@as(u32, 1), v4.dont_unroll_loops);
    try std.testing.expectEqual(@as(u32, 2), v4.coop_load_count);
    try std.testing.expectEqual(@as(u32, 2), v4.coop_load_stride9_count);
    try std.testing.expectEqual(@as(u32, 1), v4.coop_load_row_major);
    try std.testing.expectEqual(@as(u32, 1), v4.coop_load_col_major);
    try std.testing.expectEqual(@as(u32, 1), v4.coop_mul_count);
    try std.testing.expectEqual(@as(u32, 1), v4.coop_store_count);
    try std.testing.expectEqual(@as(u32, 4), v4.barrier_count);
    try std.testing.expectEqual(@as(u32, 4), v4.v4u32_align16_loads);
    try std.testing.expectEqual(@as(u32, 4), v4.max_push_slot);

    // Verify existing fallback buildGemmWmmaQk4M16 stays intact with identical 5-slot ABI and 15616 B LDS.
    const base_words = try buildGemmWmmaQk4M16(a);
    defer a.free(base_words);
    const base = try inspectPackWmmaModule(a, base_words);
    try std.testing.expectEqual(@as(u32, 32), base.local_x);
    try std.testing.expectEqual(@as(u32, 4), base.local_y);
    try std.testing.expectEqual(@as(u32, 1), base.local_z);
    try std.testing.expectEqual(@as(u32, 15616), base.lds_bytes);
    try std.testing.expectEqual(@as(u32, 2), base.wg_f16_arr_count);
    try std.testing.expectEqual(@as(u32, 0), base.wg_v4u32_arr_count);
    try std.testing.expectEqual(@as(u32, 4), base.max_push_slot);
}

test "wave20 gemm wmma qk4 m16 v4 bit-exact dequant and splitk gemm parity" {
    const a = std.testing.allocator;

    // 1. Verify exact IEEE-754 FP16 encodings for +1024.0 (0x6400) and -1024.0 (0xE400).
    try std.testing.expectEqual(@as(u16, 0x6400), @as(u16, @bitCast(@as(f16, 1024.0))));
    try std.testing.expectEqual(@as(u16, 0xE400), @as(u16, @bitCast(@as(f16, -1024.0))));

    // 2. Exhaustively verify bit-exact equality across all 16x16 nibble pairs in all 4 pair slots with decoy nibbles.
    const test_hdrs = [_][2]f16{
        .{ 0.0625, -0.5 },
        .{ -0.125, 0.75 },
        .{ 0.0, 0.0 },
        .{ 0.03125, -0.25 },
        .{ @bitCast(@as(u16, 0x0001)), @bitCast(@as(u16, 0x8000)) },
        .{ 12.5, -99.25 },
        .{ -0.0009765625, 0.0078125 },
    };
    const decoy_word: u32 = 0xD3B7_95E2;
    for (test_hdrs) |hb| {
        const hdr = packF16PairU32Ref(hb[0], hb[1]);
        for (0..4) |pi| {
            const pair_shift: u5 = @intCast(pi * 8);
            const pair_mask: u32 = @as(u32, 0xFF) << pair_shift;
            for (0..16) |q0| {
                for (0..16) |q1| {
                    const pair_byte: u32 = @intCast(q0 | (q1 << 4));
                    const word = (decoy_word & ~pair_mask) | (pair_byte << pair_shift);
                    try std.testing.expectEqual(dequantQk4WordScalarRef(word, hdr), dequantQk4WordBitTrickRef(word, hdr));
                }
            }
        }
    }

    // 3. Verify exact 1x 128-thread cooperative v4u32 LDS coverage for shared_a[16][9] and shared_b[64][9].
    var cov_a = std.mem.zeroes([WMMA_M16_TILE_M][9]u8);
    var cov_b = std.mem.zeroes([WMMA_TILE_N][9]u8);
    for (0..128) |tid| {
        cov_a[tid >> 3][tid & 7] += 1;
        const b_ln = tid >> 1;
        const b_col_v4 = (tid & 1) << 2;
        for (0..4) |wi| cov_b[b_ln][b_col_v4 + wi] += 1;
    }
    for (0..WMMA_M16_TILE_M) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_a[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_a[r][8]);
    }
    for (0..WMMA_TILE_N) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_b[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_b[r][8]);
    }

    // 4. End-to-end Split-K pipelined V4-LDS GEMM parity across M=1,2,7,8,16, N=64,130,1024, K=256,2304, split_k=1,2,4 plus empty-slice and tail-A checks.
    var rng: u32 = 0x51A7_9E3B;
    const nextU32 = struct {
        fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.*;
        }
    }.f;
    const nextF16 = struct {
        fn f(s: *u32, scale: f32) f16 {
            const u = nextU32(s);
            const v = ((@as(f32, @floatFromInt(u >> 8)) / 16777216.0) * 2.0 - 1.0) * scale;
            return @floatCast(v);
        }
    }.f;

    const Case = struct { m: usize, n: usize, k: usize, sk: usize };
    const cases = [_]Case{
        .{ .m = 1, .n = 64, .k = 256, .sk = 1 },
        .{ .m = 1, .n = 130, .k = 256, .sk = 2 },
        .{ .m = 1, .n = 1024, .k = 2304, .sk = 4 },
        .{ .m = 2, .n = 64, .k = 256, .sk = 2 },
        .{ .m = 2, .n = 130, .k = 2304, .sk = 4 },
        .{ .m = 2, .n = 1024, .k = 256, .sk = 1 },
        .{ .m = 7, .n = 64, .k = 2304, .sk = 1 },
        .{ .m = 7, .n = 130, .k = 256, .sk = 4 },
        .{ .m = 7, .n = 1024, .k = 2304, .sk = 2 },
        .{ .m = 8, .n = 64, .k = 256, .sk = 4 },
        .{ .m = 8, .n = 130, .k = 2304, .sk = 2 },
        .{ .m = 8, .n = 1024, .k = 256, .sk = 2 },
        .{ .m = 16, .n = 64, .k = 2304, .sk = 4 },
        .{ .m = 16, .n = 130, .k = 256, .sk = 1 },
        .{ .m = 16, .n = 1024, .k = 2304, .sk = 1 },
        .{ .m = 16, .n = 1024, .k = 2304, .sk = 4 },
        .{ .m = 7, .n = 130, .k = 256, .sk = 3 },
        .{ .m = 8, .n = 64, .k = 256, .sk = 8 },
        .{ .m = 17, .n = 130, .k = 256, .sk = 2 },
    };

    const max_m: usize = 17;
    const max_n: usize = 1024;
    const max_k: usize = 2304;
    const max_tiles: usize = max_k / QK4_TILE_ELEMS;
    const a_pool = try a.alloc(f16, max_m * max_k);
    defer a.free(a_pool);
    for (a_pool) |*v| v.* = nextF16(&rng, 0.5);

    const w_hdr_pool = try a.alloc([4]u32, max_n * max_tiles);
    defer a.free(w_hdr_pool);
    const w_pay_pool = try a.alloc([32]u32, max_n * max_tiles);
    defer a.free(w_pay_pool);
    for (0..max_n * max_tiles) |ti| {
        for (0..4) |sub| {
            const sc: f16 = @floatCast(@abs(@as(f32, @floatCast(nextF16(&rng, 0.06)))) + 0.004);
            const bi: f16 = nextF16(&rng, 0.25);
            w_hdr_pool[ti][sub] = packF16PairU32Ref(sc, bi);
        }
        for (0..32) |wi| w_pay_pool[ti][wi] = nextU32(&rng);
    }

    const sentinel: f32 = -12345.5;
    for (cases) |tc| {
        const n_tiles = tc.k / QK4_TILE_ELEMS;
        const a_sub = try a.alloc(f16, tc.m * tc.k);
        defer a.free(a_sub);
        for (0..tc.m) |mi| {
            @memcpy(a_sub[mi * tc.k .. (mi + 1) * tc.k], a_pool[mi * max_k .. mi * max_k + tc.k]);
        }

        const w_hdr_sub = try a.alloc([4]u32, tc.n * n_tiles);
        defer a.free(w_hdr_sub);
        const w_pay_sub = try a.alloc([32]u32, tc.n * n_tiles);
        defer a.free(w_pay_sub);
        for (0..tc.n) |ni| {
            @memcpy(w_hdr_sub[ni * n_tiles .. (ni + 1) * n_tiles], w_hdr_pool[ni * max_tiles .. ni * max_tiles + n_tiles]);
            @memcpy(w_pay_sub[ni * n_tiles .. (ni + 1) * n_tiles], w_pay_pool[ni * max_tiles .. ni * max_tiles + n_tiles]);
        }

        const total_elems = tc.m * tc.n;
        const c_partials = try a.alloc(f32, tc.sk * total_elems + 16);
        defer a.free(c_partials);
        @memset(c_partials, sentinel);

        simulateGemmWmmaQk4M16V4(a_sub, w_hdr_sub, w_pay_sub, c_partials, tc.m, tc.n, tc.k, tc.sk, n_tiles);

        // Verify sentinel guard region is untouched (zero OOB writes).
        for (c_partials[tc.sk * total_elems ..]) |gv| {
            try std.testing.expectEqual(sentinel, gv);
        }

        // Reduce Split-K partials identically to buildSplitKReduce and compare against exact FP64 reference.
        for (0..tc.m) |mi| {
            for (0..tc.n) |ni| {
                var got: f32 = 0.0;
                for (0..tc.sk) |sk| {
                    got += c_partials[sk * total_elems + mi * tc.n + ni];
                }
                var ref: f64 = 0.0;
                for (0..n_tiles) |t| {
                    const ti = ni * n_tiles + t;
                    for (0..4) |sub| {
                        const hdr = w_hdr_sub[ti][sub];
                        const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
                        const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
                        for (0..8) |wi| {
                            const word = w_pay_sub[ti][sub * 8 + wi];
                            const k0 = t * 256 + sub * 64 + wi * 8;
                            for (0..8) |nib| {
                                const q_h: f16 = @floatFromInt((word >> @intCast(nib * 4)) & 0xF);
                                const w_h: f16 = @mulAdd(f16, q_h, sc_h, bi_h);
                                ref += @as(f64, @floatCast(a_sub[mi * tc.k + k0 + nib])) * @as(f64, @floatCast(w_h));
                            }
                        }
                    }
                }
                const diff = @abs(@as(f64, got) - ref);
                try std.testing.expect(diff <= 2e-3);
            }
        }
    }

    // 5. Verify unaligned tail-A path (!full_k_tile, K=70) packs guarded f16s into v4u32 with zero OOB reads/writes.
    {
        const tm: usize = 7;
        const tn: usize = 64;
        const tk: usize = 70;
        const a_tail = try a.alloc(f16, tm * tk);
        defer a.free(a_tail);
        for (a_tail) |*v| v.* = nextF16(&rng, 0.5);
        const w_hdr_tail = try a.alloc([4]u32, tn);
        defer a.free(w_hdr_tail);
        const w_pay_tail = try a.alloc([32]u32, tn);
        defer a.free(w_pay_tail);
        for (0..tn) |ni| {
            w_hdr_tail[ni] = w_hdr_pool[ni * max_tiles];
            w_pay_tail[ni] = w_pay_pool[ni * max_tiles];
        }
        const c_tail = try a.alloc(f32, tm * tn + 8);
        defer a.free(c_tail);
        @memset(c_tail, sentinel);
        simulateGemmWmmaQk4M16V4(a_tail, w_hdr_tail, w_pay_tail, c_tail, tm, tn, tk, 1, 1);
        for (c_tail[tm * tn ..]) |gv| try std.testing.expectEqual(sentinel, gv);
        for (0..tm) |mi| {
            for (0..tn) |ni| {
                var ref: f64 = 0.0;
                for (0..tk) |k| {
                    const sub = (k >> 6) & 3;
                    const hdr = w_hdr_tail[ni][sub];
                    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
                    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
                    const word = w_pay_tail[ni][k >> 3];
                    const q_h: f16 = @floatFromInt((word >> @intCast((k & 7) * 4)) & 0xF);
                    const w_h: f16 = @mulAdd(f16, q_h, sc_h, bi_h);
                    ref += @as(f64, @floatCast(a_tail[mi * tk + k])) * @as(f64, @floatCast(w_h));
                }
                try std.testing.expect(@abs(@as(f64, c_tail[mi * tn + ni]) - ref) <= 2e-3);
            }
        }
    }
}

test "wave 26 nontemporal mall streaming qk4 spirv emission" {
    const a = std.testing.allocator;
    const countNtLoads = struct {
        fn run(words: []const u32) u32 {
            var cnt: u32 = 0;
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.load and wc >= 5 and (words[pos + 4] & spv.MemoryOperands.nontemporal) != 0) {
                    cnt += 1;
                }
                pos += wc;
            }
            return cnt;
        }
    }.run;

    const w_std = try buildGemvQk4(a);
    defer a.free(w_std);
    const w_nt = try buildGemvQk4Nt(a);
    defer a.free(w_nt);
    const w2_std = try buildGemvQk4Row2(a);
    defer a.free(w2_std);
    const w2_nt = try buildGemvQk4Row2Nt(a);
    defer a.free(w2_nt);

    try spv.validateModule(w_nt);
    try spv.validateModule(w2_nt);
    try std.testing.expectEqual(@as(u32, 0), countNtLoads(w_std));
    try std.testing.expectEqual(@as(u32, 0), countNtLoads(w2_std));
    try std.testing.expect(countNtLoads(w_nt) >= 4);
    try std.testing.expect(countNtLoads(w2_nt) >= 8);
}
