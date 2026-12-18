// Wave 21 direct FP16-activation TILE_M=4 bucketed MoE GEMV kernels for Inkling 2 Mini M=2..8 DSpark verify.
const std = @import("std");
const spv = @import("spv.zig");
const spirv_tmp = @import("kernels_inkling2_write_spirv_tmp_file.zig");

const Builder = spv.Builder;

pub const TILE_M4: u32 = 4;
pub const GU_ROWS_PER_WG: u32 = 4;
pub const DOWN_ROWS_PER_WG: u32 = 8;

pub const QK4_256_TILE_ELEMS: u32 = 256;
pub const QK4_256_TILE_BYTES: u32 = 144;
pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const QK4_128_TILE_ELEMS: u32 = 128;
pub const QK4_128_TILE_BYTES: u32 = 72;
pub const QK4_128_HEADER_BYTES: u32 = 8;

pub const SITU_BETA_F32: f32 = 4.0;
pub const SITU_BETA_INV_F32: f32 = 0.25;
pub const SITU_LIN_BETA_F32: f32 = 25.0;
pub const SITU_LIN_BETA_INV_F32: f32 = 0.04;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

fn reduceWave32(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(mask)));
    }
    return s;
}

fn emitSafeTanh(b: *Builder, x: u32) u32 {
    return b.tanh(b.fClamp(x, b.constF32(-15.0), b.constF32(15.0)));
}

fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitSitu(b: *Builder, g: u32, u: u32) u32 {
    const g_term = b.fmul(b.fmul(b.constF32(SITU_BETA_F32), emitSafeTanh(b, b.fmul(g, b.constF32(SITU_BETA_INV_F32)))), emitSigmoid(b, g));
    const u_term = b.fmul(b.constF32(SITU_LIN_BETA_F32), emitSafeTanh(b, b.fmul(u, b.constF32(SITU_LIN_BETA_INV_F32))));
    return b.fmul(g_term, u_term);
}

fn extractNibbleU32(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    return if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
}

fn extractNibbleF32(b: *Builder, word: u32, comptime nibble_idx: u32) u32 {
    return b.uToF(b.typeF32(), extractNibbleU32(b, word, nibble_idx));
}

fn dequantQ4WordF32(b: *Builder, word: u32, sc: u32, bi: u32) [8]u32 {
    var w: [8]u32 = undefined;
    inline for (0..8) |i| {
        w[i] = b.fma(extractNibbleF32(b, word, @intCast(i)), sc, bi);
    }
    return w;
}

fn dotF16V4Dual(b: *Builder, w0: [8]u32, w1: [8]u32, x_v4: u32, acc0_in: u32, acc1_in: u32) [2]u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    var a0 = acc0_in;
    var a1 = acc1_in;
    inline for (0..4) |pi| {
        const pair = b.unpackF16Pair(b.compositeExtract(tu32, x_v4, @intCast(pi)));
        const x_lo = b.compositeExtract(tf32, pair, 0);
        const x_hi = b.compositeExtract(tf32, pair, 1);
        a0 = b.fma(x_lo, w0[pi * 2], a0);
        a1 = b.fma(x_lo, w1[pi * 2], a1);
        a0 = b.fma(x_hi, w0[pi * 2 + 1], a0);
        a1 = b.fma(x_hi, w1[pi * 2 + 1], a1);
    }
    return .{ a0, a1 };
}

fn dotF16V4Single(b: *Builder, w: [8]u32, x_v4: u32, acc_in: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    var acc = acc_in;
    inline for (0..4) |pi| {
        const pair = b.unpackF16Pair(b.compositeExtract(tu32, x_v4, @intCast(pi)));
        const x_lo = b.compositeExtract(tf32, pair, 0);
        const x_hi = b.compositeExtract(tf32, pair, 1);
        acc = b.fma(x_lo, w[pi * 2], acc);
        acc = b.fma(x_hi, w[pi * 2 + 1], acc);
    }
    return acc;
}

// Accumulates 8 FP16 activations via one 128-bit loadV4U32 into gate and up F32 accumulators across TILE_M4 rows.
fn emitAccumGuF16(
    b: *Builder,
    gw: [8]u32,
    uw: [8]u32,
    x_rows: [TILE_M4]u32,
    kw0: u32,
    m_count: u32,
    acc_g: [TILE_M4]u32,
    acc_u: [TILE_M4]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..TILE_M4) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const x_v4 = b.loadV4U32(b.addrF16(x_rows[lm], kw0));
        const res = dotF16V4Dual(b, gw, uw, x_v4, b.loadVar(acc_g[lm], tf32), b.loadVar(acc_u[lm], tf32));
        b.storeVar(acc_g[lm], res[0]);
        b.storeVar(acc_u[lm], res[1]);
        b.ifEnd(if_m);
    }
}

// Stride-indexed dual-row FP16 activation accumulation from row0 + (kw0 + lm * row_stride_elems) * 2 via single
fn emitAccumDownDualStrideF16(
    b: *Builder,
    w0: [8]u32,
    w1: [8]u32,
    row0: u32,
    row_stride_elems: u32,
    kw0: u32,
    m_count: u32,
    acc0: [TILE_M4]u32,
    acc1: [TILE_M4]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..TILE_M4) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const elem_off = if (lm == 0)
            kw0
        else if (lm == 1)
            b.uadd(kw0, row_stride_elems)
        else
            b.uadd(kw0, b.umul(b.constU32(@intCast(lm)), row_stride_elems));
        const x_v4 = b.loadV4U32(b.addrF16(row0, elem_off));
        const res = dotF16V4Dual(b, w0, w1, x_v4, b.loadVar(acc0[lm], tf32), b.loadVar(acc1[lm], tf32));
        b.storeVar(acc0[lm], res[0]);
        b.storeVar(acc1[lm], res[1]);
        b.ifEnd(if_m);
    }
}

// Split-half stride-indexed single-row FP16 activation accumulation (lanes 0..15 -> acc0, lanes 16..31 -> acc1)
fn emitAccumDownHalfStrideF16(
    b: *Builder,
    w_deq: [8]u32,
    row0: u32,
    row_stride_elems: u32,
    kw0: u32,
    m_count: u32,
    is_hi: u32,
    acc0: [TILE_M4]u32,
    acc1: [TILE_M4]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..TILE_M4) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const elem_off = if (lm == 0)
            kw0
        else if (lm == 1)
            b.uadd(kw0, row_stride_elems)
        else
            b.uadd(kw0, b.umul(b.constU32(@intCast(lm)), row_stride_elems));
        const x_v4 = b.loadV4U32(b.addrF16(row0, elem_off));
        const cur0 = b.loadVar(acc0[lm], tf32);
        const cur1 = b.loadVar(acc1[lm], tf32);
        const acc_in = b.select(tf32, is_hi, cur1, cur0);
        const acc_out = dotF16V4Single(b, w_deq, x_v4, acc_in);
        b.storeVar(acc0[lm], b.select(tf32, is_hi, cur0, acc_out));
        b.storeVar(acc1[lm], b.select(tf32, is_hi, acc_out, cur1));
        b.ifEnd(if_m);
    }
}

// Direct FP16-activation TILE_M=4 bucketed MoE gate_up QK4_256 GEMV + fused SiTU -> FP16 (0B LDS, 0 barriers
pub fn buildInk2MoeBucketGemvGuSituF16M4(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeBucketGemvGuSituF16M4Ex(a, false);
}

pub fn buildInk2MoeBucketGemvGuSituF16M4Nt(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeBucketGemvGuSituF16M4Ex(a, true);
}

fn buildInk2MoeBucketGemvGuSituF16M4Ex(a: std.mem.Allocator, comptime nontemporal: bool) ![]u32 {
    var b = Builder.init(a, 32, GU_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const h_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const lane = b.localIdX();
    const r = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(r, i_dim)));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.uMin(tu32, b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2)))), b.constU32(TILE_M4));

    const n_tiles = b.shr32(h_dim, b.constU32(8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(b.shl32(i_dim, b.constU32(1))), row_stride_bytes);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r), row_stride_bytes));
    const u_row_base = b.addrOff(g_row_base, b.mulU64(b.u32ToU64(i_dim), row_stride_bytes));

    const tok_tmp = b.declVar(tu32);
    var x_rows: [TILE_M4]u32 = undefined;
    inline for (0..TILE_M4) |lm| {
        b.storeVar(tok_tmp, b.constU32(0));
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const b_idx = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b_idx)));
        b.ifEnd(if_m);
        x_rows[lm] = b.addr2D(x_base, b.loadVar(tok_tmp, tu32), h_dim, b.constU32(0), 1);
    }

    var acc_g: [TILE_M4]u32 = undefined;
    var acc_u: [TILE_M4]u32 = undefined;
    inline for (0..TILE_M4) |lm| {
        acc_g[lm] = b.declVarInit(tf32, b.constF32(0.0));
        acc_u[lm] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const t_v = b.declVarInit(tu32, b.constU32(0));

    const tile_in_4 = b.shr32(lane, b.constU32(3));
    const v4_in_tile = b.and32(lane, b.constU32(7));
    const sub_fast = b.shr32(v4_in_tile, b.constU32(1));
    const hdr_off_fast = b.shl32(sub_fast, b.constU32(2));
    const pay_off_fast = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4)));
    const lane_k_fast = b.shl32(lane, b.constU32(5));

    const lp_fast = b.loopBegin();
    const tf = b.loadVar(t_v, tu32);
    b.loopCond(lp_fast, b.uLt(tf, n_tiles_4));

    const tile_byte_off = b.mulU64(b.u32ToU64(b.uadd(tf, tile_in_4)), b.constU64(QK4_256_TILE_BYTES));
    const g_tile = b.addrOff(g_row_base, tile_byte_off);
    const u_tile = b.addrOff(u_row_base, tile_byte_off);

    const g_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(g_tile, hdr_off_fast)) else b.loadU32(b.addrOffU32(g_tile, hdr_off_fast)));
    const g_sc = b.compositeExtract(tf32, g_sb, 0);
    const g_bi = b.compositeExtract(tf32, g_sb, 1);
    const g_v4 = if (nontemporal) b.loadV4U32Nt(b.addrOffU32(g_tile, pay_off_fast)) else b.loadV4U32(b.addrOffU32(g_tile, pay_off_fast));

    const u_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(u_tile, hdr_off_fast)) else b.loadU32(b.addrOffU32(u_tile, hdr_off_fast)));
    const u_sc = b.compositeExtract(tf32, u_sb, 0);
    const u_bi = b.compositeExtract(tf32, u_sb, 1);
    const u_v4 = if (nontemporal) b.loadV4U32Nt(b.addrOffU32(u_tile, pay_off_fast)) else b.loadV4U32(b.addrOffU32(u_tile, pay_off_fast));

    const k0 = b.uadd(b.shl32(tf, b.constU32(8)), lane_k_fast);
    inline for (0..4) |wi| {
        const gw = dequantQ4WordF32(&b, b.compositeExtract(tu32, g_v4, @intCast(wi)), g_sc, g_bi);
        const uw = dequantQ4WordF32(&b, b.compositeExtract(tu32, u_v4, @intCast(wi)), u_sc, u_bi);
        const kw0 = if (wi == 0) k0 else b.uadd(k0, b.constU32(@intCast(wi * 8)));
        emitAccumGuF16(&b, gw, uw, x_rows, kw0, m_count, acc_g, acc_u);
    }

    b.loopContinue(lp_fast);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_fast);

    const hdr_off_tail = b.shl32(tile_in_4, b.constU32(2));
    const pay_off_tail = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2)));
    const lane_k_tail = b.shl32(lane, b.constU32(3));

    const lp_tail = b.loopBegin();
    const tt = b.loadVar(t_v, tu32);
    b.loopCond(lp_tail, b.uLt(tt, n_tiles));

    const t_off = b.mulU64(b.u32ToU64(tt), b.constU64(QK4_256_TILE_BYTES));
    const gt_tile = b.addrOff(g_row_base, t_off);
    const ut_tile = b.addrOff(u_row_base, t_off);

    const gt_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(gt_tile, hdr_off_tail)) else b.loadU32(b.addrOffU32(gt_tile, hdr_off_tail)));
    const gt_deq = dequantQ4WordF32(&b, if (nontemporal) b.loadU32Nt(b.addrOffU32(gt_tile, pay_off_tail)) else b.loadU32(b.addrOffU32(gt_tile, pay_off_tail)), b.compositeExtract(tf32, gt_sb, 0), b.compositeExtract(tf32, gt_sb, 1));
    const ut_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(ut_tile, hdr_off_tail)) else b.loadU32(b.addrOffU32(ut_tile, hdr_off_tail)));
    const ut_deq = dequantQ4WordF32(&b, if (nontemporal) b.loadU32Nt(b.addrOffU32(ut_tile, pay_off_tail)) else b.loadU32(b.addrOffU32(ut_tile, pay_off_tail)), b.compositeExtract(tf32, ut_sb, 0), b.compositeExtract(tf32, ut_sb, 1));

    const k0_t = b.uadd(b.shl32(tt, b.constU32(8)), lane_k_tail);
    emitAccumGuF16(&b, gt_deq, ut_deq, x_rows, k0_t, m_count, acc_g, acc_u);

    b.loopContinue(lp_tail);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tail);

    inline for (0..TILE_M4) |lm| {
        const if_ep = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const g_val = reduceWave32(&b, b.loadVar(acc_g[lm], tf32));
        const u_val = reduceWave32(&b, b.loadVar(acc_u[lm], tf32));
        const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const dst_row = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        b.storeF16(b.addr2D(out_base, dst_row, i_dim, r, 1), b.fConvert(tf16, emitSitu(&b, g_val, u_val)));
        b.ifEnd(is_l0);
        b.ifEnd(if_ep);
    }

    return try b.finish();
}

// Direct FP16-activation TILE_M=4 2-row-per-wave bucketed MoE down QK4_128 GEMV writing packed FP16 (0B LDS, 0
pub fn buildInk2MoeBucketGemvDownF16InM4(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeBucketGemvDownF16InM4Ex(a, false);
}

pub fn buildInk2MoeBucketGemvDownF16InM4Nt(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeBucketGemvDownF16InM4Ex(a, true);
}

fn buildInk2MoeBucketGemvDownF16InM4Ex(a: std.mem.Allocator, comptime nontemporal: bool) ![]u32 {
    var b = Builder.init(a, 32, GU_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();

    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const i_dim = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);

    const lane = b.localIdX();
    const r0 = b.shl32(b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY()), b.constU32(1));
    const r1 = b.uadd(r0, b.constU32(1));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(r0, h_dim)));
    b.ret();
    b.ifEnd(oob);

    const has_r1 = b.uLt(r1, h_dim);
    const h_even = b.iEqual(b.and32(h_dim, b.constU32(1)), b.constU32(0));

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.uMin(tu32, b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2)))), b.constU32(TILE_M4));

    const n_tiles = b.shr32(i_dim, b.constU32(7));
    const n_tiles_8 = b.and32(n_tiles, b.constU32(0xFFFFFFF8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const n_tiles_2 = b.and32(n_tiles, b.constU32(0xFFFFFFFE));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(h_dim), row_stride_bytes);
    const exp_base = b.addrOff(w_down_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const w_row0_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r0), row_stride_bytes));

    const act_row0 = b.addr2D(act_base, m_start, i_dim, b.constU32(0), 1);

    var acc0: [TILE_M4]u32 = undefined;
    var acc1: [TILE_M4]u32 = undefined;
    inline for (0..TILE_M4) |lm| {
        acc0[lm] = b.declVarInit(tf32, b.constF32(0.0));
        acc1[lm] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const hdr1_v = b.declVar(tu32);
    const w1_v4_v = b.declVar(tv4u32);

    const tile8_in = b.shr32(lane, b.constU32(2));
    const v4_in = b.and32(lane, b.constU32(3));
    const hdr8_off = b.shl32(b.shr32(v4_in, b.constU32(1)), b.constU32(2));
    const pay8_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(v4_in, b.constU32(4)));
    const lane_k8 = b.shl32(lane, b.constU32(5));

    const lp_t8 = b.loopBegin();
    const t8 = b.loadVar(t_v, tu32);
    b.loopCond(lp_t8, b.uLt(t8, n_tiles_8));

    const tile8_off = b.mulU64(b.u32ToU64(b.uadd(t8, tile8_in)), b.constU64(QK4_128_TILE_BYTES));
    const tile8_addr0 = b.addrOff(w_row0_base, tile8_off);
    const sb8_0 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(tile8_addr0, hdr8_off)) else b.loadU32(b.addrOffU32(tile8_addr0, hdr8_off)));
    const sc8_0 = b.compositeExtract(tf32, sb8_0, 0);
    const bi8_0 = b.compositeExtract(tf32, sb8_0, 1);
    const w8_v4_0 = if (nontemporal) b.loadV4U32ANt(b.addrOffU32(tile8_addr0, pay8_off), 8) else b.loadV4U32A(b.addrOffU32(tile8_addr0, pay8_off), 8);

    var if_r1_8 = b.ifBegin(has_r1);
    const tile8_addr1 = b.addrOff(tile8_addr0, row_stride_bytes);
    b.storeVar(hdr1_v, if (nontemporal) b.loadU32Nt(b.addrOffU32(tile8_addr1, hdr8_off)) else b.loadU32(b.addrOffU32(tile8_addr1, hdr8_off)));
    b.storeVar(w1_v4_v, if (nontemporal) b.loadV4U32ANt(b.addrOffU32(tile8_addr1, pay8_off), 8) else b.loadV4U32A(b.addrOffU32(tile8_addr1, pay8_off), 8));
    b.elseBegin(&if_r1_8);
    b.storeVar(hdr1_v, b.constU32(0));
    b.storeVar(w1_v4_v, b.constNull(tv4u32));
    b.ifEnd(if_r1_8);

    const sb8_1 = b.unpackF16Pair(b.loadVar(hdr1_v, tu32));
    const sc8_1 = b.compositeExtract(tf32, sb8_1, 0);
    const bi8_1 = b.compositeExtract(tf32, sb8_1, 1);
    const w8_v4_1 = b.loadVar(w1_v4_v, tv4u32);
    const k0_8 = b.uadd(b.shl32(t8, b.constU32(7)), lane_k8);

    inline for (0..4) |wi| {
        const w8_deq0 = dequantQ4WordF32(&b, b.compositeExtract(tu32, w8_v4_0, @intCast(wi)), sc8_0, bi8_0);
        const w8_deq1 = dequantQ4WordF32(&b, b.compositeExtract(tu32, w8_v4_1, @intCast(wi)), sc8_1, bi8_1);
        const kw0 = if (wi == 0) k0_8 else b.uadd(k0_8, b.constU32(@intCast(wi * 8)));
        emitAccumDownDualStrideF16(&b, w8_deq0, w8_deq1, act_row0, i_dim, kw0, m_count, acc0, acc1);
    }

    b.loopContinue(lp_t8);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp_t8);

    const is_hi = b.uGe(lane, b.constU32(16));
    const active_half = b.logicalOr(b.logicalNot(is_hi), has_r1);
    const lane_in16 = b.and32(lane, b.constU32(15));

    // Split-half 4-tile fast path (128-bit align-8 loadV4U32A): lanes 0..15 -> r0 (acc0), lanes 16..31 -> r1
    const if_t4 = b.ifBegin(b.uLt(n_tiles_8, n_tiles_4));
    const if_t4_act = b.ifBegin(active_half);
    const tile4_in = b.shr32(lane_in16, b.constU32(2));
    const v4_in4 = b.and32(lane_in16, b.constU32(3));
    const hdr4_off = b.shl32(b.shr32(v4_in4, b.constU32(1)), b.constU32(2));
    const pay4_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(v4_in4, b.constU32(4)));
    const tile4_base0 = b.addrOff(w_row0_base, b.mulU64(b.u32ToU64(b.uadd(n_tiles_8, tile4_in)), b.constU64(QK4_128_TILE_BYTES)));
    const tile4_addr = b.select(tu64, is_hi, b.addrOff(tile4_base0, row_stride_bytes), tile4_base0);
    const sb4 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(tile4_addr, hdr4_off)) else b.loadU32(b.addrOffU32(tile4_addr, hdr4_off)));
    const sc4 = b.compositeExtract(tf32, sb4, 0);
    const bi4 = b.compositeExtract(tf32, sb4, 1);
    const w4_v4 = if (nontemporal) b.loadV4U32ANt(b.addrOffU32(tile4_addr, pay4_off), 8) else b.loadV4U32A(b.addrOffU32(tile4_addr, pay4_off), 8);
    const k0_4 = b.uadd(b.shl32(n_tiles_8, b.constU32(7)), b.shl32(lane_in16, b.constU32(5)));
    inline for (0..4) |wi| {
        const w4_deq = dequantQ4WordF32(&b, b.compositeExtract(tu32, w4_v4, @intCast(wi)), sc4, bi4);
        const kw0 = if (wi == 0) k0_4 else b.uadd(k0_4, b.constU32(@intCast(wi * 8)));
        emitAccumDownHalfStrideF16(&b, w4_deq, act_row0, i_dim, kw0, m_count, is_hi, acc0, acc1);
    }
    b.ifEnd(if_t4_act);
    b.ifEnd(if_t4);

    // Split-half 2-tile fast path (64-bit align-8 loadV2U32): 8 lanes/tile x 2 tiles per half-wave, 2 words/lane.
    const if_t2 = b.ifBegin(b.uLt(n_tiles_4, n_tiles_2));
    const if_t2_act = b.ifBegin(active_half);
    const tile2_in = b.shr32(lane_in16, b.constU32(3));
    const v2_in2 = b.and32(lane_in16, b.constU32(7));
    const hdr2_off = b.shl32(b.shr32(v2_in2, b.constU32(2)), b.constU32(2));
    const pay2_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(v2_in2, b.constU32(3)));
    const tile2_base0 = b.addrOff(w_row0_base, b.mulU64(b.u32ToU64(b.uadd(n_tiles_4, tile2_in)), b.constU64(QK4_128_TILE_BYTES)));
    const tile2_addr = b.select(tu64, is_hi, b.addrOff(tile2_base0, row_stride_bytes), tile2_base0);
    const sb2 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(tile2_addr, hdr2_off)) else b.loadU32(b.addrOffU32(tile2_addr, hdr2_off)));
    const sc2 = b.compositeExtract(tf32, sb2, 0);
    const bi2 = b.compositeExtract(tf32, sb2, 1);
    const w2_v2 = if (nontemporal) b.loadV2U32Nt(b.addrOffU32(tile2_addr, pay2_off)) else b.loadV2U32(b.addrOffU32(tile2_addr, pay2_off));
    const k0_2 = b.uadd(b.shl32(n_tiles_4, b.constU32(7)), b.shl32(lane_in16, b.constU32(4)));
    inline for (0..2) |wi| {
        const w2_deq = dequantQ4WordF32(&b, b.compositeExtract(tu32, w2_v2, @intCast(wi)), sc2, bi2);
        const kw0 = if (wi == 0) k0_2 else b.uadd(k0_2, b.constU32(8));
        emitAccumDownHalfStrideF16(&b, w2_deq, act_row0, i_dim, kw0, m_count, is_hi, acc0, acc1);
    }
    b.ifEnd(if_t2_act);
    b.ifEnd(if_t2);

    // Split-half 1-tile tail (32-bit loadU32): lanes 0..15 process r0 into acc0 while lanes 16..31 process r1
    const if_t1 = b.ifBegin(b.uLt(n_tiles_2, n_tiles));
    const if_t1_act = b.ifBegin(active_half);
    const hdr1_off = b.shl32(b.shr32(lane_in16, b.constU32(3)), b.constU32(2));
    const pay1_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(lane_in16, b.constU32(2)));
    const tile1_base0 = b.addrOff(w_row0_base, b.mulU64(b.u32ToU64(n_tiles_2), b.constU64(QK4_128_TILE_BYTES)));
    const tile1_addr = b.select(tu64, is_hi, b.addrOff(tile1_base0, row_stride_bytes), tile1_base0);
    const sb1 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOffU32(tile1_addr, hdr1_off)) else b.loadU32(b.addrOffU32(tile1_addr, hdr1_off)));
    const w1_deq = dequantQ4WordF32(&b, if (nontemporal) b.loadU32Nt(b.addrOffU32(tile1_addr, pay1_off)) else b.loadU32(b.addrOffU32(tile1_addr, pay1_off)), b.compositeExtract(tf32, sb1, 0), b.compositeExtract(tf32, sb1, 1));
    const k0_1 = b.uadd(b.shl32(n_tiles_2, b.constU32(7)), b.shl32(lane_in16, b.constU32(3)));
    emitAccumDownHalfStrideF16(&b, w1_deq, act_row0, i_dim, k0_1, m_count, is_hi, acc0, acc1);
    b.ifEnd(if_t1_act);
    b.ifEnd(if_t1);

    inline for (0..TILE_M4) |lm| {
        const if_ep = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const sum0 = reduceWave32(&b, b.loadVar(acc0[lm], tf32));
        const sum1 = reduceWave32(&b, b.loadVar(acc1[lm], tf32));
        const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const pair_idx = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        const dst_addr0 = b.addr2D(out_base, pair_idx, h_dim, r0, 1);
        var if_pack = b.ifBegin(b.logicalAnd(has_r1, h_even));
        const packed_u32 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ sum0, sum1 }));
        b.storeU32(dst_addr0, packed_u32);
        b.elseBegin(&if_pack);
        b.storeF16(dst_addr0, b.fConvert(tf16, sum0));
        const if_r1_odd = b.ifBegin(has_r1);
        b.storeF16(b.addrOff(dst_addr0, b.constU64(2)), b.fConvert(tf16, sum1));
        b.ifEnd(if_r1_odd);
        b.ifEnd(if_pack);
        b.ifEnd(is_l0);
        b.ifEnd(if_ep);
    }

    return try b.finish();
}

pub fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    try spirv_tmp.validateWithKhronosSpirvValPrefixed(a, tool, "m4", name, words);
}

test {
    _ = @import("kernels_inkling2_m4_validate_test.zig");
    _ = @import("kernels_inkling2_m4_gu_test.zig");
    _ = @import("kernels_inkling2_m4_down_test.zig");
    _ = @import("kernels_inkling2_m4_chain_test.zig");
}
