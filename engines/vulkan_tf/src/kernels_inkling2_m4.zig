// Wave 21 direct FP16-activation TILE_M=4 bucketed MoE GEMV kernels for Inkling 2 Mini M=2..8 DSpark verify.
const std = @import("std");
const spv = @import("spv.zig");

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

const SITU_BETA_F32: f32 = 4.0;
const SITU_BETA_INV_F32: f32 = 0.25;
const SITU_LIN_BETA_F32: f32 = 25.0;
const SITU_LIN_BETA_INV_F32: f32 = 0.04;

fn ceilDiv(n: u32, d: u32) u32 {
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

// Stride-indexed dual-row FP16 activation accumulation from row0 + (kw0 + lm * row_stride_elems) * 2 via single 128-bit loadV4U32.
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

// Split-half stride-indexed single-row FP16 activation accumulation (lanes 0..15 -> acc0, lanes 16..31 -> acc1) via single 128-bit loadV4U32.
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

// Direct FP16-activation TILE_M=4 bucketed MoE gate_up QK4_256 GEMV + fused SiTU -> FP16 (0B LDS, 0 barriers, <=60 VGPRs, optional Nontemporal weights). Slots: 0=x_f16 [rows, H], 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16 [rows*top_k, I], 6=pack(H, I). Grid=(ceil(I/4), max_tiles, 1), local=(32, 4, 1).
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

// Direct FP16-activation TILE_M=4 2-row-per-wave bucketed MoE down QK4_128 GEMV writing packed FP16 (0B LDS, 0 barriers, <=62 VGPRs, 8q+4+2+1 schedule, optional Nontemporal weights). Slots: 0=act_bucket_f16 [rows*top_k, I], 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16 [rows*top_k, H], 5=pack(I, H). Grid=(ceil(H/8), max_tiles, 1), local=(32, 4, 1).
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

    // Split-half 4-tile fast path (128-bit align-8 loadV4U32A): lanes 0..15 -> r0 (acc0), lanes 16..31 -> r1 (acc1).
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

    // Split-half 1-tile tail (32-bit loadU32): lanes 0..15 process r0 into acc0 while lanes 16..31 process r1 into acc1.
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

const ModuleStats = struct {
    lds_bytes: u64 = 0,
    local_x: u32 = 0,
    local_y: u32 = 0,
    local_z: u32 = 0,
    barrier_count: u32 = 0,
    v4u32_align16_loads: u32 = 0,
    v4u32_align8_loads: u32 = 0,
    v2u32_align8_loads: u32 = 0,
    v4f32_loads: u32 = 0,
    unpack_half_2x16_count: u32 = 0,
    pack_half_2x16_count: u32 = 0,
    psb_u32_store_count: u32 = 0,
    psb_f16_store_count: u32 = 0,
    max_push_slot: u32 = 0,
    ret_count: u32 = 0,
};

const TypeKind = enum {
    unknown,
    void_ty,
    bool_ty,
    int_ty,
    float_ty,
    vec_ty,
    arr_ty,
    ptr_ty,
    fn_ty,
    struct_ty,
};

fn validateDeepModule(a: std.mem.Allocator, words: []const u32) !ModuleStats {
    try spv.validateModule(words);
    if (words.len < 5) return error.TooShort;
    if (words[0] != spv.MAGIC) return error.BadMagic;
    if (words[1] < spv.VERSION_1_5) return error.BadVersion;
    const bound = words[3];
    if (bound == 0 or bound > 262144) return error.BadBound;

    const type_kind = try a.alloc(TypeKind, bound);
    defer a.free(type_kind);
    @memset(type_kind, .unknown);

    const type_size = try a.alloc(u64, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const type_bits = try a.alloc(u32, bound);
    defer a.free(type_bits);
    @memset(type_bits, 0);

    const type_elem = try a.alloc(u32, bound);
    defer a.free(type_elem);
    @memset(type_elem, 0);

    const type_vec_len = try a.alloc(u32, bound);
    defer a.free(type_vec_len);
    @memset(type_vec_len, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    const ptr_sc = try a.alloc(u32, bound);
    defer a.free(ptr_sc);
    @memset(ptr_sc, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const global_def = try a.alloc(bool, bound);
    defer a.free(global_def);
    @memset(global_def, false);

    const id_type = try a.alloc(u32, bound);
    defer a.free(id_type);
    @memset(id_type, 0);

    const label_to_blk = try a.alloc(i32, bound);
    defer a.free(label_to_blk);
    @memset(label_to_blk, -1);

    var stats = ModuleStats{};
    var push_var_id: u32 = 0;
    var in_fn = false;
    var fn_start_pos: usize = 0;
    var fn_end_pos: usize = 0;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u32 = hdr & 0xFFFF;
        if (wc == 0 or pos + wc > words.len) return error.TruncatedInstruction;
        const inst = words[pos .. pos + wc];

        if (!in_fn) {
            switch (op) {
                spv.Op.ext_inst_import => {
                    if (inst[1] >= bound) return error.IdOutOfBound;
                    global_def[inst[1]] = true;
                },
                spv.Op.execution_mode => {
                    if (wc >= 6 and inst[2] == spv.ExecutionMode.local_size) {
                        stats.local_x = inst[3];
                        stats.local_y = inst[4];
                        stats.local_z = inst[5];
                    }
                },
                spv.Op.type_void => {
                    type_kind[inst[1]] = .void_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_bool => {
                    type_kind[inst[1]] = .bool_ty;
                    type_size[inst[1]] = 4;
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
                spv.Op.type_struct => {
                    type_kind[inst[1]] = .struct_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_pointer => {
                    type_kind[inst[1]] = .ptr_ty;
                    ptr_sc[inst[1]] = inst[2];
                    ptr_pointee[inst[1]] = inst[3];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_function => {
                    type_kind[inst[1]] = .fn_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.constant => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (wc == 4) const_u32[inst[2]] = inst[3];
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
    if (stats.local_x == 0 or stats.local_y == 0 or stats.local_z == 0) return error.MissingLocalSize;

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
            if (inst[1] >= bound) return error.IdOutOfBound;
            if (label_to_blk[inst[1]] != -1) return error.DuplicateLabel;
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
                spv.Op.ret => {
                    blk_terminated = true;
                },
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
        const s0 = blk_succ0.items[u];
        const s1 = blk_succ1.items[u];
        if (s0 >= 0) {
            const v: usize = @intCast(s0);
            try preds_lists[v].append(a, u);
            if (!visited[v]) {
                visited[v] = true;
                try dfs_stack.append(a, v);
            }
        }
        if (s1 >= 0) {
            const v: usize = @intCast(s1);
            try preds_lists[v].append(a, u);
            if (!visited[v]) {
                visited[v] = true;
                try dfs_stack.append(a, v);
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
                for (preds_lists[bi].items) |p| {
                    inter &= dom[p * dom_words + wi];
                }
                if (wi == bi / 64) {
                    inter |= (@as(u64, 1) << @intCast(bi & 63));
                }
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

            if (op == spv.Op.ret) {
                stats.ret_count += 1;
            } else if (op == spv.Op.control_barrier) {
                stats.barrier_count += 1;
            } else if (op == spv.Op.ext_inst) {
                if (wc >= 5 and inst[4] == spv.Glsl.unpack_half_2x16) {
                    stats.unpack_half_2x16_count += 1;
                } else if (wc >= 5 and inst[4] == spv.Glsl.pack_half_2x16) {
                    stats.pack_half_2x16_count += 1;
                }
            } else if (op == spv.Op.access_chain) {
                if (push_var_id != 0 and wc >= 6 and inst[3] == push_var_id) {
                    const slot_val = const_u32[inst[5]];
                    if (slot_val > stats.max_push_slot) stats.max_push_slot = slot_val;
                }
            } else if (op == spv.Op.load) {
                const rt = inst[1];
                if (wc >= 6 and (inst[4] & 0x2) != 0) {
                    const al = inst[5];
                    if (type_kind[rt] == .vec_ty and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                        if (type_vec_len[rt] == 4 and al == 16) stats.v4u32_align16_loads += 1;
                        if (type_vec_len[rt] == 4 and al == 8) stats.v4u32_align8_loads += 1;
                        if (type_vec_len[rt] == 2 and al == 8) stats.v2u32_align8_loads += 1;
                    } else if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 32) {
                        stats.v4f32_loads += 1;
                    }
                }
            }

            const has_res = switch (op) {
                spv.Op.label,
                spv.Op.store,
                spv.Op.branch,
                spv.Op.branch_conditional,
                spv.Op.selection_merge,
                spv.Op.loop_merge,
                spv.Op.control_barrier,
                spv.Op.ret,
                => false,
                else => true,
            };
            if (has_res) {
                if (wc < 3) return error.MalformedResultInstruction;
                const rid = inst[2];
                if (rid >= bound) return error.IdOutOfBound;
                if (global_def[rid] or def_blk[rid] != -1) return error.DuplicateResultId;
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
                    if (type_kind[pty] == .ptr_ty and ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                        const pe = ptr_pointee[pty];
                        if (type_kind[pe] == .int_ty and type_bits[pe] == 32) {
                            stats.psb_u32_store_count += 1;
                        } else if (type_kind[pe] == .float_ty and type_bits[pe] == 16) {
                            stats.psb_f16_store_count += 1;
                        }
                    }
                },
                spv.Op.load => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.composite_extract => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.ext_inst => {
                    first_op = 5;
                    last_op = wc;
                },
                spv.Op.control_barrier => {
                    first_op = 1;
                    last_op = wc;
                },
                else => {
                    if (wc > 3) {
                        first_op = 3;
                        last_op = wc;
                    }
                },
            }

            var oi = first_op;
            while (oi < last_op) : (oi += 1) {
                const oid = inst[oi];
                if (oid >= bound) return error.IdOutOfBound;
                if (global_def[oid]) continue;
                const dblk = def_blk[oid];
                if (dblk < 0) return error.UndefinedOperand;
                const db: usize = @intCast(dblk);
                if (db == bi) {
                    if (def_pos[oid] >= pos) return error.UseBeforeDefInBlock;
                } else {
                    const is_dom = (dom[bi * dom_words + db / 64] & (@as(u64, 1) << @intCast(db & 63))) != 0;
                    if (!is_dom) return error.NonDominatingUse;
                }
            }
            pos += wc;
        }
    }

    return stats;
}

const c_io = struct {
    const FILE = anyopaque;
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fwrite(ptr: *const anyopaque, size: usize, nmemb: usize, stream: *FILE) usize;
    extern "c" fn fclose(stream: *FILE) c_int;
    extern "c" fn remove(path: [*:0]const u8) c_int;
    extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
    extern "c" fn system(command: [*:0]const u8) c_int;
};

fn findSpirvValPath(a: std.mem.Allocator) !?[]u8 {
    if (@import("builtin").os.tag == .windows) return null;
    if (std.c.getenv("SPIRV_VAL")) |sv| {
        const s = std.mem.span(sv);
        if (s.len > 0 and c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
        "/opt/homebrew/share/android-commandlinetools/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val",
    };
    for (candidates) |path| {
        if (c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}

fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_m4_{s}.spv", .{name}, 0);
    defer {
        _ = c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }

    const fp = c_io.fopen(spv_path.ptr, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;

    const envs = [_][]const u8{ "vulkan1.2", "vulkan1.3" };
    for (envs) |env| {
        const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env {s} --scalar-block-layout {s}", .{ tool, env, spv_path }, 0);
        defer a.free(cmd);
        const rc = c_io.system(cmd.ptr);
        if (rc != 0) return error.SpirvValFailed;
    }
}

fn packF16PairBitsRef(lo: f16, hi: f16) u32 {
    const lo_u: u16 = @bitCast(lo);
    const hi_u: u16 = @bitCast(hi);
    return @as(u32, lo_u) | (@as(u32, hi_u) << 16);
}

fn unpackF16PairRef(word: u32) [2]f32 {
    const lo_h: f16 = @bitCast(@as(u16, @truncate(word)));
    const hi_h: f16 = @bitCast(@as(u16, @truncate(word >> 16)));
    return .{ @floatCast(lo_h), @floatCast(hi_h) };
}

fn readU32Le(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

fn refSituF32(g: f32, u: f32) f32 {
    const g_term = (SITU_BETA_F32 * std.math.tanh(std.math.clamp(g * SITU_BETA_INV_F32, -15.0, 15.0))) * (1.0 / (1.0 + @exp(-g)));
    const u_term = SITU_LIN_BETA_F32 * std.math.tanh(std.math.clamp(u * SITU_LIN_BETA_INV_F32, -15.0, 15.0));
    return g_term * u_term;
}

fn refSituF64(g: f64, u: f64) f64 {
    const g_term = (4.0 * std.math.tanh(std.math.clamp(g * 0.25, -15.0, 15.0))) * (1.0 / (1.0 + @exp(-g)));
    const u_term = 25.0 * std.math.tanh(std.math.clamp(u * 0.04, -15.0, 15.0));
    return g_term * u_term;
}

test "validate both wave 21 direct FP16 TILE_M=4 MoE GEMV SPIR-V modules" {
    const a = std.testing.allocator;
    const spirv_tool = try findSpirvValPath(a);
    defer if (spirv_tool) |p| a.free(p);

    try std.testing.expectEqual(@as(u32, 4), TILE_M4);
    try std.testing.expectEqual(@as(u32, 4), GU_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 8), DOWN_ROWS_PER_WG);

    const gu_words = try buildInk2MoeBucketGemvGuSituF16M4(a);
    defer a.free(gu_words);
    const gu_st = try validateDeepModule(a, gu_words);
    try std.testing.expectEqual(@as(u64, 0), gu_st.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), gu_st.barrier_count);
    try std.testing.expectEqual(@as(u32, 32), gu_st.local_x);
    try std.testing.expectEqual(@as(u32, 4), gu_st.local_y);
    try std.testing.expectEqual(@as(u32, 1), gu_st.local_z);
    try std.testing.expectEqual(@as(u32, 2), gu_st.ret_count);
    try std.testing.expectEqual(@as(u32, 6), gu_st.max_push_slot);
    try std.testing.expectEqual(@as(u32, 0), gu_st.v4f32_loads);
    try std.testing.expectEqual(@as(u32, 22), gu_st.v4u32_align16_loads);
    try std.testing.expectEqual(@as(u32, 0), gu_st.v4u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 0), gu_st.v2u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 84), gu_st.unpack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, 0), gu_st.pack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, TILE_M4), gu_st.psb_f16_store_count);
    try std.testing.expectEqual(@as(u32, 0), gu_st.psb_u32_store_count);
    try std.testing.expect(gu_words.len <= 14000);

    const dn_words = try buildInk2MoeBucketGemvDownF16InM4(a);
    defer a.free(dn_words);
    const dn_st = try validateDeepModule(a, dn_words);
    try std.testing.expectEqual(@as(u64, 0), dn_st.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), dn_st.barrier_count);
    try std.testing.expectEqual(@as(u32, 32), dn_st.local_x);
    try std.testing.expectEqual(@as(u32, 4), dn_st.local_y);
    try std.testing.expectEqual(@as(u32, 1), dn_st.local_z);
    try std.testing.expectEqual(@as(u32, 2), dn_st.ret_count);
    try std.testing.expectEqual(@as(u32, 5), dn_st.max_push_slot);
    try std.testing.expectEqual(@as(u32, 0), dn_st.v4f32_loads);
    try std.testing.expectEqual(@as(u32, 44), dn_st.v4u32_align16_loads);
    try std.testing.expectEqual(@as(u32, 3), dn_st.v4u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 1), dn_st.v2u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 181), dn_st.unpack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, TILE_M4), dn_st.pack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, TILE_M4), dn_st.psb_u32_store_count);
    try std.testing.expectEqual(@as(u32, TILE_M4 * 2), dn_st.psb_f16_store_count);
    try std.testing.expect(dn_words.len <= 18000);

    if (spirv_tool) |tool| {
        try validateWithKhronosSpirvVal(a, tool, "gu_situ_f16_m4", gu_words);
        try validateWithKhronosSpirvVal(a, tool, "down_f16_in_m4", dn_words);
    }
}

test "wave 21 GuSituF16M4 address alignment, 1x coverage, and end-to-end CPU parity" {
    const a = std.testing.allocator;

    // 1. Prove exact 1x element coverage and 16-byte FP16 activation alignment across n_tiles = 1, 2, 4, 5, 9.
    const x_base_addr: u64 = 0x0000_0005_2468_0000;
    const w_base_addr: u64 = 0x0000_0008_CAFE_0000;
    const test_h_dims = [_]u32{ 256, 512, 1024, 1280, 2304 };
    for (test_h_dims) |h_dim| {
        const n_tiles = h_dim >> 8;
        const n_tiles_4 = n_tiles & 0xFFFF_FFFC;
        const cov = try a.alloc(u8, h_dim);
        defer a.free(cov);
        @memset(cov, 0);

        for (0..32) |lane_usize| {
            const lane: u32 = @intCast(lane_usize);
            var t: u32 = 0;
            while (t < n_tiles_4) : (t += 4) {
                const tile_in_4 = lane >> 3;
                const v4_in_tile = lane & 7;
                const pay_off_fast = QK4_256_HEADER_BYTES + (v4_in_tile << 4);
                const tile_addr = w_base_addr + @as(u64, t + tile_in_4) * QK4_256_TILE_BYTES;
                try std.testing.expectEqual(@as(u64, 0), (tile_addr + pay_off_fast) % 16);
                const k0 = (t << 8) + (lane << 5);
                for (0..4) |wi| {
                    const kw0 = k0 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |tok| {
                        const row_addr = x_base_addr + ((@as(u64, tok) * @as(u64, h_dim)) << 1);
                        const x_addr = row_addr + (@as(u64, kw0) << 1);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| cov[kw0 + ni] += 1;
                }
            }
            while (t < n_tiles) : (t += 1) {
                const k0_t = (t << 8) + (lane << 3);
                for (0..TILE_M4) |tok| {
                    const row_addr = x_base_addr + ((@as(u64, tok) * @as(u64, h_dim)) << 1);
                    const x_addr = row_addr + (@as(u64, k0_t) << 1);
                    try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                }
                for (0..8) |ni| cov[k0_t + ni] += 1;
            }
        }
        for (cov) |c| try std.testing.expectEqual(@as(u8, 1), c);
    }

    // 2. End-to-end CPU parity across h_dim = 256, 2304, i_dim = 128..1152 (+ odd 13), m_count = 1..4, multi-expert.
    const Case = struct { h_dim: usize, i_dim: usize, m_start: usize, m_count: usize, expert_id: usize };
    const cases = [_]Case{
        .{ .h_dim = 256, .i_dim = 13, .m_start = 1, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 128, .m_start = 0, .m_count = 1, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 256, .m_start = 2, .m_count = 2, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 384, .m_start = 1, .m_count = 3, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 512, .m_start = 3, .m_count = 4, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 640, .m_start = 0, .m_count = 2, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 768, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 1024, .m_start = 1, .m_count = 4, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 1152, .m_start = 4, .m_count = 4, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 128, .m_start = 0, .m_count = 1, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 256, .m_start = 1, .m_count = 2, .expert_id = 0 },
        .{ .h_dim = 2304, .i_dim = 384, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 512, .m_start = 0, .m_count = 4, .expert_id = 0 },
        .{ .h_dim = 2304, .i_dim = 640, .m_start = 3, .m_count = 1, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 768, .m_start = 1, .m_count = 2, .expert_id = 0 },
        .{ .h_dim = 2304, .i_dim = 1024, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 1152, .m_start = 2, .m_count = 4, .expert_id = 1 },
    };
    const sentinel_bits: u16 = 0x7C01;
    const n_rows_in: usize = 6;

    for (cases) |gc| {
        const n_experts: usize = gc.expert_id + 1;
        const n_tiles = gc.h_dim >> 8;
        const n_tiles_4 = n_tiles & ~@as(usize, 3);
        const row_stride = n_tiles * QK4_256_TILE_BYTES;
        const exp_stride = 2 * gc.i_dim * row_stride;
        const total_m = gc.m_start + gc.m_count + 2;

        const w_bytes = try a.alloc(u8, n_experts * exp_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        const exp_off = gc.expert_id * exp_stride;
        for (0..2 * gc.i_dim) |r| {
            for (0..n_tiles) |t| {
                const base = exp_off + r * row_stride + t * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const sc_h: f16 = @floatCast(0.008 + @as(f32, @floatFromInt((r * 3 + t + sub) & 7)) * 0.0012);
                    const bi_h: f16 = @floatCast(-0.06 + @as(f32, @floatFromInt((r * 5 + t * 2 + sub) & 7)) * 0.011);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((r * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const x_bytes = try a.alloc(u8, n_rows_in * gc.h_dim * 2);
        defer a.free(x_bytes);
        for (0..n_rows_in) |row| {
            for (0..gc.h_dim) |k| {
                const xv_f16: f16 = @floatCast(@sin(@as(f32, @floatFromInt(row)) * 0.43 + @as(f32, @floatFromInt(k)) * 0.017) * 0.09);
                std.mem.writeInt(u16, x_bytes[(row * gc.h_dim + k) * 2 ..][0..2], @bitCast(xv_f16), .little);
            }
        }

        var bucket_tok = try a.alloc(u32, total_m);
        defer a.free(bucket_tok);
        for (0..total_m) |m| {
            bucket_tok[m] = @intCast((m * 5 + 1) % n_rows_in);
        }

        const out_bytes = try a.alloc(u8, total_m * gc.i_dim * 2 + 16);
        defer a.free(out_bytes);
        var si: usize = 0;
        while (si < out_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_bytes[si..][0..2], sentinel_bits, .little);
        }

        const n_wg_x = ceilDiv(@intCast(gc.i_dim), GU_ROWS_PER_WG);
        var max_err: f32 = 0.0;

        for (0..n_wg_x) |wg_x| {
            for (0..GU_ROWS_PER_WG) |ly| {
                const r = (wg_x << 2) + ly;
                if (r >= gc.i_dim) continue;
                const g_row = exp_off + r * row_stride;
                const u_row = g_row + gc.i_dim * row_stride;

                var sum_g = std.mem.zeroes([TILE_M4]f32);
                var sum_u = std.mem.zeroes([TILE_M4]f32);
                for (0..32) |lane| {
                    var ag = std.mem.zeroes([TILE_M4]f32);
                    var au = std.mem.zeroes([TILE_M4]f32);
                    var t: usize = 0;
                    while (t < n_tiles_4) : (t += 4) {
                        const tile_in_4 = lane >> 3;
                        const v4_in_tile = lane & 7;
                        const sub = v4_in_tile >> 1;
                        const tile_off = (t + tile_in_4) * QK4_256_TILE_BYTES;
                        const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_row + tile_off + sub * 4));
                        const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_row + tile_off + sub * 4));
                        const k0 = (t << 8) + (lane << 5);
                        for (0..4) |wi| {
                            const gw_word = readU32Le(w_bytes, g_row + tile_off + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                            const uw_word = readU32Le(w_bytes, u_row + tile_off + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                            var gw: [8]f32 = undefined;
                            var uw: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const qg: f32 = @floatFromInt((gw_word >> @intCast(ni * 4)) & 0xF);
                                const qu: f32 = @floatFromInt((uw_word >> @intCast(ni * 4)) & 0xF);
                                gw[ni] = @mulAdd(f32, qg, g_sb[0], g_sb[1]);
                                uw[ni] = @mulAdd(f32, qu, u_sb[0], u_sb[1]);
                            }
                            const kw0 = k0 + wi * 8;
                            for (0..gc.m_count) |lm| {
                                const tok = bucket_tok[gc.m_start + lm];
                                const x_off = (tok * gc.h_dim + kw0) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                    ag[lm] = @mulAdd(f32, xp[0], gw[pi * 2], ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[0], uw[pi * 2], au[lm]);
                                    ag[lm] = @mulAdd(f32, xp[1], gw[pi * 2 + 1], ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[1], uw[pi * 2 + 1], au[lm]);
                                }
                            }
                        }
                    }
                    while (t < n_tiles) : (t += 1) {
                        const sub = lane >> 3;
                        const tile_off = t * QK4_256_TILE_BYTES;
                        const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_row + tile_off + sub * 4));
                        const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_row + tile_off + sub * 4));
                        const gw_word = readU32Le(w_bytes, g_row + tile_off + QK4_256_HEADER_BYTES + lane * 4);
                        const uw_word = readU32Le(w_bytes, u_row + tile_off + QK4_256_HEADER_BYTES + lane * 4);
                        var gw: [8]f32 = undefined;
                        var uw: [8]f32 = undefined;
                        for (0..8) |ni| {
                            const qg: f32 = @floatFromInt((gw_word >> @intCast(ni * 4)) & 0xF);
                            const qu: f32 = @floatFromInt((uw_word >> @intCast(ni * 4)) & 0xF);
                            gw[ni] = @mulAdd(f32, qg, g_sb[0], g_sb[1]);
                            uw[ni] = @mulAdd(f32, qu, u_sb[0], u_sb[1]);
                        }
                        const k0_t = (t << 8) + (lane << 3);
                        for (0..gc.m_count) |lm| {
                            const tok = bucket_tok[gc.m_start + lm];
                            const x_off = (tok * gc.h_dim + k0_t) * 2;
                            for (0..4) |pi| {
                                const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                ag[lm] = @mulAdd(f32, xp[0], gw[pi * 2], ag[lm]);
                                au[lm] = @mulAdd(f32, xp[0], uw[pi * 2], au[lm]);
                                ag[lm] = @mulAdd(f32, xp[1], gw[pi * 2 + 1], ag[lm]);
                                au[lm] = @mulAdd(f32, xp[1], uw[pi * 2 + 1], au[lm]);
                            }
                        }
                    }
                    for (0..gc.m_count) |lm| {
                        sum_g[lm] += ag[lm];
                        sum_u[lm] += au[lm];
                    }
                }
                for (0..gc.m_count) |lm| {
                    const dst_off = ((gc.m_start + lm) * gc.i_dim + r) * 2;
                    const out_h: f16 = @floatCast(refSituF32(sum_g[lm], sum_u[lm]));
                    std.mem.writeInt(u16, out_bytes[dst_off..][0..2], @bitCast(out_h), .little);
                }
            }
        }

        for (0..gc.m_count) |lm| {
            const tok = bucket_tok[gc.m_start + lm];
            for (0..gc.i_dim) |r| {
                var g_ref: f64 = 0.0;
                var u_ref: f64 = 0.0;
                for (0..gc.h_dim) |k| {
                    const ti = k >> 8;
                    const sub = (k >> 6) & 3;
                    const byte_idx = (k & 255) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const g_base = exp_off + r * row_stride + ti * QK4_256_TILE_BYTES;
                    const u_base = g_base + gc.i_dim * row_stride;
                    const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + sub * 4));
                    const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + sub * 4));
                    const qg: f64 = @floatFromInt((w_bytes[g_base + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const qu: f64 = @floatFromInt((w_bytes[u_base + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const x_bits = std.mem.readInt(u16, x_bytes[(tok * gc.h_dim + k) * 2 ..][0..2], .little);
                    const xv: f64 = @floatCast(@as(f16, @bitCast(x_bits)));
                    g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                    u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
                }
                const dst_off = ((gc.m_start + lm) * gc.i_dim + r) * 2;
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, out_bytes[dst_off..][0..2], .little))));
                const exp_f32: f32 = @floatCast(@as(f16, @floatCast(refSituF64(g_ref, u_ref))));
                const err = @abs(got_f32 - exp_f32);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 1e-3);

        for (0..gc.m_start * gc.i_dim) |idx| {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little));
        }
        var tail_off = (gc.m_start + gc.m_count) * gc.i_dim * 2;
        while (tail_off < out_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[tail_off..][0..2], .little));
        }
    }
}

test "wave 21 DownF16InM4 address alignment, 1x coverage, and end-to-end CPU parity" {
    const a = std.testing.allocator;

    // 1. Prove exact 1x element coverage, 8-byte weight alignment, and 16-byte stride-indexed FP16 activation alignment across n_tiles = 1..9, 15.
    const act_base_addr: u64 = 0x0000_0007_1234_5000;
    const w_base_addr: u64 = 0x0000_0009_ABCD_0000;
    const test_n_tiles = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 15 };
    for (test_n_tiles) |n_tiles| {
        const i_dim: u32 = n_tiles << 7;
        const n_tiles_8 = n_tiles & 0xFFFF_FFF8;
        const n_tiles_4 = n_tiles & 0xFFFF_FFFC;
        const n_tiles_2 = n_tiles & 0xFFFF_FFFE;
        const row_stride_bytes: u64 = @as(u64, n_tiles) * QK4_128_TILE_BYTES;
        const m_start: u32 = 5;
        const act_row_stride: u64 = @as(u64, i_dim) << 1;
        const act_row0: u64 = act_base_addr + ((@as(u64, m_start) * @as(u64, i_dim)) << 1);
        const w_row0_base: u64 = w_base_addr + row_stride_bytes * 6;
        const w_row1_base: u64 = w_row0_base + row_stride_bytes;

        const cov_r0 = try a.alloc(u8, i_dim);
        defer a.free(cov_r0);
        const cov_r1 = try a.alloc(u8, i_dim);
        defer a.free(cov_r1);
        @memset(cov_r0, 0);
        @memset(cov_r1, 0);

        for (0..32) |lane_usize| {
            const lane: u32 = @intCast(lane_usize);
            var t: u32 = 0;
            while (t < n_tiles_8) : (t += 8) {
                const tile8_off: u64 = @as(u64, t + (lane >> 2)) * QK4_128_TILE_BYTES;
                const v4_in = lane & 3;
                const pay8_off = QK4_128_HEADER_BYTES + (v4_in << 4);
                try std.testing.expectEqual(@as(u64, 0), (w_row0_base + tile8_off + pay8_off) % 8);
                try std.testing.expectEqual(w_row1_base + tile8_off, w_row0_base + tile8_off + row_stride_bytes);
                const k0_8 = (t << 7) + (lane << 5);
                for (0..4) |wi| {
                    const kw0 = k0_8 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 1);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 1), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        cov_r0[kw0 + ni] += 1;
                        cov_r1[kw0 + ni] += 1;
                    }
                }
            }

            const is_hi = lane >= 16;
            const lane_in16 = lane & 15;
            if (n_tiles_8 < n_tiles_4) {
                const tile4_in = lane_in16 >> 2;
                const v4_in4 = lane_in16 & 3;
                const pay4_off = QK4_128_HEADER_BYTES + (v4_in4 << 4);
                const tile4_base0 = w_row0_base + @as(u64, n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                const tile4_addr = if (is_hi) tile4_base0 + row_stride_bytes else tile4_base0;
                try std.testing.expectEqual(@as(u64, 0), (tile4_addr + pay4_off) % 8);
                const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                for (0..4) |wi| {
                    const kw0 = k0_4 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 1);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 1), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        if (is_hi) cov_r1[kw0 + ni] += 1 else cov_r0[kw0 + ni] += 1;
                    }
                }
            }
            if (n_tiles_4 < n_tiles_2) {
                const tile2_in = lane_in16 >> 3;
                const v2_in2 = lane_in16 & 7;
                const pay2_off = QK4_128_HEADER_BYTES + (v2_in2 << 3);
                const tile2_base0 = w_row0_base + @as(u64, n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                const tile2_addr = if (is_hi) tile2_base0 + row_stride_bytes else tile2_base0;
                try std.testing.expectEqual(@as(u64, 0), (tile2_addr + pay2_off) % 8);
                const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                for (0..2) |wi| {
                    const kw0 = k0_2 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 1);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 1), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        if (is_hi) cov_r1[kw0 + ni] += 1 else cov_r0[kw0 + ni] += 1;
                    }
                }
            }
            if (n_tiles_2 < n_tiles) {
                const k0_1 = (n_tiles_2 << 7) + (lane_in16 << 3);
                for (0..TILE_M4) |lm| {
                    const x_addr = act_row0 + (@as(u64, k0_1 + @as(u32, @intCast(lm)) * i_dim) << 1);
                    try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, k0_1) << 1), x_addr);
                    try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                }
                for (0..8) |ni| {
                    if (is_hi) cov_r1[k0_1 + ni] += 1 else cov_r0[k0_1 + ni] += 1;
                }
            }
        }
        for (0..i_dim) |k| {
            try std.testing.expectEqual(@as(u8, 1), cov_r0[k]);
            try std.testing.expectEqual(@as(u8, 1), cov_r1[k]);
        }
    }

    // 2. End-to-end CPU parity across i_dim = 128..1152 (+ 1920), h_dim = 256, 2304, even & odd h_dim, m_count = 1..4.
    const Case = struct { i_dim: usize, h_dim: usize, m_start: usize, m_count: usize, expert_id: usize };
    const cases = [_]Case{
        .{ .i_dim = 128, .h_dim = 1, .m_start = 1, .m_count = 1, .expert_id = 1 },
        .{ .i_dim = 128, .h_dim = 256, .m_start = 0, .m_count = 1, .expert_id = 0 },
        .{ .i_dim = 256, .h_dim = 257, .m_start = 2, .m_count = 2, .expert_id = 1 },
        .{ .i_dim = 384, .h_dim = 256, .m_start = 1, .m_count = 3, .expert_id = 0 },
        .{ .i_dim = 512, .h_dim = 256, .m_start = 3, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 640, .h_dim = 257, .m_start = 0, .m_count = 2, .expert_id = 0 },
        .{ .i_dim = 768, .h_dim = 256, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .i_dim = 896, .h_dim = 17, .m_start = 1, .m_count = 4, .expert_id = 0 },
        .{ .i_dim = 1024, .h_dim = 256, .m_start = 0, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 1152, .h_dim = 256, .m_start = 2, .m_count = 4, .expert_id = 0 },
        .{ .i_dim = 1920, .h_dim = 25, .m_start = 1, .m_count = 3, .expert_id = 1 },
        .{ .i_dim = 128, .h_dim = 2304, .m_start = 0, .m_count = 1, .expert_id = 0 },
        .{ .i_dim = 256, .h_dim = 2304, .m_start = 1, .m_count = 2, .expert_id = 1 },
        .{ .i_dim = 384, .h_dim = 2305, .m_start = 2, .m_count = 3, .expert_id = 0 },
        .{ .i_dim = 512, .h_dim = 2304, .m_start = 0, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 640, .h_dim = 2304, .m_start = 1, .m_count = 1, .expert_id = 0 },
        .{ .i_dim = 768, .h_dim = 2304, .m_start = 2, .m_count = 2, .expert_id = 1 },
        .{ .i_dim = 1024, .h_dim = 2304, .m_start = 1, .m_count = 3, .expert_id = 0 },
        .{ .i_dim = 1152, .h_dim = 2304, .m_start = 3, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 1152, .h_dim = 2305, .m_start = 2, .m_count = 2, .expert_id = 0 },
    };
    const sentinel_bits: u16 = 0x7C01;

    for (cases) |dc| {
        const n_experts: usize = dc.expert_id + 1;
        const n_tiles = dc.i_dim >> 7;
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        const n_tiles_4 = n_tiles & ~@as(usize, 3);
        const n_tiles_2 = n_tiles & ~@as(usize, 1);
        const total_m = dc.m_start + dc.m_count + 2;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const exp_stride = dc.h_dim * row_stride;

        const w_bytes = try a.alloc(u8, n_experts * exp_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        const exp_off = dc.expert_id * exp_stride;
        for (0..dc.h_dim) |r| {
            for (0..n_tiles) |t| {
                const base = exp_off + r * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.012 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.002);
                    const bi_h: f16 = @floatCast(-0.08 + @as(f32, @floatFromInt((r * 5 + sub) & 7)) * 0.013);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((r * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const act_bytes = try a.alloc(u8, total_m * dc.i_dim * 2);
        defer a.free(act_bytes);
        for (0..total_m) |m| {
            for (0..dc.i_dim) |k| {
                const av_f16: f16 = @floatCast(@sin(@as(f32, @floatFromInt(m)) * 0.37 + @as(f32, @floatFromInt(k)) * 0.019) * 0.14);
                std.mem.writeInt(u16, act_bytes[(m * dc.i_dim + k) * 2 ..][0..2], @bitCast(av_f16), .little);
            }
        }

        const out_bytes = try a.alloc(u8, total_m * dc.h_dim * 2 + 16);
        defer a.free(out_bytes);
        var si: usize = 0;
        while (si < out_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_bytes[si..][0..2], sentinel_bits, .little);
        }

        const h_even = (dc.h_dim & 1) == 0;
        const n_wg_x = ceilDiv(@intCast(dc.h_dim), DOWN_ROWS_PER_WG);
        const act_row0_idx = dc.m_start * dc.i_dim;
        var max_err: f32 = 0.0;

        for (0..n_wg_x) |wg_x| {
            for (0..GU_ROWS_PER_WG) |ly| {
                const r0 = ((wg_x << 2) + ly) << 1;
                if (r0 >= dc.h_dim) continue;
                const r1 = r0 + 1;
                const has_r1 = r1 < dc.h_dim;

                var sum0 = std.mem.zeroes([TILE_M4]f32);
                var sum1 = std.mem.zeroes([TILE_M4]f32);
                for (0..32) |lane| {
                    var a0 = std.mem.zeroes([TILE_M4]f32);
                    var a1 = std.mem.zeroes([TILE_M4]f32);
                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        const tile8_in = lane >> 2;
                        const v4_in = lane & 3;
                        const sub = v4_in >> 1;
                        const b0 = exp_off + r0 * row_stride + (t + tile8_in) * QK4_128_TILE_BYTES;
                        const b1 = if (has_r1) b0 + row_stride else 0;
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        for (0..4) |wi| {
                            const w0_word = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                            const w1_word = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4) else 0;
                            var w0: [8]f32 = undefined;
                            var w1: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const q0: f32 = @floatFromInt((w0_word >> @intCast(ni * 4)) & 0xF);
                                const q1: f32 = @floatFromInt((w1_word >> @intCast(ni * 4)) & 0xF);
                                w0[ni] = @mulAdd(f32, q0, sb0[0], sb0[1]);
                                w1[ni] = @mulAdd(f32, q1, sb1[0], sb1[1]);
                            }
                            const kw0 = (t << 7) + (lane << 5) + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    a0[lm] = @mulAdd(f32, xp[0], w0[pi * 2], a0[lm]);
                                    a1[lm] = @mulAdd(f32, xp[0], w1[pi * 2], a1[lm]);
                                    a0[lm] = @mulAdd(f32, xp[1], w0[pi * 2 + 1], a0[lm]);
                                    a1[lm] = @mulAdd(f32, xp[1], w1[pi * 2 + 1], a1[lm]);
                                }
                            }
                        }
                    }

                    const is_hi = lane >= 16;
                    const active_half = !is_hi or has_r1;
                    const lane_in16 = lane & 15;
                    if (n_tiles_8 < n_tiles_4 and active_half) {
                        const tile4_in = lane_in16 >> 2;
                        const v4_in4 = lane_in16 & 3;
                        const sub = v4_in4 >> 1;
                        const base0 = exp_off + r0 * row_stride + (n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                        for (0..4) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v4_in4 * 16 + wi * 4);
                            var wd: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                wd[ni] = @mulAdd(f32, qv, sb[0], sb[1]);
                            }
                            const kw0 = k0_4 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a1[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a0[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a0[lm]);
                                    }
                                }
                            }
                        }
                    }
                    if (n_tiles_4 < n_tiles_2 and active_half) {
                        const tile2_in = lane_in16 >> 3;
                        const v2_in2 = lane_in16 & 7;
                        const sub = v2_in2 >> 2;
                        const base0 = exp_off + r0 * row_stride + (n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                        for (0..2) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v2_in2 * 8 + wi * 4);
                            var wd: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                wd[ni] = @mulAdd(f32, qv, sb[0], sb[1]);
                            }
                            const kw0 = k0_2 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a1[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a0[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a0[lm]);
                                    }
                                }
                            }
                        }
                    }
                    if (n_tiles_2 < n_tiles and active_half) {
                        const sub = lane_in16 >> 3;
                        const base0 = exp_off + r0 * row_stride + n_tiles_2 * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + lane_in16 * 4);
                        var wd: [8]f32 = undefined;
                        for (0..8) |ni| {
                            const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                            wd[ni] = @mulAdd(f32, qv, sb[0], sb[1]);
                        }
                        const kw0 = (n_tiles_2 << 7) + (lane_in16 << 3);
                        for (0..dc.m_count) |lm| {
                            const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                            for (0..4) |pi| {
                                const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                if (is_hi) {
                                    a1[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a1[lm]);
                                    a1[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a1[lm]);
                                } else {
                                    a0[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a0[lm]);
                                    a0[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a0[lm]);
                                }
                            }
                        }
                    }

                    for (0..dc.m_count) |lm| {
                        sum0[lm] += a0[lm];
                        sum1[lm] += a1[lm];
                    }
                }

                for (0..dc.m_count) |lm| {
                    const byte_off = ((dc.m_start + lm) * dc.h_dim + r0) * 2;
                    if (has_r1 and h_even) {
                        try std.testing.expectEqual(@as(usize, 0), byte_off % 4);
                        std.mem.writeInt(u32, out_bytes[byte_off..][0..4], packF16PairBitsRef(@floatCast(sum0[lm]), @floatCast(sum1[lm])), .little);
                    } else {
                        std.mem.writeInt(u16, out_bytes[byte_off..][0..2], @bitCast(@as(f16, @floatCast(sum0[lm]))), .little);
                        if (has_r1) {
                            std.mem.writeInt(u16, out_bytes[byte_off + 2 ..][0..2], @bitCast(@as(f16, @floatCast(sum1[lm]))), .little);
                        }
                    }
                }
            }
        }

        for (0..dc.m_count) |lm| {
            for (0..dc.h_dim) |r| {
                var ref: f64 = 0.0;
                for (0..dc.i_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = exp_off + r * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const a_bits = std.mem.readInt(u16, act_bytes[((dc.m_start + lm) * dc.i_dim + k) * 2 ..][0..2], .little);
                    const av: f64 = @floatCast(@as(f16, @bitCast(a_bits)));
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const byte_off = ((dc.m_start + lm) * dc.h_dim + r) * 2;
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, out_bytes[byte_off..][0..2], .little))));
                const exp_f32: f32 = @floatCast(@as(f16, @floatCast(ref)));
                const err = @abs(got_f32 - exp_f32);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 1e-3);

        for (0..dc.m_start * dc.h_dim) |idx| {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little));
        }
        var tail_off = (dc.m_start + dc.m_count) * dc.h_dim * 2;
        while (tail_off < out_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[tail_off..][0..2], .little));
        }
    }
}

test "wave 21 chained GuSituF16M4 to DownF16InM4 end-to-end parity and tile edge cases" {
    const a = std.testing.allocator;
    const sentinel_bits: u16 = 0x7C01;

    const Shape = struct { h_dim: usize, i_dim: usize };
    const shapes = [_]Shape{
        .{ .h_dim = 256, .i_dim = 128 },
        .{ .h_dim = 2304, .i_dim = 1152 },
    };

    for (shapes) |sh| {
        const gu_tiles = sh.h_dim >> 8;
        const gu_tiles_4 = gu_tiles & ~@as(usize, 3);
        const gu_row_stride = gu_tiles * QK4_256_TILE_BYTES;
        const dn_tiles = sh.i_dim >> 7;
        const dn_tiles_8 = dn_tiles & ~@as(usize, 7);
        const dn_tiles_4 = dn_tiles & ~@as(usize, 3);
        const dn_tiles_2 = dn_tiles & ~@as(usize, 1);
        const dn_row_stride = dn_tiles * QK4_128_TILE_BYTES;

        const w_gu = try a.alloc(u8, 2 * sh.i_dim * gu_row_stride);
        defer a.free(w_gu);
        for (0..2 * sh.i_dim) |r| {
            for (0..gu_tiles) |t| {
                const base = r * gu_row_stride + t * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const sc_h: f16 = @floatCast(0.006 + @as(f32, @floatFromInt((r + t * 3 + sub) & 7)) * 0.001);
                    const bi_h: f16 = @floatCast(-0.045 + @as(f32, @floatFromInt((r * 3 + sub) & 7)) * 0.008);
                    std.mem.writeInt(u32, w_gu[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((r * 5 + t * 3 + bi * 7) & 15);
                    const hi: u8 = @intCast((r * 11 + t * 5 + bi * 3 + 2) & 15);
                    w_gu[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const w_dn = try a.alloc(u8, sh.h_dim * dn_row_stride);
        defer a.free(w_dn);
        for (0..sh.h_dim) |r| {
            for (0..dn_tiles) |t| {
                const base = r * dn_row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.008 + @as(f32, @floatFromInt((r * 3 + t + sub) & 7)) * 0.0015);
                    const bi_h: f16 = @floatCast(-0.055 + @as(f32, @floatFromInt((r * 7 + sub) & 7)) * 0.009);
                    std.mem.writeInt(u32, w_dn[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 3 + t * 7 + bi * 5) & 15);
                    const hi: u8 = @intCast((r * 9 + t * 11 + bi * 3 + 1) & 15);
                    w_dn[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const n_rows_in: usize = 6;
        const x_bytes = try a.alloc(u8, n_rows_in * sh.h_dim * 2);
        defer a.free(x_bytes);
        for (0..n_rows_in) |row| {
            for (0..sh.h_dim) |k| {
                const xv_h: f16 = @floatCast(@cos(@as(f32, @floatFromInt(row)) * 0.51 + @as(f32, @floatFromInt(k)) * 0.013) * 0.08);
                std.mem.writeInt(u16, x_bytes[(row * sh.h_dim + k) * 2 ..][0..2], @bitCast(xv_h), .little);
            }
        }

        const raw_m_counts = [_]usize{ 0, 1, 2, 3, 4, 7 };
        for (raw_m_counts) |raw_mc| {
            const m_count = @min(raw_mc, TILE_M4);
            const m_start: usize = 1;
            const total_m: usize = m_start + TILE_M4 + 3;
            const bucket_tok = try a.alloc(u32, total_m);
            defer a.free(bucket_tok);
            for (0..total_m) |m| bucket_tok[m] = @intCast((m * 3 + 2) % n_rows_in);

            const act_bytes = try a.alloc(u8, total_m * sh.i_dim * 2);
            defer a.free(act_bytes);
            const down_bytes = try a.alloc(u8, total_m * sh.h_dim * 2);
            defer a.free(down_bytes);
            var si: usize = 0;
            while (si < act_bytes.len) : (si += 2) std.mem.writeInt(u16, act_bytes[si..][0..2], sentinel_bits, .little);
            si = 0;
            while (si < down_bytes.len) : (si += 2) std.mem.writeInt(u16, down_bytes[si..][0..2], sentinel_bits, .little);

            // Stage 1: GuSituF16M4 (skip tile_id >= total_tiles = 1, clamp raw_mc to TILE_M4).
            for (0..2) |tile_id| {
                if (tile_id >= 1) continue;
                for (0..sh.i_dim) |r| {
                    var sum_g = std.mem.zeroes([TILE_M4]f32);
                    var sum_u = std.mem.zeroes([TILE_M4]f32);
                    for (0..32) |lane| {
                        var ag = std.mem.zeroes([TILE_M4]f32);
                        var au = std.mem.zeroes([TILE_M4]f32);
                        var t: usize = 0;
                        while (t < gu_tiles_4) : (t += 4) {
                            const tile_in_4 = lane >> 3;
                            const v4_in = lane & 7;
                            const sub = v4_in >> 1;
                            const toff = (t + tile_in_4) * QK4_256_TILE_BYTES;
                            const g_sb = unpackF16PairRef(readU32Le(w_gu, r * gu_row_stride + toff + sub * 4));
                            const u_sb = unpackF16PairRef(readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + sub * 4));
                            for (0..4) |wi| {
                                const gw_w = readU32Le(w_gu, r * gu_row_stride + toff + QK4_256_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const uw_w = readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + QK4_256_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const kw0 = (t << 8) + (lane << 5) + wi * 8;
                                for (0..m_count) |lm| {
                                    const x_off = (bucket_tok[m_start + lm] * sh.h_dim + kw0) * 2;
                                    for (0..4) |pi| {
                                        const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                        const qg0: f32 = @floatFromInt((gw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const qg1: f32 = @floatFromInt((gw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        const qu0: f32 = @floatFromInt((uw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const qu1: f32 = @floatFromInt((uw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        ag[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qg0, g_sb[0], g_sb[1]), ag[lm]);
                                        au[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qu0, u_sb[0], u_sb[1]), au[lm]);
                                        ag[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qg1, g_sb[0], g_sb[1]), ag[lm]);
                                        au[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qu1, u_sb[0], u_sb[1]), au[lm]);
                                    }
                                }
                            }
                        }
                        while (t < gu_tiles) : (t += 1) {
                            const sub = lane >> 3;
                            const toff = t * QK4_256_TILE_BYTES;
                            const g_sb = unpackF16PairRef(readU32Le(w_gu, r * gu_row_stride + toff + sub * 4));
                            const u_sb = unpackF16PairRef(readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + sub * 4));
                            const gw_w = readU32Le(w_gu, r * gu_row_stride + toff + QK4_256_HEADER_BYTES + lane * 4);
                            const uw_w = readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + QK4_256_HEADER_BYTES + lane * 4);
                            const kw0 = (t << 8) + (lane << 3);
                            for (0..m_count) |lm| {
                                const x_off = (bucket_tok[m_start + lm] * sh.h_dim + kw0) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                    const qg0: f32 = @floatFromInt((gw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                    const qg1: f32 = @floatFromInt((gw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                    const qu0: f32 = @floatFromInt((uw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                    const qu1: f32 = @floatFromInt((uw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                    ag[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qg0, g_sb[0], g_sb[1]), ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qu0, u_sb[0], u_sb[1]), au[lm]);
                                    ag[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qg1, g_sb[0], g_sb[1]), ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qu1, u_sb[0], u_sb[1]), au[lm]);
                                }
                            }
                        }
                        for (0..m_count) |lm| {
                            sum_g[lm] += ag[lm];
                            sum_u[lm] += au[lm];
                        }
                    }
                    for (0..m_count) |lm| {
                        const out_h: f16 = @floatCast(refSituF32(sum_g[lm], sum_u[lm]));
                        std.mem.writeInt(u16, act_bytes[((m_start + lm) * sh.i_dim + r) * 2 ..][0..2], @bitCast(out_h), .little);
                    }
                }
            }

            // Stage 2: DownF16InM4 consuming act_bytes directly with zero conversion.
            for (0..2) |tile_id| {
                if (tile_id >= 1) continue;
                var r0: usize = 0;
                while (r0 < sh.h_dim) : (r0 += 2) {
                    var sum0 = std.mem.zeroes([TILE_M4]f32);
                    var sum1 = std.mem.zeroes([TILE_M4]f32);
                    for (0..32) |lane| {
                        var a0 = std.mem.zeroes([TILE_M4]f32);
                        var a1 = std.mem.zeroes([TILE_M4]f32);
                        var t: usize = 0;
                        while (t < dn_tiles_8) : (t += 8) {
                            const tile8_in = lane >> 2;
                            const v4_in = lane & 3;
                            const sub = v4_in >> 1;
                            const b0 = r0 * dn_row_stride + (t + tile8_in) * QK4_128_TILE_BYTES;
                            const b1 = b0 + dn_row_stride;
                            const sb0 = unpackF16PairRef(readU32Le(w_dn, b0 + sub * 4));
                            const sb1 = unpackF16PairRef(readU32Le(w_dn, b1 + sub * 4));
                            for (0..4) |wi| {
                                const w0_w = readU32Le(w_dn, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const w1_w = readU32Le(w_dn, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const kw0 = (t << 7) + (lane << 5) + wi * 8;
                                for (0..m_count) |lm| {
                                    const x_off = ((m_start + lm) * sh.i_dim + kw0) * 2;
                                    for (0..4) |pi| {
                                        const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                        const q00: f32 = @floatFromInt((w0_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const q01: f32 = @floatFromInt((w0_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        const q10: f32 = @floatFromInt((w1_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const q11: f32 = @floatFromInt((w1_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        a0[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, q00, sb0[0], sb0[1]), a0[lm]);
                                        a1[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, q10, sb1[0], sb1[1]), a1[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, q01, sb0[0], sb0[1]), a0[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, q11, sb1[0], sb1[1]), a1[lm]);
                                    }
                                }
                            }
                        }
                        const is_hi = lane >= 16;
                        const l16 = lane & 15;
                        if (dn_tiles_8 == dn_tiles_4 and dn_tiles_4 == dn_tiles_2 and dn_tiles_2 < dn_tiles) {
                            const sub = l16 >> 3;
                            const b = (if (is_hi) r0 + 1 else r0) * dn_row_stride + dn_tiles_2 * QK4_128_TILE_BYTES;
                            const sb = unpackF16PairRef(readU32Le(w_dn, b + sub * 4));
                            const ww = readU32Le(w_dn, b + QK4_128_HEADER_BYTES + l16 * 4);
                            const kw0 = (dn_tiles_2 << 7) + (l16 << 3);
                            for (0..m_count) |lm| {
                                const x_off = ((m_start + lm) * sh.i_dim + kw0) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    const q0: f32 = @floatFromInt((ww >> @intCast((pi * 2) * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((ww >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                    const w0v = @mulAdd(f32, q0, sb[0], sb[1]);
                                    const w1v = @mulAdd(f32, q1, sb[0], sb[1]);
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xp[0], w0v, a1[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], w1v, a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xp[0], w0v, a0[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], w1v, a0[lm]);
                                    }
                                }
                            }
                        }
                        for (0..m_count) |lm| {
                            sum0[lm] += a0[lm];
                            sum1[lm] += a1[lm];
                        }
                    }
                    for (0..m_count) |lm| {
                        const off = ((m_start + lm) * sh.h_dim + r0) * 2;
                        std.mem.writeInt(u32, down_bytes[off..][0..4], packF16PairBitsRef(@floatCast(sum0[lm]), @floatCast(sum1[lm])), .little);
                    }
                }
            }

            // Verify chained numeric accuracy against full f64 reference with FP16 boundary rounding.
            var max_act_err: f32 = 0.0;
            var max_dn_err: f32 = 0.0;
            const act_ref = try a.alloc(f64, m_count * sh.i_dim);
            defer a.free(act_ref);
            for (0..m_count) |lm| {
                const tok = bucket_tok[m_start + lm];
                for (0..sh.i_dim) |r| {
                    var g_ref: f64 = 0.0;
                    var u_ref: f64 = 0.0;
                    for (0..sh.h_dim) |k| {
                        const ti = k >> 8;
                        const sub = (k >> 6) & 3;
                        const bidx = (k & 255) >> 1;
                        const shf: u3 = @intCast((k & 1) * 4);
                        const gb = r * gu_row_stride + ti * QK4_256_TILE_BYTES;
                        const ub = (sh.i_dim + r) * gu_row_stride + ti * QK4_256_TILE_BYTES;
                        const g_sb = unpackF16PairRef(readU32Le(w_gu, gb + sub * 4));
                        const u_sb = unpackF16PairRef(readU32Le(w_gu, ub + sub * 4));
                        const qg: f64 = @floatFromInt((w_gu[gb + QK4_256_HEADER_BYTES + bidx] >> shf) & 0xF);
                        const qu: f64 = @floatFromInt((w_gu[ub + QK4_256_HEADER_BYTES + bidx] >> shf) & 0xF);
                        const xv: f64 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, x_bytes[(tok * sh.h_dim + k) * 2 ..][0..2], .little))));
                        g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                        u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
                    }
                    const ref_h: f16 = @floatCast(refSituF64(g_ref, u_ref));
                    act_ref[lm * sh.i_dim + r] = @floatCast(ref_h);
                    const got_h: f16 = @bitCast(std.mem.readInt(u16, act_bytes[((m_start + lm) * sh.i_dim + r) * 2 ..][0..2], .little));
                    const err = @abs(@as(f32, @floatCast(got_h)) - @as(f32, @floatCast(ref_h)));
                    if (err > max_act_err) max_act_err = err;
                }
            }
            for (0..m_count) |lm| {
                for (0..sh.h_dim) |r| {
                    var d_ref: f64 = 0.0;
                    for (0..sh.i_dim) |k| {
                        const ti = k >> 7;
                        const sub = (k >> 6) & 1;
                        const bidx = (k & 127) >> 1;
                        const shf: u3 = @intCast((k & 1) * 4);
                        const base = r * dn_row_stride + ti * QK4_128_TILE_BYTES;
                        const sb = unpackF16PairRef(readU32Le(w_dn, base + sub * 4));
                        const q: f64 = @floatFromInt((w_dn[base + QK4_128_HEADER_BYTES + bidx] >> shf) & 0xF);
                        d_ref += act_ref[lm * sh.i_dim + k] * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                    }
                    const got_h: f16 = @bitCast(std.mem.readInt(u16, down_bytes[((m_start + lm) * sh.h_dim + r) * 2 ..][0..2], .little));
                    const exp_h: f16 = @floatCast(d_ref);
                    const err = @abs(@as(f32, @floatCast(got_h)) - @as(f32, @floatCast(exp_h)));
                    if (err > max_dn_err) max_dn_err = err;
                }
            }
            try std.testing.expect(max_act_err < 1e-3);
            try std.testing.expect(max_dn_err < 1e-3);

            // Verify sentinel guard rows untouched (including all rows when raw_mc=0 and rows 4..6 when raw_mc=7).
            for (0..m_start * sh.h_dim) |idx| {
                try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, down_bytes[idx * 2 ..][0..2], .little));
            }
            for ((m_start + m_count) * sh.h_dim..total_m * sh.h_dim) |idx| {
                try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, down_bytes[idx * 2 ..][0..2], .little));
            }
            for ((m_start + m_count) * sh.i_dim..total_m * sh.i_dim) |idx| {
                try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, act_bytes[idx * 2 ..][0..2], .little));
            }
        }
    }
}

test "wave 26 nontemporal mall streaming moe m4 spirv emission" {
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

    const gu_std = try buildInk2MoeBucketGemvGuSituF16M4(a);
    defer a.free(gu_std);
    const gu_nt = try buildInk2MoeBucketGemvGuSituF16M4Nt(a);
    defer a.free(gu_nt);
    const dn_std = try buildInk2MoeBucketGemvDownF16InM4(a);
    defer a.free(dn_std);
    const dn_nt = try buildInk2MoeBucketGemvDownF16InM4Nt(a);
    defer a.free(dn_nt);

    try spv.validateModule(gu_nt);
    try spv.validateModule(dn_nt);
    _ = try validateDeepModule(a, gu_nt);
    _ = try validateDeepModule(a, dn_nt);
    try std.testing.expectEqual(@as(u32, 0), countNtLoads(gu_std));
    try std.testing.expectEqual(@as(u32, 0), countNtLoads(dn_std));
    try std.testing.expect(countNtLoads(gu_nt) >= 8);
    try std.testing.expect(countNtLoads(dn_nt) >= 8);
}
