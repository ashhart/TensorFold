//! Part 13 of 34 of kernels_inkling2_prefill.zig: emitWave5AccumDownHalfStride to TypeKind.
const spv = @import("spv.zig");
const Builder = spv.Builder;
const MOE_BUCKET_GEMV_TILE_M = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M;
const MOE_BUCKET_GEMV_TILE_M4 = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M4;
const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GEMV_ROWS_PER_WG;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const dequantQ4WordF32 = @import("kernels_inkling2_prefill_01.zig").dequantQ4WordF32;
const dequantQ4WordV4F32 = @import("kernels_inkling2_prefill_01.zig").dequantQ4WordV4F32;
const dotF32Word = @import("kernels_inkling2_prefill_01.zig").dotF32Word;
const emitContigAccumM8 = @import("kernels_inkling2_prefill_12.zig").emitContigAccumM8;
const emitSitu = @import("kernels_inkling2_prefill_01.zig").emitSitu;
const emitWave5AccumDownStride = @import("kernels_inkling2_prefill_12.zig").emitWave5AccumDownStride;
const emitWave5AccumGu = @import("kernels_inkling2_prefill_12.zig").emitWave5AccumGu;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const reduceWave32 = @import("kernels_inkling2_prefill_01.zig").reduceWave32;
const selectAcc8 = @import("kernels_inkling2_prefill_12.zig").selectAcc8;
const selectV4Word = @import("kernels_inkling2_prefill_01.zig").selectV4Word;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// Emits Wave 20b split-half stride-indexed single-row accumulation (lanes 0..15 -> acc0, lanes 16..31 -> acc1).
pub fn emitWave5AccumDownHalfStride(
    b: *Builder,
    comptime tile_m: u32,
    w_deq: [8]u32,
    row0: u32,
    row_stride_elems: u32,
    kw0: u32,
    m_count: u32,
    is_hi: u32,
    acc0: [tile_m]u32,
    acc1: [tile_m]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..tile_m) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const elem_off = if (lm == 0)
            kw0
        else if (lm == 1)
            b.uadd(kw0, row_stride_elems)
        else
            b.uadd(kw0, b.umul(b.constU32(@intCast(lm)), row_stride_elems));
        const x_addr = b.addrF32(row0, elem_off);
        const x0 = b.loadV4F32(x_addr);
        const x1 = b.loadV4F32(b.addrOff(x_addr, b.constU64(16)));
        const cur0 = b.loadVar(acc0[lm], tf32);
        const cur1 = b.loadVar(acc1[lm], tf32);
        const acc_in = b.select(tf32, is_hi, cur1, cur0);
        const acc_out = dotF32Word(b, w_deq, x0, x1, acc_in);
        b.storeVar(acc0[lm], b.select(tf32, is_hi, cur0, acc_out));
        b.storeVar(acc1[lm], b.select(tf32, is_hi, acc_out, cur1));
        b.ifEnd(if_m);
    }
}

// 5a. Dense 4-tile 128-bit burst QK4_256 GEMM for M=2..8 (unified single K-loop, DontUnroll wi/lm, 0B LDS, 0 barriers, <=52 VGPRs). Slots: 0=x_f32 [M, K], 1=w_qk4_256 [N, K], 2=y_f32 [M, N], 3=pack(K, N), 4=pack(M, 0). Grid=(ceil(N/4), ceil(M/8), 1), local=(32, 4, 1).
pub fn buildInk2GemmQk4M8Burst(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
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

    const m_rem = b.uMin(tu32, b.usub(m_dim, m0), b.constU32(MOE_BUCKET_GEMV_TILE_M));
    const x_row0 = b.addr2D(x_base, m0, k_dim, b.constU32(0), 2);
    const x_row_stride = b.shlU64(b.u32ToU64(k_dim), 2);

    const n_tiles = b.shr32(k_dim, b.constU32(8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const w_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(row), row_stride_bytes));

    var acc: [MOE_BUCKET_GEMV_TILE_M]u32 = undefined;
    inline for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
        acc[lm] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const wi_v = b.declVar(tu32);
    const lm_v = b.declVar(tu32);
    const w_v4_v = b.declVar(tv4u32);
    const sc_v = b.declVar(tf32);
    const bi_v = b.declVar(tf32);
    const k0_v = b.declVar(tu32);
    const nw_v = b.declVar(tu32);
    const step_v = b.declVar(tu32);

    const lp_k = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    loopCondDontUnroll(&b, lp_k, b.uLt(t, n_tiles));

    var if_fast = b.ifBegin(b.uLt(t, n_tiles_4));
    {
        const tile_in_4 = b.shr32(lane, b.constU32(3));
        const v4_in_tile = b.and32(lane, b.constU32(7));
        const hdr_off = b.u32ToU64(b.shl32(b.shr32(v4_in_tile, b.constU32(1)), b.constU32(2)));
        const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4))));
        const tile_addr = b.addrOff(w_row_base, b.mulU64(b.u32ToU64(b.uadd(t, tile_in_4)), b.constU64(QK4_256_TILE_BYTES)));
        const w_sb = b.unpackF16Pair(b.loadU32(b.addrOff(tile_addr, hdr_off)));
        b.storeVar(sc_v, b.compositeExtract(tf32, w_sb, 0));
        b.storeVar(bi_v, b.compositeExtract(tf32, w_sb, 1));
        b.storeVar(w_v4_v, b.loadV4U32(b.addrOff(tile_addr, pay_off)));
        b.storeVar(k0_v, b.uadd(b.shl32(t, b.constU32(8)), b.shl32(lane, b.constU32(5))));
        b.storeVar(nw_v, b.constU32(4));
        b.storeVar(step_v, b.constU32(4));
    }
    b.elseBegin(&if_fast);
    {
        const hdr_off = b.u32ToU64(b.shl32(b.shr32(lane, b.constU32(3)), b.constU32(2)));
        const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
        const t_addr = b.addrOff(w_row_base, b.mulU64(b.u32ToU64(t), b.constU64(QK4_256_TILE_BYTES)));
        const wt_sb = b.unpackF16Pair(b.loadU32(b.addrOff(t_addr, hdr_off)));
        const wt_w = b.loadU32(b.addrOff(t_addr, pay_off));
        b.storeVar(sc_v, b.compositeExtract(tf32, wt_sb, 0));
        b.storeVar(bi_v, b.compositeExtract(tf32, wt_sb, 1));
        b.storeVar(w_v4_v, b.compositeConstruct(tv4u32, &.{ wt_w, b.constU32(0), b.constU32(0), b.constU32(0) }));
        b.storeVar(k0_v, b.uadd(b.shl32(t, b.constU32(8)), b.shl32(lane, b.constU32(3))));
        b.storeVar(nw_v, b.constU32(1));
        b.storeVar(step_v, b.constU32(1));
    }
    b.ifEnd(if_fast);

    const w_v4 = b.loadVar(w_v4_v, tv4u32);
    const w_sc = b.loadVar(sc_v, tf32);
    const w_bi = b.loadVar(bi_v, tf32);
    const k0 = b.loadVar(k0_v, tu32);
    const n_words = b.loadVar(nw_v, tu32);

    b.storeVar(wi_v, b.constU32(0));
    const lp_wi = b.loopBegin();
    const wi = b.loadVar(wi_v, tu32);
    loopCondDontUnroll(&b, lp_wi, b.uLt(wi, n_words));
    const w_deq = dequantQ4WordV4F32(&b, selectV4Word(&b, w_v4, wi), w_sc, w_bi);
    const kw0 = b.uadd(k0, b.shl32(wi, b.constU32(3)));
    emitContigAccumM8(&b, w_deq, x_row0, x_row_stride, kw0, m_rem, lm_v, acc);
    b.loopContinue(lp_wi);
    b.storeVar(wi_v, b.uadd(b.loadVar(wi_v, tu32), b.constU32(1)));
    b.loopEnd(lp_wi);

    b.loopContinue(lp_k);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.loadVar(step_v, tu32)));
    b.loopEnd(lp_k);

    b.storeVar(lm_v, b.constU32(0));
    const lp_ep = b.loopBegin();
    const lm_ep = b.loadVar(lm_v, tu32);
    loopCondDontUnroll(&b, lp_ep, b.uLt(lm_ep, m_rem));
    const sum = reduceWave32(&b, selectAcc8(&b, tf32, acc, lm_ep));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(y_base, b.uadd(m0, lm_ep), n_dim, row, 2), sum);
    b.ifEnd(is_l0);
    b.loopContinue(lp_ep);
    b.storeVar(lm_v, b.uadd(b.loadVar(lm_v, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

// Shared multi-token bucketed MoE gate_up QK4_256 GEMV + fused SiTU parameterized by tile_m (8 or low-VGPR 4, 0B LDS, 0 barriers).
pub fn emitInk2MoeBucketGemvGuSitu(a: std.mem.Allocator, comptime tile_m: u32) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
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
    const m_count = b.uMin(tu32, b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2)))), b.constU32(tile_m));

    const n_tiles = b.shr32(h_dim, b.constU32(8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(b.shl32(i_dim, b.constU32(1))), row_stride_bytes);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r), row_stride_bytes));
    const u_row_base = b.addrOff(g_row_base, b.mulU64(b.u32ToU64(i_dim), row_stride_bytes));

    const tok_tmp = b.declVar(tu32);
    var x_rows: [tile_m]u32 = undefined;
    inline for (0..tile_m) |lm| {
        b.storeVar(tok_tmp, b.constU32(0));
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const b_idx = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b_idx)));
        b.ifEnd(if_m);
        x_rows[lm] = b.addr2D(x_base, b.loadVar(tok_tmp, tu32), h_dim, b.constU32(0), 2);
    }

    var acc_g: [tile_m]u32 = undefined;
    var acc_u: [tile_m]u32 = undefined;
    inline for (0..tile_m) |lm| {
        acc_g[lm] = b.declVarInit(tf32, b.constF32(0.0));
        acc_u[lm] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const t_v = b.declVarInit(tu32, b.constU32(0));

    const tile_in_4 = b.shr32(lane, b.constU32(3));
    const v4_in_tile = b.and32(lane, b.constU32(7));
    const sub_fast = b.shr32(v4_in_tile, b.constU32(1));
    const hdr_off_fast = b.u32ToU64(b.shl32(sub_fast, b.constU32(2)));
    const pay_off_fast = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4))));
    const lane_k_fast = b.shl32(lane, b.constU32(5));

    const lp_fast = b.loopBegin();
    const tf = b.loadVar(t_v, tu32);
    b.loopCond(lp_fast, b.uLt(tf, n_tiles_4));

    const tile_byte_off = b.mulU64(b.u32ToU64(b.uadd(tf, tile_in_4)), b.constU64(QK4_256_TILE_BYTES));
    const g_tile = b.addrOff(g_row_base, tile_byte_off);
    const u_tile = b.addrOff(u_row_base, tile_byte_off);

    const g_sb = b.unpackF16Pair(b.loadU32(b.addrOff(g_tile, hdr_off_fast)));
    const g_sc = b.compositeExtract(tf32, g_sb, 0);
    const g_bi = b.compositeExtract(tf32, g_sb, 1);
    const g_v4 = b.loadV4U32(b.addrOff(g_tile, pay_off_fast));

    const u_sb = b.unpackF16Pair(b.loadU32(b.addrOff(u_tile, hdr_off_fast)));
    const u_sc = b.compositeExtract(tf32, u_sb, 0);
    const u_bi = b.compositeExtract(tf32, u_sb, 1);
    const u_v4 = b.loadV4U32(b.addrOff(u_tile, pay_off_fast));

    const k0 = b.uadd(b.shl32(tf, b.constU32(8)), lane_k_fast);
    inline for (0..4) |wi| {
        const gw = dequantQ4WordF32(&b, b.compositeExtract(tu32, g_v4, @intCast(wi)), g_sc, g_bi);
        const uw = dequantQ4WordF32(&b, b.compositeExtract(tu32, u_v4, @intCast(wi)), u_sc, u_bi);
        const kw0 = if (wi == 0) k0 else b.uadd(k0, b.constU32(@intCast(wi * 8)));
        emitWave5AccumGu(&b, tile_m, gw, uw, x_rows, kw0, b.uadd(kw0, b.constU32(4)), m_count, acc_g, acc_u);
    }

    b.loopContinue(lp_fast);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_fast);

    const hdr_off_tail = b.u32ToU64(b.shl32(tile_in_4, b.constU32(2)));
    const pay_off_tail = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
    const lane_k_tail = b.shl32(lane, b.constU32(3));

    const lp_tail = b.loopBegin();
    const tt = b.loadVar(t_v, tu32);
    b.loopCond(lp_tail, b.uLt(tt, n_tiles));

    const t_off = b.mulU64(b.u32ToU64(tt), b.constU64(QK4_256_TILE_BYTES));
    const gt_tile = b.addrOff(g_row_base, t_off);
    const ut_tile = b.addrOff(u_row_base, t_off);

    const gt_sb = b.unpackF16Pair(b.loadU32(b.addrOff(gt_tile, hdr_off_tail)));
    const gt_deq = dequantQ4WordF32(&b, b.loadU32(b.addrOff(gt_tile, pay_off_tail)), b.compositeExtract(tf32, gt_sb, 0), b.compositeExtract(tf32, gt_sb, 1));
    const ut_sb = b.unpackF16Pair(b.loadU32(b.addrOff(ut_tile, hdr_off_tail)));
    const ut_deq = dequantQ4WordF32(&b, b.loadU32(b.addrOff(ut_tile, pay_off_tail)), b.compositeExtract(tf32, ut_sb, 0), b.compositeExtract(tf32, ut_sb, 1));

    const k0_t = b.uadd(b.shl32(tt, b.constU32(8)), lane_k_tail);
    emitWave5AccumGu(&b, tile_m, gt_deq, ut_deq, x_rows, k0_t, b.uadd(k0_t, b.constU32(4)), m_count, acc_g, acc_u);

    b.loopContinue(lp_tail);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tail);

    inline for (0..tile_m) |lm| {
        const if_ep = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const g_val = reduceWave32(&b, b.loadVar(acc_g[lm], tf32));
        const u_val = reduceWave32(&b, b.loadVar(acc_u[lm], tf32));
        const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const dst_row = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        b.storeF32(b.addr2D(out_base, dst_row, i_dim, r, 2), emitSitu(&b, g_val, u_val));
        b.ifEnd(is_l0);
        b.ifEnd(if_ep);
    }

    return try b.finish();
}

// 5b. Multi-token bucketed MoE gate_up QK4_256 GEMV + fused SiTU (TILE_M=8, 0B LDS, 0 barriers, all 8 rows independently guarded by lm < m_count). Slots: 0=x_f32, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=moe_act_bucket_f32, 6=pack(H, I). Grid=(ceil(I/4), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvGuSitu(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvGuSitu(a, MOE_BUCKET_GEMV_TILE_M);
}

// 5b-m4. Low-VGPR TILE_M=4 bucketed MoE gate_up QK4_256 GEMV + fused SiTU (0B LDS, 0 barriers, targeting <=64 VGPRs / 16 waves/SIMD for M=2..8 DSpark verify). Slots: 0=x_f32, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=moe_act_bucket_f32, 6=pack(H, I). Grid=(ceil(I/4), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvGuSituM4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvGuSitu(a, MOE_BUCKET_GEMV_TILE_M4);
}

// Shared 2-row-per-wave bucketed MoE down QK4_128 GEMV parameterized by tile_m (8 or 4), optional atomic weighted scatter, and optional packed FP16 output.
pub fn emitInk2MoeBucketGemvDown(
    a: std.mem.Allocator,
    comptime tile_m: u32,
    comptime atomic_scatter: bool,
    comptime out_f16: bool,
) ![]u32 {
    comptime {
        if (atomic_scatter and out_f16) @compileError("atomic scatter requires fp32 output");
    }
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = if (out_f16) b.typeF16() else 0;
    const tf32 = b.typeF32();
    const tv2f32 = if (out_f16) b.typeV2F32() else 0;
    const tv4u32 = b.typeV4U32();

    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(if (atomic_scatter) 6 else 4);
    const dim_slot: u32 = if (atomic_scatter) 7 else 5;
    const i_dim = b.loadSlotU32Lo(dim_slot);
    const h_dim = b.loadSlotU32Hi(dim_slot);

    const lane = b.localIdX();
    const r0 = b.shl32(b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY()), b.constU32(1));
    const r1 = b.uadd(r0, b.constU32(1));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(r0, h_dim)));
    b.ret();
    b.ifEnd(oob);

    const has_r1 = b.uLt(r1, h_dim);
    const h_even = if (out_f16) b.iEqual(b.and32(h_dim, b.constU32(1)), b.constU32(0)) else 0;

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.uMin(tu32, b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2)))), b.constU32(tile_m));

    const n_tiles = b.shr32(i_dim, b.constU32(7));
    const n_tiles_8 = b.and32(n_tiles, b.constU32(0xFFFFFFF8));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const n_tiles_2 = b.and32(n_tiles, b.constU32(0xFFFFFFFE));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(h_dim), row_stride_bytes);
    const exp_base = b.addrOff(w_down_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));
    const w_row0_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r0), row_stride_bytes));

    const act_row0 = b.addr2D(act_base, m_start, i_dim, b.constU32(0), 2);

    var acc0: [tile_m]u32 = undefined;
    var acc1: [tile_m]u32 = undefined;
    inline for (0..tile_m) |lm| {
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
    const sb8_0 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile8_addr0, hdr8_off)));
    const sc8_0 = b.compositeExtract(tf32, sb8_0, 0);
    const bi8_0 = b.compositeExtract(tf32, sb8_0, 1);
    const w8_v4_0 = b.loadV4U32A(b.addrOffU32(tile8_addr0, pay8_off), 8);

    var if_r1_8 = b.ifBegin(has_r1);
    const tile8_addr1 = b.addrOff(tile8_addr0, row_stride_bytes);
    b.storeVar(hdr1_v, b.loadU32(b.addrOffU32(tile8_addr1, hdr8_off)));
    b.storeVar(w1_v4_v, b.loadV4U32A(b.addrOffU32(tile8_addr1, pay8_off), 8));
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
        emitWave5AccumDownStride(&b, tile_m, w8_deq0, w8_deq1, act_row0, i_dim, kw0, m_count, acc0, acc1);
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
    const sb4 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile4_addr, hdr4_off)));
    const sc4 = b.compositeExtract(tf32, sb4, 0);
    const bi4 = b.compositeExtract(tf32, sb4, 1);
    const w4_v4 = b.loadV4U32A(b.addrOffU32(tile4_addr, pay4_off), 8);
    const k0_4 = b.uadd(b.shl32(n_tiles_8, b.constU32(7)), b.shl32(lane_in16, b.constU32(5)));
    inline for (0..4) |wi| {
        const w4_deq = dequantQ4WordF32(&b, b.compositeExtract(tu32, w4_v4, @intCast(wi)), sc4, bi4);
        const kw0 = if (wi == 0) k0_4 else b.uadd(k0_4, b.constU32(@intCast(wi * 8)));
        emitWave5AccumDownHalfStride(&b, tile_m, w4_deq, act_row0, i_dim, kw0, m_count, is_hi, acc0, acc1);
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
    const sb2 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile2_addr, hdr2_off)));
    const sc2 = b.compositeExtract(tf32, sb2, 0);
    const bi2 = b.compositeExtract(tf32, sb2, 1);
    const w2_v2 = b.loadV2U32(b.addrOffU32(tile2_addr, pay2_off));
    const k0_2 = b.uadd(b.shl32(n_tiles_4, b.constU32(7)), b.shl32(lane_in16, b.constU32(4)));
    inline for (0..2) |wi| {
        const w2_deq = dequantQ4WordF32(&b, b.compositeExtract(tu32, w2_v2, @intCast(wi)), sc2, bi2);
        const kw0 = if (wi == 0) k0_2 else b.uadd(k0_2, b.constU32(8));
        emitWave5AccumDownHalfStride(&b, tile_m, w2_deq, act_row0, i_dim, kw0, m_count, is_hi, acc0, acc1);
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
    const sb1 = b.unpackF16Pair(b.loadU32(b.addrOffU32(tile1_addr, hdr1_off)));
    const w1_deq = dequantQ4WordF32(&b, b.loadU32(b.addrOffU32(tile1_addr, pay1_off)), b.compositeExtract(tf32, sb1, 0), b.compositeExtract(tf32, sb1, 1));
    const k0_1 = b.uadd(b.shl32(n_tiles_2, b.constU32(7)), b.shl32(lane_in16, b.constU32(3)));
    emitWave5AccumDownHalfStride(&b, tile_m, w1_deq, act_row0, i_dim, k0_1, m_count, is_hi, acc0, acc1);
    b.ifEnd(if_t1_act);
    b.ifEnd(if_t1);

    const bucket_tok_base = if (atomic_scatter) b.loadSlot(4) else 0;
    const bucket_wt_base = if (atomic_scatter) b.loadSlot(5) else 0;
    inline for (0..tile_m) |lm| {
        const if_ep = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const sum0 = reduceWave32(&b, b.loadVar(acc0[lm], tf32));
        const sum1 = reduceWave32(&b, b.loadVar(acc1[lm], tf32));
        const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const pair_idx = if (lm == 0) m_start else b.uadd(m_start, b.constU32(@intCast(lm)));
        if (atomic_scatter) {
            const tok = b.loadU32(b.addrU32(bucket_tok_base, pair_idx));
            const wt = b.loadF32(b.addrF32(bucket_wt_base, pair_idx));
            const dst_addr0 = b.addr2D(out_base, tok, h_dim, r0, 2);
            b.atomicFAddF32(dst_addr0, b.fmul(sum0, wt));
            const if_r1_st = b.ifBegin(has_r1);
            b.atomicFAddF32(b.addrOff(dst_addr0, b.constU64(4)), b.fmul(sum1, wt));
            b.ifEnd(if_r1_st);
        } else if (out_f16) {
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
        } else {
            const dst_addr0 = b.addr2D(out_base, pair_idx, h_dim, r0, 2);
            b.storeF32(dst_addr0, sum0);
            const if_r1_st = b.ifBegin(has_r1);
            b.storeF32(b.addrOff(dst_addr0, b.constU64(4)), sum1);
            b.ifEnd(if_r1_st);
        }
        b.ifEnd(is_l0);
        b.ifEnd(if_ep);
    }

    return try b.finish();
}

// 5c. Multi-token 2-row-per-wave bucketed MoE down QK4_128 GEMV (TILE_M=8, 0B LDS, 0 barriers, 2x activation reuse in 8/2-tile loops, full 32-lane 9th-tile tail across r0+r1). Slots: 0=moe_act_bucket_f32, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(I, H). Grid=(ceil(H/8), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvDown(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvDown(a, MOE_BUCKET_GEMV_TILE_M, false, false);
}

// 5c-atomic. Multi-token 2-row-per-wave bucketed MoE down QK4_128 GEMV with fused weighted atomicFAddF32 scatter (TILE_M=8, 0B LDS, 0 barriers). Slots: 0=moe_act_bucket_f32, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=bucket_tok_u32, 5=bucket_wt_f32, 6=out_f32, 7=pack(I, H). Grid=(ceil(H/8), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvDownAtomic(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvDown(a, MOE_BUCKET_GEMV_TILE_M, true, false);
}

// 5c-f16-m4. Low-VGPR (<=64 VGPRs, stride-indexed act_row0, split-half 128-bit t4 + 64-bit t2 + 32-bit t1) TILE_M=4 2-row-per-wave bucketed MoE down QK4_128 GEMV writing packed FP16 down_bucket_f16 (0B LDS, 0 barriers, compatible with buildInk2MoeUnbucketCombineF16). Slots: 0=moe_act_bucket_f32, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(I, H). Grid=(ceil(H/8), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeBucketGemvDownF16M4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeBucketGemvDown(a, MOE_BUCKET_GEMV_TILE_M4, false, true);
}

pub const ModuleStats = struct {
    lds_bytes: u64 = 0,
    local_x: u32 = 0,
    local_y: u32 = 0,
    local_z: u32 = 0,
    dont_unroll_loops: u32 = 0,
    coop_load_count: u32 = 0,
    coop_store_count: u32 = 0,
    coop_mul_count: u32 = 0,
    v2f16_fma_count: u32 = 0,
    barrier_count: u32 = 0,
    subgroup_barrier_count: u32 = 0,
    v4u32_align16_loads: u32 = 0,
    v4u32_align8_loads: u32 = 0,
    v2u32_align8_loads: u32 = 0,
    atomic_fadd_count: u32 = 0,
    max_push_slot: u32 = 0,
    ret_count: u32 = 0,
    wg_v4u32_arr_count: u32 = 0,
    wg_f16_arr_count: u32 = 0,
    wg_v4u32_store_count: u32 = 0,
    wg_f16_store_count: u32 = 0,
    pack_half_2x16_count: u32 = 0,
    u_to_f_count: u32 = 0,
    has_const_6400: bool = false,
    has_const_e400: bool = false,
    has_const_loop_f16_bit: bool = false,
    psb_u32_store_count: u32 = 0,
    epilogue_wg_barriers: u32 = 0,
    wg_v4u32_load_count: u32 = 0,
    coop_store_v4_stride4: u32 = 0,
    psb_v4f32_align16_loads: u32 = 0,
    psb_v4f32_align16_stores: u32 = 0,
    psb_v2u32_align8_stores: u32 = 0,
    psb_f16_align2_stores: u32 = 0,
};

pub const TypeKind = enum {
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
    coop_mat_ty,
};
