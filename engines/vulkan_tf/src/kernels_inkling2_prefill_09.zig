//! Part 9 of 34 of kernels_inkling2_prefill.zig: buildInk2MoeWmma128x128DownQk4F16K32V4 to buildInk2MoeWmma128x128GuS
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K32_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32_V4;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const WMMA_TILE_N256 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N256;
const emitDequantQk4V2ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLdsV4;
const emitPrefetch8F16V4 = @import("kernels_inkling2_prefill_08.zig").emitPrefetch8F16V4;
const emitPrefetchQk4Tile = @import("kernels_inkling2_prefill_08.zig").emitPrefetchQk4Tile;
const emitSitu = @import("kernels_inkling2_prefill_01.zig").emitSitu;
const emitWmmaKTile32V4_2x4 = @import("kernels_inkling2_prefill_08.zig").emitWmmaKTile32V4_2x4;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// 3k. Wave 25 8-wave 2-CTA/CU 128x128 WMMA MoE down QK4_128 writing FP16 down_bucket_f16 (K_TILE=32, 20.0 KiB v4u32 LDS, <=96 VGPRs, m_count fragment skip, 0 epilogue WG barriers). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x128DownQk4F16K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32_V4;
    const sb_stride: u32 = LDS_STRIDE_K32_V4;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tv4u32, WMMA_TILE_N128 * sb_stride);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_128_TILE_ELEMS - 1)), b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [8]u32 = undefined;
    inline for (0..8) |ai| acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const b_pay_v = b.declVar(tv2u32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_r1 = b.uadd(a_r0, b.constU32(64));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(3));
    const a0_lds = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_q);
    const a1_lds = b.uadd(a0_lds, b.constU32(64 * sa_stride));
    const a0_ok = b.uLt(a_r0, m_count);
    const a1_ok = b.uLt(a_r1, m_count);
    const a0_base = b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.uadd(m_start, a_r1), k_dim, a_col, 1);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_lds = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b_pay_part = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // 4x2 wave spatial grid over 128x128: wy=ly>>1 owns 32 M-rows, wx=ly&1 owns 64 N-cols (8 accumulators).
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(6));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const b0_row_v4 = b.umul(wn_off, b.constU32(sb_stride));

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, false, b_hdr_v, b_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b_lds, b.loadVar(b_hdr_v, tu32), b.loadVar(b_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, false, b_hdr_v, b_pay_v);
    b.ifEnd(if_pf);

    emitWmmaKTile32V4_2x4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row_v4, a1_row_v4, b0_row_v4, wm_off, m_count, sa_stride, sb_stride, acc_vars, ma1_v);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier FP16 epilogue aliasing dead shared_b[ly * 64 .. +63] (stride=4) across 8 tiles.
    const if_ep = b.ifBegin(b.uLt(wm_off, m_count));
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_b, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);
    const tile_dm = [8]u32{ 0, 0, 0, 0, 16, 16, 16, 16 };
    const tile_dn = [8]u32{ 0, 16, 32, 48, 0, 16, 32, 48 };

    inline for (0..8) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v2 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), n_dim, gn, 1);
            var if_v2 = b.ifBegin(can_v2);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 0), b.compositeExtract(tf32, v4f, 1) }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 2), b.compositeExtract(tf32, v4f, 3) }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, b.compositeExtract(tf32, v4f, @intCast(ci))));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 8) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}

// 3l. Wave 25 8-wave 2-CTA/CU 128x128 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (256 raw rows, K_TILE=32, 30.0 KiB v4u32 LDS, software-pipelined prefetch, 0 epilogue WG barriers via register SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x128GuSituF16K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32_V4;
    const sb_stride: u32 = LDS_STRIDE_K32_V4;
    const shared_a = b.declareWorkgroupArray(tv4u32, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tv4u32, WMMA_TILE_N256 * sb_stride);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const i_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, i_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const i_stride_bytes = b.mulU64(b.u32ToU64(i_dim), row_stride_bytes);
    const exp_stride_bytes = b.shlU64(i_stride_bytes, 1);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var g_acc: [8]u32 = undefined;
    var u_acc: [8]u32 = undefined;
    inline for (0..8) |ai| {
        g_acc[ai] = b.declVarInit(mat_c_ty, zero_mat);
        u_acc[ai] = b.declVarInit(mat_c_ty, zero_mat);
    }
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const bg_hdr_v = b.declVar(tu32);
    const bg_pay_v = b.declVar(tv2u32);
    const bu_hdr_v = b.declVar(tu32);
    const bu_pay_v = b.declVar(tv2u32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_r1 = b.uadd(a_r0, b.constU32(64));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(3));
    const a0_lds = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_q);
    const a1_lds = b.uadd(a0_lds, b.constU32(64 * sa_stride));
    const a0_ok = b.uLt(a_r0, m_count);
    const a1_ok = b.uLt(a_r1, m_count);

    const tok0_v = b.declVarInit(tu32, b.constU32(0));
    const if_t0 = b.ifBegin(a0_ok);
    b.storeVar(tok0_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_r0))));
    b.ifEnd(if_t0);
    const tok1_v = b.declVarInit(tu32, b.constU32(0));
    const if_t1 = b.ifBegin(a1_ok);
    b.storeVar(tok1_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_r1))));
    b.ifEnd(if_t1);
    const a0_base = b.addr2D(a_base, b.loadVar(tok0_v, tu32), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.loadVar(tok1_v, tu32), k_dim, a_col, 1);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const bg_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const bu_row_base = b.addrOff(bg_row_base, i_stride_bytes);
    const bg_lds = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const bu_lds = b.uadd(bg_lds, b.constU32(128 * sb_stride));
    const b_pay_part = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // 4x2 wave grid: wy=ly>>1 owns 32 M-rows, wx=ly&1 owns 64 I-cols (both Gate and Up in registers).
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(6));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const bg0_row_v4 = b.umul(wn_off, b.constU32(sb_stride));
    const bu0_row_v4 = b.uadd(bg0_row_v4, b.constU32(128 * sb_stride));
    const has_m0 = b.uLt(wm_off, m_count);
    const has_m1 = b.uLt(b.uadd(wm_off, b.constU32(16)), m_count);

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, bg_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, true, bg_hdr_v, bg_pay_v);
    emitPrefetchQk4Tile(&b, bu_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, true, bu_hdr_v, bu_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, bg_lds, b.loadVar(bg_hdr_v, tu32), b.loadVar(bg_pay_v, tv2u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, bu_lds, b.loadVar(bu_hdr_v, tu32), b.loadVar(bu_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, bg_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, true, bg_hdr_v, bg_pay_v);
    emitPrefetchQk4Tile(&b, bu_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, true, bu_hdr_v, bu_pay_v);
    b.ifEnd(if_pf);

    const if_m0 = b.ifBegin(has_m0);
    inline for (0..2) |ki| {
        const k_v4: u32 = @intCast(ki * 2);
        const a0_idx = if (k_v4 == 0) a0_row_v4 else b.uadd(a0_row_v4, b.constU32(k_v4));
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const if_ld1 = b.ifBegin(has_m1);
        const a1_idx = if (k_v4 == 0) a1_row_v4 else b.uadd(a1_row_v4, b.constU32(k_v4));
        b.storeVar(ma1_v, b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride), spv.CoopMatLayout.row_major));
        b.ifEnd(if_ld1);
        inline for (0..4) |bn| {
            const b_off: u32 = @intCast(bn * 16 * sb_stride + k_v4);
            const mbg = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (b_off == 0) bg0_row_v4 else b.uadd(bg0_row_v4, b.constU32(b_off))), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(g_acc[bn], b.coopMatMulAdd(mat_c_ty, ma0, mbg, b.loadVar(g_acc[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_mg1 = b.ifBegin(has_m1);
            b.storeVar(g_acc[4 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mbg, b.loadVar(g_acc[4 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_mg1);

            const mbu = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (b_off == 0) bu0_row_v4 else b.uadd(bu0_row_v4, b.constU32(b_off))), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(u_acc[bn], b.coopMatMulAdd(mat_c_ty, ma0, mbu, b.loadVar(u_acc[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_mu1 = b.ifBegin(has_m1);
            b.storeVar(u_acc[4 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mbu, b.loadVar(u_acc[4 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_mu1);
        }
    }
    b.ifEnd(if_m0);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier epilogue: compute SiTU in registers, transpose via wave-private shared_b[ly*64], coalesced v2u32 FP16 stores.
    const if_ep = b.ifBegin(has_m0);
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_b, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const i_aligned4 = b.iEqual(b.and32(i_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);
    const tile_dm = [8]u32{ 0, 0, 0, 0, 16, 16, 16, 16 };
    const tile_dn = [8]u32{ 0, 16, 32, 48, 0, 16, 32, 48 };

    inline for (0..8) |ti| {
        inline for (0..8) |r| {
            const ri = b.constU32(@intCast(r));
            const gv = b.coopMatElemLoad(tf32, g_acc[ti], ri);
            const uv = b.coopMatElemLoad(tf32, u_acc[ti], ri);
            b.coopMatElemStore(tf32, g_acc[ti], ri, emitSitu(&b, gv, uv));
        }
        b.coopMatStore(c_lds_ptr, b.loadVar(g_acc[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, i_dim);
        const can_v2 = b.logicalAnd(i_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), i_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1);
            var if_v2 = b.ifBegin(can_v2);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 0), b.compositeExtract(tf32, v4f, 1) }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4f, 2), b.compositeExtract(tf32, v4f, 3) }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, i_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, b.compositeExtract(tf32, v4f, @intCast(ci))));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 8) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}
