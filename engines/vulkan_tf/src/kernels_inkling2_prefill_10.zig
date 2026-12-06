//! Part 10 of 34 of kernels_inkling2_prefill.zig: buildInk2MoeWmma128x256DownQk4F16K32V4 to buildInk2GemmWmma64x64F16
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K32 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32;
const LDS_STRIDE_K32_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32_V4;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const WMMA_TILE_N256 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N256;
const emitDequantQk4V2ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLdsV4;
const emitEpilogueTiled = @import("kernels_inkling2_prefill_02.zig").emitEpilogueTiled;
const emitPrefetch8F16V4 = @import("kernels_inkling2_prefill_08.zig").emitPrefetch8F16V4;
const emitPrefetchQk4Tile = @import("kernels_inkling2_prefill_08.zig").emitPrefetchQk4Tile;
const emitStoreRegV4ToLdsF16 = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4ToLdsF16;
const emitTailLoad8F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad8F16FromAddr;
const emitWmmaKTile32QuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTile32QuadLoop;
const emitWmmaKTile32V4_2x4 = @import("kernels_inkling2_prefill_08.zig").emitWmmaKTile32V4_2x4;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// 3m. Wave 25 8-wave 2-CTA/CU 128x256 WMMA MoE down QK4_128 writing FP16 down_bucket_f16 (K_TILE=32, 30.0 KiB v4u32 LDS, software-pipelined prefetch, 0 epilogue WG barriers). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/256), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x256DownQk4F16K32V4(a: std.mem.Allocator) ![]u32 {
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
    const w_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(8));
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
    var acc_vars: [16]u32 = undefined;
    inline for (0..16) |ai| acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    const ma1_v = b.declVar(mat_a_ty);
    const tmp_f16 = b.declVar(tf16);
    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const pf_a0_v = b.declVar(tv4u32);
    const pf_a1_v = b.declVar(tv4u32);
    const b0_hdr_v = b.declVar(tu32);
    const b0_pay_v = b.declVar(tv2u32);
    const b1_hdr_v = b.declVar(tu32);
    const b1_pay_v = b.declVar(tv2u32);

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

    const b_ln0 = b.shr32(tid, b.constU32(1));
    const b_ln1 = b.uadd(b_ln0, b.constU32(128));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn0 = b.uadd(wg_n0, b_ln0);
    const b_gn1 = b.uadd(wg_n0, b_ln1);
    const b_gn0_ok = b.uLt(b_gn0, n_dim);
    const b_gn1_ok = b.uLt(b_gn1, n_dim);
    const b0_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn0), row_stride_bytes));
    const b1_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn1), row_stride_bytes));
    const b0_lds = b.uadd(b.umul(b_ln0, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b1_lds = b.uadd(b0_lds, b.constU32(128 * sb_stride));
    const b_pay_part = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // 4x2 wave grid over 128x256: wy=ly>>1 owns 32 M-rows (2 frags), wx=ly&1 owns 128 N-cols (8 frags) = 16 accs.
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(7));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const b_wave_v4 = b.umul(wn_off, b.constU32(sb_stride));
    const has_m0 = b.uLt(wm_off, m_count);
    const has_m1 = b.uLt(b.uadd(wm_off, b.constU32(16)), m_count);

    const full_k0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    emitPrefetch8F16V4(&b, a0_base, b.constU32(0), a_col, k_dim, a0_ok, full_k0, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, b.constU32(0), a_col, k_dim, a1_ok, full_k0, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b0_row_base, b_pay_part, b_col, b_gn0_ok, b.constU32(0), k_dim, false, b0_hdr_v, b0_pay_v);
    emitPrefetchQk4Tile(&b, b1_row_base, b_pay_part, b_col, b_gn1_ok, b.constU32(0), k_dim, false, b1_hdr_v, b1_pay_v);

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    b.storeWorkgroup(shared_a, a0_lds, b.loadVar(pf_a0_v, tv4u32));
    b.storeWorkgroup(shared_a, a1_lds, b.loadVar(pf_a1_v, tv4u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b0_lds, b.loadVar(b0_hdr_v, tu32), b.loadVar(b0_pay_v, tv2u32));
    emitDequantQk4V2ToLdsV4(&b, shared_b, b1_lds, b.loadVar(b1_hdr_v, tu32), b.loadVar(b1_pay_v, tv2u32));
    b.workgroupBarrier();

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const if_pf = b.ifBegin(b.uLt(kt_next, k_dim));
    const full_kn = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));
    emitPrefetch8F16V4(&b, a0_base, kt_next, a_col, k_dim, a0_ok, full_kn, pf_a0_v, tmp_f16);
    emitPrefetch8F16V4(&b, a1_base, kt_next, a_col, k_dim, a1_ok, full_kn, pf_a1_v, tmp_f16);
    emitPrefetchQk4Tile(&b, b0_row_base, b_pay_part, b_col, b_gn0_ok, kt_next, k_dim, false, b0_hdr_v, b0_pay_v);
    emitPrefetchQk4Tile(&b, b1_row_base, b_pay_part, b_col, b_gn1_ok, kt_next, k_dim, false, b1_hdr_v, b1_pay_v);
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
        inline for (0..8) |bn| {
            const b_off: u32 = @intCast(bn * 16 * sb_stride + k_v4);
            const b_idx = if (b_off == 0) b_wave_v4 else b.uadd(b_wave_v4, b.constU32(b_off));
            const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            b.storeVar(acc_vars[bn], b.coopMatMulAdd(mat_c_ty, ma0, mb, b.loadVar(acc_vars[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_m1 = b.ifBegin(has_m1);
            b.storeVar(acc_vars[8 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mb, b.loadVar(acc_vars[8 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_m1);
        }
    }
    b.ifEnd(if_m0);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier FP16 epilogue aliasing dead shared_b[ly * 64 .. +63] across 16 tiles.
    const if_ep = b.ifBegin(has_m0);
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_b, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);

    inline for (0..16) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const dm: u32 = if (ti < 8) 0 else 16;
        const dn: u32 = @intCast((ti % 8) * 16);
        const base_lm = if (dm == 0) wm_off else b.uadd(wm_off, b.constU32(dm));
        const gn = if (dn == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(dn));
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
        if (ti + 1 < 16) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}

// 3n. Wave 25 8-wave 2-CTA/CU 128x128 dense QK4_256 WMMA GEMM -> F32 (K_TILE=32, 20.0 KiB v4u32 LDS, ~120 VGPRs, software-pipelined prefetch, 0 epilogue WG barriers). Slots: 0=A_f16 [M, K], 1=B_qk4_256 [N, K], 2=C_f32 [M, N], 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/128), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x128Qk4_256K32V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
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
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(7));

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_m0, m_dim), b.uGe(wg_n0, n_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const m_count = b.uMin(tu32, b.constU32(WMMA_TILE_M128), b.usub(m_dim, wg_m0));
    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));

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
    const a0_base = b.addr2D(a_base, b.uadd(wg_m0, a_r0), k_dim, a_col, 1);
    const a1_base = b.addr2D(a_base, b.uadd(wg_m0, a_r1), k_dim, a_col, 1);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_lds = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b_pay_part = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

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
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, b.constU32(0), k_dim, true, b_hdr_v, b_pay_v);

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
    emitPrefetchQk4Tile(&b, b_row_base, b_pay_part, b_col, b_gn_ok, kt_next, k_dim, true, b_hdr_v, b_pay_v);
    b.ifEnd(if_pf);

    emitWmmaKTile32V4_2x4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row_v4, a1_row_v4, b0_row_v4, wm_off, m_count, sa_stride, sb_stride, acc_vars, ma1_v);
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Zero-WG-barrier FP32 epilogue aliasing dead shared_b[ly * 64 .. +63] across 8 tiles.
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
        const can_v4 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(c_base, b.uadd(wg_m0, lm), n_dim, gn, 2);
            var if_v4 = b.ifBegin(can_v4);
            b.storeV4F32(dst_addr, v4f);
            b.elseBegin(&if_v4);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 4)));
                b.storeF32(off_c, b.compositeExtract(tf32, v4f, @intCast(ci)));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v4);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 8) b.subgroupBarrier();
    }
    b.ifEnd(if_ep);

    return try b.finish();
}

// 4. 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K (K_TILE=32, 14.0 KiB LDS, C = A @ B^T). Slots: 0=A_f16, 1=B_f16, 2=C_f32 (or [split_k, M, N] partials), 3=pack(M, N), 4=pack(K, split_k). Grid=(ceil(N/64), ceil(M/64), split_k), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64F16Nt(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N * sb_stride);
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
    const raw_sk = b.loadSlotU32Hi(4);
    const split_k = b.select(tu32, b.uGt(raw_sk, b.constU32(1)), raw_sk, b.constU32(1));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const ks_id = b.workgroupIdZ();
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)), b.uGe(ks_id, split_k)));
    b.ret();
    b.ifEnd(oob);

    const total_kt = b.shr32(b.uadd(k_dim, b.constU32(WMMA_K_TILE - 1)), b.constU32(5));
    const kt_per = b.udiv32(b.uadd(total_kt, b.usub(split_k, b.constU32(1))), split_k);
    const k_chunk = b.shl32(kt_per, b.constU32(5));
    const k_start = b.uMin(tu32, b.umul(ks_id, k_chunk), k_dim);
    const k_end = b.uMin(tu32, b.uadd(k_start, k_chunk), k_dim);
    const slice_elems = b.mulU64(b.u32ToU64(m_dim), b.u32ToU64(n_dim));
    const c_slice_base = b.addrOff(c_base, b.shlU64(b.mulU64(b.u32ToU64(ks_id), slice_elems), 2));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_v4_a = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const init_v4_b = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const next_v4_a = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const next_v4_b = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, k_start);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const r0 = b.shr32(tid, b.constU32(2));
    const col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const lds_base0 = b.uadd(b.umul(r0, b.constU32(sa_stride)), col);
    const step32_bytes = b.shlU64(b.u32ToU64(k_dim), 6);

    const a_gm0 = b.uadd(wg_m0, r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(32)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, col, 1);

    const b_gn0 = b.uadd(wg_n0, r0);
    const b_gn0_ok = b.uLt(b_gn0, n_dim);
    const b_gn1_ok = b.uLt(b.uadd(b_gn0, b.constU32(32)), n_dim);
    const b_row_base0 = b.addr2D(b_base, b_gn0, k_dim, col, 1);

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Guard prologue + K-loop by k_start < k_end so empty Split-K slices still zero-store in epilogue.
    const if_work = b.ifBegin(b.uLt(k_start, k_end));
    const a_ok_arr = [2]u32{ a_gm0_ok, a_gm1_ok };
    const b_ok_arr = [2]u32{ b_gn0_ok, b_gn1_ok };
    const k_start_bytes = b.shlU64(b.u32ToU64(k_start), 1);
    const a_addr_init0 = b.addrOff(a_row_base0, k_start_bytes);
    const b_addr_init0 = b.addrOff(b_row_base0, k_start_bytes);
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.uadd(k_start, b.constU32(WMMA_K_TILE)), k_end));
    var if_fk0 = b.ifBegin(full_k_0);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr_init0 else b.addU64(a_addr_init0, step32_bytes);
        var a0_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(init_v4_a[r], b.loadV4U32(cur_a));
        b.elseBegin(&a0_if);
        b.storeVar(init_v4_a[r], b.constNull(tv4u32));
        b.ifEnd(a0_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr_init0 else b.addU64(b_addr_init0, step32_bytes);
        var b0_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(init_v4_b[r], b.loadV4U32(cur_b));
        b.elseBegin(&b0_if);
        b.storeVar(init_v4_b[r], b.constNull(tv4u32));
        b.ifEnd(b0_if);
    }
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base0, b.loadVar(init_v4_a[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), b.loadVar(init_v4_a[1], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, lds_base0, b.loadVar(init_v4_b[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), b.loadVar(init_v4_b[1], tv4u32));
    b.elseBegin(&if_fk0);
    const gk_init = b.uadd(k_start, col);
    emitTailLoad8F16FromAddr(&b, a_addr_init0, a_gm0_ok, gk_init, k_end, shared_a, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_addr_init0, step32_bytes), a_gm1_ok, gk_init, k_end, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b_addr_init0, b_gn0_ok, gk_init, k_end, shared_b, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(b_addr_init0, step32_bytes), b_gn1_ok, gk_init, k_end, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), tail_i, tmp_f16);
    b.ifEnd(if_fk0);
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_end));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_end);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_end));

    const if_pf = b.ifBegin(b.logicalAnd(has_next, full_k_next));
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_pf = b.addrOff(a_row_base0, kt_next_bytes);
    const b_addr0_pf = b.addrOff(b_row_base0, kt_next_bytes);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, step32_bytes);
        var a_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(next_v4_a[r], b.loadV4U32(cur_a));
        b.elseBegin(&a_if);
        b.storeVar(next_v4_a[r], b.constNull(tv4u32));
        b.ifEnd(a_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr0_pf else b.addU64(b_addr0_pf, step32_bytes);
        var b_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(next_v4_b[r], b.loadV4U32(cur_b));
        b.elseBegin(&b_if);
        b.storeVar(next_v4_b[r], b.constNull(tv4u32));
        b.ifEnd(b_if);
    }
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var if_fk = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base0, b.loadVar(next_v4_a[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), b.loadVar(next_v4_a[1], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, lds_base0, b.loadVar(next_v4_b[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), b.loadVar(next_v4_b[1], tv4u32));
    b.elseBegin(&if_fk);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_tl = b.addrOff(a_row_base0, kt_tl_bytes);
    const b_addr0_tl = b.addrOff(b_row_base0, kt_tl_bytes);
    const gk0 = b.uadd(kt_next, col);
    emitTailLoad8F16FromAddr(&b, a_addr0_tl, a_gm0_ok, gk0, k_end, shared_a, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_addr0_tl, step32_bytes), a_gm1_ok, gk0, k_end, shared_a, b.uadd(lds_base0, b.constU32(32 * sa_stride)), tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b_addr0_tl, b_gn0_ok, gk0, k_end, shared_b, lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(b_addr0_tl, step32_bytes), b_gn1_ok, gk0, k_end, shared_b, b.uadd(lds_base0, b.constU32(32 * sb_stride)), tail_i, tmp_f16);
    b.ifEnd(if_fk);
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);
    b.ifEnd(if_work);

    emitEpilogueTiled(&b, shared_c, mat_c_ty, c_slice_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, 4, 4, acc_vars, tail_i, false);
    return try b.finish();
}
