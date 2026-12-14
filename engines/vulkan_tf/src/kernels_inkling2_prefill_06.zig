//! Part 6 of 34 of kernels_inkling2_prefill.zig: emitInk2MoeWmma64x128DownQk4F16K64 to buildInk2MoeWmma64x64GuSituF16
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K32 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32;
const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const emitDequantQk4U32ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4U32ToLds;
const emitDequantQk4V2ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLds;
const emitDequantQk4V4ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V4ToLdsV4;
const emitEpilogue8WaveAliasedV4F16 = @import("kernels_inkling2_prefill_02.zig").emitEpilogue8WaveAliasedV4F16;
const emitEpilogue8WaveF16 = @import("kernels_inkling2_prefill_02.zig").emitEpilogue8WaveF16;
const emitSitu = @import("kernels_inkling2_prefill_01.zig").emitSitu;
const emitStoreRegV4PairToLds = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4PairToLds;
const emitStoreRegV4ToLdsF16 = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4ToLdsF16;
const emitTailLoad16F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16FromAddr;
const emitTailLoad16F16ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16ToLdsV4;
const emitTailLoad8F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad8F16FromAddr;
const emitWmmaKTile32QuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTile32QuadLoop;
const emitWmmaKTileQuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoop;
const emitWmmaKTileQuadLoopV4 = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoopV4;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// Shared 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM writing FP16 down_bucket_f16 (K_TILE=64, 31.0 KiB f16 LDS or 27.0 KiB aliased v4u32 LDS).
pub fn emitInk2MoeWmma64x128DownQk4F16K64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = if (!use_v4_lds) b.typeV2U32() else 0;
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_N128 * sb_stride);
    const shared_c = if (!use_v4_lds) b.declareWorkgroupArray(tf32, 4 * 16 * 16) else 0;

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
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_b_pay_v4 = if (use_v4_lds) b.declVar(tv4u32) else 0;
    const reg_b_pay = if (!use_v4_lds) [2]u32{ b.declVar(tv2u32), b.declVar(tv2u32) } else [2]u32{ 0, 0 };
    const reg_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A load (64x64 FP16): 256 threads load 2 v4u32/thread (16 FP16s) from contiguous act_bucket_f16.
    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col = b.shl32(a_q, b.constU32(4));
    const a_lds_col = if (use_v4_lds) b.shl32(a_q, b.constU32(1)) else a_col;
    const a_m_ok = b.uLt(a_r0, m_count);
    const a_row_base = b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_lds_col);

    // Cooperative B load (128x64 QK4_128): 256 threads load 1 u32 hdr + 1 align-8 v4u32 (v4 LDS) or 2 align-8 v2u32 payloads (32 nibbles/thread).
    const b_ln = b.shr32(tid, b.constU32(1));
    const b_part = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_part, b.constU32(5));
    const b_lds_col = if (use_v4_lds) b.shl32(b_part, b.constU32(2)) else b_col;
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_part, b.constU32(4)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_lds_col);

    // 2x4 wave spatial grid over 64x128: waves 0..3 own M=0..31, waves 4..7 own M=32..63, each wave 32x32.
    const wy = b.shr32(ly, b.constU32(2));
    const wx = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K64 loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE64), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(reg_a_v4[0], b.loadV4U32(a_row_base));
    b.storeVar(reg_a_v4[1], b.loadV4U32(b.addrOff(a_row_base, b.constU64(16))));
    b.elseBegin(&a0_ld_if);
    b.storeVar(reg_a_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_a_v4[1], b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(b_col, k_dim));
    const b0_pay_addr = b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b_row_base));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.loadV4U32A(b0_pay_addr, 8));
    } else {
        b.storeVar(reg_b_pay[0], b.loadV2U32(b0_pay_addr));
        b.storeVar(reg_b_pay[1], b.loadV2U32(b.addrOff(b0_pay_addr, b.constU64(8))));
    }
    b.elseBegin(&b0_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.constNull(tv4u32));
    } else {
        b.storeVar(reg_b_pay[0], b.constNull(tv2u32));
        b.storeVar(reg_b_pay[1], b.constNull(tv2u32));
    }
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_row_base, a_m_ok, a_col, k_dim, shared_a, a_lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_row_base, a_m_ok, a_col, k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a0_st_if);

    const b0_hdr = b.loadVar(reg_b_hdr, tu32);
    if (use_v4_lds) {
        emitDequantQk4V4ToLdsV4(&b, shared_b, b_lds_base, b0_hdr, b.loadVar(reg_b_pay_v4, tv4u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b0_hdr, b.loadVar(reg_b_pay[0], tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(b_lds_base, b.constU32(16)), b0_hdr, b.loadVar(reg_b_pay[1], tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE64));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE64)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const a_pf_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_next));
    b.storeVar(reg_a_v4[0], b.loadV4U32(a_pf_addr));
    b.storeVar(reg_a_v4[1], b.loadV4U32(b.addrOff(a_pf_addr, b.constU64(16))));
    b.elseBegin(&a_ld_if);
    b.storeVar(reg_a_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_a_v4[1], b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    const t_col = b.shr32(kt_next, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_128_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off0 = b.u32ToU64(b.uadd(b_pay_part_off, b.shl32(sub_in_tile, b.constU32(5))));
    const pay_addr0 = b.addrOff(tile_addr, pay_off0);
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.loadV4U32A(pay_addr0, 8));
    } else {
        b.storeVar(reg_b_pay[0], b.loadV2U32(pay_addr0));
        b.storeVar(reg_b_pay[1], b.loadV2U32(b.addrOff(pay_addr0, b.constU64(8))));
    }
    b.elseBegin(&b_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    if (use_v4_lds) {
        b.storeVar(reg_b_pay_v4, b.constNull(tv4u32));
    } else {
        b.storeVar(reg_b_pay[0], b.constNull(tv2u32));
        b.storeVar(reg_b_pay[1], b.constNull(tv2u32));
    }
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    if (use_v4_lds) {
        emitWmmaKTileQuadLoopV4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    } else {
        emitWmmaKTileQuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, a_col), k_dim, shared_a, a_lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a_st_if);

    const bn_hdr = b.loadVar(reg_b_hdr, tu32);
    if (use_v4_lds) {
        emitDequantQk4V4ToLdsV4(&b, shared_b, b_lds_base, bn_hdr, b.loadVar(reg_b_pay_v4, tv4u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, bn_hdr, b.loadVar(reg_b_pay[0], tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(b_lds_base, b.constU32(16)), bn_hdr, b.loadVar(reg_b_pay[1], tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    if (use_v4_lds) {
        emitEpilogue8WaveAliasedV4F16(&b, shared_b, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars);
    } else {
        emitEpilogue8WaveF16(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars, tail_i);
    }
    return try b.finish();
}

// 3g-f16-k64. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM writing FP16 down_bucket_f16 (K_TILE=64, 31.0 KiB f16 LDS, 2x v4u32 A + 2x align-8 v2u32 B/thread, 16 WMMAs/K-tile, subgroup-barrier epilogue). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4F16K64(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4F16K64(a, false);
}

// 3g-f16-k64-v4. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM with 128-bit align-8 B-load, IEEE-754 packed dequant, v4u32 LDS stores, and shared_b-aliased v2u32 FP16 epilogue (K_TILE=64, 27.0 KiB LDS, 0 epilogue WG barriers). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4F16K64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4F16K64(a, true);
}

// 3h. Fused 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=32, 23.0 KiB LDS, software-pipelined, exact F32 SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x64GuSituF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const b_up_elems: u32 = WMMA_TILE_N * sb_stride;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, 2 * b_up_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 8 * 16 * 16);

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

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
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
    const n_tiles_k = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const i_stride_bytes = b.mulU64(b.u32ToU64(i_dim), row_stride_bytes);
    const exp_stride_bytes = b.shlU64(i_stride_bytes, 1);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_a_v4 = b.declVar(tv4u32);
    const init_bg_hdr = b.declVar(tu32);
    const init_bg_pay = b.declVar(tu32);
    const init_bu_hdr = b.declVar(tu32);
    const init_bu_pay = b.declVar(tu32);
    const next_a_v4 = b.declVar(tv4u32);
    const next_bg_hdr = b.declVar(tu32);
    const next_bg_pay = b.declVar(tu32);
    const next_bu_hdr = b.declVar(tu32);
    const next_bu_pay = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // 256 threads cooperatively load A (64x32), B_g (64x32), and B_u (64x32) with shared (r_idx, col_off, lds_base).
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(3));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), col_off);
    const b_u_lds_base = b.uadd(lds_base, b.constU32(b_up_elems));

    const a_m_ok = b.uLt(r_idx, m_count);
    const tok_tmp = b.declVar(tu32);
    b.storeVar(tok_tmp, b.constU32(0));
    const if_tk = b.ifBegin(a_m_ok);
    b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, r_idx))));
    b.ifEnd(if_tk);
    const a_row_base = b.addr2D(a_base, b.loadVar(tok_tmp, tu32), k_dim, col_off, 1);

    const b_gn = b.uadd(wg_n0, r_idx);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const b_g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q_idx, b.constU32(2)));

    // Waves 0..3 accumulate gate (shared_b rows 0..63); waves 4..7 accumulate up (shared_b rows 64..127).
    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(b.shr32(w, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(w, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b_half_off = b.umul(half, b.constU32(b_up_elems));
    const b0_row = b.uadd(b_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(init_a_v4, b.loadV4U32(a_row_base));
    b.elseBegin(&a0_ld_if);
    b.storeVar(init_a_v4, b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(col_off, k_dim));
    const b0_pay_off = b.u32ToU64(b_pay_part_off);
    const b0_u_row = b.addrOff(b_g_row_base, i_stride_bytes);
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_bg_hdr, b.loadU32(b_g_row_base));
    b.storeVar(init_bg_pay, b.loadU32(b.addrOff(b_g_row_base, b0_pay_off)));
    b.storeVar(init_bu_hdr, b.loadU32(b0_u_row));
    b.storeVar(init_bu_pay, b.loadU32(b.addrOff(b0_u_row, b0_pay_off)));
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_bg_hdr, b.constU32(0));
    b.storeVar(init_bg_pay, b.constU32(0));
    b.storeVar(init_bu_hdr, b.constU32(0));
    b.storeVar(init_bu_pay, b.constU32(0));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(init_a_v4, tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_base, a_m_ok, col_off, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    b.ifEnd(a0_st_if);

    emitDequantQk4U32ToLds(&b, shared_b, lds_base, b.loadVar(init_bg_hdr, tu32), b.loadVar(init_bg_pay, tu32));
    emitDequantQk4U32ToLds(&b, shared_b, b_u_lds_base, b.loadVar(init_bu_hdr, tu32), b.loadVar(init_bu_pay, tu32));
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_next));
    b.storeVar(next_a_v4, b.loadV4U32(b.addrOff(a_row_base, kt_next_bytes)));
    b.elseBegin(&a_ld_if);
    b.storeVar(next_a_v4, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    const t_col = b.shr32(kt_next, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(3));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(1));
    const tile_byte_off = b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES));
    const g_tile_addr = b.addrOff(b_g_row_base, tile_byte_off);
    const u_tile_addr = b.addrOff(g_tile_addr, i_stride_bytes);
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, col_off), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_bg_hdr, b.loadU32(b.addrOff(g_tile_addr, hdr_off)));
    b.storeVar(next_bg_pay, b.loadU32(b.addrOff(g_tile_addr, pay_off)));
    b.storeVar(next_bu_hdr, b.loadU32(b.addrOff(u_tile_addr, hdr_off)));
    b.storeVar(next_bu_pay, b.loadU32(b.addrOff(u_tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(next_bg_hdr, b.constU32(0));
    b.storeVar(next_bg_pay, b.constU32(0));
    b.storeVar(next_bu_hdr, b.constU32(0));
    b.storeVar(next_bu_pay, b.constU32(0));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(next_a_v4, tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    emitTailLoad8F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, col_off), k_dim, shared_a, lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);
    emitDequantQk4U32ToLds(&b, shared_b, lds_base, b.loadVar(next_bg_hdr, tu32), b.loadVar(next_bg_pay, tu32));
    emitDequantQk4U32ToLds(&b, shared_b, b_u_lds_base, b.loadVar(next_bu_hdr, tu32), b.loadVar(next_bu_pay, tu32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Exact F32 fused SiTU -> F16 epilogue across 4 acc tiles using shared_c[8 * 256].
    const c_store_ptr = b.workgroupElemPtr(shared_c, b.shl32(ly, b.constU32(8)));
    const g_c_base = b.shl32(w, b.constU32(8));
    const u_c_base = b.uadd(g_c_base, b.constU32(1024));
    const ep_elem0 = b.uadd(b.shl32(half, b.constU32(7)), lx);
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ri| {
        b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const base_lm = if (tile_dm[ri] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ri]));
        const base_n = if (tile_dn[ri] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ri]));

        b.storeVar(tail_i, b.constU32(0));
        const lp_ep = b.loopBegin();
        const s = b.loadVar(tail_i, tu32);
        loopCondDontUnroll(&b, lp_ep, b.uLt(s, b.constU32(4)));
        const elem = b.uadd(ep_elem0, b.shl32(s, b.constU32(5)));
        const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
        const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, i_dim)));
        const g_val = b.loadWorkgroup(shared_c, b.uadd(g_c_base, elem));
        const u_val = b.loadWorkgroup(shared_c, b.uadd(u_c_base, elem));
        const val_f16 = b.fConvert(tf16, emitSitu(&b, g_val, u_val));
        b.storeF16(b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1), val_f16);
        b.ifEnd(in_c);
        b.loopContinue(lp_ep);
        b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);

        if (ri + 1 < 4) b.workgroupBarrier();
    }

    return try b.finish();
}
