//! Part 11 of 34 of kernels_inkling2_prefill.zig: emitInk2GemmWmma64x64F16NtK64 to buildInk2LoopCtrlUpBlendWmma.
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K32 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32;
const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const LOOP_CTRL_GATE_RANK = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_GATE_RANK;
const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const emitEpilogueTiledSubgroup = @import("kernels_inkling2_prefill_02.zig").emitEpilogueTiledSubgroup;
const emitSafeTanh = @import("kernels_inkling2_prefill_01.zig").emitSafeTanh;
const emitStoreRegV4PairToLds = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4PairToLds;
const emitStoreRegV4ToLdsF16 = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4ToLdsF16;
const emitTailLoad16F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16FromAddr;
const emitTailLoad16F16ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16ToLdsV4;
const emitWmmaKTile32QuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTile32QuadLoop;
const emitWmmaKTileQuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoop;
const emitWmmaKTileQuadLoopV4 = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoopV4;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// Shared 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K (K_TILE=64, 22.0 KiB LDS, f16 or 128-bit v4u32 LDS arrays).
pub fn emitInk2GemmWmma64x64F16NtK64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_N * sb_stride);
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

    const total_kt = b.shr32(b.uadd(k_dim, b.constU32(WMMA_K_TILE64 - 1)), b.constU32(6));
    const kt_per = b.udiv32(b.uadd(total_kt, b.usub(split_k, b.constU32(1))), split_k);
    const k_chunk = b.shl32(kt_per, b.constU32(6));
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
    const reg_a = [4]u32{ b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_b = [4]u32{ b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32) };
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, k_start);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const r0 = b.shr32(tid, b.constU32(2));
    const q = b.and32(tid, b.constU32(3));
    const col0 = b.shl32(q, b.constU32(4));
    const lds_col = if (use_v4_lds) b.shl32(q, b.constU32(1)) else col0;
    const lds_base0 = b.uadd(b.umul(r0, b.constU32(sa_stride)), lds_col);
    const lds_base1 = b.uadd(lds_base0, b.constU32(32 * sa_stride));
    const step32_bytes = b.shlU64(b.u32ToU64(k_dim), 6);

    const a_gm0 = b.uadd(wg_m0, r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(32)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, col0, 1);

    const b_gn0 = b.uadd(wg_n0, r0);
    const b_gn0_ok = b.uLt(b_gn0, n_dim);
    const b_gn1_ok = b.uLt(b.uadd(b_gn0, b.constU32(32)), n_dim);
    const b_row_base0 = b.addr2D(b_base, b_gn0, k_dim, col0, 1);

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
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.uadd(k_start, b.constU32(WMMA_K_TILE64)), k_end));
    var if_fk0 = b.ifBegin(full_k_0);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr_init0 else b.addU64(a_addr_init0, step32_bytes);
        var a0_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(reg_a[r * 2], b.loadV4U32(cur_a));
        b.storeVar(reg_a[r * 2 + 1], b.loadV4U32(b.addrOff(cur_a, b.constU64(16))));
        b.elseBegin(&a0_if);
        b.storeVar(reg_a[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a0_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr_init0 else b.addU64(b_addr_init0, step32_bytes);
        var b0_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(reg_b[r * 2], b.loadV4U32(cur_b));
        b.storeVar(reg_b[r * 2 + 1], b.loadV4U32(b.addrOff(cur_b, b.constU64(16))));
        b.elseBegin(&b0_if);
        b.storeVar(reg_b[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_b[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(b0_if);
    }
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a[0], tv4u32), b.loadVar(reg_a[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base1, b.loadVar(reg_a[2], tv4u32), b.loadVar(reg_a[3], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base0, b.loadVar(reg_b[0], tv4u32), b.loadVar(reg_b[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base1, b.loadVar(reg_b[2], tv4u32), b.loadVar(reg_b[3], tv4u32));
    b.elseBegin(&if_fk0);
    const gk_init = b.uadd(k_start, col0);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_addr_init0, a_gm0_ok, gk_init, k_end, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_addr_init0, step32_bytes), a_gm1_ok, gk_init, k_end, shared_a, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b_addr_init0, b_gn0_ok, gk_init, k_end, shared_b, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(b_addr_init0, step32_bytes), b_gn1_ok, gk_init, k_end, shared_b, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_addr_init0, a_gm0_ok, gk_init, k_end, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_addr_init0, step32_bytes), a_gm1_ok, gk_init, k_end, shared_a, lds_base1, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b_addr_init0, b_gn0_ok, gk_init, k_end, shared_b, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(b_addr_init0, step32_bytes), b_gn1_ok, gk_init, k_end, shared_b, lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(if_fk0);
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_end));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE64));
    const has_next = b.uLt(kt_next, k_end);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE64)), k_end));

    const if_pf = b.ifBegin(b.logicalAnd(has_next, full_k_next));
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_pf = b.addrOff(a_row_base0, kt_next_bytes);
    const b_addr0_pf = b.addrOff(b_row_base0, kt_next_bytes);
    inline for (0..2) |r| {
        const cur_a = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, step32_bytes);
        var a_if = b.ifBegin(a_ok_arr[r]);
        b.storeVar(reg_a[r * 2], b.loadV4U32(cur_a));
        b.storeVar(reg_a[r * 2 + 1], b.loadV4U32(b.addrOff(cur_a, b.constU64(16))));
        b.elseBegin(&a_if);
        b.storeVar(reg_a[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a_if);
    }
    inline for (0..2) |r| {
        const cur_b = if (r == 0) b_addr0_pf else b.addU64(b_addr0_pf, step32_bytes);
        var b_if = b.ifBegin(b_ok_arr[r]);
        b.storeVar(reg_b[r * 2], b.loadV4U32(cur_b));
        b.storeVar(reg_b[r * 2 + 1], b.loadV4U32(b.addrOff(cur_b, b.constU64(16))));
        b.elseBegin(&b_if);
        b.storeVar(reg_b[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_b[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(b_if);
    }
    b.ifEnd(if_pf);

    if (use_v4_lds) {
        emitWmmaKTileQuadLoopV4(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    } else {
        emitWmmaKTileQuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var if_fk = b.ifBegin(full_k_next);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a[0], tv4u32), b.loadVar(reg_a[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base1, b.loadVar(reg_a[2], tv4u32), b.loadVar(reg_a[3], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base0, b.loadVar(reg_b[0], tv4u32), b.loadVar(reg_b[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_b, lds_base1, b.loadVar(reg_b[2], tv4u32), b.loadVar(reg_b[3], tv4u32));
    b.elseBegin(&if_fk);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_tl = b.addrOff(a_row_base0, kt_tl_bytes);
    const b_addr0_tl = b.addrOff(b_row_base0, kt_tl_bytes);
    const gk0 = b.uadd(kt_next, col0);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_addr0_tl, a_gm0_ok, gk0, k_end, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_addr0_tl, step32_bytes), a_gm1_ok, gk0, k_end, shared_a, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b_addr0_tl, b_gn0_ok, gk0, k_end, shared_b, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(b_addr0_tl, step32_bytes), b_gn1_ok, gk0, k_end, shared_b, lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_addr0_tl, a_gm0_ok, gk0, k_end, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_addr0_tl, step32_bytes), a_gm1_ok, gk0, k_end, shared_a, lds_base1, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b_addr0_tl, b_gn0_ok, gk0, k_end, shared_b, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(b_addr0_tl, step32_bytes), b_gn1_ok, gk0, k_end, shared_b, lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(if_fk);
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);
    b.ifEnd(if_work);

    emitEpilogueTiledSubgroup(&b, shared_c, mat_c_ty, c_slice_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, 4, acc_vars, tail_i, false);
    return try b.finish();
}

// 4a. 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K (K_TILE=64, 22.0 KiB f16 LDS, 4x v4u32 A + 4x v4u32 B/thread, 16 WMMAs/K-tile, subgroup-barrier epilogue). Slots: 0=A_f16, 1=B_f16, 2=C_f32 (or [split_k, M, N] partials), 3=pack(M, N), 4=pack(K, split_k). Grid=(ceil(N/64), ceil(M/64), split_k), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64F16NtK64(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma64x64F16NtK64(a, false);
}

// 4a-v4. 4-wave 2x2 dense 64x64 FP16xFP16 -> F32 WMMA NT GEMM with Split-K and 128-bit v4u32 LDS stores (K_TILE=64, 22.0 KiB LDS, 8 ds_store_b128/tile). Slots: 0=A_f16, 1=B_f16, 2=C_f32 (or [split_k, M, N] partials), 3=pack(M, N), 4=pack(K, split_k). Grid=(ceil(N/64), ceil(M/64), split_k), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64F16NtK64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma64x64F16NtK64(a, true);
}

// 4b. Fused 8-wave 2x2 64x64 hardware WMMA LoopCtrl up-projection + bank blend (24064 B LDS, software-pipelined K=64 = 2 K-tiles, exact F32 emitSafeTanh + bank blend). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=zeta_f16 [rows, 64], 5=forget_f16 [H, 64], 6=gain_f16 [H, 64], 7=out_f32 [rows, H], 8=pack(rows, H). Grid=(ceil(H/64), ceil(rows/64), 1), local=(32, 8, 1).
pub fn buildInk2LoopCtrlUpBlendWmma(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const w_half_elems: u32 = LOOP_CTRL_WMMA_TILE_N * sb_stride;
    const shared_z = b.declareWorkgroupArray(tf16, LOOP_CTRL_WMMA_TILE_M * sa_stride);
    const shared_w = b.declareWorkgroupArray(tf16, 2 * w_half_elems);
    const shared_c = b.declareWorkgroupArray(tf32, 8 * 16 * 16);
    const shared_c0 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);
    const shared_c1 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const h_base = b.loadSlot(0);
    const b0_base = b.loadSlot(1);
    const b1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const zeta_base = b.loadSlot(4);
    const forget_base = b.loadSlot(5);
    const gain_base = b.loadSlot(6);
    const out_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const h_dim = b.loadSlotU32Hi(8);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_n0, h_dim), b.uGe(wg_m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_z_v4 = b.declVar(tv4u32);
    const reg_f_v4 = b.declVar(tv4u32);
    const reg_g_v4 = b.declVar(tv4u32);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Load per-row message weights (c0, c1) once into shared_c0 and shared_c1 for rows wg_m0..+64.
    const if_c = b.ifBegin(b.uLt(tid, b.constU32(LOOP_CTRL_WMMA_TILE_M)));
    const c_row = b.uadd(wg_m0, tid);
    var if_cr = b.ifBegin(b.uLt(c_row, rows));
    const mw_idx = b.shl32(c_row, b.constU32(1));
    b.storeWorkgroup(shared_c0, tid, b.loadF32(b.addrF32(msg_w_base, mw_idx)));
    b.storeWorkgroup(shared_c1, tid, b.loadF32(b.addrF32(msg_w_base, b.uadd(mw_idx, b.constU32(1)))));
    b.elseBegin(&if_cr);
    b.storeWorkgroup(shared_c0, tid, b.constF32(0.0));
    b.storeWorkgroup(shared_c1, tid, b.constF32(0.0));
    b.ifEnd(if_cr);
    b.ifEnd(if_c);

    // 256 threads cooperatively load Z (64x32), forget (64x32), and gain (64x32) via 16B v4u32 loads.
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(3));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), col_off);
    const wg_lds_base = b.uadd(lds_base, b.constU32(w_half_elems));

    const z_gm = b.uadd(wg_m0, r_idx);
    const z_gm_ok = b.uLt(z_gm, rows);
    const z_row_base = b.addr2D(zeta_base, z_gm, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    const w_gn = b.uadd(wg_n0, r_idx);
    const w_gn_ok = b.uLt(w_gn, h_dim);
    const f_row_base = b.addr2D(forget_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
    const g_row_base = b.addr2D(gain_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    // Waves 0..3 accumulate forget (shared_w rows 0..63); waves 4..7 accumulate gain (shared_w rows 64..127).
    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(b.shr32(w, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(w, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const w_half_off = b.umul(half, b.constU32(w_half_elems));
    const b0_row = b.uadd(w_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the 2-tile software-pipelined K-loop.
    var z0_if = b.ifBegin(z_gm_ok);
    b.storeVar(reg_z_v4, b.loadV4U32(z_row_base));
    b.elseBegin(&z0_if);
    b.storeVar(reg_z_v4, b.constNull(tv4u32));
    b.ifEnd(z0_if);

    var w0_if = b.ifBegin(w_gn_ok);
    b.storeVar(reg_f_v4, b.loadV4U32(f_row_base));
    b.storeVar(reg_g_v4, b.loadV4U32(g_row_base));
    b.elseBegin(&w0_if);
    b.storeVar(reg_f_v4, b.constNull(tv4u32));
    b.storeVar(reg_g_v4, b.constNull(tv4u32));
    b.ifEnd(w0_if);

    emitStoreRegV4ToLdsF16(&b, shared_z, lds_base, b.loadVar(reg_z_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, lds_base, b.loadVar(reg_f_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, wg_lds_base, b.loadVar(reg_g_v4, tv4u32));
    b.workgroupBarrier();

    const lp_kt = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    loopCondDontUnroll(&b, lp_kt, b.uLt(kt, b.constU32(LOOP_CTRL_GATE_RANK)));

    const has_next = b.iEqual(kt, b.constU32(0));
    const if_pf = b.ifBegin(has_next);
    var z1_if = b.ifBegin(z_gm_ok);
    b.storeVar(reg_z_v4, b.loadV4U32(b.addU64(z_row_base, b.constU64(WMMA_K_TILE * 2))));
    b.elseBegin(&z1_if);
    b.storeVar(reg_z_v4, b.constNull(tv4u32));
    b.ifEnd(z1_if);

    var w1_if = b.ifBegin(w_gn_ok);
    b.storeVar(reg_f_v4, b.loadV4U32(b.addU64(f_row_base, b.constU64(WMMA_K_TILE * 2))));
    b.storeVar(reg_g_v4, b.loadV4U32(b.addU64(g_row_base, b.constU64(WMMA_K_TILE * 2))));
    b.elseBegin(&w1_if);
    b.storeVar(reg_f_v4, b.constNull(tv4u32));
    b.storeVar(reg_g_v4, b.constNull(tv4u32));
    b.ifEnd(w1_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_z, shared_w, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    emitStoreRegV4ToLdsF16(&b, shared_z, lds_base, b.loadVar(reg_z_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, lds_base, b.loadVar(reg_f_v4, tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_w, wg_lds_base, b.loadVar(reg_g_v4, tv4u32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp_kt);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(WMMA_K_TILE)));
    b.loopEnd(lp_kt);

    // Exact F32 fused emitSafeTanh + bank blend epilogue across 4 acc tiles using shared_c[8 * 256].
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
        const gm = b.uadd(wg_m0, lm);
        const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, rows), b.uLt(gn, h_dim)));
        const fv = emitSafeTanh(&b, b.loadWorkgroup(shared_c, b.uadd(g_c_base, elem)));
        const gv = emitSafeTanh(&b, b.loadWorkgroup(shared_c, b.uadd(u_c_base, elem)));
        const c0_r = b.loadWorkgroup(shared_c0, lm);
        const c1_r = b.loadWorkgroup(shared_c1, lm);
        const elem_off = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(gm), b.u32ToU64(h_dim)), b.u32ToU64(gn)), 2);
        const hv = b.loadF32(b.addU64(h_base, elem_off));
        const b0v = b.loadF32(b.addU64(b0_base, elem_off));
        const b1v = b.loadF32(b.addU64(b1_base, elem_off));
        const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
        const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
        b.storeF32(b.addU64(out_base, elem_off), yv);
        b.ifEnd(in_c);
        b.loopContinue(lp_ep);
        b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);

        if (ri + 1 < 4) b.workgroupBarrier();
    }

    return try b.finish();
}
