//! Part 4 of 34 of kernels_inkling2_prefill.zig: emitDenseWmmaTiledQk4 to buildInk2GemmWmma128x64Qk4_256K64V4.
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
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const emitDequantQk4U32ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4U32ToLds;
const emitDequantQk4V2ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLds;
const emitDequantQk4V2ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLdsV4;
const emitEpilogue8WaveAliasedV4F32 = @import("kernels_inkling2_prefill_02.zig").emitEpilogue8WaveAliasedV4F32;
const emitEpilogueTiled = @import("kernels_inkling2_prefill_02.zig").emitEpilogueTiled;
const emitEpilogueTiledSubgroup = @import("kernels_inkling2_prefill_02.zig").emitEpilogueTiledSubgroup;
const emitStoreRegV4PairToLds = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4PairToLds;
const emitStoreRegV4ToLdsF16 = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4ToLdsF16;
const emitTailLoad16F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16FromAddr;
const emitTailLoad16F16ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16ToLdsV4;
const emitTailLoad8F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad8F16FromAddr;
const emitWmmaKTile32QuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTile32QuadLoop;
const emitWmmaKTileQuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoop;
const emitWmmaKTileQuadLoopV4 = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoopV4;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// Shared dense 64x64 (4-wave 2x2, 14.0 KiB LDS) and 128x64 (8-wave 2x2, 19.0 KiB LDS) WMMA QK4 GEMM (K_TILE=32, v2f16 FMA dequant).
pub fn emitDenseWmmaTiledQk4(a: std.mem.Allocator, comptime tile_m: u32, comptime tile_elems: u32) ![]u32 {
    comptime {
        if (tile_m != WMMA_TILE_M64 and tile_m != WMMA_TILE_M128) {
            @compileError("dense tile_m must be 64 or 128");
        }
        if (tile_elems != QK4_256_TILE_ELEMS and tile_elems != QK4_128_TILE_ELEMS) {
            @compileError("tile_elems must be 256 or 128");
        }
    }

    const n_waves: u32 = if (tile_m == WMMA_TILE_M128) 8 else 4;
    const wg_m_shift: u32 = if (tile_m == WMMA_TILE_M128) 7 else 6;
    const a_half_rows: u32 = tile_m / 2;
    const a_step_shift: u32 = if (tile_m == WMMA_TILE_M128) 7 else 6;
    const tile_bytes: u32 = if (tile_elems == QK4_256_TILE_ELEMS) QK4_256_TILE_BYTES else QK4_128_TILE_BYTES;
    const header_bytes: u32 = if (tile_elems == QK4_256_TILE_ELEMS) QK4_256_HEADER_BYTES else QK4_128_HEADER_BYTES;
    const k_shift: u32 = if (tile_elems == QK4_256_TILE_ELEMS) 8 else 7;
    const sub_mask: u32 = if (tile_elems == QK4_256_TILE_ELEMS) 3 else 1;
    const in_tile_mask: u32 = tile_elems - 1;

    var b = Builder.init(a, 32, n_waves, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const shared_a = b.declareWorkgroupArray(tf16, tile_m * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(wg_m_shift));
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(k_shift));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(tile_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const init_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const init_b_hdr = b.declVar(tu32);
    const next_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const next_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const next_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A load (K_TILE=32): 2 v4u32/thread at rows tid>>2 and (tid>>2)+tile_m/2.
    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_gm0 = b.uadd(wg_m0, a_r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(a_half_rows)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, a_col, 1);
    const a_step_bytes = b.shlU64(b.u32ToU64(k_dim), a_step_shift);
    const a_lds_base0 = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_col);

    // Cooperative B load (64x32 QK4): 1 u32/thread for 8-wave 128x64, 1 v2u32/thread for 4-wave 64x64.
    const b_ln = b.shr32(tid, b.constU32(if (n_waves == 8) 2 else 1));
    const b_part = b.and32(tid, b.constU32(if (n_waves == 8) 3 else 1));
    const b_col = b.shl32(b_part, b.constU32(if (n_waves == 8) 3 else 4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(header_bytes), b.shl32(b_part, b.constU32(if (n_waves == 8) 2 else 3)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const a_ok_arr = [2]u32{ a_gm0_ok, a_gm1_ok };
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_row_base0 else b.addU64(a_row_base0, a_step_bytes);
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_0));
        b.storeVar(init_a_v4[r], b.loadV4U32(cur_addr));
        b.elseBegin(&a0_ld_if);
        b.storeVar(init_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a0_ld_if);
    }

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(b_col, k_dim));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_b_hdr, b.loadU32(b_row_base));
    if (n_waves == 8) {
        b.storeVar(init_b_pay, b.loadU32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    } else {
        b.storeVar(init_b_pay, b.loadV2U32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    }
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_b_hdr, b.constU32(0));
    b.storeVar(init_b_pay, if (n_waves == 8) b.constU32(0) else b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base0, b.loadVar(init_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), b.loadVar(init_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_base0, a_gm0_ok, a_col, k_dim, shared_a, a_lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_row_base0, a_step_bytes), a_gm1_ok, a_col, k_dim, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), tail_i, tmp_f16);
    b.ifEnd(a0_st_if);

    if (n_waves == 8) {
        emitDequantQk4U32ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tu32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const kt_next_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_pf = b.addrOff(a_row_base0, kt_next_bytes);
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, a_step_bytes);
        var a_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_next));
        b.storeVar(next_a_v4[r], b.loadV4U32(cur_addr));
        b.elseBegin(&a_ld_if);
        b.storeVar(next_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a_ld_if);
    }

    const t_col = b.shr32(kt_next, b.constU32(k_shift));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(sub_mask));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(in_tile_mask)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(tile_bytes)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    if (n_waves == 8) {
        b.storeVar(next_b_pay, b.loadU32(b.addrOff(tile_addr, pay_off)));
    } else {
        b.storeVar(next_b_pay, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    }
    b.elseBegin(&b_ld_if);
    b.storeVar(next_b_hdr, b.constU32(0));
    b.storeVar(next_b_pay, if (n_waves == 8) b.constU32(0) else b.constNull(tv2u32));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base0, b.loadVar(next_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), b.loadVar(next_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const a_addr0_tl = b.addrOff(a_row_base0, b.shlU64(b.u32ToU64(kt_next), 1));
    const a_gk0 = b.uadd(kt_next, a_col);
    emitTailLoad8F16FromAddr(&b, a_addr0_tl, a_gm0_ok, a_gk0, k_dim, shared_a, a_lds_base0, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addU64(a_addr0_tl, a_step_bytes), a_gm1_ok, a_gk0, k_dim, shared_a, b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride)), tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    if (n_waves == 8) {
        emitDequantQk4U32ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tu32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    emitEpilogueTiled(&b, shared_c, mat_c_ty, c_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, n_waves, 4, acc_vars, tail_i, false);
    return try b.finish();
}

// 2a. 4-wave 2x2 dense 64x64 WMMA QK4_256 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64Qk4_256(a: std.mem.Allocator) ![]u32 {
    return emitDenseWmmaTiledQk4(a, WMMA_TILE_M64, QK4_256_TILE_ELEMS);
}

// 2b. 4-wave 2x2 dense 64x64 WMMA QK4_128 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=A_f16, 1=W_qk4_128, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/64), 1), local=(32, 4, 1).
pub fn buildInk2GemmWmma64x64Qk4_128(a: std.mem.Allocator) ![]u32 {
    return emitDenseWmmaTiledQk4(a, WMMA_TILE_M64, QK4_128_TILE_ELEMS);
}

// 2c. 8-wave 2x2 dense 128x64 WMMA QK4_256 GEMM (K_TILE=32, 19.0 KiB LDS, 1 u32 B/thread). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x64Qk4_256(a: std.mem.Allocator) ![]u32 {
    return emitDenseWmmaTiledQk4(a, WMMA_TILE_M128, QK4_256_TILE_ELEMS);
}

// Shared 8-wave 4x2 dense 128x64 WMMA QK4_256 GEMM (K_TILE=64, 31.0 KiB f16 LDS or 27.0 KiB aliased v4u32 LDS).
pub fn emitInk2GemmWmma128x64Qk4_256K64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M128 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_N * sb_stride);
    const shared_c = if (!use_v4_lds) b.declareWorkgroupArray(tf32, 4 * 16 * 16) else 0;

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)), b.iEqual(k_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const reg_a_v4 = [4]u32{ b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_b_hdr = b.declVar(tu32);
    const reg_b_pay = b.declVar(tv2u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A (128x64 FP16: 4x v4u32/thread) and B (64x64 QK4_256: 1 u32 hdr + 1 align-8 v2u32/thread).
    const r0 = b.shr32(tid, b.constU32(2));
    const q = b.and32(tid, b.constU32(3));
    const col0 = b.shl32(q, b.constU32(4));
    const lds_col = if (use_v4_lds) b.shl32(q, b.constU32(1)) else col0;
    const lds_base0 = b.uadd(b.umul(r0, b.constU32(sa_stride)), lds_col);
    const a_lds_base1 = b.uadd(lds_base0, b.constU32(64 * sa_stride));

    const a_gm0 = b.uadd(wg_m0, r0);
    const a_gm0_ok = b.uLt(a_gm0, m_dim);
    const a_gm1_ok = b.uLt(b.uadd(a_gm0, b.constU32(64)), m_dim);
    const a_row_base0 = b.addr2D(a_base, a_gm0, k_dim, col0, 1);
    const a_step_bytes = b.shlU64(b.u32ToU64(k_dim), 7);

    const b_gn = b.uadd(wg_n0, r0);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q, b.constU32(3)));

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K64 loop.
    const a_ok_arr = [2]u32{ a_gm0_ok, a_gm1_ok };
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE64), k_dim));
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_row_base0 else b.addU64(a_row_base0, a_step_bytes);
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_0));
        b.storeVar(reg_a_v4[r * 2], b.loadV4U32(cur_addr));
        b.storeVar(reg_a_v4[r * 2 + 1], b.loadV4U32(b.addrOff(cur_addr, b.constU64(16))));
        b.elseBegin(&a0_ld_if);
        b.storeVar(reg_a_v4[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a_v4[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a0_ld_if);
    }

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(col0, k_dim));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b_row_base));
    b.storeVar(reg_b_pay, b.loadV2U32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    b.elseBegin(&b0_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    b.storeVar(reg_b_pay, b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base1, b.loadVar(reg_a_v4[2], tv4u32), b.loadVar(reg_a_v4[3], tv4u32));
    b.elseBegin(&a0_st_if);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_row_base0, a_gm0_ok, col0, k_dim, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_row_base0, a_step_bytes), a_gm1_ok, col0, k_dim, shared_a, a_lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_row_base0, a_gm0_ok, col0, k_dim, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_row_base0, a_step_bytes), a_gm1_ok, col0, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(a0_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    }
    b.workgroupBarrier();

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(WMMA_K_TILE64));
    const has_next = b.uLt(kt_next, k_dim);
    const full_k_next = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt_next, b.constU32(WMMA_K_TILE64)), k_dim));

    const if_pf = b.ifBegin(has_next);
    const a_addr0_pf = b.addrOff(a_row_base0, b.shlU64(b.u32ToU64(kt_next), 1));
    inline for (0..2) |r| {
        const cur_addr = if (r == 0) a_addr0_pf else b.addU64(a_addr0_pf, a_step_bytes);
        var a_ld_if = b.ifBegin(b.logicalAnd(a_ok_arr[r], full_k_next));
        b.storeVar(reg_a_v4[r * 2], b.loadV4U32(cur_addr));
        b.storeVar(reg_a_v4[r * 2 + 1], b.loadV4U32(b.addrOff(cur_addr, b.constU64(16))));
        b.elseBegin(&a_ld_if);
        b.storeVar(reg_a_v4[r * 2], b.constNull(tv4u32));
        b.storeVar(reg_a_v4[r * 2 + 1], b.constNull(tv4u32));
        b.ifEnd(a_ld_if);
    }

    const t_col = b.shr32(kt_next, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(3));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, col0), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(reg_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(reg_b_pay, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(reg_b_hdr, b.constU32(0));
    b.storeVar(reg_b_pay, b.constNull(tv2u32));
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
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base0, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, a_lds_base1, b.loadVar(reg_a_v4[2], tv4u32), b.loadVar(reg_a_v4[3], tv4u32));
    b.elseBegin(&a_st_if);
    const a_addr0_tl = b.addrOff(a_row_base0, b.shlU64(b.u32ToU64(kt_next), 1));
    const a_gk0 = b.uadd(kt_next, col0);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_addr0_tl, a_gm0_ok, a_gk0, k_dim, shared_a, lds_base0, tail_i, tail_pi, tmp_f16, tail_u);
        emitTailLoad16F16ToLdsV4(&b, b.addU64(a_addr0_tl, a_step_bytes), a_gm1_ok, a_gk0, k_dim, shared_a, a_lds_base1, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_addr0_tl, a_gm0_ok, a_gk0, k_dim, shared_a, lds_base0, tail_i, tmp_f16);
        emitTailLoad16F16FromAddr(&b, b.addU64(a_addr0_tl, a_step_bytes), a_gm1_ok, a_gk0, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
    }
    b.ifEnd(a_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base0, b.loadVar(reg_b_hdr, tu32), b.loadVar(reg_b_pay, tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    if (use_v4_lds) {
        emitEpilogue8WaveAliasedV4F32(&b, shared_a, mat_c_ty, c_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars);
    } else {
        emitEpilogueTiledSubgroup(&b, shared_c, mat_c_ty, c_base, wg_m0, m_dim, wg_n0, n_dim, lx, ly, wm_off, wn_off, 8, acc_vars, tail_i, false);
    }
    return try b.finish();
}

// 2d. 8-wave 4x2 dense 128x64 WMMA QK4_256 GEMM (K_TILE=64, 31.0 KiB f16 LDS, 4x v4u32 A + align-8 v2u32 B/thread, 16 WMMAs/K-tile, subgroup-barrier epilogue). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x64Qk4_256K64(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma128x64Qk4_256K64(a, false);
}

// 2d-v4. 8-wave 4x2 dense 128x64 WMMA QK4_256 GEMM with 128-bit v4u32 LDS stores and shared_a-aliased v4f32 epilogue (K_TILE=64, 27.0 KiB LDS, 0 epilogue WG barriers). Slots: 0=A_f16, 1=W_qk4_256, 2=C_f32, 3=pack(M, N), 4=pack(K, 0). Grid=(ceil(N/64), ceil(M/128), 1), local=(32, 8, 1).
pub fn buildInk2GemmWmma128x64Qk4_256K64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2GemmWmma128x64Qk4_256K64(a, true);
}
