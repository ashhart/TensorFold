//! Part 5 of 34 of kernels_inkling2_prefill.zig: emitMoeWmmaTiledQk4 to buildInk2MoeWmma64x128DownQk4Atomic.
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K32 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_M32 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M32;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const emitDequantQk4U32ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4U32ToLds;
const emitDequantQk4V2ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLds;
const emitEpilogue8WaveF16 = @import("kernels_inkling2_prefill_02.zig").emitEpilogue8WaveF16;
const emitEpilogueTileStoreAtomic = @import("kernels_inkling2_prefill_02.zig").emitEpilogueTileStoreAtomic;
const emitEpilogueTiled = @import("kernels_inkling2_prefill_02.zig").emitEpilogueTiled;
const emitStoreRegV4ToLdsF16 = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4ToLdsF16;
const emitTailLoad8F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad8F16FromAddr;
const emitWmmaKTile32PairNLoop = @import("kernels_inkling2_prefill_02.zig").emitWmmaKTile32PairNLoop;
const emitWmmaKTile32QuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTile32QuadLoop;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// Shared bucketed 32x64 (4-wave 1x2, 11.5 KiB LDS), 64x64 (4-wave 2x2, 14.0 KiB LDS), and 128x64 (8-wave 2x2, 19.0 KiB LDS) MoE WMMA QK4 GEMM (K_TILE=32, v2f16 FMA dequant).
pub fn emitMoeWmmaTiledQk4(a: std.mem.Allocator, comptime tile_m: u32, comptime tile_elems: u32, comptime gathered: bool) ![]u32 {
    comptime {
        if (tile_m != WMMA_TILE_M32 and tile_m != WMMA_TILE_M64 and tile_m != WMMA_TILE_M128) {
            @compileError("tile_m must be 32, 64, or 128");
        }
        if (tile_elems != QK4_256_TILE_ELEMS and tile_elems != QK4_128_TILE_ELEMS) {
            @compileError("tile_elems must be 256 or 128");
        }
    }

    const n_waves: u32 = if (tile_m == WMMA_TILE_M128) 8 else 4;
    const r_steps: u32 = if (tile_m == WMMA_TILE_M32) 1 else 2;
    const n_accs: u32 = if (tile_m == WMMA_TILE_M32) 2 else 4;
    const a_half_rows: u32 = if (tile_m == WMMA_TILE_M128) 64 else 32;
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
    const bucket_tok_base = if (gathered) b.loadSlot(2) else 0;
    const tile_meta_base = b.loadSlot(if (gathered) 3 else 2);
    const total_tiles_base = b.loadSlot(if (gathered) 4 else 3);
    const out_base = b.loadSlot(if (gathered) 5 else 4);
    const k_dim = b.loadSlotU32Lo(if (gathered) 6 else 5);
    const n_dim = b.loadSlotU32Hi(if (gathered) 6 else 5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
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
    const n_tiles_k = b.shr32(k_dim, b.constU32(k_shift));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(tile_bytes));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [n_accs]u32 = undefined;
    inline for (0..n_accs) |ai| {
        acc_vars[ai] = b.declVarInit(mat_c_ty, zero_mat);
    }

    var init_a_v4: [r_steps]u32 = undefined;
    var next_a_v4: [r_steps]u32 = undefined;
    inline for (0..r_steps) |r| {
        init_a_v4[r] = b.declVar(tv4u32);
        next_a_v4[r] = b.declVar(tv4u32);
    }
    const init_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const init_b_hdr = b.declVar(tu32);
    const next_b_pay = b.declVar(if (n_waves == 8) tu32 else tv2u32);
    const next_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_lds_base0 = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_col);

    var a_m_ok: [r_steps]u32 = undefined;
    var a_row_bases: [r_steps]u32 = undefined;
    const a_step_bytes = if (!gathered and r_steps == 2) b.shlU64(b.u32ToU64(k_dim), a_step_shift) else 0;
    const a_row_base0 = if (!gathered) b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1) else 0;

    if (gathered) {
        // Cache bucket_tok row addresses once before the K-loop (1 for 32x64, 2 for 64x64/128x64).
        const tok_tmp = b.declVar(tu32);
        inline for (0..r_steps) |r| {
            const lr = if (r == 0) a_r0 else b.uadd(a_r0, b.constU32(a_half_rows));
            a_m_ok[r] = b.uLt(lr, m_count);
            b.storeVar(tok_tmp, b.constU32(0));
            const if_tk = b.ifBegin(a_m_ok[r]);
            b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, lr))));
            b.ifEnd(if_tk);
            a_row_bases[r] = b.addr2D(a_base, b.loadVar(tok_tmp, tu32), k_dim, a_col, 1);
        }
    } else {
        inline for (0..r_steps) |r| {
            const lr = if (r == 0) a_r0 else b.uadd(a_r0, b.constU32(a_half_rows));
            a_m_ok[r] = b.uLt(lr, m_count);
            a_row_bases[r] = 0;
        }
    }

    const b_ln = b.shr32(tid, b.constU32(if (n_waves == 8) 2 else 1));
    const b_part = b.and32(tid, b.constU32(if (n_waves == 8) 3 else 1));
    const b_col = b.shl32(b_part, b.constU32(if (n_waves == 8) 3 else 4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(header_bytes), b.shl32(b_part, b.constU32(if (n_waves == 8) 2 else 3)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wy = b.shr32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(if (tile_m == WMMA_TILE_M32) 4 else 5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = if (tile_m != WMMA_TILE_M32) b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride)) else 0;
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            a_row_bases[r]
        else if (r == 0)
            a_row_base0
        else
            b.addU64(a_row_base0, a_step_bytes);
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_0));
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
    inline for (0..r_steps) |r| {
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitStoreRegV4ToLdsF16(&b, shared_a, lds_r, b.loadVar(init_a_v4[r], tv4u32));
    }
    b.elseBegin(&a0_st_if);
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            a_row_bases[r]
        else if (r == 0)
            a_row_base0
        else
            b.addU64(a_row_base0, a_step_bytes);
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitTailLoad8F16FromAddr(&b, cur_addr, a_m_ok[r], a_col, k_dim, shared_a, lds_r, tail_i, tmp_f16);
    }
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
    const a_addr0_pf = if (!gathered) b.addrOff(a_row_base0, kt_next_bytes) else 0;
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            b.addrOff(a_row_bases[r], kt_next_bytes)
        else if (r == 0)
            a_addr0_pf
        else
            b.addU64(a_addr0_pf, a_step_bytes);
        var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_next));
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

    if (tile_m == WMMA_TILE_M32) {
        emitWmmaKTile32PairNLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);
    } else {
        emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);
    }

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    inline for (0..r_steps) |r| {
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitStoreRegV4ToLdsF16(&b, shared_a, lds_r, b.loadVar(next_a_v4[r], tv4u32));
    }
    b.elseBegin(&a_st_if);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_addr0_tl = if (!gathered) b.addrOff(a_row_base0, kt_tl_bytes) else 0;
    const a_gk0 = b.uadd(kt_next, a_col);
    inline for (0..r_steps) |r| {
        const cur_addr = if (gathered)
            b.addrOff(a_row_bases[r], kt_tl_bytes)
        else if (r == 0)
            a_addr0_tl
        else
            b.addU64(a_addr0_tl, a_step_bytes);
        const lds_r = if (r == 0) a_lds_base0 else b.uadd(a_lds_base0, b.constU32(a_half_rows * sa_stride));
        emitTailLoad8F16FromAddr(&b, cur_addr, a_m_ok[r], a_gk0, k_dim, shared_a, lds_r, tail_i, tmp_f16);
    }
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

    emitEpilogueTiled(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, n_waves, n_accs, acc_vars, tail_i, true);
    return try b.finish();
}

// 3a. 4-wave 1x2 bucketed 32x64 WMMA MoE gate_up QK4_256 GEMM (K_TILE=32, 11.5 KiB LDS). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma32x64GuQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M32, QK4_256_TILE_ELEMS, true);
}

// 3b. 4-wave 2x2 bucketed 64x64 WMMA MoE gate_up QK4_256 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma64x64GuQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M64, QK4_256_TILE_ELEMS, true);
}

// 3c. 8-wave 2x2 bucketed 128x64 WMMA MoE gate_up QK4_256 GEMM (K_TILE=32, 19.0 KiB LDS). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64GuQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M128, QK4_256_TILE_ELEMS, true);
}

// 3d. 4-wave 1x2 bucketed 32x64 WMMA MoE down QK4_128 GEMM (K_TILE=32, 11.5 KiB LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma32x64DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M32, QK4_128_TILE_ELEMS, false);
}

// 3e. 4-wave 2x2 bucketed 64x64 WMMA MoE down QK4_128 GEMM (K_TILE=32, 14.0 KiB LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmma64x64DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M64, QK4_128_TILE_ELEMS, false);
}

// 3f. 8-wave 2x2 bucketed 128x64 WMMA MoE down QK4_128 GEMM (K_TILE=32, 19.0 KiB LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitMoeWmmaTiledQk4(a, WMMA_TILE_M128, QK4_128_TILE_ELEMS, false);
}

pub const DownOutMode = enum {
    f32_bucket,
    f16_bucket,
    f32_atomic,
};

// Shared 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM (K_TILE=32, 19.0 KiB LDS for f32/f16 bucket or 19.5 KiB LDS for atomic weighted scatter).
pub fn emitInk2MoeWmma64x128DownQk4(a: std.mem.Allocator, comptime out_mode: DownOutMode) ![]u32 {
    const atomic_scatter = (out_mode == .f32_atomic);
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_TILE_N128 * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);
    const shared_tok = if (atomic_scatter) b.declareWorkgroupArray(tu32, WMMA_TILE_M64) else 0;
    const shared_wt = if (atomic_scatter) b.declareWorkgroupArray(tf32, WMMA_TILE_M64) else 0;

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(if (atomic_scatter) 6 else 4);
    const dim_slot: u32 = if (atomic_scatter) 7 else 5;
    const k_dim = b.loadSlotU32Lo(dim_slot);
    const n_dim = b.loadSlotU32Hi(dim_slot);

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
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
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
    const init_a_v4 = b.declVar(tv4u32);
    const init_b_pay = b.declVar(tv2u32);
    const init_b_hdr = b.declVar(tu32);
    const next_a_v4 = b.declVar(tv4u32);
    const next_b_pay = b.declVar(tv2u32);
    const next_b_hdr = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // Cooperative A load (64x32 FP16): 256 threads load 1 v4u32/thread from contiguous act_bucket_f16.
    const a_r0 = b.shr32(tid, b.constU32(2));
    const a_col = b.shl32(b.and32(tid, b.constU32(3)), b.constU32(3));
    const a_m_ok = b.uLt(a_r0, m_count);
    const a_row_base = b.addr2D(a_base, b.uadd(m_start, a_r0), k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_r0, b.constU32(sa_stride)), a_col);

    // Cooperative B load (128x32 QK4_128): 256 threads load 1 u32 hdr + 1 align-8 v2u32 payload (16 nibbles/thread).
    const b_ln = b.shr32(tid, b.constU32(1));
    const b_part = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_part, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_part, b.constU32(3)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    // 2x4 wave spatial grid over 64x128: waves 0..3 own M=0..31, waves 4..7 own M=32..63, each wave 32x32.
    const wy = b.shr32(ly, b.constU32(2));
    const wx = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const b0_row = b.umul(wn_off, b.constU32(sb_stride));
    const b1_row = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_stride));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(init_a_v4, b.loadV4U32(a_row_base));
    b.elseBegin(&a0_ld_if);
    b.storeVar(init_a_v4, b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(b_col, k_dim));
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(init_b_hdr, b.loadU32(b_row_base));
    b.storeVar(init_b_pay, b.loadV2U32(b.addrOff(b_row_base, b.u32ToU64(b_pay_part_off))));
    b.elseBegin(&b0_ld_if);
    b.storeVar(init_b_hdr, b.constU32(0));
    b.storeVar(init_b_pay, b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(init_a_v4, tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_base, a_m_ok, a_col, k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a0_st_if);

    emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(init_b_hdr, tu32), b.loadVar(init_b_pay, tv2u32));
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

    const t_col = b.shr32(kt_next, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(1));
    const in_tile_pay = b.shr32(b.and32(kt_next, b.constU32(QK4_128_TILE_ELEMS - 1)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_128_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, in_tile_pay));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, b_col), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(next_b_hdr, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(next_b_pay, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(next_b_hdr, b.constU32(0));
    b.storeVar(next_b_pay, b.constNull(tv2u32));
    b.ifEnd(b_ld_if);
    b.ifEnd(if_pf);

    emitWmmaKTile32QuadLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, acc_vars, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(next_a_v4, tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    emitTailLoad8F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    emitDequantQk4V2ToLds(&b, shared_b, b_lds_base, b.loadVar(next_b_hdr, tu32), b.loadVar(next_b_pay, tv2u32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    switch (out_mode) {
        .f32_atomic => {
            const bucket_tok_base = b.loadSlot(4);
            const bucket_wt_base = b.loadSlot(5);
            const if_meta_ld = b.ifBegin(b.uLt(tid, b.constU32(WMMA_TILE_M64)));
            var if_m_ok = b.ifBegin(b.uLt(tid, m_count));
            const pair_idx = b.uadd(m_start, tid);
            b.storeWorkgroup(shared_tok, tid, b.loadU32(b.addrU32(bucket_tok_base, pair_idx)));
            b.storeWorkgroup(shared_wt, tid, b.loadF32(b.addrF32(bucket_wt_base, pair_idx)));
            b.elseBegin(&if_m_ok);
            b.storeWorkgroup(shared_tok, tid, b.constU32(0));
            b.storeWorkgroup(shared_wt, tid, b.constF32(0.0));
            b.ifEnd(if_m_ok);
            b.ifEnd(if_meta_ld);
            b.workgroupBarrier();

            const tile_dm = [4]u32{ 0, 0, 16, 16 };
            const tile_dn = [4]u32{ 0, 16, 0, 16 };
            const c_wave = b.and32(ly, b.constU32(3));
            const c_lds_base = b.shl32(c_wave, b.constU32(8));
            const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
            const is_lo = b.uLt(ly, b.constU32(4));
            const is_hi = b.uGe(ly, b.constU32(4));
            inline for (0..4) |ti| {
                const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
                const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

                const if_lo_st = b.ifBegin(is_lo);
                b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
                b.ifEnd(if_lo_st);
                b.workgroupBarrier();

                const if_lo_wr = b.ifBegin(is_lo);
                emitEpilogueTileStoreAtomic(&b, shared_c, c_lds_base, shared_tok, shared_wt, out_base, base_lm, m_count, base_n, n_dim, lx, tail_i);
                b.ifEnd(if_lo_wr);
                b.workgroupBarrier();

                const if_hi_st = b.ifBegin(is_hi);
                b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
                b.ifEnd(if_hi_st);
                b.workgroupBarrier();

                const if_hi_wr = b.ifBegin(is_hi);
                emitEpilogueTileStoreAtomic(&b, shared_c, c_lds_base, shared_tok, shared_wt, out_base, base_lm, m_count, base_n, n_dim, lx, tail_i);
                b.ifEnd(if_hi_wr);
                if (ti + 1 < 4) b.workgroupBarrier();
            }
        },
        .f16_bucket => {
            emitEpilogue8WaveF16(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, acc_vars, tail_i);
        },
        .f32_bucket => {
            emitEpilogueTiled(&b, shared_c, mat_c_ty, out_base, m_start, m_count, wg_n0, n_dim, lx, ly, wm_off, wn_off, 8, 4, acc_vars, tail_i, true);
        },
    }
    return try b.finish();
}

// 3g. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM (K_TILE=32, 19.0 KiB LDS, 1 v4u32 A + 1 align-8 v2u32 B/thread, v2f16 FMA dequant). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4(a, .f32_bucket);
}

// 3g-f16. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM writing FP16 down_bucket_f16 (K_TILE=32, 19.0 KiB LDS, subgroup-barrier wave epilogue). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f16, 5=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4F16(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4(a, .f16_bucket);
}

// 3g-atomic. 8-wave 2x4 bucketed 64x128 WMMA MoE down QK4_128 GEMM with fused weighted atomicFAddF32 scatter (K_TILE=32, 19,968 B LDS). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=bucket_tok_u32, 5=bucket_wt_f32, 6=out_f32, 7=pack(K, N). Grid=(ceil(N/128), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x128DownQk4Atomic(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x128DownQk4(a, .f32_atomic);
}
