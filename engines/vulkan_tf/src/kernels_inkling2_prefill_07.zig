//! Part 7 of 34 of kernels_inkling2_prefill.zig: emitInk2MoeWmma64x64GuSituF16K64 to buildInk2MoeWmma64x64GuSituF16K6
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const emitDequantQk4V2ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLds;
const emitDequantQk4V2ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLdsV4;
const emitSitu = @import("kernels_inkling2_prefill_01.zig").emitSitu;
const emitStoreRegV4PairToLds = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4PairToLds;
const emitTailLoad16F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16FromAddr;
const emitTailLoad16F16ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitTailLoad16F16ToLdsV4;
const emitWmmaKTileQuadLoop = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoop;
const emitWmmaKTileQuadLoopV4 = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoopV4;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const selectF32Quad = @import("kernels_inkling2_prefill_01.zig").selectF32Quad;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// Shared 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=64, 31.0 KiB f16 LDS or 27.0 KiB aliased v4u32 LDS).
pub fn emitInk2MoeWmma64x64GuSituF16K64(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const sb_stride: u32 = if (use_v4_lds) LDS_STRIDE_K64_V4 else LDS_STRIDE_K64;
    const b_up_elems: u32 = WMMA_TILE_N * sb_stride;
    const lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_a = b.declareWorkgroupArray(lds_elem_ty, WMMA_TILE_M64 * sa_stride);
    const shared_b = b.declareWorkgroupArray(lds_elem_ty, 2 * b_up_elems);
    const shared_c = if (!use_v4_lds) b.declareWorkgroupArray(tf32, 4 * 16 * 16) else 0;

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
    const n_tiles_k = b.shr32(b.uadd(k_dim, b.constU32(QK4_256_TILE_ELEMS - 1)), b.constU32(8));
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
    const reg_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_bg_hdr = b.declVar(tu32);
    const reg_bg_pay = b.declVar(tv2u32);
    const reg_bu_hdr = b.declVar(tu32);
    const reg_bu_pay = b.declVar(tv2u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const tail_pi = if (use_v4_lds) b.declVar(tu32) else 0;
    const tail_u = if (use_v4_lds) [4]u32{ b.declVar(tu32), b.declVar(tu32), b.declVar(tu32), b.declVar(tu32) } else [4]u32{ 0, 0, 0, 0 };
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    // 256 threads cooperatively load A (64x64, 2x v4u32), B_g (64x64, align-8 v2u32), and B_u (64x64, align-8 v2u32).
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(4));
    const lds_col = if (use_v4_lds) b.shl32(q_idx, b.constU32(1)) else col_off;
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), lds_col);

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
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q_idx, b.constU32(3)));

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

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K64 loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE64), k_dim));
    var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_0));
    b.storeVar(reg_a_v4[0], b.loadV4U32(a_row_base));
    b.storeVar(reg_a_v4[1], b.loadV4U32(b.addrOff(a_row_base, b.constU64(16))));
    b.elseBegin(&a0_ld_if);
    b.storeVar(reg_a_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_a_v4[1], b.constNull(tv4u32));
    b.ifEnd(a0_ld_if);

    const b0_ok = b.logicalAnd(b_gn_ok, b.uLt(col_off, k_dim));
    const b0_pay_off = b.u32ToU64(b_pay_part_off);
    const b0_u_row = b.addrOff(b_g_row_base, i_stride_bytes);
    var b0_ld_if = b.ifBegin(b0_ok);
    b.storeVar(reg_bg_hdr, b.loadU32(b_g_row_base));
    b.storeVar(reg_bg_pay, b.loadV2U32(b.addrOff(b_g_row_base, b0_pay_off)));
    b.storeVar(reg_bu_hdr, b.loadU32(b0_u_row));
    b.storeVar(reg_bu_pay, b.loadV2U32(b.addrOff(b0_u_row, b0_pay_off)));
    b.elseBegin(&b0_ld_if);
    b.storeVar(reg_bg_hdr, b.constU32(0));
    b.storeVar(reg_bg_pay, b.constNull(tv2u32));
    b.storeVar(reg_bu_hdr, b.constU32(0));
    b.storeVar(reg_bu_pay, b.constNull(tv2u32));
    b.ifEnd(b0_ld_if);

    var a0_st_if = b.ifBegin(full_k_0);
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_row_base, a_m_ok, col_off, k_dim, shared_a, lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_row_base, a_m_ok, col_off, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a0_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLdsV4(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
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

    const t_col = b.shr32(kt_next, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt_next, b.constU32(6)), b.constU32(3));
    const tile_byte_off = b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES));
    const g_tile_addr = b.addrOff(b_g_row_base, tile_byte_off);
    const u_tile_addr = b.addrOff(g_tile_addr, i_stride_bytes);
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt_next, col_off), k_dim));

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(reg_bg_hdr, b.loadU32(b.addrOff(g_tile_addr, hdr_off)));
    b.storeVar(reg_bg_pay, b.loadV2U32(b.addrOff(g_tile_addr, pay_off)));
    b.storeVar(reg_bu_hdr, b.loadU32(b.addrOff(u_tile_addr, hdr_off)));
    b.storeVar(reg_bu_pay, b.loadV2U32(b.addrOff(u_tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(reg_bg_hdr, b.constU32(0));
    b.storeVar(reg_bg_pay, b.constNull(tv2u32));
    b.storeVar(reg_bu_hdr, b.constU32(0));
    b.storeVar(reg_bu_pay, b.constNull(tv2u32));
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
    emitStoreRegV4PairToLds(&b, use_v4_lds, shared_a, lds_base, b.loadVar(reg_a_v4[0], tv4u32), b.loadVar(reg_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const a_tail_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt_next), 1));
    if (use_v4_lds) {
        emitTailLoad16F16ToLdsV4(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, col_off), k_dim, shared_a, lds_base, tail_i, tail_pi, tmp_f16, tail_u);
    } else {
        emitTailLoad16F16FromAddr(&b, a_tail_addr, a_m_ok, b.uadd(kt_next, col_off), k_dim, shared_a, lds_base, tail_i, tmp_f16);
    }
    b.ifEnd(a_st_if);

    if (use_v4_lds) {
        emitDequantQk4V2ToLdsV4(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLdsV4(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
    } else {
        emitDequantQk4V2ToLds(&b, shared_b, lds_base, b.loadVar(reg_bg_hdr, tu32), b.loadVar(reg_bg_pay, tv2u32));
        emitDequantQk4V2ToLds(&b, shared_b, b.uadd(lds_base, b.constU32(b_up_elems)), b.loadVar(reg_bu_hdr, tu32), b.loadVar(reg_bu_pay, tv2u32));
    }
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    if (use_v4_lds) {
        // 8-wave epilogue aliasing dead shared_b[0..511] (8 slots x 64 v4u32, stride=4): 256 threads each process 1 v4f32 Gate+Up quad per ri (7 epilogue WG barriers).
        const tv2f32 = b.typeV2F32();
        const tv4f32 = b.typeV4F32();
        b.workgroupBarrier();
        const c_store_ptr = b.workgroupElemPtr(shared_b, b.shl32(ly, b.constU32(6)));
        const ep_slot = b.shr32(tid, b.constU32(6));
        const ep_q = b.and32(tid, b.constU32(63));
        const ep_r = b.shr32(ep_q, b.constU32(2));
        const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
        const ep_m0 = b.uadd(b.shl32(b.shr32(ep_slot, b.constU32(1)), b.constU32(5)), ep_r);
        const ep_n0 = b.uadd(b.uadd(wg_n0, b.shl32(b.and32(ep_slot, b.constU32(1)), b.constU32(5))), ep_c);
        const u_lds_idx = b.uadd(tid, b.constU32(256));
        const i_aligned4 = b.iEqual(b.and32(i_dim, b.constU32(3)), b.constU32(0));
        const tile_dm = [4]u32{ 0, 0, 16, 16 };
        const tile_dn = [4]u32{ 0, 16, 0, 16 };

        inline for (0..4) |ri| {
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
            b.workgroupBarrier();

            const lm = if (tile_dm[ri] == 0) ep_m0 else b.uadd(ep_m0, b.constU32(tile_dm[ri]));
            const gn = if (tile_dn[ri] == 0) ep_n0 else b.uadd(ep_n0, b.constU32(tile_dn[ri]));
            const in_row = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, i_dim)));
            const g_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, tid));
            const u_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_b, u_lds_idx));
            var s_vals: [4]u32 = undefined;
            inline for (0..4) |ci| {
                s_vals[ci] = emitSitu(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)), b.compositeExtract(tf32, u_raw, @intCast(ci)));
            }
            const dst_addr = b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1);
            var if_v2 = b.ifBegin(b.logicalAnd(i_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), i_dim)));
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ s_vals[0], s_vals[1] }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ s_vals[2], s_vals[3] }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, i_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, s_vals[ci]));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_row);

            if (ri + 1 < 4) b.workgroupBarrier();
        }
    } else {
        // 2-pass 4 KiB shared_c exact F32 fused SiTU -> F16 epilogue across 4 acc tiles.
        const c_base = b.shl32(w, b.constU32(8));
        const c_store_ptr = b.workgroupElemPtr(shared_c, c_base);
        const ep_elem0 = b.uadd(b.shl32(half, b.constU32(7)), lx);
        const ep_c_base = b.uadd(c_base, ep_elem0);
        const is_half0 = b.iEqual(half, b.constU32(0));
        const is_half1 = b.iEqual(half, b.constU32(1));
        const tile_dm = [4]u32{ 0, 0, 16, 16 };
        const tile_dn = [4]u32{ 0, 16, 0, 16 };

        inline for (0..4) |ri| {
            const if_g_st = b.ifBegin(is_half0);
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_g_st);
            b.workgroupBarrier();

            var g_vals: [4]u32 = undefined;
            inline for (0..4) |si| {
                const g_idx = if (si == 0) ep_c_base else b.uadd(ep_c_base, b.constU32(@intCast(si * 32)));
                g_vals[si] = b.loadWorkgroup(shared_c, g_idx);
            }
            b.workgroupBarrier();

            const if_u_st = b.ifBegin(is_half1);
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_u_st);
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
            const g_val = selectF32Quad(&b, g_vals, s);
            const u_val = b.loadWorkgroup(shared_c, b.uadd(c_base, elem));
            const val_f16 = b.fConvert(tf16, emitSitu(&b, g_val, u_val));
            b.storeF16(b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1), val_f16);
            b.ifEnd(in_c);
            b.loopContinue(lp_ep);
            b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
            b.loopEnd(lp_ep);

            if (ri + 1 < 4) b.workgroupBarrier();
        }
    }

    return try b.finish();
}

// 3h-k64. Fused 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=64, 31.0 KiB f16 LDS, 2x v4u32 A + align-8 v2u32 B_g/B_u/thread, 16 WMMAs/K-tile, 2-pass 4 KiB shared_c exact F32 SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x64GuSituF16K64(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x64GuSituF16K64(a, false);
}

// 3h-k64-v4. Fused 8-wave 2x2 bucketed 64x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 with 128-bit v4u32 LDS stores and shared_b-aliased v2u32 SiTU epilogue (K_TILE=64, 27.0 KiB LDS, 7 epilogue WG barriers). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma64x64GuSituF16K64V4(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeWmma64x64GuSituF16K64(a, true);
}
