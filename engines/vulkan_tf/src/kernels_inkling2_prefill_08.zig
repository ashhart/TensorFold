//! Part 8 of 34 of kernels_inkling2_prefill.zig: buildInk2MoeWmma128x64GuSituF16 to buildInk2MoeWmma128x64GuSituF16K3
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K32 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32;
const LDS_STRIDE_K32_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32_V4;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const emitDequantQk4U32ToLds = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4U32ToLds;
const emitDequantQk4V2ToLdsV4 = @import("kernels_inkling2_prefill_01.zig").emitDequantQk4V2ToLdsV4;
const emitSitu = @import("kernels_inkling2_prefill_01.zig").emitSitu;
const emitStoreRegV4ToLdsF16 = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4ToLdsF16;
const emitTailLoad8F16FromAddr = @import("kernels_inkling2_prefill_01.zig").emitTailLoad8F16FromAddr;
const emitWmmaKTile32QuadGuLoop = @import("kernels_inkling2_prefill_02.zig").emitWmmaKTile32QuadGuLoop;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// 3i. Fused 8-wave 4x2 bucketed 128x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=32, 28.0 KiB LDS, software-pipelined, exact F32 SiTU). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64GuSituF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K32;
    const sb_stride: u32 = LDS_STRIDE_K32;
    const a_half_rows: u32 = WMMA_TILE_M128 / 2;
    const b_up_elems: u32 = WMMA_TILE_N * sb_stride;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_TILE_M128 * sa_stride);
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
    const g_acc = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const u_acc = [4]u32{
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
        b.declVarInit(mat_c_ty, zero_mat),
    };
    const init_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const init_bg_hdr = b.declVar(tu32);
    const init_bg_pay = b.declVar(tu32);
    const init_bu_hdr = b.declVar(tu32);
    const init_bu_pay = b.declVar(tu32);
    const next_a_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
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

    // 256 threads cooperatively load A (128x32, r_steps=2), B_g (64x32), and B_u (64x32).
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(3));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), col_off);
    const a_lds_base1 = b.uadd(lds_base, b.constU32(a_half_rows * sa_stride));
    const b_u_lds_base = b.uadd(lds_base, b.constU32(b_up_elems));

    var a_m_ok: [2]u32 = undefined;
    var a_row_bases: [2]u32 = undefined;
    const tok_tmp = b.declVar(tu32);
    inline for (0..2) |r| {
        const lr = if (r == 0) r_idx else b.uadd(r_idx, b.constU32(a_half_rows));
        a_m_ok[r] = b.uLt(lr, m_count);
        b.storeVar(tok_tmp, b.constU32(0));
        const if_tk = b.ifBegin(a_m_ok[r]);
        b.storeVar(tok_tmp, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, lr))));
        b.ifEnd(if_tk);
        a_row_bases[r] = b.addr2D(a_base, b.loadVar(tok_tmp, tu32), k_dim, col_off, 1);
    }

    const b_gn = b.uadd(wg_n0, r_idx);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const b_g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_part_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(q_idx, b.constU32(2)));

    // 4x2 wave spatial layout over 128x64: each wave computes both gate and up for its 32x32 tile.
    const wy = b.shr32(ly, b.constU32(1));
    const wx = b.and32(ly, b.constU32(1));
    const wm_off = b.shl32(wy, b.constU32(5));
    const wn_off = b.shl32(wx, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const bg0_row = b.umul(wn_off, b.constU32(sb_stride));
    const bg1_row = b.uadd(bg0_row, b.constU32(16 * sb_stride));
    const bu0_row = b.uadd(bg0_row, b.constU32(b_up_elems));
    const bu1_row = b.uadd(bg1_row, b.constU32(b_up_elems));

    // Prologue: load and unpack kt = 0 into LDS before entering the software-pipelined K-loop.
    const full_k_0 = b.logicalAnd(k_aligned8, b.uLe(b.constU32(WMMA_K_TILE), k_dim));
    inline for (0..2) |r| {
        var a0_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_0));
        b.storeVar(init_a_v4[r], b.loadV4U32(a_row_bases[r]));
        b.elseBegin(&a0_ld_if);
        b.storeVar(init_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a0_ld_if);
    }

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
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(init_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base1, b.loadVar(init_a_v4[1], tv4u32));
    b.elseBegin(&a0_st_if);
    emitTailLoad8F16FromAddr(&b, a_row_bases[0], a_m_ok[0], col_off, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, a_row_bases[1], a_m_ok[1], col_off, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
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
    inline for (0..2) |r| {
        var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok[r], full_k_next));
        b.storeVar(next_a_v4[r], b.loadV4U32(b.addrOff(a_row_bases[r], kt_next_bytes)));
        b.elseBegin(&a_ld_if);
        b.storeVar(next_a_v4[r], b.constNull(tv4u32));
        b.ifEnd(a_ld_if);
    }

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

    emitWmmaKTile32QuadGuLoop(&b, shared_a, shared_b, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, bg0_row, bg1_row, bu0_row, bu1_row, sa_stride, sb_stride, g_acc, u_acc, tail_i);

    const if_unp = b.ifBegin(has_next);
    b.workgroupBarrier();
    var a_st_if = b.ifBegin(full_k_next);
    emitStoreRegV4ToLdsF16(&b, shared_a, lds_base, b.loadVar(next_a_v4[0], tv4u32));
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base1, b.loadVar(next_a_v4[1], tv4u32));
    b.elseBegin(&a_st_if);
    const kt_tl_bytes = b.shlU64(b.u32ToU64(kt_next), 1);
    const a_gk0 = b.uadd(kt_next, col_off);
    emitTailLoad8F16FromAddr(&b, b.addrOff(a_row_bases[0], kt_tl_bytes), a_m_ok[0], a_gk0, k_dim, shared_a, lds_base, tail_i, tmp_f16);
    emitTailLoad8F16FromAddr(&b, b.addrOff(a_row_bases[1], kt_tl_bytes), a_m_ok[1], a_gk0, k_dim, shared_a, a_lds_base1, tail_i, tmp_f16);
    b.ifEnd(a_st_if);
    emitDequantQk4U32ToLds(&b, shared_b, lds_base, b.loadVar(next_bg_hdr, tu32), b.loadVar(next_bg_pay, tu32));
    emitDequantQk4U32ToLds(&b, shared_b, b_u_lds_base, b.loadVar(next_bu_hdr, tu32), b.loadVar(next_bu_pay, tu32));
    b.workgroupBarrier();
    b.ifEnd(if_unp);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    // Exact F32 SiTU -> F16 epilogue using wave-private shared_c[ly << 8] and subgroup barriers.
    const c_wave_base = b.shl32(ly, b.constU32(8));
    const c_wave_ptr = b.workgroupElemPtr(shared_c, c_wave_base);
    const c_lane_base = b.uadd(c_wave_base, lx);
    const lane_row0 = b.shr32(lx, b.constU32(4));
    const lane_col = b.and32(lx, b.constU32(15));
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ri| {
        b.coopMatStore(c_wave_ptr, b.loadVar(g_acc[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        var g_vals: [8]u32 = undefined;
        inline for (0..8) |s| {
            const c_idx = if (s == 0) c_lane_base else b.uadd(c_lane_base, b.constU32(@intCast(s * 32)));
            g_vals[s] = b.loadWorkgroup(shared_c, c_idx);
        }
        b.subgroupBarrier();

        b.coopMatStore(c_wave_ptr, b.loadVar(u_acc[ri], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ri] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ri]));
        const lm0 = b.uadd(base_lm, lane_row0);
        const base_n = if (tile_dn[ri] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ri]));
        const gn = b.uadd(base_n, lane_col);
        const gn_ok = b.uLt(gn, i_dim);

        inline for (0..8) |s| {
            const lm = if (s == 0) lm0 else b.uadd(lm0, b.constU32(@intCast(s * 2)));
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const c_idx = if (s == 0) c_lane_base else b.uadd(c_lane_base, b.constU32(@intCast(s * 32)));
            const u_val = b.loadWorkgroup(shared_c, c_idx);
            const val_f16 = b.fConvert(tf16, emitSitu(&b, g_vals[s], u_val));
            b.storeF16(b.addr2D(out_base, b.uadd(m_start, lm), i_dim, gn, 1), val_f16);
            b.ifEnd(in_c);
        }

        if (ri + 1 < 4) b.subgroupBarrier();
    }

    return try b.finish();
}

pub fn emitWmmaKTile32V4_2x4(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row_v4: u32,
    a1_row_v4: u32,
    b0_row_v4: u32,
    wm_off: u32,
    m_count: u32,
    comptime sa_stride_v4: u32,
    comptime sb_stride_v4: u32,
    acc_vars: [8]u32,
    ma1_v: u32,
) void {
    const has_m0 = b.uLt(wm_off, m_count);
    const has_m1 = b.uLt(b.uadd(wm_off, b.constU32(16)), m_count);
    const if_m0 = b.ifBegin(has_m0);
    inline for (0..2) |ki| {
        const k_v4: u32 = @intCast(ki * 2);
        const a0_idx = if (k_v4 == 0) a0_row_v4 else b.uadd(a0_row_v4, b.constU32(k_v4));
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a0_idx), b.constU32(sa_stride_v4), spv.CoopMatLayout.row_major);
        const if_ld1 = b.ifBegin(has_m1);
        const a1_idx = if (k_v4 == 0) a1_row_v4 else b.uadd(a1_row_v4, b.constU32(k_v4));
        b.storeVar(ma1_v, b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a1_idx), b.constU32(sa_stride_v4), spv.CoopMatLayout.row_major));
        b.ifEnd(if_ld1);
        inline for (0..4) |bn| {
            const b_off: u32 = @intCast(bn * 16 * sb_stride_v4 + k_v4);
            const b_idx = if (b_off == 0) b0_row_v4 else b.uadd(b0_row_v4, b.constU32(b_off));
            const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride_v4), spv.CoopMatLayout.col_major);
            b.storeVar(acc_vars[bn], b.coopMatMulAdd(mat_c_ty, ma0, mb, b.loadVar(acc_vars[bn], mat_c_ty), spv.CoopMatOperands.none));
            const if_m1 = b.ifBegin(has_m1);
            b.storeVar(acc_vars[4 + bn], b.coopMatMulAdd(mat_c_ty, b.loadVar(ma1_v, mat_a_ty), mb, b.loadVar(acc_vars[4 + bn], mat_c_ty), spv.CoopMatOperands.none));
            b.ifEnd(if_m1);
        }
    }
    b.ifEnd(if_m0);
}

pub fn emitPrefetch8F16V4(
    b: *Builder,
    row_base: u32,
    kt: u32,
    a_col: u32,
    k_dim: u32,
    row_ok: u32,
    full_k: u32,
    dst_v4_var: u32,
    tmp_f16: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    const tv4u32 = b.typeV4U32();
    const addr = b.addrOff(row_base, b.shlU64(b.u32ToU64(kt), 1));
    var if_fast = b.ifBegin(full_k);
    var if_ok = b.ifBegin(row_ok);
    b.storeVar(dst_v4_var, b.loadV4U32(addr));
    b.elseBegin(&if_ok);
    b.storeVar(dst_v4_var, b.constNull(tv4u32));
    b.ifEnd(if_ok);
    b.elseBegin(&if_fast);
    const col0 = b.uadd(kt, a_col);
    var words: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const off0: u32 = @intCast(pi * 2);
        const off1: u32 = off0 + 1;
        b.storeVar(tmp_f16, b.constF16Bits(0));
        const ok0 = b.ifBegin(b.logicalAnd(row_ok, b.uLt(b.uadd(col0, b.constU32(off0)), k_dim)));
        b.storeVar(tmp_f16, b.loadF16(b.addrF16(addr, b.constU32(off0))));
        b.ifEnd(ok0);
        const f0 = b.loadVar(tmp_f16, tf16);
        b.storeVar(tmp_f16, b.constF16Bits(0));
        const ok1 = b.ifBegin(b.logicalAnd(row_ok, b.uLt(b.uadd(col0, b.constU32(off1)), k_dim)));
        b.storeVar(tmp_f16, b.loadF16(b.addrF16(addr, b.constU32(off1))));
        b.ifEnd(ok1);
        const f1 = b.loadVar(tmp_f16, tf16);
        words[pi] = b.bitcast(tu32, b.compositeConstruct(tv2f16, &.{ f0, f1 }));
    }
    b.storeVar(dst_v4_var, b.compositeConstruct(tv4u32, &words));
    b.ifEnd(if_fast);
}

pub fn emitPrefetchQk4Tile(
    b: *Builder,
    b_row_base: u32,
    b_pay_part: u32,
    b_col: u32,
    b_gn_ok: u32,
    kt: u32,
    k_dim: u32,
    comptime is_qk4_256: bool,
    b_hdr_v: u32,
    b_pay_v: u32,
) void {
    const tv2u32 = b.typeV2U32();
    const t_col = b.shr32(kt, b.constU32(if (is_qk4_256) 8 else 7));
    const sub64 = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(if (is_qk4_256) 3 else 1));
    const sub32_grp = b.and32(b.shr32(kt, b.constU32(5)), b.constU32(if (is_qk4_256) 7 else 3));
    const tile_bytes: u64 = if (is_qk4_256) QK4_256_TILE_BYTES else QK4_128_TILE_BYTES;
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(tile_bytes)));
    const hdr_off = b.u32ToU64(b.shl32(sub64, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_part, b.shl32(sub32_grp, b.constU32(4))));
    var if_b = b.ifBegin(b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt, b_col), k_dim)));
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_pay_v, b.loadV2U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&if_b);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_pay_v, b.constNull(tv2u32));
    b.ifEnd(if_b);
}

// 3j. Wave 25 8-wave 2-CTA/CU 128x64 WMMA MoE Gate+Up+SiTU->F16 QK4_256 (K_TILE=32, 20.0 KiB v4u32 LDS, <=96 VGPRs, m_count fragment skip, shared_b-aliased v2u32 SiTU epilogue). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=act_bucket_f16, 6=pack(K, I). Grid=(ceil(I/64), max_tiles, 1), local=(32, 8, 1).
pub fn buildInk2MoeWmma128x64GuSituF16K32V4(a: std.mem.Allocator) ![]u32 {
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
    const shared_b = b.declareWorkgroupArray(tv4u32, 2 * WMMA_TILE_N * sb_stride);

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

    // 256 threads load A (128x32 FP16 = 2 v4u32/thread) and B (64 gate + 64 up x 32 QK4_256 = 1 v2u32/thread).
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

    const b_row = b.shr32(tid, b.constU32(1));
    const b_is_up = b.shr32(b_row, b.constU32(6));
    const b_ln = b.and32(b_row, b.constU32(63));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(4));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, i_dim);
    const b_half_byte = b.select(b.typeU64(), b.iEqual(b_is_up, b.constU32(0)), b.constU64(0), i_stride_bytes);
    const b_row_base = b.addrOff(exp_base, b.addU64(b_half_byte, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes)));
    const b_lds = b.uadd(b.umul(b_row, b.constU32(sb_stride)), b.shl32(b_half, b.constU32(1)));
    const b_pay_part = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(3)));

    // Waves 0..3 own Gate (shared_b rows 0..63), waves 4..7 own Up (shared_b rows 64..127); wy=ly&3 owns 32 M-rows x 64 N-cols.
    const half = b.shr32(ly, b.constU32(2));
    const wy = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(wy, b.constU32(5));
    const a0_row_v4 = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row_v4 = b.uadd(a0_row_v4, b.constU32(16 * sa_stride));
    const b0_row_v4 = b.umul(b.shl32(half, b.constU32(6)), b.constU32(sb_stride));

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

    // Epilogue aliasing dead shared_b[0..511] (8 waves x 64 v4u32, stride=4): 256 threads compute exact F32 SiTU -> v2u32 FP16.
    const c_store_ptr = b.workgroupElemPtr(shared_b, b.shl32(ly, b.constU32(6)));
    const ep_wy = b.shr32(tid, b.constU32(6));
    const ep_q = b.and32(tid, b.constU32(63));
    const ep_r = b.shr32(ep_q, b.constU32(2));
    const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
    const ep_m0 = b.uadd(b.shl32(ep_wy, b.constU32(5)), ep_r);
    const ep_n0 = b.uadd(wg_n0, ep_c);
    const u_lds_idx = b.uadd(tid, b.constU32(256));
    const i_aligned4 = b.iEqual(b.and32(i_dim, b.constU32(3)), b.constU32(0));
    const tile_dm = [8]u32{ 0, 0, 0, 0, 16, 16, 16, 16 };
    const tile_dn = [8]u32{ 0, 16, 32, 48, 0, 16, 32, 48 };

    inline for (0..8) |ri| {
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

        if (ri + 1 < 8) b.workgroupBarrier();
    }

    return try b.finish();
}
