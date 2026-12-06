//! Part 12 of 34 of kernels_inkling2_prefill.zig: buildInk2LoopCtrlUpBlendWmmaK64V4 to emitWave5AccumDownStride.
const spv = @import("spv.zig");
const Builder = spv.Builder;
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const LOOP_CTRL_GATE_RANK = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_GATE_RANK;
const LOOP_CTRL_OUT_F16_BIT = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_OUT_F16_BIT;
const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
const MOE_BUCKET_GEMV_TILE_M = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const dotF32Word = @import("kernels_inkling2_prefill_01.zig").dotF32Word;
const dotV4F32Pair = @import("kernels_inkling2_prefill_01.zig").dotV4F32Pair;
const emitSafeTanh = @import("kernels_inkling2_prefill_01.zig").emitSafeTanh;
const emitStoreRegV4PairToLds = @import("kernels_inkling2_prefill_01.zig").emitStoreRegV4PairToLds;
const emitWmmaKTileQuadLoopV4 = @import("kernels_inkling2_prefill_01.zig").emitWmmaKTileQuadLoopV4;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// 4b-k64-v4. Single-shot 8-wave 2x2 64x64 hardware WMMA LoopCtrl up-projection + bank blend (K_TILE=64, 28160 B aliased v4u32 LDS, 6 ds_store_b128, 0 K-loop, 8-wave shared_w-aliased 128-bit v4f32 or optional 64-bit FP16 v2u32 epilogue via LOOP_CTRL_OUT_F16_BIT with 7 epilogue barriers). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=zeta_f16 [rows, 64], 5=forget_f16 [H, 64], 6=gain_f16 [H, 64], 7=out_f32_or_f16 [rows, H], 8=pack(rows, H | out_f16_bit). Grid=(ceil(H/64), ceil(rows/64), 1), local=(32, 8, 1).
pub fn buildInk2LoopCtrlUpBlendWmmaK64V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K64_V4;
    const sb_stride: u32 = LDS_STRIDE_K64_V4;
    const w_half_elems: u32 = LOOP_CTRL_WMMA_TILE_N * sb_stride;
    const shared_z = b.declareWorkgroupArray(tv4u32, LOOP_CTRL_WMMA_TILE_M * sa_stride);
    const shared_w = b.declareWorkgroupArray(tv4u32, 2 * w_half_elems);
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
    const raw_h = b.loadSlotU32Hi(8);
    const out_is_f16 = b.iNotEqual(b.and32(raw_h, b.constU32(LOOP_CTRL_OUT_F16_BIT)), b.constU32(0));
    const h_dim = b.and32(raw_h, b.constU32(0x7FFF_FFFF));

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
    const reg_z_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_f_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_g_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const tail_i = b.declVar(tu32);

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

    // Single-shot cooperative load of Z (64x64), forget (64x64), and gain (64x64) via 6 align-16 v4u32 loads and 6 ds_store_b128 writes.
    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(4));
    const lds_col = b.shl32(q_idx, b.constU32(1));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), lds_col);
    const wg_lds_base = b.uadd(lds_base, b.constU32(w_half_elems));

    const z_gm = b.uadd(wg_m0, r_idx);
    const z_gm_ok = b.uLt(z_gm, rows);
    const z_row_base = b.addr2D(zeta_base, z_gm, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    const w_gn = b.uadd(wg_n0, r_idx);
    const w_gn_ok = b.uLt(w_gn, h_dim);
    const f_row_base = b.addr2D(forget_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
    const g_row_base = b.addr2D(gain_base, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);

    var z_if = b.ifBegin(z_gm_ok);
    b.storeVar(reg_z_v4[0], b.loadV4U32(z_row_base));
    b.storeVar(reg_z_v4[1], b.loadV4U32(b.addrOff(z_row_base, b.constU64(16))));
    b.elseBegin(&z_if);
    b.storeVar(reg_z_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_z_v4[1], b.constNull(tv4u32));
    b.ifEnd(z_if);

    var w_if = b.ifBegin(w_gn_ok);
    b.storeVar(reg_f_v4[0], b.loadV4U32(f_row_base));
    b.storeVar(reg_f_v4[1], b.loadV4U32(b.addrOff(f_row_base, b.constU64(16))));
    b.storeVar(reg_g_v4[0], b.loadV4U32(g_row_base));
    b.storeVar(reg_g_v4[1], b.loadV4U32(b.addrOff(g_row_base, b.constU64(16))));
    b.elseBegin(&w_if);
    b.storeVar(reg_f_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_f_v4[1], b.constNull(tv4u32));
    b.storeVar(reg_g_v4[0], b.constNull(tv4u32));
    b.storeVar(reg_g_v4[1], b.constNull(tv4u32));
    b.ifEnd(w_if);

    emitStoreRegV4PairToLds(&b, true, shared_z, lds_base, b.loadVar(reg_z_v4[0], tv4u32), b.loadVar(reg_z_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, true, shared_w, lds_base, b.loadVar(reg_f_v4[0], tv4u32), b.loadVar(reg_f_v4[1], tv4u32));
    emitStoreRegV4PairToLds(&b, true, shared_w, wg_lds_base, b.loadVar(reg_g_v4[0], tv4u32), b.loadVar(reg_g_v4[1], tv4u32));
    b.workgroupBarrier();

    // Waves 0..3 accumulate forget (shared_w rows 0..63); waves 4..7 accumulate gain (shared_w rows 64..127) in one K64 pass.
    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const w_half = b.shr32(w, b.constU32(1));
    const w_col = b.and32(w, b.constU32(1));
    const wm_off = b.shl32(w_half, b.constU32(5));
    const wn_off = b.shl32(w_col, b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const w_half_off = b.umul(half, b.constU32(w_half_elems));
    const b0_row = b.uadd(w_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    emitWmmaKTileQuadLoopV4(&b, shared_z, shared_w, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
    b.workgroupBarrier();

    // 8-wave epilogue aliasing dead shared_w[0..511] (8 slots x 64 v4u32, stride=4): 256 threads each process 1 v4f32 quad per ri.
    const c_store_ptr = b.workgroupElemPtr(shared_w, b.shl32(ly, b.constU32(6)));
    const ep_slot = b.shr32(tid, b.constU32(6));
    const ep_q = b.and32(tid, b.constU32(63));
    const ep_r = b.shr32(ep_q, b.constU32(2));
    const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
    const ep_m0 = b.uadd(b.shl32(b.shr32(ep_slot, b.constU32(1)), b.constU32(5)), ep_r);
    const ep_n0 = b.uadd(b.uadd(wg_n0, b.shl32(b.and32(ep_slot, b.constU32(1)), b.constU32(5))), ep_c);
    const g_lds_idx = b.uadd(tid, b.constU32(256));
    const h_aligned4 = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..4) |ri| {
        b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const lm = if (tile_dm[ri] == 0) ep_m0 else b.uadd(ep_m0, b.constU32(tile_dm[ri]));
        const gm = b.uadd(wg_m0, lm);
        const gn = if (tile_dn[ri] == 0) ep_n0 else b.uadd(ep_n0, b.constU32(tile_dn[ri]));
        const in_row = b.ifBegin(b.logicalAnd(b.uLt(gm, rows), b.uLt(gn, h_dim)));
        const f_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, tid));
        const g_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, g_lds_idx));
        const c0_r = b.loadWorkgroup(shared_c0, lm);
        const c1_r = b.loadWorkgroup(shared_c1, lm);
        const elem_idx = b.addU64(b.mulU64(b.u32ToU64(gm), b.u32ToU64(h_dim)), b.u32ToU64(gn));

        var if_v4 = b.ifBegin(b.logicalAnd(h_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), h_dim)));
        const elem_off = b.shlU64(elem_idx, 2);
        const h_v4 = b.loadV4F32(b.addrOff(h_base, elem_off));
        const b0_v4 = b.loadV4F32(b.addrOff(b0_base, elem_off));
        const b1_v4 = b.loadV4F32(b.addrOff(b1_base, elem_off));
        var y_elems: [4]u32 = undefined;
        inline for (0..4) |ci| {
            const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
            const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
            const hv = b.compositeExtract(tf32, h_v4, @intCast(ci));
            const b0v = b.compositeExtract(tf32, b0_v4, @intCast(ci));
            const b1v = b.compositeExtract(tf32, b1_v4, @intCast(ci));
            const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
            y_elems[ci] = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
        }
        var if_out_f16 = b.ifBegin(out_is_f16);
        const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[0], y_elems[1] }));
        const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[2], y_elems[3] }));
        b.storeV2U32(b.addrOff(out_base, b.shlU64(elem_idx, 1)), b.compositeConstruct(tv2u32, &.{ p0, p1 }));
        b.elseBegin(&if_out_f16);
        b.storeV4F32(b.addrOff(out_base, b.shlU64(elem_idx, 2)), b.compositeConstruct(tv4f32, &y_elems));
        b.ifEnd(if_out_f16);
        b.elseBegin(&if_v4);
        inline for (0..4) |ci| {
            const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
            const in_c = b.ifBegin(b.uLt(gnc, h_dim));
            const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
            const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
            const elem_idx_s = if (ci == 0) elem_idx else b.addU64(elem_idx, b.constU64(@intCast(ci)));
            const off_c = b.shlU64(elem_idx_s, 2);
            const hv = b.loadF32(b.addrOff(h_base, off_c));
            const b0v = b.loadF32(b.addrOff(b0_base, off_c));
            const b1v = b.loadF32(b.addrOff(b1_base, off_c));
            const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
            const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
            var if_out_f16_s = b.ifBegin(out_is_f16);
            b.storeF16(b.addrOff(out_base, b.shlU64(elem_idx_s, 1)), b.fConvert(tf16, yv));
            b.elseBegin(&if_out_f16_s);
            b.storeF32(b.addrOff(out_base, off_c), yv);
            b.ifEnd(if_out_f16_s);
            b.ifEnd(in_c);
        }
        b.ifEnd(if_v4);
        b.ifEnd(in_row);

        if (ri + 1 < 4) b.workgroupBarrier();
    }

    return try b.finish();
}

// 4c-qkv-k64-v4. Fused 3-role QKV 8-wave 2x2 64x64 hardware WMMA LoopCtrl up-projection + bank blend caching b0/b1 in VGPRs across Q/K/V (K_TILE=64, 28160 B aliased v4u32 LDS, 20 v4f32 loads vs 36, optional 64-bit FP16 v2u32 output via LOOP_CTRL_OUT_F16_BIT). Slots: 0=h_base (ar_q), 1=b0_base, 2=b1_base, 3=msg_w_q_base, 4=zeta_q_base, 5=forget_0, 6=forget_1, 7=forget_2, 8=gain_0, 9=gain_1, 10=gain_2, 11=y0_base, 12=pack(rows, H | out_f16_bit), 13=pack(is_global, 0). Grid=(ceil(H/64), ceil(rows/64), 1), local=(32, 8, 1).
pub fn buildInk2LoopCtrlUpBlendQkvWmmaK64V4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = LDS_STRIDE_K64_V4;
    const sb_stride: u32 = LDS_STRIDE_K64_V4;
    const w_half_elems: u32 = LOOP_CTRL_WMMA_TILE_N * sb_stride;
    const shared_z = b.declareWorkgroupArray(tv4u32, LOOP_CTRL_WMMA_TILE_M * sa_stride);
    const shared_w = b.declareWorkgroupArray(tv4u32, 2 * w_half_elems);
    const shared_c0 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);
    const shared_c1 = b.declareWorkgroupArray(tf32, LOOP_CTRL_WMMA_TILE_M);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const h_base = b.loadSlot(0);
    const b0_base = b.loadSlot(1);
    const b1_base = b.loadSlot(2);
    const msg_w_q_base = b.loadSlot(3);
    const zeta_q_base = b.loadSlot(4);
    const y0_base = b.loadSlot(11);
    const rows = b.loadSlotU32Lo(12);
    const raw_h = b.loadSlotU32Hi(12);
    const out_is_f16 = b.iNotEqual(b.and32(raw_h, b.constU32(LOOP_CTRL_OUT_F16_BIT)), b.constU32(0));
    const h_dim = b.and32(raw_h, b.constU32(0x7FFF_FFFF));
    const is_global = b.iNotEqual(b.and32(b.loadSlotU32Lo(13), b.constU32(1)), b.constU32(0));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_n0, h_dim), b.uGe(wg_m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const row_h_elems = b.mulU64(b.u32ToU64(rows), b.u32ToU64(h_dim));
    const out_role_f32_bytes = b.shlU64(row_h_elems, 2);
    const out_role_f16_bytes = b.shlU64(row_h_elems, 1);
    const out_role_bytes = b.select(tu64, out_is_f16, out_role_f16_bytes, out_role_f32_bytes);
    const h_role_stride = b.select(tu64, is_global, out_role_f32_bytes, b.constU64(0));
    const msg_w_stride = b.shlU64(b.u32ToU64(rows), 3);
    const zeta_stride = b.shlU64(b.u32ToU64(rows), 7);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc_vars = [4]u32{ b.declVar(mat_c_ty), b.declVar(mat_c_ty), b.declVar(mat_c_ty), b.declVar(mat_c_ty) };
    const reg_z_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_f_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const reg_g_v4 = [2]u32{ b.declVar(tv4u32), b.declVar(tv4u32) };
    const b0_cache = [4]u32{ b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32) };
    const b1_cache = [4]u32{ b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32), b.declVar(tv4f32) };
    const tail_i = b.declVar(tu32);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const is_c_thr = b.uLt(tid, b.constU32(LOOP_CTRL_WMMA_TILE_M));
    const c_row = b.uadd(wg_m0, tid);
    const c_row_ok = b.uLt(c_row, rows);
    const mw_idx = b.shl32(c_row, b.constU32(1));

    const r_idx = b.shr32(tid, b.constU32(2));
    const q_idx = b.and32(tid, b.constU32(3));
    const col_off = b.shl32(q_idx, b.constU32(4));
    const lds_col = b.shl32(q_idx, b.constU32(1));
    const lds_base = b.uadd(b.umul(r_idx, b.constU32(sa_stride)), lds_col);
    const wg_lds_base = b.uadd(lds_base, b.constU32(w_half_elems));

    const z_gm = b.uadd(wg_m0, r_idx);
    const z_gm_ok = b.uLt(z_gm, rows);
    const w_gn = b.uadd(wg_n0, r_idx);
    const w_gn_ok = b.uLt(w_gn, h_dim);

    const half = b.shr32(ly, b.constU32(2));
    const w = b.and32(ly, b.constU32(3));
    const wm_off = b.shl32(b.shr32(w, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(w, b.constU32(1)), b.constU32(5));
    const a0_row = b.umul(wm_off, b.constU32(sa_stride));
    const a1_row = b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_stride));
    const w_half_off = b.umul(half, b.constU32(w_half_elems));
    const b0_row = b.uadd(w_half_off, b.umul(wn_off, b.constU32(sb_stride)));
    const b1_row = b.uadd(b0_row, b.constU32(16 * sb_stride));

    const c_store_ptr = b.workgroupElemPtr(shared_w, b.shl32(ly, b.constU32(6)));
    const ep_slot = b.shr32(tid, b.constU32(6));
    const ep_q = b.and32(tid, b.constU32(63));
    const ep_r = b.shr32(ep_q, b.constU32(2));
    const ep_c = b.shl32(b.and32(ep_q, b.constU32(3)), b.constU32(2));
    const ep_m0 = b.uadd(b.shl32(b.shr32(ep_slot, b.constU32(1)), b.constU32(5)), ep_r);
    const ep_n0 = b.uadd(b.uadd(wg_n0, b.shl32(b.and32(ep_slot, b.constU32(1)), b.constU32(5))), ep_c);
    const g_lds_idx = b.uadd(tid, b.constU32(256));
    const h_aligned4 = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    inline for (0..3) |role| {
        const msg_w_role = switch (role) {
            0 => msg_w_q_base,
            1 => b.addU64(msg_w_q_base, msg_w_stride),
            2 => b.addU64(msg_w_q_base, b.shlU64(msg_w_stride, 1)),
            else => unreachable,
        };
        const zeta_role = switch (role) {
            0 => zeta_q_base,
            1 => b.addU64(zeta_q_base, zeta_stride),
            2 => b.addU64(zeta_q_base, b.shlU64(zeta_stride, 1)),
            else => unreachable,
        };
        const forget_role = b.loadSlot(@intCast(5 + role));
        const gain_role = b.loadSlot(@intCast(8 + role));

        const if_c = b.ifBegin(is_c_thr);
        var if_cr = b.ifBegin(c_row_ok);
        b.storeWorkgroup(shared_c0, tid, b.loadF32(b.addrF32(msg_w_role, mw_idx)));
        b.storeWorkgroup(shared_c1, tid, b.loadF32(b.addrF32(msg_w_role, b.uadd(mw_idx, b.constU32(1)))));
        b.elseBegin(&if_cr);
        b.storeWorkgroup(shared_c0, tid, b.constF32(0.0));
        b.storeWorkgroup(shared_c1, tid, b.constF32(0.0));
        b.ifEnd(if_cr);
        b.ifEnd(if_c);

        const z_row_base = b.addr2D(zeta_role, z_gm, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
        var z_if = b.ifBegin(z_gm_ok);
        b.storeVar(reg_z_v4[0], b.loadV4U32(z_row_base));
        b.storeVar(reg_z_v4[1], b.loadV4U32(b.addrOff(z_row_base, b.constU64(16))));
        b.elseBegin(&z_if);
        b.storeVar(reg_z_v4[0], b.constNull(tv4u32));
        b.storeVar(reg_z_v4[1], b.constNull(tv4u32));
        b.ifEnd(z_if);

        const f_row_base = b.addr2D(forget_role, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
        const g_row_base = b.addr2D(gain_role, w_gn, b.constU32(LOOP_CTRL_GATE_RANK), col_off, 1);
        var w_if = b.ifBegin(w_gn_ok);
        b.storeVar(reg_f_v4[0], b.loadV4U32(f_row_base));
        b.storeVar(reg_f_v4[1], b.loadV4U32(b.addrOff(f_row_base, b.constU64(16))));
        b.storeVar(reg_g_v4[0], b.loadV4U32(g_row_base));
        b.storeVar(reg_g_v4[1], b.loadV4U32(b.addrOff(g_row_base, b.constU64(16))));
        b.elseBegin(&w_if);
        b.storeVar(reg_f_v4[0], b.constNull(tv4u32));
        b.storeVar(reg_f_v4[1], b.constNull(tv4u32));
        b.storeVar(reg_g_v4[0], b.constNull(tv4u32));
        b.storeVar(reg_g_v4[1], b.constNull(tv4u32));
        b.ifEnd(w_if);

        emitStoreRegV4PairToLds(&b, true, shared_z, lds_base, b.loadVar(reg_z_v4[0], tv4u32), b.loadVar(reg_z_v4[1], tv4u32));
        emitStoreRegV4PairToLds(&b, true, shared_w, lds_base, b.loadVar(reg_f_v4[0], tv4u32), b.loadVar(reg_f_v4[1], tv4u32));
        emitStoreRegV4PairToLds(&b, true, shared_w, wg_lds_base, b.loadVar(reg_g_v4[0], tv4u32), b.loadVar(reg_g_v4[1], tv4u32));
        b.workgroupBarrier();

        inline for (0..4) |ai| {
            b.storeVar(acc_vars[ai], zero_mat);
        }
        emitWmmaKTileQuadLoopV4(&b, shared_z, shared_w, mat_a_ty, mat_b_ty, mat_c_ty, a0_row, a1_row, b0_row, b1_row, sa_stride, sb_stride, WMMA_K_TILE64 / 8, acc_vars, tail_i);
        b.workgroupBarrier();

        const h_role = switch (role) {
            0 => h_base,
            1 => b.addrOff(h_base, h_role_stride),
            2 => b.addrOff(h_base, b.shlU64(h_role_stride, 1)),
            else => unreachable,
        };
        const out_role_base = switch (role) {
            0 => y0_base,
            1 => b.addrOff(y0_base, out_role_bytes),
            2 => b.addrOff(y0_base, b.shlU64(out_role_bytes, 1)),
            else => unreachable,
        };

        inline for (0..4) |ri| {
            b.coopMatStore(c_store_ptr, b.loadVar(acc_vars[ri], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
            b.workgroupBarrier();

            const lm = if (tile_dm[ri] == 0) ep_m0 else b.uadd(ep_m0, b.constU32(tile_dm[ri]));
            const gm = b.uadd(wg_m0, lm);
            const gn = if (tile_dn[ri] == 0) ep_n0 else b.uadd(ep_n0, b.constU32(tile_dn[ri]));
            const in_row = b.ifBegin(b.logicalAnd(b.uLt(gm, rows), b.uLt(gn, h_dim)));
            const f_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, tid));
            const g_raw = b.bitcast(tv4f32, b.loadWorkgroup(shared_w, g_lds_idx));
            const c0_r = b.loadWorkgroup(shared_c0, lm);
            const c1_r = b.loadWorkgroup(shared_c1, lm);
            const elem_idx = b.addU64(b.mulU64(b.u32ToU64(gm), b.u32ToU64(h_dim)), b.u32ToU64(gn));

            var if_v4 = b.ifBegin(b.logicalAnd(h_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), h_dim)));
            const elem_off = b.shlU64(elem_idx, 2);
            const h_v4 = b.loadV4F32(b.addrOff(h_role, elem_off));
            const b0_v4 = if (role == 0) blk: {
                const v = b.loadV4F32(b.addrOff(b0_base, elem_off));
                b.storeVar(b0_cache[ri], v);
                break :blk v;
            } else b.loadVar(b0_cache[ri], tv4f32);
            const b1_v4 = if (role == 0) blk: {
                const v = b.loadV4F32(b.addrOff(b1_base, elem_off));
                b.storeVar(b1_cache[ri], v);
                break :blk v;
            } else b.loadVar(b1_cache[ri], tv4f32);
            var y_elems: [4]u32 = undefined;
            inline for (0..4) |ci| {
                const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
                const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
                const hv = b.compositeExtract(tf32, h_v4, @intCast(ci));
                const b0v = b.compositeExtract(tf32, b0_v4, @intCast(ci));
                const b1v = b.compositeExtract(tf32, b1_v4, @intCast(ci));
                const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
                y_elems[ci] = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
            }
            var if_out_f16 = b.ifBegin(out_is_f16);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[0], y_elems[1] }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ y_elems[2], y_elems[3] }));
            b.storeV2U32(b.addrOff(out_role_base, b.shlU64(elem_idx, 1)), b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_out_f16);
            b.storeV4F32(b.addrOff(out_role_base, b.shlU64(elem_idx, 2)), b.compositeConstruct(tv4f32, &y_elems));
            b.ifEnd(if_out_f16);
            b.elseBegin(&if_v4);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_c = b.ifBegin(b.uLt(gnc, h_dim));
                const fv = emitSafeTanh(&b, b.compositeExtract(tf32, f_raw, @intCast(ci)));
                const gv = emitSafeTanh(&b, b.compositeExtract(tf32, g_raw, @intCast(ci)));
                const elem_idx_s = if (ci == 0) elem_idx else b.addU64(elem_idx, b.constU64(@intCast(ci)));
                const off_c = b.shlU64(elem_idx_s, 2);
                const hv = b.loadF32(b.addrOff(h_role, off_c));
                const b0v = b.loadF32(b.addrOff(b0_base, off_c));
                const b1v = b.loadF32(b.addrOff(b1_base, off_c));
                const mv = b.fma(c0_r, b0v, b.fmul(c1_r, b1v));
                const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
                var if_out_f16_s = b.ifBegin(out_is_f16);
                b.storeF16(b.addrOff(out_role_base, b.shlU64(elem_idx_s, 1)), b.fConvert(tf16, yv));
                b.elseBegin(&if_out_f16_s);
                b.storeF32(b.addrOff(out_role_base, off_c), yv);
                b.ifEnd(if_out_f16_s);
                b.ifEnd(in_c);
            }
            b.ifEnd(if_v4);
            b.ifEnd(in_row);

            if (ri + 1 < 4) b.workgroupBarrier();
        }
        if (role + 1 < 3) b.workgroupBarrier();
    }

    return try b.finish();
}

pub fn selectAcc8(b: *Builder, ty: u32, acc: [MOE_BUCKET_GEMV_TILE_M]u32, lm: u32) u32 {
    const a01 = b.select(ty, b.iEqual(lm, b.constU32(0)), b.loadVar(acc[0], ty), b.loadVar(acc[1], ty));
    const a23 = b.select(ty, b.iEqual(lm, b.constU32(2)), b.loadVar(acc[2], ty), b.loadVar(acc[3], ty));
    const a45 = b.select(ty, b.iEqual(lm, b.constU32(4)), b.loadVar(acc[4], ty), b.loadVar(acc[5], ty));
    const a67 = b.select(ty, b.iEqual(lm, b.constU32(6)), b.loadVar(acc[6], ty), b.loadVar(acc[7], ty));
    const a03 = b.select(ty, b.uLt(lm, b.constU32(2)), a01, a23);
    const a47 = b.select(ty, b.uLt(lm, b.constU32(6)), a45, a67);
    return b.select(ty, b.uLt(lm, b.constU32(4)), a03, a47);
}

// Emits a DontUnroll lm=0..m_limit loop over contiguous rows (1 x-load pair, v4f32 dot, <=52 VGPRs).
pub fn emitContigAccumM8(
    b: *Builder,
    w_deq: [2]u32,
    row0: u32,
    row_stride_bytes: u32,
    kw0: u32,
    m_limit: u32,
    lm_v: u32,
    acc: [MOE_BUCKET_GEMV_TILE_M]u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    b.storeVar(lm_v, b.constU32(0));
    const lp_m = b.loopBegin();
    const lm = b.loadVar(lm_v, tu32);
    loopCondDontUnroll(b, lp_m, b.uLt(lm, m_limit));

    const row_ptr = b.addU64(row0, b.mulU64(b.u32ToU64(lm), row_stride_bytes));
    const xa0 = b.addrF32(row_ptr, kw0);
    const x0 = b.loadV4F32(xa0);
    const x1 = b.loadV4F32(b.addrOff(xa0, b.constU64(16)));
    const d = dotV4F32Pair(b, w_deq, x0, x1);
    inline for (0..MOE_BUCKET_GEMV_TILE_M) |k| {
        const cur = b.loadVar(acc[k], tf32);
        b.storeVar(acc[k], b.select(tf32, b.iEqual(lm, b.constU32(@intCast(k))), b.fadd(cur, d), cur));
    }

    b.loopContinue(lp_m);
    b.storeVar(lm_v, b.uadd(b.loadVar(lm_v, tu32), b.constU32(1)));
    b.loopEnd(lp_m);
}

// Emits Wave 5 independent non-nested dual-row accumulation (all tile_m rows guarded by lm < m_count to keep VGPRs low).
pub fn emitWave5AccumGu(
    b: *Builder,
    comptime tile_m: u32,
    gw: [8]u32,
    uw: [8]u32,
    rows: [tile_m]u32,
    kw0: u32,
    kw1: u32,
    m_count: u32,
    acc_g: [tile_m]u32,
    acc_u: [tile_m]u32,
) void {
    const tf32 = b.typeF32();
    inline for (0..tile_m) |lm| {
        const if_m = b.ifBegin(b.uLt(b.constU32(@intCast(lm)), m_count));
        const x0 = b.loadV4F32(b.addrF32(rows[lm], kw0));
        const x1 = b.loadV4F32(b.addrF32(rows[lm], kw1));
        b.storeVar(acc_g[lm], dotF32Word(b, gw, x0, x1, b.loadVar(acc_g[lm], tf32)));
        b.storeVar(acc_u[lm], dotF32Word(b, uw, x0, x1, b.loadVar(acc_u[lm], tf32)));
        b.ifEnd(if_m);
    }
}

// Emits Wave 20 stride-indexed dual-row accumulation from row0 + (kw0 + lm * row_stride_elems) * 4 without per-row u64 VGPRs.
pub fn emitWave5AccumDownStride(
    b: *Builder,
    comptime tile_m: u32,
    w0: [8]u32,
    w1: [8]u32,
    row0: u32,
    row_stride_elems: u32,
    kw0: u32,
    m_count: u32,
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
        b.storeVar(acc0[lm], dotF32Word(b, w0, x0, x1, b.loadVar(acc0[lm], tf32)));
        b.storeVar(acc1[lm], dotF32Word(b, w1, x0, x1, b.loadVar(acc1[lm], tf32)));
        b.ifEnd(if_m);
    }
}
