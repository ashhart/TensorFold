//! NemoChonk software-pipelined 100% exact native BF16 RDNA 3.5 WMMA prefill kernels (M-inner MALL locality):
//!   - `buildDenseWmma64`          (64x64,   K_STEP=64, 128 threads = 4 wave32s, 10.1 KiB LDS)
//!   - `buildDenseWmma128`         (128x128, K_STEP=32, 256 threads = 8 wave32s, 24.0 KiB LDS w/ 2-half shared_c)
//!   - `buildDenseGateDownWmma128` (128x128 fused gate[F32] + down_proj[BF16], reads x_shortcut ONCE!)
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub fn bf16V4ToLdsV4(b: *Builder, raw_v4: u32, comptime is_bf16: bool, comptime clamp: bool) u32 {
    if (is_bf16) return raw_v4;
    const tu32 = b.typeU32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    var out: [4]u32 = undefined;
    inline for (0..4) |wi| {
        const w = b.compositeExtract(tu32, raw_v4, wi);
        var f0 = b.bf16FromU32Lo(w);
        var f1 = b.bf16FromU32Hi(w);
        if (clamp) {
            f0 = b.fClamp(f0, b.constF32(-65504.0), b.constF32(65504.0));
            f1 = b.fClamp(f1, b.constF32(-65504.0), b.constF32(65504.0));
        }
        out[wi] = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
    }
    return b.compositeConstruct(tv4u32, &out);
}

pub fn buildDenseWmma64(a: std.mem.Allocator, comptime is_bf16: bool, comptime out_f32: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();
    const elem_ty = if (is_bf16) b.typeBf16() else b.typeF16();

    const sa_v4: u32 = 9;
    const sb_v4: u32 = 9;
    const shared_a = b.declareWorkgroupArray(tv4u32, 64 * sa_v4);
    const shared_b = b.declareWorkgroupArray(tv4u32, 64 * sb_v4);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const x_stride = b.loadSlotU32Lo(4);
    const y_stride = b.loadSlotU32Hi(4);
    const clamp_scale = b.loadSlotF32Lo(5);
    const m_dim = b.loadSlotU32Hi(5);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const wg_m0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_n0 = b.shl32(b.workgroupIdY(), b.constU32(6));

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_v: [2][2]u32 = undefined;
    inline for (0..2) |mi| {
        inline for (0..2) |ni| acc_v[mi][ni] = b.declVarInit(mat_c_ty, zero_mat);
    }

    const a_rows = [2]u32{ b.umul(wm_off, b.constU32(sa_v4)), b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_v4)) };
    const b_rows = [2]u32{ b.umul(wn_off, b.constU32(sb_v4)), b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_v4)) };

    const row_base = b.shr32(tid, b.constU32(3));
    const col_v4 = b.and32(tid, b.constU32(7));
    const col_e = b.shl32(col_v4, b.constU32(3));

    var gm_ok: [4]u32 = undefined;
    var gn_ok: [4]u32 = undefined;
    var a_row_base: [4]u32 = undefined;
    var b_row_base: [4]u32 = undefined;
    var lds_a: [4]u32 = undefined;
    var lds_b: [4]u32 = undefined;
    inline for (0..4) |p| {
        const lr = b.uadd(row_base, b.constU32(p * 16));
        const gm = b.uadd(wg_m0, lr);
        const gn = b.uadd(wg_n0, lr);
        gm_ok[p] = b.uLt(gm, m_dim);
        gn_ok[p] = b.uLt(gn, n_dim);
        const gm_s = b.select(tu32, gm_ok[p], gm, b.constU32(0));
        const gn_s = b.select(tu32, gn_ok[p], gn, b.constU32(0));
        a_row_base[p] = b.addr2D(x_base, gm_s, x_stride, col_e, 1);
        b_row_base[p] = b.addr2D(w_base, gn_s, k_dim, col_e, 1);
        lds_a[p] = b.uadd(b.umul(lr, b.constU32(sa_v4)), col_v4);
        lds_b[p] = b.uadd(b.umul(lr, b.constU32(sb_v4)), col_v4);
    }

    var reg_a: [4]u32 = undefined;
    var reg_b: [4]u32 = undefined;
    inline for (0..4) |p| {
        reg_a[p] = b.declVar(tv4u32);
        reg_b[p] = b.declVar(tv4u32);
    }
    const zero_v4 = b.constNull(tv4u32);

    inline for (0..4) |p| {
        var if_a = b.ifBegin(gm_ok[p]);
        b.storeVar(reg_a[p], b.loadV4U32(a_row_base[p]));
        b.elseBegin(&if_a);
        b.storeVar(reg_a[p], zero_v4);
        b.ifEnd(if_a);
        var if_b = b.ifBegin(gn_ok[p]);
        b.storeVar(reg_b[p], b.loadV4U32(b_row_base[p]));
        b.elseBegin(&if_b);
        b.storeVar(reg_b[p], zero_v4);
        b.ifEnd(if_b);
    }
    inline for (0..4) |p| {
        b.storeWorkgroup(shared_a, lds_a[p], bf16V4ToLdsV4(&b, b.loadVar(reg_a[p], tv4u32), is_bf16, true));
        b.storeWorkgroup(shared_b, lds_b[p], bf16V4ToLdsV4(&b, b.loadVar(reg_b[p], tv4u32), is_bf16, false));
    }
    b.workgroupBarrier();

    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(64));
    const has_next = b.uLt(kt_next, k_dim);
    const if_pf = b.ifBegin(has_next);
    const kb = b.shlU64(b.u32ToU64(kt_next), 1);
    inline for (0..4) |p| {
        var if_a = b.ifBegin(gm_ok[p]);
        b.storeVar(reg_a[p], b.loadV4U32(b.addrOff(a_row_base[p], kb)));
        b.elseBegin(&if_a);
        b.storeVar(reg_a[p], zero_v4);
        b.ifEnd(if_a);
        var if_b = b.ifBegin(gn_ok[p]);
        b.storeVar(reg_b[p], b.loadV4U32(b.addrOff(b_row_base[p], kb)));
        b.elseBegin(&if_b);
        b.storeVar(reg_b[p], zero_v4);
        b.ifEnd(if_b);
    }
    b.ifEnd(if_pf);

    inline for (0..4) |kk| {
        const kv: u32 = kk * 2;
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, if (kv == 0) a_rows[0] else b.uadd(a_rows[0], b.constU32(kv))), b.constU32(sa_v4), spv.CoopMatLayout.row_major);
        const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, if (kv == 0) a_rows[1] else b.uadd(a_rows[1], b.constU32(kv))), b.constU32(sa_v4), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (kv == 0) b_rows[0] else b.uadd(b_rows[0], b.constU32(kv))), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (kv == 0) b_rows[1] else b.uadd(b_rows[1], b.constU32(kv))), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v[0][0], b.coopMatMulAdd(mat_c_ty, ma0, mb0, b.loadVar(acc_v[0][0], mat_c_ty), spv.CoopMatOperands.none));
        b.storeVar(acc_v[0][1], b.coopMatMulAdd(mat_c_ty, ma0, mb1, b.loadVar(acc_v[0][1], mat_c_ty), spv.CoopMatOperands.none));
        b.storeVar(acc_v[1][0], b.coopMatMulAdd(mat_c_ty, ma1, mb0, b.loadVar(acc_v[1][0], mat_c_ty), spv.CoopMatOperands.none));
        b.storeVar(acc_v[1][1], b.coopMatMulAdd(mat_c_ty, ma1, mb1, b.loadVar(acc_v[1][1], mat_c_ty), spv.CoopMatOperands.none));
    }

    const if_st = b.ifBegin(has_next);
    b.workgroupBarrier();
    inline for (0..4) |p| {
        b.storeWorkgroup(shared_a, lds_a[p], bf16V4ToLdsV4(&b, b.loadVar(reg_a[p], tv4u32), is_bf16, true));
        b.storeWorkgroup(shared_b, lds_b[p], bf16V4ToLdsV4(&b, b.loadVar(reg_b[p], tv4u32), is_bf16, false));
    }
    b.workgroupBarrier();
    b.ifEnd(if_st);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    const do_act = if (out_f32) 0 else b.fGt(clamp_scale, b.constF32(0.0));
    const c_lds_base = b.shl32(ly, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const s_v = b.declVar(tu32);

    inline for (0..2) |mi| {
        inline for (0..2) |ni| {
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_v[mi][ni], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const base_m = b.uadd(b.uadd(wg_m0, wm_off), b.constU32(mi * 16));
            const base_n = b.uadd(b.uadd(wg_n0, wn_off), b.constU32(ni * 16));
            b.storeVar(s_v, b.constU32(0));
            const lp_ep = b.loopBegin();
            const s = b.loadVar(s_v, tu32);
            b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
            const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
            const gm = b.uadd(base_m, b.shr32(elem, b.constU32(4)));
            const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
            const cv = b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem));
            if (out_f32) {
                b.storeF32(b.addr2D(y_base, gm, y_stride, gn, 2), cv);
            } else {
                const ov = nc.emitOptClampedRelu2(&b, cv, clamp_scale, do_act);
                b.storeF32AsBf16(b.addr2D(y_base, gm, y_stride, gn, 1), ov);
            }
            b.ifEnd(in_c);
            b.loopContinue(lp_ep);
            b.storeVar(s_v, b.uadd(s, b.constU32(1)));
            b.loopEnd(lp_ep);
            if (mi * 2 + ni < 3) b.subgroupBarrier();
        }
    }
    return try b.finish();
}

fn buildDenseWmma128Ex(a: std.mem.Allocator, comptime is_bf16: bool, comptime out_f32: bool, comptime fused_gate_down: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();
    const elem_ty = if (is_bf16) b.typeBf16() else b.typeF16();

    const sa_v4: u32 = 5;
    const sb_v4: u32 = 5;
    const shared_a = b.declareWorkgroupArray(tv4u32, 128 * sa_v4);
    const shared_b = b.declareWorkgroupArray(tv4u32, 128 * sb_v4);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const x_stride = b.loadSlotU32Lo(4);
    const y_stride = b.loadSlotU32Hi(4);
    const clamp_scale = if (fused_gate_down) b.constF32(0.0) else b.loadSlotF32Lo(5);
    const n_down = if (fused_gate_down) b.loadSlotU32Lo(5) else b.constU32(0);
    const m_dim = b.loadSlotU32Hi(5);
    const y_down = if (fused_gate_down) b.loadSlot(6) else b.constU64(0);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const wg_m0 = b.shl32(b.workgroupIdX(), b.constU32(7));
    const wg_n0 = b.shl32(b.workgroupIdY(), b.constU32(7));

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(6));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_v: [2][4]u32 = undefined;
    inline for (0..2) |mi| {
        inline for (0..4) |ni| acc_v[mi][ni] = b.declVarInit(mat_c_ty, zero_mat);
    }

    const a_rows = [2]u32{ b.umul(wm_off, b.constU32(sa_v4)), b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(sa_v4)) };
    var b_rows: [4]u32 = undefined;
    inline for (0..4) |ni| b_rows[ni] = b.umul(b.uadd(wn_off, b.constU32(ni * 16)), b.constU32(sb_v4));

    const row_base = b.shr32(tid, b.constU32(2));
    const col_v4 = b.and32(tid, b.constU32(3));
    const col_e = b.shl32(col_v4, b.constU32(3));

    var gm_ok: [2]u32 = undefined;
    var gn_ok: [2]u32 = undefined;
    var a_row_base: [2]u32 = undefined;
    var b_row_base: [2]u32 = undefined;
    var lds_a: [2]u32 = undefined;
    var lds_b: [2]u32 = undefined;
    inline for (0..2) |p| {
        const lr = if (p == 0) row_base else b.uadd(row_base, b.constU32(64));
        const gm = b.uadd(wg_m0, lr);
        const gn = b.uadd(wg_n0, lr);
        gm_ok[p] = b.uLt(gm, m_dim);
        gn_ok[p] = b.uLt(gn, n_dim);
        const gm_s = b.select(tu32, gm_ok[p], gm, b.constU32(0));
        const gn_s = b.select(tu32, gn_ok[p], gn, b.constU32(0));
        a_row_base[p] = b.addr2D(x_base, gm_s, x_stride, col_e, 1);
        b_row_base[p] = b.addr2D(w_base, gn_s, k_dim, col_e, 1);
        lds_a[p] = b.uadd(b.umul(lr, b.constU32(sa_v4)), col_v4);
        lds_b[p] = b.uadd(b.umul(lr, b.constU32(sb_v4)), col_v4);
    }

    var reg_a: [2]u32 = undefined;
    var reg_b: [2]u32 = undefined;
    inline for (0..2) |p| {
        reg_a[p] = b.declVar(tv4u32);
        reg_b[p] = b.declVar(tv4u32);
    }
    const zero_v4 = b.constNull(tv4u32);

    inline for (0..2) |p| {
        var if_a = b.ifBegin(gm_ok[p]);
        b.storeVar(reg_a[p], b.loadV4U32(a_row_base[p]));
        b.elseBegin(&if_a);
        b.storeVar(reg_a[p], zero_v4);
        b.ifEnd(if_a);
        var if_b = b.ifBegin(gn_ok[p]);
        b.storeVar(reg_b[p], b.loadV4U32(b_row_base[p]));
        b.elseBegin(&if_b);
        b.storeVar(reg_b[p], zero_v4);
        b.ifEnd(if_b);
    }
    inline for (0..2) |p| {
        b.storeWorkgroup(shared_a, lds_a[p], bf16V4ToLdsV4(&b, b.loadVar(reg_a[p], tv4u32), is_bf16, true));
        b.storeWorkgroup(shared_b, lds_b[p], bf16V4ToLdsV4(&b, b.loadVar(reg_b[p], tv4u32), is_bf16, false));
    }
    b.workgroupBarrier();

    const kt_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(kt, k_dim));

    const kt_next = b.uadd(kt, b.constU32(32));
    const has_next = b.uLt(kt_next, k_dim);
    const if_pf = b.ifBegin(has_next);
    const kb = b.shlU64(b.u32ToU64(kt_next), 1);
    inline for (0..2) |p| {
        var if_a = b.ifBegin(gm_ok[p]);
        b.storeVar(reg_a[p], b.loadV4U32(b.addrOff(a_row_base[p], kb)));
        b.elseBegin(&if_a);
        b.storeVar(reg_a[p], zero_v4);
        b.ifEnd(if_a);
        var if_b = b.ifBegin(gn_ok[p]);
        b.storeVar(reg_b[p], b.loadV4U32(b.addrOff(b_row_base[p], kb)));
        b.elseBegin(&if_b);
        b.storeVar(reg_b[p], zero_v4);
        b.ifEnd(if_b);
    }
    b.ifEnd(if_pf);

    inline for (0..2) |ks| {
        const kv: u32 = ks * 2;
        const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, if (kv == 0) a_rows[0] else b.uadd(a_rows[0], b.constU32(kv))), b.constU32(sa_v4), spv.CoopMatLayout.row_major);
        const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, if (kv == 0) a_rows[1] else b.uadd(a_rows[1], b.constU32(kv))), b.constU32(sa_v4), spv.CoopMatLayout.row_major);
        inline for (0..4) |ni| {
            const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (kv == 0) b_rows[ni] else b.uadd(b_rows[ni], b.constU32(kv))), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
            b.storeVar(acc_v[0][ni], b.coopMatMulAdd(mat_c_ty, ma0, mb, b.loadVar(acc_v[0][ni], mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(acc_v[1][ni], b.coopMatMulAdd(mat_c_ty, ma1, mb, b.loadVar(acc_v[1][ni], mat_c_ty), spv.CoopMatOperands.none));
        }
    }

    const if_st = b.ifBegin(has_next);
    b.workgroupBarrier();
    inline for (0..2) |p| {
        b.storeWorkgroup(shared_a, lds_a[p], bf16V4ToLdsV4(&b, b.loadVar(reg_a[p], tv4u32), is_bf16, true));
        b.storeWorkgroup(shared_b, lds_b[p], bf16V4ToLdsV4(&b, b.loadVar(reg_b[p], tv4u32), is_bf16, false));
    }
    b.workgroupBarrier();
    b.ifEnd(if_st);

    b.loopContinue(lp);
    b.storeVar(kt_v, kt_next);
    b.loopEnd(lp);

    const do_act = if (fused_gate_down or out_f32) 0 else b.fGt(clamp_scale, b.constF32(0.0));
    const c_lds_base = b.shl32(b.and32(ly, b.constU32(3)), b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const s_v = b.declVar(tu32);

    inline for (0..2) |half| {
        const if_h = b.ifBegin(if (half == 0) b.uLt(ly, b.constU32(4)) else b.uGe(ly, b.constU32(4)));
        inline for (0..2) |mi| {
            inline for (0..4) |ni| {
                b.coopMatStore(c_lds_ptr, b.loadVar(acc_v[mi][ni], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
                b.subgroupBarrier();
                const base_m = b.uadd(b.uadd(wg_m0, wm_off), b.constU32(mi * 16));
                const base_n = b.uadd(b.uadd(wg_n0, wn_off), b.constU32(ni * 16));
                b.storeVar(s_v, b.constU32(0));
                const lp_ep = b.loopBegin();
                const s = b.loadVar(s_v, tu32);
                b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
                const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
                const gm = b.uadd(base_m, b.shr32(elem, b.constU32(4)));
                const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
                const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
                const cv = b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem));
                if (fused_gate_down) {
                    var if_g = b.ifBegin(b.uLt(gn, y_stride));
                    b.storeF32(b.addr2D(y_base, gm, y_stride, gn, 2), cv);
                    b.elseBegin(&if_g);
                    b.storeF32AsBf16(b.addr2D(y_down, gm, n_down, b.usub(gn, y_stride), 1), cv);
                    b.ifEnd(if_g);
                } else if (out_f32) {
                    b.storeF32(b.addr2D(y_base, gm, y_stride, gn, 2), cv);
                } else {
                    const ov = nc.emitOptClampedRelu2(&b, cv, clamp_scale, do_act);
                    b.storeF32AsBf16(b.addr2D(y_base, gm, y_stride, gn, 1), ov);
                }
                b.ifEnd(in_c);
                b.loopContinue(lp_ep);
                b.storeVar(s_v, b.uadd(s, b.constU32(1)));
                b.loopEnd(lp_ep);
                if (mi * 4 + ni < 7) b.subgroupBarrier();
            }
        }
        b.ifEnd(if_h);
        if (half == 0) b.workgroupBarrier();
    }
    return try b.finish();
}

pub fn buildDenseWmma128(a: std.mem.Allocator, comptime is_bf16: bool, comptime out_f32: bool) ![]u32 {
    return buildDenseWmma128Ex(a, is_bf16, out_f32, false);
}

pub fn buildDenseGateDownWmma128(a: std.mem.Allocator, comptime is_bf16: bool) ![]u32 {
    return buildDenseWmma128Ex(a, is_bf16, false, true);
}
