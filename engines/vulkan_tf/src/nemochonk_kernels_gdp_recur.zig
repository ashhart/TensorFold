//! NemoChonk Chunkwise Parallel WY 3-Householder GDP Prefill Kernels:
//!   - Kernel 3C (`buildGdpChunkRecur`): inter-chunk WMMA recurrence `(2 V-tiles, 24 heads)` = 48 WGs + conv tail update!
//!   - Kernel 3D (`buildGdpONorm`):      per-head 64-dim RMSNorm on `gdp_u` -> `y` (bf16)!
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const kdense = @import("nemochonk_kernels_dense.zig");
const kqkv = @import("nemochonk_kernels_gdp_qkv.zig");

const Builder = spv.Builder;
const bf16V4ToLdsV4 = kdense.bf16V4ToLdsV4;
const C_TOK = kqkv.C_TOK;
const C_STEP = kqkv.C_STEP;
const C_QT = kqkv.C_QT;
const H_NUM = kqkv.H_NUM;
const DK = kqkv.DK;
const DV = kqkv.DV;
const NH = kqkv.NH;
const HEAD_CH = kqkv.HEAD_CH;
const Q_OFF = kqkv.Q_OFF;
const K_OFF = kqkv.K_OFF;
const V_OFF = kqkv.V_OFF;
const G_OFF = kqkv.G_OFF;
const QKVG_STRIDE = kqkv.QKVG_STRIDE;
const loadParamU64 = kqkv.loadParamU64;
const loadParamU32 = kqkv.loadParamU32;

/// Kernel 3C: Inter-chunk WY recurrence on RDNA 3.5 WMMA + race-free conv tail update (rows >= 32)!
/// Slots: 0=qkvg(bf16[rows, 18528]), 1=gdp_u(f32[rows, 1536]), 2=params(*const GdpWyParams).
/// Grid: (2 V-tiles, 24 heads, 1) = 48 WGs, Local: (32, 4, 1) = 128 threads, 45.1 KiB LDS.
pub fn buildGdpChunkRecur(a: std.mem.Allocator, comptime is_bf16: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const elem_ty = if (is_bf16) b.typeBf16() else b.typeF16();

    const s_h_v4: u32 = 5; // 4 v4u32 (32 elems) + 1 pad
    const s_w_v4: u32 = 9; // 8 v4u32 (64 elems) + 1 pad
    const h_f32 = b.declareWorkgroupArray(tf32, DK * 32); // 16 KiB: H[128, 32] in exact FP32!
    const hb_v4 = b.declareWorkgroupArray(tv4u32, DK * s_h_v4); // 10.2 KiB: H[128, 32] in F16/BF16
    const unet_v4 = b.declareWorkgroupArray(tv4u32, C_STEP * s_h_v4); // 5.1 KiB: Unet[64, 32] in F16/BF16
    const w_v4 = b.declareWorkgroupArray(tv4u32, 64 * s_w_v4); // 9.2 KiB: staged 64x64 A-tile
    const sm_c = b.declareWorkgroupArray(tf32, 4 * 256); // 4 KiB: per-wave 16x16 scratch

    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const qkvg = b.loadSlot(0);
    const gdp_u = b.loadSlot(1);
    const params = b.loadSlot(2);

    const sub = b.workgroupIdX(); // 0 or 1
    const h = b.workgroupIdY(); // 0..23
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const rows = loadParamU32(&b, params, 17 * 8);
    const nc_val = loadParamU32(&b, params, 17 * 8 + 4);
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(H_NUM)), b.uGe(sub, b.constU32(2))));
    b.ret();
    b.ifEnd(oob);

    const v0 = b.shl32(sub, b.constU32(5)); // 0 or 32
    const s_base = loadParamU64(&b, params, 0);
    const conv_base = loadParamU64(&b, params, 1);
    const s_head = b.addrOff(s_base, b.mulU64(b.u32ToU64(h), b.constU64(DV * DK * 4)));

    const q_h_off = b.umul(b.umul(h, nc_val), b.constU32(C_QT));
    const k_h_off = b.umul(b.umul(h, nc_val), b.constU32(C_STEP));
    const h_nc = b.umul(h, nc_val);
    const q_h = b.addrOff(loadParamU64(&b, params, 7), b.mulU64(b.u32ToU64(q_h_off), b.constU64(DK * 2)));
    const w_h = b.addrOff(loadParamU64(&b, params, 10), b.mulU64(b.u32ToU64(k_h_off), b.constU64(DK * 2)));
    const u_h = b.addrOff(loadParamU64(&b, params, 11), b.mulU64(b.u32ToU64(k_h_off), b.constU64(DV * 2)));
    const kdt_h = b.addrOff(loadParamU64(&b, params, 12), b.mulU64(b.u32ToU64(h_nc), b.constU64(DK * C_STEP * 2)));
    const m_h = b.addrOff(loadParamU64(&b, params, 13), b.mulU64(b.u32ToU64(h_nc), b.constU64(C_QT * C_STEP * 2)));
    const gend_h = b.addrOff(loadParamU64(&b, params, 16), b.shlU64(b.u32ToU64(h_nc), 2));

    // Load initial H[128, 32] = S_head[v0..v0+32, 0..127]^T into h_f32 (128 threads x 32 iters = 4096 floats!)
    // Thread tid loads k = tid, loops v = 0..31 -> coalesced across S_head[v0+v, 0..127]!
    inline for (0..32) |vi| {
        const val = b.loadF32(b.addr2D(s_head, b.uadd(v0, b.constU32(vi)), b.constU32(DK), tid, 2));
        b.storeWorkgroup(h_f32, b.uadd(b.shl32(tid, b.constU32(5)), b.constU32(vi)), val);
    }
    b.workgroupBarrier();

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const c_lds_base = b.shl32(ly, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(sm_c, c_lds_base);
    const row_l = b.shr32(tid, b.constU32(3)); // 0..15
    const col_v4 = b.and32(tid, b.constU32(7)); // 0..7
    const col_e = b.shl32(col_v4, b.constU32(3));
    const r_sg = b.shl32(ly, b.constU32(4)); // 0, 16, 32, 48
    const q_wm = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(4)); // 0 or 16
    const q_wn = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(4)); // 0 or 16
    const q_wn_v4 = b.shr32(q_wn, b.constU32(3)); // 0 or 2
    const s_v = b.declVar(tu32);

    const u_acc0 = b.declVar(mat_c_ty);
    const u_acc1 = b.declVar(mat_c_ty);
    const o_acc = b.declVar(mat_c_ty);
    const dh_acc0 = b.declVar(mat_c_ty);
    const dh_acc1 = b.declVar(mat_c_ty);

    const ch_v = b.declVarInit(tu32, b.constU32(0));
    const lp_ch = b.loopBegin();
    const ch = b.loadVar(ch_v, tu32);
    nc.loopCondDontUnroll(&b, lp_ch, b.uLt(ch, nc_val));

    const q_c = b.addrOff(q_h, b.mulU64(b.u32ToU64(ch), b.constU64(C_QT * DK * 2)));
    const w_c = b.addrOff(w_h, b.mulU64(b.u32ToU64(ch), b.constU64(C_STEP * DK * 2)));
    const u_c = b.addrOff(u_h, b.mulU64(b.u32ToU64(ch), b.constU64(C_STEP * DV * 2)));
    const kdt_c = b.addrOff(kdt_h, b.mulU64(b.u32ToU64(ch), b.constU64(DK * C_STEP * 2)));
    const m_c = b.addrOff(m_h, b.mulU64(b.u32ToU64(ch), b.constU64(C_QT * C_STEP * 2)));

    // 1. Pack h_f32[128, 32] -> hb_v4[128, 5] (each thread tid packs row k=tid, 4 v4u32s!)
    const h_rbase = b.shl32(tid, b.constU32(5));
    const hb_rbase = b.umul(tid, b.constU32(s_h_v4));
    inline for (0..4) |v4i| {
        var pv4: [4]u32 = undefined;
        inline for (0..4) |wi| {
            const f0 = b.fClamp(b.loadWorkgroup(h_f32, b.uadd(h_rbase, b.constU32(v4i * 8 + wi * 2))), b.constF32(-65504.0), b.constF32(65504.0));
            const f1 = b.fClamp(b.loadWorkgroup(h_f32, b.uadd(h_rbase, b.constU32(v4i * 8 + wi * 2 + 1))), b.constF32(-65504.0), b.constF32(65504.0));
            pv4[wi] = if (is_bf16) nc.emitPackBf16x2(&b, f0, f1) else b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
        }
        b.storeWorkgroup(hb_v4, b.uadd(hb_rbase, b.constU32(v4i)), b.compositeConstruct(tv4u32, &pv4));
    }
    b.workgroupBarrier();

    // 2. U_net[64, 32] = U_c - W_c[64, 128] @ Hb[128, 32] AND O_acc[32, 32] = Q_c[32, 128] @ Hb[128, 32]
    b.storeVar(u_acc0, zero_mat);
    b.storeVar(u_acc1, zero_mat);
    b.storeVar(o_acc, zero_mat);
    inline for (0..2) |ks| {
        const k0: u32 = ks * 64;
        // Stage W_c[64, k0..k0+64] into w_v4
        inline for (0..4) |p| {
            const lr = b.uadd(row_l, b.constU32(p * 16));
            const raw = b.loadV4U32(b.addr2D(w_c, lr, b.constU32(DK), b.uadd(b.constU32(k0), col_e), 1));
            b.storeWorkgroup(w_v4, b.uadd(b.umul(lr, b.constU32(s_w_v4)), col_v4), bf16V4ToLdsV4(&b, raw, is_bf16, true));
        }
        b.workgroupBarrier();
        inline for (0..4) |kk| {
            const kv: u32 = kk * 2;
            const mw = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(w_v4, b.uadd(b.umul(r_sg, b.constU32(s_w_v4)), b.constU32(kv))), b.constU32(s_w_v4), spv.CoopMatLayout.row_major);
            const h_row = b.constU32((k0 + kk * 16) * s_h_v4);
            const mh0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(hb_v4, h_row), b.constU32(s_h_v4), spv.CoopMatLayout.row_major);
            const mh1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(hb_v4, b.uadd(h_row, b.constU32(2))), b.constU32(s_h_v4), spv.CoopMatLayout.row_major);
            b.storeVar(u_acc0, b.coopMatMulAdd(mat_c_ty, mw, mh0, b.loadVar(u_acc0, mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(u_acc1, b.coopMatMulAdd(mat_c_ty, mw, mh1, b.loadVar(u_acc1, mat_c_ty), spv.CoopMatOperands.none));
        }
        b.workgroupBarrier();

        // Stage Q_c[32, k0..k0+64] into w_v4[0..32]
        inline for (0..2) |p| {
            const lr = b.uadd(row_l, b.constU32(p * 16));
            const raw = b.loadV4U32(b.addr2D(q_c, lr, b.constU32(DK), b.uadd(b.constU32(k0), col_e), 1));
            b.storeWorkgroup(w_v4, b.uadd(b.umul(lr, b.constU32(s_w_v4)), col_v4), bf16V4ToLdsV4(&b, raw, is_bf16, true));
        }
        b.workgroupBarrier();
        inline for (0..4) |kk| {
            const kv: u32 = kk * 2;
            const mq = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(w_v4, b.uadd(b.umul(q_wm, b.constU32(s_w_v4)), b.constU32(kv))), b.constU32(s_w_v4), spv.CoopMatLayout.row_major);
            const h_row = b.uadd(b.constU32((k0 + kk * 16) * s_h_v4), q_wn_v4);
            const mh = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(hb_v4, h_row), b.constU32(s_h_v4), spv.CoopMatLayout.row_major);
            b.storeVar(o_acc, b.coopMatMulAdd(mat_c_ty, mq, mh, b.loadVar(o_acc, mat_c_ty), spv.CoopMatOperands.none));
        }
        b.workgroupBarrier();
    }

    // Compute U_net[r_sg..+16, 0..32] = U_c - [u_acc0, u_acc1] -> pack into unet_v4[64, 5]!
    const u_tiles = [2]u32{ u_acc0, u_acc1 };
    inline for (0..2) |ni| {
        b.coopMatStore(c_lds_ptr, b.loadVar(u_tiles[ni], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        // 32 lanes pack 16 rows x 2 v4u32s = 32 v4u32s (1 v4u32 per lane!)
        const ur = b.shr32(lx, b.constU32(1)); // 0..15
        const uh = b.and32(lx, b.constU32(1)); // 0 or 1 (cols 0..7 or 8..15)
        const gr = b.uadd(r_sg, ur);
        const gc_base = b.uadd(b.constU32(ni * 16), b.shl32(uh, b.constU32(3)));
        const u_raw = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addr2D(u_c, gr, b.constU32(DV), b.uadd(v0, gc_base), 1)));
        const c_row = b.uadd(c_lds_base, b.uadd(b.shl32(ur, b.constU32(4)), b.shl32(uh, b.constU32(3))));
        var pv4: [4]u32 = undefined;
        inline for (0..4) |wi| {
            const f0 = b.fClamp(b.fsub(u_raw[wi * 2], b.loadWorkgroup(sm_c, b.uadd(c_row, b.constU32(wi * 2)))), b.constF32(-65504.0), b.constF32(65504.0));
            const f1 = b.fClamp(b.fsub(u_raw[wi * 2 + 1], b.loadWorkgroup(sm_c, b.uadd(c_row, b.constU32(wi * 2 + 1)))), b.constF32(-65504.0), b.constF32(65504.0));
            pv4[wi] = if (is_bf16) nc.emitPackBf16x2(&b, f0, f1) else b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
        }
        b.storeWorkgroup(unet_v4, b.uadd(b.umul(gr, b.constU32(s_h_v4)), b.uadd(b.constU32(ni * 2), uh)), b.compositeConstruct(tv4u32, &pv4));
        if (ni == 0) b.subgroupBarrier();
    }
    b.workgroupBarrier();

    // 3. O_acc[32, 32] += M_c[32, 64] @ Unet[64, 32], then apply SiLU gate -> gdp_u[tok, h*64 + v0..+32]!
    inline for (0..2) |p| {
        const lr = b.uadd(row_l, b.constU32(p * 16));
        const raw = b.loadV4U32(b.addr2D(m_c, lr, b.constU32(C_STEP), col_e, 1));
        b.storeWorkgroup(w_v4, b.uadd(b.umul(lr, b.constU32(s_w_v4)), col_v4), bf16V4ToLdsV4(&b, raw, is_bf16, true));
    }
    b.workgroupBarrier();
    inline for (0..4) |kk| {
        const kv: u32 = kk * 2;
        const mm = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(w_v4, b.uadd(b.umul(q_wm, b.constU32(s_w_v4)), b.constU32(kv))), b.constU32(s_w_v4), spv.CoopMatLayout.row_major);
        const mu = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(unet_v4, b.uadd(b.constU32(kk * 16 * s_h_v4), q_wn_v4)), b.constU32(s_h_v4), spv.CoopMatLayout.row_major);
        b.storeVar(o_acc, b.coopMatMulAdd(mat_c_ty, mm, mu, b.loadVar(o_acc, mat_c_ty), spv.CoopMatOperands.none));
    }
    b.coopMatStore(c_lds_ptr, b.loadVar(o_acc, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.subgroupBarrier();

    const ch_tok0 = b.umul(ch, b.constU32(C_TOK));
    const g_head = b.uadd(b.constU32(G_OFF), b.umul(h, b.constU32(DV)));
    const u_head = b.umul(h, b.constU32(DV));
    b.storeVar(s_v, b.constU32(0));
    const lp_o = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp_o, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const tc = b.uadd(q_wm, b.shr32(elem, b.constU32(4)));
    const tok = b.uadd(ch_tok0, tc);
    const if_tok = b.ifBegin(b.logicalAnd(b.uLt(tc, b.constU32(C_TOK)), b.uLt(tok, rows)));
    const vc = b.uadd(v0, b.uadd(q_wn, b.and32(elem, b.constU32(15))));
    const ov = nc.emitRoundBf16(&b, b.loadWorkgroup(sm_c, b.uadd(c_lds_base, elem)));
    const gv = b.loadBf16AsF32(b.addr2D(qkvg, tok, b.constU32(QKVG_STRIDE), b.uadd(g_head, vc), 1));
    b.storeF32(b.addr2D(gdp_u, tok, b.constU32(H_NUM * DV), b.uadd(u_head, vc), 2), b.fmul(ov, nc.emitSilu(&b, gv)));
    b.ifEnd(if_tok);
    b.loopContinue(lp_o);
    b.storeVar(s_v, b.uadd(s, b.constU32(1)));
    b.loopEnd(lp_o);
    b.workgroupBarrier();

    // 4. H_f32[128, 32] = g_end * H_f32 + KdT_c[128, 64] @ Unet[64, 32] (2 halves of 64 K-rows!)
    const g_end = b.loadF32(b.addrF32(gend_h, ch));
    inline for (0..2) |khalf| {
        const k_base_r: u32 = khalf * 64;
        inline for (0..4) |p| {
            const lr = b.uadd(row_l, b.constU32(p * 16));
            const raw = b.loadV4U32(b.addr2D(kdt_c, b.uadd(b.constU32(k_base_r), lr), b.constU32(C_STEP), col_e, 1));
            b.storeWorkgroup(w_v4, b.uadd(b.umul(lr, b.constU32(s_w_v4)), col_v4), bf16V4ToLdsV4(&b, raw, is_bf16, true));
        }
        b.workgroupBarrier();
        b.storeVar(dh_acc0, zero_mat);
        b.storeVar(dh_acc1, zero_mat);
        inline for (0..4) |kk| {
            const kv: u32 = kk * 2;
            const mk = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(w_v4, b.uadd(b.umul(r_sg, b.constU32(s_w_v4)), b.constU32(kv))), b.constU32(s_w_v4), spv.CoopMatLayout.row_major);
            const u_row = b.constU32(kk * 16 * s_h_v4);
            const mu0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(unet_v4, u_row), b.constU32(s_h_v4), spv.CoopMatLayout.row_major);
            const mu1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(unet_v4, b.uadd(u_row, b.constU32(2))), b.constU32(s_h_v4), spv.CoopMatLayout.row_major);
            b.storeVar(dh_acc0, b.coopMatMulAdd(mat_c_ty, mk, mu0, b.loadVar(dh_acc0, mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(dh_acc1, b.coopMatMulAdd(mat_c_ty, mk, mu1, b.loadVar(dh_acc1, mat_c_ty), spv.CoopMatOperands.none));
        }
        const dh_tiles = [2]u32{ dh_acc0, dh_acc1 };
        inline for (0..2) |ni| {
            b.coopMatStore(c_lds_ptr, b.loadVar(dh_tiles[ni], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            b.storeVar(s_v, b.constU32(0));
            const lp_h = b.loopBegin();
            const sh = b.loadVar(s_v, tu32);
            b.loopCond(lp_h, b.uLt(sh, b.constU32(8)));
            const elem_h = b.uadd(b.shl32(sh, b.constU32(5)), lx);
            const kr = b.uadd(b.constU32(k_base_r), b.uadd(r_sg, b.shr32(elem_h, b.constU32(4))));
            const vc_h = b.uadd(b.constU32(ni * 16), b.and32(elem_h, b.constU32(15)));
            const hi = b.uadd(b.shl32(kr, b.constU32(5)), vc_h);
            const old_h = b.loadWorkgroup(h_f32, hi);
            b.storeWorkgroup(h_f32, hi, b.fma(g_end, old_h, b.loadWorkgroup(sm_c, b.uadd(c_lds_base, elem_h))));
            b.loopContinue(lp_h);
            b.storeVar(s_v, b.uadd(sh, b.constU32(1)));
            b.loopEnd(lp_h);
            if (ni == 0) b.subgroupBarrier();
        }
        b.workgroupBarrier();
    }

    b.loopContinue(lp_ch);
    b.storeVar(ch_v, b.uadd(ch, b.constU32(1)));
    b.loopEnd(lp_ch);

    // Store final FP32 H[128, 32] back to S_head[v0..v0+32, 0..127]
    inline for (0..32) |vi| {
        const val = b.loadWorkgroup(h_f32, b.uadd(b.shl32(tid, b.constU32(5)), b.constU32(vi)));
        b.storeF32(b.addr2D(s_head, b.uadd(v0, b.constU32(vi)), b.constU32(DK), tid, 2), val);
    }

    // Race-free conv_head update (only sub == 0, guaranteed rows >= 32 >= 3!)
    const if_sub0 = b.ifBegin(b.iEqual(sub, b.constU32(0)));
    const conv_head = b.addrOff(conv_base, b.mulU64(b.u32ToU64(h), b.constU64(3 * HEAD_CH * 2)));
    const lc_v = b.declVarInit(tu32, tid);
    const lp_c = b.loopBegin();
    const lc = b.loadVar(lc_v, tu32);
    b.loopCond(lp_c, b.uLt(lc, b.constU32(HEAD_CH)));
    const is_q = b.uLt(lc, b.constU32(DK));
    const is_k = b.uLt(lc, b.constU32(DK + NH * DK));
    const cq_q = b.uadd(b.constU32(Q_OFF), b.uadd(b.umul(h, b.constU32(DK)), lc));
    const cq_k = b.uadd(b.constU32(K_OFF), b.uadd(b.umul(h, b.constU32(NH * DK)), b.usub(lc, b.constU32(DK))));
    const cq_v = b.uadd(b.constU32(V_OFF), b.uadd(b.umul(h, b.constU32(NH * DV)), b.usub(lc, b.constU32(DK + NH * DK))));
    const cq = b.select(tu32, is_q, cq_q, b.select(tu32, is_k, cq_k, cq_v));
    inline for (0..3) |wi| {
        const src_row = b.usub(rows, b.constU32(3 - wi));
        const val_u16 = b.loadU16(b.addr2D(qkvg, src_row, b.constU32(QKVG_STRIDE), cq, 1));
        b.storeU16(b.addrU16(conv_head, b.uadd(b.constU32(wi * HEAD_CH), lc)), val_u16);
    }
    b.loopContinue(lp_c);
    b.storeVar(lc_v, b.uadd(lc, b.constU32(128)));
    b.loopEnd(lp_c);
    b.ifEnd(if_sub0);

    return try b.finish();
}

/// Kernel 3D: Per-head 64-dim RMSNorm on `gdp_u[rows, 1536]` f32 -> `y[rows, 1536]` bf16 (4 heads/WG!).
/// Slots: 0=gdp_u(f32[rows, 1536]), 1=o_norm(bf16[1536]), 2=y(bf16[rows, 1536]), 3=(rows, eps_f32).
/// Grid: (rows, 6, 1), Local: (32, 4, 1) = 4 wave32s (1 wave per head, 2 dims/lane!).
pub fn buildGdpONorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tf32 = b.typeF32();

    const gdp_u = b.loadSlot(0);
    const o_norm = b.loadSlot(1);
    const y_ptr = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const eps = b.loadSlotF32Hi(3);

    const r = b.workgroupIdX();
    const lane = b.localIdX();
    const h = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(2)), b.localIdY());

    const oob = b.ifBegin(b.logicalOr(b.uGe(r, rows), b.uGe(h, b.constU32(H_NUM))));
    b.ret();
    b.ifEnd(oob);

    const h_off = b.umul(h, b.constU32(DV));
    const u_row = b.addr2D(gdp_u, r, b.constU32(H_NUM * DV), h_off, 2);
    const y_row = b.addr2D(y_ptr, r, b.constU32(H_NUM * DV), h_off, 1);
    const gu0 = b.loadF32(b.addrF32(u_row, lane));
    const gu1 = b.loadF32(b.addrF32(u_row, b.uadd(lane, b.constU32(32))));
    const tot = nc.reduceWave32Sum(&b, b.fma(gu0, gu0, b.fmul(gu1, gu1)));
    const rstd = b.inverseSqrt(b.fadd(b.fmul(tot, b.constF32(1.0 / @as(f32, @floatFromInt(DV)))), eps));
    const w0 = b.loadBf16AsF32(b.addrU16(o_norm, b.uadd(h_off, lane)));
    const w1 = b.loadBf16AsF32(b.addrU16(o_norm, b.uadd(h_off, b.uadd(lane, b.constU32(32)))));
    b.storeF32AsBf16(b.addrU16(y_row, lane), b.fmul(b.fmul(gu0, rstd), w0));
    b.storeF32AsBf16(b.addrU16(y_row, b.uadd(lane, b.constU32(32))), b.fmul(b.fmul(gu1, rstd), w1));
    _ = tf32;
    return try b.finish();
}
