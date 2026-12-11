//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const Builder = module_owner.Builder;
const CONV_STATIC_DIV_F32 = module_owner.CONV_STATIC_DIV_F32;
const EPS_F32 = module_owner.EPS_F32;
const GATE_RANK = module_owner.GATE_RANK;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitSafeTanh = module_owner.emitSafeTanh;
const emitWgSum256 = module_owner.emitWgSum256;
const loopCondDontUnroll = module_owner.loopCondDontUnroll;
const reduceWave32 = module_owner.reduceWave32;
const storeV4Out = module_owner.storeV4Out;
const storeV4OutAll3 = module_owner.storeV4OutAll3;
pub fn emitInk2LoopNormPairQkv(a: std.mem.Allocator, comptime out_f16: bool) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const zero_v4 = b.constNull(tv4f32);
    const out_shift: u32 = if (out_f16) 1 else 2;
    const shared_sq_a = b.declareWorkgroupArray(tf32, 64);
    const shared_sq_b = b.declareWorkgroupArray(tf32, 64);
    const h0_base = b.loadSlot(0);
    const h1_base = b.loadSlot(1);
    const h2_base = b.loadSlot(2);
    const bank0_base = b.loadSlot(3);
    const bank1_base = b.loadSlot(4);
    const msg_w_bases = [3]u32{ b.loadSlot(5), b.loadSlot(6), b.loadSlot(7) };
    const hm_base = b.loadSlot(8);
    const rows = b.loadSlotU32Lo(9);
    const h_dim = b.loadSlotU32Hi(9);
    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const same_h = b.logicalAnd(b.iEqual(h1_base, h0_base), b.iEqual(h2_base, h0_base));
    const h_f32 = b.uToF(tf32, h_dim);
    const h2_dim = b.shl32(h_dim, b.constU32(1));
    const role_stride_bytes = b.shlU64(b.mulU64(b.u32ToU64(rows), b.u32ToU64(h2_dim)), out_shift);
    var dst_h_rows: [3]u32 = undefined;
    var dst_m_rows: [3]u32 = undefined;
    inline for (0..3) |ri| {
        const role_base = if (ri == 0) hm_base else b.addrOff(hm_base, b.mulU64(b.constU64(@intCast(ri)), role_stride_bytes));
        dst_h_rows[ri] = b.addr2D(role_base, row, h2_dim, b.constU32(0), out_shift);
        dst_m_rows[ri] = b.addr2D(role_base, row, h2_dim, h_dim, out_shift);
    }
    const vec4_ok = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const d0 = b.shl32(lid, b.constU32(2));
    const d_k = [3]u32{
        d0,
        b.uadd(d0, b.constU32(4 * VEC_WG_SIZE)),
        b.uadd(d0, b.constU32(8 * VEC_WG_SIZE)),
    };
    const in_k = [3]u32{
        b.uLt(d_k[0], h_dim),
        b.uLt(d_k[1], h_dim),
        b.uLt(d_k[2], h_dim),
    };
    var reg_a_v4: [3]u32 = undefined;
    var reg_b_v4: [3]u32 = undefined;
    inline for (0..3) |ki| {
        reg_a_v4[ki] = b.declVarInit(tv4f32, zero_v4);
        reg_b_v4[ki] = b.declVarInit(tv4f32, zero_v4);
    }
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);
    const h0_row = b.addr2D(h0_base, row, h_dim, b.constU32(0), 2);
    const b0_row = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
    const b1_row = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
    const mw_byte_off = b.shlU64(b.u32ToU64(row), 3);
    var if_vec4 = b.ifBegin(vec4_ok);
    {
        // Step 1: Load and RMS-norm h0 once via 128-bit v4f32; broadcast to roles 1..2 when same_h, else norm h1 and h2 separately.
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            const xv = b.loadV4F32(b.addrF32(h0_row, d_k[ki]));
            b.storeVar(reg_a_v4[ki], xv);
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
            b.ifEnd(if_in);
        }
        const if_h0_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
        b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
        const lp_h0_ex = b.loopBegin();
        const de0 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_h0_ex, b.uLt(de0, h_dim));
        const xv0 = b.loadV4F32(b.addrF32(h0_row, de0));
        b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv0, xv0)));
        b.loopContinue(lp_h0_ex);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
        b.loopEnd(lp_h0_ex);
        b.ifEnd(if_h0_ex);
        const total_sq0 = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq_a);
        const inv0 = b.inverseSqrt(b.fadd(b.fdiv(total_sq0, h_f32), b.constF32(EPS_F32)));
        var if_same = b.ifBegin(same_h);
        {
            inline for (0..3) |ki| {
                const if_out = b.ifBegin(in_k[ki]);
                const scaled = b.vecTimesScalar(tv4f32, b.loadVar(reg_a_v4[ki], tv4f32), inv0);
                storeV4OutAll3(&b, out_f16, dst_h_rows, d_k[ki], scaled);
                b.ifEnd(if_out);
            }
            const if_sex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_sex = b.loopBegin();
            const ds = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sex, b.uLt(ds, h_dim));
            const scaled_s = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(h0_row, ds)), inv0);
            storeV4OutAll3(&b, out_f16, dst_h_rows, ds, scaled_s);
            b.loopContinue(lp_sex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_sex);
            b.ifEnd(if_sex);
        }
        b.elseBegin(&if_same);
        {
            inline for (0..3) |ki| {
                const if_out = b.ifBegin(in_k[ki]);
                const scaled = b.vecTimesScalar(tv4f32, b.loadVar(reg_a_v4[ki], tv4f32), inv0);
                storeV4Out(&b, out_f16, dst_h_rows[0], d_k[ki], scaled);
                b.ifEnd(if_out);
            }
            const if_d0_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_d0_ex = b.loopBegin();
            const dd0 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_d0_ex, b.uLt(dd0, h_dim));
            const scaled_d0 = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(h0_row, dd0)), inv0);
            storeV4Out(&b, out_f16, dst_h_rows[0], dd0, scaled_d0);
            b.loopContinue(lp_d0_ex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_d0_ex);
            b.ifEnd(if_d0_ex);
            const h_other_bases = [2]u32{ h1_base, h2_base };
            inline for (0..2) |oi| {
                const ri = oi + 1;
                const sq_red = if (oi == 0) shared_sq_b else shared_sq_a;
                const hr = b.addr2D(h_other_bases[oi], row, h_dim, b.constU32(0), 2);
                b.storeVar(sq_v, b.constF32(0.0));
                inline for (0..3) |ki| {
                    const if_in = b.ifBegin(in_k[ki]);
                    const xv = b.loadV4F32(b.addrF32(hr, d_k[ki]));
                    b.storeVar(reg_a_v4[ki], xv);
                    b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
                    b.ifEnd(if_in);
                }
                const if_ox1 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
                b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
                const lp_ox1 = b.loopBegin();
                const do1 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_ox1, b.uLt(do1, h_dim));
                const xvo = b.loadV4F32(b.addrF32(hr, do1));
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xvo, xvo)));
                b.loopContinue(lp_ox1);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
                b.loopEnd(lp_ox1);
                b.ifEnd(if_ox1);
                const tot_r = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
                const inv_r = b.inverseSqrt(b.fadd(b.fdiv(tot_r, h_f32), b.constF32(EPS_F32)));
                inline for (0..3) |ki| {
                    const if_out = b.ifBegin(in_k[ki]);
                    const scaled_r = b.vecTimesScalar(tv4f32, b.loadVar(reg_a_v4[ki], tv4f32), inv_r);
                    storeV4Out(&b, out_f16, dst_h_rows[ri], d_k[ki], scaled_r);
                    b.ifEnd(if_out);
                }
                const if_ox2 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
                b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
                const lp_ox2 = b.loopBegin();
                const do2 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_ox2, b.uLt(do2, h_dim));
                const scaled_do2 = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(hr, do2)), inv_r);
                storeV4Out(&b, out_f16, dst_h_rows[ri], do2, scaled_do2);
                b.loopContinue(lp_ox2);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
                b.loopEnd(lp_ox2);
                b.ifEnd(if_ox2);
            }
        }
        b.ifEnd(if_same);
        // Step 2: Load bank0[row, :] and bank1[row, :] once per quad via 128-bit v4f32 for all 3 message roles.
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            b.storeVar(reg_a_v4[ki], b.loadV4F32(b.addrF32(b0_row, d_k[ki])));
            b.storeVar(reg_b_v4[ki], b.loadV4F32(b.addrF32(b1_row, d_k[ki])));
            b.ifEnd(if_in);
        }
        // Step 3: Blend, RMS-norm, and store hm[r, row, H..2*H] for roles 0, 1, 2 with ping-pong LDS reductions.
        inline for (0..3) |ri| {
            const sq_red = if ((ri & 1) == 0) shared_sq_b else shared_sq_a;
            const mw_row = b.addrOff(msg_w_bases[ri], mw_byte_off);
            const c0 = b.loadF32(mw_row);
            const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
            const c0_v4 = b.compositeConstruct(tv4f32, &.{ c0, c0, c0, c0 });
            b.storeVar(sq_v, b.constF32(0.0));
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const mv = b.fmaT(tv4f32, c0_v4, b.loadVar(reg_a_v4[ki], tv4f32), b.vecTimesScalar(tv4f32, b.loadVar(reg_b_v4[ki], tv4f32), c1));
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv, mv)));
                b.ifEnd(if_in);
            }
            const if_mx1 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_mx1 = b.loopBegin();
            const dm1 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_mx1, b.uLt(dm1, h_dim));
            const mv1 = b.fmaT(tv4f32, c0_v4, b.loadV4F32(b.addrF32(b0_row, dm1)), b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(b1_row, dm1)), c1));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv1, mv1)));
            b.loopContinue(lp_mx1);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_mx1);
            b.ifEnd(if_mx1);
            const tot_m = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
            const inv_m = b.inverseSqrt(b.fadd(b.fdiv(tot_m, h_f32), b.constF32(EPS_F32)));
            inline for (0..3) |ki| {
                const if_out = b.ifBegin(in_k[ki]);
                const mv = b.fmaT(tv4f32, c0_v4, b.loadVar(reg_a_v4[ki], tv4f32), b.vecTimesScalar(tv4f32, b.loadVar(reg_b_v4[ki], tv4f32), c1));
                const scaled_m = b.vecTimesScalar(tv4f32, mv, inv_m);
                storeV4Out(&b, out_f16, dst_m_rows[ri], d_k[ki], scaled_m);
                b.ifEnd(if_out);
            }
            const if_mx2 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_mx2 = b.loopBegin();
            const dm2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_mx2, b.uLt(dm2, h_dim));
            const mv2 = b.fmaT(tv4f32, c0_v4, b.loadV4F32(b.addrF32(b0_row, dm2)), b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(b1_row, dm2)), c1));
            const scaled_m2 = b.vecTimesScalar(tv4f32, mv2, inv_m);
            storeV4Out(&b, out_f16, dst_m_rows[ri], dm2, scaled_m2);
            b.loopContinue(lp_mx2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_mx2);
            b.ifEnd(if_mx2);
        }
    }
    b.elseBegin(&if_vec4);
    {
        // Exact scalar fallback when (h_dim & 3) != 0.
        b.storeVar(d_v, lid);
        const lp_sh0 = b.loopBegin();
        const dh0 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_sh0, b.uLt(dh0, h_dim));
        const xv0 = b.loadF32(b.addrF32(h0_row, dh0));
        b.storeVar(sq_v, b.fma(xv0, xv0, b.loadVar(sq_v, tf32)));
        b.loopContinue(lp_sh0);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_sh0);
        const tot_sh0 = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq_a);
        const inv_sh0 = b.inverseSqrt(b.fadd(b.fdiv(tot_sh0, h_f32), b.constF32(EPS_F32)));
        var if_same_s = b.ifBegin(same_h);
        {
            b.storeVar(d_v, lid);
            const lp_ss = b.loopBegin();
            const dss = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ss, b.uLt(dss, h_dim));
            const sc = b.fmul(b.loadF32(b.addrF32(h0_row, dss)), inv_sh0);
            if (out_f16) {
                const h16 = b.fConvert(b.typeF16(), sc);
                b.storeF16(b.addrF16(dst_h_rows[0], dss), h16);
                b.storeF16(b.addrF16(dst_h_rows[1], dss), h16);
                b.storeF16(b.addrF16(dst_h_rows[2], dss), h16);
            } else {
                b.storeF32(b.addrF32(dst_h_rows[0], dss), sc);
                b.storeF32(b.addrF32(dst_h_rows[1], dss), sc);
                b.storeF32(b.addrF32(dst_h_rows[2], dss), sc);
            }
            b.loopContinue(lp_ss);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_ss);
        }
        b.elseBegin(&if_same_s);
        {
            b.storeVar(d_v, lid);
            const lp_sd0 = b.loopBegin();
            const dsd0 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sd0, b.uLt(dsd0, h_dim));
            const sc0 = b.fmul(b.loadF32(b.addrF32(h0_row, dsd0)), inv_sh0);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_h_rows[0], dsd0), sc0);
            } else {
                b.storeF32(b.addrF32(dst_h_rows[0], dsd0), sc0);
            }
            b.loopContinue(lp_sd0);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_sd0);
            const h_other_s = [2]u32{ h1_base, h2_base };
            inline for (0..2) |oi| {
                const ri = oi + 1;
                const sq_red = if (oi == 0) shared_sq_b else shared_sq_a;
                const hr = b.addr2D(h_other_s[oi], row, h_dim, b.constU32(0), 2);
                b.storeVar(sq_v, b.constF32(0.0));
                b.storeVar(d_v, lid);
                const lp_sr1 = b.loopBegin();
                const dsr1 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_sr1, b.uLt(dsr1, h_dim));
                const xvr = b.loadF32(b.addrF32(hr, dsr1));
                b.storeVar(sq_v, b.fma(xvr, xvr, b.loadVar(sq_v, tf32)));
                b.loopContinue(lp_sr1);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
                b.loopEnd(lp_sr1);
                const tot_sr = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
                const inv_sr = b.inverseSqrt(b.fadd(b.fdiv(tot_sr, h_f32), b.constF32(EPS_F32)));
                b.storeVar(d_v, lid);
                const lp_sr2 = b.loopBegin();
                const dsr2 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_sr2, b.uLt(dsr2, h_dim));
                const scr = b.fmul(b.loadF32(b.addrF32(hr, dsr2)), inv_sr);
                if (out_f16) {
                    b.storeF32AsF16(b.addrF16(dst_h_rows[ri], dsr2), scr);
                } else {
                    b.storeF32(b.addrF32(dst_h_rows[ri], dsr2), scr);
                }
                b.loopContinue(lp_sr2);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
                b.loopEnd(lp_sr2);
            }
        }
        b.ifEnd(if_same_s);
        inline for (0..3) |ri| {
            const sq_red = if ((ri & 1) == 0) shared_sq_b else shared_sq_a;
            const mw_row = b.addrOff(msg_w_bases[ri], mw_byte_off);
            const c0 = b.loadF32(mw_row);
            const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
            b.storeVar(sq_v, b.constF32(0.0));
            b.storeVar(d_v, lid);
            const lp_sm1 = b.loopBegin();
            const dsm1 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sm1, b.uLt(dsm1, h_dim));
            const mv1 = b.fma(c0, b.loadF32(b.addrF32(b0_row, dsm1)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, dsm1))));
            b.storeVar(sq_v, b.fma(mv1, mv1, b.loadVar(sq_v, tf32)));
            b.loopContinue(lp_sm1);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_sm1);
            const tot_sm = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
            const inv_sm = b.inverseSqrt(b.fadd(b.fdiv(tot_sm, h_f32), b.constF32(EPS_F32)));
            b.storeVar(d_v, lid);
            const lp_sm2 = b.loopBegin();
            const dsm2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sm2, b.uLt(dsm2, h_dim));
            const mv2 = b.fma(c0, b.loadF32(b.addrF32(b0_row, dsm2)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, dsm2))));
            const scm = b.fmul(mv2, inv_sm);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_m_rows[ri], dsm2), scm);
            } else {
                b.storeF32(b.addrF32(dst_m_rows[ri], dsm2), scm);
            }
            b.loopContinue(lp_sm2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_sm2);
        }
    }
    b.ifEnd(if_vec4);
    return try b.finish();
}

pub fn buildInk2LoopNormPairQkvF16(a: std.mem.Allocator) ![]u32 {
    return emitInk2LoopNormPairQkv(a, true);
}

pub fn buildInk2LoopNormPairQkvF32(a: std.mem.Allocator) ![]u32 {
    return emitInk2LoopNormPairQkv(a, false);
}

pub fn buildInk2LoopCtrlDown(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, GATE_RANK, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 2);
    const hm_base = b.loadSlot(0);
    const down_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const h2_dim = b.loadSlotU32Hi(3);
    const rank = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(rank, b.constU32(GATE_RANK)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const wave = b.shr32(lid, b.constU32(5));
    const lane = b.and32(lid, b.constU32(31));
    const x_row = b.addr2D(hm_base, row, h2_dim, b.constU32(0), 2);
    const w_row = b.addr2D(down_base, rank, h2_dim, b.constU32(0), 1);
    const k_vec8_elems = b.shl32(b.shr32(h2_dim, b.constU32(3)), b.constU32(3));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.shl32(lid, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, k_vec8_elems));
    const w_v4 = b.loadV4U32A(b.addrF16(w_row, k), 2);
    const x0 = b.loadV4F32A(b.addrF32(x_row, k), 4);
    const x1 = b.loadV4F32A(b.addrF32(x_row, b.uadd(k, b.constU32(4))), 4);
    var acc = b.loadVar(acc_v, tf32);
    inline for (0..2) |wi| {
        const p = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, @intCast(wi)));
        acc = b.fma(b.compositeExtract(tf32, x0, @intCast(wi * 2)), b.compositeExtract(tf32, p, 0), acc);
        acc = b.fma(b.compositeExtract(tf32, x0, @intCast(wi * 2 + 1)), b.compositeExtract(tf32, p, 1), acc);
    }
    inline for (0..2) |wi| {
        const p = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, @intCast(wi + 2)));
        acc = b.fma(b.compositeExtract(tf32, x1, @intCast(wi * 2)), b.compositeExtract(tf32, p, 0), acc);
        acc = b.fma(b.compositeExtract(tf32, x1, @intCast(wi * 2 + 1)), b.compositeExtract(tf32, p, 1), acc);
    }
    b.storeVar(acc_v, acc);
    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(512)));
    b.loopEnd(lp);
    const k_tail = b.uadd(k_vec8_elems, lid);
    const if_tail = b.ifBegin(b.uLt(k_tail, h2_dim));
    const xt = b.loadF32(b.addrF32(x_row, k_tail));
    const wt = b.loadF16AsF32(b.addrF16(w_row, k_tail));
    b.storeVar(acc_v, b.fma(xt, wt, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_tail);
    const wsum = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, wave, wsum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const tot = b.fadd(b.loadWorkgroup(shared_red, b.constU32(0)), b.loadWorkgroup(shared_red, b.constU32(1)));
    b.storeF32(b.addr2D(out_base, row, b.constU32(GATE_RANK), rank, 2), tot);
    b.ifEnd(if_t0);
    return try b.finish();
}

pub fn buildInk2LoopCtrlApply(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_zeta = b.declareWorkgroupArray(tf32, GATE_RANK);
    const h_base = b.loadSlot(0);
    const bank0_base = b.loadSlot(1);
    const bank1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const zeta_base = b.loadSlot(4);
    const forget_base = b.loadSlot(5);
    const gain_base = b.loadSlot(6);
    const out_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const h_dim = b.loadSlotU32Hi(8);
    const wg_d0 = b.shl32(b.workgroupIdX(), b.constU32(4));
    const row = b.workgroupIdY();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_d0, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const if_z = b.ifBegin(b.uLt(tid, b.constU32(GATE_RANK)));
    b.storeWorkgroup(shared_zeta, tid, b.loadF32(b.addr2D(zeta_base, row, b.constU32(GATE_RANK), tid, 2)));
    b.ifEnd(if_z);
    b.workgroupBarrier();
    // 8 contiguous lanes read one full 128-byte row of forget[d, 0..63] and gain[d, 0..63].
    const lane8 = b.and32(lx, b.constU32(7));
    const d_in_wave = b.shr32(lx, b.constU32(3));
    const d = b.uadd(wg_d0, b.uadd(b.shl32(ly, b.constU32(2)), d_in_wave));
    const rk = b.shl32(lane8, b.constU32(3));
    const d_ok = b.uLt(d, h_dim);
    const fg_p_v = b.declVarInit(tf32, b.constF32(0.0));
    const gn_p_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_in = b.ifBegin(d_ok);
    const wf_v4 = b.loadV4U32(b.addr2D(forget_base, d, b.constU32(GATE_RANK), rk, 1));
    const wg_v4 = b.loadV4U32(b.addr2D(gain_base, d, b.constU32(GATE_RANK), rk, 1));
    var fa_loc = b.constF32(0.0);
    var ga_loc = b.constF32(0.0);
    inline for (0..4) |wi| {
        const pf = b.unpackF16Pair(b.compositeExtract(tu32, wf_v4, @intCast(wi)));
        const pg = b.unpackF16Pair(b.compositeExtract(tu32, wg_v4, @intCast(wi)));
        const z0 = b.loadWorkgroup(shared_zeta, if (wi == 0) rk else b.uadd(rk, b.constU32(@intCast(wi * 2))));
        const z1 = b.loadWorkgroup(shared_zeta, b.uadd(rk, b.constU32(@intCast(wi * 2 + 1))));
        fa_loc = b.fma(b.compositeExtract(tf32, pf, 0), z0, fa_loc);
        fa_loc = b.fma(b.compositeExtract(tf32, pf, 1), z1, fa_loc);
        ga_loc = b.fma(b.compositeExtract(tf32, pg, 0), z0, ga_loc);
        ga_loc = b.fma(b.compositeExtract(tf32, pg, 1), z1, ga_loc);
    }
    b.storeVar(fg_p_v, fa_loc);
    b.storeVar(gn_p_v, ga_loc);
    b.ifEnd(if_in);
    // Uniform 8-lane subgroup reduction hoisted outside d_ok for zero divergent shuffles.
    var fa = b.loadVar(fg_p_v, tf32);
    var ga = b.loadVar(gn_p_v, tf32);
    inline for (.{ 4, 2, 1 }) |mask| {
        fa = b.fadd(fa, b.subgroupShuffleXor(tf32, fa, b.constU32(mask)));
        ga = b.fadd(ga, b.subgroupShuffleXor(tf32, ga, b.constU32(mask)));
    }
    const if_out = b.ifBegin(b.logicalAnd(d_ok, b.iEqual(lane8, b.constU32(0))));
    const f_val = emitSafeTanh(&b, fa);
    const g_val = emitSafeTanh(&b, ga);
    const hv = b.loadF32(b.addr2D(h_base, row, h_dim, d, 2));
    const mw_row = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
    const c0 = b.loadF32(mw_row);
    const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
    const b0v = b.loadF32(b.addr2D(bank0_base, row, h_dim, d, 2));
    const b1v = b.loadF32(b.addr2D(bank1_base, row, h_dim, d, 2));
    const mv = b.fma(c0, b0v, b.fmul(c1, b1v));
    const y_val = b.fma(b.fsub(b.constF32(1.0), f_val), hv, b.fmul(g_val, mv));
    b.storeF32(b.addr2D(out_base, row, h_dim, d, 2), y_val);
    b.ifEnd(if_out);
    return try b.finish();
}

pub fn buildInk2ShortConvAttnPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const p_base = b.loadSlot(3);
    const blocks_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const h_dim = b.loadSlotU32Hi(6);
    const boundary = b.loadSlotU32Lo(7);
    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, h_dim));
    b.ret();
    b.ifEnd(oob);
    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const div_c = b.constF32(CONV_STATIC_DIV_F32);
    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(h_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(h_dim, b.constU32(1)), c));
    const h0_v = b.declVarInit(tf32, b.loadF32(h0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(h1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(h2_addr));
    const is_bnd = b.iNotEqual(boundary, b.constU32(0));
    const b_slot = b.usub(boundary, b.constU32(1));
    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, rows));
    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);
    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(p_base, r, h_dim, c, 2));
    var if_bnd = b.ifBegin(is_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), conv_out);
    const blk_row = b.uadd(b.shl32(r, b.constU32(2)), b_slot);
    b.storeF32(b.addr2D(blocks_base, blk_row, h_dim, c, 2), pv);
    b.elseBegin(&if_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));
    b.ifEnd(if_bnd);
    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, cur);
    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeF32(h0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(h2_v, tf32));
    return try b.finish();
}
