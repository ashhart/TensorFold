//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_RES_NORM_F16 = module_owner.ATTN_RES_NORM_F16;
const Builder = module_owner.Builder;
const EPS_F32 = module_owner.EPS_F32;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const LOOP_MSG_COUNT = module_owner.LOOP_MSG_COUNT;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitWgSum256 = module_owner.emitWgSum256;
const loopCondDontUnroll = module_owner.loopCondDontUnroll;
const packV4F32ToV2U32 = module_owner.packV4F32ToV2U32;
pub fn buildInk2AttnRes(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const zero_v4 = b.constNull(tv4f32);
    const shared_sq = b.declareWorkgroupArray(tf32, 64);
    const shared_dq = b.declareWorkgroupArray(tf32, 64);
    const shared_inv = b.declareWorkgroupArray(tf32, 8);
    const shared_logit = b.declareWorkgroupArray(tf32, 8);
    const shared_coeff = b.declareWorkgroupArray(tf32, 8);
    const blocks_base = b.loadSlot(0);
    const partial_base = b.loadSlot(1);
    const queries_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const n_blocks = b.loadSlotU32Lo(5);
    const n_queries = b.loadSlotU32Hi(5);
    const norm_w_base = b.loadSlot(6);
    const apply_norm = b.loadSlotU32Lo(7);
    const norm_w_stride = b.loadSlotU32Hi(7);
    const do_norm = b.iNotEqual(apply_norm, b.constU32(0));
    const out_f16 = b.iEqual(apply_norm, b.constU32(ATTN_RES_NORM_F16));
    const q_idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(q_idx, n_queries), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const n_sources = b.uMin(tu32, b.uadd(n_blocks, b.constU32(1)), b.constU32(8));
    const h_f32 = b.uToF(tf32, h_dim);
    const inv_sqrt_h = b.fdiv(b.constF32(1.0), b.sqrt(h_f32));
    const h64 = b.u32ToU64(h_dim);
    const row_bytes = b.shlU64(h64, 2);
    const q_row = b.addr2D(queries_base, q_idx, h_dim, b.constU32(0), 2);
    const partial_row = b.addr2D(partial_base, row, h_dim, b.constU32(0), 2);
    const blk_row_base = b.addrOff(blocks_base, b.shlU64(b.mulU64(b.u32ToU64(row), b.shlU64(h64, 2)), 2));
    const out_row_idx = b.uadd(b.umul(q_idx, rows), row);
    const out_row = b.addr2D(out_base, out_row_idx, h_dim, b.constU32(0), 2);
    const out_row_f16 = b.addr2D(out_base, out_row_idx, h_dim, b.constU32(0), 1);
    const h_aligned4 = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const h_le_3072 = b.uLe(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE));
    const nw_ok = b.logicalOr(b.iEqual(apply_norm, b.constU32(0)), b.iEqual(b.and32(norm_w_stride, b.constU32(3)), b.constU32(0)));
    const fast_v4 = b.logicalAnd(b.logicalAnd(h_aligned4, h_le_3072), nw_ok);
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
    var reg_v4: [3]u32 = undefined;
    inline for (0..3) |ki| {
        reg_v4[ki] = b.declVarInit(tv4f32, zero_v4);
    }
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(256), sg_size), b.constU32(1));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const d_v = b.declVar(tu32);
    const sq_v = b.declVar(tf32);
    const dq_v = b.declVar(tf32);
    const j_v = b.declVar(tu32);
    const acc_sq_v = b.declVar(tf32);
    const acc_dq_v = b.declVar(tf32);
    // Preload q_row once into 3 v4f32 registers across all n_sources on the fast path.
    const if_q_pre = b.ifBegin(fast_v4);
    inline for (0..3) |ki| {
        const if_in = b.ifBegin(in_k[ki]);
        b.storeVar(reg_v4[ki], b.loadV4F32(b.addrF32(q_row, d_k[ki])));
        b.ifEnd(if_in);
    }
    b.ifEnd(if_q_pre);
    const lp_src = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    loopCondDontUnroll(&b, lp_src, b.uLt(s, n_sources));
    const blk_src = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(s), row_bytes));
    const src_row = b.select(tu64, b.uLt(s, n_blocks), blk_src, partial_row);
    b.storeVar(sq_v, b.constF32(0.0));
    b.storeVar(dq_v, b.constF32(0.0));
    var if_p1_v4 = b.ifBegin(fast_v4);
    {
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            const xv = b.loadV4F32(b.addrF32(src_row, d_k[ki]));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
            b.storeVar(dq_v, b.fadd(b.loadVar(dq_v, tf32), b.dot(b.loadVar(reg_v4[ki], tv4f32), xv)));
            b.ifEnd(if_in);
        }
    }
    b.elseBegin(&if_p1_v4);
    {
        b.storeVar(d_v, lid);
        const lp_d1 = b.loopBegin();
        const d1 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_d1, b.uLt(d1, h_dim));
        const xv = b.loadF32(b.addrF32(src_row, d1));
        const qv = b.loadF32(b.addrF32(q_row, d1));
        b.storeVar(sq_v, b.fma(xv, xv, b.loadVar(sq_v, tf32)));
        b.storeVar(dq_v, b.fma(qv, xv, b.loadVar(dq_v, tf32)));
        b.loopContinue(lp_d1);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_d1);
    }
    b.ifEnd(if_p1_v4);
    const sg_sq = b.subgroupFAdd(b.loadVar(sq_v, tf32));
    const sg_dq = b.subgroupFAdd(b.loadVar(dq_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_sq, sg_id, sg_sq);
    b.storeWorkgroup(shared_dq, sg_id, sg_dq);
    b.ifEnd(if_l0);
    b.workgroupBarrier();
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    b.storeVar(acc_sq_v, b.constF32(0.0));
    b.storeVar(acc_dq_v, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_sg = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_sg, b.uLt(j, num_sg));
    b.storeVar(acc_sq_v, b.fadd(b.loadVar(acc_sq_v, tf32), b.loadWorkgroup(shared_sq, j)));
    b.storeVar(acc_dq_v, b.fadd(b.loadVar(acc_dq_v, tf32), b.loadWorkgroup(shared_dq, j)));
    b.loopContinue(lp_sg);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sg);
    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(acc_sq_v, tf32), h_f32), b.constF32(EPS_F32)));
    const logit = b.fmul(b.fmul(b.loadVar(acc_dq_v, tf32), inv_rms), inv_sqrt_h);
    b.storeWorkgroup(shared_inv, s, inv_rms);
    b.storeWorkgroup(shared_logit, s, logit);
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    b.loopContinue(lp_src);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_src);
    // Thread 0 computes softmax over n_sources logits and fuses inv_rms into shared_coeff.
    const if_sm = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const max_v = b.declVarInit(tf32, b.loadWorkgroup(shared_logit, b.constU32(0)));
    b.storeVar(j_v, b.constU32(1));
    const lp_mx = b.loopBegin();
    const jm = b.loadVar(j_v, tu32);
    b.loopCond(lp_mx, b.uLt(jm, n_sources));
    b.storeVar(max_v, b.fMax(b.loadVar(max_v, tf32), b.loadWorkgroup(shared_logit, jm)));
    b.loopContinue(lp_mx);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_mx);
    const m_val = b.loadVar(max_v, tf32);
    const sum_e_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_ex = b.loopBegin();
    const je = b.loadVar(j_v, tu32);
    b.loopCond(lp_ex, b.uLt(je, n_sources));
    const ev = b.exp(b.fsub(b.loadWorkgroup(shared_logit, je), m_val));
    b.storeWorkgroup(shared_coeff, je, ev);
    b.storeVar(sum_e_v, b.fadd(b.loadVar(sum_e_v, tf32), ev));
    b.loopContinue(lp_ex);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_ex);
    const inv_sum = b.fdiv(b.constF32(1.0), b.loadVar(sum_e_v, tf32));
    b.storeVar(j_v, b.constU32(0));
    const lp_cf = b.loopBegin();
    const jc = b.loadVar(j_v, tu32);
    b.loopCond(lp_cf, b.uLt(jc, n_sources));
    const w_norm = b.fmul(b.loadWorkgroup(shared_coeff, jc), inv_sum);
    b.storeWorkgroup(shared_coeff, jc, b.fmul(w_norm, b.loadWorkgroup(shared_inv, jc)));
    b.loopContinue(lp_cf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_cf);
    b.ifEnd(if_sm);
    b.workgroupBarrier();
    // Pass 2 and optional fused RMSNorm: keep y_v4 pinned in VGPRs on fast path with zero LDS round-trip.
    var if_p2_v4 = b.ifBegin(fast_v4);
    {
        inline for (0..3) |ki| {
            b.storeVar(reg_v4[ki], zero_v4);
        }
        b.storeVar(s_v, b.constU32(0));
        const lp_mix_v4 = b.loopBegin();
        const sm = b.loadVar(s_v, tu32);
        loopCondDontUnroll(&b, lp_mix_v4, b.uLt(sm, n_sources));
        const blk_m = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(sm), row_bytes));
        const src_m = b.select(tu64, b.uLt(sm, n_blocks), blk_m, partial_row);
        const coeff = b.loadWorkgroup(shared_coeff, sm);
        const coeff_v4 = b.compositeConstruct(tv4f32, &.{ coeff, coeff, coeff, coeff });
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            const xv = b.loadV4F32(b.addrF32(src_m, d_k[ki]));
            b.storeVar(reg_v4[ki], b.fmaT(tv4f32, coeff_v4, xv, b.loadVar(reg_v4[ki], tv4f32)));
            b.ifEnd(if_in);
        }
        b.loopContinue(lp_mix_v4);
        b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
        b.loopEnd(lp_mix_v4);
        var if_norm_v4 = b.ifBegin(do_norm);
        {
            b.storeVar(sq_v, b.constF32(0.0));
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const yv = b.loadVar(reg_v4[ki], tv4f32);
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(yv, yv)));
                b.ifEnd(if_in);
            }
            const tot_sq_y = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
            const inv_y = b.inverseSqrt(b.fadd(b.fdiv(tot_sq_y, h_f32), b.constF32(EPS_F32)));
            const nw_row = b.addr2D(norm_w_base, q_idx, norm_w_stride, b.constU32(0), 2);
            var if_f16_v4 = b.ifBegin(out_f16);
            {
                inline for (0..3) |ki| {
                    const if_in = b.ifBegin(in_k[ki]);
                    const yv = b.loadVar(reg_v4[ki], tv4f32);
                    const nwv = b.loadV4F32(b.addrF32(nw_row, d_k[ki]));
                    const normed = b.fmulT(tv4f32, b.vecTimesScalar(tv4f32, yv, inv_y), nwv);
                    b.storeV2U32(b.addrF16(out_row_f16, d_k[ki]), packV4F32ToV2U32(&b, normed));
                    b.ifEnd(if_in);
                }
            }
            b.elseBegin(&if_f16_v4);
            {
                inline for (0..3) |ki| {
                    const if_in = b.ifBegin(in_k[ki]);
                    const yv = b.loadVar(reg_v4[ki], tv4f32);
                    const nwv = b.loadV4F32(b.addrF32(nw_row, d_k[ki]));
                    const normed = b.fmulT(tv4f32, b.vecTimesScalar(tv4f32, yv, inv_y), nwv);
                    b.storeV4F32(b.addrF32(out_row, d_k[ki]), normed);
                    b.ifEnd(if_in);
                }
            }
            b.ifEnd(if_f16_v4);
        }
        b.elseBegin(&if_norm_v4);
        {
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                b.storeV4F32(b.addrF32(out_row, d_k[ki]), b.loadVar(reg_v4[ki], tv4f32));
                b.ifEnd(if_in);
            }
        }
        b.ifEnd(if_norm_v4);
    }
    b.elseBegin(&if_p2_v4);
    {
        const out_acc_v = b.declVar(tf32);
        b.storeVar(sq_v, b.constF32(0.0));
        b.storeVar(d_v, lid);
        const lp_out = b.loopBegin();
        const d2 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_out, b.uLt(d2, h_dim));
        b.storeVar(out_acc_v, b.constF32(0.0));
        b.storeVar(s_v, b.constU32(0));
        const lp_mix = b.loopBegin();
        const sm = b.loadVar(s_v, tu32);
        loopCondDontUnroll(&b, lp_mix, b.uLt(sm, n_sources));
        const blk_m = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(sm), row_bytes));
        const src_m = b.select(tu64, b.uLt(sm, n_blocks), blk_m, partial_row);
        const coeff = b.loadWorkgroup(shared_coeff, sm);
        b.storeVar(out_acc_v, b.fma(coeff, b.loadF32(b.addrF32(src_m, d2)), b.loadVar(out_acc_v, tf32)));
        b.loopContinue(lp_mix);
        b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
        b.loopEnd(lp_mix);
        const y_val = b.loadVar(out_acc_v, tf32);
        const if_wr_raw = b.ifBegin(b.logicalNot(out_f16));
        b.storeF32(b.addrF32(out_row, d2), y_val);
        b.ifEnd(if_wr_raw);
        b.storeVar(sq_v, b.fma(y_val, y_val, b.loadVar(sq_v, tf32)));
        b.loopContinue(lp_out);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_out);
        const if_norm = b.ifBegin(do_norm);
        const tot_sq_y = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
        const inv_y = b.inverseSqrt(b.fadd(b.fdiv(tot_sq_y, h_f32), b.constF32(EPS_F32)));
        const nw_row = b.addr2D(norm_w_base, q_idx, norm_w_stride, b.constU32(0), 2);
        b.storeVar(d_v, lid);
        const lp_n = b.loopBegin();
        const dn = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_n, b.uLt(dn, h_dim));
        const nw = b.loadF32(b.addrF32(nw_row, dn));
        var if_out_f16 = b.ifBegin(out_f16);
        {
            b.storeVar(out_acc_v, b.constF32(0.0));
            b.storeVar(s_v, b.constU32(0));
            const lp_mix2 = b.loopBegin();
            const sm2 = b.loadVar(s_v, tu32);
            loopCondDontUnroll(&b, lp_mix2, b.uLt(sm2, n_sources));
            const blk_m2 = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(sm2), row_bytes));
            const src_m2 = b.select(tu64, b.uLt(sm2, n_blocks), blk_m2, partial_row);
            const coeff2 = b.loadWorkgroup(shared_coeff, sm2);
            b.storeVar(out_acc_v, b.fma(coeff2, b.loadF32(b.addrF32(src_m2, dn)), b.loadVar(out_acc_v, tf32)));
            b.loopContinue(lp_mix2);
            b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
            b.loopEnd(lp_mix2);
            const normed_f16 = b.fmul(b.fmul(b.loadVar(out_acc_v, tf32), inv_y), nw);
            b.storeF16(b.addrF16(out_row_f16, dn), b.fConvert(tf16, normed_f16));
        }
        b.elseBegin(&if_out_f16);
        {
            const yv = b.loadF32(b.addrF32(out_row, dn));
            b.storeF32(b.addrF32(out_row, dn), b.fmul(b.fmul(yv, inv_y), nw));
        }
        b.ifEnd(if_out_f16);
        b.loopContinue(lp_n);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_n);
        b.ifEnd(if_norm);
    }
    b.ifEnd(if_p2_v4);
    return try b.finish();
}

pub fn buildInk2LoopMessages(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_b0 = b.declareWorkgroupArray(tf32, HIDDEN_SIZE);
    const shared_b1 = b.declareWorkgroupArray(tf32, HIDDEN_SIZE);
    const shared_red = b.declareWorkgroupArray(tf32, 512);
    const shared_inv = b.declareWorkgroupArray(tf32, 2);
    const blocks_base = b.loadSlot(0);
    const p_base = b.loadSlot(1);
    const queries_base = b.loadSlot(2);
    const bank0_norm_base = b.loadSlot(3);
    const bank1_norm_base = b.loadSlot(4);
    const msg_weights_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const h_dim = b.loadSlotU32Hi(6);
    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const h_f32 = b.uToF(tf32, h_dim);
    const inv_sqrt_h = b.fdiv(b.constF32(1.0), b.sqrt(h_f32));
    const b0_src_row = b.addr2D(blocks_base, row, b.shl32(h_dim, b.constU32(2)), b.shl32(h_dim, b.constU32(1)), 2);
    const b1_src_row = b.addr2D(p_base, row, h_dim, b.constU32(0), 2);
    const b0_dst_row = b.addr2D(bank0_norm_base, row, h_dim, b.constU32(0), 2);
    const b1_dst_row = b.addr2D(bank1_norm_base, row, h_dim, b.constU32(0), 2);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(VEC_WG_SIZE), sg_size), b.constU32(1));
    // Stage blocks[row, 2, :] and p[row, :] once in LDS and compute their RMS normalization scales.
    const sq0_v = b.declVarInit(tf32, b.constF32(0.0));
    const sq1_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const lp_stage = b.loopBegin();
    const ds = b.loadVar(d_v, tu32);
    b.loopCond(lp_stage, b.uLt(ds, h_dim));
    const v0 = b.loadF32(b.addrF32(b0_src_row, ds));
    const v1 = b.loadF32(b.addrF32(b1_src_row, ds));
    b.storeWorkgroup(shared_b0, ds, v0);
    b.storeWorkgroup(shared_b1, ds, v1);
    b.storeVar(sq0_v, b.fma(v0, v0, b.loadVar(sq0_v, tf32)));
    b.storeVar(sq1_v, b.fma(v1, v1, b.loadVar(sq1_v, tf32)));
    b.loopContinue(lp_stage);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_stage);
    const sg_sq0 = b.subgroupFAdd(b.loadVar(sq0_v, tf32));
    const sg_sq1 = b.subgroupFAdd(b.loadVar(sq1_v, tf32));
    const if_sq_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sq0);
    b.storeWorkgroup(shared_red, b.uadd(sg_id, b.constU32(64)), sg_sq1);
    b.ifEnd(if_sq_l0);
    b.workgroupBarrier();
    const j_v = b.declVar(tu32);
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const t_sq0 = b.declVarInit(tf32, b.constF32(0.0));
    const t_sq1 = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_sq = b.loopBegin();
    const j0 = b.loadVar(j_v, tu32);
    b.loopCond(lp_sq, b.uLt(j0, num_sg));
    b.storeVar(t_sq0, b.fadd(b.loadVar(t_sq0, tf32), b.loadWorkgroup(shared_red, j0)));
    b.storeVar(t_sq1, b.fadd(b.loadVar(t_sq1, tf32), b.loadWorkgroup(shared_red, b.uadd(j0, b.constU32(64)))));
    b.loopContinue(lp_sq);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sq);
    b.storeWorkgroup(shared_inv, b.constU32(0), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(t_sq0, tf32), h_f32), b.constF32(EPS_F32))));
    b.storeWorkgroup(shared_inv, b.constU32(1), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(t_sq1, tf32), h_f32), b.constF32(EPS_F32))));
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    const inv0 = b.loadWorkgroup(shared_inv, b.constU32(0));
    const inv1 = b.loadWorkgroup(shared_inv, b.constU32(1));
    b.storeVar(d_v, lid);
    const lp_norm = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_norm, b.uLt(dn, h_dim));
    const n0 = b.fmul(b.loadWorkgroup(shared_b0, dn), inv0);
    const n1 = b.fmul(b.loadWorkgroup(shared_b1, dn), inv1);
    b.storeWorkgroup(shared_b0, dn, n0);
    b.storeWorkgroup(shared_b1, dn, n1);
    b.storeF32(b.addrF32(b0_dst_row, dn), n0);
    b.storeF32(b.addrF32(b1_dst_row, dn), n1);
    b.loopContinue(lp_norm);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_norm);
    b.workgroupBarrier();
    // Process all 48 entries in 12 DontUnroll batches of 4, emitting only 2-float softmax weights (c0, c1).
    var dq0_vars: [4]u32 = undefined;
    var dq1_vars: [4]u32 = undefined;
    inline for (0..4) |ri| {
        dq0_vars[ri] = b.declVar(tf32);
        dq1_vars[ri] = b.declVar(tf32);
    }
    const batch_v = b.declVarInit(tu32, b.constU32(0));
    const lp_batch = b.loopBegin();
    const batch = b.loadVar(batch_v, tu32);
    loopCondDontUnroll(&b, lp_batch, b.uLt(batch, b.constU32(LOOP_MSG_COUNT / 4)));
    const e_base = b.shl32(batch, b.constU32(2));
    var q_rows: [4]u32 = undefined;
    inline for (0..4) |ri| {
        const entry = if (ri == 0) e_base else b.uadd(e_base, b.constU32(@intCast(ri)));
        q_rows[ri] = b.addr2D(queries_base, entry, h_dim, b.constU32(0), 2);
        b.storeVar(dq0_vars[ri], b.constF32(0.0));
        b.storeVar(dq1_vars[ri], b.constF32(0.0));
    }
    b.storeVar(d_v, lid);
    const lp_dot = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    loopCondDontUnroll(&b, lp_dot, b.uLt(dd, h_dim));
    const z0_d = b.loadWorkgroup(shared_b0, dd);
    const z1_d = b.loadWorkgroup(shared_b1, dd);
    inline for (0..4) |ri| {
        const qv = b.loadF32(b.addrF32(q_rows[ri], dd));
        b.storeVar(dq0_vars[ri], b.fma(qv, z0_d, b.loadVar(dq0_vars[ri], tf32)));
        b.storeVar(dq1_vars[ri], b.fma(qv, z1_d, b.loadVar(dq1_vars[ri], tf32)));
    }
    b.loopContinue(lp_dot);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_dot);
    var sg_dq0: [4]u32 = undefined;
    var sg_dq1: [4]u32 = undefined;
    inline for (0..4) |ri| {
        sg_dq0[ri] = b.subgroupFAdd(b.loadVar(dq0_vars[ri], tf32));
        sg_dq1[ri] = b.subgroupFAdd(b.loadVar(dq1_vars[ri], tf32));
    }
    const if_rl0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..4) |ri| {
        const off0 = if (ri == 0) sg_id else b.uadd(sg_id, b.constU32(@intCast(ri * 64)));
        const off1 = b.uadd(sg_id, b.constU32(@intCast((ri + 4) * 64)));
        b.storeWorkgroup(shared_red, off0, sg_dq0[ri]);
        b.storeWorkgroup(shared_red, off1, sg_dq1[ri]);
    }
    b.ifEnd(if_rl0);
    b.workgroupBarrier();
    const if_sm = b.ifBegin(b.uLt(lid, b.constU32(4)));
    const base0 = b.shl32(lid, b.constU32(6));
    const base1 = b.shl32(b.uadd(lid, b.constU32(4)), b.constU32(6));
    const t0_v = b.declVarInit(tf32, b.constF32(0.0));
    const t1_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_red = b.loopBegin();
    const jr = b.loadVar(j_v, tu32);
    b.loopCond(lp_red, b.uLt(jr, num_sg));
    b.storeVar(t0_v, b.fadd(b.loadVar(t0_v, tf32), b.loadWorkgroup(shared_red, b.uadd(base0, jr))));
    b.storeVar(t1_v, b.fadd(b.loadVar(t1_v, tf32), b.loadWorkgroup(shared_red, b.uadd(base1, jr))));
    b.loopContinue(lp_red);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_red);
    const w0 = b.fmul(b.loadVar(t0_v, tf32), inv_sqrt_h);
    const w1 = b.fmul(b.loadVar(t1_v, tf32), inv_sqrt_h);
    const m_val = b.fMax(w0, w1);
    const e0 = b.exp(b.fsub(w0, m_val));
    const e1 = b.exp(b.fsub(w1, m_val));
    const inv_s = b.fdiv(b.constF32(1.0), b.fadd(e0, e1));
    const entry_l = b.uadd(e_base, lid);
    const pair_idx = b.addU64(b.mulU64(b.u32ToU64(entry_l), b.u32ToU64(rows)), b.u32ToU64(row));
    const mw_addr = b.addrOff(msg_weights_base, b.shlU64(pair_idx, 3));
    b.storeF32(mw_addr, b.fmul(e0, inv_s));
    b.storeF32(b.addrOff(mw_addr, b.constU64(4)), b.fmul(e1, inv_s));
    b.ifEnd(if_sm);
    b.workgroupBarrier();
    b.loopContinue(lp_batch);
    b.storeVar(batch_v, b.uadd(b.loadVar(batch_v, tu32), b.constU32(1)));
    b.loopEnd(lp_batch);
    return try b.finish();
}
