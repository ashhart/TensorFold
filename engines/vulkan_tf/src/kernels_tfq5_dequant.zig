//! The TFQ5 block dequantization SPIR-V shader, to f16 or bf16.

const std = @import("std");
const spv = @import("spv.zig");
const tfq5 = @import("tfq5.zig");
const Builder = spv.Builder;
const WG_SIZE = @import("kernels_tfq5_emit.zig").WG_SIZE;
const INV_SQRT_128 = @import("kernels_tfq5_emit.zig").INV_SQRT_128;
const loadParamU32 = @import("kernels_tfq5_emit.zig").loadParamU32;
const emitTfq5DecodeLane8GlobalF16 = @import("kernels_tfq5_emit.zig").emitTfq5DecodeLane8GlobalF16;

// ============================================================================
// 5. spvTfq5DequantBlock: Block-128 TFQ5 -> FP16 or BF16 Dequantization Shader
//    Reuses existing Vulkan FP16/BF16 WMMA & SIMD GEMM kernels for prefill!
//    Exact 2D FWHT-128 in 32 KiB FP16 LDS (14 barriers total, zero global race).
//    Slots:
//      0=w_u32, 1=scales_f16, 2=lut_fp16, 3=su_f16, 4=sv_f16,
//      5=dst_u16_or_f16, 6=rowblk_rates_u8, 7=rowblk_word_offs_u64, 8=Tfq5DequantParams*
//    Grid: (C / 128, R / 128, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5DequantBlock(a: std.mem.Allocator, out_bf16: bool) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();

    // 128x128 FP16 block in LDS = 32 KiB (exact portable Vulkan limit, zero global temp)
    const sm_blk = b.declareWorkgroupArray(tf16, 128 * 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const lut_fp16_base = b.loadSlot(2);
    const su_base = b.loadSlot(3);
    const sv_base = b.loadSlot(4);
    const dst_base = b.loadSlot(5);
    const rb_rates_base = b.loadSlot(6);
    const rb_woffs_base = b.loadSlot(7);
    const params = b.loadSlot(8);

    const R = loadParamU32(&b, params, 0);
    const C = loadParamU32(&b, params, 4);
    const orig_R = loadParamU32(&b, params, 8);
    const orig_C = loadParamU32(&b, params, 12);
    const param_rate_x2 = loadParamU32(&b, params, 16);
    const flags = loadParamU32(&b, params, 20);
    const ldo = loadParamU32(&b, params, 24);

    const bc = b.workgroupIdX();
    const br = b.workgroupIdY();
    const tid = b.localIdX();

    const nbr = b.shr32(R, b.constU32(7));
    const nbc = b.shr32(C, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(br, nbr), b.uGe(bc, nbc)));
    b.ret();
    b.ifEnd(oob);

    const has_su = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(tfq5.flag_has_su)), b.constU32(0)),
        b.iNotEqual(su_base, b.constU64(0)),
    );
    const has_sv = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(tfq5.flag_has_sv)), b.constU32(0)),
        b.iNotEqual(sv_base, b.constU64(0)),
    );
    const is_mixed = b.iNotEqual(b.and32(flags, b.constU32(tfq5.flag_per_rowblk_rate)), b.constU32(0));

    const rate_v = b.declVarInit(tu32, param_rate_x2);
    const woff_v = b.declVarInit(tu64, b.constU64(0));
    var if_mix = b.ifBegin(is_mixed);
    b.storeVar(rate_v, b.uConvert(tu32, b.loadU8(b.addrU8(rb_rates_base, br))));
    b.storeVar(woff_v, b.loadU64(b.addrElem(rb_woffs_base, br, 3)));
    b.elseBegin(&if_mix);
    b.storeVar(woff_v, b.mulU64(b.mulU64(b.u32ToU64(br), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(param_rate_x2), 8)));
    b.ifEnd(if_mix);

    const eff_rate = b.loadVar(rate_v, tu32);
    const ke = b.shr32(eff_rate, b.constU32(1));
    const ko = b.shr32(b.uadd(eff_rate, b.constU32(1)), b.constU32(1));
    const tw = b.shl32(eff_rate, b.constU32(2));
    const tw_u64 = b.u32ToU64(tw);
    const blk_words_u64 = b.shlU64(tw_u64, 6);
    const blk_w_base = b.addU64(w_base, b.shlU64(b.addU64(b.loadVar(woff_v, tu64), b.mulU64(b.u32ToU64(bc), blk_words_u64)), 2));

    const fsc = b.loadF16AsF32(b.addrF16(scales_base, b.uadd(b.umul(br, nbc), bc)));
    const warp = b.shr32(tid, b.constU32(5)); // 0..7 -> tr8
    const lane = b.and32(tid, b.constU32(31)); // 0..31
    const r_lo = b.uadd(b.shl32(warp, b.constU32(4)), b.shr32(lane, b.constU32(2)));
    const r_hi = b.uadd(r_lo, b.constU32(8));
    const c_loc0 = b.shl32(b.and32(lane, b.constU32(3)), b.constU32(1));

    // Step 1: Decode all 64 tiles of the 128x128 super-block into sm_blk[128*128]
    const tc_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tc = b.loopBegin();
    const tc8 = b.loadVar(tc_v, tu32);
    b.loopCond(lp_tc, b.uLt(tc8, b.constU32(8)));

    const tile_idx = b.uadd(b.shl32(tc8, b.constU32(3)), warp);
    const tw_addr = b.addU64(blk_w_base, b.shlU64(b.mulU64(b.u32ToU64(tile_idx), tw_u64), 2));
    const wv = emitTfq5DecodeLane8GlobalF16(&b, tw_addr, lut_fp16_base, lane, eff_rate, ke, ko, tw);

    const c_base = b.uadd(b.shl32(tc8, b.constU32(4)), c_loc0);
    const row_lo_off = b.shl32(r_lo, b.constU32(7));
    const row_hi_off = b.shl32(r_hi, b.constU32(7));

    b.storeWorkgroup(sm_blk, b.uadd(row_lo_off, c_base), wv[0]);
    b.storeWorkgroup(sm_blk, b.uadd(row_lo_off, b.uadd(c_base, b.constU32(1))), wv[1]);
    b.storeWorkgroup(sm_blk, b.uadd(row_lo_off, b.uadd(c_base, b.constU32(8))), wv[2]);
    b.storeWorkgroup(sm_blk, b.uadd(row_lo_off, b.uadd(c_base, b.constU32(9))), wv[3]);
    b.storeWorkgroup(sm_blk, b.uadd(row_hi_off, c_base), wv[4]);
    b.storeWorkgroup(sm_blk, b.uadd(row_hi_off, b.uadd(c_base, b.constU32(1))), wv[5]);
    b.storeWorkgroup(sm_blk, b.uadd(row_hi_off, b.uadd(c_base, b.constU32(8))), wv[6]);
    b.storeWorkgroup(sm_blk, b.uadd(row_hi_off, b.uadd(c_base, b.constU32(9))), wv[7]);

    b.loopContinue(lp_tc);
    b.storeVar(tc_v, b.uadd(b.loadVar(tc_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tc);
    b.workgroupBarrier();

    const pair_id = b.and32(tid, b.constU32(63)); // 0..63 butterfly pair index
    const grp4 = b.shr32(tid, b.constU32(6)); // 0..3 stripe index
    const inv = b.constF32(INV_SQRT_128);

    // Step 2: 7-stage horizontal 1D FWHT-128 across all 128 rows (only 7 barriers total!)
    const iter_v = b.declVar(tu32);
    inline for (0..7) |stage| {
        const stride: u32 = @as(u32, 1) << stage;
        const mask: u32 = stride - 1;
        const blk_p = if (stage == 0) pair_id else b.shr32(pair_id, b.constU32(stage));
        const off_p = if (stage == 0) b.constU32(0) else b.and32(pair_id, b.constU32(mask));
        const c0 = b.uadd(b.shl32(blk_p, b.constU32(stage + 1)), off_p);
        const c1 = b.uadd(c0, b.constU32(stride));

        b.storeVar(iter_v, b.constU32(0));
        const lp_h = b.loopBegin();
        const rs = b.loadVar(iter_v, tu32);
        b.loopCond(lp_h, b.uLt(rs, b.constU32(32)));

        const r_idx = b.uadd(b.shl32(rs, b.constU32(2)), grp4);
        const r_off = b.shl32(r_idx, b.constU32(7));
        const p0 = b.uadd(r_off, c0);
        const p1 = b.uadd(r_off, c1);
        const u = b.fConvert(tf32, b.loadWorkgroup(sm_blk, p0));
        const v = b.fConvert(tf32, b.loadWorkgroup(sm_blk, p1));
        const a0 = if (stage == 6) b.fmul(b.fadd(u, v), inv) else b.fadd(u, v);
        const a1 = if (stage == 6) b.fmul(b.fsub(u, v), inv) else b.fsub(u, v);
        b.storeWorkgroup(sm_blk, p0, b.fConvert(tf16, a0));
        b.storeWorkgroup(sm_blk, p1, b.fConvert(tf16, a1));

        b.loopContinue(lp_h);
        b.storeVar(iter_v, b.uadd(b.loadVar(iter_v, tu32), b.constU32(1)));
        b.loopEnd(lp_h);
        b.workgroupBarrier();
    }

    // Step 3: 7-stage vertical 1D FWHT-128 across all 128 columns (7 barriers total!),
    // fusing `fsc * inv_sqrt_128 * sv[rg] * su[cg]` and writing directly to global FP16/BF16 dst.
    const br128 = b.shl32(br, b.constU32(7));
    const bc128 = b.shl32(bc, b.constU32(7));
    const fsc_inv = b.fmul(fsc, inv);

    inline for (0..7) |stage| {
        const stride: u32 = @as(u32, 1) << stage;
        const mask: u32 = stride - 1;
        const blk_p = if (stage == 0) pair_id else b.shr32(pair_id, b.constU32(stage));
        const off_p = if (stage == 0) b.constU32(0) else b.and32(pair_id, b.constU32(mask));
        const r0 = b.uadd(b.shl32(blk_p, b.constU32(stage + 1)), off_p);
        const r1 = b.uadd(r0, b.constU32(stride));
        const r0_off = b.shl32(r0, b.constU32(7));
        const r1_off = b.shl32(r1, b.constU32(7));

        if (stage < 6) {
            b.storeVar(iter_v, b.constU32(0));
            const lp_v = b.loopBegin();
            const cs = b.loadVar(iter_v, tu32);
            b.loopCond(lp_v, b.uLt(cs, b.constU32(32)));

            const c_idx = b.uadd(b.shl32(cs, b.constU32(2)), grp4);
            const p0 = b.uadd(r0_off, c_idx);
            const p1 = b.uadd(r1_off, c_idx);
            const u = b.fConvert(tf32, b.loadWorkgroup(sm_blk, p0));
            const v = b.fConvert(tf32, b.loadWorkgroup(sm_blk, p1));
            b.storeWorkgroup(sm_blk, p0, b.fConvert(tf16, b.fadd(u, v)));
            b.storeWorkgroup(sm_blk, p1, b.fConvert(tf16, b.fsub(u, v)));

            b.loopContinue(lp_v);
            b.storeVar(iter_v, b.uadd(b.loadVar(iter_v, tu32), b.constU32(1)));
            b.loopEnd(lp_v);
            b.workgroupBarrier();
        } else {
            const rg0 = b.uadd(br128, r0);
            const rg1 = b.uadd(br128, r1);
            const sv0_v = b.declVarInit(tf32, b.constF32(1.0));
            const sv1_v = b.declVarInit(tf32, b.constF32(1.0));
            const if_sv = b.ifBegin(has_sv);
            const if_sv0 = b.ifBegin(b.uLt(rg0, orig_R));
            b.storeVar(sv0_v, b.loadF16AsF32(b.addrF16(sv_base, rg0)));
            b.ifEnd(if_sv0);
            const if_sv1 = b.ifBegin(b.uLt(rg1, orig_R));
            b.storeVar(sv1_v, b.loadF16AsF32(b.addrF16(sv_base, rg1)));
            b.ifEnd(if_sv1);
            b.ifEnd(if_sv);
            const sc0 = b.fmul(fsc_inv, b.loadVar(sv0_v, tf32));
            const sc1 = b.fmul(fsc_inv, b.loadVar(sv1_v, tf32));

            b.storeVar(iter_v, b.constU32(0));
            const lp_vf = b.loopBegin();
            const cs = b.loadVar(iter_v, tu32);
            b.loopCond(lp_vf, b.uLt(cs, b.constU32(32)));

            const c_idx = b.uadd(b.shl32(cs, b.constU32(2)), grp4);
            const cg = b.uadd(bc128, c_idx);
            const if_inc = b.ifBegin(b.uLt(cg, orig_C));

            const su_v = b.declVarInit(tf32, b.constF32(1.0));
            const if_su = b.ifBegin(has_su);
            b.storeVar(su_v, b.loadF16AsF32(b.addrF16(su_base, cg)));
            b.ifEnd(if_su);
            const suv = b.loadVar(su_v, tf32);

            const u = b.fConvert(tf32, b.loadWorkgroup(sm_blk, b.uadd(r0_off, c_idx)));
            const v = b.fConvert(tf32, b.loadWorkgroup(sm_blk, b.uadd(r1_off, c_idx)));
            const w0 = b.fmul(b.fadd(u, v), b.fmul(sc0, suv));
            const w1 = b.fmul(b.fsub(u, v), b.fmul(sc1, suv));

            const if_r0 = b.ifBegin(b.uLt(rg0, orig_R));
            const dst0 = b.addr2D(dst_base, rg0, ldo, cg, 1);
            if (out_bf16) {
                b.storeF32AsBf16(dst0, w0);
            } else {
                b.storeF32AsF16(dst0, b.fClamp(w0, b.constF32(-65504.0), b.constF32(65504.0)));
            }
            b.ifEnd(if_r0);

            const if_r1 = b.ifBegin(b.uLt(rg1, orig_R));
            const dst1 = b.addr2D(dst_base, rg1, ldo, cg, 1);
            if (out_bf16) {
                b.storeF32AsBf16(dst1, w1);
            } else {
                b.storeF32AsF16(dst1, b.fClamp(w1, b.constF32(-65504.0), b.constF32(65504.0)));
            }
            b.ifEnd(if_r1);

            b.ifEnd(if_inc);

            b.loopContinue(lp_vf);
            b.storeVar(iter_v, b.uadd(b.loadVar(iter_v, tu32), b.constU32(1)));
            b.loopEnd(lp_vf);
        }
    }

    return try b.finish();
}
