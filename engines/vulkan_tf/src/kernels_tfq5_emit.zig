//! TFQ5 shader building blocks: workgroup constants, parameter loads, LUT and FWHT steps, lane decodes, row-block GEMV.

const spv = @import("spv.zig");
const tfq5 = @import("tfq5.zig");
const Builder = spv.Builder;

pub const WG_SIZE: u32 = 256;
pub const INV_SQRT_128: f32 = 0.08838834764831845;

// Flags for Tfq5MoeParams.flags
pub const TFQ5_MOE_FLAG_X_BF16: u32 = 1 << 0;
pub const TFQ5_MOE_FLAG_ROUND_BF16: u32 = 1 << 1;

pub fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn emitBf16RoundF32(b: *Builder, x_f32: u32) u32 {
    return b.bf16ToF32(b.f32ToBf16(x_f32));
}

pub fn emitLoadWeightDynamic(b: *Builder, base_addr: u32, idx_u32: u32, dtype_u32: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVar(tf32);
    var if0 = b.ifBegin(b.iEqual(dtype_u32, b.constU32(0)));
    b.storeVar(out_v, b.loadF32(b.addrF32(base_addr, idx_u32)));
    b.elseBegin(&if0);
    var if1 = b.ifBegin(b.iEqual(dtype_u32, b.constU32(1)));
    b.storeVar(out_v, b.loadF16AsF32(b.addrF16(base_addr, idx_u32)));
    b.elseBegin(&if1);
    b.storeVar(out_v, b.loadBf16AsF32(b.addrU16(base_addr, idx_u32)));
    b.ifEnd(if1);
    b.ifEnd(if0);
    return b.loadVar(out_v, tf32);
}

// Cooperatively load lut_fp16[2048] -> sm_lut[2048] f32 across 256 threads.
pub fn emitLoadLutToLds(b: *Builder, lut_fp16_addr: u32, sm_lut: u32, tid: u32) void {
    inline for (0..8) |s| {
        const idx = if (s == 0) tid else b.uadd(tid, b.constU32(s * 256));
        const val = b.loadF16AsF32(b.addrF16(lut_fp16_addr, idx));
        b.storeWorkgroup(sm_lut, idx, val);
    }
    b.workgroupBarrier();
}

// Wave-agnostic 2-barrier orthonormal FWHT-128 in LDS (0-ULP match to 7-stage butterfly tree).
fn emitLdsFwht128(b: *Builder, sm_buf: u32, tid: u32) void {
    const inv = b.constF32(INV_SQRT_128);

    // Group 1 (stages 0..2): 16 threads reduce disjoint 8-element blocks in registers.
    const if_g1 = b.ifBegin(b.uLt(tid, b.constU32(16)));
    const base8 = b.shl32(tid, b.constU32(3));
    var x: [8]u32 = undefined;
    inline for (0..8) |i| {
        const idx = if (i == 0) base8 else b.uadd(base8, b.constU32(@intCast(i)));
        x[i] = b.loadWorkgroup(sm_buf, idx);
    }
    inline for (0..3) |stage| {
        const stride: usize = @as(usize, 1) << stage;
        var k: usize = 0;
        while (k < 8) : (k += stride * 2) {
            for (0..stride) |j| {
                const u = x[k + j];
                const v = x[k + j + stride];
                x[k + j] = b.fadd(u, v);
                x[k + j + stride] = b.fsub(u, v);
            }
        }
    }
    inline for (0..8) |i| {
        const idx = if (i == 0) base8 else b.uadd(base8, b.constU32(@intCast(i)));
        b.storeWorkgroup(sm_buf, idx, x[i]);
    }
    b.ifEnd(if_g1);
    b.workgroupBarrier();

    // Group 2 (stages 3..6): 8 threads reduce disjoint stride-8 slices and scale by 1/sqrt(128).
    const if_g2 = b.ifBegin(b.uLt(tid, b.constU32(8)));
    var y: [16]u32 = undefined;
    inline for (0..16) |i| {
        const idx = if (i == 0) tid else b.uadd(tid, b.constU32(@intCast(i * 8)));
        y[i] = b.loadWorkgroup(sm_buf, idx);
    }
    inline for (0..4) |stage| {
        const stride: usize = @as(usize, 1) << stage;
        var k: usize = 0;
        while (k < 16) : (k += stride * 2) {
            for (0..stride) |j| {
                const u = y[k + j];
                const v = y[k + j + stride];
                const s0 = b.fadd(u, v);
                const s1 = b.fsub(u, v);
                if (stage == 3) {
                    y[k + j] = b.fmul(s0, inv);
                    y[k + j + stride] = b.fmul(s1, inv);
                } else {
                    y[k + j] = s0;
                    y[k + j + stride] = s1;
                }
            }
        }
    }
    inline for (0..16) |i| {
        const idx = if (i == 0) tid else b.uadd(tid, b.constU32(@intCast(i * 8)));
        b.storeWorkgroup(sm_buf, idx, y[i]);
    }
    b.ifEnd(if_g2);
    b.workgroupBarrier();
}

// Exact 3-barrier radix-16 binary-tree 256-thread sum in LDS (0-ULP match to 8-stage tree, WAR-safe).
pub fn emitLdsSum256(b: *Builder, val_f32: u32, sm_red: u32, tid: u32) u32 {
    b.storeWorkgroup(sm_red, tid, val_f32);
    b.workgroupBarrier();

    // Stage A (steps 128..16): 16 threads fold 16 stride-16 elements in exact binary tree order.
    const if_s1 = b.ifBegin(b.uLt(tid, b.constU32(16)));
    var a: [16]u32 = undefined;
    inline for (0..16) |k| {
        const idx = if (k == 0) tid else b.uadd(tid, b.constU32(@intCast(k * 16)));
        a[k] = b.loadWorkgroup(sm_red, idx);
    }
    inline for (.{ 8, 4, 2, 1 }) |half| {
        for (0..half) |k| {
            a[k] = b.fadd(a[k], a[k + half]);
        }
    }
    b.storeWorkgroup(sm_red, tid, a[0]);
    b.ifEnd(if_s1);
    b.workgroupBarrier();

    // Stage B (steps 8..1): uniform broadcast load of sm_red[0..15] + exact register tree + WAR barrier.
    var r: [16]u32 = undefined;
    inline for (0..16) |k| {
        r[k] = b.loadWorkgroup(sm_red, b.constU32(@intCast(k)));
    }
    inline for (.{ 8, 4, 2, 1 }) |half| {
        for (0..half) |k| {
            r[k] = b.fadd(r[k], r[k + half]);
        }
    }
    b.workgroupBarrier();
    return r[0];
}

// Exact branchless-safe 8-weight-per-lane TFQ5 Weyl 16-bit trellis decoder for ANY rate_x2 in 3..10.
// Matches decodeTileStatesLaneExact in tfq5.zig & tfq5_metal.metal bit-for-bit.
// Guarded loads prevent any out-of-bounds read past the tile's `nw = 4 * rate_x2` u32 words.
fn emitTfq5DecodeLane8FromLds(
    b: *Builder,
    tw_addr: u32,
    sm_lut: u32,
    lane: u32,
    rate_x2: u32,
    ke: u32,
    ko: u32,
    nw: u32,
) [8]u32 {
    const tu32 = b.typeU32();
    const tu64 = b.typeU64();

    // b0 = 16 + 4 * lane * rate_x2 + ke
    const b0 = b.uadd(b.uadd(b.constU32(16), b.umul(b.shl32(lane, b.constU32(2)), rate_x2)), ke);
    const widx = b.shr32(b0, b.constU32(5));
    const off32 = b.and32(b0, b.constU32(31));
    const off64 = b.u32ToU64(off32);

    const t0_v = b.declVarInit(tu32, b.constU32(0));
    var if_z = b.ifBegin(b.iEqual(widx, b.constU32(0)));
    b.storeVar(t0_v, b.constU32(tfq5.seed_init));
    b.elseBegin(&if_z);
    const if_t0 = b.ifBegin(b.uLe(widx, nw));
    b.storeVar(t0_v, b.loadU32(b.addrU32(tw_addr, b.usub(widx, b.constU32(1)))));
    b.ifEnd(if_t0);
    b.ifEnd(if_z);

    const t1_v = b.declVarInit(tu32, b.constU32(0));
    const widx1 = b.uadd(widx, b.constU32(1));
    const if_t1 = b.ifBegin(b.uLe(widx1, nw));
    b.storeVar(t1_v, b.loadU32(b.addrU32(tw_addr, widx)));
    b.ifEnd(if_t1);

    const t2_v = b.declVarInit(tu32, b.constU32(0));
    const widx2 = b.uadd(widx, b.constU32(2));
    const if_t2 = b.ifBegin(b.uLe(widx2, nw));
    b.storeVar(t2_v, b.loadU32(b.addrU32(tw_addr, widx1)));
    b.ifEnd(if_t2);

    const t0_64 = b.u32ToU64(b.loadVar(t0_v, tu32));
    const t1_64 = b.u32ToU64(b.loadVar(t1_v, tu32));
    const t2_64 = b.u32ToU64(b.loadVar(t2_v, tu32));

    const hi = b.bitOr(tu64, b.shlU64(t0_64, 32), t1_64);
    const bits = b.bitOr(
        tu64,
        b.shl(tu64, hi, off64),
        b.shrU(tu64, b.shl(tu64, t2_64, off64), b.constU64(32)),
    );

    const c_mask16 = b.constU64(0xFFFF);
    const c_mul = b.constU32(tfq5.mul_const);
    const c_shift = b.constU32(tfq5.lut_shift);
    const ko64 = b.u32ToU64(ko);
    const r64 = b.u32ToU64(rate_x2);

    var wv: [8]u32 = undefined;
    inline for (0..4) |pair| {
        const sh_e = if (pair == 0)
            b.constU64(48)
        else
            b.subU64(b.constU64(48), b.mulU64(b.constU64(pair), r64));
        const sh_o = b.subU64(sh_e, ko64);

        const se = b.u64ToU32(b.bitAnd(tu64, b.shrU(tu64, bits, sh_e), c_mask16));
        const so = b.u64ToU32(b.bitAnd(tu64, b.shrU(tu64, bits, sh_o), c_mask16));

        const idx_e = b.shr32(b.umul(se, c_mul), c_shift);
        const idx_o = b.shr32(b.umul(so, c_mul), c_shift);
        wv[2 * pair + 0] = b.loadWorkgroup(sm_lut, idx_e);
        wv[2 * pair + 1] = b.loadWorkgroup(sm_lut, idx_o);
    }
    return wv;
}

// Same decoder reading FP16 values directly from global lut_fp16 (L1-cached, 4 KiB) -> [8]f16.
pub fn emitTfq5DecodeLane8GlobalF16(
    b: *Builder,
    tw_addr: u32,
    lut_fp16_addr: u32,
    lane: u32,
    rate_x2: u32,
    ke: u32,
    ko: u32,
    nw: u32,
) [8]u32 {
    const tu32 = b.typeU32();
    const tu64 = b.typeU64();

    const b0 = b.uadd(b.uadd(b.constU32(16), b.umul(b.shl32(lane, b.constU32(2)), rate_x2)), ke);
    const widx = b.shr32(b0, b.constU32(5));
    const off64 = b.u32ToU64(b.and32(b0, b.constU32(31)));

    const t0_v = b.declVarInit(tu32, b.constU32(0));
    var if_z = b.ifBegin(b.iEqual(widx, b.constU32(0)));
    b.storeVar(t0_v, b.constU32(tfq5.seed_init));
    b.elseBegin(&if_z);
    const if_t0 = b.ifBegin(b.uLe(widx, nw));
    b.storeVar(t0_v, b.loadU32(b.addrU32(tw_addr, b.usub(widx, b.constU32(1)))));
    b.ifEnd(if_t0);
    b.ifEnd(if_z);

    const t1_v = b.declVarInit(tu32, b.constU32(0));
    const widx1 = b.uadd(widx, b.constU32(1));
    const if_t1 = b.ifBegin(b.uLe(widx1, nw));
    b.storeVar(t1_v, b.loadU32(b.addrU32(tw_addr, widx)));
    b.ifEnd(if_t1);

    const t2_v = b.declVarInit(tu32, b.constU32(0));
    const widx2 = b.uadd(widx, b.constU32(2));
    const if_t2 = b.ifBegin(b.uLe(widx2, nw));
    b.storeVar(t2_v, b.loadU32(b.addrU32(tw_addr, widx1)));
    b.ifEnd(if_t2);

    const hi = b.bitOr(tu64, b.shlU64(b.u32ToU64(b.loadVar(t0_v, tu32)), 32), b.u32ToU64(b.loadVar(t1_v, tu32)));
    const bits = b.bitOr(
        tu64,
        b.shl(tu64, hi, off64),
        b.shrU(tu64, b.shl(tu64, b.u32ToU64(b.loadVar(t2_v, tu32)), off64), b.constU64(32)),
    );

    const c_mask16 = b.constU64(0xFFFF);
    const c_mul = b.constU32(tfq5.mul_const);
    const c_shift = b.constU32(tfq5.lut_shift);
    const ko64 = b.u32ToU64(ko);
    const r64 = b.u32ToU64(rate_x2);

    var wv: [8]u32 = undefined;
    inline for (0..4) |pair| {
        const sh_e = if (pair == 0)
            b.constU64(48)
        else
            b.subU64(b.constU64(48), b.mulU64(b.constU64(pair), r64));
        const sh_o = b.subU64(sh_e, ko64);

        const se = b.u64ToU32(b.bitAnd(tu64, b.shrU(tu64, bits, sh_e), c_mask16));
        const so = b.u64ToU32(b.bitAnd(tu64, b.shrU(tu64, bits, sh_o), c_mask16));

        const idx_e = b.shr32(b.umul(se, c_mul), c_shift);
        const idx_o = b.shr32(b.umul(so, c_mul), c_shift);
        wv[2 * pair + 0] = b.loadF16(b.addrF16(lut_fp16_addr, idx_e));
        wv[2 * pair + 1] = b.loadF16(b.addrF16(lut_fp16_addr, idx_o));
    }
    return wv;
}

// Compute one 128-row TFQ5 block dot product across all `nbc = C/128` column blocks,
// placing the inverse-FWHT-128 rotated result into `sm_y[0..127]` (before sv post-scale).
// 100% wave32/wave64 safe!
pub fn emitTfq5RowBlockGemvToSmY(
    b: *Builder,
    w_rb_addr: u32, // byte addr of row-block rb's first weight word
    sc_row_addr: u32, // byte addr of scales[rb * nbc] (fp16)
    su_addr: u32, // byte addr of su[0..C-1] (fp16), or 0 if none
    has_su_bool: u32, // bool: apply su
    x_row_addr: u32, // byte addr of x[row, 0..orig_C-1]
    x_is_bf16: u32, // bool: X is u16 BF16 (else F32)
    x_pre_rotated: u32, // bool: X is already su-scaled & FWHT-128 rotated
    orig_C: u32,
    nbc: u32,
    rate_x2: u32,
    sm_lut: u32,
    sm_x: u32,
    sm_red: u32,
    sm_y: u32,
    tid: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const warp = b.shr32(tid, b.constU32(5)); // 0..7 -> tr8
    const lane = b.and32(tid, b.constU32(31)); // 0..31
    const g = b.shr32(lane, b.constU32(2)); // 0..7 -> out_r % 8
    const t_col = b.shl32(b.and32(lane, b.constU32(3)), b.constU32(1)); // 0, 2, 4, 6

    const ke = b.shr32(rate_x2, b.constU32(1));
    const ko = b.shr32(b.uadd(rate_x2, b.constU32(1)), b.constU32(1));
    const tw = b.shl32(rate_x2, b.constU32(2)); // 4 * rate_x2
    const tw_u64 = b.u32ToU64(tw);
    const blk_words_u64 = b.shlU64(tw_u64, 6); // 64 * tw

    const acc_lo_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc_hi_v = b.declVarInit(tf32, b.constF32(0.0));
    const bc_v = b.declVarInit(tu32, b.constU32(0));

    const lp_bc = b.loopBegin();
    const bc = b.loadVar(bc_v, tu32);
    b.loopCond(lp_bc, b.uLt(bc, nbc));

    // Load 128 input elements for column block `bc` into sm_x[0..127], optionally multiplying by su[cg].
    const if_load_x = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const cg = b.uadd(b.shl32(bc, b.constU32(7)), tid);
    const xv_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_in_c = b.ifBegin(b.uLt(cg, orig_C));
    var if_xbf = b.ifBegin(x_is_bf16);
    b.storeVar(xv_v, b.loadBf16AsF32(b.addrU16(x_row_addr, cg)));
    b.elseBegin(&if_xbf);
    b.storeVar(xv_v, b.loadF32(b.addrF32(x_row_addr, cg)));
    b.ifEnd(if_xbf);

    const do_su = b.logicalAnd(has_su_bool, b.logicalNot(x_pre_rotated));
    const if_su = b.ifBegin(do_su);
    const suv = b.loadF16AsF32(b.addrF16(su_addr, cg));
    b.storeVar(xv_v, b.fmul(b.loadVar(xv_v, tf32), suv));
    b.ifEnd(if_su);
    b.ifEnd(if_in_c);
    b.storeWorkgroup(sm_x, tid, b.loadVar(xv_v, tf32));
    b.ifEnd(if_load_x);
    b.workgroupBarrier();

    // Uniformly run LDS FWHT-128 on sm_x unless caller passed pre-rotated X.
    const if_rot = b.ifBegin(b.logicalNot(x_pre_rotated));
    emitLdsFwht128(b, sm_x, tid);
    b.ifEnd(if_rot);

    // 8 column-tiles tc8 = 0..7, each warp handles its row-strip tr8 = warp
    const blk_lo_v = b.declVarInit(tf32, b.constF32(0.0));
    const blk_hi_v = b.declVarInit(tf32, b.constF32(0.0));
    const blk_w_base = b.addU64(w_rb_addr, b.shlU64(b.mulU64(b.u32ToU64(bc), blk_words_u64), 2));

    const tc_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tc = b.loopBegin();
    const tc8 = b.loadVar(tc_v, tu32);
    b.loopCond(lp_tc, b.uLt(tc8, b.constU32(8)));

    const tile_idx = b.uadd(b.shl32(tc8, b.constU32(3)), warp);
    const tw_addr = b.addU64(blk_w_base, b.shlU64(b.mulU64(b.u32ToU64(tile_idx), tw_u64), 2));
    const wv = emitTfq5DecodeLane8FromLds(b, tw_addr, sm_lut, lane, rate_x2, ke, ko, tw);

    const xc = b.uadd(b.shl32(tc8, b.constU32(4)), t_col);
    const x0 = b.loadWorkgroup(sm_x, xc);
    const x1 = b.loadWorkgroup(sm_x, b.uadd(xc, b.constU32(1)));
    const x2 = b.loadWorkgroup(sm_x, b.uadd(xc, b.constU32(8)));
    const x3 = b.loadWorkgroup(sm_x, b.uadd(xc, b.constU32(9)));

    const lo_cur = b.loadVar(blk_lo_v, tf32);
    const hi_cur = b.loadVar(blk_hi_v, tf32);
    const lo_next = b.fma(wv[0], x0, b.fma(wv[1], x1, b.fma(wv[2], x2, b.fma(wv[3], x3, lo_cur))));
    const hi_next = b.fma(wv[4], x0, b.fma(wv[5], x1, b.fma(wv[6], x2, b.fma(wv[7], x3, hi_cur))));
    b.storeVar(blk_lo_v, lo_next);
    b.storeVar(blk_hi_v, hi_next);

    b.loopContinue(lp_tc);
    b.storeVar(tc_v, b.uadd(b.loadVar(tc_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tc);

    const fsc = b.loadF16AsF32(b.addrF16(sc_row_addr, bc));
    b.storeVar(acc_lo_v, b.fma(b.loadVar(blk_lo_v, tf32), fsc, b.loadVar(acc_lo_v, tf32)));
    b.storeVar(acc_hi_v, b.fma(b.loadVar(blk_hi_v, tf32), fsc, b.loadVar(acc_hi_v, tf32)));
    b.workgroupBarrier();

    b.loopContinue(lp_bc);
    b.storeVar(bc_v, b.uadd(b.loadVar(bc_v, tu32), b.constU32(1)));
    b.loopEnd(lp_bc);

    // 4-lane quad reductions via LDS (zero assumption on hardware wave32/wave64 size!)
    const is_q0 = b.iEqual(b.and32(lane, b.constU32(3)), b.constU32(0));
    const y_lo_idx = b.uadd(b.shl32(warp, b.constU32(4)), g);
    const y_hi_idx = b.uadd(y_lo_idx, b.constU32(8));

    b.storeWorkgroup(sm_red, tid, b.loadVar(acc_lo_v, tf32));
    b.workgroupBarrier();
    const if_qlo = b.ifBegin(is_q0);
    const s_lo = b.fadd(
        b.fadd(b.loadWorkgroup(sm_red, tid), b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(1)))),
        b.fadd(b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(2))), b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(3)))),
    );
    b.storeWorkgroup(sm_y, y_lo_idx, s_lo);
    b.ifEnd(if_qlo);
    b.workgroupBarrier();

    b.storeWorkgroup(sm_red, tid, b.loadVar(acc_hi_v, tf32));
    b.workgroupBarrier();
    const if_qhi = b.ifBegin(is_q0);
    const s_hi = b.fadd(
        b.fadd(b.loadWorkgroup(sm_red, tid), b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(1)))),
        b.fadd(b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(2))), b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(3)))),
    );
    b.storeWorkgroup(sm_y, y_hi_idx, s_hi);
    b.ifEnd(if_qhi);
    b.workgroupBarrier();

    // Inverse FWHT-128 on sm_y[0..127]
    emitLdsFwht128(b, sm_y, tid);
}
