// Native Vulkan SPIR-V compute shaders for TFQ5 (1.5..5.0 bpw Weyl-Golden-Angle Trellis).
// Zero external shader compiler: emitted directly via spv.Builder.
// AMD Vulkan 1.2-1.4 wave32/wave64 safe via 32-lane logical sub-groups (warp=lid>>5, lane=lid&31)
// and shared-memory (LDS) FWHT-128 + quad/workgroup reductions.
const std = @import("std");
const spv = @import("spv.zig");
const tfq5 = @import("tfq5.zig");

const Builder = spv.Builder;

pub const WG_SIZE: u32 = 256;
pub const INV_SQRT_128: f32 = 0.08838834764831845;

// Flags for Tfq5GemvParams.flags
pub const TFQ5_GEMV_FLAG_HAS_SU: u32 = tfq5.flag_has_su;
pub const TFQ5_GEMV_FLAG_HAS_SV: u32 = tfq5.flag_has_sv;
pub const TFQ5_GEMV_FLAG_PER_ROWBLK: u32 = tfq5.flag_per_rowblk_rate;
pub const TFQ5_GEMV_FLAG_X_BF16: u32 = 1 << 3;
pub const TFQ5_GEMV_FLAG_OUT_BF16: u32 = 1 << 4;
pub const TFQ5_GEMV_FLAG_ROUND_BF16: u32 = 1 << 5;
pub const TFQ5_GEMV_FLAG_X_PRE_ROTATED: u32 = 1 << 6;

// Flags for Tfq5MoeParams.flags
pub const TFQ5_MOE_FLAG_X_BF16: u32 = 1 << 0;
pub const TFQ5_MOE_FLAG_ROUND_BF16: u32 = 1 << 1;

pub const Tfq5GemvParams = extern struct {
    R: u32, // padded multiple of 128
    C: u32, // padded multiple of 128
    orig_R: u32, // logical output rows
    orig_C: u32, // logical input cols
    rate_x2: u32, // 3..10 if uniform, 0 if FLAG_PER_ROWBLK_RATE
    flags: u32, // TFQ5_GEMV_FLAG_*
    rows: u32, // batch M (number of tokens)
    ldx: u32, // input row stride in elements
    ldo: u32, // output row stride in elements
    _pad0: u32 = 0,
};

pub const Tfq5MoeParams = extern struct {
    hidden: u32, // padded multiple of 128
    inter: u32, // padded multiple of 128
    orig_hidden: u32,
    orig_inter: u32,
    num_experts: u32,
    top_k: u32,
    rows: u32,
    flags: u32, // TFQ5_MOE_FLAG_*
    eps: f32 = 1e-12, // per-expert output RMSNorm eps (1e-12 for Ergo)
    scale_dtype: u32 = 2, // 0=f32, 1=f16, 2=bf16
};

pub const Tfq5DequantParams = extern struct {
    R: u32, // padded multiple of 128
    C: u32, // padded multiple of 128
    orig_R: u32,
    orig_C: u32,
    rate_x2: u32, // 3..10 if uniform, 0 if FLAG_PER_ROWBLK_RATE
    flags: u32, // bit0=has_su, bit1=has_sv, bit2=per_rowblk_rate
    ldo: u32, // destination row stride in 16-bit elements (>= orig_C)
    _pad0: u32 = 0,
};

comptime {
    if (@sizeOf(Tfq5GemvParams) != 40 or @offsetOf(Tfq5GemvParams, "ldo") != 32) @compileError("Tfq5GemvParams layout mismatch");
    if (@sizeOf(Tfq5MoeParams) != 40 or @offsetOf(Tfq5MoeParams, "scale_dtype") != 36) @compileError("Tfq5MoeParams layout mismatch");
    if (@sizeOf(Tfq5DequantParams) != 32 or @offsetOf(Tfq5DequantParams, "ldo") != 24) @compileError("Tfq5DequantParams layout mismatch");
}

fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn emitBf16RoundF32(b: *Builder, x_f32: u32) u32 {
    return b.bf16ToF32(b.f32ToBf16(x_f32));
}

fn emitLoadWeightDynamic(b: *Builder, base_addr: u32, idx_u32: u32, dtype_u32: u32) u32 {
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
fn emitLoadLutToLds(b: *Builder, lut_fp16_addr: u32, sm_lut: u32, tid: u32) void {
    inline for (0..8) |s| {
        const idx = if (s == 0) tid else b.uadd(tid, b.constU32(s * 256));
        const val = b.loadF16AsF32(b.addrF16(lut_fp16_addr, idx));
        b.storeWorkgroup(sm_lut, idx, val);
    }
    b.workgroupBarrier();
}

// Wave32/wave64-safe in-place orthonormal FWHT-128 in LDS (sm_buf[128] f32).
// All 256 threads execute every workgroupBarrier uniformly; tid < 64 performs the 64 butterfly pairs.
fn emitLdsFwht128(b: *Builder, sm_buf: u32, tid: u32) void {
    const inv = b.constF32(INV_SQRT_128);
    inline for (0..7) |stage| {
        const stride: u32 = @as(u32, 1) << stage;
        const mask: u32 = stride - 1;
        const if_act = b.ifBegin(b.uLt(tid, b.constU32(64)));
        const block_idx = if (stage == 0) tid else b.shr32(tid, b.constU32(stage));
        const off = if (stage == 0) b.constU32(0) else b.and32(tid, b.constU32(mask));
        const idx0 = b.uadd(b.shl32(block_idx, b.constU32(stage + 1)), off);
        const idx1 = b.uadd(idx0, b.constU32(stride));
        const u = b.loadWorkgroup(sm_buf, idx0);
        const v = b.loadWorkgroup(sm_buf, idx1);
        const s0 = b.fadd(u, v);
        const s1 = b.fsub(u, v);
        if (stage == 6) {
            b.storeWorkgroup(sm_buf, idx0, b.fmul(s0, inv));
            b.storeWorkgroup(sm_buf, idx1, b.fmul(s1, inv));
        } else {
            b.storeWorkgroup(sm_buf, idx0, s0);
            b.storeWorkgroup(sm_buf, idx1, s1);
        }
        b.ifEnd(if_act);
        b.workgroupBarrier();
    }
}

// Wave32/wave64-safe 256-thread sum reduction in LDS (sm_red[256] f32).
// Returns broadcast sum in all 256 threads.
fn emitLdsSum256(b: *Builder, val_f32: u32, sm_red: u32, tid: u32) u32 {
    b.storeWorkgroup(sm_red, tid, val_f32);
    b.workgroupBarrier();
    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |step| {
        const if_lo = b.ifBegin(b.uLt(tid, b.constU32(step)));
        const a = b.loadWorkgroup(sm_red, tid);
        const c = b.loadWorkgroup(sm_red, b.uadd(tid, b.constU32(step)));
        b.storeWorkgroup(sm_red, tid, b.fadd(a, c));
        b.ifEnd(if_lo);
        b.workgroupBarrier();
    }
    return b.loadWorkgroup(sm_red, b.constU32(0));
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
fn emitTfq5DecodeLane8GlobalF16(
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
fn emitTfq5RowBlockGemvToSmY(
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

// ============================================================================
// 1. spvTfq5Gemv: Dense & Per-Expert TFQ5 Decode GEMV (uniform & mixed-rowblk)
//    Slots:
//      0=w_u32, 1=scales_f16, 2=lut_fp16, 3=su_f16, 4=sv_f16,
//      5=x_in, 6=y_out, 7=rowblk_rates_u8, 8=rowblk_word_offs_u64, 9=Tfq5GemvParams*
//    Grid: (R / 128, rows, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5Gemv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const sm_lut = b.declareWorkgroupArray(tf32, tfq5.lut_size);
    const sm_x = b.declareWorkgroupArray(tf32, 128);
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_y = b.declareWorkgroupArray(tf32, 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const lut_fp16_base = b.loadSlot(2);
    const su_base = b.loadSlot(3);
    const sv_base = b.loadSlot(4);
    const x_base = b.loadSlot(5);
    const y_base = b.loadSlot(6);
    const rb_rates_base = b.loadSlot(7);
    const rb_woffs_base = b.loadSlot(8);
    const params = b.loadSlot(9);

    const R = loadParamU32(&b, params, 0);
    const C = loadParamU32(&b, params, 4);
    const orig_R = loadParamU32(&b, params, 8);
    const orig_C = loadParamU32(&b, params, 12);
    const param_rate_x2 = loadParamU32(&b, params, 16);
    const flags = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);
    const ldx = loadParamU32(&b, params, 28);
    const ldo = loadParamU32(&b, params, 32);

    const rb = b.workgroupIdX();
    const row = b.workgroupIdY();
    const tid = b.localIdX();

    const nbr = b.shr32(R, b.constU32(7));
    const nbc = b.shr32(C, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(rb, nbr), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    const has_su = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_HAS_SU)), b.constU32(0)),
        b.iNotEqual(su_base, b.constU64(0)),
    );
    const has_sv = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_HAS_SV)), b.constU32(0)),
        b.iNotEqual(sv_base, b.constU64(0)),
    );
    const is_mixed = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_PER_ROWBLK)), b.constU32(0));
    const x_is_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_X_BF16)), b.constU32(0));
    const out_is_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_OUT_BF16)), b.constU32(0));
    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_ROUND_BF16)), b.constU32(0));
    const x_pre_rot = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_X_PRE_ROTATED)), b.constU32(0));

    // Resolve row-block rate_x2 and weight word offset (uniform vs FLAG_PER_ROWBLK_RATE)
    const rate_v = b.declVarInit(tu32, param_rate_x2);
    const woff_v = b.declVarInit(tu64, b.constU64(0));
    var if_mix = b.ifBegin(is_mixed);
    b.storeVar(rate_v, b.uConvert(tu32, b.loadU8(b.addrU8(rb_rates_base, rb))));
    b.storeVar(woff_v, b.loadU64(b.addrElem(rb_woffs_base, rb, 3)));
    b.elseBegin(&if_mix);
    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(param_rate_x2), 8));
    b.storeVar(woff_v, rb_words);
    b.ifEnd(if_mix);

    const eff_rate = b.loadVar(rate_v, tu32);
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.loadVar(woff_v, tu64), 2));
    const sc_row_addr = b.addr2D(scales_base, rb, nbc, b.constU32(0), 1);

    const x_row_addr = b.select(
        tu64,
        x_is_bf16,
        b.addr2D(x_base, row, ldx, b.constU32(0), 1),
        b.addr2D(x_base, row, ldx, b.constU32(0), 2),
    );

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_base,
        has_su,
        x_row_addr,
        x_is_bf16,
        x_pre_rot,
        orig_C,
        nbc,
        eff_rate,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    // Apply optional sv post-scale and write outputs [row, rb*128 + 0..127]
    const if_out = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_R));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_base, rg))));
    b.ifEnd(if_sv);

    const y_val = b.loadVar(y_v, tf32);
    var if_obf = b.ifBegin(out_is_bf16);
    b.storeF32AsBf16(b.addr2D(y_base, row, ldo, rg, 1), y_val);
    b.elseBegin(&if_obf);
    const y_fin = b.select(tf32, round_bf16, emitBf16RoundF32(&b, y_val), y_val);
    b.storeF32(b.addr2D(y_base, row, ldo, rg, 2), y_fin);
    b.ifEnd(if_obf);
    b.ifEnd(if_in_r);
    b.ifEnd(if_out);

    return try b.finish();
}

// ============================================================================
// 2. spvTfq5MoeUpRelu2: Ergo Non-Gated up_proj TFQ5 GEMV + Fused ReLU(x)^2
//    Slots:
//      0=w_u32, 1=scales_f16, 2=su_sv_f16, 3=metas(Tfq5ExpertMeta[E]),
//      4=lut_fp16, 5=x_in, 6=top_ids_u32, 7=act_out_f32, 8=Tfq5MoeParams*
//    Grid: (inter / 128, top_k, rows), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5MoeUpRelu2(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const sm_lut = b.declareWorkgroupArray(tf32, tfq5.lut_size);
    const sm_x = b.declareWorkgroupArray(tf32, 128);
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_y = b.declareWorkgroupArray(tf32, 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const su_sv_base = b.loadSlot(2);
    const metas_base = b.loadSlot(3);
    const lut_fp16_base = b.loadSlot(4);
    const x_base = b.loadSlot(5);
    const top_ids_base = b.loadSlot(6);
    const act_out_base = b.loadSlot(7);
    const params = b.loadSlot(8);

    const hidden = loadParamU32(&b, params, 0);
    const inter = loadParamU32(&b, params, 4);
    const orig_hidden = loadParamU32(&b, params, 8);
    const orig_inter = loadParamU32(&b, params, 12);
    const num_experts = loadParamU32(&b, params, 16);
    const top_k = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);

    const rb = b.workgroupIdX();
    const slot = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const tid = b.localIdX();

    const nbr = b.shr32(inter, b.constU32(7));
    const nbc = b.shr32(hidden, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(rb, nbr), b.logicalOr(b.uGe(slot, top_k), b.uGe(row, rows))));
    b.ret();
    b.ifEnd(oob);

    const slot_flat = b.uadd(b.umul(row, top_k), slot);
    const eid = b.loadU32(b.addrU32(top_ids_base, slot_flat));
    const bad_e = b.ifBegin(b.uGe(eid, num_experts));
    b.ret();
    b.ifEnd(bad_e);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    // Load Tfq5ExpertMeta[eid] (80 bytes stride)
    const em_addr = b.addU64(metas_base, b.mulU64(b.u32ToU64(eid), b.constU64(@sizeOf(tfq5.Tfq5ExpertMeta))));
    const up_rate_x2 = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_rate_x2"))));
    const up_word_off = b.loadU64(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_word_off"))));
    const up_sc_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_sc_off"))));
    const up_su_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_su_off"))));
    const up_sv_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_sv_off"))));

    const has_susv_buf = b.iNotEqual(su_sv_base, b.constU64(0));
    const has_su = b.logicalAnd(has_susv_buf, b.iNotEqual(up_su_off, b.constU32(tfq5.no_vec)));
    const has_sv = b.logicalAnd(has_susv_buf, b.iNotEqual(up_sv_off, b.constU32(tfq5.no_vec)));
    const su_addr = b.select(tu64, has_su, b.addrF16(su_sv_base, up_su_off), b.constU64(0));
    const sv_addr = b.select(tu64, has_sv, b.addrF16(su_sv_base, up_sv_off), b.constU64(0));

    const x_is_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_MOE_FLAG_X_BF16)), b.constU32(0));
    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_MOE_FLAG_ROUND_BF16)), b.constU32(0));

    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(up_rate_x2), 8));
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.addU64(up_word_off, rb_words), 2));
    const sc_row_addr = b.addrF16(scales_base, b.uadd(up_sc_off, b.umul(rb, nbc)));

    const x_row_addr = b.select(
        tu64,
        x_is_bf16,
        b.addr2D(x_base, row, orig_hidden, b.constU32(0), 1),
        b.addr2D(x_base, row, orig_hidden, b.constU32(0), 2),
    );

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_addr,
        has_su,
        x_row_addr,
        x_is_bf16,
        b.constBool(false),
        orig_hidden,
        nbc,
        up_rate_x2,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    // Apply optional sv, then ReLU(x)^2 + optional BF16 round -> act_out[slot_flat * orig_inter + rg]
    const if_out = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_inter));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_addr, rg))));
    b.ifEnd(if_sv);

    const relu_v = b.fMax(b.loadVar(y_v, tf32), b.constF32(0.0));
    const sq_v = b.fmul(relu_v, relu_v);
    const act_fin = b.select(tf32, round_bf16, emitBf16RoundF32(&b, sq_v), sq_v);
    b.storeF32(b.addr2D(act_out_base, slot_flat, orig_inter, rg, 2), act_fin);
    b.ifEnd(if_in_r);
    b.ifEnd(if_out);

    return try b.finish();
}

// ============================================================================
// 3. spvTfq5MoeDown: High-Occupancy Parallel down_proj TFQ5 GEMV
//    Writes raw expert down_proj outputs ey[rows, top_k, orig_hidden] for
//    downstream spvErgoExpertRmsNormSum (full 512-WG CU saturation on H=8192, k=8).
//    Slots:
//      0=w_u32, 1=scales_f16, 2=su_sv_f16, 3=metas, 4=lut_fp16,
//      5=act_in_f32, 6=top_ids_u32, 7=ey_out_f32, 8=Tfq5MoeParams*
//    Grid: (hidden / 128, top_k, rows), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5MoeDown(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const sm_lut = b.declareWorkgroupArray(tf32, tfq5.lut_size);
    const sm_x = b.declareWorkgroupArray(tf32, 128);
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_y = b.declareWorkgroupArray(tf32, 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const su_sv_base = b.loadSlot(2);
    const metas_base = b.loadSlot(3);
    const lut_fp16_base = b.loadSlot(4);
    const act_base = b.loadSlot(5);
    const top_ids_base = b.loadSlot(6);
    const ey_out_base = b.loadSlot(7);
    const params = b.loadSlot(8);

    const hidden = loadParamU32(&b, params, 0);
    const inter = loadParamU32(&b, params, 4);
    const orig_hidden = loadParamU32(&b, params, 8);
    const orig_inter = loadParamU32(&b, params, 12);
    const num_experts = loadParamU32(&b, params, 16);
    const top_k = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);

    const rb = b.workgroupIdX();
    const slot = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const tid = b.localIdX();

    const nbr = b.shr32(hidden, b.constU32(7));
    const nbc = b.shr32(inter, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(rb, nbr), b.logicalOr(b.uGe(slot, top_k), b.uGe(row, rows))));
    b.ret();
    b.ifEnd(oob);

    const slot_flat = b.uadd(b.umul(row, top_k), slot);
    const eid = b.loadU32(b.addrU32(top_ids_base, slot_flat));
    const bad_e = b.ifBegin(b.uGe(eid, num_experts));
    b.ret();
    b.ifEnd(bad_e);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    const em_addr = b.addU64(metas_base, b.mulU64(b.u32ToU64(eid), b.constU64(@sizeOf(tfq5.Tfq5ExpertMeta))));
    const down_rate_x2 = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_rate_x2"))));
    const down_word_off = b.loadU64(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_word_off"))));
    const down_sc_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sc_off"))));
    const down_su_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_su_off"))));
    const down_sv_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sv_off"))));

    const has_susv_buf = b.iNotEqual(su_sv_base, b.constU64(0));
    const has_su = b.logicalAnd(has_susv_buf, b.iNotEqual(down_su_off, b.constU32(tfq5.no_vec)));
    const has_sv = b.logicalAnd(has_susv_buf, b.iNotEqual(down_sv_off, b.constU32(tfq5.no_vec)));
    const su_addr = b.select(tu64, has_su, b.addrF16(su_sv_base, down_su_off), b.constU64(0));
    const sv_addr = b.select(tu64, has_sv, b.addrF16(su_sv_base, down_sv_off), b.constU64(0));

    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(down_rate_x2), 8));
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.addU64(down_word_off, rb_words), 2));
    const sc_row_addr = b.addrF16(scales_base, b.uadd(down_sc_off, b.umul(rb, nbc)));
    const act_row_addr = b.addr2D(act_base, slot_flat, orig_inter, b.constU32(0), 2);

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_addr,
        has_su,
        act_row_addr,
        b.constBool(false),
        b.constBool(false),
        orig_inter,
        nbc,
        down_rate_x2,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    const if_out = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_hidden));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_addr, rg))));
    b.ifEnd(if_sv);
    b.storeF32(b.addr2D(ey_out_base, slot_flat, orig_hidden, rg, 2), b.loadVar(y_v, tf32));
    b.ifEnd(if_in_r);
    b.ifEnd(if_out);

    return try b.finish();
}

// ============================================================================
// 4. spvTfq5MoeDownRmsNormSum: Fused Ergo down_proj TFQ5 GEMV + Per-Expert Output
//    RMSNorm (`expert_output_norm.scale[e]`, eps=1e-12, BF16-rounded) BEFORE
//    weighted top-k FP32 accumulation (zero atomics, deterministic slot order!).
//    Slots:
//      0=w_u32, 1=scales_f16, 2=su_sv_f16, 3=metas, 4=lut_fp16,
//      5=act_in_f32, 6=top_ids_u32, 7=top_weights_f32, 8=expert_norm_scales,
//      9=scratch_y_f32([rows, orig_hidden]), 10=out_routed_f32([rows, orig_hidden]),
//      11=Tfq5MoeParams*
//    Grid: (rows, 1, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5MoeDownRmsNormSum(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const sm_lut = b.declareWorkgroupArray(tf32, tfq5.lut_size);
    const sm_x = b.declareWorkgroupArray(tf32, 128);
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_y = b.declareWorkgroupArray(tf32, 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const su_sv_base = b.loadSlot(2);
    const metas_base = b.loadSlot(3);
    const lut_fp16_base = b.loadSlot(4);
    const act_base = b.loadSlot(5);
    const top_ids_base = b.loadSlot(6);
    const top_w_base = b.loadSlot(7);
    const exp_norm_base = b.loadSlot(8);
    const scratch_y_base = b.loadSlot(9);
    const out_base = b.loadSlot(10);
    const params = b.loadSlot(11);

    const hidden = loadParamU32(&b, params, 0);
    const inter = loadParamU32(&b, params, 4);
    const orig_hidden = loadParamU32(&b, params, 8);
    const orig_inter = loadParamU32(&b, params, 12);
    const num_experts = loadParamU32(&b, params, 16);
    const top_k = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);
    const eps = loadParamF32(&b, params, 32);
    const scale_dtype = loadParamU32(&b, params, 36);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const nbr = b.shr32(hidden, b.constU32(7));
    const nbc = b.shr32(inter, b.constU32(7));
    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_MOE_FLAG_ROUND_BF16)), b.constU32(0));
    const has_susv_buf = b.iNotEqual(su_sv_base, b.constU64(0));

    const out_row_addr = b.addr2D(out_base, row, orig_hidden, b.constU32(0), 2);
    const scratch_row_addr = b.addr2D(scratch_y_base, row, orig_hidden, b.constU32(0), 2);

    // Zero out_row[0..orig_hidden-1] by thread-owned rb*128 + tid (tid < 128)
    const zero_rb_v = b.declVarInit(tu32, b.constU32(0));
    const lp_zero = b.loopBegin();
    const zrb = b.loadVar(zero_rb_v, tu32);
    b.loopCond(lp_zero, b.uLt(zrb, nbr));
    const if_z128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const zrg = b.uadd(b.shl32(zrb, b.constU32(7)), tid);
    const if_zin = b.ifBegin(b.uLt(zrg, orig_hidden));
    b.storeF32(b.addrF32(out_row_addr, zrg), b.constF32(0.0));
    b.ifEnd(if_zin);
    b.ifEnd(if_z128);
    b.loopContinue(lp_zero);
    b.storeVar(zero_rb_v, b.uadd(b.loadVar(zero_rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_zero);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    const inv_h = b.fdiv(b.constF32(1.0), b.uToF(tf32, orig_hidden));

    // Loop over active top-k expert slots sequentially for exact FP32 accumulation without atomics
    const slot_v = b.declVarInit(tu32, b.constU32(0));
    const lp_slot = b.loopBegin();
    const slot = b.loadVar(slot_v, tu32);
    b.loopCond(lp_slot, b.uLt(slot, top_k));

    const slot_flat = b.uadd(b.umul(row, top_k), slot);
    const eid = b.loadU32(b.addrU32(top_ids_base, slot_flat));
    const wk = b.loadF32(b.addrF32(top_w_base, slot_flat));

    const if_valid_e = b.ifBegin(b.uLt(eid, num_experts));
    const em_addr = b.addU64(metas_base, b.mulU64(b.u32ToU64(eid), b.constU64(@sizeOf(tfq5.Tfq5ExpertMeta))));
    const down_rate_x2 = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_rate_x2"))));
    const down_word_off = b.loadU64(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_word_off"))));
    const down_sc_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sc_off"))));
    const down_su_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_su_off"))));
    const down_sv_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sv_off"))));

    const has_su = b.logicalAnd(has_susv_buf, b.iNotEqual(down_su_off, b.constU32(tfq5.no_vec)));
    const has_sv = b.logicalAnd(has_susv_buf, b.iNotEqual(down_sv_off, b.constU32(tfq5.no_vec)));
    const su_addr = b.select(tu64, has_su, b.addrF16(su_sv_base, down_su_off), b.constU64(0));
    const sv_addr = b.select(tu64, has_sv, b.addrF16(su_sv_base, down_sv_off), b.constU64(0));
    const act_row_addr = b.addr2D(act_base, slot_flat, orig_inter, b.constU32(0), 2);

    // Pass 1: compute down_proj across all rb = 0..nbr-1, write thread-owned scratch_y, accumulate sq_sum
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const rb_v = b.declVarInit(tu32, b.constU32(0));
    const lp_rb = b.loopBegin();
    const rb = b.loadVar(rb_v, tu32);
    b.loopCond(lp_rb, b.uLt(rb, nbr));

    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(down_rate_x2), 8));
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.addU64(down_word_off, rb_words), 2));
    const sc_row_addr = b.addrF16(scales_base, b.uadd(down_sc_off, b.umul(rb, nbc)));

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_addr,
        has_su,
        act_row_addr,
        b.constBool(false),
        b.constBool(false),
        orig_inter,
        nbc,
        down_rate_x2,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    const if_s128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_hidden));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_addr, rg))));
    b.ifEnd(if_sv);
    const yv = b.loadVar(y_v, tf32);
    b.storeF32(b.addrF32(scratch_row_addr, rg), yv);
    b.storeVar(sq_v, b.fma(yv, yv, b.loadVar(sq_v, tf32)));
    b.ifEnd(if_in_r);
    b.ifEnd(if_s128);
    b.workgroupBarrier();

    b.loopContinue(lp_rb);
    b.storeVar(rb_v, b.uadd(b.loadVar(rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_rb);

    // Per-expert output RMSNorm inverse-RMS over ALL orig_hidden dims (eps = 1e-12)
    const total_sq = emitLdsSum256(&b, b.loadVar(sq_v, tf32), sm_red, tid);
    const inv_rms = b.inverseSqrt(b.fma(total_sq, inv_h, eps));

    // Pass 2: each invocation tid < 128 reads its OWN scratch_y elements (zero cross-thread global sync needed!),
    // applies per-expert output RMSNorm + BF16 rounding BEFORE weighted top-k FP32 accumulation!
    const norm_base_shift = b.select(tu32, b.iEqual(scale_dtype, b.constU32(0)), b.constU32(2), b.constU32(1));
    const exp_scale_row = b.addU64(
        exp_norm_base,
        b.shl(tu64, b.mulU64(b.u32ToU64(eid), b.u32ToU64(orig_hidden)), b.u32ToU64(norm_base_shift)),
    );

    b.storeVar(rb_v, b.constU32(0));
    const lp_acc = b.loopBegin();
    const arb = b.loadVar(rb_v, tu32);
    b.loopCond(lp_acc, b.uLt(arb, nbr));

    const if_a128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const arg = b.uadd(b.shl32(arb, b.constU32(7)), tid);
    const if_ain = b.ifBegin(b.uLt(arg, orig_hidden));
    const y_raw = b.loadF32(b.addrF32(scratch_row_addr, arg));
    const sc_w = emitLoadWeightDynamic(&b, exp_scale_row, arg, scale_dtype);
    const y_norm = emitBf16RoundF32(&b, b.fmul(b.fmul(y_raw, inv_rms), sc_w));
    const prev = b.loadF32(b.addrF32(out_row_addr, arg));
    b.storeF32(b.addrF32(out_row_addr, arg), b.fma(wk, y_norm, prev));
    b.ifEnd(if_ain);
    b.ifEnd(if_a128);

    b.loopContinue(lp_acc);
    b.storeVar(rb_v, b.uadd(b.loadVar(rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_acc);
    b.workgroupBarrier();

    b.ifEnd(if_valid_e);

    b.loopContinue(lp_slot);
    b.storeVar(slot_v, b.uadd(b.loadVar(slot_v, tu32), b.constU32(1)));
    b.loopEnd(lp_slot);

    // Optional final BF16 rounding of routed sum
    const if_fin_bf16 = b.ifBegin(round_bf16);
    b.storeVar(zero_rb_v, b.constU32(0));
    const lp_fin = b.loopBegin();
    const frb = b.loadVar(zero_rb_v, tu32);
    b.loopCond(lp_fin, b.uLt(frb, nbr));
    const if_f128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const frg = b.uadd(b.shl32(frb, b.constU32(7)), tid);
    const if_fin = b.ifBegin(b.uLt(frg, orig_hidden));
    const v_raw = b.loadF32(b.addrF32(out_row_addr, frg));
    b.storeF32(b.addrF32(out_row_addr, frg), emitBf16RoundF32(&b, v_raw));
    b.ifEnd(if_fin);
    b.ifEnd(if_f128);
    b.loopContinue(lp_fin);
    b.storeVar(zero_rb_v, b.uadd(b.loadVar(zero_rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_fin);
    b.ifEnd(if_fin_bf16);

    return try b.finish();
}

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

// ============================================================================
// Unit Tests: Validate Every Generated TFQ5 SPIR-V Binary
// ============================================================================
fn verifyTfq5Spirv(words: []const u32) !void {
    try std.testing.expect(words.len >= 5);
    try std.testing.expectEqual(spv.MAGIC, words[0]);
    try std.testing.expectEqual(spv.VERSION_1_5, words[1]);
    try std.testing.expect(words[3] > 1);
    try spv.validateModule(words);

    var saw_weyl_mul = false;
    var saw_seed = false;
    var saw_local_256 = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        try std.testing.expect(wc >= 1 and pos + wc <= words.len);
        // Must never depend on atomic float add extension
        try std.testing.expect(op != spv.Op.atomic_f_add_ext);
        if (op == spv.Op.constant and wc == 4) {
            if (words[pos + 3] == tfq5.mul_const) saw_weyl_mul = true;
            if (words[pos + 3] == tfq5.seed_init) saw_seed = true;
        } else if (op == spv.Op.execution_mode and wc == 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
            if (words[pos + 3] == WG_SIZE and words[pos + 4] == 1 and words[pos + 5] == 1) saw_local_256 = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_weyl_mul);
    try std.testing.expect(saw_seed);
    try std.testing.expect(saw_local_256);
}

test "kernels_tfq5 validate all SPIR-V shaders structurally and check TFQ5 constants" {
    const a = std.testing.allocator;

    const k_gemv = try spvTfq5Gemv(a);
    defer a.free(k_gemv);
    try verifyTfq5Spirv(k_gemv);

    const k_up = try spvTfq5MoeUpRelu2(a);
    defer a.free(k_up);
    try verifyTfq5Spirv(k_up);

    const k_down = try spvTfq5MoeDown(a);
    defer a.free(k_down);
    try verifyTfq5Spirv(k_down);

    const k_down_norm = try spvTfq5MoeDownRmsNormSum(a);
    defer a.free(k_down_norm);
    try verifyTfq5Spirv(k_down_norm);

    const k_dq_f16 = try spvTfq5DequantBlock(a, false);
    defer a.free(k_dq_f16);
    try verifyTfq5Spirv(k_dq_f16);

    const k_dq_bf16 = try spvTfq5DequantBlock(a, true);
    defer a.free(k_dq_bf16);
    try verifyTfq5Spirv(k_dq_bf16);
}
