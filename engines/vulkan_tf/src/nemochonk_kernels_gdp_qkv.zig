//! NemoChonk Chunkwise Parallel WY 3-Householder GDP Prefill Kernels (Part 1: 3A QKV prep + 3B WY block-inversion).
//! Matches exact BF16/FP32 math of single-token GDP recurrence while unlocking full RDNA 3.5 WMMA parallelism!
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const kdense = @import("nemochonk_kernels_dense.zig");
const kgdp = @import("nemochonk_kernels_gdp.zig");

const Builder = spv.Builder;
const bf16V4ToLdsV4 = kdense.bf16V4ToLdsV4;

pub const C_TOK: u32 = 21;
pub const C_STEP: u32 = 64;
pub const C_QT: u32 = 32;
pub const H_NUM = kgdp.H_NUM;
pub const DK = kgdp.DK;
pub const DV = kgdp.DV;
pub const NH = kgdp.NH;
pub const TAPS = kgdp.TAPS;
pub const HEAD_CH = kgdp.HEAD_CH;
pub const Q_OFF = kgdp.Q_OFF;
pub const K_OFF = kgdp.K_OFF;
pub const V_OFF = kgdp.V_OFF;
pub const G_OFF = kgdp.G_OFF;
pub const D_OFF = kgdp.D_OFF;
pub const B_OFF = kgdp.B_OFF;
pub const QKVG_STRIDE = kgdp.QKVG_STRIDE;
pub const Q_SCALE = kgdp.Q_SCALE;

/// Shared chunkwise WY scratch offsets + pointers (passed via Encoder.setValue, 128 bytes).
pub const GdpWyParams = extern struct {
    S: u64,
    conv: u64,
    conv_q: u64,
    conv_k: u64,
    conv_v: u64,
    A_log: u64,
    dt_bias: u64,
    scr_q: u64, // [24, nc*32, 128] bf16
    scr_k: u64, // [24, nc*64, 128] bf16
    scr_v: u64, // [24, nc*64, 64] bf16
    scr_w: u64, // [24, nc*64, 128] bf16
    scr_u: u64, // [24, nc*64, 64] bf16
    scr_kdt: u64, // [24, nc, 128, 64] bf16
    scr_m: u64, // [24, nc, 32, 64] bf16
    scr_lg: u64, // [24, nc*64] f32
    scr_bt: u64, // [24, nc*64] f32
    scr_gend: u64, // [24, nc] f32
    rows: u32,
    nc: u32,
};

pub fn loadParamU64(b: *Builder, p: u32, idx: u32) u32 {
    return b.loadU64(b.addrOff(p, b.constU64(@as(u64, idx) * 8)));
}

pub fn loadParamU32(b: *Builder, p: u32, byte_off: u64) u32 {
    return b.loadU32(b.addrOff(p, b.constU64(byte_off)));
}

fn loadBf16x4(b: *Builder, addr: u32) [4]u32 {
    return nc.emitUnpackBf16x4(b, b.loadV2U32(addr));
}

/// Kernel 3A: Parallel sliding Conv1d + SiLU + L2-norm + decay/beta across all (24 heads, nc chunks).
/// Slots: 0=qkvg(bf16[rows, 18528]), 1=params(*const GdpWyParams).
/// Grid: (24, nc, 1), Local: (128, 1, 1) = 4 wave32s (1 thread per DK dim 0..127).
pub fn buildGdpChunkQkv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const ss_sg = b.declareWorkgroupArray(tf32, 2 * 4 * 4);

    const qkvg = b.loadSlot(0);
    const params = b.loadSlot(1);

    const h = b.workgroupIdX();
    const ch = b.workgroupIdY();
    const tid = b.localIdX();
    const sg = b.shr32(tid, b.constU32(5));
    const lane = b.and32(tid, b.constU32(31));

    const rows = loadParamU32(&b, params, 17 * 8);
    const nc_val = loadParamU32(&b, params, 17 * 8 + 4);
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(H_NUM)), b.uGe(ch, nc_val)));
    b.ret();
    b.ifEnd(oob);

    const conv_base = loadParamU64(&b, params, 1);
    const conv_q = loadParamU64(&b, params, 2);
    const conv_k = loadParamU64(&b, params, 3);
    const conv_v = loadParamU64(&b, params, 4);
    const a_log_ptr = loadParamU64(&b, params, 5);
    const dt_bias_ptr = loadParamU64(&b, params, 6);
    const scr_q = loadParamU64(&b, params, 7);
    const scr_k = loadParamU64(&b, params, 8);
    const scr_v = loadParamU64(&b, params, 9);
    const scr_lg = loadParamU64(&b, params, 14);
    const scr_bt = loadParamU64(&b, params, 15);

    const r_base = b.umul(ch, b.constU32(C_TOK));
    const q_off = b.uadd(b.umul(b.umul(h, nc_val), b.constU32(C_QT)), b.umul(ch, b.constU32(C_QT)));
    const k_off = b.uadd(b.umul(b.umul(h, nc_val), b.constU32(C_STEP)), b.umul(ch, b.constU32(C_STEP)));
    const q_c = b.addrOff(scr_q, b.mulU64(b.u32ToU64(q_off), b.constU64(DK * 2)));
    const k_c = b.addrOff(scr_k, b.mulU64(b.u32ToU64(k_off), b.constU64(DK * 2)));
    const v_c = b.addrOff(scr_v, b.mulU64(b.u32ToU64(k_off), b.constU64(DV * 2)));
    const lg_c = b.addrOff(scr_lg, b.shlU64(b.u32ToU64(k_off), 2));
    const bt_c = b.addrOff(scr_bt, b.shlU64(b.u32ToU64(k_off), 2));
    const conv_head = b.addrOff(conv_base, b.mulU64(b.u32ToU64(h), b.constU64(3 * HEAD_CH * 2)));

    const cq = b.uadd(b.constU32(Q_OFF), b.uadd(b.umul(h, b.constU32(DK)), tid));
    const cw_q = loadBf16x4(&b, b.addrOff(conv_q, b.shlU64(b.u32ToU64(b.uadd(b.umul(h, b.constU32(DK)), tid)), 3)));

    var ck: [3]u32 = undefined;
    var cv: [3]u32 = undefined;
    var cw_k: [3][4]u32 = undefined;
    var cw_v: [3][4]u32 = undefined;
    const is_v = b.uLt(tid, b.constU32(DV));
    const tid_v = b.select(tu32, is_v, tid, b.constU32(0));
    inline for (0..NH) |m| {
        const kh = b.uadd(b.umul(h, b.constU32(NH)), b.constU32(m));
        ck[m] = b.uadd(b.constU32(K_OFF), b.uadd(b.umul(kh, b.constU32(DK)), tid));
        cw_k[m] = loadBf16x4(&b, b.addrOff(conv_k, b.shlU64(b.u32ToU64(b.uadd(b.umul(kh, b.constU32(DK)), tid)), 3)));
        cv[m] = b.uadd(b.constU32(V_OFF), b.uadd(b.umul(kh, b.constU32(DV)), tid_v));
        cw_v[m] = loadBf16x4(&b, b.addrOff(conv_v, b.shlU64(b.u32ToU64(b.uadd(b.umul(kh, b.constU32(DV)), tid_v)), 3)));
    }

    const loadHist = struct {
        fn go(bb: *Builder, qkvg_p: u32, ch_p: u32, c_qkv: u32, c_lc: u32, rm3: u32) u32 {
            const out_v = bb.declVarInit(bb.typeF32(), bb.constF32(0.0));
            var if_h = bb.ifBegin(bb.uLt(rm3, bb.constU32(3)));
            bb.storeVar(out_v, bb.loadBf16AsF32(bb.addrU16(ch_p, bb.uadd(bb.umul(rm3, bb.constU32(HEAD_CH)), c_lc))));
            bb.elseBegin(&if_h);
            bb.storeVar(out_v, bb.loadBf16AsF32(bb.addr2D(qkvg_p, bb.usub(rm3, bb.constU32(3)), bb.constU32(QKVG_STRIDE), c_qkv, 1)));
            bb.ifEnd(if_h);
            return bb.loadVar(out_v, bb.typeF32());
        }
    }.go;

    var q_w: [3]u32 = undefined;
    var k_w: [3][3]u32 = undefined;
    var v_w: [3][3]u32 = undefined;
    inline for (0..3) |t0| {
        const rm3 = b.uadd(r_base, b.constU32(t0));
        q_w[t0] = b.declVarInit(tf32, loadHist(&b, qkvg, conv_head, cq, tid, rm3));
        inline for (0..NH) |m| {
            const klc = b.uadd(b.constU32(DK + m * DK), tid);
            const vlc = b.uadd(b.constU32(DK + NH * DK + m * DV), tid_v);
            k_w[m][t0] = b.declVarInit(tf32, loadHist(&b, qkvg, conv_head, ck[m], klc, rm3));
            v_w[m][t0] = b.declVarInit(tf32, loadHist(&b, qkvg, conv_head, cv[m], vlc, rm3));
        }
    }

    const neg_a = b.fneg(b.exp(b.loadBf16AsF32(b.addrU16(a_log_ptr, h))));
    const dt_b = b.loadBf16AsF32(b.addrU16(dt_bias_ptr, h));

    const tc_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const tc = b.loadVar(tc_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(tc, b.constU32(C_TOK)));

    const r = b.uadd(r_base, tc);
    const p0 = b.umul(tc, b.constU32(3));
    var if_oob = b.ifBegin(b.uGe(r, rows));
    b.storeU16(b.addr2D(q_c, tc, b.constU32(DK), tid, 1), b.constU16(0));
    inline for (0..NH) |m| {
        b.storeU16(b.addr2D(k_c, b.uadd(p0, b.constU32(m)), b.constU32(DK), tid, 1), b.constU16(0));
        const if_vz = b.ifBegin(is_v);
        b.storeU16(b.addr2D(v_c, b.uadd(p0, b.constU32(m)), b.constU32(DV), tid, 1), b.constU16(0));
        b.ifEnd(if_vz);
    }
    const if_t0z = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    inline for (0..NH) |m| {
        b.storeF32(b.addrF32(lg_c, b.uadd(p0, b.constU32(m))), b.constF32(0.0));
        b.storeF32(b.addrF32(bt_c, b.uadd(p0, b.constU32(m))), b.constF32(0.0));
    }
    b.ifEnd(if_t0z);
    b.elseBegin(&if_oob);

    const qkvg_row = b.addr2D(qkvg, r, b.constU32(QKVG_STRIDE), b.constU32(0), 1);
    const q3 = b.loadBf16AsF32(b.addrU16(qkvg_row, cq));
    const q_acc = b.fma(cw_q[3], q3, b.fma(cw_q[2], b.loadVar(q_w[2], tf32), b.fma(cw_q[1], b.loadVar(q_w[1], tf32), b.fmul(cw_q[0], b.loadVar(q_w[0], tf32)))));
    const q_act = nc.emitRoundBf16(&b, nc.emitSilu(&b, q_acc));
    b.storeVar(q_w[0], b.loadVar(q_w[1], tf32));
    b.storeVar(q_w[1], b.loadVar(q_w[2], tf32));
    b.storeVar(q_w[2], q3);

    var k_act: [3]u32 = undefined;
    inline for (0..NH) |m| {
        const k3 = b.loadBf16AsF32(b.addrU16(qkvg_row, ck[m]));
        const ka = b.fma(cw_k[m][3], k3, b.fma(cw_k[m][2], b.loadVar(k_w[m][2], tf32), b.fma(cw_k[m][1], b.loadVar(k_w[m][1], tf32), b.fmul(cw_k[m][0], b.loadVar(k_w[m][0], tf32)))));
        k_act[m] = nc.emitRoundBf16(&b, nc.emitSilu(&b, ka));
        b.storeVar(k_w[m][0], b.loadVar(k_w[m][1], tf32));
        b.storeVar(k_w[m][1], b.loadVar(k_w[m][2], tf32));
        b.storeVar(k_w[m][2], k3);

        const if_vm = b.ifBegin(is_v);
        const v3 = b.loadBf16AsF32(b.addrU16(qkvg_row, cv[m]));
        const va = b.fma(cw_v[m][3], v3, b.fma(cw_v[m][2], b.loadVar(v_w[m][2], tf32), b.fma(cw_v[m][1], b.loadVar(v_w[m][1], tf32), b.fmul(cw_v[m][0], b.loadVar(v_w[m][0], tf32)))));
        b.storeF32AsBf16(b.addr2D(v_c, b.uadd(p0, b.constU32(m)), b.constU32(DV), tid, 1), nc.emitSilu(&b, va));
        b.storeVar(v_w[m][0], b.loadVar(v_w[m][1], tf32));
        b.storeVar(v_w[m][1], b.loadVar(v_w[m][2], tf32));
        b.storeVar(v_w[m][2], v3);
        b.ifEnd(if_vm);
    }

    const sq = nc.reduceWave32Sum(&b, b.fmul(q_act, q_act));
    const sk0 = nc.reduceWave32Sum(&b, b.fmul(k_act[0], k_act[0]));
    const sk1 = nc.reduceWave32Sum(&b, b.fmul(k_act[1], k_act[1]));
    const sk2 = nc.reduceWave32Sum(&b, b.fmul(k_act[2], k_act[2]));
    const pp_base = b.shl32(b.and32(tc, b.constU32(1)), b.constU32(4));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(ss_sg, b.uadd(pp_base, sg), sq);
    b.storeWorkgroup(ss_sg, b.uadd(pp_base, b.uadd(b.constU32(4), sg)), sk0);
    b.storeWorkgroup(ss_sg, b.uadd(pp_base, b.uadd(b.constU32(8), sg)), sk1);
    b.storeWorkgroup(ss_sg, b.uadd(pp_base, b.uadd(b.constU32(12), sg)), sk2);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var inv_n: [4]u32 = undefined;
    inline for (0..4) |qi| {
        const off = b.uadd(pp_base, b.constU32(qi * 4));
        const s01 = b.fadd(b.loadWorkgroup(ss_sg, off), b.loadWorkgroup(ss_sg, b.uadd(off, b.constU32(1))));
        const s23 = b.fadd(b.loadWorkgroup(ss_sg, b.uadd(off, b.constU32(2))), b.loadWorkgroup(ss_sg, b.uadd(off, b.constU32(3))));
        const rn = b.inverseSqrt(b.fadd(b.fadd(s01, s23), b.constF32(1e-6)));
        inv_n[qi] = if (qi == 0) b.fmul(rn, b.constF32(Q_SCALE)) else rn;
    }

    b.storeF32AsBf16(b.addr2D(q_c, tc, b.constU32(DK), tid, 1), b.fmul(q_act, inv_n[0]));
    inline for (0..NH) |m| {
        b.storeF32AsBf16(b.addr2D(k_c, b.uadd(p0, b.constU32(m)), b.constU32(DK), tid, 1), b.fmul(k_act[m], inv_n[1 + m]));
    }

    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    const dec = b.fmul(neg_a, nc.emitSoftplus(&b, b.fadd(b.loadBf16AsF32(b.addrU16(qkvg_row, b.uadd(b.constU32(D_OFF), h))), dt_b)));
    b.storeF32(b.addrF32(lg_c, p0), dec);
    b.storeF32(b.addrF32(lg_c, b.uadd(p0, b.constU32(1))), b.constF32(0.0));
    b.storeF32(b.addrF32(lg_c, b.uadd(p0, b.constU32(2))), b.constF32(0.0));
    inline for (0..NH) |m| {
        const bv = nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(qkvg_row, b.uadd(b.constU32(B_OFF), b.uadd(b.umul(h, b.constU32(NH)), b.constU32(m))))));
        b.storeF32(b.addrF32(bt_c, b.uadd(p0, b.constU32(m))), bv);
    }
    b.ifEnd(if_t0);
    b.ifEnd(if_oob);

    b.loopContinue(lp);
    b.storeVar(tc_v, b.uadd(tc, b.constU32(1)));
    b.loopEnd(lp);

    // Zero-pad Q rows 21..31 and delta step 63
    inline for (C_TOK..C_QT) |zp| {
        b.storeU16(b.addr2D(q_c, b.constU32(zp), b.constU32(DK), tid, 1), b.constU16(0));
    }
    b.storeU16(b.addr2D(k_c, b.constU32(63), b.constU32(DK), tid, 1), b.constU16(0));
    const if_v63 = b.ifBegin(is_v);
    b.storeU16(b.addr2D(v_c, b.constU32(63), b.constU32(DV), tid, 1), b.constU16(0));
    b.ifEnd(if_v63);
    const if_t63 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    b.storeF32(b.addrF32(lg_c, b.constU32(63)), b.constF32(0.0));
    b.storeF32(b.addrF32(bt_c, b.constU32(63)), b.constF32(0.0));
    b.ifEnd(if_t63);

    return try b.finish();
}
