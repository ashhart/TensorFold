//! NemoChonk normalization & MTP prep kernels (add_rms_norm, mtp_prep, dual_rms_norm, layer_norm).
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const Builder = spv.Builder;

/// Slots: 0=res, 1=upd, 2=extra, 3=norm_w, 4=y, 5=(D, rows), 6=(eps_f32, has_extra).
pub fn buildAddRmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);

    const res_ptr = b.loadSlot(0);
    const upd_ptr = b.loadSlot(1);
    const ext_ptr = b.loadSlot(2);
    const nw_ptr = b.loadSlot(3);
    const y_ptr = b.loadSlot(4);
    const dim = b.loadSlotU32Lo(5);
    const rows = b.loadSlotU32Hi(5);
    const eps = b.loadSlotF32Lo(6);
    const has_extra = b.iNotEqual(b.loadSlotU32Hi(6), b.constU32(0));

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const d4_lim = b.shr32(dim, b.constU32(2));
    const rb = b.addr2D(res_ptr, r, d4_lim, b.constU32(0), 3);
    const ub = b.addr2D(upd_ptr, r, d4_lim, b.constU32(0), 3);
    const eb = b.addr2D(ext_ptr, r, d4_lim, b.constU32(0), 3);
    const yb = b.addr2D(y_ptr, r, d4_lim, b.constU32(0), 3);

    var vr: [8][4]u32 = undefined;
    inline for (0..8) |c| {
        inline for (0..4) |j| vr[c][j] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..8) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const u_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(ub, boff)));
        var u_v: [4]u32 = undefined;
        inline for (0..4) |j| u_v[j] = b.declVarInit(tf32, u_raw[j]);
        const if_ext = b.ifBegin(has_extra);
        const e_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(eb, boff)));
        inline for (0..4) |j| b.storeVar(u_v[j], nc.emitRoundBf16(&b, b.fadd(u_raw[j], e_raw[j])));
        b.ifEnd(if_ext);

        const r_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(rb, boff)));
        var nv: [4]u32 = undefined;
        var ss_loc = b.loadVar(ss_v, tf32);
        inline for (0..4) |j| {
            nv[j] = nc.emitRoundBf16(&b, b.fadd(r_raw[j], b.loadVar(u_v[j], tf32)));
            b.storeVar(vr[c][j], nv[j]);
            ss_loc = b.fma(nv[j], nv[j], ss_loc);
        }
        b.storeVar(ss_v, ss_loc);
        b.storeV2U32(b.addrOff(rb, boff), nc.emitPackBf16x4(&b, nv[0], nv[1], nv[2], nv[3]));
        b.ifEnd(if_in);
    }

    const wsum = nc.reduceWave32Sum(&b, b.loadVar(ss_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, wsum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot = b.loadWorkgroup(part, b.constU32(0));
    inline for (1..8) |i| tot = b.fadd(tot, b.loadWorkgroup(part, b.constU32(i)));
    const rstd = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, dim)), eps));

    inline for (0..8) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const w = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw_ptr, boff)));
        const y4 = nc.emitPackBf16x4(
            &b,
            b.fmul(b.fmul(b.loadVar(vr[c][0], tf32), rstd), w[0]),
            b.fmul(b.fmul(b.loadVar(vr[c][1], tf32), rstd), w[1]),
            b.fmul(b.fmul(b.loadVar(vr[c][2], tf32), rstd), w[2]),
            b.fmul(b.fmul(b.loadVar(vr[c][3], tf32), rstd), w[3]),
        );
        b.storeV2U32(b.addrOff(yb, boff), y4);
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Fused MTP input prep: embed(ids) + rms_norm(e, norm_e) + rms_norm(h, norm_h) -> concat [e_n, h_n] (2*D).
pub fn buildMtpPrep(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const pe = b.declareWorkgroupArray(tf32, 8);
    const ph = b.declareWorkgroupArray(tf32, 8);

    const ids_ptr = b.loadSlot(0);
    const emb_ptr = b.loadSlot(1);
    const h_ptr = b.loadSlot(2);
    const ne_ptr = b.loadSlot(3);
    const nh_ptr = b.loadSlot(4);
    const cat_ptr = b.loadSlot(5);
    const dim = b.loadSlotU32Lo(6);
    const rows = b.loadSlotU32Hi(6);
    const eps = b.loadSlotF32Lo(7);

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const tok = b.loadU32(b.addrU32(ids_ptr, r));
    const d4_lim = b.shr32(dim, b.constU32(2));
    const eb = b.addr2D(emb_ptr, tok, d4_lim, b.constU32(0), 3);
    const hb = b.addr2D(h_ptr, r, d4_lim, b.constU32(0), 3);

    var ev: [8][4]u32 = undefined;
    var hv: [8][4]u32 = undefined;
    inline for (0..8) |c| {
        inline for (0..4) |j| {
            ev[c][j] = b.declVarInit(tf32, b.constF32(0.0));
            hv[c][j] = b.declVarInit(tf32, b.constF32(0.0));
        }
    }
    const sse_v = b.declVarInit(tf32, b.constF32(0.0));
    const ssh_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..8) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const e4 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(eb, boff)));
        const h4 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(hb, boff)));
        var se = b.loadVar(sse_v, tf32);
        var sh = b.loadVar(ssh_v, tf32);
        inline for (0..4) |j| {
            b.storeVar(ev[c][j], e4[j]);
            b.storeVar(hv[c][j], h4[j]);
            se = b.fma(e4[j], e4[j], se);
            sh = b.fma(h4[j], h4[j], sh);
        }
        b.storeVar(sse_v, se);
        b.storeVar(ssh_v, sh);
        b.ifEnd(if_in);
    }

    const we = nc.reduceWave32Sum(&b, b.loadVar(sse_v, tf32));
    const wh = nc.reduceWave32Sum(&b, b.loadVar(ssh_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(pe, sg, we);
    b.storeWorkgroup(ph, sg, wh);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tote = b.loadWorkgroup(pe, b.constU32(0));
    var toth = b.loadWorkgroup(ph, b.constU32(0));
    inline for (1..8) |i| {
        tote = b.fadd(tote, b.loadWorkgroup(pe, b.constU32(i)));
        toth = b.fadd(toth, b.loadWorkgroup(ph, b.constU32(i)));
    }
    const dim_f = b.uToF(tf32, dim);
    const rstde = b.inverseSqrt(b.fadd(b.fdiv(tote, dim_f), eps));
    const rstdh = b.inverseSqrt(b.fadd(b.fdiv(toth, dim_f), eps));

    const d4_2 = b.shl32(d4_lim, b.constU32(1));
    const dst0 = b.addr2D(cat_ptr, r, d4_2, b.constU32(0), 3);
    const dst1 = b.addr2D(cat_ptr, r, d4_2, d4_lim, 3);

    inline for (0..8) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const wne = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(ne_ptr, boff)));
        const wnh = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nh_ptr, boff)));
        b.storeV2U32(b.addrOff(dst0, boff), nc.emitPackBf16x4(
            &b,
            b.fmul(b.fmul(b.loadVar(ev[c][0], tf32), rstde), wne[0]),
            b.fmul(b.fmul(b.loadVar(ev[c][1], tf32), rstde), wne[1]),
            b.fmul(b.fmul(b.loadVar(ev[c][2], tf32), rstde), wne[2]),
            b.fmul(b.fmul(b.loadVar(ev[c][3], tf32), rstde), wne[3]),
        ));
        b.storeV2U32(b.addrOff(dst1, boff), nc.emitPackBf16x4(
            &b,
            b.fmul(b.fmul(b.loadVar(hv[c][0], tf32), rstdh), wnh[0]),
            b.fmul(b.fmul(b.loadVar(hv[c][1], tf32), rstdh), wnh[1]),
            b.fmul(b.fmul(b.loadVar(hv[c][2], tf32), rstdh), wnh[2]),
            b.fmul(b.fmul(b.loadVar(hv[c][3], tf32), rstdh), wnh[3]),
        ));
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Fused Dual (or single when slot6.hi == 0) RMSNorm on BF16 input (`mtp_res -> x_mixer [, x_shortcut]`).
pub fn buildDualRmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);

    const x_ptr = b.loadSlot(0);
    const w1_ptr = b.loadSlot(1);
    const y1_ptr = b.loadSlot(2);
    const w2_ptr = b.loadSlot(3);
    const y2_ptr = b.loadSlot(4);
    const dim = b.loadSlotU32Lo(5);
    const rows = b.loadSlotU32Hi(5);
    const eps = b.loadSlotF32Lo(6);
    const has_second = b.iNotEqual(b.loadSlotU32Hi(6), b.constU32(0));

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const d4_lim = b.shr32(dim, b.constU32(2));
    const xb = b.addr2D(x_ptr, r, d4_lim, b.constU32(0), 3);
    const y1b = b.addr2D(y1_ptr, r, d4_lim, b.constU32(0), 3);
    const y2b = b.addr2D(y2_ptr, r, d4_lim, b.constU32(0), 3);

    var vr: [8][4]u32 = undefined;
    inline for (0..8) |c| {
        inline for (0..4) |j| vr[c][j] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..8) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const v4 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(xb, boff)));
        var ss = b.loadVar(ss_v, tf32);
        inline for (0..4) |j| {
            b.storeVar(vr[c][j], v4[j]);
            ss = b.fma(v4[j], v4[j], ss);
        }
        b.storeVar(ss_v, ss);
        b.ifEnd(if_in);
    }

    const wsum = nc.reduceWave32Sum(&b, b.loadVar(ss_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, wsum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot = b.loadWorkgroup(part, b.constU32(0));
    inline for (1..8) |i| tot = b.fadd(tot, b.loadWorkgroup(part, b.constU32(i)));
    const rstd = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, dim)), eps));

    inline for (0..8) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const w1 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(w1_ptr, boff)));
        const s0 = b.fmul(b.loadVar(vr[c][0], tf32), rstd);
        const s1 = b.fmul(b.loadVar(vr[c][1], tf32), rstd);
        const s2 = b.fmul(b.loadVar(vr[c][2], tf32), rstd);
        const s3 = b.fmul(b.loadVar(vr[c][3], tf32), rstd);
        b.storeV2U32(b.addrOff(y1b, boff), nc.emitPackBf16x4(&b, b.fmul(s0, w1[0]), b.fmul(s1, w1[1]), b.fmul(s2, w1[2]), b.fmul(s3, w1[3])));
        const if_s2 = b.ifBegin(has_second);
        const w2 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(w2_ptr, boff)));
        b.storeV2U32(b.addrOff(y2b, boff), nc.emitPackBf16x4(&b, b.fmul(s0, w2[0]), b.fmul(s1, w2[1]), b.fmul(s2, w2[2]), b.fmul(s3, w2[3])));
        b.ifEnd(if_s2);
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// LayerNorm with weight + bias (for DSA indexer q_input_norm [3072], eps=1e-6).
pub fn buildLayerNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const psum = b.declareWorkgroupArray(tf32, 8);
    const pvar = b.declareWorkgroupArray(tf32, 8);

    const x_ptr = b.loadSlot(0);
    const w_ptr = b.loadSlot(1);
    const bias_ptr = b.loadSlot(2);
    const y_ptr = b.loadSlot(3);
    const dim = b.loadSlotU32Lo(4);
    const rows = b.loadSlotU32Hi(4);
    const eps = b.loadSlotF32Lo(5);

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const xr = b.addr2D(x_ptr, r, dim, b.constU32(0), 1);
    const yr = b.addr2D(y_ptr, r, dim, b.constU32(0), 1);

    const s_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, t);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, dim));
    b.storeVar(s_v, b.fadd(b.loadVar(s_v, tf32), b.loadBf16AsF32(b.addrU16(xr, d1))));
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const ws = nc.reduceWave32Sum(&b, b.loadVar(s_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(psum, sg, ws);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot_s = b.loadWorkgroup(psum, b.constU32(0));
    inline for (1..8) |i| tot_s = b.fadd(tot_s, b.loadWorkgroup(psum, b.constU32(i)));
    const dim_f = b.uToF(tf32, dim);
    const mean = b.fdiv(tot_s, dim_f);

    const v_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, t);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(d2, dim));
    const diff = b.fsub(b.loadBf16AsF32(b.addrU16(xr, d2)), mean);
    b.storeVar(v_v, b.fma(diff, diff, b.loadVar(v_v, tf32)));
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    const wv = nc.reduceWave32Sum(&b, b.loadVar(v_v, tf32));
    const if_l0b = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(pvar, sg, wv);
    b.ifEnd(if_l0b);
    b.workgroupBarrier();

    var tot_v = b.loadWorkgroup(pvar, b.constU32(0));
    inline for (1..8) |i| tot_v = b.fadd(tot_v, b.loadWorkgroup(pvar, b.constU32(i)));
    const rstd = b.inverseSqrt(b.fadd(b.fdiv(tot_v, dim_f), eps));

    b.storeVar(d_v, t);
    const lp3 = b.loopBegin();
    const d3 = b.loadVar(d_v, tu32);
    b.loopCond(lp3, b.uLt(d3, dim));
    const xv = b.fsub(b.loadBf16AsF32(b.addrU16(xr, d3)), mean);
    const wval = b.loadBf16AsF32(b.addrU16(w_ptr, d3));
    const bval = b.loadBf16AsF32(b.addrU16(bias_ptr, d3));
    b.storeF32AsBf16(b.addrU16(yr, d3), b.fma(b.fmul(xv, rstd), wval, bval));
    b.loopContinue(lp3);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp3);

    return try b.finish();
}

/// Gather-copy `n_rows` rows of bf16[dim] from `src[idx[r]]` into `dst[r]` (1 WG/row, v4u32 burst copy).
pub fn buildCopyRowsBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();

    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const idx_ptr = b.loadSlot(2);
    const dim = b.loadSlotU32Lo(3);
    const n_rows = b.loadSlotU32Hi(3);

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const oob = b.ifBegin(b.uGe(r, n_rows));
    b.ret();
    b.ifEnd(oob);

    const src_r = b.loadU32(b.addrU32(idx_ptr, r));
    const sr = b.addr2D(src, src_r, dim, b.constU32(0), 1);
    const dr = b.addr2D(dst, r, dim, b.constU32(0), 1);
    const dim_v4 = b.shr32(dim, b.constU32(3));

    const i_v = b.declVarInit(tu32, t);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, dim_v4));
    b.storeV4U32(b.addrV4(dr, i), b.loadV4U32(b.addrV4(sr, i)));
    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(i, b.constU32(256)));
    b.loopEnd(lp);
    return try b.finish();
}
