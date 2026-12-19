//! NemoChonk DFlash2 SPIR-V Compute Kernels (Part 1):
//!   - `buildNcTap`:            target block-readout scatter [rows, H] -> [rows, taps, H] BF16
//!   - `buildDf2EmbedNorm`:     unscaled target tok_embeddings -> FP32 resid + RMSNorm BF16
//!   - `buildDf2Norm16`:        BF16 RMSNorm (fc output -> hidden_norm)
//!   - `buildDf2Conv`:          dynamic causal block conv (side=0, taps=4)
//!   - `buildDf2ConvAddNorm`:   fused dynamic conv(side=1) + BF16 residual add + RMSNorm
//!   - `buildDf2Silu`:          unclamped BF16 SwiGLU (bf16(silu(g)) * u)
//!   - `buildDf2Prep`:          per-head RMSNorm + optional NeoX Half-Split RoPE into Q and ring K/V!
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

/// Target block-readout tap: scatter [rows, width] BF16 into [rows, taps, width] slot `at`.
/// Slots: 0=R(bf16), 1=F(bf16), 2=(rows, width), 3=(taps, at).
/// Grid: (ceil(width/8 / 64), rows, 1), Local: (64, 1, 1).
pub fn buildNcTap(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const width = b.loadSlotU32Hi(2);
    const taps = b.loadSlotU32Lo(3);
    const at = b.loadSlotU32Hi(3);

    const d8 = b.globalIdX();
    const r = b.workgroupIdY();
    const w8 = b.shr32(width, b.constU32(3));
    const oob = b.ifBegin(b.logicalOr(b.uGe(d8, w8), b.uGe(r, rows)));
    b.ret();
    b.ifEnd(oob);

    const val = b.loadV4U32(b.addr2D(src, r, w8, d8, 4));
    const dst_row = b.uadd(b.umul(r, taps), at);
    b.storeV4U32(b.addr2D(dst, dst_row, w8, d8, 4), val);
    return try b.finish();
}

/// Fused unscaled tok_embeddings -> FP32 resid + RMSNorm -> BF16 out (D=3072 -> D4=768 = 3 iters).
/// Slots: 0=ids(u32), 1=E(bf16), 2=nw(bf16), 3=R(f32), 4=out(bf16), 5=(rows, width), 6=(eps_f32, 0).
/// Grid: (rows, 1, 1), Local: (256, 1, 1).
pub fn buildDf2EmbedNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);

    const ids = b.loadSlot(0);
    const emb = b.loadSlot(1);
    const nw = b.loadSlot(2);
    const resid = b.loadSlot(3);
    const out = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const width = b.loadSlotU32Hi(5);
    const eps = b.loadSlotF32Lo(6);

    const row = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const tok = b.loadU32(b.addrU32(ids, row));
    const w4 = b.shr32(width, b.constU32(2));
    const e_base = b.addr2D(emb, tok, w4, b.constU32(0), 3);
    const r_base = b.addr2D(resid, row, w4, b.constU32(0), 4);
    const o_base = b.addr2D(out, row, w4, b.constU32(0), 3);

    var reg: [4][4]u32 = undefined;
    inline for (0..4) |c| {
        inline for (0..4) |j| reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, w4));
        const ev = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(e_base, b.shlU64(b.u32ToU64(d4), 3))));
        b.storeV4F32(b.addrOff(r_base, b.shlU64(b.u32ToU64(d4), 4)), b.compositeConstruct(b.typeV4F32(), &ev));
        var ss_loc = b.loadVar(ss_v, tf32);
        inline for (0..4) |j| {
            b.storeVar(reg[c][j], ev[j]);
            ss_loc = b.fma(ev[j], ev[j], ss_loc);
        }
        b.storeVar(ss_v, ss_loc);
        b.ifEnd(if_in);
    }

    const ws = nc.reduceWave32Sum(&b, b.loadVar(ss_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, ws);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot = b.loadWorkgroup(part, b.constU32(0));
    inline for (1..8) |i| tot = b.fadd(tot, b.loadWorkgroup(part, b.constU32(i)));
    const inv = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, width)), eps));

    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, w4));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const wv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw, boff)));
        var ov: [4]u32 = undefined;
        inline for (0..4) |j| ov[j] = b.fmul(wv[j], nc.emitRoundBf16(&b, b.fmul(b.loadVar(reg[c][j], tf32), inv)));
        b.storeV2U32(b.addrOff(o_base, boff), nc.emitPackBf16x4(&b, ov[0], ov[1], ov[2], ov[3]));
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// BF16 RMSNorm (fc output -> hidden_norm, eps=1e-6).
/// Slots: 0=X(bf16), 1=nw(bf16), 2=out(bf16), 3=(rows, width), 4=(eps_f32, 0).
/// Grid: (rows, 1, 1), Local: (256, 1, 1).
pub fn buildDf2Norm16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);

    const x_ptr = b.loadSlot(0);
    const nw = b.loadSlot(1);
    const out = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const width = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);

    const row = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const w4 = b.shr32(width, b.constU32(2));
    const x_base = b.addr2D(x_ptr, row, w4, b.constU32(0), 3);
    const o_base = b.addr2D(out, row, w4, b.constU32(0), 3);

    var reg: [4][4]u32 = undefined;
    inline for (0..4) |c| {
        inline for (0..4) |j| reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, w4));
        const xv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(x_base, b.shlU64(b.u32ToU64(d4), 3))));
        var ss_loc = b.loadVar(ss_v, tf32);
        inline for (0..4) |j| {
            b.storeVar(reg[c][j], xv[j]);
            ss_loc = b.fma(xv[j], xv[j], ss_loc);
        }
        b.storeVar(ss_v, ss_loc);
        b.ifEnd(if_in);
    }

    const ws = nc.reduceWave32Sum(&b, b.loadVar(ss_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, ws);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot = b.loadWorkgroup(part, b.constU32(0));
    inline for (1..8) |i| tot = b.fadd(tot, b.loadWorkgroup(part, b.constU32(i)));
    const inv = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, width)), eps));

    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, w4));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const wv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw, boff)));
        var ov: [4]u32 = undefined;
        inline for (0..4) |j| ov[j] = b.fmul(wv[j], nc.emitRoundBf16(&b, b.fmul(b.loadVar(reg[c][j], tf32), inv)));
        b.storeV2U32(b.addrOff(o_base, boff), nc.emitPackBf16x4(&b, ov[0], ov[1], ov[2], ov[3]));
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Dynamic causal block conv (side=0, taps=4, groups=192 for H=3072, group_size=16).
/// Slots: 0=X(bf16), 1=D(bf16[rows, 2*taps*groups]), 2=base(bf16[2*taps*width]), 3=Y(bf16),
///        4=(rows, width), 5=(block, groups), 6=(side, taps).
/// Grid: (ceil(width/4 / 256), rows, 1), Local: (256, 1, 1).
pub fn buildDf2Conv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_ptr = b.loadSlot(0);
    const d_ptr = b.loadSlot(1);
    const base_ptr = b.loadSlot(2);
    const y_ptr = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const width = b.loadSlotU32Hi(4);
    const block = b.loadSlotU32Lo(5);
    const groups = b.loadSlotU32Hi(5);
    const side = b.loadSlotU32Lo(6);
    const taps = b.loadSlotU32Hi(6);

    const ch4 = b.globalIdX();
    const r = b.workgroupIdY();
    const w4 = b.shr32(width, b.constU32(2));
    const oob = b.ifBegin(b.logicalOr(b.uGe(ch4, w4), b.uGe(r, rows)));
    b.ret();
    b.ifEnd(oob);

    const ch = b.shl32(ch4, b.constU32(2));
    const g = b.udiv32(ch, b.udiv32(width, groups));
    const r_mod = b.umod32(r, block);
    const d_row = b.addr2D(d_ptr, r, b.umul(b.constU32(2), b.umul(taps, groups)), b.umul(side, b.umul(taps, groups)), 1);
    const bs_side = b.addrU16(base_ptr, b.umul(side, b.umul(taps, width)));

    var y_v: [4]u32 = undefined;
    inline for (0..4) |j| y_v[j] = b.declVarInit(tf32, b.constF32(0.0));

    const tp_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const tp = b.loadVar(tp_v, tu32);
    b.loopCond(lp, b.logicalAnd(b.uLt(tp, taps), b.uGe(r_mod, tp)));

    const xv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(x_ptr, b.usub(r, tp), w4, ch4, 3)));
    const bv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(bs_side, tp, w4, ch4, 3)));
    const dv = b.loadBf16AsF32(b.addrU16(d_row, b.uadd(b.umul(tp, groups), g)));
    inline for (0..4) |j| {
        const y0 = nc.emitRoundBf16(&b, b.fadd(b.loadVar(y_v[j], tf32), nc.emitRoundBf16(&b, b.fmul(bv[j], xv[j]))));
        b.storeVar(y_v[j], nc.emitRoundBf16(&b, b.fma(dv, xv[j], y0)));
    }
    b.loopContinue(lp);
    b.storeVar(tp_v, b.uadd(tp, b.constU32(1)));
    b.loopEnd(lp);

    b.storeV2U32(b.addr2D(y_ptr, r, w4, ch4, 3), nc.emitPackBf16x4(&b, b.loadVar(y_v[0], tf32), b.loadVar(y_v[1], tf32), b.loadVar(y_v[2], tf32), b.loadVar(y_v[3], tf32)));
    return try b.finish();
}

/// Fused dynamic conv(side=1) + BF16-rounded FP32 residual add + RMSNorm -> BF16 out!
/// Slots: 0=R(f32), 1=X(bf16), 2=D(bf16), 3=base(bf16), 4=nw(bf16), 5=out(bf16),
///        6=(rows, width), 7=(block, groups), 8=(side, taps), 9=(eps_f32, 0).
/// Grid: (rows, 1, 1), Local: (256, 1, 1).
pub fn buildDf2ConvAddNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);

    const resid = b.loadSlot(0);
    const x_ptr = b.loadSlot(1);
    const d_ptr = b.loadSlot(2);
    const base_ptr = b.loadSlot(3);
    const nw = b.loadSlot(4);
    const out = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const width = b.loadSlotU32Hi(6);
    const block = b.loadSlotU32Lo(7);
    const groups = b.loadSlotU32Hi(7);
    const side = b.loadSlotU32Lo(8);
    const taps = b.loadSlotU32Hi(8);
    const eps = b.loadSlotF32Lo(9);

    const row = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const w4 = b.shr32(width, b.constU32(2));
    const g_div = b.udiv32(width, groups);
    const r_mod = b.umod32(row, block);
    const d_row = b.addr2D(d_ptr, row, b.umul(b.constU32(2), b.umul(taps, groups)), b.umul(side, b.umul(taps, groups)), 1);
    const bs_side = b.addrU16(base_ptr, b.umul(side, b.umul(taps, width)));
    const r_base = b.addr2D(resid, row, w4, b.constU32(0), 4);
    const o_base = b.addr2D(out, row, w4, b.constU32(0), 3);

    var rcache: [4][4]u32 = undefined;
    inline for (0..4) |c| {
        inline for (0..4) |j| rcache[c][j] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    const tp_v = b.declVar(tu32);

    inline for (0..4) |c| {
        const ch4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(ch4, w4));
        const g = b.udiv32(b.shl32(ch4, b.constU32(2)), g_div);

        var y_v: [4]u32 = undefined;
        inline for (0..4) |j| y_v[j] = b.declVarInit(tf32, b.constF32(0.0));
        b.storeVar(tp_v, b.constU32(0));
        const lp = b.loopBegin();
        const tp = b.loadVar(tp_v, tu32);
        b.loopCond(lp, b.logicalAnd(b.uLt(tp, taps), b.uGe(r_mod, tp)));
        const xv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(x_ptr, b.usub(row, tp), w4, ch4, 3)));
        const bv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(bs_side, tp, w4, ch4, 3)));
        const dv = b.loadBf16AsF32(b.addrU16(d_row, b.uadd(b.umul(tp, groups), g)));
        inline for (0..4) |j| {
            const y0 = nc.emitRoundBf16(&b, b.fadd(b.loadVar(y_v[j], tf32), nc.emitRoundBf16(&b, b.fmul(bv[j], xv[j]))));
            b.storeVar(y_v[j], nc.emitRoundBf16(&b, b.fma(dv, xv[j], y0)));
        }
        b.loopContinue(lp);
        b.storeVar(tp_v, b.uadd(tp, b.constU32(1)));
        b.loopEnd(lp);

        const r_addr = b.addrOff(r_base, b.shlU64(b.u32ToU64(ch4), 4));
        const rv4 = b.loadV4F32(r_addr);
        var nv: [4]u32 = undefined;
        var ss_loc = b.loadVar(ss_v, tf32);
        inline for (0..4) |j| {
            nv[j] = nc.emitRoundBf16(&b, b.fadd(b.compositeExtract(tf32, rv4, j), b.loadVar(y_v[j], tf32)));
            b.storeVar(rcache[c][j], nv[j]);
            ss_loc = b.fma(nv[j], nv[j], ss_loc);
        }
        b.storeV4F32(r_addr, b.compositeConstruct(b.typeV4F32(), &nv));
        b.storeVar(ss_v, ss_loc);
        b.ifEnd(if_in);
    }

    const ws = nc.reduceWave32Sum(&b, b.loadVar(ss_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, ws);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot = b.loadWorkgroup(part, b.constU32(0));
    inline for (1..8) |i| tot = b.fadd(tot, b.loadWorkgroup(part, b.constU32(i)));
    const inv = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, width)), eps));

    inline for (0..4) |c| {
        const ch4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(ch4, w4));
        const boff = b.shlU64(b.u32ToU64(ch4), 3);
        const wv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw, boff)));
        var ov: [4]u32 = undefined;
        inline for (0..4) |j| ov[j] = b.fmul(wv[j], nc.emitRoundBf16(&b, b.fmul(b.loadVar(rcache[c][j], tf32), inv)));
        b.storeV2U32(b.addrOff(o_base, boff), nc.emitPackBf16x4(&b, ov[0], ov[1], ov[2], ov[3]));
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Unclamped BF16 SwiGLU on stacked [gate | up]: bf16(bf16(silu(g)) * u).
/// Slots: 0=GU(bf16[rows, 2*width]), 1=A(bf16[rows, width]), 2=(rows, width).
/// Grid: (ceil(width/4 / 256), rows, 1), Local: (256, 1, 1).
pub fn buildDf2Silu(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const gu = b.loadSlot(0);
    const out = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const width = b.loadSlotU32Hi(2);

    const ch4 = b.globalIdX();
    const r = b.workgroupIdY();
    const w4 = b.shr32(width, b.constU32(2));
    const oob = b.ifBegin(b.logicalOr(b.uGe(ch4, w4), b.uGe(r, rows)));
    b.ret();
    b.ifEnd(oob);

    const g_addr = b.addr2D(gu, r, b.shl32(w4, b.constU32(1)), ch4, 3);
    const u_addr = b.addrOff(g_addr, b.shlU64(b.u32ToU64(width), 1));
    const gv = nc.emitUnpackBf16x4(&b, b.loadV2U32(g_addr));
    const uv = nc.emitUnpackBf16x4(&b, b.loadV2U32(u_addr));
    var ov: [4]u32 = undefined;
    inline for (0..4) |j| ov[j] = b.fmul(nc.emitRoundBf16(&b, nc.emitSilu(&b, gv[j])), uv[j]);
    b.storeV2U32(b.addr2D(out, r, w4, ch4, 3), nc.emitPackBf16x4(&b, ov[0], ov[1], ov[2], ov[3]));
    return try b.finish();
}

/// Per-head RMSNorm (128 dims) + optional NeoX Half-Split RoPE into Q and ring K/V!
/// Slots: 0=X(bf16), 1=qw(bf16[128]), 2=kw(bf16[128]), 3=Q(bf16), 4=K_ring(bf16), 5=V_ring(bf16),
///        6=(rows, heads), 7=(kv_heads, pos0), 8=(stride, q_off), 9=(k_off, v_off),
///        10=(ring, rope), 11=(eps_f32, theta_f32).
/// Grid: (heads + kv_heads, rows, 1), Local: (32, 1, 1) = 1 wave32.
pub fn buildDf2Prep(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const nrm = b.declareWorkgroupArray(tf32, 128);

    const x_ptr = b.loadSlot(0);
    const qw = b.loadSlot(1);
    const kw = b.loadSlot(2);
    const q_out = b.loadSlot(3);
    const k_ring = b.loadSlot(4);
    const v_ring = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const heads = b.loadSlotU32Hi(6);
    const kv_heads = b.loadSlotU32Lo(7);
    const pos0 = b.loadSlotU32Hi(7);
    const stride = b.loadSlotU32Lo(8);
    const q_off = b.loadSlotU32Hi(8);
    const k_off = b.loadSlotU32Lo(9);
    const v_off = b.loadSlotU32Hi(9);
    const ring = b.loadSlotU32Lo(10);
    const use_rope = b.iNotEqual(b.loadSlotU32Hi(10), b.constU32(0));
    const eps = b.loadSlotF32Lo(11);
    const theta = b.loadSlotF32Hi(11);

    const unit = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(unit, b.uadd(heads, kv_heads)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const is_q = b.uLt(unit, heads);
    const head = b.select(tu32, is_q, unit, b.usub(unit, heads));
    const qk_col = b.uadd(b.select(tu32, is_q, q_off, k_off), b.shl32(head, b.constU32(7)));
    const src = b.addr2D(x_ptr, row, stride, qk_col, 1);
    const w_ptr = b.select(b.typeU64(), is_q, qw, kw);

    const pos = b.uadd(pos0, row);
    const slot = b.umod32(pos, ring);
    const q_dst = b.addr2D(q_out, b.uadd(b.umul(row, heads), head), b.constU32(128), b.constU32(0), 1);
    const k_dst = b.addr2D(k_ring, b.uadd(b.umul(slot, kv_heads), head), b.constU32(128), b.constU32(0), 1);
    const y_dst = b.select(b.typeU64(), is_q, q_dst, k_dst);

    var vv: [4]u32 = undefined;
    var ss = b.constF32(0.0);
    inline for (0..4) |j| {
        const c = b.uadd(lane, b.constU32(j * 32));
        vv[j] = b.loadBf16AsF32(b.addrU16(src, c));
        ss = b.fma(vv[j], vv[j], ss);
    }
    const inv = b.inverseSqrt(b.fadd(b.fmul(nc.reduceWave32Sum(&b, ss), b.constF32(1.0 / 128.0)), eps));
    inline for (0..4) |j| {
        const c = b.uadd(lane, b.constU32(j * 32));
        const wc = b.loadBf16AsF32(b.addrU16(w_ptr, c));
        b.storeWorkgroup(nrm, c, nc.emitRoundBf16(&b, b.fmul(wc, nc.emitRoundBf16(&b, b.fmul(vv[j], inv)))));
    }
    b.subgroupBarrier();

    const pos_f = b.uToF(tf32, pos);
    inline for (0..4) |j| {
        const d = b.uadd(lane, b.constU32(j * 32));
        const nd = b.loadWorkgroup(nrm, d);
        var if_rp = b.ifBegin(use_rope);
        const i_half = b.and32(d, b.constU32(63));
        const exp_arg = b.fmul(b.uToF(tf32, b.shl32(i_half, b.constU32(1))), b.constF32(1.0 / 128.0));
        const angle = b.fdiv(pos_f, b.pow(theta, exp_arg));
        const cs = nc.emitRoundBf16(&b, b.cos(angle));
        const sn = nc.emitRoundBf16(&b, b.sin(angle));
        const partner = if (j < 2) b.fneg(b.loadWorkgroup(nrm, b.uadd(d, b.constU32(64)))) else b.loadWorkgroup(nrm, b.usub(d, b.constU32(64)));
        const rot_out = b.fadd(nc.emitRoundBf16(&b, b.fmul(nd, cs)), nc.emitRoundBf16(&b, b.fmul(partner, sn)));
        b.storeF32AsBf16(b.addrU16(y_dst, d), rot_out);
        b.elseBegin(&if_rp);
        b.storeF32AsBf16(b.addrU16(y_dst, d), nd);
        b.ifEnd(if_rp);
    }

    const if_kv = b.ifBegin(b.logicalNot(is_q));
    const v_src = b.addr2D(x_ptr, row, stride, b.uadd(v_off, b.shl32(head, b.constU32(7))), 1);
    const v_dst = b.addr2D(v_ring, b.uadd(b.umul(slot, kv_heads), head), b.constU32(128), b.constU32(0), 1);
    inline for (0..4) |j| {
        const c = b.uadd(lane, b.constU32(j * 32));
        b.storeU16(b.addrU16(v_dst, c), b.loadU16(b.addrU16(v_src, c)));
    }
    b.ifEnd(if_kv);
    return try b.finish();
}
