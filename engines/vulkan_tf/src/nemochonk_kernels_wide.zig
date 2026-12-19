//! NemoChonk Wide Residual (3 streams) with inline precomputed BF16-exact scales
//! and 128-bit `v4u32` (8 BF16/load) coalesced memory passes, plus Wide Embed.
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

/// Passed via Encoder.setValue(params, slot) -> 64 bytes (zero global logit loads!).
pub const WideFastParams = extern struct {
    ww: [3]f32 = .{ 0.0, 0.0, 0.0 },
    rt: [3]f32 = .{ 1.0, 1.0, 1.0 },
    f1: [3]f32 = .{ 0.0, 0.0, 0.0 },
    f2: [3]f32 = .{ 0.0, 0.0, 0.0 },
    dim: u32 = 3072,
    rows: u32 = 1,
    eps: f32 = 1e-5,
    flags: u32 = 0, // bit 0 = has_extra, bit 1 = has_read2
};

fn loadParamF32(b: *Builder, p: u32, idx: u32) u32 {
    return b.loadF32(b.addrF32(p, b.constU32(idx)));
}

fn loadParamU32(b: *Builder, p: u32, idx: u32) u32 {
    return b.loadU32(b.addrU32(p, b.constU32(idx)));
}

/// Embed token IDs and replicate across 3 wide residual streams (128-bit v4u32):
/// streams[r, s, d] = tok_emb[ids[r], d] for s in 0..3.
/// Slots: 0=ids(u32), 1=tok_emb(bf16), 2=streams(bf16), 3=(D, rows).
/// Grid: (ceil(D/8 / 256), rows, 1), Local: (256, 1, 1).
pub fn buildEmbedWide(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const ids = b.loadSlot(0);
    const table = b.loadSlot(1);
    const streams = b.loadSlot(2);
    const dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);

    const d8 = b.globalIdX();
    const r = b.workgroupIdY();
    const d8_lim = b.shr32(dim, b.constU32(3));
    const oob = b.ifBegin(b.logicalOr(b.uGe(r, rows), b.uGe(d8, d8_lim)));
    b.ret();
    b.ifEnd(oob);

    const tok = b.loadU32(b.addrU32(ids, r));
    const val = b.loadV4U32(b.addr2D(table, tok, d8_lim, d8, 4));

    const r3 = b.umul(r, b.constU32(3));
    inline for (0..3) |s| {
        b.storeV4U32(b.addr2D(streams, b.uadd(r3, b.constU32(s)), d8_lim, d8, 4), val);
    }
    return try b.finish();
}

/// Fused Wide Read (1 or 2 reads) + RMSNorm in ONE 128-bit v4u32 pass (D=3072 -> D8=384 = 2 iters!).
/// Slots: 0=streams, 1=norm_w1, 2=out1, 3=norm_w2, 4=out2, 5=params(*const WideFastParams).
/// Grid: (rows, 1, 1), Local: (256, 1, 1) = 8 wave32s.
pub fn buildWideReadNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part1 = b.declareWorkgroupArray(tf32, 8);
    const part2 = b.declareWorkgroupArray(tf32, 8);

    const streams = b.loadSlot(0);
    const nw1_ptr = b.loadSlot(1);
    const out1_ptr = b.loadSlot(2);
    const nw2_ptr = b.loadSlot(3);
    const out2_ptr = b.loadSlot(4);
    const params = b.loadSlot(5);

    const dim = loadParamU32(&b, params, 12);
    const rows = loadParamU32(&b, params, 13);
    const eps = loadParamF32(&b, params, 14);
    const flags = loadParamU32(&b, params, 15);
    const has_r2 = b.iNotEqual(b.and32(flags, b.constU32(2)), b.constU32(0));

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const f1 = [3]u32{ loadParamF32(&b, params, 6), loadParamF32(&b, params, 7), loadParamF32(&b, params, 8) };
    const f2 = [3]u32{ loadParamF32(&b, params, 9), loadParamF32(&b, params, 10), loadParamF32(&b, params, 11) };

    const d8_lim = b.shr32(dim, b.constU32(3)); // 384 for D=3072
    const r3 = b.umul(r, b.constU32(3));
    const s0_base = b.addr2D(streams, r3, d8_lim, b.constU32(0), 4);
    const s1_base = b.addr2D(streams, b.uadd(r3, b.constU32(1)), d8_lim, b.constU32(0), 4);
    const s2_base = b.addr2D(streams, b.uadd(r3, b.constU32(2)), d8_lim, b.constU32(0), 4);

    // D <= 4096 => D8 <= 512 => max 2 iterations of 256 threads!
    var m1_reg: [4][8]u32 = undefined;
    var m2_reg: [4][8]u32 = undefined;
    inline for (0..4) |c| {
        inline for (0..8) |j| {
            m1_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
            m2_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
        }
    }
    const ss1_v = b.declVarInit(tf32, b.constF32(0.0));
    const ss2_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..4) |c| {
        const d8 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d8, d8_lim));
        const boff = b.shlU64(b.u32ToU64(d8), 4);
        const v0 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(s0_base, boff)));
        const v1 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(s1_base, boff)));
        const v2 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(s2_base, boff)));
        var ss1_loc = b.loadVar(ss1_v, tf32);
        inline for (0..8) |j| {
            const m1 = nc.emitRoundBf16(&b, b.fma(f1[2], v2[j], b.fma(f1[1], v1[j], b.fmul(f1[0], v0[j]))));
            b.storeVar(m1_reg[c][j], m1);
            ss1_loc = b.fma(m1, m1, ss1_loc);
        }
        b.storeVar(ss1_v, ss1_loc);

        const if_r2_b = b.ifBegin(has_r2);
        var ss2_loc = b.loadVar(ss2_v, tf32);
        inline for (0..8) |j| {
            const m2 = nc.emitRoundBf16(&b, b.fma(f2[2], v2[j], b.fma(f2[1], v1[j], b.fmul(f2[0], v0[j]))));
            b.storeVar(m2_reg[c][j], m2);
            ss2_loc = b.fma(m2, m2, ss2_loc);
        }
        b.storeVar(ss2_v, ss2_loc);
        b.ifEnd(if_r2_b);
        b.ifEnd(if_in);
    }

    const w1_sum = nc.reduceWave32Sum(&b, b.loadVar(ss1_v, tf32));
    const w2_sum = nc.reduceWave32Sum(&b, b.loadVar(ss2_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part1, sg, w1_sum);
    b.storeWorkgroup(part2, sg, w2_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot1 = b.loadWorkgroup(part1, b.constU32(0));
    var tot2 = b.loadWorkgroup(part2, b.constU32(0));
    inline for (1..8) |i| {
        tot1 = b.fadd(tot1, b.loadWorkgroup(part1, b.constU32(i)));
        tot2 = b.fadd(tot2, b.loadWorkgroup(part2, b.constU32(i)));
    }
    const dim_f = b.uToF(tf32, dim);
    const rstd1 = b.inverseSqrt(b.fadd(b.fdiv(tot1, dim_f), eps));
    const rstd2 = b.inverseSqrt(b.fadd(b.fdiv(tot2, dim_f), eps));

    const o1_base = b.addr2D(out1_ptr, r, d8_lim, b.constU32(0), 4);
    const o2_base = b.addr2D(out2_ptr, r, d8_lim, b.constU32(0), 4);

    inline for (0..4) |c| {
        const d8 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d8, d8_lim));
        const boff = b.shlU64(b.u32ToU64(d8), 4);
        const w1 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(nw1_ptr, boff)));
        var o1v: [8]u32 = undefined;
        inline for (0..8) |j| o1v[j] = b.fmul(b.fmul(b.loadVar(m1_reg[c][j], tf32), rstd1), w1[j]);
        b.storeV4U32(b.addrOff(o1_base, boff), nc.emitPackBf16x8(&b, o1v));

        const if_r2_c = b.ifBegin(has_r2);
        const w2 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(nw2_ptr, boff)));
        var o2v: [8]u32 = undefined;
        inline for (0..8) |j| o2v[j] = b.fmul(b.fmul(b.loadVar(m2_reg[c][j], tf32), rstd2), w2[j]);
        b.storeV4U32(b.addrOff(o2_base, boff), nc.emitPackBf16x8(&b, o2v));
        b.ifEnd(if_r2_c);
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Fused Wide Write (with optional BF16-rounded extra_update) + 1 or 2 Wide Read + RMSNorm in ONE 128-bit pass!
/// Slots: 0=streams, 1=upd, 2=extra_upd, 3=norm_w1, 4=out1, 5=norm_w2, 6=out2, 7=params(*const WideFastParams).
/// Grid: (rows, 1, 1), Local: (256, 1, 1) = 8 wave32s.
pub fn buildWideWriteRead(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part1 = b.declareWorkgroupArray(tf32, 8);
    const part2 = b.declareWorkgroupArray(tf32, 8);

    const streams = b.loadSlot(0);
    const upd_ptr = b.loadSlot(1);
    const ext_ptr = b.loadSlot(2);
    const nw1_ptr = b.loadSlot(3);
    const out1_ptr = b.loadSlot(4);
    const nw2_ptr = b.loadSlot(5);
    const out2_ptr = b.loadSlot(6);
    const params = b.loadSlot(7);

    const dim = loadParamU32(&b, params, 12);
    const rows = loadParamU32(&b, params, 13);
    const eps = loadParamF32(&b, params, 14);
    const flags = loadParamU32(&b, params, 15);
    const has_extra = b.iNotEqual(b.and32(flags, b.constU32(1)), b.constU32(0));
    const has_r2 = b.iNotEqual(b.and32(flags, b.constU32(2)), b.constU32(0));

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const ww = [3]u32{ loadParamF32(&b, params, 0), loadParamF32(&b, params, 1), loadParamF32(&b, params, 2) };
    const ret_w = [3]u32{ loadParamF32(&b, params, 3), loadParamF32(&b, params, 4), loadParamF32(&b, params, 5) };
    const f1 = [3]u32{ loadParamF32(&b, params, 6), loadParamF32(&b, params, 7), loadParamF32(&b, params, 8) };
    const f2 = [3]u32{ loadParamF32(&b, params, 9), loadParamF32(&b, params, 10), loadParamF32(&b, params, 11) };

    const d8_lim = b.shr32(dim, b.constU32(3));
    const r3 = b.umul(r, b.constU32(3));
    const s0_base = b.addr2D(streams, r3, d8_lim, b.constU32(0), 4);
    const s1_base = b.addr2D(streams, b.uadd(r3, b.constU32(1)), d8_lim, b.constU32(0), 4);
    const s2_base = b.addr2D(streams, b.uadd(r3, b.constU32(2)), d8_lim, b.constU32(0), 4);
    const upd_base = b.addr2D(upd_ptr, r, d8_lim, b.constU32(0), 4);
    const ext_base = b.addr2D(ext_ptr, r, d8_lim, b.constU32(0), 4);

    var m1_reg: [4][8]u32 = undefined;
    var m2_reg: [4][8]u32 = undefined;
    inline for (0..4) |c| {
        inline for (0..8) |j| {
            m1_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
            m2_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
        }
    }
    const ss1_v = b.declVarInit(tf32, b.constF32(0.0));
    const ss2_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..4) |c| {
        const d8 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d8, d8_lim));
        const boff = b.shlU64(b.u32ToU64(d8), 4);

        const u_raw = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(upd_base, boff)));
        var u_v: [8]u32 = undefined;
        inline for (0..8) |j| u_v[j] = b.declVarInit(tf32, u_raw[j]);
        const if_ext = b.ifBegin(has_extra);
        const e_raw = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(ext_base, boff)));
        inline for (0..8) |j| {
            b.storeVar(u_v[j], nc.emitRoundBf16(&b, b.fadd(u_raw[j], e_raw[j])));
        }
        b.ifEnd(if_ext);

        const o0 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(s0_base, boff)));
        const o1 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(s1_base, boff)));
        const o2 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(s2_base, boff)));

        var ns0: [8]u32 = undefined;
        var ns1: [8]u32 = undefined;
        var ns2: [8]u32 = undefined;
        var ss1_loc = b.loadVar(ss1_v, tf32);
        inline for (0..8) |j| {
            const uj = b.loadVar(u_v[j], tf32);
            ns0[j] = nc.emitRoundBf16(&b, b.fma(uj, ww[0], b.fmul(o0[j], ret_w[0])));
            ns1[j] = nc.emitRoundBf16(&b, b.fma(uj, ww[1], b.fmul(o1[j], ret_w[1])));
            ns2[j] = nc.emitRoundBf16(&b, b.fma(uj, ww[2], b.fmul(o2[j], ret_w[2])));
            const m1 = nc.emitRoundBf16(&b, b.fma(f1[2], ns2[j], b.fma(f1[1], ns1[j], b.fmul(f1[0], ns0[j]))));
            b.storeVar(m1_reg[c][j], m1);
            ss1_loc = b.fma(m1, m1, ss1_loc);
        }
        b.storeVar(ss1_v, ss1_loc);

        b.storeV4U32(b.addrOff(s0_base, boff), nc.emitPackBf16x8(&b, ns0));
        b.storeV4U32(b.addrOff(s1_base, boff), nc.emitPackBf16x8(&b, ns1));
        b.storeV4U32(b.addrOff(s2_base, boff), nc.emitPackBf16x8(&b, ns2));

        const if_r2_b = b.ifBegin(has_r2);
        var ss2_loc = b.loadVar(ss2_v, tf32);
        inline for (0..8) |j| {
            const m2 = nc.emitRoundBf16(&b, b.fma(f2[2], ns2[j], b.fma(f2[1], ns1[j], b.fmul(f2[0], ns0[j]))));
            b.storeVar(m2_reg[c][j], m2);
            ss2_loc = b.fma(m2, m2, ss2_loc);
        }
        b.storeVar(ss2_v, ss2_loc);
        b.ifEnd(if_r2_b);
        b.ifEnd(if_in);
    }

    const w1_sum = nc.reduceWave32Sum(&b, b.loadVar(ss1_v, tf32));
    const w2_sum = nc.reduceWave32Sum(&b, b.loadVar(ss2_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part1, sg, w1_sum);
    b.storeWorkgroup(part2, sg, w2_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot1 = b.loadWorkgroup(part1, b.constU32(0));
    var tot2 = b.loadWorkgroup(part2, b.constU32(0));
    inline for (1..8) |i| {
        tot1 = b.fadd(tot1, b.loadWorkgroup(part1, b.constU32(i)));
        tot2 = b.fadd(tot2, b.loadWorkgroup(part2, b.constU32(i)));
    }
    const dim_f = b.uToF(tf32, dim);
    const rstd1 = b.inverseSqrt(b.fadd(b.fdiv(tot1, dim_f), eps));
    const rstd2 = b.inverseSqrt(b.fadd(b.fdiv(tot2, dim_f), eps));

    const o1_base = b.addr2D(out1_ptr, r, d8_lim, b.constU32(0), 4);
    const o2_base = b.addr2D(out2_ptr, r, d8_lim, b.constU32(0), 4);

    inline for (0..4) |c| {
        const d8 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d8, d8_lim));
        const boff = b.shlU64(b.u32ToU64(d8), 4);
        const w1 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(nw1_ptr, boff)));
        var o1v: [8]u32 = undefined;
        inline for (0..8) |j| o1v[j] = b.fmul(b.fmul(b.loadVar(m1_reg[c][j], tf32), rstd1), w1[j]);
        b.storeV4U32(b.addrOff(o1_base, boff), nc.emitPackBf16x8(&b, o1v));

        const if_r2_c = b.ifBegin(has_r2);
        const w2 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(nw2_ptr, boff)));
        var o2v: [8]u32 = undefined;
        inline for (0..8) |j| o2v[j] = b.fmul(b.fmul(b.loadVar(m2_reg[c][j], tf32), rstd2), w2[j]);
        b.storeV4U32(b.addrOff(o2_base, boff), nc.emitPackBf16x8(&b, o2v));
        b.ifEnd(if_r2_c);
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Standalone Wide Write (used for per-block golden verification, 128-bit v4u32 + inline scales).
/// Slots: 0=streams, 1=upd, 2=extra_upd, 3=params(*const WideFastParams).
/// Grid: (ceil(D/8/256), rows, 1), Local: (256, 1, 1).
pub fn buildWideWrite(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const streams = b.loadSlot(0);
    const upd_ptr = b.loadSlot(1);
    const ext_ptr = b.loadSlot(2);
    const params = b.loadSlot(3);

    const dim = loadParamU32(&b, params, 12);
    const rows = loadParamU32(&b, params, 13);
    const flags = loadParamU32(&b, params, 15);
    const has_extra = b.iNotEqual(b.and32(flags, b.constU32(1)), b.constU32(0));

    const d8 = b.globalIdX();
    const r = b.workgroupIdY();
    const d8_lim = b.shr32(dim, b.constU32(3));
    const oob = b.ifBegin(b.logicalOr(b.uGe(r, rows), b.uGe(d8, d8_lim)));
    b.ret();
    b.ifEnd(oob);

    const u_raw = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addr2D(upd_ptr, r, d8_lim, d8, 4)));
    var u_v: [8]u32 = undefined;
    inline for (0..8) |j| u_v[j] = b.declVarInit(tf32, u_raw[j]);
    const if_ext = b.ifBegin(has_extra);
    const e_raw = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addr2D(ext_ptr, r, d8_lim, d8, 4)));
    inline for (0..8) |j| {
        b.storeVar(u_v[j], nc.emitRoundBf16(&b, b.fadd(u_raw[j], e_raw[j])));
    }
    b.ifEnd(if_ext);

    const r3 = b.umul(r, b.constU32(3));
    inline for (0..3) |s| {
        const ww = loadParamF32(&b, params, s);
        const ret_w = loadParamF32(&b, params, 3 + s);
        const sa = b.addr2D(streams, b.uadd(r3, b.constU32(s)), d8_lim, d8, 4);
        const cur = nc.emitUnpackBf16x8(&b, b.loadV4U32(sa));
        var ns: [8]u32 = undefined;
        inline for (0..8) |j| {
            ns[j] = nc.emitRoundBf16(&b, b.fma(b.loadVar(u_v[j], tf32), ww, b.fmul(cur[j], ret_w)));
        }
        b.storeV4U32(sa, nc.emitPackBf16x8(&b, ns));
    }
    return try b.finish();
}
