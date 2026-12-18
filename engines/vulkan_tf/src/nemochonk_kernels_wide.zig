//! NemoChonk Wide Residual (3 streams), single-pass RMSNorm/LayerNorm,
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

/// Embed token IDs and replicate across 3 wide residual streams
pub fn buildEmbedWide(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const ids = b.loadSlot(0);
    const table = b.loadSlot(1);
    const streams = b.loadSlot(2);
    const dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);

    const d4 = b.globalIdX();
    const r = b.workgroupIdY();
    const d4_lim = b.shr32(dim, b.constU32(2));
    const oob = b.ifBegin(b.logicalOr(b.uGe(r, rows), b.uGe(d4, d4_lim)));
    b.ret();
    b.ifEnd(oob);

    const tok = b.loadU32(b.addrU32(ids, r));
    const src_addr = b.addr2D(table, tok, d4_lim, d4, 3); // 8 bytes per 4 bf16
    const val = b.loadV2U32(src_addr);

    const r3 = b.umul(r, b.constU32(3));
    inline for (0..3) |s| {
        const dst_addr = b.addr2D(streams, b.uadd(r3, b.constU32(s)), d4_lim, d4, 3);
        b.storeV2U32(dst_addr, val);
    }
    return try b.finish();
}

/// Fused Wide Read (1 or 2 reads) + RMSNorm in ONE pass over 3 streams (D = 3072 -> D4 = 768 = 3 * 256!).
pub fn buildWideReadNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part1 = b.declareWorkgroupArray(tf32, 8);
    const part2 = b.declareWorkgroupArray(tf32, 8);

    const streams = b.loadSlot(0);
    const rl1_ptr = b.loadSlot(1);
    const nw1_ptr = b.loadSlot(2);
    const out1_ptr = b.loadSlot(3);
    const rl2_ptr = b.loadSlot(4);
    const nw2_ptr = b.loadSlot(5);
    const out2_ptr = b.loadSlot(6);
    const dim = b.loadSlotU32Lo(7);
    const rows = b.loadSlotU32Hi(7);
    const eps = b.loadSlotF32Lo(8);
    const has_r2 = b.iNotEqual(b.loadSlotU32Hi(8), b.constU32(0));

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    var f1: [3]u32 = undefined;
    var f2_v: [3]u32 = undefined;
    inline for (0..3) |s| {
        f1[s] = nc.emitRoundBf16(&b, nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(rl1_ptr, b.constU32(s)))));
        f2_v[s] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const if_r2_a = b.ifBegin(has_r2);
    inline for (0..3) |s| {
        b.storeVar(f2_v[s], nc.emitRoundBf16(&b, nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(rl2_ptr, b.constU32(s))))));
    }
    b.ifEnd(if_r2_a);
    const f2 = [3]u32{ b.loadVar(f2_v[0], tf32), b.loadVar(f2_v[1], tf32), b.loadVar(f2_v[2], tf32) };

    const d4_lim = b.shr32(dim, b.constU32(2)); // 768 for D=3072
    const r3 = b.umul(r, b.constU32(3));
    const s0_base = b.addr2D(streams, r3, d4_lim, b.constU32(0), 3);
    const s1_base = b.addr2D(streams, b.uadd(r3, b.constU32(1)), d4_lim, b.constU32(0), 3);
    const s2_base = b.addr2D(streams, b.uadd(r3, b.constU32(2)), d4_lim, b.constU32(0), 3);

    // D=3072 -> D4=768 = 3 iterations of 256 threads; support up to 4 iterations (D <= 4096) in registers.
    var m1_reg: [4][4]u32 = undefined;
    var m2_reg: [4][4]u32 = undefined;
    inline for (0..4) |c| {
        inline for (0..4) |j| {
            m1_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
            m2_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
        }
    }
    const ss1_v = b.declVarInit(tf32, b.constF32(0.0));
    const ss2_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const v0 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(s0_base, b.shlU64(b.u32ToU64(d4), 3))));
        const v1 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(s1_base, b.shlU64(b.u32ToU64(d4), 3))));
        const v2 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(s2_base, b.shlU64(b.u32ToU64(d4), 3))));
        var ss1_loc = b.loadVar(ss1_v, tf32);
        inline for (0..4) |j| {
            const m1 = nc.emitRoundBf16(&b, b.fma(f1[2], v2[j], b.fma(f1[1], v1[j], b.fmul(f1[0], v0[j]))));
            b.storeVar(m1_reg[c][j], m1);
            ss1_loc = b.fma(m1, m1, ss1_loc);
        }
        b.storeVar(ss1_v, ss1_loc);

        const if_r2_b = b.ifBegin(has_r2);
        var ss2_loc = b.loadVar(ss2_v, tf32);
        inline for (0..4) |j| {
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

    const o1_base = b.addr2D(out1_ptr, r, d4_lim, b.constU32(0), 3);
    const o2_base = b.addr2D(out2_ptr, r, d4_lim, b.constU32(0), 3);

    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const w1 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw1_ptr, b.shlU64(b.u32ToU64(d4), 3))));
        const y1 = nc.emitPackBf16x4(
            &b,
            b.fmul(b.fmul(b.loadVar(m1_reg[c][0], tf32), rstd1), w1[0]),
            b.fmul(b.fmul(b.loadVar(m1_reg[c][1], tf32), rstd1), w1[1]),
            b.fmul(b.fmul(b.loadVar(m1_reg[c][2], tf32), rstd1), w1[2]),
            b.fmul(b.fmul(b.loadVar(m1_reg[c][3], tf32), rstd1), w1[3]),
        );
        b.storeV2U32(b.addrOff(o1_base, b.shlU64(b.u32ToU64(d4), 3)), y1);

        const if_r2_c = b.ifBegin(has_r2);
        const w2 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw2_ptr, b.shlU64(b.u32ToU64(d4), 3))));
        const y2 = nc.emitPackBf16x4(
            &b,
            b.fmul(b.fmul(b.loadVar(m2_reg[c][0], tf32), rstd2), w2[0]),
            b.fmul(b.fmul(b.loadVar(m2_reg[c][1], tf32), rstd2), w2[1]),
            b.fmul(b.fmul(b.loadVar(m2_reg[c][2], tf32), rstd2), w2[2]),
            b.fmul(b.fmul(b.loadVar(m2_reg[c][3], tf32), rstd2), w2[3]),
        );
        b.storeV2U32(b.addrOff(o2_base, b.shlU64(b.u32ToU64(d4), 3)), y2);
        b.ifEnd(if_r2_c);
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Fused Wide Write (`s = ret*s + ww*(upd + extra)`) + next Wide Read (1 or 2 reads) + RMSNorm!
pub fn buildWideWriteRead(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part1 = b.declareWorkgroupArray(tf32, 8);
    const part2 = b.declareWorkgroupArray(tf32, 8);

    const streams = b.loadSlot(0);
    const upd_ptr = b.loadSlot(1);
    const ext_ptr = b.loadSlot(2);
    const wl_ptr = b.loadSlot(3);
    const retl_ptr = b.loadSlot(4);
    const rl1_ptr = b.loadSlot(5);
    const nw1_ptr = b.loadSlot(6);
    const out1_ptr = b.loadSlot(7);
    const rl2_ptr = b.loadSlot(8);
    const nw2_ptr = b.loadSlot(9);
    const out2_ptr = b.loadSlot(10);
    const dim = b.loadSlotU32Lo(11);
    const rows = b.loadSlotU32Hi(11);
    const eps = b.loadSlotF32Lo(12);
    const max_forget = b.loadSlotF32Hi(12);
    const has_extra = b.iNotEqual(b.loadSlotU32Lo(13), b.constU32(0));
    const has_r2 = b.iNotEqual(b.loadSlotU32Hi(13), b.constU32(0));

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    var ww: [3]u32 = undefined;
    var ret_w: [3]u32 = undefined;
    var f1: [3]u32 = undefined;
    var f2_v: [3]u32 = undefined;
    inline for (0..3) |s| {
        const w_sig = nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(wl_ptr, b.constU32(s))));
        ww[s] = nc.emitRoundBf16(&b, b.fmul(b.constF32(2.0), w_sig));
        const r_sig = nc.emitSigmoid(&b, b.fneg(b.loadBf16AsF32(b.addrU16(retl_ptr, b.constU32(s)))));
        ret_w[s] = nc.emitRoundBf16(&b, b.fsub(b.constF32(1.0), b.fmul(max_forget, r_sig)));
        f1[s] = nc.emitRoundBf16(&b, nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(rl1_ptr, b.constU32(s)))));
        f2_v[s] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const if_r2_a = b.ifBegin(has_r2);
    inline for (0..3) |s| {
        b.storeVar(f2_v[s], nc.emitRoundBf16(&b, nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(rl2_ptr, b.constU32(s))))));
    }
    b.ifEnd(if_r2_a);
    const f2 = [3]u32{ b.loadVar(f2_v[0], tf32), b.loadVar(f2_v[1], tf32), b.loadVar(f2_v[2], tf32) };

    const d4_lim = b.shr32(dim, b.constU32(2));
    const r3 = b.umul(r, b.constU32(3));
    const s0_base = b.addr2D(streams, r3, d4_lim, b.constU32(0), 3);
    const s1_base = b.addr2D(streams, b.uadd(r3, b.constU32(1)), d4_lim, b.constU32(0), 3);
    const s2_base = b.addr2D(streams, b.uadd(r3, b.constU32(2)), d4_lim, b.constU32(0), 3);
    const upd_base = b.addr2D(upd_ptr, r, d4_lim, b.constU32(0), 3);
    const ext_base = b.addr2D(ext_ptr, r, d4_lim, b.constU32(0), 3);

    var m1_reg: [4][4]u32 = undefined;
    var m2_reg: [4][4]u32 = undefined;
    inline for (0..4) |c| {
        inline for (0..4) |j| {
            m1_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
            m2_reg[c][j] = b.declVarInit(tf32, b.constF32(0.0));
        }
    }
    const ss1_v = b.declVarInit(tf32, b.constF32(0.0));
    const ss2_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);

        const u_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(upd_base, boff)));
        var u_v: [4]u32 = undefined;
        inline for (0..4) |j| u_v[j] = b.declVarInit(tf32, u_raw[j]);
        const if_ext = b.ifBegin(has_extra);
        const e_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(ext_base, boff)));
        inline for (0..4) |j| {
            b.storeVar(u_v[j], nc.emitRoundBf16(&b, b.fadd(u_raw[j], e_raw[j])));
        }
        b.ifEnd(if_ext);

        const o0 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(s0_base, boff)));
        const o1 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(s1_base, boff)));
        const o2 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(s2_base, boff)));

        var ns0: [4]u32 = undefined;
        var ns1: [4]u32 = undefined;
        var ns2: [4]u32 = undefined;
        var ss1_loc = b.loadVar(ss1_v, tf32);
        inline for (0..4) |j| {
            const uj = b.loadVar(u_v[j], tf32);
            ns0[j] = nc.emitRoundBf16(&b, b.fma(uj, ww[0], b.fmul(o0[j], ret_w[0])));
            ns1[j] = nc.emitRoundBf16(&b, b.fma(uj, ww[1], b.fmul(o1[j], ret_w[1])));
            ns2[j] = nc.emitRoundBf16(&b, b.fma(uj, ww[2], b.fmul(o2[j], ret_w[2])));
            const m1 = nc.emitRoundBf16(&b, b.fma(f1[2], ns2[j], b.fma(f1[1], ns1[j], b.fmul(f1[0], ns0[j]))));
            b.storeVar(m1_reg[c][j], m1);
            ss1_loc = b.fma(m1, m1, ss1_loc);
        }
        b.storeVar(ss1_v, ss1_loc);

        b.storeV2U32(b.addrOff(s0_base, boff), nc.emitPackBf16x4(&b, ns0[0], ns0[1], ns0[2], ns0[3]));
        b.storeV2U32(b.addrOff(s1_base, boff), nc.emitPackBf16x4(&b, ns1[0], ns1[1], ns1[2], ns1[3]));
        b.storeV2U32(b.addrOff(s2_base, boff), nc.emitPackBf16x4(&b, ns2[0], ns2[1], ns2[2], ns2[3]));

        const if_r2_b = b.ifBegin(has_r2);
        var ss2_loc = b.loadVar(ss2_v, tf32);
        inline for (0..4) |j| {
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

    const o1_base = b.addr2D(out1_ptr, r, d4_lim, b.constU32(0), 3);
    const o2_base = b.addr2D(out2_ptr, r, d4_lim, b.constU32(0), 3);

    inline for (0..4) |c| {
        const d4 = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d4, d4_lim));
        const boff = b.shlU64(b.u32ToU64(d4), 3);
        const w1 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw1_ptr, boff)));
        const y1 = nc.emitPackBf16x4(
            &b,
            b.fmul(b.fmul(b.loadVar(m1_reg[c][0], tf32), rstd1), w1[0]),
            b.fmul(b.fmul(b.loadVar(m1_reg[c][1], tf32), rstd1), w1[1]),
            b.fmul(b.fmul(b.loadVar(m1_reg[c][2], tf32), rstd1), w1[2]),
            b.fmul(b.fmul(b.loadVar(m1_reg[c][3], tf32), rstd1), w1[3]),
        );
        b.storeV2U32(b.addrOff(o1_base, boff), y1);

        const if_r2_c = b.ifBegin(has_r2);
        const w2 = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrOff(nw2_ptr, boff)));
        const y2 = nc.emitPackBf16x4(
            &b,
            b.fmul(b.fmul(b.loadVar(m2_reg[c][0], tf32), rstd2), w2[0]),
            b.fmul(b.fmul(b.loadVar(m2_reg[c][1], tf32), rstd2), w2[1]),
            b.fmul(b.fmul(b.loadVar(m2_reg[c][2], tf32), rstd2), w2[2]),
            b.fmul(b.fmul(b.loadVar(m2_reg[c][3], tf32), rstd2), w2[3]),
        );
        b.storeV2U32(b.addrOff(o2_base, boff), y2);
        b.ifEnd(if_r2_c);
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// Standalone Wide Write (used for per-block golden verification).
pub fn buildWideWrite(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const streams = b.loadSlot(0);
    const upd_ptr = b.loadSlot(1);
    const ext_ptr = b.loadSlot(2);
    const wl_ptr = b.loadSlot(3);
    const retl_ptr = b.loadSlot(4);
    const dim = b.loadSlotU32Lo(5);
    const rows = b.loadSlotU32Hi(5);
    const max_forget = b.loadSlotF32Lo(6);
    const has_extra = b.iNotEqual(b.loadSlotU32Hi(6), b.constU32(0));

    const d4 = b.globalIdX();
    const r = b.workgroupIdY();
    const d4_lim = b.shr32(dim, b.constU32(2));
    const oob = b.ifBegin(b.logicalOr(b.uGe(r, rows), b.uGe(d4, d4_lim)));
    b.ret();
    b.ifEnd(oob);

    const u_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(upd_ptr, r, d4_lim, d4, 3)));
    var u_v: [4]u32 = undefined;
    inline for (0..4) |j| u_v[j] = b.declVarInit(tf32, u_raw[j]);
    const if_ext = b.ifBegin(has_extra);
    const e_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(ext_ptr, r, d4_lim, d4, 3)));
    inline for (0..4) |j| {
        b.storeVar(u_v[j], nc.emitRoundBf16(&b, b.fadd(u_raw[j], e_raw[j])));
    }
    b.ifEnd(if_ext);

    const r3 = b.umul(r, b.constU32(3));
    inline for (0..3) |s| {
        const ww = nc.emitRoundBf16(&b, b.fmul(b.constF32(2.0), nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(wl_ptr, b.constU32(s))))));
        const ret_w = nc.emitRoundBf16(&b, b.fsub(b.constF32(1.0), b.fmul(max_forget, nc.emitSigmoid(&b, b.fneg(b.loadBf16AsF32(b.addrU16(retl_ptr, b.constU32(s))))))));
        const sa = b.addr2D(streams, b.uadd(r3, b.constU32(s)), d4_lim, d4, 3);
        const cur = nc.emitUnpackBf16x4(&b, b.loadV2U32(sa));
        var ns: [4]u32 = undefined;
        inline for (0..4) |j| {
            ns[j] = nc.emitRoundBf16(&b, b.fma(b.loadVar(u_v[j], tf32), ww, b.fmul(cur[j], ret_w)));
        }
        b.storeV2U32(sa, nc.emitPackBf16x4(&b, ns[0], ns[1], ns[2], ns[3]));
    }
    return try b.finish();
}
