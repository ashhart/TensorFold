//! NemoChonk fused 100% exact native BF16 LM-Head + Argmax kernels (M=1..8).
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

/// Persistent 128-WG fused exact BF16 LMHead + partial Argmax (128 threads = 4 wave32s, 1 row/wave).
pub fn buildLmHeadArgmax(a: std.mem.Allocator, comptime M: u32) ![]u32 {
    comptime std.debug.assert(M >= 1 and M <= 8);

    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sh_val = b.declareWorkgroupArray(tf32, 4 * M);
    const sh_idx = b.declareWorkgroupArray(tu32, 4 * M);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const part_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);

    const lane = b.localIdX();
    const wave = b.localIdY();
    const wg = b.workgroupIdX();

    const if_init = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..M) |rm| {
        const sidx = if (M == 1) wave else b.uadd(b.constU32(rm * 4), wave);
        b.storeWorkgroup(sh_val, sidx, b.constF32(-3.4028234e38));
        b.storeWorkgroup(sh_idx, sidx, b.constU32(0xFFFFFFFF));
    }
    b.ifEnd(if_init);

    const row_bytes = b.shlU64(b.u32ToU64(k_dim), 1);
    var acc_v: [M]u32 = undefined;
    inline for (0..M) |rm| acc_v[rm] = b.declVar(tf32);

    const r_v = b.declVarInit(tu32, b.uadd(b.shl32(wg, b.constU32(2)), wave));
    const lp_row = b.loopBegin();
    const r0 = b.loadVar(r_v, tu32);
    nc.loopCondDontUnroll(&b, lp_row, b.uLt(r0, n_dim));

    const w_row = b.addrOff(w_base, b.mulU64(b.u32ToU64(r0), row_bytes));
    inline for (0..M) |rm| b.storeVar(acc_v[rm], b.constF32(0.0));

    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(k, k_dim));

    const w_raw = b.loadV4U32Nt(b.addrU16(w_row, k));
    inline for (0..M) |rm| {
        const x_addr = if (M == 1) b.addrU16(x_base, k) else b.addr2D(x_base, b.constU32(rm), k_dim, k, 1);
        const x_raw = b.loadV4U32(x_addr);
        var al = b.loadVar(acc_v[rm], tf32);
        inline for (0..4) |wi| {
            const xw = b.compositeExtract(tu32, x_raw, wi);
            const ww = b.compositeExtract(tu32, w_raw, wi);
            al = b.fma(b.bf16FromU32Lo(xw), b.bf16FromU32Lo(ww), al);
            al = b.fma(b.bf16FromU32Hi(xw), b.bf16FromU32Hi(ww), al);
        }
        b.storeVar(acc_v[rm], al);
    }

    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(k, b.constU32(256)));
    b.loopEnd(lp);

    inline for (0..M) |rm| {
        const sum = nc.reduceWave32Sum(&b, b.loadVar(acc_v[rm], tf32));
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const sidx = if (M == 1) wave else b.uadd(b.constU32(rm * 4), wave);
        const bv = b.loadWorkgroup(sh_val, sidx);
        const bi = b.loadWorkgroup(sh_idx, sidx);
        const better = b.logicalOr(b.fGt(sum, bv), b.logicalAnd(b.fEq(sum, bv), b.uLt(r0, bi)));
        b.storeWorkgroup(sh_val, sidx, b.select(tf32, better, sum, bv));
        b.storeWorkgroup(sh_idx, sidx, b.select(tu32, better, r0, bi));
        b.ifEnd(if_l0);
    }

    b.loopContinue(lp_row);
    b.storeVar(r_v, b.uadd(r0, b.constU32(512)));
    b.loopEnd(lp_row);

    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.logicalAnd(b.iEqual(wave, b.constU32(0)), b.iEqual(lane, b.constU32(0))));
    inline for (0..M) |rm| {
        const base = rm * 4;
        var gv = b.loadWorkgroup(sh_val, b.constU32(base));
        var gi = b.loadWorkgroup(sh_idx, b.constU32(base));
        inline for (1..4) |wi| {
            const cv = b.loadWorkgroup(sh_val, b.constU32(base + wi));
            const ci = b.loadWorkgroup(sh_idx, b.constU32(base + wi));
            const gt = b.logicalOr(b.fGt(cv, gv), b.logicalAnd(b.fEq(cv, gv), b.uLt(ci, gi)));
            gv = b.select(tf32, gt, cv, gv);
            gi = b.select(tu32, gt, ci, gi);
        }
        const pair = b.compositeConstruct(b.typeV2U32(), &.{ b.bitcast(tu32, gv), gi });
        const dst = if (M == 1) b.addrElem(part_base, wg, 3) else b.addr2D(part_base, b.constU32(rm), b.constU32(128), wg, 3);
        b.storeV2U32(dst, pair);
    }
    b.ifEnd(if_t0);
    return try b.finish();
}
