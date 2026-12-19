//! NemoChonk native OCP MXFP4 routed experts (512 experts, I=4096, L=768, topk=10, clamped ReLU^2)
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub const XP_TM: u32 = 64;
pub const XP_BUCKET_STRIDE: u32 = 1024;
pub const NOWHERE: u32 = 0xFFFFFFFF;

/// Emit dot of two rows of 32 MXFP4 weights against ONE shared 32-BF16 activation load (2x MLP, 0.5x x-reads!).
pub fn emitMxfp4Block32Dot2(
    b: *Builder,
    wp0: u32,
    ws0: u32,
    wp1: u32,
    ws1: u32,
    x_addr: u32,
    acc0_in: u32,
    acc1_in: u32,
) [2]u32 {
    const tu32 = b.typeU32();
    const q0_v4 = b.loadV4U32Nt(wp0);
    const e0_u32 = b.uConvert(tu32, b.loadU8(ws0));
    const q1_v4 = b.loadV4U32Nt(wp1);
    const e1_u32 = b.uConvert(tu32, b.loadU8(ws1));
    const sc0 = nc.emitE8m0Fp4(b, e0_u32);
    const sc1 = nc.emitE8m0Fp4(b, e1_u32);
    var grp0 = b.constF32(0.0);
    var grp1 = b.constF32(0.0);
    inline for (0..4) |j| {
        const xv = nc.emitUnpackBf16x8(b, b.loadV4U32(b.addrOff(x_addr, b.constU64(j * 16))));
        grp0 = nc.emitFp4Dot8(b, b.compositeExtract(tu32, q0_v4, j), xv, grp0);
        grp1 = nc.emitFp4Dot8(b, b.compositeExtract(tu32, q1_v4, j), xv, grp1);
    }
    return .{ b.fma(grp0, sc0, acc0_in), b.fma(grp1, sc1, acc1_in) };
}

pub fn emitFp4Decode8(b: *Builder, word_u32: u32) [8]u32 {
    return nc.emitFp4Decode8(b, word_u32);
}

/// Single-token MXFP4 w1: 128 threads (4 wave32s), 8 lanes/sub-wave x 2 rows = 32 rows/WG, ZERO LDS/barriers!
pub fn buildXpW1R1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w1p_base = b.loadSlot(1);
    const w1s_base = b.loadSlot(2);
    const tids_base = b.loadSlot(3);
    const act_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const topk = b.loadSlotU32Lo(6);
    const clamp_scale = b.loadSlotF32Hi(6);

    const k_idx = b.workgroupIdY();
    const tid = b.localIdX();
    const sg = b.shr32(tid, b.constU32(5));
    const lane = b.and32(tid, b.constU32(31));

    const oob_k = b.ifBegin(b.uGe(k_idx, topk));
    b.ret();
    b.ifEnd(oob_k);

    const sub_id = b.uadd(b.shl32(b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), sg), b.constU32(2)), b.shr32(lane, b.constU32(3)));
    const n0 = b.shl32(sub_id, b.constU32(1));
    const n1 = b.uadd(n0, b.constU32(1));
    const c = b.and32(lane, b.constU32(7));
    const live0 = b.uLt(n0, n_dim);
    const live1 = b.uLt(n1, n_dim);
    const n0_safe = b.select(tu32, live0, n0, b.constU32(0));
    const n1_safe = b.select(tu32, live1, n1, n0_safe);

    const expert = b.loadU32(b.addrU32(tids_base, k_idx));
    const rowb = b.shr32(k_dim, b.constU32(1));
    const groups = b.shr32(k_dim, b.constU32(5));

    const exp_base = b.umul(expert, n_dim);
    const wp0_row = b.addrOff(w1p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0_safe)), b.u32ToU64(rowb)));
    const ws0_row = b.addrOff(w1s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0_safe)), b.u32ToU64(groups)));
    const wp1_row = b.addrOff(w1p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(rowb)));
    const ws1_row = b.addrOff(w1s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(groups)));

    const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
    const g_v = b.declVarInit(tu32, c);
    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(g, groups));

    const g16 = b.shlU64(b.u32ToU64(g), 4);
    const x_a = b.addrU16(x_base, b.shl32(g, b.constU32(5)));
    const res = emitMxfp4Block32Dot2(
        &b,
        b.addrOff(wp0_row, g16),
        b.addrU8(ws0_row, g),
        b.addrOff(wp1_row, g16),
        b.addrU8(ws1_row, g),
        x_a,
        b.loadVar(acc0_v, tf32),
        b.loadVar(acc1_v, tf32),
    );
    b.storeVar(acc0_v, res[0]);
    b.storeVar(acc1_v, res[1]);

    b.loopContinue(lp);
    b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(8)));
    b.loopEnd(lp);

    const v0 = nc.reduceTree8Sum(&b, b.loadVar(acc0_v, tf32));
    const v1 = nc.reduceTree8Sum(&b, b.loadVar(acc1_v, tf32));
    const is_c0 = b.iEqual(c, b.constU32(0));
    const if_out0 = b.ifBegin(b.logicalAnd(is_c0, live0));
    b.storeF32AsBf16(b.addr2D(act_base, k_idx, n_dim, n0, 1), nc.emitClampedRelu2(&b, v0, clamp_scale));
    b.ifEnd(if_out0);
    const if_out1 = b.ifBegin(b.logicalAnd(is_c0, live1));
    b.storeF32AsBf16(b.addr2D(act_base, k_idx, n_dim, n1, 1), nc.emitClampedRelu2(&b, v1, clamp_scale));
    b.ifEnd(if_out1);

    return try b.finish();
}

/// Single-token MXFP4 w2: 128 threads (4 wave32s), 2 rows/wave = 8 rows/WG, ZERO LDS/barriers!
pub fn buildXpW2R1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const act_base = b.loadSlot(0);
    const w2p_base = b.loadSlot(1);
    const w2s_base = b.loadSlot(2);
    const tids_base = b.loadSlot(3);
    const xout_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const topk = b.loadSlotU32Lo(6);

    const k_idx = b.workgroupIdY();
    const tid = b.localIdX();
    const sg = b.shr32(tid, b.constU32(5));
    const lane = b.and32(tid, b.constU32(31));

    const n0 = b.shl32(b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), sg), b.constU32(1));
    const n1 = b.uadd(n0, b.constU32(1));
    const oob = b.ifBegin(b.logicalOr(b.uGe(k_idx, topk), b.uGe(n0, n_dim)));
    b.ret();
    b.ifEnd(oob);
    const live1 = b.uLt(n1, n_dim);
    const n1_safe = b.select(tu32, live1, n1, n0);

    const expert = b.loadU32(b.addrU32(tids_base, k_idx));
    const rowb = b.shr32(k_dim, b.constU32(1));
    const groups = b.shr32(k_dim, b.constU32(5));

    const xk_base = b.addr2D(act_base, k_idx, k_dim, b.constU32(0), 1);
    const exp_base = b.umul(expert, n_dim);
    const wp0_row = b.addrOff(w2p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0)), b.u32ToU64(rowb)));
    const ws0_row = b.addrOff(w2s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0)), b.u32ToU64(groups)));
    const wp1_row = b.addrOff(w2p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(rowb)));
    const ws1_row = b.addrOff(w2s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(groups)));

    const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
    const g_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(g, groups));

    const g16 = b.shlU64(b.u32ToU64(g), 4);
    const x_a = b.addrU16(xk_base, b.shl32(g, b.constU32(5)));
    const res = emitMxfp4Block32Dot2(
        &b,
        b.addrOff(wp0_row, g16),
        b.addrU8(ws0_row, g),
        b.addrOff(wp1_row, g16),
        b.addrU8(ws1_row, g),
        x_a,
        b.loadVar(acc0_v, tf32),
        b.loadVar(acc1_v, tf32),
    );
    b.storeVar(acc0_v, res[0]);
    b.storeVar(acc1_v, res[1]);

    b.loopContinue(lp);
    b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    const v0 = nc.reduceWave32Sum(&b, b.loadVar(acc0_v, tf32));
    const v1 = nc.reduceWave32Sum(&b, b.loadVar(acc1_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32AsBf16(b.addr2D(xout_base, k_idx, n_dim, n0, 1), v0);
    const if_o1 = b.ifBegin(live1);
    b.storeF32AsBf16(b.addr2D(xout_base, k_idx, n_dim, n1, 1), v1);
    b.ifEnd(if_o1);
    b.ifEnd(if_l0);

    return try b.finish();
}

/// Single-token weighted combine + BF16 round + RMSNorm (L=768, eps=1e-5).
pub fn buildXpCombineNormR1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);
    const w_sh = b.declareWorkgroupArray(tf32, 16);

    const xout = b.loadSlot(0);
    const tw = b.loadSlot(1);
    const nw = b.loadSlot(2);
    const ynorm = b.loadSlot(3);
    const n_dim = b.loadSlotU32Lo(4);
    const topk = b.loadSlotU32Hi(4);
    const eps = b.loadSlotF32Lo(5);

    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const if_w = b.ifBegin(b.uLt(t, topk));
    b.storeWorkgroup(w_sh, t, b.loadF32(b.addrF32(tw, t)));
    b.ifEnd(if_w);
    b.workgroupBarrier();

    // Support up to 16 iterations of 256 threads (L <= 4096, covers Nano 768 and Flash 1536).
    var vals: [16]u32 = undefined;
    inline for (0..16) |c| vals[c] = b.declVarInit(tf32, b.constF32(0.0));
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);

    inline for (0..16) |c| {
        const d = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d, n_dim));
        const s_v = b.declVarInit(tf32, b.constF32(0.0));
        b.storeVar(k_v, b.constU32(0));
        const lp_k = b.loopBegin();
        const k = b.loadVar(k_v, tu32);
        b.loopCond(lp_k, b.uLt(k, topk));
        const xv = b.loadBf16AsF32(b.addr2D(xout, k, n_dim, d, 1));
        b.storeVar(s_v, b.fma(b.loadWorkgroup(w_sh, k), xv, b.loadVar(s_v, tf32)));
        b.loopContinue(lp_k);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
        b.loopEnd(lp_k);
        const vr = nc.emitRoundBf16(&b, b.loadVar(s_v, tf32));
        b.storeVar(vals[c], vr);
        b.storeVar(ss_v, b.fma(vr, vr, b.loadVar(ss_v, tf32)));
        b.ifEnd(if_in);
    }

    const ws = nc.reduceWave32Sum(&b, b.loadVar(ss_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, ws);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot = b.loadWorkgroup(part, b.constU32(0));
    inline for (1..8) |i| tot = b.fadd(tot, b.loadWorkgroup(part, b.constU32(i)));
    const rstd = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, n_dim)), eps));

    inline for (0..16) |c| {
        const d = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d, n_dim));
        const wv = b.loadBf16AsF32(b.addrU16(nw, d));
        b.storeF32AsBf16(b.addrU16(ynorm, d), b.fmul(b.fmul(b.loadVar(vals[c], tf32), rstd), wv));
        b.ifEnd(if_in);
    }
    return try b.finish();
}

/// GPU 4-Bucket Route Planner (1 WG of 512 threads = 16 wave32s, 1 thread per expert 0..511):
/// Splits each active expert into TM<=64 tiles and classifies into 4 buckets:
///   Bucket 0 (rn <= 4):    slots[sidx*3] -> xp_w1/w2_batched
///   Bucket 1 (5..16):      tiles[0*S + k] -> xp_w1/w2_wmma16x64
///   Bucket 2 (17..32):     tiles[1*S + k] -> xp_w1/w2_wmma32x128
///   Bucket 3 (33..64):     tiles[2*S + k] -> xp_w1/w2_wmma64x128
/// Writes 8 VkDispatchIndirectCommand structs (128 B) into `ind_args`!
/// Slots: 0=ids(u32[P]), 1=slots(u32[1024*3]), 2=nslots(u32[4]), 3=pairs(u32[P]),
///        4=where(u32[P]), 5=tiles(v4u32[3*1024]), 6=ind_args(u32[32]),
///        7=(total_pairs, topk), 8=(experts, I_dim), 9=(L_dim, 0).
pub fn buildRoutePlan(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 512, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const count = b.declareWorkgroupArray(tu32, 512);
    const cursor = b.declareWorkgroupArray(tu32, 512);
    const start = b.declareWorkgroupArray(tu32, 512);
    const part_n = b.declareWorkgroupArray(tu32, 16);
    const bcnt = b.declareWorkgroupArray(tu32, 4);

    const ids_ptr = b.loadSlot(0);
    const slots_ptr = b.loadSlot(1);
    const nslots_ptr = b.loadSlot(2);
    const pairs_ptr = b.loadSlot(3);
    const where_ptr = b.loadSlot(4);
    const tiles_ptr = b.loadSlot(5);
    const ind_ptr = b.loadSlot(6);
    const total_pairs = b.loadSlotU32Lo(7);
    const topk = b.loadSlotU32Hi(7);
    const experts = b.loadSlotU32Lo(8);
    const i_dim = b.loadSlotU32Hi(8);
    const l_dim = b.loadSlotU32Lo(9);
    const max_batched = b.loadSlotU32Hi(9);

    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    b.storeWorkgroup(count, t, b.constU32(0));
    b.storeWorkgroup(cursor, t, b.constU32(0));
    const if_b0 = b.ifBegin(b.uLt(t, b.constU32(4)));
    b.storeWorkgroup(bcnt, t, b.constU32(0));
    b.ifEnd(if_b0);
    b.workgroupBarrier();

    // Count pairs per expert
    const p_v = b.declVarInit(tu32, t);
    const lp_cnt = b.loopBegin();
    const p = b.loadVar(p_v, tu32);
    b.loopCond(lp_cnt, b.uLt(p, total_pairs));
    const e = b.loadU32(b.addrU32(ids_ptr, p));
    const if_e = b.ifBegin(b.uLt(e, experts));
    _ = b.atomicAddWorkgroup(count, e, b.constU32(1));
    b.ifEnd(if_e);
    b.loopContinue(lp_cnt);
    b.storeVar(p_v, b.uadd(p, b.constU32(512)));
    b.loopEnd(lp_cnt);
    b.workgroupBarrier();

    const n = b.select(tu32, b.uLt(t, experts), b.loadWorkgroup(count, t), b.constU32(0));
    const before_n = b.subgroupExclusiveIAdd(tu32, n);
    const if_l31 = b.ifBegin(b.iEqual(lane, b.constU32(31)));
    b.storeWorkgroup(part_n, sg, b.uadd(before_n, n));
    b.ifEnd(if_l31);
    b.workgroupBarrier();

    var base_n = b.constU32(0);
    inline for (0..16) |gi| {
        base_n = b.uadd(base_n, b.select(tu32, b.uLt(b.constU32(gi), sg), b.loadWorkgroup(part_n, b.constU32(gi)), b.constU32(0)));
    }
    const s_off = b.uadd(base_n, before_n);
    const if_exp = b.ifBegin(b.uLt(t, experts));
    b.storeWorkgroup(start, t, s_off);
    const if_act = b.ifBegin(b.uGt(n, b.constU32(0)));
    const off_v = b.declVarInit(tu32, b.constU32(0));
    const lp_t = b.loopBegin();
    const roff = b.loadVar(off_v, tu32);
    b.loopCond(lp_t, b.uLt(roff, n));
    const rn = b.uMin(tu32, b.constU32(XP_TM), b.usub(n, roff));
    const first_p = b.uadd(s_off, roff);
    var if_tiny = b.ifBegin(b.uLe(n, max_batched));
    const sidx = b.atomicAddWorkgroup(bcnt, b.constU32(0), b.constU32(1));
    const if_s_ok = b.ifBegin(b.uLt(sidx, b.constU32(XP_BUCKET_STRIDE)));
    const s3 = b.umul(sidx, b.constU32(3));
    b.storeU32(b.addrU32(slots_ptr, s3), t);
    b.storeU32(b.addrU32(slots_ptr, b.uadd(s3, b.constU32(1))), first_p);
    b.storeU32(b.addrU32(slots_ptr, b.uadd(s3, b.constU32(2))), rn);
    b.ifEnd(if_s_ok);
    b.elseBegin(&if_tiny);
    const bi = b.select(tu32, b.uLe(rn, b.constU32(16)), b.constU32(1), b.select(tu32, b.uLe(rn, b.constU32(32)), b.constU32(2), b.constU32(3)));
    const tidx = b.atomicAddWorkgroup(bcnt, bi, b.constU32(1));
    const if_t_ok = b.ifBegin(b.uLt(tidx, b.constU32(XP_BUCKET_STRIDE)));
    const tb_off = b.uadd(b.umul(b.usub(bi, b.constU32(1)), b.constU32(XP_BUCKET_STRIDE)), tidx);
    const tv4 = b.compositeConstruct(b.typeV4U32(), &.{ t, first_p, rn, b.constU32(0) });
    b.storeV4U32(b.addrV4(tiles_ptr, tb_off), tv4);
    b.ifEnd(if_t_ok);
    b.ifEnd(if_tiny);
    b.loopContinue(lp_t);
    b.storeVar(off_v, b.uadd(roff, b.constU32(XP_TM)));
    b.loopEnd(lp_t);
    b.ifEnd(if_act);
    b.ifEnd(if_exp);
    b.workgroupBarrier();

    // Thread 0 writes bucket counts & 8 VkDispatchIndirectCommand structs (128 bytes total)
    const if_t0 = b.ifBegin(b.iEqual(t, b.constU32(0)));
    const n0 = b.uMin(tu32, b.loadWorkgroup(bcnt, b.constU32(0)), b.constU32(XP_BUCKET_STRIDE));
    const n1 = b.uMin(tu32, b.loadWorkgroup(bcnt, b.constU32(1)), b.constU32(XP_BUCKET_STRIDE));
    const n2 = b.uMin(tu32, b.loadWorkgroup(bcnt, b.constU32(2)), b.constU32(XP_BUCKET_STRIDE));
    const n3 = b.uMin(tu32, b.loadWorkgroup(bcnt, b.constU32(3)), b.constU32(XP_BUCKET_STRIDE));
    b.storeU32(b.addrU32(nslots_ptr, b.constU32(0)), n0);
    b.storeU32(b.addrU32(nslots_ptr, b.constU32(1)), n1);
    b.storeU32(b.addrU32(nslots_ptr, b.constU32(2)), n2);
    b.storeU32(b.addrU32(nslots_ptr, b.constU32(3)), n3);

    const w1_x32 = b.shr32(b.uadd(i_dim, b.constU32(31)), b.constU32(5));
    const w2_x8 = b.shr32(b.uadd(l_dim, b.constU32(7)), b.constU32(3));
    const w1_x64 = b.shr32(b.uadd(i_dim, b.constU32(63)), b.constU32(6));
    const w2_x64 = b.shr32(b.uadd(l_dim, b.constU32(63)), b.constU32(6));
    const w1_x128 = b.shr32(b.uadd(i_dim, b.constU32(127)), b.constU32(7));
    const w2_x128 = b.shr32(b.uadd(l_dim, b.constU32(127)), b.constU32(7));

    const cmds = [8][2]u32{
        .{ w1_x32, n0 },  .{ w2_x8, n0 },
        .{ w1_x64, n1 },  .{ w2_x64, n1 },
        .{ w1_x128, n2 }, .{ w2_x128, n2 },
        .{ w1_x128, n3 }, .{ w2_x128, n3 },
    };
    inline for (0..8) |ci| {
        b.storeU32(b.addrU32(ind_ptr, b.constU32(ci * 4 + 0)), cmds[ci][0]);
        b.storeU32(b.addrU32(ind_ptr, b.constU32(ci * 4 + 1)), cmds[ci][1]);
        b.storeU32(b.addrU32(ind_ptr, b.constU32(ci * 4 + 2)), b.constU32(1));
        b.storeU32(b.addrU32(ind_ptr, b.constU32(ci * 4 + 3)), b.constU32(0));
    }
    b.ifEnd(if_t0);

    // Scatter pairs[pos] = row and where[p] = pos
    b.storeVar(p_v, t);
    const lp_sc = b.loopBegin();
    const ps = b.loadVar(p_v, tu32);
    b.loopCond(lp_sc, b.uLt(ps, total_pairs));
    const es = b.loadU32(b.addrU32(ids_ptr, ps));
    var if_ok = b.ifBegin(b.uLt(es, experts));
    const off = b.atomicAddWorkgroup(cursor, es, b.constU32(1));
    const pos = b.uadd(b.loadWorkgroup(start, es), off);
    b.storeU32(b.addrU32(pairs_ptr, pos), b.udiv32(ps, topk));
    b.storeU32(b.addrU32(where_ptr, ps), pos);
    b.elseBegin(&if_ok);
    b.storeU32(b.addrU32(where_ptr, ps), b.constU32(NOWHERE));
    b.ifEnd(if_ok);
    b.loopContinue(lp_sc);
    b.storeVar(p_v, b.uadd(ps, b.constU32(512)));
    b.loopEnd(lp_sc);

    return try b.finish();
}
