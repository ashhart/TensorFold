//! NemoChonk software-pipelined multi-bucket RDNA 3.5 FP16 WMMA native MXFP4 kernels:
//!   - `buildXpGatherX`: coalesced v4u32 pre-gather X_sorted[pos, k] = X[pairs[pos], k]
//!   - `buildXpWmmaEx`:  parameterized (TM=16,TN=64), (TM=32,TN=128), (TM=64,TN=128) reading contiguous X_sorted!
//!   - `buildXpCombineNorm`: multi-row weighted gather-combine + BF16 round + RMSNorm
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const kmxfp4 = @import("nemochonk_kernels_mxfp4.zig");

const Builder = spv.Builder;
const NOWHERE = kmxfp4.NOWHERE;

fn bf16V4ToF16V4Clamp(b: *Builder, raw_v4: u32) u32 {
    const tu32 = b.typeU32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    var out: [4]u32 = undefined;
    inline for (0..4) |wi| {
        const w = b.compositeExtract(tu32, raw_v4, wi);
        const f0 = b.fClamp(b.bf16FromU32Lo(w), b.constF32(-65504.0), b.constF32(65504.0));
        const f1 = b.fClamp(b.bf16FromU32Hi(w), b.constF32(-65504.0), b.constF32(65504.0));
        out[wi] = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
    }
    return b.compositeConstruct(tv4u32, &out);
}

fn fp4WordToF16V4(b: *Builder, word_u32: u32, sc: u32) u32 {
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const fv = nc.emitFp4Decode8(b, word_u32);
    var out: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const p0 = b.fmul(fv[pi * 2], sc);
        const p1 = b.fmul(fv[pi * 2 + 1], sc);
        out[pi] = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ p0, p1 }));
    }
    return b.compositeConstruct(tv4u32, &out);
}

/// Coalesced 128-bit v4u32 pre-gather: X_sorted[pos, 0..K] = X[pairs[pos], 0..K] (4 rows/WG, 1 row/wave32!).
/// Slots: 0=x(bf16[rows, K]), 1=pairs(u32[P]), 2=x_sorted(bf16[P, K]), 3=(total_pairs, K).
/// Grid: (ceil(total_pairs / 4), 1, 1), Local: (32, 4, 1).
pub fn buildXpGatherX(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();

    const x_base = b.loadSlot(0);
    const pairs = b.loadSlot(1);
    const x_sorted = b.loadSlot(2);
    const total_pairs = b.loadSlotU32Lo(3);
    const k_dim = b.loadSlotU32Hi(3);

    const lane = b.localIdX();
    const wave = b.localIdY();
    const pos = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), wave);
    const oob = b.ifBegin(b.uGe(pos, total_pairs));
    b.ret();
    b.ifEnd(oob);

    const src_row = b.loadU32(b.addrU32(pairs, pos));
    const k8 = b.shr32(k_dim, b.constU32(3));
    const src_base = b.addr2D(x_base, src_row, k8, b.constU32(0), 4);
    const dst_base = b.addr2D(x_sorted, pos, k8, b.constU32(0), 4);

    const d_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const d = b.loadVar(d_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(d, k8));
    const boff = b.shlU64(b.u32ToU64(d), 4);
    b.storeV4U32(b.addrOff(dst_base, boff), b.loadV4U32(b.addrOff(src_base, boff)));
    b.loopContinue(lp);
    b.storeVar(d_v, b.uadd(d, b.constU32(32)));
    b.loopEnd(lp);

    return try b.finish();
}

/// Parameterized software-pipelined indirect RDNA 3.5 FP16 WMMA routed expert kernel (K_STEP=64):
///   - TM=16, TN=64  (4 waves,  1 tile/wave, 13.6 KiB LDS -> hot decode/prefill experts 5..16!)
///   - TM=32, TN=128 (8 waves,  2x2 tiles/wave, 31.2 KiB LDS -> medium prefill experts 17..32!)
///   - TM=64, TN=128 (8 waves,  2x4 tiles/wave, 35.8 KiB LDS -> large prefill experts 33..64!)
/// Reads contiguous `X_sorted` (for W1) or `xp_act` (for W2) directly!
/// Slots: 0=x_cont(bf16[P,K]), 1=wp(u8), 2=ws(u8), 3=tiles(v4u32), 4=out(bf16[P,N]), 5=(K, N), 6=(clamp_scale, tile_off).
/// Grid: indirect (ceil(N/TN), bucket_tiles, 1), Local: (32, NW, 1).
pub fn buildXpWmmaEx(a: std.mem.Allocator, comptime is_w1: bool, comptime TM: u32, comptime TN: u32) ![]u32 {
    comptime std.debug.assert((TM == 16 and TN == 64) or (TM == 32 and TN == 128) or (TM == 64 and TN == 128));
    const NW: u32 = if (TN == 128) 8 else 4;
    const MTILES: u32 = if (TM == 64) 2 else 1;
    const NTILES: u32 = if (TN == 128) (if (TM == 64) 4 else 2) else 1;
    const A_LOADS: u32 = (TM * 8) / (NW * 32); // 1 for 16x64 & 32x128, 2 for 64x128

    var b = Builder.init(a, 32, NW, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_v4: u32 = 9;
    const sb_v4: u32 = 9;
    const shared_a = b.declareWorkgroupArray(tv4u32, TM * sa_v4);
    const shared_b = b.declareWorkgroupArray(tv4u32, TN * sb_v4);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 256);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const x_base = b.loadSlot(0);
    const wp_base = b.loadSlot(1);
    const ws_base = b.loadSlot(2);
    const tiles_ptr = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const clamp_scale = b.loadSlotF32Lo(6);
    const tile_base = b.loadSlotU32Hi(6);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const n0 = b.umul(b.workgroupIdX(), b.constU32(TN));
    const tidx = b.uadd(tile_base, b.workgroupIdY());

    const tile = b.loadV4U32(b.addrV4(tiles_ptr, tidx));
    const expert = b.compositeExtract(tu32, tile, 0);
    const first = b.compositeExtract(tu32, tile, 1);
    const rn = b.compositeExtract(tu32, tile, 2);

    const groups = b.shr32(k_dim, b.constU32(5));
    const rowb = b.shr32(k_dim, b.constU32(1));

    // Wave M/N tile assignment:
    //   16x64  (NW=4): wm=0,           wn=ly*16           (1x1)
    //   32x128 (NW=8): wm=(ly>>2)*16,  wn=(ly&3)*32       (1x2)
    //   64x128 (NW=8): wm=(ly>>1)*16?  no: (ly>>1)*32?    4 M-strips of 32 = ly>>1 -> wm=(ly>>1)*16? Wait: 64 = 2 * 32!
    //   For 64x128 (NW=8): ly>>1 is 0..3 -> 4 strips of 16 -> MTILES=1? NO, 64/4 = 16 and 128/2 = 64 -> MTILES=1, NTILES=4?
    //   Better: wm=(ly>>1)*16 (0,16,32,48 -> 1 M-tile/wave!), wn=(ly&1)*64 (0 or 64 -> 4 N-tiles/wave!) -> ONLY 4 accum tiles/wave!!
    const wm_off = if (TM == 16)
        b.constU32(0)
    else if (TM == 32)
        b.shl32(b.shr32(ly, b.constU32(2)), b.constU32(4))
    else
        b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(4));
    const wn_off = if (TM == 16)
        b.shl32(ly, b.constU32(4))
    else if (TM == 32)
        b.shl32(b.and32(ly, b.constU32(3)), b.constU32(5))
    else
        b.shl32(b.and32(ly, b.constU32(1)), b.constU32(6));
    const EFF_MT: u32 = 1;
    const EFF_NT: u32 = if (TM == 16) 1 else if (TM == 32) 2 else 4;
    _ = MTILES;
    _ = NTILES;

    const a_row_lds = b.umul(wm_off, b.constU32(sa_v4));
    var b_rows: [EFF_NT]u32 = undefined;
    inline for (0..EFF_NT) |ni| b_rows[ni] = b.umul(b.uadd(wn_off, b.constU32(ni * 16)), b.constU32(sb_v4));

    // A loader: each thread loads A_LOADS v4u32s (1 for 16x64 & 32x128, 2 for 64x128)!
    const a_r0 = b.shr32(tid, b.constU32(3));
    const a_col_v4 = b.and32(tid, b.constU32(7));
    const a_col_e = b.shl32(a_col_v4, b.constU32(3));
    const a_step_r: u32 = (NW * 32) / 8; // 16 for NW=4, 32 for NW=8
    var a_live: [A_LOADS]u32 = undefined;
    var a_ptr0: [A_LOADS]u32 = undefined;
    var a_lds: [A_LOADS]u32 = undefined;
    var reg_a: [A_LOADS]u32 = undefined;
    inline for (0..A_LOADS) |p| {
        const lr = b.uadd(a_r0, b.constU32(p * a_step_r));
        a_live[p] = b.uLt(lr, rn);
        const row_idx = b.uadd(first, b.select(tu32, a_live[p], lr, b.constU32(0)));
        a_ptr0[p] = b.addr2D(x_base, row_idx, k_dim, a_col_e, 1);
        a_lds[p] = b.uadd(b.umul(lr, b.constU32(sa_v4)), a_col_v4);
        reg_a[p] = b.declVar(tv4u32);
    }

    // B loader: NW*32 threads = TN*2 -> EXACTLY 1 MXFP4 block (32 weights) per thread!!
    const b_r = b.shr32(tid, b.constU32(1)); // 0..TN-1
    const b_g = b.and32(tid, b.constU32(1)); // 0 or 1
    const gn_b = b.uadd(n0, b_r);
    const b_live = b.uLt(gn_b, n_dim);
    const gn_safe = b.select(tu32, b_live, gn_b, b.constU32(0));
    const exp_row = b.uadd(b.umul(expert, n_dim), gn_safe);
    const b_wp_row = b.addrOff(wp_base, b.mulU64(b.u32ToU64(exp_row), b.u32ToU64(rowb)));
    const b_ws_row = b.addrOff(ws_base, b.mulU64(b.u32ToU64(exp_row), b.u32ToU64(groups)));
    const b_lds = b.uadd(b.umul(b_r, b.constU32(sb_v4)), b.shl32(b_g, b.constU32(2)));

    const reg_sc = b.declVar(tf32);
    const reg_wv = b.declVar(tv4u32);
    const zero_v4 = b.constNull(tv4u32);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_v: [EFF_NT]u32 = undefined;
    inline for (0..EFF_NT) |ni| acc_v[ni] = b.declVarInit(mat_c_ty, zero_mat);

    const emitPf = struct {
        fn go(bb: *Builder, gv: u32, al: [A_LOADS]u32, ap: [A_LOADS]u32, ra: [A_LOADS]u32, bl: u32, bg: u32, ws: u32, wp: u32, rsc: u32, rwv: u32, zv4: u32) void {
            const kb = bb.shlU64(bb.u32ToU64(gv), 6); // gv * 32 * 2 bytes
            inline for (0..A_LOADS) |p| {
                var if_a = bb.ifBegin(al[p]);
                bb.storeVar(ra[p], bb.loadV4U32(bb.addrOff(ap[p], kb)));
                bb.elseBegin(&if_a);
                bb.storeVar(ra[p], zv4);
                bb.ifEnd(if_a);
            }
            const gg = bb.uadd(gv, bg);
            var if_b = bb.ifBegin(bl);
            bb.storeVar(rsc, nc.emitE8m0Fp4(bb, bb.uConvert(bb.typeU32(), bb.loadU8(bb.addrU8(ws, gg)))));
            bb.storeVar(rwv, bb.loadV4U32(bb.addrOff(wp, bb.shlU64(bb.u32ToU64(gg), 4))));
            bb.elseBegin(&if_b);
            bb.storeVar(rsc, bb.constF32(0.0));
            bb.storeVar(rwv, zv4);
            bb.ifEnd(if_b);
        }
    }.go;

    const emitCm = struct {
        fn go(bb: *Builder, sa: u32, sb: u32, alds: [A_LOADS]u32, ra: [A_LOADS]u32, blds: u32, bl: u32, rsc: u32, rwv: u32, zv4: u32) void {
            inline for (0..A_LOADS) |p| {
                bb.storeWorkgroup(sa, alds[p], bf16V4ToF16V4Clamp(bb, bb.loadVar(ra[p], bb.typeV4U32())));
            }
            var if_b = bb.ifBegin(bl);
            const sc = bb.loadVar(rsc, bb.typeF32());
            const wv = bb.loadVar(rwv, bb.typeV4U32());
            inline for (0..4) |wi| {
                const dst = if (wi == 0) blds else bb.uadd(blds, bb.constU32(wi));
                bb.storeWorkgroup(sb, dst, fp4WordToF16V4(bb, bb.compositeExtract(bb.typeU32(), wv, wi), sc));
            }
            bb.elseBegin(&if_b);
            inline for (0..4) |wi| {
                const dst = if (wi == 0) blds else bb.uadd(blds, bb.constU32(wi));
                bb.storeWorkgroup(sb, dst, zv4);
            }
            bb.ifEnd(if_b);
        }
    }.go;

    emitPf(&b, b.constU32(0), a_live, a_ptr0, reg_a, b_live, b_g, b_ws_row, b_wp_row, reg_sc, reg_wv, zero_v4);
    emitCm(&b, shared_a, shared_b, a_lds, reg_a, b_lds, b_live, reg_sc, reg_wv, zero_v4);
    b.workgroupBarrier();

    const g_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(g, groups));

    const g_next = b.uadd(g, b.constU32(2));
    const has_next = b.uLt(g_next, groups);
    const if_pf = b.ifBegin(has_next);
    emitPf(&b, g_next, a_live, a_ptr0, reg_a, b_live, b_g, b_ws_row, b_wp_row, reg_sc, reg_wv, zero_v4);
    b.ifEnd(if_pf);

    inline for (0..4) |kk| {
        const kv: u32 = kk * 2;
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, if (kv == 0) a_row_lds else b.uadd(a_row_lds, b.constU32(kv))), b.constU32(sa_v4), spv.CoopMatLayout.row_major);
        inline for (0..EFF_NT) |ni| {
            const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (kv == 0) b_rows[ni] else b.uadd(b_rows[ni], b.constU32(kv))), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
            b.storeVar(acc_v[ni], b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v[ni], mat_c_ty), spv.CoopMatOperands.none));
        }
    }

    const if_st = b.ifBegin(has_next);
    b.workgroupBarrier();
    emitCm(&b, shared_a, shared_b, a_lds, reg_a, b_lds, b_live, reg_sc, reg_wv, zero_v4);
    b.workgroupBarrier();
    b.ifEnd(if_st);

    b.loopContinue(lp);
    b.storeVar(g_v, g_next);
    b.loopEnd(lp);

    const c_lds_base = b.shl32(b.and32(ly, b.constU32(3)), b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const s_v = b.declVar(tu32);
    const n_halves: u32 = if (NW == 8) 2 else 1;
    inline for (0..n_halves) |half| {
        const my_half = if (NW == 8) (if (half == 0) b.uLt(ly, b.constU32(4)) else b.uGe(ly, b.constU32(4))) else b.constBool(true);
        const if_h = b.ifBegin(my_half);
        inline for (0..EFF_NT) |ni| {
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_v[ni], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const base_n = b.uadd(b.uadd(n0, wn_off), b.constU32(ni * 16));
            b.storeVar(s_v, b.constU32(0));
            const lp_ep = b.loopBegin();
            const s = b.loadVar(s_v, tu32);
            b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
            const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
            const lr = b.uadd(wm_off, b.shr32(elem, b.constU32(4)));
            const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lr, rn), b.uLt(gn, n_dim)));
            const cv = b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem));
            const ov = if (is_w1) nc.emitClampedRelu2(&b, cv, clamp_scale) else cv;
            b.storeF32AsBf16(b.addr2D(out_base, b.uadd(first, lr), n_dim, gn, 1), ov);
            b.ifEnd(in_c);
            b.loopContinue(lp_ep);
            b.storeVar(s_v, b.uadd(s, b.constU32(1)));
            b.loopEnd(lp_ep);
            if (ni + 1 < EFF_NT) b.subgroupBarrier();
        }
        b.ifEnd(if_h);
        if (NW == 8 and half == 0) b.workgroupBarrier();
    }
    _ = EFF_MT;
    return try b.finish();
}

/// Multi-row weighted gather-combine + BF16 round + RMSNorm (L=768, eps=1e-5).
pub fn buildXpCombineNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);
    const pos_sh = b.declareWorkgroupArray(tu32, 16);
    const w_sh = b.declareWorkgroupArray(tf32, 16);

    const xout = b.loadSlot(0);
    const where_ptr = b.loadSlot(1);
    const tw_ptr = b.loadSlot(2);
    const nw = b.loadSlot(3);
    const ynorm = b.loadSlot(4);
    const n_dim = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const rows = b.loadSlotU32Lo(6);
    const eps = b.loadSlotF32Hi(6);

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const if_k = b.ifBegin(b.uLt(t, topk));
    b.storeWorkgroup(pos_sh, t, b.loadU32(b.addr2D(where_ptr, r, topk, t, 2)));
    b.storeWorkgroup(w_sh, t, b.loadF32(b.addr2D(tw_ptr, r, topk, t, 2)));
    b.ifEnd(if_k);
    b.workgroupBarrier();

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
        const pk = b.loadWorkgroup(pos_sh, k);
        const if_p = b.ifBegin(b.iNotEqual(pk, b.constU32(NOWHERE)));
        const xv = b.loadBf16AsF32(b.addr2D(xout, pk, n_dim, d, 1));
        b.storeVar(s_v, b.fma(b.loadWorkgroup(w_sh, k), xv, b.loadVar(s_v, tf32)));
        b.ifEnd(if_p);
        b.loopContinue(lp_k);
        b.storeVar(k_v, b.uadd(k, b.constU32(1)));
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
        b.storeF32AsBf16(b.addr2D(ynorm, r, n_dim, d, 1), b.fmul(b.fmul(b.loadVar(vals[c], tf32), rstd), wv));
        b.ifEnd(if_in);
    }
    return try b.finish();
}
