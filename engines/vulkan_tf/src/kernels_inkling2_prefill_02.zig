//! Part 2 of 34 of kernels_inkling2_prefill.zig: emitWmmaKTile32QuadGuLoop to emitIndirectCmdStores.
const spv = @import("spv.zig");
const Builder = spv.Builder;
const INDIRECT_CMD_DN_BYTE_OFF = @import("kernels_inkling2_prefill_01.zig").INDIRECT_CMD_DN_BYTE_OFF;
const INDIRECT_CMD_GU_BYTE_OFF = @import("kernels_inkling2_prefill_01.zig").INDIRECT_CMD_GU_BYTE_OFF;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const loopCondDontUnroll = @import("kernels_inkling2_prefill_01.zig").loopCondDontUnroll;

// Fused 2x2 Gate+Up WMMA K_TILE=32 loop (DontUnroll on ks=0..16, ma0/ma1 reused across gate+up, peak 3 A/B mats live).
pub fn emitWmmaKTile32QuadGuLoop(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row: u32,
    a1_row: u32,
    bg0_row: u32,
    bg1_row: u32,
    bu0_row: u32,
    bu1_row: u32,
    comptime sa_stride: u32,
    comptime sb_stride: u32,
    g_acc: [4]u32,
    u_acc: [4]u32,
    ks_v: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(ks_v, b.constU32(0));
    const lp_k = b.loopBegin();
    const ks = b.loadVar(ks_v, tu32);
    loopCondDontUnroll(b, lp_k, b.uLt(ks, b.constU32(WMMA_K_TILE)));

    const ma0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a0_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
    const ma1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a1_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);

    const mbg0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bg0_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(g_acc[0], b.coopMatMulAdd(mat_c_ty, ma0, mbg0, b.loadVar(g_acc[0], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(g_acc[2], b.coopMatMulAdd(mat_c_ty, ma1, mbg0, b.loadVar(g_acc[2], mat_c_ty), spv.CoopMatOperands.none));

    const mbg1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bg1_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(g_acc[1], b.coopMatMulAdd(mat_c_ty, ma0, mbg1, b.loadVar(g_acc[1], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(g_acc[3], b.coopMatMulAdd(mat_c_ty, ma1, mbg1, b.loadVar(g_acc[3], mat_c_ty), spv.CoopMatOperands.none));

    const mbu0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bu0_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(u_acc[0], b.coopMatMulAdd(mat_c_ty, ma0, mbu0, b.loadVar(u_acc[0], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(u_acc[2], b.coopMatMulAdd(mat_c_ty, ma1, mbu0, b.loadVar(u_acc[2], mat_c_ty), spv.CoopMatOperands.none));

    const mbu1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(bu1_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(u_acc[1], b.coopMatMulAdd(mat_c_ty, ma0, mbu1, b.loadVar(u_acc[1], mat_c_ty), spv.CoopMatOperands.none));
    b.storeVar(u_acc[3], b.coopMatMulAdd(mat_c_ty, ma1, mbu1, b.loadVar(u_acc[3], mat_c_ty), spv.CoopMatOperands.none));

    b.loopContinue(lp_k);
    b.storeVar(ks_v, b.uadd(b.loadVar(ks_v, tu32), b.constU32(16)));
    b.loopEnd(lp_k);
}

// 1x2 register-tiled WMMA K_TILE=32 loop for 32x64 (DontUnroll on ks=0..16, 2 accs sharing ma).
pub fn emitWmmaKTile32PairNLoop(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    mat_a_ty: u32,
    mat_b_ty: u32,
    mat_c_ty: u32,
    a0_row: u32,
    b0_row: u32,
    b1_row: u32,
    comptime sa_stride: u32,
    comptime sb_stride: u32,
    acc_vars: [2]u32,
    ks_v: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(ks_v, b.constU32(0));
    const lp_k = b.loopBegin();
    const ks = b.loadVar(ks_v, tu32);
    loopCondDontUnroll(b, lp_k, b.uLt(ks, b.constU32(WMMA_K_TILE)));

    const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.uadd(a0_row, ks)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
    const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b0_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[0], b.coopMatMulAdd(mat_c_ty, ma, mb0, b.loadVar(acc_vars[0], mat_c_ty), spv.CoopMatOperands.none));

    const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b.uadd(b1_row, ks)), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
    b.storeVar(acc_vars[1], b.coopMatMulAdd(mat_c_ty, ma, mb1, b.loadVar(acc_vars[1], mat_c_ty), spv.CoopMatOperands.none));

    b.loopContinue(lp_k);
    b.storeVar(ks_v, b.uadd(b.loadVar(ks_v, tu32), b.constU32(16)));
    b.loopEnd(lp_k);
}

pub fn emitEpilogueTileStore(
    b: *Builder,
    shared_c: u32,
    c_lds_base: u32,
    out_base: u32,
    m_base: u32,
    base_lm: u32,
    m_limit: u32,
    base_n: u32,
    n_dim: u32,
    lx: u32,
    tail_i: u32,
    comptime limit_is_local: bool,
) void {
    const tu32 = b.typeU32();
    const base_gm = b.uadd(m_base, base_lm);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const row_in_16 = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    if (limit_is_local) {
        const lm = b.uadd(base_lm, row_in_16);
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_limit), b.uLt(gn, n_dim)));
        const gm = b.uadd(m_base, lm);
        b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
        b.ifEnd(in_c);
    } else {
        const gm = b.uadd(base_gm, row_in_16);
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_limit), b.uLt(gn, n_dim)));
        b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
        b.ifEnd(in_c);
    }
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
}

pub fn emitEpilogueTileStoreF16(
    b: *Builder,
    shared_c: u32,
    c_lds_base: u32,
    out_base: u32,
    m_base: u32,
    base_lm: u32,
    m_limit: u32,
    base_n: u32,
    n_dim: u32,
    lx: u32,
    tail_i: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_limit), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_base, lm);
    const val_f16 = b.fConvert(tf16, b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.storeF16(b.addr2D(out_base, gm, n_dim, gn, 1), val_f16);
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
}

pub fn emitEpilogueTileStoreAtomic(
    b: *Builder,
    shared_c: u32,
    c_lds_base: u32,
    shared_tok: u32,
    shared_wt: u32,
    out_base: u32,
    base_lm: u32,
    m_count: u32,
    base_n: u32,
    n_dim: u32,
    lx: u32,
    tail_i: u32,
) void {
    const tu32 = b.typeU32();
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.uadd(base_lm, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const val = b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem));
    const tok = b.loadWorkgroup(shared_tok, lm);
    const wt = b.loadWorkgroup(shared_wt, lm);
    b.atomicFAddF32(b.addr2D(out_base, tok, n_dim, gn, 2), b.fmul(val, wt));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);
}

pub fn emitEpilogue8WaveF16(
    b: *Builder,
    shared_c: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_start: u32,
    m_count: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    acc_vars: [4]u32,
    tail_i: u32,
) void {
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };
    const c_wave = b.and32(ly, b.constU32(3));
    const c_lds_base = b.shl32(c_wave, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const is_lo = b.uLt(ly, b.constU32(4));
    const is_hi = b.uGe(ly, b.constU32(4));
    inline for (0..4) |ti| {
        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

        const if_lo = b.ifBegin(is_lo);
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        emitEpilogueTileStoreF16(b, shared_c, c_lds_base, out_base, m_start, base_lm, m_count, base_n, n_dim, lx, tail_i);
        b.ifEnd(if_lo);
        b.workgroupBarrier();

        const if_hi = b.ifBegin(is_hi);
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        emitEpilogueTileStoreF16(b, shared_c, c_lds_base, out_base, m_start, base_lm, m_count, base_n, n_dim, lx, tail_i);
        b.ifEnd(if_hi);
        if (ti + 1 < 4) b.workgroupBarrier();
    }
}

// Unified 4-wave or 8-wave epilogue sharing shared_c[4 * 256] with workgroup-uniform barriers.
pub fn emitEpilogueTiled(
    b: *Builder,
    shared_c: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_base: u32,
    m_limit: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    comptime n_waves: u32,
    comptime n_accs: u32,
    acc_vars: [n_accs]u32,
    tail_i: u32,
    comptime limit_is_local: bool,
) void {
    const tile_dm = if (n_accs == 4) [4]u32{ 0, 0, 16, 16 } else [2]u32{ 0, 0 };
    const tile_dn = if (n_accs == 4) [4]u32{ 0, 16, 0, 16 } else [2]u32{ 0, 16 };

    if (n_waves == 4) {
        const c_lds_base = b.shl32(ly, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        inline for (0..n_accs) |ti| {
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.workgroupBarrier();
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            if (ti + 1 < n_accs) b.workgroupBarrier();
        }
    } else {
        const c_wave = b.and32(ly, b.constU32(3));
        const c_lds_base = b.shl32(c_wave, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        const is_lo = b.uLt(ly, b.constU32(4));
        const is_hi = b.uGe(ly, b.constU32(4));

        inline for (0..n_accs) |ti| {
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

            const if_lo_st = b.ifBegin(is_lo);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_lo_st);
            b.workgroupBarrier();

            const if_lo_wr = b.ifBegin(is_lo);
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_lo_wr);
            b.workgroupBarrier();

            const if_hi_st = b.ifBegin(is_hi);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.ifEnd(if_hi_st);
            b.workgroupBarrier();

            const if_hi_wr = b.ifBegin(is_hi);
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_hi_wr);
            if (ti + 1 < n_accs) b.workgroupBarrier();
        }
    }
}

// 4-wave or 8-wave FP32 epilogue sharing shared_c[4 * 256] using subgroupBarrier for wave-private coopMatStore-to-read syncs.
pub fn emitEpilogueTiledSubgroup(
    b: *Builder,
    shared_c: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_base: u32,
    m_limit: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    comptime n_waves: u32,
    acc_vars: [4]u32,
    tail_i: u32,
    comptime limit_is_local: bool,
) void {
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    if (n_waves == 4) {
        const c_lds_base = b.shl32(ly, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        inline for (0..4) |ti| {
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            if (ti + 1 < 4) b.subgroupBarrier();
        }
    } else {
        const c_wave = b.and32(ly, b.constU32(3));
        const c_lds_base = b.shl32(c_wave, b.constU32(8));
        const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
        const is_lo = b.uLt(ly, b.constU32(4));
        const is_hi = b.uGe(ly, b.constU32(4));

        inline for (0..4) |ti| {
            const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
            const base_n = if (tile_dn[ti] == 0) b.uadd(wg_n0, wn_off) else b.uadd(b.uadd(wg_n0, wn_off), b.constU32(tile_dn[ti]));

            const if_lo = b.ifBegin(is_lo);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_lo);
            b.workgroupBarrier();

            const if_hi = b.ifBegin(is_hi);
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            emitEpilogueTileStore(b, shared_c, c_lds_base, out_base, m_base, base_lm, m_limit, base_n, n_dim, lx, tail_i, limit_is_local);
            b.ifEnd(if_hi);
            if (ti + 1 < 4) b.workgroupBarrier();
        }
    }
}

// 8-wave FP32 epilogue aliasing dead v4u32 LDS[ly * 64 .. +63] (stride=4): 0 WG barriers inside epilogue, 128-bit storeV4F32 with scalar fallback.
pub fn emitEpilogue8WaveAliasedV4F32(
    b: *Builder,
    shared_v4: u32,
    mat_c_ty: u32,
    out_base: u32,
    wg_m0: u32,
    m_dim: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    acc_vars: [4]u32,
) void {
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    b.workgroupBarrier();
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_v4, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gm0 = b.uadd(wg_m0, wm_off);
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);

    inline for (0..4) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_gm = if (tile_dm[ti] == 0) wave_gm0 else b.uadd(wave_gm0, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v4 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const gm = b.uadd(base_gm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_v4, if (half_r == 0) lds_idx0 else lds_idx1));
            const dst_addr = b.addr2D(out_base, gm, n_dim, gn, 2);
            var if_v4 = b.ifBegin(can_v4);
            b.storeV4F32(dst_addr, v4f);
            b.elseBegin(&if_v4);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 4)));
                b.storeF32(off_c, b.compositeExtract(tf32, v4f, @intCast(ci)));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v4);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 4) b.subgroupBarrier();
    }
}

// 8-wave FP16 epilogue aliasing dead v4u32 LDS[ly * 64 .. +63] (stride=4): 0 WG barriers inside epilogue, 64-bit storeV2U32 with scalar fallback.
pub fn emitEpilogue8WaveAliasedV4F16(
    b: *Builder,
    shared_v4: u32,
    mat_c_ty: u32,
    out_base: u32,
    m_start: u32,
    m_count: u32,
    wg_n0: u32,
    n_dim: u32,
    lx: u32,
    ly: u32,
    wm_off: u32,
    wn_off: u32,
    acc_vars: [4]u32,
) void {
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tile_dm = [4]u32{ 0, 0, 16, 16 };
    const tile_dn = [4]u32{ 0, 16, 0, 16 };

    b.workgroupBarrier();
    const c_lds_base = b.shl32(ly, b.constU32(6));
    const c_lds_ptr = b.workgroupElemPtr(shared_v4, c_lds_base);
    const lds_idx0 = b.uadd(c_lds_base, lx);
    const lds_idx1 = b.uadd(lds_idx0, b.constU32(32));
    const row_a = b.shr32(lx, b.constU32(2));
    const row_b = b.uadd(row_a, b.constU32(8));
    const col_c = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const n_aligned4 = b.iEqual(b.and32(n_dim, b.constU32(3)), b.constU32(0));
    const wave_gn0 = b.uadd(b.uadd(wg_n0, wn_off), col_c);

    inline for (0..4) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_vars[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();

        const base_lm = if (tile_dm[ti] == 0) wm_off else b.uadd(wm_off, b.constU32(tile_dm[ti]));
        const gn = if (tile_dn[ti] == 0) wave_gn0 else b.uadd(wave_gn0, b.constU32(tile_dn[ti]));
        const gn_ok = b.uLt(gn, n_dim);
        const can_v2 = b.logicalAnd(n_aligned4, b.uLe(b.uadd(gn, b.constU32(4)), n_dim));

        inline for (0..2) |half_r| {
            const lm = b.uadd(base_lm, if (half_r == 0) row_a else row_b);
            const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), gn_ok));
            const v4f = b.bitcast(tv4f32, b.loadWorkgroup(shared_v4, if (half_r == 0) lds_idx0 else lds_idx1));
            const gm = b.uadd(m_start, lm);
            const dst_addr = b.addr2D(out_base, gm, n_dim, gn, 1);
            var if_v2 = b.ifBegin(can_v2);
            const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{
                b.compositeExtract(tf32, v4f, 0),
                b.compositeExtract(tf32, v4f, 1),
            }));
            const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{
                b.compositeExtract(tf32, v4f, 2),
                b.compositeExtract(tf32, v4f, 3),
            }));
            b.storeV2U32(dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }));
            b.elseBegin(&if_v2);
            inline for (0..4) |ci| {
                const gnc = if (ci == 0) gn else b.uadd(gn, b.constU32(@intCast(ci)));
                const in_el = b.ifBegin(b.uLt(gnc, n_dim));
                const off_c = if (ci == 0) dst_addr else b.addU64(dst_addr, b.constU64(@intCast(ci * 2)));
                b.storeF16(off_c, b.fConvert(tf16, b.compositeExtract(tf32, v4f, @intCast(ci))));
                b.ifEnd(in_el);
            }
            b.ifEnd(if_v2);
            b.ifEnd(in_c);
        }
        if (ti + 1 < 4) b.subgroupBarrier();
    }
}

pub fn emitIndirectCmdStores(b: *Builder, total_tiles_base: u32, total_tiles_val: u32, gx_gu: u32, gx_dn: u32) void {
    const if_igu = b.ifBegin(b.iNotEqual(gx_gu, b.constU32(0)));
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_GU_BYTE_OFF / 4)), gx_gu);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_GU_BYTE_OFF / 4 + 1)), total_tiles_val);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_GU_BYTE_OFF / 4 + 2)), b.constU32(1));
    b.ifEnd(if_igu);
    const if_idn = b.ifBegin(b.iNotEqual(gx_dn, b.constU32(0)));
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_DN_BYTE_OFF / 4)), gx_dn);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_DN_BYTE_OFF / 4 + 1)), total_tiles_val);
    b.storeU32(b.addrU32(total_tiles_base, b.constU32(INDIRECT_CMD_DN_BYTE_OFF / 4 + 2)), b.constU32(1));
    b.ifEnd(if_idn);
}
