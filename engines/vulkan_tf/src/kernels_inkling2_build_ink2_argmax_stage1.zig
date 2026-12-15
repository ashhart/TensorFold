//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ARGMAX_STAGE0_GROUPS = module_owner.ARGMAX_STAGE0_GROUPS;
const Builder = module_owner.Builder;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const reduceWave32 = module_owner.reduceWave32;
const argmaxWave32 = @import("kernels_inkling2_argmax_wave32.zig").argmaxWave32;
pub fn buildInk2ArgmaxStage1(a: std.mem.Allocator) ![]u32 {
    return argmaxStage1(a, false);
}

pub fn buildInk2ArgmaxStage1Wave32(a: std.mem.Allocator) ![]u32 {
    return argmaxStage1(a, true);
}

fn argmaxStage1(a: std.mem.Allocator, comptime wave32: bool) ![]u32 {
    var b = Builder.init(a, ARGMAX_STAGE0_GROUPS, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const lds_rows = if (wave32) ARGMAX_STAGE0_GROUPS / 32 else ARGMAX_STAGE0_GROUPS;
    const shared_val = b.declareWorkgroupArray(tf32, lds_rows);
    const shared_idx = b.declareWorkgroupArray(tu32, lds_rows);
    const stage_vals_base = b.loadSlot(0);
    const stage_idxs_base = b.loadSlot(1);
    const out_tok_base = b.loadSlot(2);
    const n_groups = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const neg_max = b.constF32(-3.4028234e38);
    const exp_mask = b.constU32(0x7F800000);
    const sentinel = b.constU32(0xFFFFFFFF);
    const row_off = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(n_groups)), 2);
    const vals_row = b.addrOff(stage_vals_base, row_off);
    const idxs_row = b.addrOff(stage_idxs_base, row_off);
    const init_v = b.declVarInit(tf32, neg_max);
    const init_i = b.declVarInit(tu32, sentinel);
    const if_in = b.ifBegin(b.uLt(lid, n_groups));
    const lv = b.loadF32(b.addrF32(vals_row, lid));
    const li = b.loadU32(b.addrU32(idxs_row, lid));
    const valid_in = b.logicalAnd(b.iNotEqual(li, sentinel), b.iNotEqual(b.and32(b.bitcast(tu32, lv), exp_mask), exp_mask));
    b.storeVar(init_v, b.select(tf32, valid_in, lv, neg_max));
    b.storeVar(init_i, b.select(tu32, valid_in, li, sentinel));
    b.ifEnd(if_in);
    if (wave32) {
        const best = argmaxWave32(&b, b.loadVar(init_v, tf32), b.loadVar(init_i, tu32), lds_rows, shared_val, shared_idx);
        const if_lid0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
        b.storeU32(b.addrU32(out_tok_base, row), b.select(tu32, b.iEqual(best.i, sentinel), b.constU32(0), best.i));
        b.ifEnd(if_lid0);
        return try b.finish();
    }
    b.storeWorkgroup(shared_val, lid, b.loadVar(init_v, tf32));
    b.storeWorkgroup(shared_idx, lid, b.loadVar(init_i, tu32));
    b.workgroupBarrier();
    inline for (.{ 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(shared_val, lid);
        const ai = b.loadWorkgroup(shared_idx, lid);
        const bv = b.loadWorkgroup(shared_val, other);
        const bi = b.loadWorkgroup(shared_idx, other);
        const b_valid = b.iNotEqual(bi, sentinel);
        const a_empty = b.iEqual(ai, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(shared_val, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(shared_idx, lid, b.select(tu32, b_wins, bi, ai));
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const winner = b.loadWorkgroup(shared_idx, b.constU32(0));
    const final_id = b.select(tu32, b.iEqual(winner, sentinel), b.constU32(0), winner);
    b.storeU32(b.addrU32(out_tok_base, row), final_id);
    b.ifEnd(if_t0);
    return try b.finish();
}

pub fn buildInk2RmsNormF16InOut(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const shared_sq = b.declareWorkgroupArray(tf32, 8);
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const h_dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);
    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(row, rows), b.iEqual(h_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);
    const x_row = b.addr2D(x_base, row, h_dim, b.constU32(0), 1);
    const out_row = b.addr2D(out_base, row, h_dim, b.constU32(0), 1);
    const is_vec8 = b.iEqual(b.and32(h_dim, b.constU32(7)), b.constU32(0));
    const lid8 = b.shl32(lid, b.constU32(3));
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);
    var if_p1 = b.ifBegin(is_vec8);
    const sq_v2_var = b.declVarInit(tv2f32, b.constNull(tv2f32));
    b.storeVar(d_v, lid8);
    const lp1_v8 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1_v8, b.uLt(d1, h_dim));
    const raw1 = b.loadV4U32(b.addrF16(x_row, d1));
    var sq_v2 = b.loadVar(sq_v2_var, tv2f32);
    inline for (0..4) |wi| {
        const p = b.unpackF16Pair(b.compositeExtract(tu32, raw1, @intCast(wi)));
        sq_v2 = b.fmaT(tv2f32, p, p, sq_v2);
    }
    b.storeVar(sq_v2_var, sq_v2);
    b.loopContinue(lp1_v8);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE * 8)));
    b.loopEnd(lp1_v8);
    const sv2 = b.loadVar(sq_v2_var, tv2f32);
    b.storeVar(sq_v, b.fadd(b.compositeExtract(tf32, sv2, 0), b.compositeExtract(tf32, sv2, 1)));
    b.elseBegin(&if_p1);
    b.storeVar(d_v, lid);
    const lp1_s = b.loopBegin();
    const d1_s = b.loadVar(d_v, tu32);
    b.loopCond(lp1_s, b.uLt(d1_s, h_dim));
    const xv1 = b.loadF16AsF32(b.addrF16(x_row, d1_s));
    b.storeVar(sq_v, b.fma(xv1, xv1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1_s);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp1_s);
    b.ifEnd(if_p1);
    const wave_sq = reduceWave32(&b, b.loadVar(sq_v, tf32));
    const lane = b.and32(lid, b.constU32(31));
    const wave = b.shr32(lid, b.constU32(5));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_sq, wave, wave_sq);
    b.ifEnd(if_l0);
    b.workgroupBarrier();
    var total_sq = b.loadWorkgroup(shared_sq, b.constU32(0));
    inline for (1..8) |wi| {
        total_sq = b.fadd(total_sq, b.loadWorkgroup(shared_sq, b.constU32(@intCast(wi))));
    }
    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, h_dim)), eps));
    var if_p2 = b.ifBegin(is_vec8);
    b.storeVar(d_v, lid8);
    const lp2_v8 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2_v8, b.uLt(d2, h_dim));
    const raw2 = b.loadV4U32(b.addrF16(x_row, d2));
    const w_addr0 = b.addrF32(w_base, d2);
    const w_lo = b.loadV4F32(w_addr0);
    const w_hi = b.loadV4F32(b.addrOff(w_addr0, b.constU64(16)));
    var out_words: [4]u32 = undefined;
    inline for (0..4) |wi| {
        const xp = b.unpackF16Pair(b.compositeExtract(tu32, raw2, @intCast(wi)));
        const w_src = if (wi < 2) w_lo else w_hi;
        const w_off: u32 = @intCast((wi & 1) * 2);
        const wp = b.compositeConstruct(tv2f32, &.{
            b.compositeExtract(tf32, w_src, w_off),
            b.compositeExtract(tf32, w_src, w_off + 1),
        });
        const yp = b.fmulT(tv2f32, b.vecTimesScalar(tv2f32, xp, inv_rms), wp);
        out_words[wi] = b.packF16Pair(yp);
    }
    b.storeV4U32(b.addrF16(out_row, d2), b.compositeConstruct(tv4u32, &out_words));
    b.loopContinue(lp2_v8);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE * 8)));
    b.loopEnd(lp2_v8);
    b.elseBegin(&if_p2);
    b.storeVar(d_v, lid);
    const lp2_s = b.loopBegin();
    const d2_s = b.loadVar(d_v, tu32);
    b.loopCond(lp2_s, b.uLt(d2_s, h_dim));
    const xv2 = b.loadF16AsF32(b.addrF16(x_row, d2_s));
    const wv2 = b.loadF32(b.addrF32(w_base, d2_s));
    b.storeF32AsF16(b.addrF16(out_row, d2_s), b.fmul(b.fmul(xv2, inv_rms), wv2));
    b.loopContinue(lp2_s);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp2_s);
    b.ifEnd(if_p2);
    return try b.finish();
}

pub const ModuleStats = struct {
    lds_bytes: u64 = 0,
    local_x: u32 = 0,
    local_y: u32 = 0,
    local_z: u32 = 0,
    dont_unroll_loops: u32 = 0,
    total_loops: u32 = 0,
    coop_load_count: u32 = 0,
    coop_store_count: u32 = 0,
    coop_mul_count: u32 = 0,
    wg_barrier_count: u32 = 0,
    sg_barrier_count: u32 = 0,
    sg_any_count: u32 = 0,
    umod_count: u32 = 0,
    umod_in_loops: u32 = 0,
    wg_v4u32_arrays: u32 = 0,
    wg_v4u32_stores: u32 = 0,
    wg_v4u32_loads: u32 = 0,
    coop_load_v4u32_count: u32 = 0,
    coop_store_v4u32_count: u32 = 0,
    coop_load_u32_count: u32 = 0,
    coop_store_u32_count: u32 = 0,
    sg_shuffle_xor_count: u32 = 0,
    vec_extract_dyn_count: u32 = 0,
    vec_times_scalar_count: u32 = 0,
    psb_v4u32_loads: u32 = 0,
    psb_v4u32_stores: u32 = 0,
    psb_v4f32_loads: u32 = 0,
    psb_v4f32_stores: u32 = 0,
    psb_v2u32_stores: u32 = 0,
    dot_count: u32 = 0,
};
