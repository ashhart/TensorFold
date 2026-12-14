//! Part 3 of 34 of kernels_inkling2_prefill.zig: buildInk2MoeBucketBuildTiled to buildInk2MoeBucketParScatterMeta.
const spv = @import("spv.zig");
const Builder = spv.Builder;
const NUM_EXPERTS = @import("kernels_inkling2_prefill_01.zig").NUM_EXPERTS;
const emitIndirectCmdStores = @import("kernels_inkling2_prefill_02.zig").emitIndirectCmdStores;
const std = @import("kernels_inkling2_prefill_01.zig").std;

// 1. Vectorized zero-atomic GPU expert bucket + variable tile_m (8, 16, 32, 64, or 128) metadata builder with optional bucket_wt_f32 scatter and GPU indirect command output. Slots: 0=route_ids_u32, 1=bucket_tok_u32, 2=inv_pos_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=pack(rows, topk), 6=pack(tile_m, pack16(gx_gu, gx_dn)), 7=route_weights_f32 (0=disabled), 8=bucket_wt_f32 (0=disabled); callers MUST explicitly pass 0, 0 in slots 7, 8 when disabled. Grid=(1, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketBuildTiled(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const shared_cnt = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_tile_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);

    const route_ids_base = b.loadSlot(0);
    const bucket_tok_base = b.loadSlot(1);
    const inv_pos_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const tile_m_raw = b.loadSlotU32Lo(6);
    const indirect_packed = b.loadSlotU32Hi(6);
    const indirect_gx_gu = b.and32(indirect_packed, b.constU32(0xFFFF));
    const indirect_gx_dn = b.shr32(indirect_packed, b.constU32(16));
    const route_weights_base = b.loadSlot(7);
    const bucket_wt_base = b.loadSlot(8);
    const has_wt = b.logicalAnd(b.iNotEqual(route_weights_base, b.constU64(0)), b.iNotEqual(bucket_wt_base, b.constU64(0)));

    const tile_m = b.select(tu32, b.iEqual(tile_m_raw, b.constU32(0)), b.constU32(16), tile_m_raw);
    const tile_m_m1 = b.usub(tile_m, b.constU32(1));

    const e = b.localIdX();
    const total_pairs = b.umul(rows, topk);
    const pairs_vec4 = b.and32(total_pairs, b.constU32(0xFFFFFFFC));

    // Vectorized 128-bit loadV4U32 count pass (4 pairs/iter) plus scalar tail.
    const cnt_v = b.declVarInit(tu32, b.constU32(0));
    const i_v = b.declVarInit(tu32, b.constU32(0));
    const lp_cnt4 = b.loopBegin();
    const idx1_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_cnt4, b.uLt(idx1_v, pairs_vec4));
    const r_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx1_v));
    var hit_sum: u32 = 0;
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, r_v4, @intCast(ci));
        const inc = b.select(tu32, b.iEqual(rid, e), b.constU32(1), b.constU32(0));
        hit_sum = if (ci == 0) inc else b.uadd(hit_sum, inc);
    }
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), hit_sum));
    b.loopContinue(lp_cnt4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_cnt4);

    const lp_cnt1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_cnt1, b.uLt(idx1, total_pairs));
    const inc1 = b.select(tu32, b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e), b.constU32(1), b.constU32(0));
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), inc1));
    b.loopContinue(lp_cnt1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_cnt1);

    b.storeWorkgroup(shared_cnt, e, b.loadVar(cnt_v, tu32));
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const pos_acc_v = b.declVarInit(tu32, b.constU32(0));
    const tile_acc_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_pf = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_pf, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const cj = b.loadWorkgroup(shared_cnt, j);
    const pa = b.loadVar(pos_acc_v, tu32);
    const ta = b.loadVar(tile_acc_v, tu32);
    b.storeWorkgroup(shared_off, j, pa);
    b.storeWorkgroup(shared_tile_off, j, ta);
    b.storeVar(pos_acc_v, b.uadd(pa, cj));
    b.storeVar(tile_acc_v, b.uadd(ta, b.udiv32(b.uadd(cj, tile_m_m1), tile_m)));
    b.loopContinue(lp_pf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    const total_tiles_val = b.loadVar(tile_acc_v, tu32);
    b.storeU32(total_tiles_base, total_tiles_val);
    emitIndirectCmdStores(&b, total_tiles_base, total_tiles_val, indirect_gx_gu, indirect_gx_dn);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const my_cnt = b.loadWorkgroup(shared_cnt, e);
    const if_pos = b.ifBegin(b.uGt(my_cnt, b.constU32(0)));
    const base_pos = b.loadWorkgroup(shared_off, e);
    const cur_pos_v = b.declVarInit(tu32, base_pos);

    // Vectorized 128-bit loadV4U32 scatter pass (4 pairs/iter) plus scalar tail.
    b.storeVar(i_v, b.constU32(0));
    const lp_sc4 = b.loopBegin();
    const idx2_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_sc4, b.uLt(idx2_v, pairs_vec4));
    const s_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx2_v));
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, s_v4, @intCast(ci));
        const if_m = b.ifBegin(b.iEqual(rid, e));
        const cur_idx = if (ci == 0) idx2_v else b.uadd(idx2_v, b.constU32(@intCast(ci)));
        const cp = b.loadVar(cur_pos_v, tu32);
        const tok = b.udiv32(cur_idx, topk);
        b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
        b.storeU32(b.addrU32(inv_pos_base, cur_idx), cp);
        const if_wt = b.ifBegin(has_wt);
        b.storeF32(b.addrF32(bucket_wt_base, cp), b.loadF32(b.addrF32(route_weights_base, cur_idx)));
        b.ifEnd(if_wt);
        b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
        b.ifEnd(if_m);
    }
    b.loopContinue(lp_sc4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_sc4);

    const lp_sc1 = b.loopBegin();
    const idx2 = b.loadVar(i_v, tu32);
    b.loopCond(lp_sc1, b.uLt(idx2, total_pairs));
    const if_m2 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx2)), e));
    const cp = b.loadVar(cur_pos_v, tu32);
    const tok = b.udiv32(idx2, topk);
    b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
    b.storeU32(b.addrU32(inv_pos_base, idx2), cp);
    const if_wt2 = b.ifBegin(has_wt);
    b.storeF32(b.addrF32(bucket_wt_base, cp), b.loadF32(b.addrF32(route_weights_base, idx2)));
    b.ifEnd(if_wt2);
    b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
    b.ifEnd(if_m2);
    b.loopContinue(lp_sc1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sc1);

    const n_tiles_e = b.udiv32(b.uadd(my_cnt, tile_m_m1), tile_m);
    const t0 = b.loadWorkgroup(shared_tile_off, e);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tm = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_tm, b.uLt(t, n_tiles_e));
    const t_off = b.umul(t, tile_m);
    const t_start = b.uadd(base_pos, t_off);
    const t_cnt = b.uMin(tu32, b.usub(my_cnt, t_off), tile_m);
    const meta_idx = b.umul(b.uadd(t0, t), b.constU32(3));
    b.storeU32(b.addrU32(tile_meta_base, meta_idx), e);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(1))), t_start);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(2))), t_cnt);
    b.loopContinue(lp_tm);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tm);
    b.ifEnd(if_pos);

    return try b.finish();
}

pub const ParChunkBounds = struct {
    p_start: u32,
    p_end: u32,
    vec4_end: u32,
};

pub fn emitParChunkBounds(b: *Builder, rows: u32, topk: u32, n_chunks: u32, cid: u32) ParChunkBounds {
    const tu32 = b.typeU32();
    const total_pairs = b.umul(rows, topk);
    const raw_chunk = b.udiv32(b.uadd(total_pairs, b.usub(n_chunks, b.constU32(1))), n_chunks);
    const chunk_pairs = b.and32(b.uadd(raw_chunk, b.constU32(3)), b.constU32(0xFFFFFFFC));
    const p_start = b.uMin(tu32, b.umul(cid, chunk_pairs), total_pairs);
    const p_end = b.uMin(tu32, b.uadd(p_start, chunk_pairs), total_pairs);
    const vec4_end = b.and32(p_end, b.constU32(0xFFFFFFFC));
    return .{ .p_start = p_start, .p_end = p_end, .vec4_end = vec4_end };
}

pub fn emitDivTopk(b: *Builder, cur_idx: u32, topk: u32, is_topk8: u32, tok_v: u32) u32 {
    const tu32 = b.typeU32();
    var if_tk8 = b.ifBegin(is_topk8);
    b.storeVar(tok_v, b.shr32(cur_idx, b.constU32(3)));
    b.elseBegin(&if_tk8);
    b.storeVar(tok_v, b.udiv32(cur_idx, topk));
    b.ifEnd(if_tk8);
    return b.loadVar(tok_v, tu32);
}

// 1a. Parallel MoE bucket pass 1 (histogram across n_chunks WGs, 0B LDS, 0 barriers, align-16 loadV4U32). Slots: 0=route_ids_u32, 1=chunk_cnt_u32 [n_chunks, 128], 2=pack(rows, topk), 3=pack(n_chunks, 0). Grid=(n_chunks, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParHist(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const route_ids_base = b.loadSlot(0);
    const chunk_cnt_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const topk = b.loadSlotU32Hi(2);
    const n_chunks = b.loadSlotU32Lo(3);

    const cid = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(cid, n_chunks));
    b.ret();
    b.ifEnd(oob);

    const rng = emitParChunkBounds(&b, rows, topk, n_chunks, cid);
    const cnt_v = b.declVarInit(tu32, b.constU32(0));
    const i_v = b.declVarInit(tu32, rng.p_start);

    const lp_v4 = b.loopBegin();
    const idx_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_v4, b.uLt(idx_v, rng.vec4_end));
    const r_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx_v));
    var hit_sum: u32 = 0;
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, r_v4, @intCast(ci));
        const inc = b.select(tu32, b.iEqual(rid, e), b.constU32(1), b.constU32(0));
        hit_sum = if (ci == 0) inc else b.uadd(hit_sum, inc);
    }
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), hit_sum));
    b.loopContinue(lp_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_v4);

    const lp_s1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_s1, b.uLt(idx1, rng.p_end));
    const inc1 = b.select(tu32, b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e), b.constU32(1), b.constU32(0));
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), inc1));
    b.loopContinue(lp_s1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    const dst_idx = b.uadd(b.shl32(cid, b.constU32(7)), e);
    b.storeU32(b.addrU32(chunk_cnt_base, dst_idx), b.loadVar(cnt_v, tu32));
    return try b.finish();
}

// 1b. Parallel MoE bucket pass 2 (chunk prefix sum + tile_meta/total_tiles + GPU indirect command builder, 1,536 B LDS, 2 barriers). Slots: 0=chunk_cnt_u32 [n_chunks, 128], 1=chunk_off_u32 [n_chunks, 128], 2=tile_meta_u32, 3=total_tiles_u32, 4=pack(n_chunks, tile_m), 5=pack(indirect_gx_gu, indirect_gx_dn) (0=disabled). Grid=(1, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParPrefix(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const shared_cnt = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_tile_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);

    const chunk_cnt_base = b.loadSlot(0);
    const chunk_off_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const n_chunks = b.loadSlotU32Lo(4);
    const tile_m_raw = b.loadSlotU32Hi(4);
    const indirect_gx_gu = b.loadSlotU32Lo(5);
    const indirect_gx_dn = b.loadSlotU32Hi(5);

    const tile_m = b.select(tu32, b.iEqual(tile_m_raw, b.constU32(0)), b.constU32(16), tile_m_raw);
    const tile_m_m1 = b.usub(tile_m, b.constU32(1));
    const e = b.localIdX();

    const sum_v = b.declVarInit(tu32, b.constU32(0));
    const c_v = b.declVarInit(tu32, b.constU32(0));
    const lp_sum = b.loopBegin();
    const c = b.loadVar(c_v, tu32);
    b.loopCond(lp_sum, b.uLt(c, n_chunks));
    const cc = b.loadU32(b.addrU32(chunk_cnt_base, b.uadd(b.shl32(c, b.constU32(7)), e)));
    b.storeVar(sum_v, b.uadd(b.loadVar(sum_v, tu32), cc));
    b.loopContinue(lp_sum);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sum);

    const my_cnt = b.loadVar(sum_v, tu32);
    b.storeWorkgroup(shared_cnt, e, my_cnt);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const pos_acc_v = b.declVarInit(tu32, b.constU32(0));
    const tile_acc_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_pf = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_pf, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const cj = b.loadWorkgroup(shared_cnt, j);
    const pa = b.loadVar(pos_acc_v, tu32);
    const ta = b.loadVar(tile_acc_v, tu32);
    b.storeWorkgroup(shared_off, j, pa);
    b.storeWorkgroup(shared_tile_off, j, ta);
    b.storeVar(pos_acc_v, b.uadd(pa, cj));
    b.storeVar(tile_acc_v, b.uadd(ta, b.udiv32(b.uadd(cj, tile_m_m1), tile_m)));
    b.loopContinue(lp_pf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    const total_tiles_val = b.loadVar(tile_acc_v, tu32);
    b.storeU32(total_tiles_base, total_tiles_val);
    emitIndirectCmdStores(&b, total_tiles_base, total_tiles_val, indirect_gx_gu, indirect_gx_dn);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const base_pos = b.loadWorkgroup(shared_off, e);
    const run_v = b.declVarInit(tu32, base_pos);
    b.storeVar(c_v, b.constU32(0));
    const lp_off = b.loopBegin();
    const c2 = b.loadVar(c_v, tu32);
    b.loopCond(lp_off, b.uLt(c2, n_chunks));
    const c_idx = b.uadd(b.shl32(c2, b.constU32(7)), e);
    const cur_off = b.loadVar(run_v, tu32);
    b.storeU32(b.addrU32(chunk_off_base, c_idx), cur_off);
    b.storeVar(run_v, b.uadd(cur_off, b.loadU32(b.addrU32(chunk_cnt_base, c_idx))));
    b.loopContinue(lp_off);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_off);

    const if_pos = b.ifBegin(b.uGt(my_cnt, b.constU32(0)));
    const n_tiles_e = b.udiv32(b.uadd(my_cnt, tile_m_m1), tile_m);
    const t0 = b.loadWorkgroup(shared_tile_off, e);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tm = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_tm, b.uLt(t, n_tiles_e));
    const t_off = b.umul(t, tile_m);
    const t_start = b.uadd(base_pos, t_off);
    const t_cnt = b.uMin(tu32, b.usub(my_cnt, t_off), tile_m);
    const meta_idx = b.umul(b.uadd(t0, t), b.constU32(3));
    b.storeU32(b.addrU32(tile_meta_base, meta_idx), e);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(1))), t_start);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(2))), t_cnt);
    b.loopContinue(lp_tm);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tm);
    b.ifEnd(if_pos);

    return try b.finish();
}

// 1c. Parallel MoE bucket pass 3 (scatter across n_chunks WGs, 0B LDS, 0 barriers, shift fast-path for topk==8). Slots: 0=route_ids_u32, 1=chunk_off_u32 [n_chunks, 128], 2=bucket_tok_u32, 3=inv_pos_u32, 4=pack(rows, topk), 5=pack(n_chunks, 0). Grid=(n_chunks, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParScatter(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const route_ids_base = b.loadSlot(0);
    const chunk_off_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const inv_pos_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const topk = b.loadSlotU32Hi(4);
    const n_chunks = b.loadSlotU32Lo(5);

    const cid = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(cid, n_chunks));
    b.ret();
    b.ifEnd(oob);

    const rng = emitParChunkBounds(&b, rows, topk, n_chunks, cid);
    const is_topk8 = b.iEqual(topk, b.constU32(8));
    const cur_pos_v = b.declVarInit(tu32, b.loadU32(b.addrU32(chunk_off_base, b.uadd(b.shl32(cid, b.constU32(7)), e))));
    const tok_v = b.declVar(tu32);
    const i_v = b.declVarInit(tu32, rng.p_start);

    const lp_v4 = b.loopBegin();
    const idx_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_v4, b.uLt(idx_v, rng.vec4_end));
    const s_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx_v));
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, s_v4, @intCast(ci));
        const if_m = b.ifBegin(b.iEqual(rid, e));
        const cur_idx = if (ci == 0) idx_v else b.uadd(idx_v, b.constU32(@intCast(ci)));
        const cp = b.loadVar(cur_pos_v, tu32);
        const tok = emitDivTopk(&b, cur_idx, topk, is_topk8, tok_v);
        b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
        b.storeU32(b.addrU32(inv_pos_base, cur_idx), cp);
        b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
        b.ifEnd(if_m);
    }
    b.loopContinue(lp_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_v4);

    const lp_s1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_s1, b.uLt(idx1, rng.p_end));
    const if_m2 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e));
    const cp = b.loadVar(cur_pos_v, tu32);
    const tok = emitDivTopk(&b, idx1, topk, is_topk8, tok_v);
    b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
    b.storeU32(b.addrU32(inv_pos_base, idx1), cp);
    b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
    b.ifEnd(if_m2);
    b.loopContinue(lp_s1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    return try b.finish();
}

// 1d. Fused parallel MoE bucket pass 2 (prefix + scatter across n_chunks WGs, 1,536 B LDS, 2 barriers). Each WG re-derives the expert prefix from chunk_cnt instead of reading a materialized chunk_off; WG0 additionally emits tile_meta/total_tiles and the GPU indirect command. Slots: 0=route_ids_u32, 1=chunk_cnt_u32 [n_chunks, 128], 2=bucket_tok_u32, 3=inv_pos_u32, 4=tile_meta_u32, 5=total_tiles_u32, 6=pack(rows, topk), 7=pack(n_chunks, tile_m), 8=pack(indirect_gx_gu, indirect_gx_dn) (0=disabled). Grid=(n_chunks, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketParScatterMeta(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const shared_cnt = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_tile_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);

    const route_ids_base = b.loadSlot(0);
    const chunk_cnt_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const inv_pos_base = b.loadSlot(3);
    const tile_meta_base = b.loadSlot(4);
    const total_tiles_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const topk = b.loadSlotU32Hi(6);
    const n_chunks = b.loadSlotU32Lo(7);
    const tile_m_raw = b.loadSlotU32Hi(7);
    const indirect_gx_gu = b.loadSlotU32Lo(8);
    const indirect_gx_dn = b.loadSlotU32Hi(8);

    const tile_m = b.select(tu32, b.iEqual(tile_m_raw, b.constU32(0)), b.constU32(16), tile_m_raw);
    const tile_m_m1 = b.usub(tile_m, b.constU32(1));
    const cid = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(cid, n_chunks));
    b.ret();
    b.ifEnd(oob);

    // Per-expert totals for this WG's chunk column sums.
    const sum_v = b.declVarInit(tu32, b.constU32(0));
    const c_v = b.declVarInit(tu32, b.constU32(0));
    const lp_sum = b.loopBegin();
    const c = b.loadVar(c_v, tu32);
    b.loopCond(lp_sum, b.uLt(c, n_chunks));
    const cc = b.loadU32(b.addrU32(chunk_cnt_base, b.uadd(b.shl32(c, b.constU32(7)), e)));
    b.storeVar(sum_v, b.uadd(b.loadVar(sum_v, tu32), cc));
    b.loopContinue(lp_sum);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sum);

    const my_cnt = b.loadVar(sum_v, tu32);
    b.storeWorkgroup(shared_cnt, e, my_cnt);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const pos_acc_v = b.declVarInit(tu32, b.constU32(0));
    const tile_acc_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_pf = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_pf, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const cj = b.loadWorkgroup(shared_cnt, j);
    const pa = b.loadVar(pos_acc_v, tu32);
    const ta = b.loadVar(tile_acc_v, tu32);
    b.storeWorkgroup(shared_off, j, pa);
    b.storeWorkgroup(shared_tile_off, j, ta);
    b.storeVar(pos_acc_v, b.uadd(pa, cj));
    b.storeVar(tile_acc_v, b.uadd(ta, b.udiv32(b.uadd(cj, tile_m_m1), tile_m)));
    b.loopContinue(lp_pf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const base_pos = b.loadWorkgroup(shared_off, e);
    // This WG's chunk start: expert base plus the counts of earlier chunks.
    const run_v = b.declVarInit(tu32, base_pos);
    b.storeVar(c_v, b.constU32(0));
    const lp_off = b.loopBegin();
    const c2 = b.loadVar(c_v, tu32);
    b.loopCond(lp_off, b.uLt(c2, cid));
    b.storeVar(run_v, b.uadd(b.loadVar(run_v, tu32), b.loadU32(b.addrU32(chunk_cnt_base, b.uadd(b.shl32(c2, b.constU32(7)), e)))));
    b.loopContinue(lp_off);
    b.storeVar(c_v, b.uadd(b.loadVar(c_v, tu32), b.constU32(1)));
    b.loopEnd(lp_off);

    // WG0 owns the metadata emit; every WG computed the same prefix.
    const if_wg0 = b.ifBegin(b.iEqual(cid, b.constU32(0)));
    const if_meta_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const tt_v = b.declVarInit(tu32, b.constU32(0));
    b.storeVar(j_v, b.constU32(0));
    const lp_tt = b.loopBegin();
    const j2 = b.loadVar(j_v, tu32);
    b.loopCond(lp_tt, b.uLt(j2, b.constU32(NUM_EXPERTS)));
    b.storeVar(tt_v, b.uadd(b.loadVar(tt_v, tu32), b.udiv32(b.uadd(b.loadWorkgroup(shared_cnt, j2), tile_m_m1), tile_m)));
    b.loopContinue(lp_tt);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tt);
    const total_tiles_val = b.loadVar(tt_v, tu32);
    b.storeU32(total_tiles_base, total_tiles_val);
    emitIndirectCmdStores(&b, total_tiles_base, total_tiles_val, indirect_gx_gu, indirect_gx_dn);
    b.ifEnd(if_meta_t0);

    const if_pos = b.ifBegin(b.uGt(my_cnt, b.constU32(0)));
    const n_tiles_e = b.udiv32(b.uadd(my_cnt, tile_m_m1), tile_m);
    const t0 = b.loadWorkgroup(shared_tile_off, e);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tm = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_tm, b.uLt(t, n_tiles_e));
    const t_off = b.umul(t, tile_m);
    const t_start = b.uadd(base_pos, t_off);
    const t_cnt = b.uMin(tu32, b.usub(my_cnt, t_off), tile_m);
    const meta_idx = b.umul(b.uadd(t0, t), b.constU32(3));
    b.storeU32(b.addrU32(tile_meta_base, meta_idx), e);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(1))), t_start);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(2))), t_cnt);
    b.loopContinue(lp_tm);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tm);
    b.ifEnd(if_pos);
    b.ifEnd(if_wg0);

    const rng = emitParChunkBounds(&b, rows, topk, n_chunks, cid);
    const is_topk8 = b.iEqual(topk, b.constU32(8));
    const cur_pos_v = b.declVarInit(tu32, b.loadVar(run_v, tu32));
    const tok_v = b.declVar(tu32);
    const i_v = b.declVarInit(tu32, rng.p_start);

    const lp_v4 = b.loopBegin();
    const idx_v = b.loadVar(i_v, tu32);
    b.loopCond(lp_v4, b.uLt(idx_v, rng.vec4_end));
    const s_v4 = b.loadV4U32(b.addrU32(route_ids_base, idx_v));
    inline for (0..4) |ci| {
        const rid = b.compositeExtract(tu32, s_v4, @intCast(ci));
        const if_m = b.ifBegin(b.iEqual(rid, e));
        const cur_idx = if (ci == 0) idx_v else b.uadd(idx_v, b.constU32(@intCast(ci)));
        const cp = b.loadVar(cur_pos_v, tu32);
        const tok = emitDivTopk(&b, cur_idx, topk, is_topk8, tok_v);
        b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
        b.storeU32(b.addrU32(inv_pos_base, cur_idx), cp);
        b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
        b.ifEnd(if_m);
    }
    b.loopContinue(lp_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(4)));
    b.loopEnd(lp_v4);

    const lp_s1 = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_s1, b.uLt(idx1, rng.p_end));
    const if_m2 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e));
    const cp = b.loadVar(cur_pos_v, tu32);
    const tok = emitDivTopk(&b, idx1, topk, is_topk8, tok_v);
    b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
    b.storeU32(b.addrU32(inv_pos_base, idx1), cp);
    b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
    b.ifEnd(if_m2);
    b.loopContinue(lp_s1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    return try b.finish();
}
