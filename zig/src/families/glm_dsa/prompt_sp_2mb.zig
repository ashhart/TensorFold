//! 2-microbatch interleaved Megatron Sequence Parallelism (SP-2MB) prompt backbone for TP>=3.
const mtl = @import("metal");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const ly = @import("layer.zig");
const lp = @import("layer_prompt.zig");
const sp = @import("prompt_sp.zig");
const wt = @import("weights.zig");
const Model = @import("model.zig").Model;
const Ref = kn.Ref;

const RS_ONLY_BIT: u32 = 0x80000000;
const PACK_Y_BIT: u32 = 0x40000000;

const Mb = struct {
    row0: u32,
    rows: u32,
    pos0: u32,
    slice: u32,
    r0: u32,
    my: u32,
    h: Ref,
    x: Ref,
    xh: Ref,
    part: Ref,
    tab: Ref,
    xh_off4: u32,
};

fn makeMb(q: *const gpu.Prompt, row0: u32, rows: u32, pos0: u32, hid: usize, rank: u32, tp: u32) Mb {
    const P: usize = gpu.prompt_rows;
    const slice: u32 = (rows + tp - 1) / tp;
    const loc_r0: u32 = @min(rank * slice, rows);
    const my: u32 = @min(slice, rows - loc_r0);
    return .{
        .row0 = row0,
        .rows = rows,
        .pos0 = pos0,
        .slice = slice,
        .r0 = row0 + loc_r0,
        .my = my,
        .h = sp.atF32(q.h, row0, hid),
        .x = sp.atF32(q.x, row0, hid),
        .xh = sp.atF16(q.x, P * hid * 4, row0, hid),
        .part = sp.atF32(q.part, row0, hid),
        .tab = .{ .buf = q.rows, .off = @as(usize, row0) * @sizeOf(kn.Row) },
        .xh_off4 = @intCast((2 * P - row0) * (hid / 8)),
    };
}

fn attnPrep(m: *Model, L: *const ly.Layer, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, mb: Mb, need_idx: bool) !void {
    if (mb.my == 0) return;
    const c = &m.c;
    const hid = c.hidden;
    const nh = c.localHeads();
    const a = L.w.attn;
    const xm = sp.atF32(q.x, mb.r0, hid);
    const xhm = sp.atF16(q.x, gpu.prompt_rows * hid * 4, mb.r0, hid);
    try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.x_g], xm, xhm, sp.atF32(q.proj, mb.r0, wt.proj_width), mb.my, hid, wt.proj_width);
    e.barrier();
    const mp: kn.MlaArgs = .{ .rows = mb.my, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = c.q_lora, .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
    const tab_m: Ref = .{ .buf = q.rows, .off = @as(usize, mb.r0) * @sizeOf(kn.Row) };
    if (L.w.full) {
        kn.prepFull(&m.K.k, e, sp.atF32(q.proj, mb.r0, wt.proj_width), L.k.at(a.q_norm), L.k.at(a.kv_norm), sp.ref(m.K.inv), tab_m, mp, sp.atF32(q.q_resid, mb.r0, c.q_lora), sp.ref(L.cache), L.k.at(a.k_norm), L.k.at(a.k_bias), sp.ref(L.index_cache.?), null);
        if (need_idx and a.wp != null) try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.wp_g], xm, xhm, sp.atF32(q.proj, mb.r0, wt.proj_width), mb.my, hid, wt.proj_width);
    } else {
        kn.prep(&m.K.k, e, sp.atF32(q.proj, mb.r0, wt.proj_width), L.k.at(a.q_norm), L.k.at(a.kv_norm), sp.ref(m.K.inv), tab_m, mp, sp.atF32(q.q_resid, mb.r0, c.q_lora), sp.ref(L.cache));
    }
}

const IdxPlan = struct {
    needed: bool = false,
    sharded: bool = false,
    idx_start_g: u32 = 0,
    idx_rows: u32 = 0,
    islice: u32 = 0,
};

fn runIndexLocal(m: *Model, L: *const ly.Layer, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, mb: Mb) !IdxPlan {
    const c = &m.c;
    const p = m.pair;
    if (!L.w.full or mb.pos0 + mb.rows - 1 < c.i_topk) return .{};
    const local_start: u32 = if (mb.pos0 < c.i_topk) c.i_topk - mb.pos0 else 0;
    const idx_rows: u32 = mb.rows - local_start;
    const idx_start_g: u32 = mb.row0 + local_start;
    const ia: kn.IndexArgs = .{ .rows = idx_rows, .slot_keys = s.context, .proj_stride = wt.proj_width, .k_col = wt.wk_col, .w_col = wt.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s.context, .pad0 = 1, .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
    if (idx_rows >= 64) {
        const islice: u32 = (idx_rows + p.tp - 1) / p.tp;
        const ir0: u32 = idx_start_g + @min(p.tp_rank * islice, idx_rows);
        const imy: u32 = @min(islice, (mb.row0 + mb.rows) - ir0);
        if (imy > 0) {
            try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.wq_b_g], sp.atF32(q.q_resid, ir0, c.q_lora), null, sp.atF32(q.qidx, ir0, c.i_heads * c.i_dim), imy, c.q_lora, c.i_heads * c.i_dim);
            e.barrier();
            var k: u32 = 0;
            while (k < imy) : (k += gpu.score_rows) {
                const nr = @min(gpu.score_rows, imy - k);
                var iak = ia;
                iak.rows = nr;
                const tk: Ref = .{ .buf = q.rows, .off = @as(usize, ir0 + k) * @sizeOf(kn.Row) };
                kn.indexScoresBlock(&m.K.k, e, sp.atF32(q.qidx, ir0 + k, c.i_heads * c.i_dim), sp.atF32(q.proj, ir0 + k, wt.proj_width), sp.ref(L.index_cache.?), tk, iak, sp.ref(q.score), sp.ref(m.K.inv), mb.pos0 + (ir0 - mb.row0) + k + nr - 1, null);
                e.barrier();
                kn.indexTopkOnly(&m.K.k, e, tk, iak, sp.ref(q.score), sp.ref(q.keys), null);
                if (k + nr < imy) e.barrier();
            }
        }
        return .{ .needed = true, .sharded = true, .idx_start_g = idx_start_g, .idx_rows = idx_rows, .islice = islice };
    }
    try lp.runIndexRange(&m.K, L, q, e, c, sp.ref(q.rows), mb.pos0 - mb.row0, idx_start_g, idx_rows, ia);
    return .{ .needed = true, .sharded = false };
}

fn attnQbAbsorb(m: *Model, L: *const ly.Layer, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, mb: Mb, qb_seq: ?u32) !kn.MlaArgs {
    const c = &m.c;
    const nh = c.localHeads();
    const a = L.w.attn;
    const ma: kn.MlaArgs = .{ .rows = mb.rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = nh * c.qHead(), .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
    try lp.runQb(&m.K, L, q, e, c, mb.rows, sp.atF32(q.q_resid, mb.row0, c.q_lora), sp.ref(q.qq), m.amx, qb_seq);
    e.barrier();
    kn.absorbPrompt(&m.K.k, e, sp.ref(q.qq), L.k.bytes, mb.tab, ma, sp.ref(q.qlat), sp.ref(q.qrope), sp.ref(m.K.inv));
    return ma;
}

fn runMlpGu(m: *Model, L: *const ly.Layer, q: *const gpu.Prompt, e: mtl.ComputeEncoder, mb: Mb, sh_seq: ?u32) !void {
    if (L.w.mlp == .dense) {
        try lp.denseMlpGu(&m.K, L, q, e, &m.c, mb.rows, mb.x, mb.xh);
    } else if (L.fp8_moe != null) {
        lp.fp8ExpertsGuAt(&m.K, L, q, e, &m.c, mb.rows, mb.x, mb.xh, sp.atF32(q.pick, mb.row0, m.c.topk), sp.atF32(q.wts8, mb.row0, m.c.topk), sh_seq);
    }
}

fn runMlpDown(m: *Model, L: *const ly.Layer, q: *const gpu.Prompt, e: mtl.ComputeEncoder, mb: Mb, atomic_down: bool, sh_seq: ?u32) !void {
    if (L.w.mlp == .dense) {
        try lp.denseMlpDown(&m.K, L, q, e, &m.c, mb.rows, mb.part);
    } else if (L.fp8_moe != null) {
        lp.fp8ExpertsDown(&m.K, L, q, e, &m.c, mb.rows, true, mb.part, atomic_down, m.amx, sh_seq);
    } else {
        try lp.experts(&m.K, L, q, e, &m.c, mb.rows, mb.x, mb.xh, mb.part, atomic_down, null, null);
    }
}

/// Race-free 2-microbatch SP backbone (<= 1 RDMA exchange in flight at every instant, 100% wire-overlapped!).
pub fn backboneTapSp2Mb(m: *Model, s: *const gpu.Scratch, q: *const gpu.Prompt, queue: mtl.Queue, cb: *mtl.CommandBuffer, enc: *mtl.ComputeEncoder, dispatch: mtl.DispatchType, rows: u32, pos0: u32, atomic_down: bool, df2: anytype) !?u64 {
    const p = m.pair;
    const c = &m.c;
    const hid = c.hidden;
    const v = &m.vocab;
    const P: usize = gpu.prompt_rows;
    const ra: u32 = ((rows / 2) + 63) & ~@as(u32, 63);
    const rb: u32 = rows - ra;
    const A = makeMb(q, 0, ra, pos0, hid, p.tp_rank, p.tp);
    const B = makeMb(q, ra, rb, pos0 + ra, hid, p.tp_rank, p.tp);
    const slot: u32 = q.rows.slice(kn.Row, 1)[0].slot;

    // Layer 0 input: embed + RMSNorm only our owned slices of A and B!
    if (c.isFirstStage()) {
        if (A.my > 0) m.embedTokens(enc.*, .{ .buf = q.ids, .off = @as(usize, A.r0) * 4 }, sp.atF32(q.h, A.r0, hid), A.my);
        if (B.my > 0) m.embedTokens(enc.*, .{ .buf = q.ids, .off = @as(usize, B.r0) * 4 }, sp.atF32(q.h, B.r0, hid), B.my);
    } else {
        p.pipeRecv(enc.*, sp.ref(q.h), rows, hid);
    }
    enc.barrier();
    const L0 = &m.layers[0];
    inline for (.{ A, B }) |mb| if (mb.my > 0) {
        var g0 = m.glue(hid, hid);
        g0.pad0 = @intCast((2 * P - mb.r0) * (hid / 8));
        kn.addRms(&m.K.k, enc.*, sp.atF32(q.h, mb.r0, hid), sp.atF32(q.h, mb.r0, hid), L0.k.at(L0.w.in_norm), g0, sp.atF32(q.x, mb.r0, hid), mb.my);
    };
    enc.barrier();

    var prev_b_rs: ?u32 = null;
    var prev_b_norm: Ref = undefined;
    var ane_wait: ?u64 = null;
    for (m.layers, 0..) |*L, i| {
        const e = enc.*;
        const post_w = L.k.at(L.w.post_norm);
        const is_last = i + 1 == m.layers.len;
        const next_w = if (!is_last)
            m.layers[i + 1].k.at(m.layers[i + 1].w.in_norm)
        else if (c.isLastStage())
            v.k.at(v.norm)
        else
            L.k.at(L.w.in_norm);
        const need_idx_a = L.w.full and (A.pos0 + A.rows - 1 >= c.i_topk);
        const need_idx_b = L.w.full and (B.pos0 + B.rows - 1 >= c.i_topk);
        const is_moe = L.w.mlp == .moe;

        // 1) SP attnPrep(A) overlaps prev layer's addRms2_RS(B)!
        try attnPrep(m, L, s, q, e, A, need_idx_a);
        e.barrier();
        if (prev_b_rs) |x_pb| {
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, x_pb, x_pb, p.tp_rank, p.tp, B.part, B.h, prev_b_norm, B.x, B.rows, hid, c.eps, B.xh_off4 | RS_ONLY_BIT, false);
            prev_b_rs = null;
        }
        const ex_a = sp.spPackAttnAt(m, L, s, q, e, A.row0, A.rows, A.slice, slot, pos0, need_idx_a, true);

        // 2) SP attnPrep(B) overlaps spAttn(A) TB5 wire flight!
        try attnPrep(m, L, s, q, e, B, need_idx_b);
        e.barrier();
        sp.spUnpackAttnAt(m, L, q, e, A.row0, ex_a);
        e.barrier();

        // 3) Indexer(A) + kick AMX q_b_tail(A) (0 exchanges in flight -> spAllGatherKeys(A) 100% safe!)
        const qb_a = lp.kickQbTail(&m.K, L, e, c, A.rows, sp.atF32(q.q_resid, A.row0, c.q_lora), m.amx);
        const idx_a = try runIndexLocal(m, L, s, q, e, A);
        if (idx_a.sharded) {
            e.barrier();
            sp.spAllGatherKeys(m, q, e, idx_a.idx_start_g, idx_a.idx_rows, idx_a.islice, pos0, rows);
            e.barrier();
        }

        // 4) Attention Core(A) overlaps spAttn(B) TB5 wire flight!
        const ex_b = sp.spPackAttnAt(m, L, s, q, e, B.row0, B.rows, B.slice, slot, pos0, need_idx_b, true);
        const ma_a = try attnQbAbsorb(m, L, s, q, e, A, qb_a);
        e.barrier();
        kn.attendFlash(&m.K.k, e, sp.ref(q.qlat), sp.ref(q.qrope), A.tab, sp.ref(q.keys), sp.ref(L.cache), ma_a, sp.ref(q.olat), A.pos0);
        e.barrier();
        try lp.attentionPostO(&m.K, L, q, e, c, A.rows, A.part, m.amx);
        e.barrier();
        sp.spUnpackAttnAt(m, L, q, e, B.row0, ex_b);
        e.barrier();

        // 5) Attention Core(B) overlaps addRms1_RS(A) AND addRms1_AG(A)!
        const x1_a = p.queueRsOnly(A.rows, hid);
        p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, x1_a, p.tp_rank, p.tp, A.part, A.rows, hid, true);
        const qb_b = lp.kickQbTail(&m.K, L, e, c, B.rows, sp.atF32(q.q_resid, B.row0, c.q_lora), m.amx);
        if (need_idx_b) {
            const idx_b = try runIndexLocal(m, L, s, q, e, B);
            e.barrier();
            const x2_a = p.queueRsOnly(A.rows, hid);
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, x1_a, x2_a, p.tp_rank, p.tp, A.part, A.h, post_w, A.x, A.rows, hid, c.eps, A.xh_off4 | PACK_Y_BIT, true);
            if (is_moe and A.my > 0) try lp.routeAt(&m.K, L, q, e, c, A.my, sp.atF32(q.x, A.r0, hid), sp.atF32(q.pick, A.r0, c.topk), sp.atF32(q.wts8, A.r0, c.topk));
            const ma_b = try attnQbAbsorb(m, L, s, q, e, B, qb_b);
            e.barrier();
            p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, x2_a, p.tp_rank, p.tp, A.h, post_w, A.x, A.rows, hid, c.eps, A.xh_off4 | PACK_Y_BIT);
            e.barrier();
            if (idx_b.sharded) {
                sp.spAllGatherKeys(m, q, e, idx_b.idx_start_g, idx_b.idx_rows, idx_b.islice, pos0, rows);
                e.barrier();
            }
            kn.attendFlash(&m.K.k, e, sp.ref(q.qlat), sp.ref(q.qrope), B.tab, sp.ref(q.keys), sp.ref(L.cache), ma_b, sp.ref(q.olat), B.pos0);
            e.barrier();
            try lp.attentionPostO(&m.K, L, q, e, c, B.rows, B.part, m.amx);
            e.barrier();
        } else {
            const ma_b = try attnQbAbsorb(m, L, s, q, e, B, qb_b);
            e.barrier();
            kn.attendFlash(&m.K.k, e, sp.ref(q.qlat), sp.ref(q.qrope), B.tab, sp.ref(q.keys), sp.ref(L.cache), ma_b, sp.ref(q.olat), B.pos0);
            e.barrier();
            const x2_a = p.queueRsOnly(A.rows, hid);
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, x1_a, x2_a, p.tp_rank, p.tp, A.part, A.h, post_w, A.x, A.rows, hid, c.eps, A.xh_off4 | PACK_Y_BIT, true);
            if (is_moe and A.my > 0) try lp.routeAt(&m.K, L, q, e, c, A.my, sp.atF32(q.x, A.r0, hid), sp.atF32(q.pick, A.r0, c.topk), sp.atF32(q.wts8, A.r0, c.topk));
            try lp.attentionPostO(&m.K, L, q, e, c, B.rows, B.part, m.amx);
            e.barrier();
            p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, x2_a, p.tp_rank, p.tp, A.h, post_w, A.x, A.rows, hid, c.eps, A.xh_off4 | PACK_Y_BIT);
            e.barrier();
        }

        // 6) MLP(A) overlaps addRms1_RS(B) AND addRms1_AG(B)!
        const sh_a = if (is_moe) lp.kickSharedMoe(&m.K, L, e, c, A.rows, A.x, m.amx) else null;
        if (is_moe) {
            sp.spAllGatherRouteAt(m, q, e, A.row0, A.rows, A.slice);
            e.barrier();
        }
        const x1_b = p.queueRsOnly(B.rows, hid);
        p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, x1_b, p.tp_rank, p.tp, B.part, B.rows, hid, true);
        try runMlpGu(m, L, q, e, A, sh_a);
        e.barrier();
        const x2_b = p.queueRsOnly(B.rows, hid);
        p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, x1_b, x2_b, p.tp_rank, p.tp, B.part, B.h, post_w, B.x, B.rows, hid, c.eps, B.xh_off4 | PACK_Y_BIT, true);
        if (is_moe and B.my > 0) try lp.routeAt(&m.K, L, q, e, c, B.my, sp.atF32(q.x, B.r0, hid), sp.atF32(q.pick, B.r0, c.topk), sp.atF32(q.wts8, B.r0, c.topk));
        try runMlpDown(m, L, q, e, A, atomic_down, sh_a);
        e.barrier();
        p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, x2_b, p.tp_rank, p.tp, B.h, post_w, B.x, B.rows, hid, c.eps, B.xh_off4 | PACK_Y_BIT);
        e.barrier();

        // 7) MLP(B) overlaps addRms2(A) (RS-ONLY on layers 0..N-2, RS+AG PACK_Y on final layer)!
        const sh_b = if (is_moe) lp.kickSharedMoe(&m.K, L, e, c, B.rows, B.x, m.amx) else null;
        if (is_moe) {
            sp.spAllGatherRouteAt(m, q, e, B.row0, B.rows, B.slice);
            e.barrier();
        }
        const lid = c.layer0 + @as(u32, @intCast(i));
        const is_tap = @TypeOf(df2) != @TypeOf(null) and if (df2) |d| d.tapIndex(lid) != null else false;
        if (is_last) {
            const xs2_a = p.queueRsAg(A.rows, hid);
            p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs2_a[0], p.tp_rank, p.tp, A.part, A.rows, hid, true);
            try runMlpGu(m, L, q, e, B, sh_b);
            e.barrier();
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xs2_a[0], xs2_a[1], p.tp_rank, p.tp, A.part, A.h, next_w, A.x, A.rows, hid, c.eps, A.xh_off4 | PACK_Y_BIT, true);
            try runMlpDown(m, L, q, e, B, atomic_down, sh_b);
            e.barrier();
            p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, xs2_a[1], p.tp_rank, p.tp, A.h, next_w, A.x, A.rows, hid, c.eps, A.xh_off4 | PACK_Y_BIT);
            e.barrier();
            const xs2_b = p.queueRsAg(B.rows, hid);
            p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs2_b[0], p.tp_rank, p.tp, B.part, B.rows, hid, false);
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xs2_b[0], xs2_b[1], p.tp_rank, p.tp, B.part, B.h, next_w, B.x, B.rows, hid, c.eps, B.xh_off4 | PACK_Y_BIT, false);
            p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, xs2_b[1], p.tp_rank, p.tp, B.h, next_w, B.x, B.rows, hid, c.eps, B.xh_off4 | PACK_Y_BIT);
            e.barrier();
        } else {
            const xrs2_a = p.queueRsOnly(A.rows, hid);
            p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xrs2_a, p.tp_rank, p.tp, A.part, A.rows, hid, true);
            try runMlpGu(m, L, q, e, B, sh_b);
            e.barrier();
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xrs2_a, xrs2_a, p.tp_rank, p.tp, A.part, A.h, next_w, A.x, A.rows, hid, c.eps, A.xh_off4 | RS_ONLY_BIT, false);
            try runMlpDown(m, L, q, e, B, atomic_down, sh_b);
            e.barrier();
            const xrs2_b = p.queueRsOnly(B.rows, hid);
            if (is_tap) {
                p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xrs2_b, p.tp_rank, p.tp, B.part, B.rows, hid, false);
                p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xrs2_b, xrs2_b, p.tp_rank, p.tp, B.part, B.h, next_w, B.x, B.rows, hid, c.eps, B.xh_off4 | RS_ONLY_BIT, false);
            } else {
                p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xrs2_b, p.tp_rank, p.tp, B.part, B.rows, hid, true);
                prev_b_rs = xrs2_b;
                prev_b_norm = next_w;
            }
        }
        if (is_tap) {
            if (@TypeOf(df2) != @TypeOf(null)) if (df2) |d| {
                const tl = d.promptTail(rows);
                if (tl.off < ra) sp.spAllGatherHAt(m, q, e, A.row0, A.rows, A.slice);
                sp.spAllGatherHAt(m, q, e, B.row0, B.rows, B.slice);
                e.barrier();
                d.tap(enc.*, lid, sp.ref(q.h), rows);
                if (lid == d.c.taps[d.c.taps.len - 1]) ane_wait = d.startAneFc(queue, cb, enc, dispatch, rows);
            };
        }
    }
    if (!c.isLastStage()) {
        sp.spAllGatherHAt(m, q, enc.*, A.row0, A.rows, A.slice);
        sp.spAllGatherHAt(m, q, enc.*, B.row0, B.rows, B.slice);
        enc.barrier();
        p.pipeSend(enc.*, sp.ref(q.h), rows, hid);
        enc.barrier();
    }
    return ane_wait;
}
