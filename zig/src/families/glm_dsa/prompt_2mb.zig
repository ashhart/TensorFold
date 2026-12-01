//! 2-microbatch interleaved TP>=3 prompt backbone: hides 100% of TB5 RDMA RS+AG wire flight behind GPU GEMMs!
const mtl = @import("metal");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const ly = @import("layer.zig");
const lp = @import("layer_prompt.zig");
const Model = @import("model.zig").Model;
const Ref = kn.Ref;

const PendingRs = struct { x1: u32, x2: u32, norm: Ref };

fn runMlpGu(m: *Model, L: *const ly.Layer, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, rows: u32, x: Ref, xh: ?Ref, atomic_down: bool) !?u32 {
    _ = atomic_down;
    if (L.w.mlp == .dense) {
        try lp.denseMlpGu(&m.K, L, q, e, &m.c, rows, x, xh);
        return null;
    }
    if (L.fp8_moe != null) {
        const sh_seq = lp.kickSharedMoe(&m.K, L, e, &m.c, rows, x, m.amx);
        try lp.route(&m.K, L, s, q, e, &m.c, rows, x);
        lp.fp8ExpertsGu(&m.K, L, q, e, &m.c, rows, x, xh, sh_seq);
        return sh_seq;
    }
    try lp.route(&m.K, L, s, q, e, &m.c, rows, x);
    return null;
}

fn runMlpDown(m: *Model, L: *const ly.Layer, q: *const gpu.Prompt, e: mtl.ComputeEncoder, rows: u32, x: Ref, xh: ?Ref, out: Ref, atomic_down: bool, sh_seq: ?u32) !void {
    if (L.w.mlp == .dense) {
        try lp.denseMlpDown(&m.K, L, q, e, &m.c, rows, out);
        return;
    }
    if (L.fp8_moe != null) {
        lp.fp8ExpertsDown(&m.K, L, q, e, &m.c, rows, xh != null, out, atomic_down, m.amx, sh_seq);
        return;
    }
    try lp.experts(&m.K, L, q, e, &m.c, rows, x, xh, out, atomic_down, null, null);
}

/// Interleave microbatches A=[0..ra) and B=[ra..rows) across every layer so all 4 RS+AG RDMA phases overlap GEMMs.
pub fn backboneTap2Mb(m: *Model, s: *const gpu.Scratch, q: *const gpu.Prompt, queue: mtl.Queue, cb: *mtl.CommandBuffer, enc: *mtl.ComputeEncoder, dispatch: mtl.DispatchType, rows: u32, pos0: u32, atomic_down: bool, df2: anytype) !?u64 {
    const p = m.pair;
    const hid = m.c.hidden;
    const v = &m.vocab;
    const P: usize = gpu.prompt_rows;
    const ra: u32 = ((rows / 2) + 63) & ~@as(u32, 63);
    const rb: u32 = rows - ra;
    const off_b_f32: usize = @as(usize, ra) * hid * 4;
    const h_a: Ref = .{ .buf = q.h };
    const h_b: Ref = .{ .buf = q.h, .off = off_b_f32 };
    const x_a: Ref = .{ .buf = q.x };
    const x_b: Ref = .{ .buf = q.x, .off = off_b_f32 };
    const xh_a: Ref = q.xhRef(hid);
    const xh_b: Ref = .{ .buf = q.x, .off = P * hid * 4 + @as(usize, ra) * hid * 2 };
    const part_a: Ref = .{ .buf = q.part };
    const part_b: Ref = .{ .buf = q.part, .off = off_b_f32 };
    const tab_a: Ref = .{ .buf = q.rows };
    const tab_b: Ref = .{ .buf = q.rows, .off = @as(usize, ra) * @sizeOf(kn.Row) };
    const xo4_a: u32 = @intCast(P * (hid / 4));
    const xo4_b: u32 = @intCast((2 * P - ra) * (hid / 8));

    if (m.c.isFirstStage()) m.embedTokens(enc.*, .{ .buf = q.ids }, h_a, rows) else p.pipeRecv(enc.*, h_a, rows, hid);
    enc.barrier();
    const L0 = &m.layers[0];
    var g0 = m.glue(hid, hid);
    g0.pad0 = xo4_a;
    kn.addRms(&m.K.k, enc.*, h_a, h_a, L0.k.at(L0.w.in_norm), g0, x_a, rows);
    enc.barrier();

    var prev_b: ?PendingRs = null;
    var ane_wait: ?u64 = null;
    for (m.layers, 0..) |*L, i| {
        const e = enc.*;
        const post_w = L.k.at(L.w.post_norm);
        const next_w = if (i + 1 < m.layers.len)
            m.layers[i + 1].k.at(m.layers[i + 1].w.in_norm)
        else if (m.c.isLastStage())
            v.k.at(v.norm)
        else
            L.k.at(L.w.in_norm);

        // 1) Attention(A) overlaps prev layer's MoE(B) RS+AG!
        try lp.attentionPreO(&m.K, L, s, q, e, &m.c, ra, pos0, tab_a, x_a, xh_a, m.amx);
        e.barrier();
        if (prev_b) |pb| p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, pb.x1, pb.x2, p.tp_rank, p.tp, part_b, h_b, pb.norm, x_b, rb, hid, m.c.eps, xo4_b, true);
        try lp.attentionPostO(&m.K, L, q, e, &m.c, ra, part_a, m.amx);
        e.barrier();
        if (prev_b) |pb| {
            p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, pb.x2, p.tp_rank, p.tp, h_b, pb.norm, x_b, rb, hid, m.c.eps, xo4_b);
            e.barrier();
            prev_b = null;
        }
        const xs1_a = p.queueRsAg(ra, hid);
        p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs1_a[0], p.tp_rank, p.tp, part_a, ra, hid, true);

        // 2) Attention(B) overlaps Attention(A)'s RS+AG!
        try lp.attentionPreO(&m.K, L, s, q, e, &m.c, rb, pos0 + ra, tab_b, x_b, xh_b, m.amx);
        e.barrier();
        p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xs1_a[0], xs1_a[1], p.tp_rank, p.tp, part_a, h_a, post_w, x_a, ra, hid, m.c.eps, xo4_a, true);
        try lp.attentionPostO(&m.K, L, q, e, &m.c, rb, part_b, m.amx);
        e.barrier();
        p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, xs1_a[1], p.tp_rank, p.tp, h_a, post_w, x_a, ra, hid, m.c.eps, xo4_a);
        e.barrier();
        const xs1_b = p.queueRsAg(rb, hid);
        p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs1_b[0], p.tp_rank, p.tp, part_b, rb, hid, true);

        // 3) MLP(A) overlaps Attention(B)'s RS+AG!
        const sh_a = try runMlpGu(m, L, s, q, e, ra, x_a, xh_a, atomic_down);
        e.barrier();
        p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xs1_b[0], xs1_b[1], p.tp_rank, p.tp, part_b, h_b, post_w, x_b, rb, hid, m.c.eps, xo4_b, true);
        try runMlpDown(m, L, q, e, ra, x_a, xh_a, part_a, atomic_down, sh_a);
        e.barrier();
        p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, xs1_b[1], p.tp_rank, p.tp, h_b, post_w, x_b, rb, hid, m.c.eps, xo4_b);
        e.barrier();
        const xs2_a = p.queueRsAg(ra, hid);
        p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs2_a[0], p.tp_rank, p.tp, part_a, ra, hid, true);

        // 4) MLP(B) overlaps MLP(A)'s RS+AG!
        const sh_b = try runMlpGu(m, L, s, q, e, rb, x_b, xh_b, atomic_down);
        e.barrier();
        p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xs2_a[0], xs2_a[1], p.tp_rank, p.tp, part_a, h_a, next_w, x_a, ra, hid, m.c.eps, xo4_a, true);
        try runMlpDown(m, L, q, e, rb, x_b, xh_b, part_b, atomic_down, sh_b);
        e.barrier();
        p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, xs2_a[1], p.tp_rank, p.tp, h_a, next_w, x_a, ra, hid, m.c.eps, xo4_a);
        e.barrier();

        const lid = m.c.layer0 + @as(u32, @intCast(i));
        const need_flush = (i + 1 == m.layers.len) or (@TypeOf(df2) != @TypeOf(null) and if (df2) |d| d.tapIndex(lid) != null else false);
        const xs2_b = p.queueRsAg(rb, hid);
        if (need_flush) {
            p.pipes.encodeAddRmsRsAg(e, p.wbuf, p.l, xs2_b[0], xs2_b[1], p.tp_rank, p.tp, part_b, h_b, next_w, x_b, rb, hid, m.c.eps, xo4_b);
            e.barrier();
            if (@TypeOf(df2) != @TypeOf(null)) if (df2) |d| {
                d.tap(enc.*, lid, h_a, rows);
                if (lid == d.c.taps[d.c.taps.len - 1]) ane_wait = d.startAneFc(queue, cb, enc, dispatch, rows);
            };
        } else {
            p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs2_b[0], p.tp_rank, p.tp, part_b, rb, hid, true);
            prev_b = .{ .x1 = xs2_b[0], .x2 = xs2_b[1], .norm = next_w };
        }
    }
    if (!m.c.isLastStage()) {
        p.pipeSend(enc.*, h_a, rows, hid);
        enc.barrier();
    }
    return ane_wait;
}
