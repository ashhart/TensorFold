//! DFlash 2 Metal projection, multi-stream context-absorb, and candidate-block forward encoding.
const lanes = @import("lanes");
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const fwd = @import("forward.zig");
const w = @import("dflash2_weights.zig");
const k = @import("dflash2_kernels.zig");
const prepared = @import("dflash2_prepared.zig");
const q4 = @import("draft_head_q4.zig");
const st = @import("dflash2_state.zig");
const dflash2 = @import("dflash2.zig");

const Drafter = dflash2.Drafter;
const Ref = k.Ref;

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}

pub fn encoderMode(d: *const Drafter) mtl.DispatchType {
    return if (d.fast != null) .concurrent else .serial;
}

pub fn sync(d: *const Drafter, e: mtl.ComputeEncoder) void {
    if (d.fast != null) e.barrier();
}

const ProjOut = struct { linear: w.Linear, output: Ref };

fn project(d: *const Drafter, e: mtl.ComputeEncoder, linear: w.Linear, input: Ref, output: Ref, rows: usize) !void {
    if (d.loaded.copies) |*copies| {
        if (d.fast != null) return copies.encodeProject(e, linear.key, linear.n, linear.k, input, output, rows);
        return copies.project(e, linear.key, linear.n, linear.k, input, output, rows);
    }
    const weight = linear.bf16 orelse return error.DraftPreparationUnqualified;
    if (d.fast) |*fast| {
        fast.dispatch(d.target, e, weight, input, output, rows, false);
    } else {
        fwd.dense(d.target, e, weight, input, output, rows);
    }
}

fn projectGroup(d: *const Drafter, e: mtl.ComputeEncoder, input: Ref, rows: usize, outs: []const ProjOut) !void {
    if (d.fast == null) {
        for (outs) |item| try project(d, e, item.linear, input, item.output, rows);
        return;
    }
    if (d.loaded.copies) |*copies| {
        var group: [3]prepared.Copies.GroupItem = undefined;
        std.debug.assert(outs.len > 0 and outs.len <= group.len);
        const k_dim = outs[0].linear.k;
        for (outs, 0..) |item, i| {
            std.debug.assert(item.linear.k == k_dim);
            group[i] = .{ .key = item.linear.key, .n = item.linear.n, .output = item.output };
        }
        return copies.encodeProjectGroup(e, k_dim, input, group[0..outs.len], rows);
    }
    for (outs) |item| try project(d, e, item.linear, input, item.output, rows);
}

pub fn absorbBatch(d: *Drafter, e: mtl.ComputeEncoder, taps: Ref, segs: []const st.AbsorbSeg, total_rows: usize) !void {
    const c = &d.loaded.config;
    const s = &d.scratch;
    try project(d, e, d.loaded.weights.fc, taps, at(s.fcx, 0), total_rows);
    sync(d, e);
    k.norm16(&d.pipelines, e, at(s.fcx, 0), r(d.loaded.weights.hidden_norm), at(s.hctx, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .eps = c.eps, .add = 0 });
    sync(d, e);
    var ctx_segs: [dflash2.max_batch_streams]k.CtxSeg = undefined;
    var row_off: u32 = 0;
    for (segs, 0..) |seg, bi| {
        ctx_segs[bi] = .{ .row0 = row_off, .rows = @intCast(seg.rows), .pos0 = @intCast(seg.pos0) };
        row_off += @intCast(seg.rows);
    }
    const ctx_args: k.CtxArgs = .{ .rows = @intCast(total_rows), .segs = @intCast(segs.len), .ring = @intCast(w.ring_size), .eps = c.eps, .theta = c.theta };
    for (d.loaded.weights.layers, 0..) |layer, i| {
        try projectGroup(d, e, at(s.hctx, 0), total_rows, &.{
            .{ .linear = layer.k_proj, .output = at(s.ck, 0) },
            .{ .linear = layer.v_proj, .output = at(s.cv, 0) },
        });
        sync(d, e);
        var rings: [dflash2.max_batch_streams]k.Ring = undefined;
        for (segs, 0..) |seg, bi| rings[bi] = .{ .k = at(seg.lane.k[i], 0), .v = at(seg.lane.v[i], 0) };
        k.ctxKv(&d.pipelines, e, at(s.ck, 0), at(s.cv, 0), r(layer.k_norm), rings[0..segs.len], ctx_args, ctx_segs[0..segs.len]);
        if (i + 1 < d.loaded.weights.layers.len) sync(d, e);
    }
}

pub fn encodeBlocks(d: *Drafter, e: mtl.ComputeEncoder, blocks: []const st.Block) !void {
    std.debug.assert(blocks.len > 0 and blocks.len <= d.max_batch);
    const c = &d.loaded.config;
    const s = &d.scratch;
    const n = w.block_size;
    const rows = blocks.len * n;
    const ids = s.ids.slice(u32, rows);
    const seq = s.seq.slice(u32, rows);
    for (blocks, 0..) |blk, bi| {
        const row0 = bi * n;
        ids[row0] = blk.pending;
        @memset(ids[row0 + 1 ..][0 .. n - 1], c.mask);
        seq[row0] = blk.pending;
    }
    k.embed(&d.pipelines, e, at(s.ids, 0), r(d.target.weights.embed.bf16), r(d.target.weights.embed_norm), at(s.resid, 0), .{
        .rows = @intCast(rows),
        .width = c.hidden,
        .use_norm = @intFromBool(d.use_embed_norm),
        .eps = c.eps,
    });
    sync(d, e);
    var block_qkv_args: k.BlockQkvArgs = .{ .rows = @intCast(rows), .block = @intCast(n), .eps = c.eps, .theta = c.theta, .pos0 = @splat(0) };
    var streams: [dflash2.max_batch_streams]k.AttendStream = @splat(.{ .anchor = 0, .from = 0, .lo = 0, .retained = 0, .keys = 0, .chunks = 0 });
    var max_stream_chunks: u32 = 1;
    for (blocks, 0..) |blk, bi| {
        block_qkv_args.pos0[bi] = @intCast(blk.anchor);
        const lo = @max(blk.lane.from, (blk.anchor + 1) -| c.window);
        const retained: u32 = @intCast(blk.anchor - lo);
        const keys: u32 = retained + @as(u32, n);
        const chunks: u32 = (keys + 127) / 128;
        max_stream_chunks = @max(max_stream_chunks, chunks);
        streams[bi] = .{
            .anchor = @intCast(blk.anchor),
            .from = @intCast(blk.lane.from),
            .lo = @intCast(lo),
            .retained = retained,
            .keys = keys,
            .chunks = chunks,
        };
    }
    const attend_args: k.AttendArgs = .{ .rows = @intCast(rows), .block = @intCast(n), .window = c.window, .ring = @intCast(w.ring_size), .max_chunks = max_stream_chunks, .scale = 1.0 / @sqrt(128.0) };
    for (d.loaded.weights.layers, 0..) |layer, i| {
        k.norm(&d.pipelines, e, at(s.resid, 0), at(s.yc, 0), r(layer.in_norm), at(s.x, 0), .{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = @intFromBool(i > 0) });
        sync(d, e);
        try project(d, e, layer.attn_conv.proj, at(s.x, 0), at(s.dyn, 0), rows);
        sync(d, e);
        k.conv(&d.pipelines, e, at(s.x, 0), at(s.dyn, 0), r(layer.attn_conv.base), at(s.xc, 0), .{ .rows = @intCast(rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 0 });
        sync(d, e);
        try projectGroup(d, e, at(s.xc, 0), rows, &.{
            .{ .linear = layer.q_proj, .output = at(s.q_raw, 0) },
            .{ .linear = layer.k_proj, .output = at(s.k_raw, 0) },
            .{ .linear = layer.v_proj, .output = at(s.v_raw, 0) },
        });
        sync(d, e);
        k.blockQkv(&d.pipelines, e, at(s.q_raw, 0), at(s.k_raw, 0), at(s.v_raw, 0), r(layer.q_norm), r(layer.k_norm), at(s.q, 0), at(s.kb, 0), at(s.vb, 0), block_qkv_args);
        sync(d, e);
        var rings: [dflash2.max_batch_streams]k.Ring = undefined;
        for (blocks, 0..) |blk, bi| rings[bi] = .{ .k = at(blk.lane.k[i], 0), .v = at(blk.lane.v[i], 0) };
        k.attendPart(&d.pipelines, e, at(s.q, 0), at(s.kb, 0), at(s.vb, 0), rings[0..blocks.len], at(s.part, 0), attend_args, streams[0..blocks.len]);
        sync(d, e);
        k.attendMerge(&d.pipelines, e, at(s.part, 0), at(s.attn, 0), attend_args, streams[0..blocks.len]);
        sync(d, e);
        try project(d, e, layer.o_proj, at(s.attn, 0), at(s.y, 0), rows);
        sync(d, e);
        k.conv(&d.pipelines, e, at(s.y, 0), at(s.dyn, 0), r(layer.attn_conv.base), at(s.yc, 0), .{ .rows = @intCast(rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 1 });
        sync(d, e);
        k.norm(&d.pipelines, e, at(s.resid, 0), at(s.yc, 0), r(layer.post_norm), at(s.x, 0), .{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 1 });
        sync(d, e);
        try project(d, e, layer.mlp_conv.proj, at(s.x, 0), at(s.dyn, 0), rows);
        sync(d, e);
        k.conv(&d.pipelines, e, at(s.x, 0), at(s.dyn, 0), r(layer.mlp_conv.base), at(s.xc, 0), .{ .rows = @intCast(rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 0 });
        sync(d, e);
        try projectGroup(d, e, at(s.xc, 0), rows, &.{
            .{ .linear = layer.gate_proj, .output = at(s.gate, 0) },
            .{ .linear = layer.up_proj, .output = at(s.up, 0) },
        });
        sync(d, e);
        k.siluMul(&d.pipelines, e, at(s.gate, 0), at(s.up, 0), at(s.act, 0), @intCast(rows * w.intermediate));
        sync(d, e);
        try project(d, e, layer.down_proj, at(s.act, 0), at(s.y, 0), rows);
        sync(d, e);
        k.conv(&d.pipelines, e, at(s.y, 0), at(s.dyn, 0), r(layer.mlp_conv.base), at(s.yc, 0), .{ .rows = @intCast(rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 1 });
        sync(d, e);
    }
    k.norm(&d.pipelines, e, at(s.resid, 0), at(s.yc, 0), r(d.loaded.weights.norm), at(s.x, 0), .{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 1 });
    sync(d, e);
    const logits_stride: u32 = if (d.fast) |*fast| blk: {
        try project(d, e, d.loaded.weights.hidden_proj, at(s.x, 0), at(s.hid, 0), rows);
        if (d.loaded.draft_head_q4) |*head| {
            std.debug.assert(head.n >= w.valid_vocab and head.n <= w.padded_vocab);
            q4.encodeBatchHead(fast.head_q4, e, head, at(s.x, 0), at(s.logits, 0), @intCast(rows), false);
            break :blk head.n;
        }
        fast.dispatch(d.target, e, d.target.weights.unembed.bf16, at(s.x, 0), at(s.logits, 0), rows, true);
        break :blk @intCast(w.padded_vocab);
    } else blk: {
        fwd.dense(d.target, e, d.target.weights.unembed.bf16, at(s.x, 0), at(s.logits, 0), rows);
        try project(d, e, d.loaded.weights.hidden_proj, at(s.x, 0), at(s.hid, 0), rows);
        break :blk @intCast(w.padded_vocab);
    };
    sync(d, e);
    k.topk16(&d.pipelines, e, at(s.logits, 0), at(s.tval, 0), at(s.tid, 0), .{ .rows = @intCast(rows), .vocab = w.valid_vocab, .k = c.top_k, .stride = logits_stride });
    sync(d, e);
    for (blocks) |block| {
        if (d.gumbel_couple and block.sampling != null and block.sampling.?.temperature > 0) break;
    } else {
        k.walk(&d.pipelines, e, at(s.tval, 0), at(s.tid, 0), at(s.hid, 0), r(d.loaded.weights.pred_cb), r(d.loaded.weights.succ_cb), at(s.seq, 0), .{ .slots = n - 1, .rank = c.rank, .top = c.top_k, .vocab = w.valid_vocab, .stride = n, .row0 = 1, .softcap = c.softcap }, @intCast(blocks.len));
        return;
    }
    for (blocks, 0..) |block, i| {
        const row = i * n + 1;
        const vals = at(s.tval, row * w.top_k * 4);
        const top_ids = at(s.tid, row * w.top_k * 4);
        const hid = at(s.hid, row * w.rank * 2);
        const stream_seq = at(s.seq, i * n * 4);
        if (d.gumbel_couple and block.sampling != null and block.sampling.?.temperature > 0) {
            const rule = lanes.gpu_rule.rule(block.sampling.?);
            const halves = rule.seedHalves();
            k.walkSample(&d.pipelines, e, vals, top_ids, hid, r(d.loaded.weights.pred_cb), r(d.loaded.weights.succ_cb), stream_seq, .{
                .slots = n - 1,
                .rank = c.rank,
                .top = c.top_k,
                .vocab = w.valid_vocab,
                .pos0 = @intCast(block.anchor + 1),
                .seed_lo = halves[0],
                .seed_hi = halves[1],
                .top_k = rule.top_k,
                .inv_t = rule.inv_t,
                .top_p = rule.top_p,
                .min_log = rule.min_log,
                .softcap = c.softcap,
                .alpha = d.gumbel_alpha,
            });
        } else {
            k.walk(&d.pipelines, e, vals, top_ids, hid, r(d.loaded.weights.pred_cb), r(d.loaded.weights.succ_cb), stream_seq, .{
                .slots = n - 1,
                .rank = c.rank,
                .top = c.top_k,
                .vocab = w.valid_vocab,
                .stride = n - 1,
                .row0 = 0,
                .softcap = c.softcap,
            }, 1);
        }
    }
}
