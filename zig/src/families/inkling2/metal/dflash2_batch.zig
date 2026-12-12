//! Batched DFlash 2 block encoding and absorb projection helpers for multi-stream Metal drafting.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const ck = @import("../../../core/checkpoint_metal.zig");
const Model = @import("model.zig").Model;
const projection = @import("forward_projection.zig");
const w = @import("dflash2_weights.zig");
const k = @import("dflash2_kernels.zig");
const state = @import("dflash2_state.zig");
const probs = @import("dflash2_probs.zig");
const df2_tree = @import("../dflash2_tree.zig");

const Ref = k.Ref;

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}

pub const BlockItem = struct {
    lane: *state.Lane,
    pending: u32,
    anchor: u64,
    depth: usize,
    sampling: ?lanes.Sampling = null,
};

pub const Context = struct {
    target: *const Model,
    loaded: *const w.Loaded,
    pipelines: *const k.Pipelines,
    scratch: *const state.Scratch,
    use_embed_norm: bool,
    gumbel_couple: bool = df2_tree.default_gumbel_couple,
    gumbel_alpha: f32 = df2_tree.default_gumbel_alpha,
};

fn proj(ctx: Context, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    projection.encodeProjection(mtl.ComputeEncoder, ctx.target, e, weight, input, out, rows);
}

pub fn absorbRows(ctx: Context, e: mtl.ComputeEncoder, lane: *const state.Lane, taps: Ref, start: u64, rows: usize) void {
    const c = &ctx.loaded.config;
    const s = ctx.scratch;
    proj(ctx, e, ctx.loaded.weights.fc, taps, at(s.fcx, 0), rows);
    k.norm16(ctx.pipelines, e, at(s.fcx, 0), r(ctx.loaded.weights.hidden_norm), at(s.hctx, 0), .{
        .rows = @intCast(rows),
        .width = c.hidden,
        .eps = c.eps,
        .add = 0,
    });
    for (ctx.loaded.weights.layers, 0..) |layer, i| {
        proj(ctx, e, layer.k_proj, at(s.hctx, 0), at(s.ck, 0), rows);
        proj(ctx, e, layer.v_proj, at(s.hctx, 0), at(s.cv, 0), rows);
        k.ctxKv(ctx.pipelines, e, at(s.ck, 0), at(s.cv, 0), r(layer.k_norm), at(lane.k[i], 0), at(lane.v[i], 0), .{
            .rows = @intCast(rows),
            .pos0 = @intCast(start),
            .ring = @intCast(w.ring_size),
            .eps = c.eps,
            .theta = c.theta,
        });
    }
}

/// Encode 1..max_batch streams' DFlash2 draft blocks in one compute pass, reading every weight matrix once.
pub fn encodeBlocks(ctx: Context, e: mtl.ComputeEncoder, batch: []const BlockItem) void {
    std.debug.assert(batch.len > 0 and batch.len <= state.max_batch);
    const c = &ctx.loaded.config;
    const s = ctx.scratch;
    const n = w.block_size;
    const k_streams = batch.len;
    const total_rows = k_streams * n;
    const ids = s.ids.slice(u32, total_rows);
    const seqs = s.seq.slice(u32, total_rows);
    for (batch, 0..) |item, b| {
        ids[b * n] = item.pending;
        for (1..n) |j| ids[b * n + j] = c.mask;
        seqs[b * n] = item.pending;
    }
    k.embed(ctx.pipelines, e, at(s.ids, 0), r(ctx.target.weights.embed.bf16), r(ctx.target.weights.embed_norm), at(s.resid, 0), .{
        .rows = @intCast(total_rows),
        .width = c.hidden,
        .use_norm = @intFromBool(ctx.use_embed_norm),
        .eps = c.eps,
    });
    var attend_args: [state.max_batch]k.AttendArgs = undefined;
    for (batch, 0..) |item, b| {
        const lo = @max(item.lane.from, (item.anchor + 1) -| c.window);
        const retained: u32 = @intCast(item.anchor - lo);
        const keys: u32 = retained + @as(u32, n);
        const chunks: u32 = (keys + 127) / 128;
        attend_args[b] = .{
            .rows = n,
            .anchor = @intCast(item.anchor),
            .from = @intCast(item.lane.from),
            .lo = @intCast(lo),
            .retained = retained,
            .keys = keys,
            .window = c.window,
            .ring = @intCast(w.ring_size),
            .chunks = chunks,
            .scale = 1.0 / @sqrt(128.0),
        };
    }
    const q_block_bytes = n * w.query_width * 2;
    const kv_block_bytes = n * w.kv_width * 2;
    for (ctx.loaded.weights.layers, 0..) |layer, i| {
        k.norm(ctx.pipelines, e, at(s.resid, 0), at(s.yc, 0), r(layer.in_norm), at(s.x, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .eps = c.eps, .add = @intFromBool(i > 0) });
        proj(ctx, e, layer.attn_conv.proj, at(s.x, 0), at(s.dyn, 0), total_rows);
        k.conv(ctx.pipelines, e, at(s.x, 0), at(s.dyn, 0), r(layer.attn_conv.base), at(s.xc, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 0 });
        proj(ctx, e, layer.q_proj, at(s.xc, 0), at(s.q_raw, 0), total_rows);
        proj(ctx, e, layer.k_proj, at(s.xc, 0), at(s.k_raw, 0), total_rows);
        proj(ctx, e, layer.v_proj, at(s.xc, 0), at(s.v_raw, 0), total_rows);
        for (batch, 0..) |item, b| {
            const q_off = b * q_block_bytes;
            const kv_off = b * kv_block_bytes;
            k.blockQkv(ctx.pipelines, e, at(s.q_raw, q_off), at(s.k_raw, kv_off), at(s.v_raw, kv_off), r(layer.q_norm), r(layer.k_norm), at(s.q, q_off), at(s.kb, kv_off), at(s.vb, kv_off), .{ .rows = n, .block = n, .pos0 = @intCast(item.anchor), .eps = c.eps, .theta = c.theta });
            k.attend(ctx.pipelines, e, at(s.q, q_off), at(s.kb, kv_off), at(s.vb, kv_off), at(item.lane.k[i], 0), at(item.lane.v[i], 0), at(s.part, 0), at(s.attn, q_off), attend_args[b]);
        }
        proj(ctx, e, layer.o_proj, at(s.attn, 0), at(s.y, 0), total_rows);
        k.conv(ctx.pipelines, e, at(s.y, 0), at(s.dyn, 0), r(layer.attn_conv.base), at(s.yc, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 1 });
        k.norm(ctx.pipelines, e, at(s.resid, 0), at(s.yc, 0), r(layer.post_norm), at(s.x, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .eps = c.eps, .add = 1 });
        proj(ctx, e, layer.mlp_conv.proj, at(s.x, 0), at(s.dyn, 0), total_rows);
        k.conv(ctx.pipelines, e, at(s.x, 0), at(s.dyn, 0), r(layer.mlp_conv.base), at(s.xc, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 0 });
        proj(ctx, e, layer.gate_proj, at(s.xc, 0), at(s.gate, 0), total_rows);
        proj(ctx, e, layer.up_proj, at(s.xc, 0), at(s.up, 0), total_rows);
        k.siluMul(ctx.pipelines, e, at(s.gate, 0), at(s.up, 0), at(s.act, 0), @intCast(total_rows * w.intermediate));
        proj(ctx, e, layer.down_proj, at(s.act, 0), at(s.y, 0), total_rows);
        k.conv(ctx.pipelines, e, at(s.y, 0), at(s.dyn, 0), r(layer.mlp_conv.base), at(s.yc, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .block = n, .groups = w.conv_groups, .side = 1 });
    }
    k.norm(ctx.pipelines, e, at(s.resid, 0), at(s.yc, 0), r(ctx.loaded.weights.norm), at(s.x, 0), .{ .rows = @intCast(total_rows), .width = c.hidden, .eps = c.eps, .add = 1 });
    const draft_rows = n - 1;
    if (k_streams == 1) {
        const x_draft = at(s.x, w.hidden * 2);
        proj(ctx, e, ctx.target.weights.unembed.bf16, x_draft, at(s.logits, 0), draft_rows);
        proj(ctx, e, ctx.loaded.weights.hidden_proj, x_draft, at(s.hid, 0), draft_rows);
        k.topk16(ctx.pipelines, e, at(s.logits, 0), at(s.tval, 0), at(s.tid, 0), .{ .rows = draft_rows, .vocab = w.valid_vocab, .k = c.top_k, .stride = w.padded_vocab });
        encodeWalk(ctx, e, batch[0], at(s.tval, 0), at(s.tid, 0), at(s.hid, 0), at(s.seq, 0), draft_rows);
    } else {
        proj(ctx, e, ctx.target.weights.unembed.bf16, at(s.x, 0), at(s.logits, 0), total_rows);
        proj(ctx, e, ctx.loaded.weights.hidden_proj, at(s.x, 0), at(s.hid, 0), total_rows);
        for (batch, 0..) |item, b| {
            const logits_off = (b * n + 1) * w.padded_vocab * 2;
            const hid_off = (b * n + 1) * w.rank * 2;
            const top_off = b * draft_rows * w.top_k * 4;
            const seq_off = b * n * 4;
            k.topk16(ctx.pipelines, e, at(s.logits, logits_off), at(s.tval, top_off), at(s.tid, top_off), .{ .rows = draft_rows, .vocab = w.valid_vocab, .k = c.top_k, .stride = w.padded_vocab });
            encodeWalk(ctx, e, item, at(s.tval, top_off), at(s.tid, top_off), at(s.hid, hid_off), at(s.seq, seq_off), draft_rows);
        }
    }
}

fn encodeWalk(ctx: Context, e: mtl.ComputeEncoder, item: BlockItem, tval: Ref, tid: Ref, hid: Ref, seq: Ref, draft_rows: u32) void {
    const c = &ctx.loaded.config;
    const active_samp: ?lanes.Sampling = if (ctx.gumbel_couple) (if (item.sampling) |sp| (if (sp.temperature > 0) sp else null) else null) else null;
    if (active_samp) |sp| {
        const rule = lanes.gpu_rule.rule(sp);
        const halves = rule.seedHalves();
        k.walkSample(ctx.pipelines, e, tval, tid, hid, r(ctx.loaded.weights.pred_cb), r(ctx.loaded.weights.succ_cb), seq, .{
            .slots = draft_rows,
            .rank = c.rank,
            .top = c.top_k,
            .vocab = w.valid_vocab,
            .pos0 = @intCast(item.anchor + 1),
            .seed_lo = halves[0],
            .seed_hi = halves[1],
            .top_k = rule.top_k,
            .inv_t = rule.inv_t,
            .top_p = rule.top_p,
            .min_log = rule.min_log,
            .softcap = c.softcap,
            .alpha = ctx.gumbel_alpha,
        });
    } else {
        k.walk(ctx.pipelines, e, tval, tid, hid, r(ctx.loaded.weights.pred_cb), r(ctx.loaded.weights.succ_cb), seq, .{
            .slots = draft_rows,
            .rank = c.rank,
            .top = c.top_k,
            .vocab = w.valid_vocab,
            .softcap = c.softcap,
        });
    }
}

pub fn finishBatch(
    loaded: *const w.Loaded,
    s: *const state.Scratch,
    batch: []const BlockItem,
    pred_raw: [*]const u8,
    succ_raw: [*]const u8,
    have_cb: bool,
    gumbel_couple: bool,
    gumbel_alpha: f32,
) !void {
    const n = w.block_size;
    const slots = n - 1;
    const take = batch.len;
    const c = &loaded.config;
    const seq_all = s.seq.slice(u32, take * n);
    const tval_all = s.tval.slice(f32, take * slots * w.top_k);
    const tid_all = s.tid.slice(u32, take * slots * w.top_k);
    const hid_all = s.hid.slice(u16, (if (take == 1) slots else take * n) * w.rank);
    for (batch, 0..) |item, b| {
        const seq = seq_all[b * n ..][0..n];
        for (seq[1..][0..item.depth], item.lane.held[0..item.depth]) |tok, *dst| {
            if (tok >= w.valid_vocab) return error.DraftNonfinite;
            dst.* = tok;
        }
        const sampled = if (item.sampling) |sp| sp.temperature > 0 else false;
        item.lane.sampled = sampled;
        item.lane.verified_drafts = 0;
        item.lane.probs_valid = false;
        if (have_cb) {
            const pred_cb: [*]align(1) const u16 = @ptrCast(pred_raw + loaded.weights.pred_cb.offset);
            const succ_cb: [*]align(1) const u16 = @ptrCast(succ_raw + loaded.weights.succ_cb.offset);
            const top_base = b * slots * w.top_k;
            const hid_base = if (take == 1) 0 else (b * n + 1) * w.rank;
            if (sampled) {
                const rule = lanes.gpu_rule.rule(item.sampling.?);
                const gctx: df2_tree.GumbelCtx = .{
                    .seed = rule.seed,
                    .pos0 = @intCast(item.anchor + 1),
                    .inv_t = rule.inv_t,
                    .top_p = rule.top_p,
                    .min_log = rule.min_log,
                    .top_k = rule.top_k,
                    .alpha = gumbel_alpha,
                };
                probs.computeCoupledSlotProbs(
                    tval_all[top_base..][0 .. slots * w.top_k],
                    tid_all[top_base..][0 .. slots * w.top_k],
                    hid_all[hid_base..][0 .. slots * w.rank],
                    pred_cb,
                    succ_cb,
                    seq,
                    item.depth,
                    c.rank,
                    c.top_k,
                    w.valid_vocab,
                    c.softcap,
                    gctx,
                    gumbel_couple,
                    item.lane.raw_probs[0..item.depth],
                );
                for (0..item.depth) |e_idx| item.lane.probs[e_idx] = item.lane.calib.estProb(item.lane.raw_probs[e_idx], e_idx);
            } else {
                probs.computeSlotProbs(
                    tval_all[top_base..][0 .. slots * w.top_k],
                    tid_all[top_base..][0 .. slots * w.top_k],
                    hid_all[hid_base..][0 .. slots * w.rank],
                    pred_cb,
                    succ_cb,
                    seq,
                    item.depth,
                    c.rank,
                    c.top_k,
                    w.valid_vocab,
                    c.softcap,
                    item.lane.probs[0..item.depth],
                );
            }
            item.lane.probs_valid = true;
        }
        item.lane.held_len = @intCast(item.depth);
    }
}
