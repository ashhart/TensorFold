//! NemoChonk DFlash2 Metal 4 forward pass: Warp-Specialized LBF11 NAX + inline Xp + pipelined absorb+block.
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const cfg = @import("dflash2_config.zig");
const dw = @import("dflash2_weights.zig");
const dk = @import("dflash2_kernels.zig");
const st = @import("dflash2_state.zig");
const sioq_k = @import("sioq.zig");

const Ref = kernels.Ref;

pub const RunCtx = struct {
    k: *const kernels.Kernels,
    target: *const weights.Model,
    config: *const cfg.Config,
    weights: *const dw.Weights,
    pipes: *const dk.Pipelines,
    scratch: *const st.Scratch,
    sioq_sc: ?*const sioq_k.Scratch = null,
    use_shortlist: bool,
    prefer_lbf11_nax: bool = true,
    shortlist_vocab: u32 = 65536,
    tree_mode: bool = true,
    max_tree_nodes: u32 = 15,
    root_branch: u32 = 8,
    deep_branch: u32 = 4,
    min_prob: f32 = 0.01,
};

pub const AbsorbOp = struct { taps: Ref, start: u64, rows: u32 };

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}
fn sync(e: mtl.ComputeEncoder) void {
    layer.sync(e);
}

fn emitAbsorbFc(ctx: RunCtx, e: mtl.ComputeEncoder, op: AbsorbOp) void {
    const c = ctx.config;
    const w = ctx.weights;
    const s = ctx.scratch;
    if (op.rows <= 5) {
        dk.project(ctx.pipes, ctx.k, e, op.taps, w.fc, at(s.fcx, 0), op.rows, c.tapWidth(), c.hidden, true);
    } else if (ctx.prefer_lbf11_nax and op.rows <= 16 and ctx.pipes.ws8_p2_c1_rm != null and w.fc.lbf11 != null) {
        _ = dk.projectWvNax(ctx.pipes, e, op.taps, w.fc, null, null, at(s.fcx, 0), op.rows, c.tapWidth(), c.hidden, .ws8_rm, 1, false);
    } else {
        dk.project(ctx.pipes, ctx.k, e, op.taps, w.fc, at(s.fcx, 0), op.rows, c.tapWidth(), c.hidden, true);
    }
}

fn emitAbsorbKv(ctx: RunCtx, e: mtl.ComputeEncoder, op: AbsorbOp, i: usize) void {
    const c = ctx.config;
    const w = ctx.weights;
    const s = ctx.scratch;
    const kvw = c.kvWidth();
    const kv_layer_bytes = @as(usize, st.absorb_rows) * 2 * kvw * 2;
    const L = &w.layers[i];
    if (op.rows <= 5) {
        dk.project(ctx.pipes, ctx.k, e, at(s.hctx, 0), L.kv_fused, at(s.kv, i * kv_layer_bytes), op.rows, c.hidden, 2 * kvw, true);
    } else if (ctx.prefer_lbf11_nax and op.rows <= 16 and ctx.pipes.ws8_p2_c1_rm != null and L.kv_fused.lbf11 != null) {
        _ = dk.projectWvNax(ctx.pipes, e, at(s.hctx, 0), L.kv_fused, null, null, at(s.kv, i * kv_layer_bytes), op.rows, c.hidden, 2 * kvw, .ws8_rm, 1, false);
    } else {
        dk.project(ctx.pipes, ctx.k, e, at(s.hctx, 0), L.kv_fused, at(s.kv, i * kv_layer_bytes), op.rows, c.hidden, 2 * kvw, true);
    }
}

fn emitAbsorbPrep(ctx: RunCtx, e: mtl.ComputeEncoder, l: *const st.Lane, op: AbsorbOp, i: usize) void {
    const c = ctx.config;
    const w = ctx.weights;
    const s = ctx.scratch;
    const kvw = c.kvWidth();
    const kv_layer_bytes = @as(usize, st.absorb_rows) * 2 * kvw * 2;
    const L = &w.layers[i];
    dk.prep(ctx.pipes, e, at(s.kv, i * kv_layer_bytes), L.q_norm, L.k_norm, at(s.q, 0), at(l.k[i], 0), at(l.v[i], 0), at(s.sk_part, 0), .{
        .rows = op.rows,
        .heads = 0,
        .kv_heads = c.kv_heads,
        .pos0 = @intCast(op.start),
        .stride = 2 * kvw,
        .q_off = 0,
        .k_off = 0,
        .v_off = kvw,
        .ring = c.ring(i),
        .rope = @intFromBool(c.rope[i]),
        .eps = c.eps,
        .theta = c.theta,
    });
}

/// Absorb target tap rows (<= st.absorb_rows) into every draft layer KV ring.
pub fn absorbRows(ctx: RunCtx, e: mtl.ComputeEncoder, l: *const st.Lane, taps: Ref, start: u64, rows: u32) void {
    const c = ctx.config;
    const w = ctx.weights;
    const s = ctx.scratch;
    const op = AbsorbOp{ .taps = taps, .start = start, .rows = rows };
    emitAbsorbFc(ctx, e, op);
    sync(e);
    dk.norm16(ctx.pipes, e, at(s.fcx, 0), w.hidden_norm, at(s.hctx, 0), .{
        .rows = rows,
        .width = c.hidden,
        .eps = c.eps,
        .add = 0,
    });
    sync(e);
    for (0..c.layers) |i| emitAbsorbKv(ctx, e, op, i);
    sync(e);
    for (0..c.layers) |i| emitAbsorbPrep(ctx, e, l, op, i);
    sync(e);
}

/// Encode one 16-token parallel draft block (standalone, no concurrent absorb).
pub fn encodeBlock(ctx: RunCtx, e: mtl.ComputeEncoder, l: *const st.Lane, pending: u32, anchor: u64, inv_t: f32) void {
    encodeRoundImpl(ctx, e, l, null, pending, anchor, inv_t);
}

/// Pipelined absorb + block in ONE command buffer: overlaps fc/norm16/kv_fused/prep with L0 ops.
pub fn encodeRound(ctx: RunCtx, e: mtl.ComputeEncoder, l: *const st.Lane, op: AbsorbOp, pending: u32, anchor: u64, inv_t: f32) void {
    encodeRoundImpl(ctx, e, l, op, pending, anchor, inv_t);
}

fn encodeRoundImpl(
    ctx: RunCtx,
    e: mtl.ComputeEncoder,
    l: *const st.Lane,
    absorb: ?AbsorbOp,
    pending: u32,
    anchor: u64,
    inv_t: f32,
) void {
    const c = ctx.config;
    const w = ctx.weights;
    const s = ctx.scratch;
    const n = c.block;
    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const stride = qw + 2 * kvw;
    const fast = ctx.prefer_lbf11_nax and n == 16 and ctx.pipes.ws16_p4_c1_xp != null and w.layers[0].gate_up_fused.lbf11 != null;
    const wv_flag: u32 = @intFromBool(fast);

    const ids = s.ids.slice(u32, n);
    ids[0] = pending;
    @memset(ids[1..n], c.mask);
    s.seq.slice(u32, n)[0] = pending;

    // Wave 1: embed_norm (16 TGs) || absorb fc (disjoint buffers).
    dk.embedNorm(ctx.pipes, e, at(s.ids, 0), ctx.target.head.tok_emb, w.layers[0].in_norm, at(s.resid, 0), at(s.x, 0), at(s.x_wv, 0), .{
        .rows = n,
        .width = h,
        .eps = c.eps,
        .add = wv_flag,
    });
    if (absorb) |op| emitAbsorbFc(ctx, e, op);
    sync(e);

    const hi = anchor + n;
    for (0..c.layers) |i| {
        const L = &w.layers[i];
        var ac_ks: u32 = 1;
        if (fast) {
            ac_ks = dk.projectWvNax(ctx.pipes, e, at(s.x_wv, 0), L.attn_conv.proj, L.attn_conv.wave_esc, at(s.sk_part, 0), at(s.dyn, 0), n, h, c.dyn(), .n16_xp, 6, true);
        } else {
            dk.project(ctx.pipes, ctx.k, e, at(s.x, 0), L.attn_conv.proj, at(s.dyn, 0), n, h, c.dyn(), false);
        }
        if (absorb) |op| if (i == 0) {
            dk.norm16(ctx.pipes, e, at(s.fcx, 0), w.hidden_norm, at(s.hctx, 0), .{ .rows = op.rows, .width = h, .eps = c.eps, .add = 0 });
        };
        sync(e);

        // 96-TG fused conv(side=0): reduces sk_part -> s.dyn + writes Xp s.xc; overlaps all 5 absorb kv_fused on L0.
        dk.conv(ctx.pipes, e, at(s.x, 0), at(s.dyn, 0), L.attn_conv.base, at(s.xc, 0), at(s.sk_part, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 0,
            .taps = c.conv,
            .wv_out = wv_flag,
            .k_splits = ac_ks,
        });
        if (absorb) |op| if (i == 0) {
            for (0..c.layers) |j| emitAbsorbKv(ctx, e, op, j);
        };
        sync(e);

        var qkv_ks: u32 = 1;
        if (fast) {
            qkv_ks = dk.projectWvNax(ctx.pipes, e, at(s.xc, 0), L.qkv_fused, L.qkv_we, at(s.sk_part, 0), at(s.qkv, 0), n, h, stride, .ws16_xp, 3, true);
        } else {
            dk.project(ctx.pipes, ctx.k, e, at(s.xc, 0), L.qkv_fused, at(s.qkv, 0), n, h, stride, false);
        }
        if (absorb) |op| if (i == 0) {
            for (0..c.layers) |j| emitAbsorbPrep(ctx, e, l, op, j);
        };
        sync(e);

        dk.prep(ctx.pipes, e, at(s.qkv, 0), L.q_norm, L.k_norm, at(s.q, 0), at(l.k[i], 0), at(l.v[i], 0), at(s.sk_part, 0), .{
            .rows = n,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .pos0 = @intCast(anchor),
            .stride = stride,
            .q_off = 0,
            .k_off = qw,
            .v_off = qw + kvw,
            .ring = c.ring(i),
            .rope = @intFromBool(c.rope[i]),
            .eps = c.eps,
            .theta = c.theta,
            .k_splits = qkv_ks,
        });
        sync(e);

        const span = c.span(i);
        const lo = @max((anchor + 1) -| span, l.from);
        const first = lo / st.key_block;
        const blocks = (hi - 1) / st.key_block - first + 1;
        const va = dk.VecArgs{
            .rows = n,
            .pos0 = @intCast(anchor),
            .heads = c.heads,
            .groups = c.kv_heads,
            .blocks = @intCast(blocks),
            .chunk = st.key_block,
            .first = @intCast(first),
            .scale = 1.0 / @sqrt(@as(f32, cfg.head_dim)),
            .hi = @intCast(hi),
            .window = span,
            .ring = c.ring(i),
            .floor = @intCast(l.from),
            .wv_out = wv_flag,
        };
        dk.attend(ctx.pipes, e, at(s.q, 0), at(l.k[i], 0), at(l.v[i], 0), at(s.pm, 0), at(s.pl, 0), at(s.po, 0), at(s.attn, 0), va);
        sync(e);
        if (blocks > 1) {
            dk.attendMerge(ctx.pipes, e, at(s.pm, 0), at(s.pl, 0), at(s.po, 0), at(s.attn, 0), va);
            sync(e);
        }

        if (fast) {
            _ = dk.projectWvNax(ctx.pipes, e, at(s.attn, 0), L.o_proj, L.o_we, at(s.sk_part, 0), at(s.y, 0), n, qw, h, .n16_xp, 4, false);
        } else {
            dk.project(ctx.pipes, ctx.k, e, at(s.attn, 0), L.o_proj, at(s.y, 0), n, qw, h, false);
        }
        sync(e);
        dk.convAddNorm(ctx.pipes, e, at(s.resid, 0), at(s.y, 0), at(s.dyn, 0), L.attn_conv.base, L.post_norm, at(s.x, 0), at(s.x_wv, 0), at(s.sk_part, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 1,
            .taps = c.conv,
            .eps = c.eps,
            .wv_out = wv_flag,
            .k_splits = 1,
        });
        sync(e);

        var mc_ks: u32 = 1;
        if (fast) {
            mc_ks = dk.projectWvNax(ctx.pipes, e, at(s.x_wv, 0), L.mlp_conv.proj, L.mlp_conv.wave_esc, at(s.sk_part, 0), at(s.dyn, 0), n, h, c.dyn(), .n16_xp, 6, true);
        } else {
            dk.project(ctx.pipes, ctx.k, e, at(s.x, 0), L.mlp_conv.proj, at(s.dyn, 0), n, h, c.dyn(), false);
        }
        sync(e);
        dk.conv(ctx.pipes, e, at(s.x, 0), at(s.dyn, 0), L.mlp_conv.base, at(s.xc, 0), at(s.sk_part, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 0,
            .taps = c.conv,
            .wv_out = wv_flag,
            .k_splits = mc_ks,
        });
        sync(e);

        if (fast) {
            _ = dk.projectWvNax(ctx.pipes, e, at(s.xc, 0), L.gate_up_fused, null, null, at(s.gu, 0), n, h, 2 * c.ffn, .ws16_xp, 1, false);
        } else {
            dk.project(ctx.pipes, ctx.k, e, at(s.xc, 0), L.gate_up_fused, at(s.gu, 0), n, h, 2 * c.ffn, false);
        }
        sync(e);
        dk.silu(ctx.pipes, e, at(s.gu, 0), at(s.act, 0), .{ .rows = n, .width = c.ffn, .wv_out = wv_flag });
        sync(e);

        if (fast) {
            _ = dk.projectWvNax(ctx.pipes, e, at(s.act, 0), L.down_proj, L.down_we, at(s.sk_part, 0), at(s.y, 0), n, c.ffn, h, .ws16_xp, 8, false);
        } else {
            dk.project(ctx.pipes, ctx.k, e, at(s.act, 0), L.down_proj, at(s.y, 0), n, c.ffn, h, false);
        }
        sync(e);
        const next_nw = if (i + 1 < c.layers) w.layers[i + 1].in_norm else w.norm;
        const next_wv: u32 = if (i + 1 < c.layers) wv_flag else 0;
        dk.convAddNorm(ctx.pipes, e, at(s.resid, 0), at(s.y, 0), at(s.dyn, 0), L.mlp_conv.base, next_nw, at(s.x, 0), at(s.x_wv, 0), at(s.sk_part, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 1,
            .taps = c.conv,
            .eps = c.eps,
            .wv_out = next_wv,
            .k_splits = 1,
        });
        sync(e);
    }

    const slots = n - 1;
    const x_draft = at(s.x, @as(usize, h) * 2);
    var head_w = if (ctx.use_shortlist) ctx.target.head.draft_head else ctx.target.head.lm_head;
    if (ctx.use_shortlist and head_w.N > ctx.shortlist_vocab) head_w.N = ctx.shortlist_vocab;
    const head_v = head_w.N;
    const has_lut = ctx.use_shortlist and ctx.target.head.short_to_vocab != null;
    const lut_ref = if (has_lut) at(ctx.target.head.short_to_vocab.?, 0) else at(s.ids, 0);

    if (head_w.sioq) |mat| {
        const sq_sc = ctx.sioq_sc orelse @panic("nemochonk DFlash2: SIOQ scratch not initialized");
        sioq_k.encodeSioq(&ctx.k.sioq, sq_sc, e, sioq_k.sliceRows(mat, head_v), x_draft, at(s.logits, 0), false, .{
            .K = h,
            .N = head_v,
            .rows = slots,
            .x_stride = h,
            .y_stride = head_v,
        });
    } else if (head_w.lbf11 != null) {
        if (fast) {
            const hmode: dk.Mode = if (head_v <= 16384 and ctx.pipes.n16_4sg_rm != null) .n16_rm else .ws16_rm;
            _ = dk.projectWvNax(ctx.pipes, e, x_draft, head_w, null, null, at(s.logits, 0), slots, h, head_v, hmode, 1, false);
        } else {
            ctx.k.lbf11.dense(e, x_draft, head_w.lbf11.?, at(s.logits, 0), false, h, head_v, slots, h, head_v, 0.0, null);
        }
    } else {
        dk.project(ctx.pipes, ctx.k, e, x_draft, head_w, at(s.logits, 0), slots, h, head_v, false);
    }
    if (fast and w.hproj.lbf11 != null) {
        _ = dk.projectWvNax(ctx.pipes, e, x_draft, w.hproj, null, null, at(s.hid, 0), slots, h, c.rank, .ws8_rm, 1, false);
    } else {
        dk.project(ctx.pipes, ctx.k, e, x_draft, w.hproj, at(s.hid, 0), slots, h, c.rank, false);
    }
    sync(e);

    const ta = dk.TopkArgs{
        .rows = slots,
        .vocab = head_v,
        .k = c.top,
        .stride = head_v,
        .chunks = (head_v + 2047) / 2048,
        .has_lut = @intFromBool(has_lut),
    };
    dk.topk32Part(ctx.pipes, e, at(s.logits, 0), at(s.pval, 0), at(s.pid, 0), lut_ref, ta);
    sync(e);
    dk.topk32Join(ctx.pipes, e, at(s.pval, 0), at(s.pid, 0), at(s.tval, 0), at(s.tid, 0), ta);
    sync(e);
    if (ctx.tree_mode) {
        dk.treeWalk(ctx.pipes, e, at(s.tval, 0), at(s.tid, 0), at(s.hid, 0), w.pred_cb, w.succ_cb, at(s.seq, 0), at(s.probs, 0), at(s.tree_parents, 0), .{
            .slots = slots,
            .rank = c.rank,
            .top = c.top,
            .vocab = c.vocab,
            .max_nodes = @min(ctx.max_tree_nodes, slots),
            .root_branch = ctx.root_branch,
            .deep_branch = ctx.deep_branch,
            .softcap = c.softcap,
            .inv_t = inv_t,
            .min_prob = ctx.min_prob,
        });
    } else {
        dk.walk(ctx.pipes, e, at(s.tval, 0), at(s.tid, 0), at(s.hid, 0), w.pred_cb, w.succ_cb, at(s.seq, 0), at(s.probs, 0), .{
            .slots = slots,
            .rank = c.rank,
            .top = c.top,
            .vocab = c.vocab,
            .softcap = c.softcap,
            .inv_t = inv_t,
        });
    }
}
