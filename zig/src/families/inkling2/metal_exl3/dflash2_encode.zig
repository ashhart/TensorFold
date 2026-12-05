//! DFlash2 Metal block encoding, tree/Gumbel construction, attention and hold submission.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const Model = @import("model.zig").Model;
const plan = @import("../dflash2_plan.zig");
const df2_q8 = @import("dflash2_q8.zig");
const df2_fuse = @import("dflash2_fuse.zig");
const df2_tree = @import("../dflash2_tree.zig");
const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = @import("state.zig").Ref;
const df_base = @import("dflash2.zig");
const dfl = @import("dflash2_load.zig");
const Drafter = df_base.Drafter;
const Lane = df_base.Lane;
const HeldSlot = df_base.HeldSlot;
const Conv = dfl.Conv;
const B = dfl.B;
const b = dfl.b;
const bo = dfl.bo;
const t = dfl.t;
const A = dfl.A;
const batch = dfl.batch;
const max_block = dfl.max_block;
const now = df_base.now;
const at = Drafter.at;
const cast = Drafter.cast;
const failed = Drafter.failed;
const glue = Drafter.glue;
const threads = Drafter.threads;
const NArgs = Drafter.NArgs;
const PArgs = Drafter.PArgs;
const VArgs = Drafter.VArgs;
const MArgs = Drafter.MArgs;
const CArgs = Drafter.CArgs;

const Blk = Drafter.Blk;

/// x (n rows, the sublayer's normed input) through `conv`'s prepare: its coefficients into dyn, side 0 into xc.
pub fn convPrepare(d: *const Drafter, e: mtl.ComputeEncoder, conv: Conv, n: usize) void {
    const c = &d.config;
    d.project(e, conv.proj, at(d.buf("x"), 0), at(d.buf("dyn"), 0), n);
    threads(e, d.pipe(.conv), CArgs{ .rows = @intCast(n), .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .side = 0 }, &.{ b(d.buf("x")), b(d.buf("dyn")), t(conv.base), A, b(d.buf("xc")) }, .{ c.hidden, n, 1 });
}

/// A pass's block: the stream's lane, its pending token and the row before it.
pub fn activeSampling(d: *const Drafter, s: ?lanes.Sampling) ?lanes.Sampling {
    if (!d.gumbel_couple) return null;
    const v = s orelse return null;
    if (!std.math.isFinite(v.temperature) or v.temperature <= 0.0) return null;
    return v;
}

pub fn makeGumbelCtx(d: *const Drafter, samp: lanes.Sampling, pos0: u32) df2_tree.GumbelCtx {
    const rule = samp.gpuRule();
    return .{
        .seed = rule.seed,
        .pos0 = pos0,
        .inv_t = @as(f64, rule.inv_t),
        .top_p = @as(f64, rule.top_p),
        .min_log = @as(f64, rule.min_log),
        .top_k = rule.top_k,
        .alpha = @as(f64, d.gumbel_alpha),
    };
}

pub fn wantsTree(d: *const Drafter, hold_count: usize) bool {
    return d.tree_enabled and hold_count == 1 and d.lanes.count() == 1;
}

pub fn maxHoldDepth(d: *const Drafter, hold_count: usize) u32 {
    const base = d.config.block - 1;
    if (!d.wantsTree(hold_count)) return base;
    return @max(base, d.tree_budget - 1);
}

pub fn treeDraftBudget(d: *const Drafter, hold_count: usize, asked: u32, stream: *const Stream, coupled_sample: bool) u32 {
    const lone = hold_count == 1 and d.lanes.count() == 1;
    const lim = d.tree_budget - 1;
    if (lone and coupled_sample and d.floor != null) {
        const room: u32 = @intCast(@max(1, stream.draftRoom() - 1));
        return @min(lim, room);
    }
    return @min(asked, lim);
}

pub fn encodeEmbedQuant(d: *const Drafter, e: mtl.ComputeEncoder, ids_off: usize, rows: usize) void {
    const m = d.target;
    const q = m.embedQuant().?;
    std.debug.assert(d.config.hidden <= 2304);
    const A_q = extern struct { rows: u32, width: u32, eps: f32, mode: u32, halves: u32, codebook: u32, global: f32, pad: u32 = 0 };
    glue(e, d.pipe(.embed_quant), A_q{ .rows = @intCast(rows), .width = d.config.hidden, .eps = m.config.text.eps, .mode = q.mode, .halves = q.halves, .codebook = q.codebook, .global = q.global }, &.{ bo(d.buf("ids"), ids_off), t(m.weights.embed), .{ .buf = q.aux0.buf, .off = q.aux0.off }, .{ .buf = q.aux1.buf, .off = q.aux1.off }, t(m.weights.embed_norm), A, b(d.buf("resid")) }, .{ rows, 1, 1 }, .{ 256, 1, 1 });
}

pub fn encodeWalkQuantBatch(d: *const Drafter, e: mtl.ComputeEncoder, slots: []const df2_fuse.plan.WalkSampleSlot) void {
    const WqArgs = extern struct { n_blocks: u32, rank: u32, top: u32, vocab: u32, ustride: u32, softcap: f32, cb_mode: u32, scale_dtype: u32, scale_row_div: u32, pred_global: f32, succ_global: f32, pad: u32 = 0 };
    const ps = d.w.pred_scale orelse d.w.pred;
    const ss = d.w.succ_scale orelse d.w.succ;
    e.setPipeline(d.pipe(.walk_quant));
    e.setBuffer(d.buf("uv"), 0, 0);
    e.setBuffer(d.buf("ui"), 0, 1);
    e.setBuffer(d.buf("hid"), 0, 2);
    e.setBuffer(d.w.pred.buffer, d.w.pred.offset, 3);
    e.setBuffer(ps.buffer, ps.offset, 4);
    e.setBuffer(d.w.succ.buffer, d.w.succ.offset, 5);
    e.setBuffer(ss.buffer, ss.offset, 6);
    e.setBytes(std.mem.sliceAsBytes(slots), 7);
    e.setValue(WqArgs{ .n_blocks = @intCast(slots.len), .rank = d.config.rank, .top = d.config.top, .vocab = d.vocab, .ustride = 32, .softcap = d.config.selector_softcap, .cb_mode = d.w.cb_mode, .scale_dtype = d.w.cb_scale_dtype, .scale_row_div = d.w.cb_scale_row_div, .pred_global = d.w.pred_global, .succ_global = d.w.succ_global }, 8);
    e.setBuffer(d.buf("seq"), 0, 9);
    e.dispatchGroups(mtl.Size.of(slots.len, 1, 1), mtl.Size.of(d.config.rank, 1, 1));
}

pub fn encodeEdges(d: *const Drafter, e: mtl.ComputeEncoder, slots: []const df2_tree.EdgesSlot, use_softcap: bool) void {
    var max_slots: u32 = 0;
    for (slots) |sl| max_slots = @max(max_slots, sl.slots);
    if (slots.len == 0 or max_slots == 0) return;
    const k: u32 = @min(d.config.top, @as(u32, df2_tree.max_k));
    if (d.w.cb_mode != 0) {
        const EqArgs = extern struct { n_blocks: u32, rank: u32, k: u32, vocab: u32, ustride: u32, softcap: f32, cb_mode: u32, scale_dtype: u32, scale_row_div: u32, pred_global: f32, succ_global: f32, pad: u32 = 0 };
        const ps = d.w.pred_scale orelse d.w.pred;
        const ss = d.w.succ_scale orelse d.w.succ;
        e.setPipeline(d.pipe(.edges_quant));
        e.setBuffer(d.buf("seq"), 0, 0);
        e.setBuffer(d.buf("uv"), 0, 1);
        e.setBuffer(d.buf("ui"), 0, 2);
        e.setBuffer(d.buf("hid"), 0, 3);
        e.setBuffer(d.w.pred.buffer, d.w.pred.offset, 4);
        e.setBuffer(ps.buffer, ps.offset, 5);
        e.setBuffer(d.w.succ.buffer, d.w.succ.offset, 6);
        e.setBuffer(ss.buffer, ss.offset, 7);
        e.setBytes(std.mem.sliceAsBytes(slots), 8);
        e.setValue(EqArgs{ .n_blocks = @intCast(slots.len), .rank = d.config.rank, .k = k, .vocab = d.vocab, .ustride = 32, .softcap = if (use_softcap) d.config.selector_softcap else 0.0, .cb_mode = d.w.cb_mode, .scale_dtype = d.w.cb_scale_dtype, .scale_row_div = d.w.cb_scale_row_div, .pred_global = d.w.pred_global, .succ_global = d.w.succ_global }, 9);
        e.setBuffer(d.buf("probs"), 0, 10);
        e.dispatchGroups(mtl.Size.of(k, max_slots, slots.len), mtl.Size.of(32, 1, 1));
        return;
    }
    e.setPipeline(d.pipe(.edges));
    e.setBuffer(d.buf("seq"), 0, 0);
    e.setBuffer(d.buf("uv"), 0, 1);
    e.setBuffer(d.buf("ui"), 0, 2);
    e.setBuffer(d.buf("hid"), 0, 3);
    e.setBuffer(d.w.pred.buffer, d.w.pred.offset, 4);
    e.setBuffer(d.w.succ.buffer, d.w.succ.offset, 5);
    e.setBytes(std.mem.sliceAsBytes(slots), 6);
    e.setValue(df2_tree.EdgesArgs{ .n_blocks = @intCast(slots.len), .rank = d.config.rank, .k = k, .vocab = d.vocab, .ustride = 32, .softcap = if (use_softcap) d.config.selector_softcap else 0.0 }, 7);
    e.setBuffer(d.buf("probs"), 0, 8);
    e.dispatchGroups(mtl.Size.of(k, max_slots, slots.len), mtl.Size.of(32, 1, 1));
}

pub fn buildTreesFromPass(d: *Drafter, slots: []const HeldSlot) void {
    const k: usize = @min(d.config.top, @as(u32, df2_tree.max_k));
    const ui = d.buf("ui").slice(u32, batch.max_blocks * max_block * 32);
    const probs_all = d.buf("probs").slice(f32, batch.max_blocks * df2_tree.max_slots * df2_tree.max_k * df2_tree.max_k);
    for (slots, 0..) |st, bi| {
        const l = st.lane;
        l.tree_len = 0;
        if (st.tree_want == 0) continue;
        const cands = ui[st.pass_row * 32 ..];
        const probs = probs_all[bi * df2_tree.max_slots * k * k ..][0 .. df2_tree.max_slots * k * k];
        const built = if (st.sampling) |samp|
            df2_tree.buildCoupledTree(d.makeGumbelCtx(samp, st.pos0), cands, probs, &l.calib, st.depth, k, 32, st.tree_want, d.vocab)
        else
            df2_tree.buildAnchoredTree(l.held[0..st.depth], l.conf[0..st.depth], d.floor, cands, probs, &l.calib, st.depth, k, 32, st.tree_want, d.vocab);
        if (built.len == 0) continue;
        l.tree_len = @intCast(built.len);
        @memcpy(l.tree_tokens[0..built.len], built.tokens[0..built.len]);
        @memcpy(l.tree_parents[0..built.len], built.parents[0..built.len]);
        @memcpy(l.tree_depths[0..built.len], built.depths[0..built.len]);
        @memcpy(l.tree_q[0..built.len], built.node_q[0..built.len]);
        @memcpy(l.tree_p[0..built.len], built.node_p[0..built.len]);
    }
}

/// Each block [pending, mask x 7] at anchor.. through the drafter; seq at seqAt(slot_base + slot) holds drafts.
pub fn encodeBlocks(d: *const Drafter, e: mtl.ComputeEncoder, blocks: []const Blk, slot_base: usize) void {
    const c = &d.config;
    const m = d.target;
    const n: usize = c.block;
    const rows: usize = blocks.len * n;
    var pendings: [batch.max_blocks]u32 = undefined;
    for (blocks, 0..) |k, s| pendings[s] = k.pending;
    const ids_off = batch.row(slot_base, n);
    batch.fillIds(d.buf("ids").slice(u32, batch.max_slots * n)[ids_off..][0..rows], pendings[0..blocks.len], n, c.mask);
    const seq = d.buf("seq").slice(u32, batch.max_slots * 16);
    for (blocks, 0..) |k, s| {
        const at_seq = batch.seqAt(slot_base + s);
        seq[at_seq] = k.pending;
        @memset(seq[at_seq + 1 ..][0 .. n - 1], 0);
    }
    if (d.fuse_ops) |*fo| {
        fo.encodeBlocks(d, e, blocks, slot_base);
        return;
    }
    // SGLang's get_input_embeddings is embed_norm(embed[id]).
    const ids_byte_off = plan.idsPassByteOffset(slot_base, n);
    const ids_ref = bo(d.buf("ids"), ids_byte_off);
    if (m.embedQuant() != null) {
        encodeEmbedQuant(d, e, ids_byte_off, rows);
    } else if (m.embedScale()) |sc| {
        const EmbedFp8Args = extern struct { rows: u32, width: u32, eps: f32, scale_stride: u32, scale_dtype: u32, scale_row_div: u32 };
        glue(e, d.pipe(.embed_fp8), EmbedFp8Args{ .rows = @intCast(rows), .width = c.hidden, .eps = m.config.text.eps, .scale_stride = sc.stride, .scale_dtype = sc.dtype, .scale_row_div = sc.row_div }, &.{ ids_ref, t(m.weights.embed), .{ .buf = sc.ref.buf, .off = sc.ref.off }, t(m.weights.embed_norm), A, b(d.buf("resid")) }, .{ rows, 1, 1 }, .{ 256, 1, 1 });
    } else {
        glue(e, d.pipe(.embed), NArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = m.config.text.eps, .add = 0 }, &.{ ids_ref, t(m.weights.embed), t(m.weights.embed_norm), A, b(d.buf("resid")) }, .{ rows, 1, 1 }, .{ 256, 1, 1 });
    }
    const groups: u32 = c.hidden / c.group;
    for (0..c.layers) |i| {
        const L = &d.w.layers[i];
        // input norm (the residual takes the last sublayer's output first, from the second layer on)
        glue(e, d.pipe(.norm), NArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = @intFromBool(i > 0) }, &.{ b(d.buf("resid")), b(d.buf("yc")), t(L.in_norm), A, b(d.buf("x")) }, .{ rows, 1, 1 }, .{ 256, 1, 1 });
        d.convPrepare(e, L.attn_conv, rows); // the conv mixes rows within a block only (r % block)
        d.projectSlot(e, df2_q8.Slot.layer(i, .qkv), L.qkv, at(d.buf("xc"), 0), at(d.buf("qkv"), 0), rows);
        if (d.batch_attend and blocks.len > 1) {
            d.attendBatch(e, blocks, i);
        } else {
            for (blocks, 0..) |k, s| d.attend(e, k, i, batch.row(s, n));
        }
        d.projectSlot(e, df2_q8.Slot.layer(i, .o), L.o, at(d.buf("attn"), 0), at(d.buf("y"), 0), rows);
        // the attention conv's finish (side 1, its prepare's coefficients), then the post-attention norm
        threads(e, d.pipe(.conv), CArgs{ .rows = @intCast(rows), .width = c.hidden, .block = c.block, .groups = groups, .side = 1 }, &.{ b(d.buf("y")), b(d.buf("dyn")), t(L.attn_conv.base), A, b(d.buf("yc")) }, .{ c.hidden, rows, 1 });
        glue(e, d.pipe(.norm), NArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 1 }, &.{ b(d.buf("resid")), b(d.buf("yc")), t(L.post_norm), A, b(d.buf("x")) }, .{ rows, 1, 1 }, .{ 256, 1, 1 });
        d.convPrepare(e, L.mlp_conv, rows);
        d.projectSlot(e, df2_q8.Slot.layer(i, .gu), L.gu, at(d.buf("xc"), 0), at(d.buf("gu"), 0), rows);
        threads(e, d.pipe(.silu), extern struct { rows: u32, width: u32 }{ .rows = @intCast(rows), .width = c.ffn }, &.{ b(d.buf("gu")), A, b(d.buf("act")) }, .{ c.ffn, rows, 1 });
        d.projectSlot(e, df2_q8.Slot.layer(i, .down), L.down, at(d.buf("act"), 0), at(d.buf("y"), 0), rows);
        threads(e, d.pipe(.conv), CArgs{ .rows = @intCast(rows), .width = c.hidden, .block = c.block, .groups = groups, .side = 1 }, &.{ b(d.buf("y")), b(d.buf("dyn")), t(L.mlp_conv.base), A, b(d.buf("yc")) }, .{ c.hidden, rows, 1 });
    }
    if (d.trim) return d.headTrimmed(e, blocks, slot_base);
    glue(e, d.pipe(.norm), NArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 1 }, &.{ b(d.buf("resid")), b(d.buf("yc")), t(d.w.norm), A, b(d.buf("x")) }, .{ rows, 1, 1 }, .{ 256, 1, 1 });
    // every row through the head and its top 32 (a block's row 0 unread), then each block's rows 1-7 to its walk
    d.headTop(e, rows);
    const vocab: u32 = d.vocab;
    var any_tree = false;
    var any_sampled = false;
    var edge_slots: [batch.max_blocks]df2_tree.EdgesSlot = undefined;
    for (blocks, 0..) |k, s| {
        const first_row = batch.row(s, n) + 1;
        d.encodeWalkOne(e, k, first_row, @intCast(n - 1), batch.seqAt(slot_base + s), vocab);
        if (k.tree) any_tree = true;
        if (k.sampling != null) any_sampled = true;
        edge_slots[s] = .{ .row_base = @intCast(first_row), .slots = if (k.tree) k.depth else 0, .seq_off = @intCast(batch.seqAt(slot_base + s)) };
    }
    if (any_tree) d.encodeEdges(e, edge_slots[0..blocks.len], any_sampled);
}

/// TF_INK_DF2_TRIM's end of a pass.
pub fn headTrimmed(d: *const Drafter, e: mtl.ComputeEncoder, blocks: []const Blk, slot_base: usize) void {
    const c = &d.config;
    const n: usize = c.block;
    const h: usize = c.hidden;
    var first: [batch.max_blocks]usize = undefined; // a block's first stacked row
    var rows: usize = 0;
    for (blocks, 0..) |k, s| {
        const from = batch.row(s, n) + 1;
        first[s] = rows;
        glue(e, d.pipe(.norm), NArgs{ .rows = k.depth, .width = c.hidden, .eps = c.eps, .add = 1 }, &.{ bo(d.buf("resid"), from * h * 4), bo(d.buf("yc"), from * h * 2), t(d.w.norm), A, bo(d.buf("x"), rows * h * 2) }, .{ k.depth, 1, 1 }, .{ 256, 1, 1 });
        rows += k.depth;
    }
    std.debug.assert(rows > 0); // holdFn rejects depth 0, so a hold always drafts at least one row
    d.headTop(e, rows);
    const vocab: u32 = d.vocab;
    var any_tree = false;
    var any_sampled = false;
    var edge_slots: [batch.max_blocks]df2_tree.EdgesSlot = undefined;
    for (blocks, 0..) |k, s| {
        const row = first[s];
        d.encodeWalkOne(e, k, row, k.depth, batch.seqAt(slot_base + s), vocab);
        if (k.tree) any_tree = true;
        if (k.sampling != null) any_sampled = true;
        edge_slots[s] = .{ .row_base = @intCast(row), .slots = if (k.tree) k.depth else 0, .seq_off = @intCast(batch.seqAt(slot_base + s)) };
    }
    if (any_tree) d.encodeEdges(e, edge_slots[0..blocks.len], any_sampled);
}

pub fn encodeWalkOne(d: *const Drafter, e: mtl.ComputeEncoder, k: Blk, row: usize, slots: u32, seq_off: usize, vocab: u32) void {
    const c = &d.config;
    if (d.w.cb_mode != 0) {
        const sl: [1]df2_fuse.plan.WalkSampleSlot = .{if (k.sampling) |samp| blk: {
            const rule = samp.gpuRule();
            const halves = rule.seedHalves();
            break :blk .{ .row_base = @intCast(row), .slots = slots, .seq_off = @intCast(seq_off), .pos0 = @intCast(k.anchor + 1), .seed_lo = halves[0], .seed_hi = halves[1], .top_k = rule.top_k, .flags = 1, .inv_t = rule.inv_t, .top_p = rule.top_p, .min_log = rule.min_log, .alpha = d.gumbel_alpha };
        } else .{ .row_base = @intCast(row), .slots = slots, .seq_off = @intCast(seq_off), .pos0 = @intCast(k.anchor + 1), .seed_lo = 0, .seed_hi = 0, .top_k = 0, .flags = 0, .inv_t = 1.0, .top_p = 1.0, .min_log = -std.math.inf(f32), .alpha = d.gumbel_alpha }};
        return encodeWalkQuantBatch(d, e, &sl);
    }
    if (k.sampling) |samp| {
        const rule = samp.gpuRule();
        const halves = rule.seedHalves();
        const WSampleArgs = extern struct {
            slots: u32,
            rank: u32,
            top: u32,
            vocab: u32,
            ustride: u32,
            pos0: u32,
            seed_lo: u32,
            seed_hi: u32,
            top_k: u32,
            flags: u32,
            inv_t: f32,
            top_p: f32,
            min_log: f32,
            softcap: f32,
            alpha: f32,
            pad: u32 = 0,
        };
        glue(e, d.pipe(.walk_sample), WSampleArgs{
            .slots = slots,
            .rank = c.rank,
            .top = c.top,
            .vocab = vocab,
            .ustride = 32,
            .pos0 = @intCast(k.anchor + 1),
            .seed_lo = halves[0],
            .seed_hi = halves[1],
            .top_k = rule.top_k,
            .flags = 1,
            .inv_t = rule.inv_t,
            .top_p = rule.top_p,
            .min_log = rule.min_log,
            .softcap = c.selector_softcap,
            .alpha = d.gumbel_alpha,
        }, &.{ bo(d.buf("uv"), row * 32 * 4), bo(d.buf("ui"), row * 32 * 4), bo(d.buf("hid"), row * c.rank * 2), t(d.w.pred), t(d.w.succ), A, bo(d.buf("seq"), seq_off * 4) }, .{ 1, 1, 1 }, .{ c.rank, 1, 1 });
    } else {
        const WArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, ustride: u32 };
        glue(e, d.pipe(.walk), WArgs{ .slots = slots, .rank = c.rank, .top = c.top, .vocab = vocab, .ustride = 32 }, &.{ bo(d.buf("uv"), row * 32 * 4), bo(d.buf("ui"), row * 32 * 4), bo(d.buf("hid"), row * c.rank * 2), t(d.w.pred), t(d.w.succ), A, bo(d.buf("seq"), seq_off * 4) }, .{ 1, 1, 1 }, .{ c.rank, 1, 1 });
    }
}

/// Layer `i`'s attention for one block at row `row` of the pass: its q and k/v into its lane, then its keys.
pub fn attend(d: *const Drafter, e: mtl.ComputeEncoder, k: Blk, i: usize, row: usize) void {
    const c = &d.config;
    const l = k.lane;
    const L = &d.w.layers[i];
    const n: usize = c.block;
    const qw: usize = c.heads * 128;
    const kvw: usize = c.kv_heads * 128;
    const lo = @max((k.anchor + 1) -| c.window, l.from);
    const hi = k.anchor + n;
    const first = lo / 128;
    const blocks = (hi - 1) / 128 - first + 1;
    const pa = PArgs{ .rows = @intCast(n), .heads = c.heads, .kv_heads = c.kv_heads, .pos0 = @intCast(k.anchor), .stride = @intCast(qw + 2 * kvw), .q_off = 0, .k_off = @intCast(qw), .v_off = @intCast(qw + kvw), .ring = c.ring(), .eps = c.eps, .theta = c.theta };
    const q = bo(d.buf("q"), row * qw * 2);
    glue(e, d.pipe(.prep), pa, &.{ bo(d.buf("qkv"), row * (qw + 2 * kvw) * 2), t(L.q_norm), t(L.k_norm), A, q, b(l.k[i]), b(l.v[i]) }, .{ c.heads + c.kv_heads, n, 1 }, .{ 32, 1, 1 });
    e.barrier();
    const va = VArgs{ .rows = @intCast(n), .pos0 = @intCast(k.anchor), .heads = c.heads, .groups = c.kv_heads, .blocks = @intCast(blocks), .first = @intCast(first), .hi = @intCast(hi), .window = c.window, .ring = c.ring(), .scale = 1.0 / @sqrt(128.0), .from = if (d.from_clamp) @intCast(l.from) else 0 };
    glue(e, d.pipe(.draft_vec), va, &.{ q, b(l.k[i]), b(l.v[i]), A, b(d.buf("pm")), b(d.buf("pl")), b(d.buf("po")) }, .{ c.kv_heads, n, blocks }, .{ 32, c.heads / c.kv_heads, 1 });
    e.barrier();
    const ma = MArgs{ .rows = @intCast(n), .pos = 0, .heads = c.heads, .groups = c.kv_heads, .topk = @intCast(blocks), .scale = 0, .sel = 0, .all = 0 };
    glue(e, d.pipe(.merge_vec), ma, &.{ b(d.buf("pm")), b(d.buf("pl")), b(d.buf("po")), A, bo(d.buf("attn"), row * qw * 2) }, .{ c.heads, n, 1 }, .{ 32, 1, 1 });
}

pub fn attendWithMerge(d: *const Drafter, e: mtl.ComputeEncoder, k: Blk, i: usize, row: usize, merge_pipe: mtl.Pipeline, xs_buf: mtl.Buffer, xs_stride: u32) void {
    const c = &d.config;
    const l = k.lane;
    const L = &d.w.layers[i];
    const n: usize = c.block;
    const qw: usize = c.heads * 128;
    const kvw: usize = c.kv_heads * 128;
    const lo = @max((k.anchor + 1) -| c.window, l.from);
    const hi = k.anchor + n;
    const first = lo / 128;
    const blocks = (hi - 1) / 128 - first + 1;
    const pa = PArgs{ .rows = @intCast(n), .heads = c.heads, .kv_heads = c.kv_heads, .pos0 = @intCast(k.anchor), .stride = @intCast(qw + 2 * kvw), .q_off = 0, .k_off = @intCast(qw), .v_off = @intCast(qw + kvw), .ring = c.ring(), .eps = c.eps, .theta = c.theta };
    const q = bo(d.buf("q"), row * qw * 2);
    glue(e, d.pipe(.prep), pa, &.{ bo(d.buf("qkv"), row * (qw + 2 * kvw) * 2), t(L.q_norm), t(L.k_norm), A, q, b(l.k[i]), b(l.v[i]) }, .{ c.heads + c.kv_heads, n, 1 }, .{ 32, 1, 1 });
    e.barrier();
    const va = VArgs{ .rows = @intCast(n), .pos0 = @intCast(k.anchor), .heads = c.heads, .groups = c.kv_heads, .blocks = @intCast(blocks), .first = @intCast(first), .hi = @intCast(hi), .window = c.window, .ring = c.ring(), .scale = 1.0 / @sqrt(128.0), .from = if (d.from_clamp) @intCast(l.from) else 0 };
    glue(e, d.pipe(.draft_vec), va, &.{ q, b(l.k[i]), b(l.v[i]), A, b(d.buf("pm")), b(d.buf("pl")), b(d.buf("po")) }, .{ c.kv_heads, n, blocks }, .{ 32, c.heads / c.kv_heads, 1 });
    e.barrier();
    const ma = df2_fuse.plan.MvecXsumArgs{ .rows = @intCast(n), .heads = c.heads, .topk = @intCast(blocks), .xs_stride = xs_stride, .xs_row0 = @intCast(row) };
    glue(e, merge_pipe, ma, &.{ b(d.buf("pm")), b(d.buf("pl")), b(d.buf("po")), A, bo(d.buf("attn"), row * qw * 2), b(xs_buf) }, .{ c.heads, n, 1 }, .{ 32, 1, 1 });
}

/// Layer `i`'s attention for every active block in one batched prep, partials and merge launch sequence.
pub fn attendBatch(d: *const Drafter, e: mtl.ComputeEncoder, blocks: []const Blk, i: usize) void {
    const c = &d.config;
    const L = &d.w.layers[i];
    const n: usize = c.block;
    const qw: usize = c.heads * 128;
    const kvw: usize = c.kv_heads * 128;
    var descs: [batch.max_blocks]plan.BlkDesc = undefined;
    var ids: [batch.max_blocks * 2]mtl.objc.Id = undefined;
    var max_blocks: u32 = 1;
    for (blocks, 0..) |k, s| {
        const l = k.lane;
        const desc = plan.blkDesc(l.k[i].gpuAddress(), l.v[i].gpuAddress(), k.anchor, l.from, n, c.window, d.from_clamp, batch.row(s, n));
        descs[s] = desc;
        if (desc.blocks > max_blocks) max_blocks = desc.blocks;
        ids[s * 2] = l.k[i].id;
        ids[s * 2 + 1] = l.v[i].id;
    }
    const desc_bytes = std.mem.sliceAsBytes(descs[0..blocks.len]);
    e.useResources(ids[0 .. blocks.len * 2], mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    const pa = plan.PrepBatchArgs{ .rows = @intCast(n), .heads = c.heads, .kv_heads = c.kv_heads, .stride = @intCast(qw + 2 * kvw), .q_off = 0, .k_off = @intCast(qw), .v_off = @intCast(qw + kvw), .ring = c.ring(), .n_blocks = @intCast(blocks.len), .eps = c.eps, .theta = c.theta };
    e.setPipeline(d.pipe(.prep_batch));
    e.setBuffer(d.buf("qkv"), 0, 0);
    e.setBuffer(L.q_norm.buffer, L.q_norm.offset, 1);
    e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 2);
    e.setValue(pa, 3);
    e.setBytes(desc_bytes, 4);
    e.setBuffer(d.buf("q"), 0, 5);
    e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, n, blocks.len), mtl.Size.of(32, 1, 1));
    e.barrier();
    const va = plan.DvecBatchArgs{ .rows = @intCast(n), .heads = c.heads, .groups = c.kv_heads, .max_blocks = max_blocks, .window = c.window, .ring = c.ring(), .n_blocks = @intCast(blocks.len), .scale = 1.0 / @sqrt(128.0) };
    e.setPipeline(d.pipe(.draft_vec_batch));
    e.setBuffer(d.buf("q"), 0, 0);
    e.setValue(va, 1);
    e.setBytes(desc_bytes, 2);
    e.setBuffer(d.buf("pm"), 0, 3);
    e.setBuffer(d.buf("pl"), 0, 4);
    e.setBuffer(d.buf("po"), 0, 5);
    e.dispatchGroups(mtl.Size.of(c.kv_heads, n, @as(usize, max_blocks) * blocks.len), mtl.Size.of(32, c.heads / c.kv_heads, 1));
    e.barrier();
    const ma = plan.MvecBatchArgs{ .rows = @intCast(n), .heads = c.heads, .max_blocks = max_blocks, .n_blocks = @intCast(blocks.len) };
    e.setPipeline(d.pipe(.merge_vec_batch));
    e.setBuffer(d.buf("pm"), 0, 0);
    e.setBuffer(d.buf("pl"), 0, 1);
    e.setBuffer(d.buf("po"), 0, 2);
    e.setValue(ma, 3);
    e.setBytes(desc_bytes, 4);
    e.setBuffer(d.buf("attn"), 0, 5);
    e.dispatchGroups(mtl.Size.of(c.heads, n, blocks.len), mtl.Size.of(32, 1, 1));
}

pub fn attendBatchWithMerge(d: *const Drafter, e: mtl.ComputeEncoder, blocks: []const Blk, i: usize, merge_pipe: mtl.Pipeline, xs_buf: mtl.Buffer, xs_stride: u32) void {
    const c = &d.config;
    const L = &d.w.layers[i];
    const n: usize = c.block;
    const qw: usize = c.heads * 128;
    const kvw: usize = c.kv_heads * 128;
    var descs: [batch.max_blocks]plan.BlkDesc = undefined;
    var ids: [batch.max_blocks * 2]mtl.objc.Id = undefined;
    var max_blocks: u32 = 1;
    for (blocks, 0..) |k, s| {
        const l = k.lane;
        const desc = plan.blkDesc(l.k[i].gpuAddress(), l.v[i].gpuAddress(), k.anchor, l.from, n, c.window, d.from_clamp, batch.row(s, n));
        descs[s] = desc;
        if (desc.blocks > max_blocks) max_blocks = desc.blocks;
        ids[s * 2] = l.k[i].id;
        ids[s * 2 + 1] = l.v[i].id;
    }
    const desc_bytes = std.mem.sliceAsBytes(descs[0..blocks.len]);
    e.useResources(ids[0 .. blocks.len * 2], mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    const pa = plan.PrepBatchArgs{ .rows = @intCast(n), .heads = c.heads, .kv_heads = c.kv_heads, .stride = @intCast(qw + 2 * kvw), .q_off = 0, .k_off = @intCast(qw), .v_off = @intCast(qw + kvw), .ring = c.ring(), .n_blocks = @intCast(blocks.len), .eps = c.eps, .theta = c.theta };
    e.setPipeline(d.pipe(.prep_batch));
    e.setBuffer(d.buf("qkv"), 0, 0);
    e.setBuffer(L.q_norm.buffer, L.q_norm.offset, 1);
    e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 2);
    e.setValue(pa, 3);
    e.setBytes(desc_bytes, 4);
    e.setBuffer(d.buf("q"), 0, 5);
    e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, n, blocks.len), mtl.Size.of(32, 1, 1));
    e.barrier();
    const va = plan.DvecBatchArgs{ .rows = @intCast(n), .heads = c.heads, .groups = c.kv_heads, .max_blocks = max_blocks, .window = c.window, .ring = c.ring(), .n_blocks = @intCast(blocks.len), .scale = 1.0 / @sqrt(128.0) };
    e.setPipeline(d.pipe(.draft_vec_batch));
    e.setBuffer(d.buf("q"), 0, 0);
    e.setValue(va, 1);
    e.setBytes(desc_bytes, 2);
    e.setBuffer(d.buf("pm"), 0, 3);
    e.setBuffer(d.buf("pl"), 0, 4);
    e.setBuffer(d.buf("po"), 0, 5);
    e.dispatchGroups(mtl.Size.of(c.kv_heads, n, @as(usize, max_blocks) * blocks.len), mtl.Size.of(32, c.heads / c.kv_heads, 1));
    e.barrier();
    const ma = df2_fuse.plan.MvecBatchXsumArgs{ .rows = @intCast(n), .heads = c.heads, .max_blocks = max_blocks, .n_blocks = @intCast(blocks.len), .xs_stride = xs_stride };
    e.setPipeline(merge_pipe);
    e.setBuffer(d.buf("pm"), 0, 0);
    e.setBuffer(d.buf("pl"), 0, 1);
    e.setBuffer(d.buf("po"), 0, 2);
    e.setValue(ma, 3);
    e.setBytes(desc_bytes, 4);
    e.setBuffer(d.buf("attn"), 0, 5);
    e.setBuffer(xs_buf, 0, 6);
    e.dispatchGroups(mtl.Size.of(c.heads, n, blocks.len), mtl.Size.of(32, 1, 1));
}

fn useConcurrentHold(d: *const Drafter) bool {
    if (d.fuse_ops == null) return false;
    if (d.q8) |*q| if (q.tensor_units and q.bits != 4) return false;
    return true;
}

/// Each stream's `depth` drafts after `pending` at `position`: stacked blocks; TF_INK_DF2_FUSE_CB returns async.
pub fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
    const d = cast(ptr);
    const c = &d.config;
    try d.settleHold();
    var ahead = if (d.one_cb or d.fuse_cb) d.pending else null;
    if (ahead != null) d.pending = null else try d.settle();
    defer if (ahead) |a| {
        a.wait();
        a.release();
    };
    const use_tree = d.wantsTree(items.len);
    const max_hold_depth = d.maxHoldDepth(items.len);
    if (!use_tree and d.fuse_cb and !d.chances and !d.conf_log and items.len > 0 and items.len <= batch.max_slots) {
        for (items) |it| {
            const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            if (it.depth == 0 or it.depth > c.block - 1 or it.position == 0) return error.DraftDepth;
            if (l.end != it.position - 1) return error.DraftContextGap;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.commandBuffer();
        const e = cb.compute(if (useConcurrentHold(d)) .concurrent else .serial);
        var next: usize = 0;
        while (next < items.len) {
            const count = batch.take(items.len - next);
            const pass = items[next..][0..count];
            var blocks: [batch.max_blocks]Blk = undefined;
            for (pass, blocks[0..count], 0..) |it, *k, s| {
                const l = d.lanes.get(it.stream).?;
                const samp = d.activeSampling(it.sampling);
                k.* = .{ .lane = l, .pending = it.pending, .anchor = it.position - 1, .depth = it.depth, .sampling = samp };
                const slot: u32 = @intCast(next + s);
                d.hold_slots[next + s] = .{ .lane = l, .slot = slot, .depth = it.depth, .pass_row = 0, .pos0 = @intCast(it.position), .sampling = samp };
                l.gpu_slot = slot;
                l.gpu_depth = it.depth;
                l.gpu_pending = it.pending;
                l.tree_len = 0;
            }
            d.encodeBlocks(e, blocks[0..count], next);
            if (next + count < items.len) e.barrier();
            next += count;
        }
        e.end();
        cb.commit();
        d.hold_cb = cb.retain();
        d.hold_ahead = ahead;
        ahead = null;
        d.hold_count = items.len;
        d.hold_has_conf = false;
        return;
    }
    var next: usize = 0;
    while (next < items.len) {
        const count = batch.take(items.len - next);
        const pass = items[next..][0..count];
        var blocks: [batch.max_blocks]Blk = undefined;
        var slots: [batch.max_blocks]HeldSlot = undefined;
        var stacked: usize = 0;
        for (pass, blocks[0..count], slots[0..count], 0..) |it, *k, *hs, s| {
            const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            if (it.depth == 0 or it.depth > max_hold_depth or it.position == 0) return error.DraftDepth;
            const anchor = it.position - 1;
            if (l.end != anchor) return error.DraftContextGap;
            const samp = d.activeSampling(it.sampling);
            const want_t: u32 = if (use_tree) d.treeDraftBudget(items.len, it.depth, it.stream, samp != null) else 0;
            const blk_d: u32 = @min(@max(it.depth, want_t), c.block - 1);
            k.* = .{ .lane = l, .pending = it.pending, .anchor = anchor, .depth = blk_d, .tree = use_tree, .sampling = samp };
            hs.* = .{ .lane = l, .slot = @intCast(s), .depth = blk_d, .pass_row = if (d.trim) stacked else batch.row(s, c.block) + 1, .tree_want = want_t, .pos0 = @intCast(it.position), .sampling = samp };
            stacked += blk_d;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.commandBuffer();
        const e = cb.compute(if (useConcurrentHold(d)) .concurrent else .serial);
        d.encodeBlocks(e, blocks[0..count], 0);
        e.end();
        cb.commit();
        if (!use_tree and d.fuse_cb and next + count == items.len) {
            for (pass, slots[0..count], 0..) |it, hs, s| {
                d.hold_slots[s] = hs;
                hs.lane.gpu_slot = @intCast(s);
                hs.lane.gpu_depth = it.depth;
                hs.lane.gpu_pending = it.pending;
                hs.lane.tree_len = 0;
            }
            d.hold_cb = cb.retain();
            d.hold_ahead = ahead;
            ahead = null;
            d.hold_count = count;
            d.hold_has_conf = d.chances or d.conf_log;
            return;
        }
        if (ahead) |a| {
            ahead = null;
            defer a.release();
            a.wait();
            if (a.failure()) |msg| return failed(msg);
        }
        cb.wait();
        if (cb.failure()) |msg| return failed(msg);
        try d.readBackSlots(slots[0..count], use_tree or d.chances or d.conf_log);
        if (use_tree) d.buildTreesFromPass(slots[0..count]);
        next += count;
    }
}
