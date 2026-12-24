//! The drafter's launches (cuda_draft_frame.zig's design): an absorb's key ring rows, and one five-layer block frame.
const std = @import("std");
const hip = @import("hip");
const config = @import("config.zig");
const weights = @import("weights.zig");
const context = @import("context.zig");
const shortlist = @import("shortlist.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const dops = hip.draft_ops;

fn take(o: Ops, kind: hip.ops.Kind, n: usize) !Tensor {
    return .{ .ptr = try o.arena.take(n * kind.size()), .kind = kind };
}

/// The target projections the drafter shares: token embeddings and vocabulary head.
pub const TargetModel = struct {
    embed: hip.quant.Projection,
    head: hip.quant.Projection,
};

/// The drafter's head width (qkRope rotates all of it).
const head = dops.head;

/// The scalars a frame or absorb uploads and a frame downloads, by byte offset in one pinned and one device buffer.
pub const Layout = struct {
    ids: usize, // u32 a frame row
    pos: usize, // i32 a frame row
    mask: usize, // u32 a frame row: block keys visible when causal
    ks: usize, // i32 a draft row: the selector's top-k
    segs: usize, // a Segment a stream
    absorb: usize, // i32 an absorbed row's position, `window` rows
    top_ids: usize, // i32 (draft rows, topk), downloaded
    top_vals: usize, // 16-bit logits (draft rows, topk)
    hp: usize, // 16-bit selector rows (draft rows, rank)
    total: usize,

    pub fn of(c: config.Config, streams: usize) Layout {
        const rows = streams * c.block;
        const drafts = streams * (c.block - 1);
        const a = std.mem.alignForward;
        var l: Layout = undefined;
        l.ids = 0;
        l.pos = l.ids + 4 * rows;
        l.mask = l.pos + 4 * rows;
        l.ks = l.mask + 4 * rows;
        l.segs = a(usize, l.ks + 4 * drafts, 8);
        l.absorb = l.segs + @sizeOf(context.Segment) * streams;
        l.top_ids = a(usize, l.absorb + 4 * c.window, 8);
        l.top_vals = l.top_ids + 4 * drafts * c.topk;
        l.hp = a(usize, l.top_vals + 2 * drafts * c.topk, 8);
        l.total = a(usize, l.hp + 2 * drafts * c.rank, 256);
        return l;
    }
};

/// Device pointer to the per-row block attention mask when causal, else null for full-block attention.
pub fn attentionMask(causal: bool, dev: u64, l: Layout) ?u64 {
    return if (causal) dev + l.mask else null;
}

/// What the launches read: the drafter, the target's model (embedding, head), the activation kind.
pub const Net = struct {
    c: config.Config,
    w: *const weights.Weights,
    m: TargetModel,
    act: hip.ops.Kind,
};

/// A layer's key and value rings in a context's ring buffer.
pub fn rings(c: config.Config, ring: u64, layer: usize) [2]u64 {
    const half = c.ringRows() * c.kvWidth() * 2;
    const k = ring + layer * 2 * half;
    return .{ k, k + half };
}

/// Bytes from a layer's rings to the next layer's.
pub fn ringLayer(c: config.Config) usize {
    return 2 * c.ringRows() * c.kvWidth() * 2;
}

/// What an absorb chunk reads: the target's tap ring, its rows, the chunk's first position and its rows' positions.
pub const Chunk = struct {
    taps: u64,
    tap_rows: usize,
    start: u64, // the gather's first ring row (rows index from it)
    rows: ?[]const u32, // a kept path's ring rows (start + rows[i]); null: start + i
    n: usize,
    put: u64, // the first absorbed position (ring slot and rope)
    pos: u64, // device i32 positions put + i
    ring: u64, // the context's ring
};

/// An absorb chunk: the taps through fc and the hidden norm, then every layer's keys (normed, rotated) and values.
pub fn absorb(o: Ops, net: Net, k: Chunk) !void {
    const c = net.c;
    const width = c.n_taps * c.hidden;
    const taps = try take(o, net.act, k.n * width);
    if (k.rows) |rs| {
        try dops.gatherRows(o, k.taps, k.tap_rows, k.start, rs, width, taps.ptr);
    } else try dops.gatherTaps(o, k.taps, k.tap_rows, k.start, k.n, width, taps.ptr);
    const thn = try take(o, net.act, k.n * c.hidden);
    if (!(try dops.projectN1RmsTail(o, taps, net.w.fc, null, 0, null, net.w.hidden_norm, null, thn, k.n, c.hidden, 0, 0, false, c.eps))) {
        const th = try o.project(taps, net.w.fc, k.n, false);
        try o.rms(th, net.w.hidden_norm, thn, k.n, c.hidden, c.eps);
    }
    const kvw = c.kvWidth();
    if (o.draftFused() and net.w.kv.n > 0) {
        const kv = try o.project(thn, net.w.kv, k.n, false);
        if (kv.kind == net.act) {
            var p: dops.Pass = .{};
            const r = rings(c, k.ring, 0);
            p.add(r[0], r[1], k.put, c.ringRows(), k.n);
            return dops.absorbKvPass(o, kv, net.w.k_norms, k.pos, p, c.layers, ringLayer(c), c.kv_heads, c.ringRows(), c.theta, c.eps);
        }
    }
    for (net.w.layers, 0..) |l, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        var outs: [4]Tensor = undefined;
        const keys, const values = if (try o.projectGroup(thn, &.{ l.k, l.v }, k.n, &outs))
            .{ outs[0], outs[1] }
        else
            .{ try o.project(thn, l.k, k.n, false), try o.project(thn, l.v, k.n, false) };
        const r = rings(c, k.ring, i);
        if (o.draftFused()) {
            try dops.absorbKv(o, keys, values, l.k_norm, k.pos, r[0], r[1], k.n, c.kv_heads, k.put, c.ringRows(), c.theta, c.eps);
        } else {
            const k32 = try o.arena.of(f32, k.n * kvw);
            try o.qkRope(keys, kvw, head, l.k_norm, c.eps, k.n, c.kv_heads, head, head, c.theta, k.pos, k32, null, 0);
            try dops.ringPut(o, k32, values, r[0], r[1], k.n, kvw, k.put, c.ringRows());
        }
    }
}

/// The device addresses a frame leaves its drafts' candidates at.
pub const Out = struct { top_ids: u64, top_vals: u64, hp: u64 };

/// Graph cache key for one captured drafter frame shape.
pub const Key = struct { streams: u16, block: u16, narrow: bool };
pub const Graphs = hip.graph_cache.Cache(Key, Out);

/// Inputs needed to run `forward` on a stream inside or outside HIP graph capture.
pub const Dispatch = struct {
    stream: hip.Stream,
    arena: *hip.Arena,
    ops: Ops,
    net: Net,
    layout: Layout,
    dev: u64,
    streams: usize,
    block: usize,
    narrow: bool,

    pub fn run(r: Dispatch) anyerror!Out {
        r.arena.reset();
        return forward(r.ops, r.net, r.layout, r.dev, r.streams, r.block, r.narrow);
    }
};

/// Replays a cached HIP graph for `r`'s shape, captures on first sight, or falls back eagerly.
pub fn dispatch(graphs: *Graphs, enabled: bool, queued: *bool, r: Dispatch) !Out {
    if (enabled) {
        const key: Key = .{ .streams = @intCast(r.streams), .block = @intCast(r.block), .narrow = r.narrow };
        graphs.rounds += 1;
        const e = try graphs.find(key);
        switch (e.state) {
            .ready => {
                try e.exec.?.launchOn(r.stream);
                graphs.replayed += 1;
                return e.out;
            },
            .seen => {
                if (queued.*) {
                    try r.stream.synchronize();
                    queued.* = false;
                }
                if (try Graphs.record(r.stream, r, Dispatch.run)) |rec| {
                    if (graphs.keep(e, rec.graph, r.stream, rec.out)) {
                        try e.exec.?.launchOn(r.stream);
                        return rec.out;
                    } else |_| {}
                }
                e.state = .failed;
            },
            .failed => {},
        }
    }
    return r.run();
}

/// One frame of `streams` streams, `block` rows each (2 to the config's), over the scalars at `dev`: candidates.
pub fn forward(o: Ops, net: Net, l: Layout, dev: u64, streams: usize, block: usize, narrow: bool) !Out {
    const c = net.c;
    if (block < 2 or block > c.block) return error.BadDraftFrame;
    const B = streams * block;
    const hd = c.hidden;
    const h = try take(o, net.act, B * hd);
    try o.embedRows(net.m.embed, dev + l.ids, B, h);
    const x = try take(o, net.act, B * hd);
    const h2 = try take(o, net.act, B * hd);
    const at: dops.Attention = .{
        .rows = B,
        .block_rows = block,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .ring_rows = c.ringRows(),
        .window = c.window,
        .layer = 0,
    };
    const fused_conv_rms = o.draftFused() and hd <= dops.dyn_conv_rms_max_d and net.w.layers.len > 0;
    const xin = try take(o, net.act, B * hd);
    const attn_dyn_buf = if (fused_conv_rms) try take(o, net.act, B * 4 * (hd / c.group)) else Tensor{ .ptr = 0, .kind = net.act };
    var attn_pre_fused = false;
    if (fused_conv_rms) {
        if (try dops.rmsProjectDynConv(o, h, net.w.layers[0].input_norm, x, net.w.layers[0].attn_conv, net.w.layers[0].attn_base, xin, attn_dyn_buf, B, hd, c.group, block, c.eps) != null) {
            attn_pre_fused = true;
        } else {
            try o.rms(h, net.w.layers[0].input_norm, x, B, hd, c.eps);
        }
    }
    for (net.w.layers, 0..) |w, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        if (!fused_conv_rms) try o.rms(h, w.input_norm, x, B, hd, c.eps);
        const dyn = if (attn_pre_fused) attn_dyn_buf else if (try dops.projectDynConv(o, x, w.attn_conv, w.attn_base, xin, B, hd, c.group, block)) |d| d else blk: {
            const d = try o.project(x, w.attn_conv, B, false);
            try dops.dynConv(o, x, d, w.attn_base, null, xin, B, hd, c.group, 0, block);
            break :blk d;
        };
        attn_pre_fused = false;
        var outs: [4]Tensor = undefined;
        const q, const k, const v = if (try o.projectGroup(xin, &.{ w.q, w.k, w.v }, B, &outs))
            .{ outs[0], outs[1], outs[2] }
        else
            .{
                try o.project(xin, w.q, B, false),
                try o.project(xin, w.k, B, false),
                try o.project(xin, w.v, B, false),
            };
        const pos = dev + l.pos;
        const att = try take(o, net.act, B * c.qWidth());
        const parts = dops.Partials.at(try o.arena.take(dops.Partials.bytes(B, c.heads)), B, c.heads);
        var shape = at;
        shape.layer = i;
        const mask = attentionMask(c.causal, dev, l);
        // the ring holds absorbed rows only (block keys come from k and v); causal masks block rows past local
        if (!(o.draftFused() and try dops.attentionRope(o, q, k, v, .{ w.q_norm, w.k_norm }, pos, c.theta, c.eps, mask, dev + l.segs, shape, parts, att))) {
            const q32 = try o.arena.of(f32, B * c.qWidth());
            const k32 = try o.arena.of(f32, B * c.kvWidth());
            if (o.draftFused()) {
                try dops.qkRope(o, q, k, w.q_norm, w.k_norm, pos, q32, k32, B, c.heads, c.kv_heads, c.theta, c.eps);
            } else {
                try o.qkRope(q, c.qWidth(), head, w.q_norm, c.eps, B, c.heads, head, head, c.theta, pos, q32, null, 0);
                try o.qkRope(k, c.kvWidth(), head, w.k_norm, c.eps, B, c.kv_heads, head, head, c.theta, pos, k32, null, 0);
            }
            try dops.attention(o, q32, k32, v, mask, dev + l.segs, shape, parts, att);
        }
        const mdyn = if (fused_conv_rms) (try dops.projectN1RmsDynConv(o, att, w.o, dyn, w.attn_base, h, w.post_norm, h2, x, w.mlp_conv, w.mlp_base, xin, null, B, hd, c.group, block, c.eps)) orelse blk: {
            const attn = try o.project(att, w.o, B, false);
            if (try dops.projectRmsDynConv(o, attn, dyn, w.attn_base, h, w.post_norm, h2, x, w.mlp_conv, w.mlp_base, xin, null, B, hd, c.group, block, c.eps)) |d| break :blk d;
            try dops.dynConvRms(o, attn, dyn, w.attn_base, h, w.post_norm, h2, x, B, hd, c.group, 1, block, false, c.eps);
            if (try dops.projectDynConv(o, x, w.mlp_conv, w.mlp_base, xin, B, hd, c.group, block)) |d| break :blk d;
            const d = try o.project(x, w.mlp_conv, B, false);
            try dops.dynConv(o, x, d, w.mlp_base, null, xin, B, hd, c.group, 0, block);
            break :blk d;
        } else blk: {
            const attn = try o.project(att, w.o, B, false);
            try dops.dynConv(o, attn, dyn, w.attn_base, h, h2, B, hd, c.group, 1, block);
            try o.rms(h2, w.post_norm, x, B, hd, c.eps);
            if (try dops.projectDynConv(o, x, w.mlp_conv, w.mlp_base, xin, B, hd, c.group, block)) |d| break :blk d;
            const d = try o.project(x, w.mlp_conv, B, false);
            try dops.dynConv(o, x, d, w.mlp_base, null, xin, B, hd, c.group, 0, block);
            break :blk d;
        };
        const act = if (try o.projectPairSilu(xin, w.gate, w.up, B)) |a| a else blk: {
            const gate, const up = if (try o.projectGroup(xin, &.{ w.gate, w.up }, B, &outs))
                .{ outs[0], outs[1] }
            else
                .{ try o.project(xin, w.gate, B, false), try o.project(xin, w.up, B, false) };
            const a = try take(o, net.act, B * c.intermediate);
            try o.siluMul(gate, up, a, B * c.intermediate);
            break :blk a;
        };
        if (fused_conv_rms) {
            if (i + 1 < net.w.layers.len) {
                const nw = net.w.layers[i + 1];
                if (try dops.projectN1RmsDynConv(o, act, w.down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, nw.attn_conv, nw.attn_base, xin, attn_dyn_buf, B, hd, c.group, block, c.eps) != null) {
                    attn_pre_fused = true;
                } else {
                    const down = try o.project(act, w.down, B, false);
                    if (try dops.projectRmsDynConv(o, down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, nw.attn_conv, nw.attn_base, xin, attn_dyn_buf, B, hd, c.group, block, c.eps) != null) {
                        attn_pre_fused = true;
                    } else {
                        try dops.dynConvRms(o, down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, B, hd, c.group, 1, block, false, c.eps);
                    }
                }
            } else if (!(try dops.projectN1RmsTail(o, act, w.down, mdyn, w.mlp_base, h2, net.w.final_norm, null, x, B, hd, c.group, block, true, c.eps))) {
                const down = try o.project(act, w.down, B, false);
                try dops.dynConvRms(o, down, mdyn, w.mlp_base, h2, net.w.final_norm, null, x, B, hd, c.group, 1, block, true, c.eps);
            }
        } else {
            const down = try o.project(act, w.down, B, false);
            try dops.dynConv(o, down, mdyn, w.mlp_base, h2, h, B, hd, c.group, 1, block);
        }
    }
    // the draft rows: every stream's block but its pending row, final-normed, through the target's head
    const rows = streams * (block - 1);
    if (!fused_conv_rms) {
        const masked = try take(o, net.act, rows * hd);
        try dops.maskRows(o, h, masked, streams, hd, block);
        try o.rms(masked, net.w.final_norm, x, rows, hd, c.eps);
    }
    const top_ids = try o.arena.of(i32, rows * c.topk);
    const top_vals = try o.arena.of(u16, rows * c.topk);
    if (narrow) {
        if (shortlist.headSlices(net.m.head)) |sl| {
            const head_logits = try o.project(x, sl.head, rows, false);
            try o.topkRows(head_logits, rows, sl.head.n, dev + l.ks, c.topk, top_ids, top_vals);
            const tail_logits = try o.project(x, sl.tail, rows, false);
            try o.topkMergeTail(tail_logits, rows, sl.tail.n, shortlist.tail_lo, dev + l.ks, c.topk, top_ids, top_vals);
        } else {
            const logits = try o.project(x, net.m.head, rows, false);
            try o.topkRows(logits, rows, net.m.head.n, dev + l.ks, c.topk, top_ids, top_vals);
        }
    } else {
        const logits = try o.project(x, net.m.head, rows, false);
        try o.topkRows(logits, rows, net.m.head.n, dev + l.ks, c.topk, top_ids, top_vals);
    }
    const hp = try o.project(x, net.w.selector, rows, false);
    return .{ .top_ids = top_ids, .top_vals = top_vals, .hp = hp.ptr };
}

/// Whether `src`'s engine options and policy permit HIP graph capture for drafter frames.
pub fn graphsEnabled(src: anytype) bool {
    if (!@hasField(@TypeOf(src.*), "o")) return true;
    const O = @TypeOf(src.o);
    const pol = if (@hasField(O, "policy")) src.o.policy.graphsOn() else true;
    const opt = if (@hasField(O, "graphs")) src.o.graphs else true;
    return pol and opt;
}

test "the scalars' layout keeps every region apart and aligned" {
    var c: config.Config = undefined;
    c.block = 8;
    c.window = 2048;
    c.topk = 16;
    c.rank = 256;
    const l = Layout.of(c, 3);
    try std.testing.expect(l.pos >= l.ids + 4 * 24 and l.mask >= l.pos + 4 * 24 and l.ks >= l.mask + 4 * 24);
    try std.testing.expect(l.segs >= l.ks + 4 * 21);
    try std.testing.expect(l.absorb >= l.segs + 24 * 3 and l.top_ids >= l.absorb + 4 * 2048);
    try std.testing.expect(l.top_vals >= l.top_ids + 4 * 21 * 16 and l.hp >= l.top_vals + 2 * 21 * 16);
    try std.testing.expect(l.total >= l.hp + 2 * 21 * 256);
    for ([_]usize{ l.segs, l.top_ids, l.hp }) |o| try std.testing.expectEqual(@as(usize, 0), o % 8);
    try std.testing.expectEqual(@as(usize, 0), l.mask % 4);
    try std.testing.expectEqual(@as(?u64, null), attentionMask(false, 0x10000, l));
    try std.testing.expectEqual(@as(?u64, 0x10000 + l.mask), attentionMask(true, 0x10000, l));
    const at: dops.Attention = .{ .rows = 24, .block_rows = 8, .heads = 16, .kv_heads = 2, .ring_rows = 2064, .window = 2048, .layer = 0 };
    try std.testing.expect(at.check(true));
    try std.testing.expect(at.check(false));
}

test "a frame refuses a block under two rows or past the config's, before it takes or launches anything" {
    var net: Net = undefined;
    net.c.block = 8;
    var arena = hip.Arena.counting();
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = hip.counting, .arena = &arena };
    var l: Layout = undefined;
    l.ids = 0;
    for ([_]usize{ 0, 1, 9, 16 }) |block| {
        try std.testing.expectError(error.BadDraftFrame, forward(o, net, l, 1 << 40, 2, block, false));
        try std.testing.expectEqual(@as(usize, 0), arena.peak);
    }
}
