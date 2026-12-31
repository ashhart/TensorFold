//! The drafter's launches (cuda_draft_frame.zig's design): an absorb's key ring rows, and one five-layer block frame.
const std = @import("std");
const hip = @import("hip");
const config = @import("config.zig");
const weights = @import("weights.zig");
const context = @import("context.zig");
const shortlist = @import("shortlist.zig");
const absorb_pages = @import("absorb.zig");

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

/// Ring slots for asynchronous absorb position uploads so back-to-back absorbs need not sync the stream.
pub const absorb_slots: usize = 4;

/// The scalars a frame or absorb uploads and a frame downloads, by byte offset in one pinned and one device buffer.
pub const Layout = struct {
    ids: usize, // u32 a frame row
    pos: usize, // i32 a frame row
    mask: usize, // u32 a frame row: block keys visible when causal
    ks: usize, // i32 a draft row: the selector's top-k
    segs: usize, // a Segment a stream
    absorb: usize, // i32 an absorbed row's position, `absorb_slots * window` rows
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
        l.segs = a(usize, l.mask + 4 * rows, 8);
        l.ks = l.segs + @sizeOf(context.Segment) * streams;
        l.absorb = a(usize, l.ks + 4 * drafts, 8);
        l.top_ids = a(usize, l.absorb + 4 * absorb_slots * c.window, 16);
        l.top_vals = l.top_ids + 4 * drafts * c.topk;
        l.hp = a(usize, l.top_vals + 2 * drafts * c.topk, 16);
        l.total = a(usize, l.hp + 2 * drafts * c.rank, 256);
        return l;
    }
};

/// Contiguous packed layout for one frame's outputs (`top_ids`, `top_vals`, `hp`) so host fetch uses 1 D2H copy.
pub const OutLayout = struct {
    top_ids: usize,
    top_vals: usize,
    hp: usize,
    total: usize,

    pub fn of(rows: usize, topk: usize, rank: usize) OutLayout {
        const vals = 4 * rows * topk;
        const hp = std.mem.alignForward(usize, vals + 2 * rows * topk, 16);
        return .{ .top_ids = 0, .top_vals = vals, .hp = hp, .total = hp + 2 * rows * rank };
    }
};

/// Contiguous packed layout for GPU-selected greedy chains (`ids`, `probs`, `status`) so host fetch uses 1 small copy.
pub const ChainOutLayout = struct {
    ids: usize,
    probs: usize,
    status: usize,
    total: usize,

    pub fn of(streams: usize, per: usize) ChainOutLayout {
        const rows = streams * per;
        const probs = std.mem.alignForward(usize, 4 * rows, 8);
        const status = probs + 8 * rows;
        return .{ .ids = 0, .probs = probs, .status = status, .total = status + 4 * streams };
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

/// One stream's rows of an absorb: the target's tap ring, its rows, the first position and the ring they land in.
pub const Part = struct {
    taps: u64,
    tap_rows: usize,
    start: u64, // the gather's first ring row (rows index from it)
    rows: ?[]const u32, // a kept path's ring rows (start + rows[i]); null: start + i
    n: usize,
    put: u64, // the first absorbed position (ring slot and rope)
    ring: u64, // the context's ring
};

pub fn partRows(parts: []const Part) usize {
    var n: usize = 0;
    for (parts) |p| n += p.n;
    return n;
}

/// The parts' taps through fc and the hidden norm, then every layer's keys (normed, rotated at `pos`) and values.
pub fn absorb(base: Ops, net: Net, parts: []const Part, pos: u64) !void {
    const o = if (base.draftFused()) base else absorb_pages.ops(base);
    const c = net.c;
    const n = partRows(parts);
    const width = c.n_taps * c.hidden;
    const taps = try take(o, net.act, n * width);
    var all_contig = parts.len > 1;
    for (parts) |p| if (p.rows != null) {
        all_contig = false;
        break;
    };
    var at: usize = 0;
    if (all_contig) {
        var pi: usize = 0;
        while (pi < parts.len) {
            const take_n = @min(dops.batch_max, parts.len - pi);
            var batch: dops.GatherBatch = .{ .count = @intCast(take_n) };
            var sub_rows: usize = 0;
            for (parts[pi..][0..take_n], 0..) |p, bi| {
                batch.items[bi] = .{
                    .ring = p.taps,
                    .start = @intCast(p.start),
                    .r = @intCast(p.tap_rows),
                    .out_row = @intCast(sub_rows),
                    .n = @intCast(p.n),
                };
                sub_rows += p.n;
            }
            try dops.gatherTapsBatch(o, batch, sub_rows, width, taps.ptr + at * width * net.act.size());
            at += sub_rows;
            pi += take_n;
        }
    } else {
        for (parts) |p| {
            const out = taps.ptr + at * width * net.act.size();
            if (p.rows) |rs| {
                try dops.gatherRows(o, p.taps, p.tap_rows, p.start, rs, width, out);
            } else try dops.gatherTaps(o, p.taps, p.tap_rows, p.start, p.n, width, out);
            at += p.n;
        }
    }
    const thn = try take(o, net.act, n * c.hidden);
    if (!(try dops.projectN1RmsTail(o, taps, net.w.fc, null, 0, null, net.w.hidden_norm, null, thn, n, c.hidden, 0, 0, false, c.eps))) {
        const th = try o.project(taps, net.w.fc, n, false);
        if (o.fused() and net.act == .bf16 and dops.fastBf16Fits(c.hidden) and (th.ptr | net.w.hidden_norm | thn.ptr) % 16 == 0) {
            try dops.rms(o, th, net.w.hidden_norm, thn, n, c.hidden, c.eps);
        } else {
            try o.rms(th, net.w.hidden_norm, thn, n, c.hidden, c.eps);
        }
    }
    const kvw = c.kvWidth();
    const layers = net.w.layers;
    var i: usize = 0;
    while (i < layers.len) {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const pair_n: usize = if (i + 1 < layers.len) 2 else 1;
        var outs: [4]Tensor = undefined;
        if (pair_n == 2) {
            const l0 = layers[i];
            const l1 = layers[i + 1];
            const ps = [_]hip.quant.Projection{ l0.k, l0.v, l1.k, l1.v };
            if (!(try o.projectGroup(thn, &ps, n, &outs))) {
                for (&ps, outs[0..4]) |pr, *out| out.* = try o.project(thn, pr, n, false);
            }
        } else {
            const l0 = layers[i];
            const ps = [_]hip.quant.Projection{ l0.k, l0.v };
            if (!(try o.projectGroup(thn, &ps, n, &outs))) {
                outs[0] = try o.project(thn, l0.k, n, false);
                outs[1] = try o.project(thn, l0.v, n, false);
            }
        }
        const k32 = try o.arena.of(f32, n * kvw);
        for (0..pair_n) |li| {
            const layer_idx = i + li;
            const keys = outs[li * 2];
            const values = outs[li * 2 + 1];
            try o.qkRope(keys, kvw, head, layers[layer_idx].k_norm, c.eps, n, c.kv_heads, head, head, c.theta, pos, k32, null, 0);
            if (parts.len > 1) {
                at = 0;
                var pi: usize = 0;
                while (pi < parts.len) {
                    const take_n = @min(dops.batch_max, parts.len - pi);
                    var batch: dops.RingPutBatch = .{ .count = @intCast(take_n) };
                    var sub_rows: usize = 0;
                    for (parts[pi..][0..take_n], 0..) |p, bi| {
                        const r = rings(c, p.ring, layer_idx);
                        batch.items[bi] = .{
                            .rk = r[0],
                            .rv = r[1],
                            .pos0 = @intCast(p.put),
                            .in_row = @intCast(sub_rows),
                            .n = @intCast(p.n),
                        };
                        sub_rows += p.n;
                    }
                    const v: Tensor = .{ .ptr = values.ptr + at * kvw * values.kind.size(), .kind = values.kind };
                    try dops.ringPutBatch(o, k32 + at * kvw * 4, v, batch, sub_rows, kvw, c.ringRows());
                    at += sub_rows;
                    pi += take_n;
                }
            } else {
                at = 0;
                for (parts) |p| {
                    const r = rings(c, p.ring, layer_idx);
                    const v: Tensor = .{ .ptr = values.ptr + at * kvw * values.kind.size(), .kind = values.kind };
                    try dops.ringPut(o, k32 + at * kvw * 4, v, r[0], r[1], p.n, kvw, p.put, c.ringRows());
                    at += p.n;
                }
            }
        }
        i += pair_n;
    }
}

/// The device addresses a frame leaves its drafts' candidates at; `chain_bytes > 0` when greedy chains ran on GPU.
pub const Out = struct { top_ids: u64, top_vals: u64, hp: u64, packed_bytes: usize = 0, chain_dev: u64 = 0, chain_bytes: usize = 0 };

/// Graph cache key for one captured drafter frame shape.
pub const Key = struct { streams: u16, block: u16, narrow: bool, chain_gpu: bool = false };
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
    chain_gpu: bool = false,

    pub fn run(r: Dispatch) anyerror!Out {
        r.arena.reset();
        return forwardChain(r.ops, r.net, r.layout, r.dev, r.streams, r.block, r.narrow, r.chain_gpu);
    }
};

/// Replays a cached HIP graph for `r`'s shape, captures on first sight, or falls back eagerly.
pub fn dispatch(graphs: *Graphs, enabled: bool, queued: *bool, r: Dispatch) !Out {
    if (enabled) {
        const key: Key = .{ .streams = @intCast(r.streams), .block = @intCast(r.block), .narrow = r.narrow, .chain_gpu = r.chain_gpu };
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
    return forwardChain(o, net, l, dev, streams, block, narrow, false);
}

/// Like `forward`, optionally running greedy chain selection on device inside the same stream/graph.
pub fn forwardChain(o: Ops, net: Net, l: Layout, dev: u64, streams: usize, block: usize, narrow: bool, chain_gpu: bool) !Out {
    const c = net.c;
    if (block < 2 or block > c.block) return error.BadDraftFrame;
    const B = streams * block;
    const rows = streams * (block - 1);
    const hd = c.hidden;
    const h = try take(o, net.act, B * hd);
    try o.embedRows(net.m.embed, dev + l.ids, B, h);
    const x = try take(o, net.act, B * hd);
    const h2 = try take(o, net.act, B * hd);
    const sl = if (narrow) shortlist.headSlices(net.m.head) else null;
    const fast_bf16 = o.fused() and net.act == .bf16 and net.w.layers.len > 0 and dops.fastBf16Fits(hd) and c.group % 8 == 0;
    const use_wmma = o.draftFused();
    const xin_persist = if (use_wmma) try take(o, net.act, B * hd) else Tensor{ .ptr = 0, .kind = net.act };
    const attn_dyn_buf: ?Tensor = if (use_wmma) try take(o, net.act, B * c.dynamic()) else null;
    const at: dops.Attention = .{
        .rows = B,
        .block_rows = block,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .ring_rows = c.ringRows(),
        .window = c.window,
        .layer = 0,
    };
    var attn_pre_fused = false;
    if (fast_bf16) {
        if (use_wmma and (try dops.rmsProjectDynConv(o, h, net.w.layers[0].input_norm, x, net.w.layers[0].attn_conv, net.w.layers[0].attn_base, xin_persist, attn_dyn_buf, B, hd, c.group, block, c.eps)) != null) {
            attn_pre_fused = true;
        } else try dops.rms(o, h, net.w.layers[0].input_norm, x, B, hd, c.eps);
    }
    for (net.w.layers, 0..) |w, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const xin = if (use_wmma) xin_persist else try take(o, net.act, B * hd);
        const dyn = if (attn_pre_fused) blk: {
            attn_pre_fused = false;
            break :blk attn_dyn_buf.?;
        } else blk: {
            if (!fast_bf16) try o.rms(h, w.input_norm, x, B, hd, c.eps);
            if (try dops.projectDynConv(o, x, w.attn_conv, w.attn_base, xin, B, hd, c.group, block)) |d| break :blk d;
            const d = try o.project(x, w.attn_conv, B, false);
            try dops.dynConv(o, x, d, w.attn_base, null, xin, B, hd, c.group, 0, block);
            break :blk d;
        };
        var outs: [4]Tensor = undefined;
        const q, const k, const v = if (try o.projectGroup(xin, &.{ w.q, w.k, w.v }, B, &outs))
            .{ outs[0], outs[1], outs[2] }
        else
            .{
                try o.project(xin, w.q, B, false),
                try o.project(xin, w.k, B, false),
                try o.project(xin, w.v, B, false),
            };
        const q32 = try o.arena.of(f32, B * c.qWidth());
        const k32 = try o.arena.of(f32, B * c.kvWidth());
        const pos = dev + l.pos;
        if (fast_bf16 and head == 128) {
            try dops.qkRope(o, q, k, w.q_norm, w.k_norm, c.eps, B, c.heads, c.kv_heads, c.theta, pos, q32, k32);
        } else {
            try o.qkRope(q, c.qWidth(), head, w.q_norm, c.eps, B, c.heads, head, head, c.theta, pos, q32, null, 0);
            try o.qkRope(k, c.kvWidth(), head, w.k_norm, c.eps, B, c.kv_heads, head, head, c.theta, pos, k32, null, 0);
        }
        const parts = dops.Partials.at(try o.arena.take(dops.Partials.bytes(B, c.heads)), B, c.heads);
        var shape = at;
        shape.layer = i;
        // the ring holds absorbed rows only (block keys come from k32 and v); causal masks block rows past local
        const att = try take(o, net.act, B * c.qWidth());
        try dops.attention(o, q32, k32, v, attentionMask(c.causal, dev, l), dev + l.segs, shape, parts, att);
        const min_in = if (use_wmma) xin_persist else try take(o, net.act, B * hd);
        const mdyn = if (use_wmma and fast_bf16) (try dops.projectN1RmsDynConv(o, att, w.o, dyn, w.attn_base, h, w.post_norm, h2, x, w.mlp_conv, w.mlp_base, min_in, null, B, hd, c.group, block, c.eps)) orelse blk: {
            const attn = try o.project(att, w.o, B, false);
            if (try dops.projectRmsDynConv(o, attn, dyn, w.attn_base, h, w.post_norm, h2, x, w.mlp_conv, w.mlp_base, min_in, null, B, hd, c.group, block, c.eps)) |d| break :blk d;
            try dops.dynConvRms(o, attn, dyn, w.attn_base, h, w.post_norm, h2, x, B, hd, c.group, block, c.eps);
            if (try dops.projectDynConv(o, x, w.mlp_conv, w.mlp_base, min_in, B, hd, c.group, block)) |d| break :blk d;
            const d = try o.project(x, w.mlp_conv, B, false);
            try dops.dynConv(o, x, d, w.mlp_base, null, min_in, B, hd, c.group, 0, block);
            break :blk d;
        } else blk: {
            const attn = try o.project(att, w.o, B, false);
            if (fast_bf16) {
                try dops.dynConvRms(o, attn, dyn, w.attn_base, h, w.post_norm, h2, x, B, hd, c.group, block, c.eps);
            } else {
                try dops.dynConv(o, attn, dyn, w.attn_base, h, h2, B, hd, c.group, 1, block);
                try o.rms(h2, w.post_norm, x, B, hd, c.eps);
            }
            if (try dops.projectDynConv(o, x, w.mlp_conv, w.mlp_base, min_in, B, hd, c.group, block)) |d| break :blk d;
            const d = try o.project(x, w.mlp_conv, B, false);
            try dops.dynConv(o, x, d, w.mlp_base, null, min_in, B, hd, c.group, 0, block);
            break :blk d;
        };
        const act = if (try o.projectPairSilu(min_in, w.gate, w.up, B)) |a| a else blk: {
            const gate, const up = if (try o.projectGroup(min_in, &.{ w.gate, w.up }, B, &outs))
                .{ outs[0], outs[1] }
            else
                .{ try o.project(min_in, w.gate, B, false), try o.project(min_in, w.up, B, false) };
            const a = try take(o, net.act, B * c.intermediate);
            try o.siluMul(gate, up, a, B * c.intermediate);
            break :blk a;
        };
        if (use_wmma and fast_bf16) {
            if (i + 1 < net.w.layers.len) {
                const nw = net.w.layers[i + 1];
                if ((try dops.projectN1RmsDynConv(o, act, w.down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, nw.attn_conv, nw.attn_base, xin_persist, attn_dyn_buf, B, hd, c.group, block, c.eps)) != null) {
                    attn_pre_fused = true;
                } else {
                    const down = try o.project(act, w.down, B, false);
                    if ((try dops.projectRmsDynConv(o, down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, nw.attn_conv, nw.attn_base, xin_persist, attn_dyn_buf, B, hd, c.group, block, c.eps)) != null) {
                        attn_pre_fused = true;
                    } else try dops.dynConvRms(o, down, mdyn, w.mlp_base, h2, nw.input_norm, h, x, B, hd, c.group, block, c.eps);
                }
            } else if (!(try dops.projectN1RmsTail(o, act, w.down, mdyn, w.mlp_base, h2, net.w.final_norm, null, x, B, hd, c.group, block, true, c.eps))) {
                const down = try o.project(act, w.down, B, false);
                try dops.dynConvMaskRms(o, down, mdyn, w.mlp_base, h2, net.w.final_norm, x, streams, hd, c.group, block, c.eps);
            }
        } else {
            const down = try o.project(act, w.down, B, false);
            if (fast_bf16) {
                if (i + 1 < net.w.layers.len) {
                    try dops.dynConvRms(o, down, mdyn, w.mlp_base, h2, net.w.layers[i + 1].input_norm, h, x, B, hd, c.group, block, c.eps);
                } else {
                    try dops.dynConvMaskRms(o, down, mdyn, w.mlp_base, h2, net.w.final_norm, x, streams, hd, c.group, block, c.eps);
                }
            } else try dops.dynConv(o, down, mdyn, w.mlp_base, h2, h, B, hd, c.group, 1, block);
        }
    }
    // the draft rows: every stream's block but its pending row, final-normed, through the target's head
    if (!fast_bf16) {
        const masked = try take(o, net.act, rows * hd);
        try dops.maskRows(o, h, masked, streams, hd, block);
        try o.rms(masked, net.w.final_norm, x, rows, hd, c.eps);
    }
    const ol = OutLayout.of(rows, c.topk, c.rank);
    const out_dev = try o.arena.take(ol.total);
    const top_ids = out_dev + ol.top_ids;
    const top_vals = out_dev + ol.top_vals;
    if (sl) |s| {
        var outs: [4]Tensor = undefined;
        const head_logits, const tail_logits = if (try o.projectGroup(x, &.{ s.head, s.tail }, rows, &outs))
            .{ outs[0], outs[1] }
        else
            .{ try o.project(x, s.head, rows, false), try o.project(x, s.tail, rows, false) };
        try o.topkRows(head_logits, rows, s.head.n, dev + l.ks, c.topk, top_ids, top_vals);
        try o.topkMergeTail(tail_logits, rows, s.tail.n, s.tail_lo, dev + l.ks, c.topk, top_ids, top_vals);
    } else {
        const logits = try o.project(x, net.m.head, rows, false);
        try o.topkRows(logits, rows, net.m.head.n, dev + l.ks, c.topk, top_ids, top_vals);
    }
    const hp_dst = out_dev + ol.hp;
    const into_ok = try o.projectInto(x, net.w.selector, rows, .{ .ptr = hp_dst, .kind = net.act });
    const hp_ptr = if (into_ok) hp_dst else (try o.project(x, net.w.selector, rows, false)).ptr;
    if (chain_gpu and net.w.predecessor_dev != 0 and net.w.successor_dev != 0) {
        const cl = ChainOutLayout.of(streams, block - 1);
        const chain_dev = try o.arena.take(cl.total);
        try dops.chainProbs(o, dev + l.ids, top_ids, top_vals, hp_ptr, net.w.predecessor_dev, net.w.successor_dev, streams, block, block - 1, c.topk, c.rank, c.vocab, chain_dev + cl.ids, chain_dev + cl.probs, chain_dev + cl.status);
        return .{ .top_ids = top_ids, .top_vals = top_vals, .hp = hp_ptr, .packed_bytes = if (into_ok) ol.total else 0, .chain_dev = chain_dev, .chain_bytes = cl.total };
    }
    return .{ .top_ids = top_ids, .top_vals = top_vals, .hp = hp_ptr, .packed_bytes = if (into_ok) ol.total else 0 };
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
    try std.testing.expect(l.pos >= l.ids + 4 * 24 and l.mask >= l.pos + 4 * 24 and l.segs >= l.mask + 4 * 24);
    try std.testing.expect(l.ks >= l.segs + 24 * 3);
    try std.testing.expect(l.absorb >= l.ks + 4 * 21 and l.top_ids >= l.absorb + 4 * 2048);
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
