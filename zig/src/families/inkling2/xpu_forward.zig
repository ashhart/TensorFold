//! Inkling 2 on the Intel GPU: the 48-visit forward in loop_engine.zig's order over the glue, loop and attention plans.
const std = @import("std");
const config = @import("config.zig");
const glue = @import("xpu_glue.zig");
const attention = @import("xpu_attention.zig");
const loop = @import("xpu_loop.zig");
const proj = glue.proj;
const prompt_proj = @import("xpu_proj_prompt.zig");
const sc = @import("xpu_forward_scratch.zig");
const experts_max_rows = @import("xpu_experts.zig").max_rows;

pub const Ptr = glue.Ptr;
pub const Scratch = sc.Scratch;
pub const Sizes = sc.Sizes;

/// One stream's rows in a call: its state slot, the position of its first row and its tokens.
pub const Chain = struct { slot: u32, p0: u32, tokens: []const u32 };

/// What a call keeps from its stream: per visit the key and value caches and the four conv states, over all slots.
pub const State = struct {
    k: []const Ptr,
    v: []const Ptr,
    conv: []const [4]Ptr, // key, value, attention, mlp
    global: attention.Layer,
    sliding: attention.Layer,
    slot_elems: [2]usize, // bf16 elements a slot's K (or V) spans in a global and in a sliding layer
    log: Ptr = null, // the conv logs of a recorded window: Geometry.logOffset
    slots: u32 = 1,
};

/// The routed experts of a layer: from the normed rows and their picks, the experts' rows in `eo` [rows][topk][hidden].
pub const Experts = struct {
    ctx: *anyopaque,
    run: *const fn (ctx: *anyopaque, layer: u32, x: Ptr, pick: Ptr, rows: u32, eo: Ptr) anyerror!void,
    decode_rows: u32, // calls of up to this many rows run with no host round trip, so a graph may capture them
};

/// A picture's rows (BF16 on the card) that replace the call's embedded rows from `row`.
pub const ImageRows = struct { row: u32, rows: u32, ptr: Ptr };

/// A draft head's tap rows: a slot's four planes (`flat`: one chain's, from `base`); `chains` bit i: chain i.
pub const Taps = struct { base: u64, plane: usize, rows: u32, visits: [3]u32, chains: u32 = std.math.maxInt(u32), flat: bool = false };

/// Logits of `heads` rows from `head0` (none: the final mix alone); `stop` > 0 leaves the stream before visit stop - 1.
pub const Head = struct { head0: u32 = 0, heads: u32 = 0, record: bool = false, stop: u32 = 0, images: []const ImageRows = &.{}, taps: ?Taps = null };

fn p(a: u64) Ptr {
    return @ptrFromInt(a);
}

fn back(a: u64, bytes: usize) Ptr {
    return @ptrFromInt(a - bytes);
}

/// Dev: the kernel loader of the four plans, plus `copy(s, dst, src, bytes)` and `put(s, dst, bytes)`.
pub fn Forward(comptime Dev: type) type {
    return struct {
        pub const G = glue.Glue(Dev);
        pub const L = loop.Loop(Dev);
        pub const A = attention.Attention(Dev);
        pub const P = prompt_proj.Prompt(Dev);

        pub const Kernels = struct {
            glue: G.Kernels,
            loop: L.Kernels,
            attn: [2]A.Kernels, // global and sliding layers: their bias extents may differ
            prompt: ?P = null,
        };

        /// The rows of a call as the kernels read them, after the tables are on the card.
        const Frame = struct {
            rows: u32,
            streams: u32,
            tiles: u32,
            last_pos: u32,
            prompt: bool,
            max_rows: u32,
        };

        /// Uploads the row tables of `chains` and returns what the visits need of them.
        fn stage(s: Dev.Stream, c: config.Text, ag: attention.Geometry, st: *const State, x: *const Scratch, chains: []const Chain) !Frame {
            if (chains.len == 0 or chains.len > sc.max_streams) return error.Inkling2Streams;
            var ids: [2048]i32 = undefined;
            var pos: [2048]i32 = undefined;
            var seg_of: [2048]i32 = undefined;
            var segs: [2][sc.max_streams]attention.Seg = undefined;
            var csegs: [sc.max_streams]glue.ConvSeg = undefined;
            var rows: u32 = 0;
            var last: u32 = 0;
            var widest: u32 = 0;
            for (chains, 0..) |ch, i| {
                const n: u32 = @intCast(ch.tokens.len);
                if (n == 0 or rows + n > x.rows or rows + n > ids.len) return error.Inkling2Rows;
                for (chains[0..i]) |o| if (o.slot == ch.slot) return error.Inkling2Streams;
                if (ch.slot >= st.slots) return error.Inkling2Streams;
                for (ch.tokens, 0..) |t, j| {
                    if (t >= c.vocab) return error.Inkling2Token;
                    ids[rows + j] = @intCast(t);
                    pos[rows + j] = @intCast(ch.p0 + j);
                    seg_of[rows + j] = @intCast(i);
                }
                for (0..2) |kind| segs[kind][i] = .{ .row0 = @intCast(rows), .n = @intCast(n), .p0 = @intCast(ch.p0), .off = @intCast(ch.slot * st.slot_elems[kind]) };
                csegs[i] = .{ .row0 = @intCast(rows), .n = @intCast(n), .slot = @intCast(ch.slot) };
                rows += n;
                last = @max(last, ch.p0 + n - 1);
                widest = @max(widest, n);
            }
            const prompt = attention.isPrompt(rows);
            if (prompt and chains.len != 1) return error.Inkling2Streams;
            const tile_rows = ag.tileRows(prompt);
            var tiles: [2048 + sc.max_streams]attention.Tile = undefined;
            const n_tiles = try attention.tiles(segs[0][0..chains.len], tile_rows, &tiles);
            try Dev.put(s, x.ids, std.mem.sliceAsBytes(ids[0..rows]));
            try Dev.put(s, x.pos, std.mem.sliceAsBytes(pos[0..rows]));
            try Dev.put(s, x.seg_of, std.mem.sliceAsBytes(seg_of[0..rows]));
            for (0..2) |kind| try Dev.put(s, x.segs[kind], std.mem.sliceAsBytes(segs[kind][0..chains.len]));
            try Dev.put(s, x.csegs, std.mem.sliceAsBytes(csegs[0..chains.len]));
            try Dev.put(s, x.tiles, std.mem.sliceAsBytes(tiles[0..n_tiles]));
            return .{ .rows = rows, .streams = @intCast(chains.len), .tiles = @intCast(n_tiles), .last_pos = last, .prompt = prompt, .max_rows = widest };
        }

        /// Tap `tap` of each wanted chain: its rows of `src` (rows of `h` bf16) into the slot's plane.
        fn capture(s: Dev.Stream, tp: Taps, chains: []const Chain, src: Ptr, tap: usize, h: usize) !void {
            var row: usize = 0;
            for (chains, 0..) |ch, i| {
                const n = ch.tokens.len;
                defer row += n;
                if (tp.chains >> @intCast(i) & 1 == 0) continue;
                if (n > tp.rows) return error.Inkling2Taps;
                const dst = tp.base + ((if (tp.flat) 0 else @as(usize, ch.slot) * 4) + tap) * tp.plane;
                try Dev.copy(s, p(dst), glue.at(src, row * h * 2), n * h * 2);
            }
        }

        /// One weight over the rows: the decode projection up to `glue.proj_rows` rows, else the prompt one.
        pub fn project(k: *const Kernels, s: Dev.Stream, w: glue.Weight, x: [3]Ptr, out: Ptr, cols: u32, rows: u32, runs: []const proj.Run) !void {
            if (rows <= glue.proj_rows) return G.project(&k.glue, s, w, x, out, cols, rows);
            const pk = if (k.prompt) |*pp| pp else return error.Inkling2PromptKernels;
            return pk.project(s, w, x, out, cols, rows, runs);
        }

        /// The 48 visits and the final mix over the chains' rows (`loaded`: `Xpu.Loaded`); `head` asks for logits.
        pub fn run(k: *const Kernels, s: Dev.Stream, loaded: anytype, state: *const State, x: *const Scratch, ex: Experts, chains: []const Chain, head: Head) !void {
            if (comptime @hasDecl(Dev, "replay")) try Dev.replay.healthy();
            var recorded = state.*;
            if (!head.record) recorded.log = null;
            const st = &recorded;
            const f = try stage(s, loaded.text.c.text, k.attn[1].geometry, st, x, chains);
            if (comptime @hasDecl(Dev, "replay")) if (replayKey(st, head, f, chains, ex)) |key| {
                if (try Dev.replay.play(s, key)) return;
                if (Dev.replay.record(s, key)) {
                    body(k, s, loaded, st, x, ex, chains, head, f) catch |e| {
                        Dev.replay.drop(s);
                        return e;
                    };
                    if (try Dev.replay.finish(s)) return;
                }
            };
            return body(k, s, loaded, st, x, ex, chains, head, f);
        }

        /// A key fixes the call's launches: decode windows the grouped experts take with no readback, no pictures.
        fn replayKey(st: *const State, head: Head, f: Frame, chains: []const Chain, ex: Experts) ?Dev.replay.Key {
            if (f.prompt or f.rows > @min(experts_max_rows, ex.decode_rows)) return null;
            if (head.images.len != 0 or head.stop != 0) return null;
            var taps: ?Dev.replay.Taps = null;
            if (head.taps) |tp| {
                if (tp.flat) return null;
                var t: Dev.replay.Taps = .{ .base = tp.base, .plane = tp.plane, .rows = tp.rows, .visits = tp.visits, .chains = tp.chains, .slots = @splat(0), .lens = @splat(0) };
                for (chains, 0..) |ch, i| {
                    t.slots[i] = @intCast(ch.slot);
                    t.lens[i] = @intCast(ch.tokens.len);
                }
                taps = t;
            }
            const last = @as(usize, f.last_pos) + 1;
            return .{
                .taps = taps,
                .rows = f.rows,
                .streams = f.streams,
                .tiles = f.tiles,
                .max_rows = f.max_rows,
                .heads = head.heads,
                .head0 = head.head0,
                .record = head.record,
                .global_stride = attention.slotsFor(st.global, last),
                .sliding_stride = attention.slotsFor(st.sliding, last),
            };
        }

        fn body(k: *const Kernels, s: Dev.Stream, loaded: anytype, st: *const State, x: *const Scratch, ex: Experts, chains: []const Chain, head: Head, f: Frame) !void {
            const w = &loaded.text;
            const c = w.c.text;
            const g = k.glue.geometry;
            const lp = c.loop orelse return error.Inkling2LoopRequired;
            const rows = f.rows;
            const h: usize = g.hidden;
            const rb = @as(usize, rows) * h * 2;
            const fb = @as(usize, rows) * h * 4;
            try G.embed(&k.glue, s, rows, x.ids, p(w.embed), p(w.embed_norm), x.partial[0], c.eps);
            if (head.images.len > 0) {
                if (chains.len != 1) return error.Inkling2ImageRows;
                for (head.images) |im| {
                    if (!imageFits(im.row, im.rows, rows)) return error.Inkling2ImageRows;
                    try Dev.copy(s, @ptrFromInt(@intFromPtr(x.partial[0]) + @as(usize, im.row) * h * 2), im.ptr, @as(usize, im.rows) * h * 2);
                }
            }
            var cur: usize = 0;
            var n_blocks: u32 = 0;
            var core_bounds: u32 = 0;
            for (lp.core_start..lp.core_end) |i| core_bounds += @intFromBool(w.p.at(@intCast(i)).boundary);
            const msg_blocks: u32 = core_bounds -| 1; // the first loop pass's own block is never a source
            if (msg_blocks > 1) return error.Inkling2Blocks;
            for (w.p.visits[0..w.p.n_visits], 0..) |visit, vi| {
                const layer = w.p.at(visit.layer);
                const lw = &w.layers[visit.layer];
                const partial = x.partial[cur];
                const next = x.partial[1 - cur];
                if (visit.pass >= 2 and visit.layer == lp.core_start) {
                    try Dev.copy(s, partial, x.prelude, rb);
                    n_blocks = 1;
                }
                if (head.taps) |tp| for (tp.visits, 0..) |tv, tap| if (tv == vi) try capture(s, tp, chains, partial, tap, h);
                if (head.stop != 0 and vi + 1 == head.stop) break;
                const messages = visit.hasMessages();
                if (messages and visit.layer == lp.core_start) try L.message(&k.loop, s, .{
                    .rows = rows,
                    .layers = lp.core_end - lp.core_start,
                    .l0 = 0,
                    .blocks = msg_blocks,
                    .states = if (msg_blocks == 0) null else x.bank[0],
                    .last = x.bank[1],
                    .qa = p(w.cross_qm),
                    .qb = p(w.cross_kv),
                    .out = x.msg,
                    .rinv = x.mrinv,
                });
                const core_j: usize = if (messages) visit.layer - lp.core_start else 0;
                const nq: u32 = if (layer.kind == .global) 3 else 1;
                const global = layer.kind == .global;
                const kind: usize = @intFromBool(!global);
                const msg = at(x.msg, core_j * loop.per_layer * fb);
                const mrinv = at(x.mrinv, core_j * loop.per_layer * @as(usize, rows) * 4);
                const norms = [1]u64{if (global) @intFromPtr(x.norm3[visit.layer]) else lw.attn.norms[0]};
                const norm_stride: i64 = if (global) @intCast(h) else 0;
                const query = p(w.attn_queries[visit.layer]);
                // the attention input
                const sep = global or messages;
                if (messages) {
                    try G.mix(&k.glue, s, .{ .rows = rows, .blocks = n_blocks, .states = x.blocks, .p16 = partial, .query = query, .queries = nq, .h = x.raw, .norm_w = p(norms[0]), .norm_stride = norm_stride, .rinv = x.rinv });
                    try gates3(k, s, lw, x, rows, msg, mrinv, global);
                    try G.mix(&k.glue, s, .{ .rows = rows, .blocks = 0, .states = null, .p32 = x.hp, .queries = 3, .norm_w = p(norms[0]), .norm_stride = norm_stride, .out = x.xn });
                } else {
                    try G.mix(&k.glue, s, .{
                        .rows = rows,
                        .blocks = n_blocks,
                        .states = x.blocks,
                        .p16 = partial,
                        .query = if (layer.attn_queries == 0) null else query,
                        .queries = nq,
                        .h = if (layer.attn_queries == 0) null else x.raw,
                        .norm_w = p(norms[0]),
                        .norm_stride = norm_stride,
                        .out = x.xn,
                    });
                }
                const xq = x.xn;
                const xk = if (sep) at(x.xn, rb) else xq;
                const xv = if (sep) at(x.xn, 2 * rb) else xq;
                const joined = loaded.attn[visit.layer];
                var segbuf: [8]proj.Seg = undefined;
                const psegs = proj.attention(g.heads, g.kv_heads, global, &segbuf);
                var runbuf: [8]proj.Run = undefined;
                const sl = glue.Slices.of(g, rows);
                const jw: glue.Weight = .{ .w = p(joined.w), .tiles = p(joined.tiles), .n_tiles = joined.n_tiles };
                try project(k, s, jw, .{ xq, xk, xv }, x.pj, g.hidden, rows, proj.runs(psegs, &runbuf));
                // key and value convs
                const cs = st.conv[visit.cache_slot];
                const dyn: [2]Ptr = if (global) .{ at(x.pj, sl.dynk), at(x.pj, sl.dynv) } else .{ null, null };
                for (0..2) |side| try G.conv(&k.glue, s, .{
                    .mode = .kv,
                    .width = g.kvWidth(),
                    .x = at(x.pj, if (side == 0) sl.k else sl.v),
                    .w = p(if (side == 0) lw.attn.k_conv else lw.attn.v_conv),
                    .dyn = dyn[side],
                    .state = cs[side],
                    .out = if (side == 0) x.k_conv else x.v_conv,
                    .segs = x.csegs,
                    .n_segs = f.streams,
                    .max_rows = f.max_rows,
                    .log = convLog(st, g, visit.cache_slot, @intCast(side)),
                });
                // attention
                const al = if (global) st.global else st.sliding;
                const r: attention.Rows = .{
                    .rows = rows,
                    .pos = x.pos,
                    .seg_of = x.seg_of,
                    .segs = x.segs[kind],
                    .tiles = x.tiles,
                    .n_tiles = f.tiles,
                    .last_pos = f.last_pos,
                    .streams = f.streams,
                    .row0 = 0,
                };
                const cache: attention.Cache = .{ .k = st.k[visit.cache_slot], .v = st.v[visit.cache_slot] };
                const stride = attention.slotsFor(al, @as(usize, f.last_pos) + 1);
                try A.prep(&k.attn[kind], s, r, al, attention.Prep.fromText(c), .{ at(x.pj, sl.q), x.k_conv, x.v_conv, at(x.pj, sl.rel) }, .{ p(lw.attn.q_scale), p(lw.attn.rel_scale) }, x.q, x.rel, cache);
                try A.relTable(&k.attn[kind], s, r, x.rel, p(lw.attn.rel_proj), x.tab);
                try A.attend(&k.attn[kind], s, r, al, .{ .o = x.part_o, .ml = x.part_ml, .stride = stride, .entries = x.entries }, x.q, cache, x.tab, at(x.pj, sl.sink), at(x.pj, sl.gate), x.aout);
                var wbuf: [8]proj.Run = undefined;
                const wo: glue.Weight = .{ .w = p(lw.attn.wo), .tiles = p(loaded.wo_tiles), .n_tiles = g.hidden / 16 };
                try project(k, s, wo, .{ x.aout, x.aout, x.aout }, x.oout, g.queryWidth(), rows, proj.whole(wo.n_tiles, &wbuf));
                if (layer.boundary) {
                    try Dev.copy(s, at(x.blocks, n_blocks * rb), partial, rb);
                    n_blocks += 1;
                }
                try G.conv(&k.glue, s, .{
                    .mode = .attention,
                    .width = g.hidden,
                    .x = x.oout,
                    .w = p(lw.attn_conv),
                    .state = cs[2],
                    .base = if (layer.boundary) null else partial,
                    .resid = x.t,
                    .segs = x.csegs,
                    .n_segs = f.streams,
                    .max_rows = f.max_rows,
                    .log = convLog(st, g, visit.cache_slot, 2),
                });
                // the mlp input and the experts
                const mq = p(w.mlp_queries[visit.layer]);
                if (messages) {
                    try G.mix(&k.glue, s, .{ .rows = rows, .blocks = n_blocks, .states = x.blocks, .p32 = x.t, .query = mq, .queries = 1, .h = x.raw, .norm_w = p(lw.mlp_norm), .norm_stride = 0, .rinv = x.rinv });
                    try gate(k, s, lw, x, rows, 3, msg, mrinv, 0, false);
                    try G.mix(&k.glue, s, .{ .rows = rows, .blocks = 0, .states = null, .p32 = x.hp, .queries = 1, .norm_w = p(lw.mlp_norm), .norm_stride = 0, .out = x.xn });
                } else {
                    try G.mix(&k.glue, s, .{ .rows = rows, .blocks = n_blocks, .states = x.blocks, .p32 = x.t, .query = mq, .queries = 1, .h = x.raw, .norm_w = p(lw.mlp_norm), .norm_stride = 0, .out = x.xn });
                }
                try G.router(&k.glue, s, rows, x.xn, p(lw.router), x.scores);
                try G.topk(&k.glue, s, rows, x.scores, p(lw.router_bias), x.pick, x.wts, c.route_scale);
                try ex.run(ex.ctx, visit.layer, x.xn, x.pick, rows, x.eo);
                try G.conv(&k.glue, s, .{
                    .mode = .mlp,
                    .width = g.hidden,
                    .x = null,
                    .w = p(lw.mlp_conv),
                    .state = cs[3],
                    .resid = x.t,
                    .out = next,
                    .eo = x.eo,
                    .ew = x.wts,
                    .segs = x.csegs,
                    .n_segs = f.streams,
                    .max_rows = f.max_rows,
                    .log = convLog(st, g, visit.cache_slot, 3),
                });
                cur = 1 - cur;
                if (visit.layer + 1 == lp.core_start) try Dev.copy(s, x.prelude, next, rb);
                if (visit.pass > 0 and visit.pass < lp.passes and visit.layer + 1 == lp.core_end) {
                    try Dev.copy(s, x.bank[0], at(x.blocks, (n_blocks - 1) * rb), rb);
                    try Dev.copy(s, x.bank[1], next, rb);
                }
            }
            if (head.stop != 0) return Dev.copy(s, x.hidden, x.partial[cur], rb);
            if (head.heads == 0 and head.taps == null) return;
            const norm: u64 = w.norm;
            try G.mix(&k.glue, s, .{
                .rows = rows,
                .blocks = n_blocks,
                .states = x.blocks,
                .p16 = x.partial[cur],
                .query = p(w.output_query),
                .queries = 1,
                .h = x.raw,
                .norm_w = p(norm),
                .norm_stride = 0,
                .out = x.hidden,
            });
            if (head.taps) |tp| try capture(s, tp, chains, x.hidden, 3, h);
            if (head.heads == 0) return;
            const unembed: glue.Weight = .{ .w = p(w.unembed), .tiles = p(loaded.head_tiles), .n_tiles = g.vocab / 16 };
            try G.head(&k.glue, s, .{
                .rows = head.heads,
                .x = at(x.hidden, @as(usize, head.head0) * h * 2),
                .w = unembed,
                .logits = x.logits,
                .capped = x.capped,
                .best = x.best,
                .best_id = x.best_id,
                .top_v = x.top_v,
                .top_id = x.top_id,
            }, c.logit_cap);
        }

        /// Copies each global layer's q, k and v input norms side by side, as the mix reads them: `x.norm3`.
        pub fn stackNorms(s: Dev.Stream, loaded: anytype, x: *Scratch, a: anytype) !void {
            const w = &loaded.text;
            const bytes: usize = w.c.text.hidden * 2;
            for (0..w.c.text.layers) |i| {
                if (!config.isGlobal(@intCast(i))) continue;
                const dst = try a.alloc(3 * bytes);
                for (w.layers[i].attn.norms, 0..) |n, j| try Dev.copy(s, at(dst, j * bytes), p(n), bytes);
                x.norm3[i] = dst;
            }
        }

        /// The conv log of conv `kind` of a visit when the state keeps them, else null.
        fn convLog(st: *const State, g: glue.Geometry, visit: u32, kind: u32) Ptr {
            if (st.log == null) return null;
            return at(st.log, g.logOffset(visit, kind, st.slots));
        }

        /// The attention, key and value gates as one down and one output launch when their weights are adjacent.
        fn gates3(k: *const Kernels, s: Dev.Stream, lw: anytype, x: *const Scratch, rows: u32, msg: Ptr, mrinv: Ptr, stacked: bool) !void {
            const g = k.loop.geometry;
            const ctl = lw.controllers;
            const down_gate = g.downBytes() / loop.per_layer;
            const up_gate = g.upBytes() / loop.per_layer;
            for (1..3) |r| {
                if (ctl[r].down != ctl[0].down + r * down_gate or ctl[r].forget != ctl[0].forget + r * up_gate or ctl[r].gain != ctl[0].gain + r * up_gate) {
                    for (0..3) |role| try gate(k, s, lw, x, rows, role, msg, mrinv, if (stacked) role else 0, stacked);
                    return;
                }
            }
            try L.gateDown(&k.loop, s, .{
                .rows = rows,
                .gates = 3,
                .g0 = 0,
                .h = x.raw,
                .h_stride = if (stacked) @as(i64, rows) * g.hidden else 0,
                .rh = x.rinv,
                .rh_stride = if (stacked) @as(i64, rows) else 0,
                .m = msg,
                .rm = mrinv,
                .d = p(ctl[0].down),
                .gout = x.gout,
            });
            try L.gateUp(&k.loop, s, .{
                .rows = rows,
                .gates = 3,
                .g0 = 0,
                .gin = x.gout,
                .forget = p(ctl[0].forget),
                .gain = p(ctl[0].gain),
                .h = x.raw,
                .h_stride = if (stacked) @as(i64, rows) * g.hidden else 0,
                .m = msg,
                .out = x.hp,
            });
        }

        /// One message gate (attention, key, value or mlp) over the raw mixed rows: down, then its output into `hp`.
        fn gate(k: *const Kernels, s: Dev.Stream, lw: anytype, x: *const Scratch, rows: u32, role: usize, msg: Ptr, mrinv: Ptr, mixed: usize, stacked: bool) !void {
            const g = k.loop.geometry;
            const fb = @as(usize, rows) * g.hidden * 4;
            const ctl = lw.controllers[role];
            const down_gate = g.downBytes() / loop.per_layer;
            const up_gate = g.upBytes() / loop.per_layer;
            const h_in = at(x.raw, if (stacked) mixed * fb else 0);
            const rh_in = at(x.rinv, if (stacked) mixed * @as(usize, rows) * 4 else 0);
            try L.gateDown(&k.loop, s, .{
                .rows = rows,
                .gates = 1,
                .g0 = @intCast(role),
                .h = h_in,
                .h_stride = 0,
                .rh = rh_in,
                .rh_stride = 0,
                .m = msg,
                .rm = mrinv,
                .d = back(ctl.down, role * down_gate),
                .gout = x.gout,
            });
            try L.gateUp(&k.loop, s, .{
                .rows = rows,
                .gates = 1,
                .g0 = @intCast(role),
                .gin = x.gout,
                .forget = back(ctl.forget, role * up_gate),
                .gain = back(ctl.gain, role * up_gate),
                .h = h_in,
                .h_stride = 0,
                .m = msg,
                .out = at(x.hp, if (role < 3) role * fb else 0),
            });
        }

        fn at(a: Ptr, bytes: usize) Ptr {
            return glue.at(a, bytes);
        }

        pub fn load(ctx: *const Dev.Context, images: Images, c: config.Text, prompt: bool) !Kernels {
            const gg = try glue.Geometry.fromText(c);
            const variant = gg.variant() orelse return error.Inkling2Geometry; // the images are chosen by it
            const gag = try attention.Geometry.forImage(c, true, variant);
            const gal = try attention.Geometry.forImage(c, false, variant);
            var gk = try G.Kernels.load(ctx, images.glue, gg);
            errdefer gk.unload();
            var lk = try L.Kernels.load(ctx, images.loop, try loop.Geometry.fromText(c));
            errdefer lk.unload();
            var ag = try A.Kernels.load(ctx, images.attention[0], gag);
            errdefer ag.unload();
            var al = try A.Kernels.load(ctx, images.attention[1], gal);
            errdefer al.unload();
            const pk: ?P = if (prompt) try P.load(ctx, images.proj_p) else null;
            return .{ .glue = gk, .loop = lk, .attn = .{ ag, al }, .prompt = pk };
        }

        pub fn unload(k: *Kernels) void {
            if (k.prompt) |*pp| pp.unload();
            for (&k.attn) |*a| a.unload();
            k.loop.unload();
            k.glue.unload();
        }

        pub const Images = struct { glue: []const u8, loop: []const u8, attention: [2][]const u8, proj_p: []const u8 };
    };
}

/// A picture's `n` rows from `row` lie within a chunk of `rows`, compared without the sum (which may wrap in u32).
pub fn imageFits(row: u32, n: u32, rows: u32) bool {
    return n != 0 and row <= rows and n <= rows - row;
}
