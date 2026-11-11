const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The head's work over a sequence: prompt passes, forward, chains, verify windows.

        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const plan = @import("cuda_mtp_plan.zig");
        const roll = @import("cuda_mtp_roll.zig").NS(S);
        const pieces = @import("cuda_mtp_pieces.zig").NS(S);
        const draw = @import("cuda_mtp_draw.zig").NS(S);
        const graph_tail = @import("cuda_graph_tail.zig").NS(S);
        const module = @This();

        /// One group of lanes in the batched head's pass: the lanes' drafts, their rows and whether the head scores.
        const Group = struct {
            ds: []const *Draft,
            nexts: []const []const u32,
            rows: []const u64,
            scores: bool,
        };

        const dims = wt.dims;
        const streams = wt.streams;
        const wide = wt.wide;
        const vocab = wt.vocab;
        const eps = wt.eps;
        const layers_n = wt.layers_n;
        const linear_n = wt.linear_n;
        const state_n = wt.state_n;
        const out_sk = wt.out_sk;
        const kv_heads = wt.kv_heads;
        const head_dim = wt.head_dim;
        const index_dim = wt.index_dim;
        const ple_tail_n = wt.ple_tail_n;
        const Q4 = wt.Q4;
        const HcW = wt.HcW;
        const max_chain = mtp.max_chain;
        const proj_bytes = mtp.proj_bytes;
        const fc_sk = mtp.fc_sk;
        const piece_rows = mtp.piece_rows;
        const pss_n = mtp.pss_n;
        /// Streams one batched head pass drafts for at most.
        pub const max_lanes: usize = 16;
        const Head = mtp.Head;
        const Draft = mtp.Draft;
        const kv_pieces = @import("core").kv_pool.pieces;
        const Chain = mtp.Chain;
        const Pick = mtp.Pick;
        const Sampling = mtp.Sampling;
        const promote = mtp.promote;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        /// A lane of the head's grouped pass: its draft's cache and pages.
        fn headLane(d: *Draft, rows: usize, score_rows: u64) batch.Lane {
            return .{ .seq = .{ .media = null, .conv = &.{}, .state = &.{}, .kc = (&d.kc)[0..1], .vc = (&d.vc)[0..1], .ikc = (&d.ikc)[0..1], .pooled = (&d.pooled)[0..1], .pg = d.pg, .tail = d.kc, .history = &d.unused_history, .cap = d.cap, .scores = score_rows }, .pos = d.len, .rows = rows };
        }

        fn copyAsync(stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
            if (n == 0) return;
            const d = stream.d;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
        }

        fn download(stream: cuda.Stream, dst: []u8, src: u64) !void {
            const d = stream.d;
            try stream.synchronize();
            try cuda.memory.download(d, src, std.mem.sliceAsBytes(dst)[0..dst.len]);
        }

        /// An owner can mirror main-model mutations to a peer without exposing device pointers on the control wire.
        pub const Main = struct {
            ptr: *anyopaque,
            forward: *const fn (*anyopaque, *prompt.Seq, []const u32, batch.Hooks) anyerror!void,
            verify: *const fn (*anyopaque, *prompt.Seq, *Draft, []const u32) anyerror!void,
            rollback: *const fn (*anyopaque, *prompt.Seq, *Draft, usize) anyerror!void,
        };

        /// Tail work only on one GPU; rank-side Ops has no head, so its eager pass and draw keep their own reductions.
        fn verifyTail(o: anytype, seq: *prompt.Seq, d: *Draft, ids: []const u32, hooks: batch.Hooks, keeps: bool) !void {
            const n = ids.len;
            const ahead = d.best_ahead;
            d.best_ahead = false;
            d.best_queued = false;
            if (graph_tail.on() and o.e.collective == null) {
                // the same copies and row best in the same order, inside the window's graph when it has one
                var tail: graph_tail.Tail = .{};
                if (keeps) {
                    tail.before = .{ .dst = d.saved_tail, .src = seq.tail.ptr, .n = ple_tail_n * wide * 2 };
                    tail.after = .{ .dst = d.saved_nrow, .n = n * wide * 2 };
                }
                if (ahead) {
                    tail.head = o.h;
                    tail.scores = d.logits.ptr;
                    tail.vocab = vocab;
                    tail.rows = n;
                    tail.best = d.best.ptr;
                }
                var with = hooks;
                with.tail = &tail;
                try o.e.forward(@TypeOf(o.tri), o.tri, seq, ids, with);
                d.best_queued = ahead;
            } else {
                if (keeps) try copyAsync(o.stream(), d.saved_tail, seq.tail.ptr, ple_tail_n * wide * 2);
                try o.e.forward(@TypeOf(o.tri), o.tri, seq, ids, hooks);
                if (keeps) try copyAsync(o.stream(), d.saved_nrow, o.e.batch_s.?.ple_nrow, n * wide * 2);
            }
        }
        /// The head's work over a sequence: pass, verify, rollback, forward, chains.
        pub fn Ops(comptime Tri: type) type {
            return struct {
                e: *prompt.Engine,
                tri: Tri,
                h: *Head,
                main: ?Main = null,

                const Self = @This();

                fn forwardMain(o: Self, seq: *prompt.Seq, ids: []const u32, hooks: batch.Hooks) !void {
                    if (o.main) |m| return m.forward(m.ptr, seq, ids, hooks);
                    return o.e.forward(Tri, o.tri, seq, ids, hooks);
                }

                fn stream(o: Self) cuda.Stream {
                    return o.e.stream.*;
                }

                /// Prompt rows [at, stop) (keeping `marks`), their streams, then the head. `next` is Hooks.next.
                pub fn prefillChunk(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark, next: []const u32) !void {
                    if (stop > d.cap or stop <= at or stop - at > d.rows_cap) return error.PromptTooLong;
                    if (seq.fed != at or d.len != at or d.drafted != 0 or d.pending != 0) return error.PositionMismatch;
                    d.media = if (seq.media) |*m| m.view() else null;
                    const last = stop == ids.len;
                    const placed: kv_pieces.Placed = .{ .bases = d.stream_blocks, .rows = Draft.streamRows(d.rows_cap) };
                    try o.forwardMain(seq, ids[at..stop], .{ .logits = if (last) .last else .none, .streams = d.streams.ptr, .stream_rows = placed, .prompt = true, .marks = marks, .next = next });
                    const head_to = @min(stop, ids.len - 1);
                    if (head_to > at) try o.forwardPrefill(d, ids[at + 1 .. head_to + 1], d.streams.ptr);
                    if (last) d.prompt_last = d.streamAt(stop - 1 - at);
                }

                /// The whole prompt a chunk of the engine's rows at a time, from an empty head cache.
                pub fn prefill(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32) !void {
                    d.reset();
                    var at: usize = 0;
                    while (at < ids.len) {
                        const stop = @min(ids.len, at + @min(o.e.chunk, d.rows_cap));
                        try o.prefillChunk(seq, d, ids, at, stop, .{ .{}, .{} }, ids[stop..@min(ids.len, stop + (stop - at))]);
                        at = stop;
                    }
                }

                /// A prompt head: scores and the last proposal row are unread; the opt-in keeps only its caches.
                fn forwardPrefill(o: Self, d: *Draft, next: []const u32, rows: u64) !void {
                    return o.forwardHeadImpl(d, next, rows, false, mtp.prefillLean());
                }
                /// The head over `next.len` rows of streams: cache, out, scores.
                pub fn forwardHead(o: Self, d: *Draft, next: []const u32, rows: u64, scores: bool) !void {
                    return o.forwardHeadImpl(d, next, rows, scores, false);
                }

                fn forwardHeadImpl(o: Self, d: *Draft, next: []const u32, rows: u64, scores: bool, lean: bool) !void {
                    std.debug.assert(!lean or !scores);
                    const e = o.e;
                    const tri = o.tri;
                    const h = o.h;
                    if (next.len == 0) return;
                    if (d.len + next.len > d.cap) return error.PromptTooLong;
                    const want = if (lean) plan.reservePrefillRows(next.len) else plan.reserveRows(next.len);
                    const s = try e.reserve(want);
                    const piece = if (lean)
                        plan.prefillPiece(s.cap)
                    else
                        @max(@as(usize, 1), @min(piece_rows, s.cap / 2));
                    // the engine's block scores, for rows past 2,048 keys of the head's cache
                    const score_rows = if (lean) 0 else try e.reserveScores(d.cap, piece);
                    var p: batch.Pass(Tri) = .{
                        .gpa = e.gpa,
                        .io = e.io,
                        .stream = e.stream.*,
                        .tri = tri,
                        .k = &e.batch_k,
                        .s = s,
                        .m = .{ .table_w = e.table.w.ptr, .table_s = e.table.s.ptr, .table_b = e.table.b.ptr, .table_dense = e.table.dense, .layers = (&h.layer)[0..1], .mixer = h.mixer, .head = h.draft, .ngram = &e.ngram },
                        .seq = .{ .media = d.media, .conv = &.{}, .state = &.{}, .kc = (&d.kc)[0..1], .vc = (&d.vc)[0..1], .ikc = (&d.ikc)[0..1], .pooled = (&d.pooled)[0..1], .pg = d.pg, .tail = d.kc, .history = &d.unused_history, .cap = d.cap, .scores = score_rows },
                        .hooks = .{ .logits = .none },
                    };
                    var at: usize = 0;
                    while (at < next.len) {
                        const m = @min(piece, next.len - at);
                        p.rows = m;
                        p.pos0 = d.len;
                        try p.stage(next[at..][0..m]);
                        // on pages a piece past the first block of streams is gathered into the pass's free rows first
                        const paged = d.stream_blocks.len > 0 and rows == d.streams.ptr and at + m > mtp.max_rows;
                        if (paged) try gather(&p, d, at, m);
                        const one: pieces.Piece(Self, batch.Pass(Tri)) = .{ .o = o, .p = &p, .d = d, .input = if (paged) s.h else rows + at * wide * 2, .m = m, .last = at + m == next.len, .score = at + m == next.len and scores, .kv_only = lean };
                        try pieces.runPiece(one, score_rows);
                        d.len += m;
                        at += m;
                    }
                }

                /// Rows [at, at + m) of a paged draft's streams into s.h, which the head piece reads before it writes.
                fn gather(p: *batch.Pass(Tri), d: *const Draft, at: usize, m: usize) !void {
                    const placed: kv_pieces.Placed = .{ .bases = d.stream_blocks, .rows = Draft.streamRows(d.rows_cap), .from = @intCast(at) };
                    var i: u32 = 0;
                    while (i < m) {
                        const x = placed.next(i, @intCast(m));
                        try p.copy(p.s.h + i * wide * 2, x.addr, x.rows * wide * 2);
                        i += x.rows;
                    }
                }

                /// Python draft.absorb: the chain's entries trimmed, then the kept rows (main streams `rows`, next tokens).
                pub fn absorb(o: Self, d: *Draft, next: []const u32, rows: u64, scores: bool) !void {
                    if (d.drafted > 0) {
                        d.len -= d.drafted;
                        d.drafted = 0;
                    }
                    try o.forwardHead(d, next, rows, scores);
                }

                /// The draft at `position` and its temperature-1 probability (Python Engine.sample_draft).
                pub fn pick(o: Self, d: *Draft, position: u64, sm: ?Sampling) !Pick {
                    return @import("cuda_draft_draw.zig").NS(S).single(o.h, o.stream(), o.e.gpa, d, position, sm, o.h.draw_batch.on and o.main == null);
                }
                /// One shared verify group completes its reductions before drawing in stream order.
                pub fn drawsMany(o: Self, scores: u64, ds: []const *Draft, sms: []const ?Sampling, masks: []const []const u32, outs: []const []u32) !void {
                    return o.drawsManyReady(scores, ds, sms, masks, outs, false);
                }
                pub fn drawsManyReady(o: Self, scores: u64, ds: []const *Draft, sms: []const ?Sampling, masks: []const []const u32, outs: []const []u32, ready: bool) !void {
                    return @import("cuda_draw_batch.zig").NS(S).drawsManyReady(o.h, o.stream(), o.e.gpa, scores, ds, sms, masks, outs, ready);
                }
                /// Python decode.draft: absorb the kept rows, then chain up to `count` drafts.
                pub fn draft(o: Self, d: *Draft, next: []const u32, rows: u64, position: u64, count: usize, sm: ?Sampling, confidence: f64, out: *Chain) !void {
                    out.n = 0;
                    try o.absorb(d, next, rows, count > 0);
                    var stop: mtp.Stop = .{ .c = confidence };
                    var j: usize = 0;
                    while (j < @min(count, max_chain)) : (j += 1) {
                        const got = try o.pick(d, position + j, sm);
                        const t = stop.take(j, got.prob);
                        if (!t.propose) break;
                        out.tokens[out.n] = got.token;
                        out.probs[out.n] = got.prob;
                        out.n += 1;
                        if (!t.more) break;
                        if (j + 1 < count) {
                            try o.forwardHead(d, &.{got.token}, d.out.ptr, true);
                            d.drafted += 1;
                        }
                    }
                }

                /// forwardHead over several drafts in one pass, a lane each.
                pub fn forwardHeadMany(o: Self, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, scores: bool) !void {
                    const e = o.e;
                    const n_l = ds.len;
                    if (n_l == 0) return;
                    var total: usize = 0;
                    var cap: usize = 0;
                    for (ds, nexts) |d, nx| {
                        if (nx.len == 0 or nx.len > piece_rows or d.media != null) return error.UnexpectedTensor;
                        if (d.len + nx.len > d.cap) return error.PromptTooLong;
                        total += nx.len;
                        cap = @max(cap, d.cap);
                    }
                    if (n_l > max_lanes) return error.UnexpectedTensor;
                    // the head's plan: the admitted capacity bounds the pass's rows
                    const pl = plan.plan(e.admittedRows(), total);
                    const s = try e.reserve(pl.pass_rows);
                    // the engine's block scores, priced to the piece (the single-stream head's rule)
                    const score_rows = try e.reserveScores(cap, pl.score_rows);
                    // the lanes in groups whose rows fit the piece
                    var lane_rows: [max_lanes]usize = undefined;
                    for (nexts, 0..) |nx, i| lane_rows[i] = nx.len;
                    var group_sizes: [max_lanes]usize = undefined;
                    const n_groups = plan.groups(lane_rows[0..n_l], pl.piece, group_sizes[0..]);
                    var at: usize = 0;
                    for (group_sizes[0..n_groups]) |g| {
                        try o.headGroup(.{ .ds = ds[at..][0..g], .nexts = nexts[at..][0..g], .rows = rows[at..][0..g], .scores = scores }, s, score_rows);
                        at += g;
                    }
                }

                /// One group of lanes' rows in one pass, each lane's last row its own.
                fn headGroup(o: Self, group: Group, s: *batch.Scratch, score_rows: u64) !void {
                    const e = o.e;
                    const tri = o.tri;
                    const h = o.h;
                    const ds = group.ds;
                    const nexts = group.nexts;
                    const n_l = ds.len;
                    var total: usize = 0;
                    var lane_buf: [max_lanes]batch.Lane = undefined;
                    var ids_buf: [max_lanes * piece_rows]u32 = undefined;
                    var at: usize = 0;
                    for (ds, nexts, 0..) |d, nx, i| {
                        total += nx.len;
                        lane_buf[i] = headLane(d, nx.len, score_rows);
                        @memcpy(ids_buf[at..][0..nx.len], nx);
                        at += nx.len;
                    }
                    if (total > s.cap) return error.UnexpectedTensor;
                    var p: batch.Pass(Tri) = .{
                        .gpa = e.gpa,
                        .io = e.io,
                        .stream = e.stream.*,
                        .tri = tri,
                        .k = &e.batch_k,
                        .s = s,
                        .m = .{ .table_w = e.table.w.ptr, .table_s = e.table.s.ptr, .table_b = e.table.b.ptr, .table_dense = e.table.dense, .layers = (&h.layer)[0..1], .mixer = h.mixer, .head = h.draft, .ngram = &e.ngram },
                        .seq = lane_buf[0].seq,
                        .hooks = .{ .logits = .none },
                        .lanes = lane_buf[0..n_l],
                    };
                    p.rows = total;
                    p.pos0 = 0;
                    p.pending = null;
                    try p.stage(ids_buf[0..total]);
                    try pieces.runGroup(pieces.Group(Self, batch.Pass(Tri), Group){ .o = o, .p = &p, .group = group, .total = total }, score_rows);
                    for (ds, nexts) |d, nx| d.len += nx.len;
                }

                /// Draft several lanes through the shared operator loop.
                pub fn draftMany(o: Self, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, counts: []const usize, positions: []const u64, sms: []const ?Sampling, confidences: []const f64, outs: []const *Chain) !void {
                    return module.draftMany(o, ds, nexts, rows, counts, positions, sms, confidences, outs);
                }
                /// One forward over the window `ids` from seq.fed: scores and streams.
                pub fn verify(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32) !void {
                    if (o.main) |m| return m.verify(m.ptr, seq, d, ids);
                    return o.verifyIn(seq, d, ids, try d.windowScores()); // refused on pieces before any state moves
                }

                /// `verify`, the scores first in `out` ([rows, vocab]); on pieces each row then goes to its own piece.
                pub fn verifyIn(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32, out: u64) !void {
                    if (o.main != null) return error.UnsupportedRankOperation;
                    const scores = if (d.logit_paged) out else d.logits.ptr;
                    o.e.round_graph.clear();
                    const n = ids.len;
                    if (!mtp.rowsOk(n)) return error.WindowTooWide;
                    if (seq.fed + n > seq.cap) return error.PromptTooLong;
                    if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads; // its spares swap with the sequence's states
                    d.settle(seq);
                    const keeps = try o.lateBefore(seq, d, n);
                    d.fed0 = seq.fed;
                    d.rows = n;
                    d.history = seq.history;
                    @memcpy(d.ids[0..n], ids);
                    const hooks: batch.Hooks = .{ .logits = .all, .logits_out = scores, .keep = if (keeps) &d.keep else null, .streams = d.streams.ptr, .host_logits = @import("cuda_batch_state.zig").NS(S).verifyHostLogits() };
                    try verifyTail(o, seq, d, ids, hooks, keeps);
                    if (d.logit_paged) for (d.logit_rows[0..n], 0..) |row, r| try copyAsync(o.stream(), row, scores + r * vocab * 2, vocab * 2);
                    d.open = keeps;
                }
                /// Several streams' windows in one forward; `out` takes scores or `greedy_best` takes fp32 argmax.
                pub fn verifyMany(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, idss: []const []const u32, out: u64) !void {
                    return o.verifyManyBest(seqs, ds, idss, out, null);
                }
                pub fn verifyManyBest(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, idss: []const []const u32, out: u64, greedy_best: ?@import("cuda_head_screen.zig").NS(S).GreedyBestOut) !void {
                    if (o.main != null) return error.UnsupportedRankOperation;
                    // every window refused before any stream's state moves
                    for (seqs, idss, ds) |seq, ids, d| {
                        if (!mtp.rowsOk(ids.len)) return error.WindowTooWide;
                        if (seq.fed + ids.len > seq.cap) return error.PromptTooLong;
                        if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
                    }
                    o.e.round_graph.clear();
                    const wins = try o.e.gpa.alloc(prompt.Engine.Window, seqs.len);
                    defer o.e.gpa.free(wins);
                    for (seqs, ds, idss, wins) |seq, d, ids, *w| {
                        const n = ids.len;
                        d.settle(seq);
                        const keeps = try o.lateBefore(seq, d, n);
                        d.fed0 = seq.fed;
                        d.rows = n;
                        d.history = seq.history;
                        @memcpy(d.ids[0..n], ids);
                        if (keeps) try copyAsync(o.stream(), d.saved_tail, seq.tail.ptr, ple_tail_n * wide * 2);
                        w.* = .{ .seq = seq, .ids = ids, .keep = if (keeps) &d.keep else null, .streams = d.streams.ptr, .logits = if (d.logit_paged or o.e.collective == null) 0 else d.logits.ptr, .logit_rows = if (d.logit_paged) &d.logit_rows else &.{} };
                    }
                    try o.e.windowsBest(Tri, o.tri, wins, out, greedy_best);
                    var row0: usize = 0;
                    for (ds, idss, wins) |d, ids, w| {
                        const keeps = w.keep != null;
                        if (keeps) try copyAsync(o.stream(), d.saved_nrow, o.e.batch_s.?.ple_nrow + row0 * wide * 2, ids.len * wide * 2);
                        d.open = keeps;
                        row0 += ids.len;
                    }
                }

                /// Whether an n-row window keeps a rollback; a log's control word goes out.
                fn lateBefore(o: Self, seq: *prompt.Seq, d: *Draft, n: usize) !bool {
                    if (d.log == null) return n > 1;
                    if (d.pending + n > batch.late_rows) try o.flushLate(seq, d);
                    if (n == 1 and d.pending == 0) return false;
                    try o.lateCtl(d);
                    return true;
                }
                /// The log's first pending row | its pending rows << 16 on the device (fn_late's ctl), in stream order.
                fn lateCtl(o: Self, d: *const Draft) !void {
                    const st = o.stream();
                    try st.d.check(st.d.api.cuMemsetD32Async(d.log.?.ptr, d.log_first | d.pending << 16, 1, st.handle), "cuMemsetD32Async");
                }

                /// The pending rows applied to the DeltaNet states in place: they stand at seq.fed as without a log.
                pub fn flushLate(o: Self, seq: *prompt.Seq, d: *Draft) !void {
                    if (d.log == null or d.pending == 0) return;
                    if (d.open) return error.CannotRewind;
                    const st = o.stream();
                    try o.lateCtl(d);
                    var li: usize = 0;
                    for (o.e.layers[0..o.e.n_layers], 0..) |*lw, layer| {
                        if (!lw.linear) continue;
                        defer li += 1;
                        const lk = d.keep.layers[layer];
                        var a: cuda.Args = .{};
                        a.add(@as(u64, 0));
                        a.add(lk.log);
                        a.add(lk.log_ctl);
                        a.add(cint(batch.late_rows));
                        a.add(cint(batch.late_rows));
                        a.add(seq.state[li].ptr);
                        a.add(seq.state[li].ptr);
                        a.add(cint(0));
                        a.add(@as(u64, 0));
                        try cuda.launch.launch(o.e.batch_k.chain_late, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, st, &a);
                    }
                    // --loop-adapter: each extra pass DeltaNet slot applies its log rows (same control word)
                    if (d.loop) |*x| for (0..x.slots.len) |j| {
                        const lk = x.keepOf(j);
                        if (lk.log == 0) return error.UnexpectedTensor;
                        try @import("cuda_batch_late.zig").NS(S).flush(o.e.batch_k, st, lk, seq.state[wt.linear_n + j].ptr);
                    };
                    d.log_first = 0;
                    d.pending = 0;
                }

                /// The window's rows drawn at their keyed positions (fed0 + 1 + r), each within its `masks` row if any.
                pub fn draws(o: Self, d: *Draft, sm: ?Sampling, masks: []const u32, out: []u32) !void {
                    return draw.draws(o.h, o.stream(), o.e.gpa, d, sm, masks, out);
                }

                /// Keep the window's first `keep` rows from its saved rows; a repeat is a no-op.
                pub fn rollback(o: Self, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
                    if (o.main) |m| return m.rollback(m.ptr, seq, d, keep);
                    o.e.round_graph.clear();
                    if (keep == 0 or keep > d.rows) return error.CannotRewind;
                    if (keep == d.rows) return d.settle(seq);
                    if (!d.open) return error.CannotRewind;
                    const e = o.e;
                    const s = if (e.batch_s) |*bs| bs else return error.CannotRewind;
                    const k = &e.batch_k;
                    // refused before any change: kernels for every layer's heads, saved rows at the sequence's
                    if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
                    for (e.layers[0..e.n_layers]) |*lw| if (lw.linear) {
                        _ = try k.gdnSet(lw.heads);
                        if (!lw.heads.eql(seq.heads)) return error.DraftHeads;
                    };
                    seq.fed = d.fed0 + keep;
                    var hist = d.history;
                    for (d.ids[0..keep]) |t| hist = .{ hist[1], t };
                    seq.history = hist;
                    if (d.log != null) {
                        // pending rows: the kept rows stay in the log; conv and n-gram move on
                        try roll.lateRoll(o, seq, d, keep);
                        d.keptLate(keep);
                        d.rows = keep;
                        d.open = false;
                        return;
                    }
                    try roll.replay(e, s, seq, d, keep);
                    d.rows = keep;
                    d.open = false;
                }
            };
        }

        test "a grouped head's lane carries its draft's page table" {
            var d: Draft = undefined;
            d.pg = .{ .pt = 0x7000, .ps = 4096, .ptok = 256 };
            d.len = 300;
            d.cap = 1024;
            const l = headLane(&d, 3, 0);
            try std.testing.expectEqual(d.pg, l.seq.pg);
            try std.testing.expectEqual(@as(usize, 300), l.pos);
            try std.testing.expectEqual(@as(usize, 3), l.rows);
        }

        test "graph tail: a rank keeps eager copies and its draw's row best with the switch on" {
            const f = @import("cuda_mtp_nonfinite_fixture.zig").NS(S);
            const D = f.Device;
            const Scratch = struct { ple_nrow: u64 };
            const Engine = struct {
                stream: *const cuda.Stream,
                batch_s: ?*const Scratch,
                collective: ?*const anyopaque = @ptrFromInt(0x10),
                fn forward(e: *@This(), comptime Tri: type, _: Tri, _: *prompt.Seq, _: []const u32, hooks: batch.Hooks) !void {
                    if (hooks.tail) |tail| try tail.first(e.stream.*);
                    D.note(.pass);
                    if (hooks.tail) |tail| try tail.last(e.stream.*, e.batch_s.?.ple_nrow);
                }
            };
            const Rig = struct {
                e: *Engine,
                h: *mtp.Head,
                tri: struct {} = .{},
                fn stream(r: @This()) cuda.Stream {
                    return r.e.stream.*;
                }
            };
            const env = @import("sys").env;
            _ = env.setenv("TF_FLASHNEXT_GRAPH_TAIL", "1", 1);
            defer _ = env.unsetenv("TF_FLASHNEXT_GRAPH_TAIL");
            var driver = D.driver();
            defer cuda.download_stage.closeDriver(&driver);
            var h = try f.head(&driver);
            defer h.artifact.deinit();
            const host = try std.testing.allocator.alloc(u16, vocab);
            defer std.testing.allocator.free(host);
            var d = f.draft(&driver, host);
            d.saved = .{ .d = &driver, .ptr = 0x5000, .len = 0 };
            d.layout.tail_at = 0x40;
            d.layout.nrow_at = 0x80;
            d.best_ahead = true;
            var seq: prompt.Seq = undefined;
            seq.tail = .{ .d = &driver, .ptr = 0x6000, .len = 0 };
            const st: cuda.Stream = .{ .d = &driver, .handle = null };
            const scratch: Scratch = .{ .ple_nrow = 0x8800 };
            var e: Engine = .{ .stream = &st, .batch_s = &scratch };
            // A valid recording head makes the defective rank branch observable.
            const o: Rig = .{ .e = &e, .h = &h };
            try verifyTail(o, &seq, &d, &.{1}, .{ .logits = .all }, true);
            try std.testing.expect(!d.best_ahead and !d.best_queued);
            try std.testing.expectEqual(@as(usize, 0), D.best_calls);
            try std.testing.expectEqualSlices(D.Event, &.{ .copy, .pass, .copy }, D.events[0..D.events_n]);
            try std.testing.expectEqualSlices(u64, &.{ 0x6000, 0x8800 }, D.copy_src[0..2]);
            D.best = f.reduction(3.5, 4, 7);
            var out: [1]u32 = undefined;
            try draw.draws(&h, st, std.testing.allocator, &d, null, &.{}, &out);
            try std.testing.expectEqual(@as(u32, 7), out[0]);
            try std.testing.expect(!d.best_queued);
            try std.testing.expectEqual(@as(usize, 1), D.best_calls);
            try std.testing.expectEqualSlices(D.Event, &.{ .copy, .pass, .copy, .best, .wait, .read_best }, D.events[0..D.events_n]);
        }

        /// One shared head loop over its operator boundary: forward work, reductions, guarded picks and stop policy.
        pub fn draftMany(o: anytype, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, counts: []const usize, positions: []const u64, sms: []const ?Sampling, confidences: []const f64, outs: []const *Chain) !void {
            const h = o.h;
            const n_l = ds.len;
            for (ds, outs) |d, out| {
                out.n = 0;
                if (d.drafted > 0) {
                    d.len -= d.drafted;
                    d.drafted = 0;
                }
            }
            try o.forwardHeadMany(ds, nexts, rows, true);
            var act: [max_lanes]usize = undefined;
            var n_act: usize = 0;
            for (counts, 0..) |c, i| if (c > 0) {
                act[n_act] = i;
                n_act += 1;
            };
            var stops: [max_lanes]mtp.Stop = undefined;
            for (stops[0..ds.len], confidences) |*st, c| st.* = .{ .c = c };
            var j: usize = 0;
            var best_host: [max_lanes * 4]f32 = undefined;
            var step_ds: [max_lanes]*Draft = undefined;
            var step_next: [max_lanes][1]u32 = undefined;
            var step_nexts: [max_lanes][]const u32 = undefined;
            var step_rows: [max_lanes]u64 = undefined;
            while (n_act > 0 and j < max_chain) : (j += 1) {
                var ready: ?@import("cuda_draft_draw.zig").NS(S).Ready = null;
                if (h.draw_batch.on and !(if (@hasField(@TypeOf(o), "main")) o.main != null else false)) {
                    ready = try @import("cuda_draft_draw.zig").NS(S).gather(h, o.stream(), ds, act[0..n_act], sms);
                } else {
                    for (act[0..n_act], 0..) |i, r| try h.best(o.stream(), ds[i].dlogits.ptr, h.ids.len, h.ids.len, 1, ds[0].best.ptr + r * 16);
                    try download(o.stream(), std.mem.sliceAsBytes(best_host[0 .. n_act * 4]), ds[0].best.ptr);
                }
                var next_act: usize = 0;
                var n_step: usize = 0;
                for (act[0..n_act], 0..) |i, r| {
                    const got = if (ready) |*rd|
                        try rd.pick(h, o.stream(), o.e.gpa, ds[i], r, positions[i] + j, sms[i], true)
                    else
                        try draw.pick(h, o.stream(), o.e.gpa, ds[i], best_host[r * 4 ..][0..4].*, positions[i] + j, sms[i], true);
                    const out = outs[i];
                    const t = stops[i].take(j, got.prob);
                    if (!t.propose) continue;
                    out.tokens[out.n] = got.token;
                    out.probs[out.n] = got.prob;
                    out.n += 1;
                    if (!t.more) continue;
                    if (j + 1 < @min(counts[i], max_chain)) {
                        step_ds[n_step] = ds[i];
                        step_next[n_step] = .{got.token};
                        step_nexts[n_step] = &step_next[n_step];
                        step_rows[n_step] = ds[i].out.ptr;
                        n_step += 1;
                        act[next_act] = i;
                        next_act += 1;
                    }
                }
                if (n_step > 0) {
                    try o.forwardHeadMany(step_ds[0..n_step], step_nexts[0..n_step], step_rows[0..n_step], true);
                    for (step_ds[0..n_step]) |d| d.drafted += 1;
                }
                n_act = next_act;
            }
            _ = n_l;
        }
    };
}
