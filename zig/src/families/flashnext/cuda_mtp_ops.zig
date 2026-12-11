//! The head's work over a sequence: chunked prompt passes, its forward and chains, verify windows and rollbacks.

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const parts = @import("cuda_batch_state.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const mtp = @import("cuda_mtp.zig");
const plan = @import("cuda_mtp_plan.zig");
const roll = @import("cuda_mtp_roll.zig");
const pieces = @import("cuda_mtp_pieces.zig");
const draw = @import("cuda_mtp_draw.zig");
const graph_tail = @import("cuda_graph_tail.zig");
const gdn_recover = @import("cuda_gdn_recover.zig");
const window_graph = @import("cuda_window_graph.zig");
const module = @This();

/// One group of lanes in the batched head's pass: the lanes' drafts, their rows and whether the head scores.
const Group = struct {
    ds: []const *Draft,
    nexts: []const []const u32,
    rows: []const u64,
    scores: bool,
    reduce_k: ?usize = null,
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
pub const max_lanes: usize = 64;
const Head = mtp.Head;
const Draft = mtp.Draft;
const Chain = mtp.Chain;
const Pick = mtp.Pick;
const Sampling = mtp.Sampling;
const promote = mtp.promote;

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// A lane of the head's grouped pass: its draft's cache and pages at its length, as the lone head's pass reads them.
fn headLane(d: *Draft, rows: usize, score_rows: u64) batch.Lane {
    return .{ .seq = .{ .media = null, .conv = &.{}, .state = &.{}, .kc = (&d.kc)[0..1], .vc = (&d.vc)[0..1], .ikc = (&d.ikc)[0..1], .pooled = (&d.pooled)[0..1], .pg = d.pg, .kv_nvfp4 = d.kv_nvfp4, .tail = d.kc, .history = &d.unused_history, .cap = d.cap, .scores = score_rows }, .pos = d.len, .rows = rows };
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

/// True when solo greedy verify can write [n, 4] fp32 directly into `d.best` from Head1b/Head2 inside the verify graph.
/// Mirrors `cuda_batch_head.fast` + `logits_host == null` + `check == null` so `head_k == 0` stays on exact full-vocab BF16.
fn canDirectHead2Best(o: anytype, hooks: batch.Hooks, n: usize) bool {
    if (hooks.host_logits or hooks.head_k != 1 or o.e.collective != null) return false;
    const E = @TypeOf(o.e.*);
    if (comptime !@hasField(E, "head2") or !@hasField(E, "head_q")) return false;
    const h2 = o.e.head2 orelse return false;
    if (h2.check != null) return false;
    const w = o.e.head_q.native orelse return false;
    const head2 = @import("cuda_head2.zig");
    if (!head2.fastHeadEligible(hooks.head_k, false, o.e.head_q.n, n)) return false;
    return w.mode == .bf16 and w.scale == 1.0 and cuda.qmmf.slices(w) == 1 and n < cuda.qmmf.prompt_rows;
}

/// Tail work only on one GPU; rank-side Ops has no head, so its eager pass and draw keep their own reductions.
fn verifyTail(o: anytype, seq: *prompt.Seq, d: *Draft, ids: []const u32, hooks: batch.Hooks, keeps: bool) !void {
    const n = ids.len;
    const ahead = d.best_ahead;
    d.best_ahead = false;
    d.best_queued = false;
    const zb = window_graph.zeroBubbleOn();
    if ((graph_tail.on() or zb) and o.e.collective == null) {
        // the same copies and row best in the same order, inside the window's graph when it has one
        var tail: graph_tail.Tail = .{};
        if (keeps) {
            tail.before = .{ .dst = d.saved.ptr + d.layout.tail_at, .src = seq.tail.ptr, .n = ple_tail_n * wide * 2 };
            tail.after = .{ .dst = d.saved.ptr + d.layout.nrow_at, .n = n * wide * 2 };
        }
        var with = hooks;
        if (ahead) {
            if (zb and canDirectHead2Best(o, hooks, n)) {
                with.head2_best = d.best.ptr;
            } else {
                tail.head = o.h;
                tail.scores = d.logits.ptr;
                tail.vocab = vocab;
                tail.rows = n;
                tail.best = d.best.ptr;
            }
        }
        if (keeps or tail.head != null or !zb) with.tail = &tail;
        try o.e.forward(@TypeOf(o.tri), o.tri, seq, ids, with);
        d.best_queued = ahead;
    } else {
        if (keeps) try copyAsync(o.stream(), d.saved.ptr + d.layout.tail_at, seq.tail.ptr, ple_tail_n * wide * 2);
        try o.e.forward(@TypeOf(o.tri), o.tri, seq, ids, hooks);
        if (keeps) try copyAsync(o.stream(), d.saved.ptr + d.layout.nrow_at, o.e.batch_s.?.ple_nrow, n * wide * 2);
    }
}
/// The head's work over a sequence: prompt pass, verify windows, rollback, forward and chains; `Tri` launches kernels.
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

        /// Prompt rows [at, stop): the pass (keeping `marks` on its way) and its streams, then the head over the rows.
        pub fn prefillChunk(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark) !void {
            if (stop > d.cap or stop <= at or stop - at > @max(o.e.chunk, d.rows_cap)) return error.PromptTooLong;
            if (seq.fed != at or d.len != at or d.drafted != 0 or d.pending != 0) return error.PositionMismatch;
            d.media = if (seq.media) |*m| m.view() else null;
            const last = stop == ids.len;
            const use_shared = stop - at > d.rows_cap;
            const ps = if (use_shared) try @import("cuda_mtp_load.zig").ensurePrefillStreams(o.h, o.e.driver, @max(o.e.chunk, stop - at)) else d.streams.ptr;
            try o.forwardMain(seq, ids[at..stop], .{ .logits = if (last) .last else .none, .streams = ps, .prompt = true, .marks = marks });
            const head_to = @min(stop, ids.len - 1);
            if (head_to > at) {
                // External drafters (Q4-DSpark-16 / DFlash2) replace the built-in 1-layer MTP head;
                // skip the redundant 41st-layer MTP prefill pass while keeping d.len in lockstep.
                if (@import("cuda_batch_taps.zig").on()) {
                    d.len = head_to;
                } else {
                    try o.forwardPrefill(d, ids[at + 1 .. head_to + 1], ps);
                }
            }
            if (last) {
                if (use_shared) {
                    try copyAsync(o.stream(), d.streams.ptr, ps + (stop - 1 - at) * wide * 2, wide * 2);
                    d.prompt_last = d.streams.ptr;
                } else {
                    d.prompt_last = d.streams.ptr + (stop - 1 - at) * wide * 2;
                }
            }
        }

        /// The whole prompt a chunk of the engine's rows at a time, from an empty head cache.
        pub fn prefill(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32) !void {
            d.reset();
            var at: usize = 0;
            while (at < ids.len) {
                const stop = @min(ids.len, at + o.e.chunk);
                try o.prefillChunk(seq, d, ids, at, stop, .{ .{}, .{} });
                at = stop;
            }
        }

        /// A prompt head: scores and the last proposal row are unread; on cc 11.0 defaults on (TF_FLASHNEXT_PREFILL_MTP_LEAN=0 off).
        fn forwardPrefill(o: Self, d: *Draft, next: []const u32, rows: u64) !void {
            return o.forwardHeadImpl(d, next, rows, false, mtp.prefillLeanDefault(o.e.batch_k.thor != null));
        }
        /// The head over `next.len` rows of streams `rows`: cache at d.len, last row in d.out, scores in d.dlogits.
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
            // the engine's block scores (the passes share one stream), for rows past 2,048 keys of the head's cache
            const score_rows = if (lean) 0 else try e.reserveScores(d.cap, piece);
            var p: batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = e.stream.*,
                .tri = tri,
                .k = &e.batch_k,
                .s = s,
                .m = .{ .table_w = e.table.w.ptr, .table_s = e.table.s.ptr, .table_b = e.table.b.ptr, .table_dense = e.table.dense, .layers = (&h.layer)[0..1], .mixer = h.mixer, .head = h.draft, .ngram = &e.ngram },
                .seq = .{ .media = d.media, .conv = &.{}, .state = &.{}, .kc = (&d.kc)[0..1], .vc = (&d.vc)[0..1], .ikc = (&d.ikc)[0..1], .pooled = (&d.pooled)[0..1], .pg = d.pg, .kv_nvfp4 = d.kv_nvfp4, .tail = d.kc, .history = &d.unused_history, .cap = d.cap, .scores = score_rows },
                .hooks = .{ .logits = .none },
            };
            var at: usize = 0;
            while (at < next.len) {
                const m = @min(piece, next.len - at);
                p.rows = m;
                p.pos0 = d.len;
                try p.stage(next[at..][0..m]);
                const one: pieces.Piece(Self, batch.Pass(Tri)) = .{ .o = o, .p = &p, .d = d, .input = rows + at * wide * 2, .m = m, .last = at + m == next.len, .score = at + m == next.len and scores, .kv_only = lean };
                try pieces.runPiece(one, score_rows);
                d.len += m;
                at += m;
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
            return @import("cuda_draft_draw.zig").single(o.h, o.stream(), o.e.gpa, d, position, sm, o.h.draw_batch.on and o.main == null);
        }

        /// One shared verify group completes its reductions before drawing in stream order.
        pub fn drawsMany(o: Self, scores: u64, ds: []const *Draft, sms: []const ?Sampling, masks: []const []const u32, outs: []const []u32) !void {
            return o.drawsManyEx(scores, ds, sms, masks, outs, false);
        }

        pub fn drawsManyEx(o: Self, scores: u64, ds: []const *Draft, sms: []const ?Sampling, masks: []const []const u32, outs: []const []u32, pre_best: bool) !void {
            return @import("cuda_draw_batch.zig").drawsManyEx(o.h, o.stream(), o.e.gpa, scores, ds, sms, masks, outs, pre_best);
        }

        /// Python decode.draft: absorb the kept rows, then chain up to `count` drafts under mtp.Stop, the first kept.
        pub fn draft(o: Self, d: *Draft, next: []const u32, rows: u64, position: u64, count: usize, sm: ?Sampling, confidence: f64, out: *Chain) !void {
            out.n = 0;
            try o.absorb(d, next, rows, count > 0);
            var stop: mtp.Stop = .{ .c = confidence, .draft_min = mtp.draftMin() };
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

        /// forwardHead over several drafts in one pass, a lane each: every row's ops and sums as a lone forwardHead's.
        pub fn forwardHeadMany(o: Self, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, scores: bool) !void {
            _ = try o.forwardHeadManyReduce(ds, nexts, rows, scores, null);
        }

        /// forwardHeadMany with optional single-group direct best/topk reduction straight from ps.head_local.
        pub fn forwardHeadManyReduce(o: Self, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, scores: bool, reduce_k: ?usize) !bool {
            const e = o.e;
            const n_l = ds.len;
            if (n_l == 0) return false;
            var total: usize = 0;
            var cap: usize = 0;
            for (ds, nexts) |d, nx| {
                if (nx.len == 0 or nx.len > piece_rows or d.media != null) return error.UnexpectedTensor;
                if (d.len + nx.len > d.cap) return error.PromptTooLong;
                total += nx.len;
                cap = @max(cap, d.cap);
            }
            if (n_l > max_lanes) return error.UnexpectedTensor;
            // the head's plan: the admitted capacity bounds the pass's rows, so the head never grows the shared scratch
            const pl = plan.plan(e.admittedRows(), total);
            const s = try e.reserve(pl.pass_rows);
            // the engine's block scores, priced to the piece (the single-stream head's rule)
            const score_rows = try e.reserveScores(cap, pl.score_rows);
            // the lanes in groups whose rows fit the piece
            var lane_rows: [max_lanes]usize = undefined;
            for (nexts, 0..) |nx, i| lane_rows[i] = nx.len;
            var group_sizes: [max_lanes]usize = undefined;
            const n_groups = plan.groups(lane_rows[0..n_l], pl.piece, group_sizes[0..]);
            const rk_group: ?usize = if (scores and n_groups == 1) reduce_k else null;
            var at: usize = 0;
            for (group_sizes[0..n_groups]) |g| {
                try o.headGroup(.{ .ds = ds[at..][0..g], .nexts = nexts[at..][0..g], .rows = rows[at..][0..g], .scores = scores, .reduce_k = rk_group }, s, score_rows);
                at += g;
            }
            return rk_group != null;
        }

        /// One group of lanes' rows in one pass: the head's rows beside the others', each lane's last row its own.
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
            s.lanes_dev_head_ok = false;
            const rec_ok = if (e.batch_k.gdn_recover) |rc| rc.batch_copy_u4_dev != null and rc.batch_copy_bytes_dev != null else false;
            const dev_ok = n_l >= 2 and n_l <= gdn_recover.max_lanes and @import("cuda_thor_attn_lanes.zig").useAttn64(&p, total) and rec_ok;
            if (dev_ok) {
                const dev = s.hostLanesDev();
                const in_cp: *gdn_recover.CopyU4Batch = @ptrCast(@alignCast(dev[parts.dev_head_in_off..].ptr));
                const dout_cp: *gdn_recover.CopyU4Batch = @ptrCast(@alignCast(dev[parts.dev_head_dout_off..].ptr));
                const h_cp: *gdn_recover.CopyU4Batch = @ptrCast(@alignCast(dev[parts.dev_head_h_off..].ptr));
                const pss_cp: *gdn_recover.CopyU4Batch = @ptrCast(@alignCast(dev[parts.dev_head_pss_off..].ptr));
                const log_cp: *gdn_recover.CopyU4Batch = @ptrCast(@alignCast(dev[parts.dev_head_log_off..].ptr));
                in_cp.n = @intCast(n_l);
                dout_cp.n = @intCast(n_l);
                h_cp.n = @intCast(n_l);
                pss_cp.n = @intCast(n_l);
                log_cp.n = @intCast(n_l);
                const do_gather = group.scores and total > n_l;
                const n_ids = h.ids.len;
                var row0: usize = 0;
                for (ds, nexts, group.rows, 0..) |d, nx, rw, i| {
                    in_cp.item[i] = .{ .dst = s.ple_nrow + row0 * wide * 2, .src = rw, .n_u4 = @intCast(nx.len * wide * 2) };
                    const last = row0 + nx.len - 1;
                    const h_src = s.h + last * wide * 2;
                    dout_cp.item[i] = .{ .dst = d.out.ptr, .src = h_src, .n_u4 = @intCast((wide * 2) / 16) };
                    if (do_gather) {
                        h_cp.item[i] = .{ .dst = s.ple_nrow + i * wide * 2, .src = h_src, .n_u4 = @intCast((wide * 2) / 16) };
                        pss_cp.item[i] = .{ .dst = s.ple_part + i * pss_n * 4, .src = s.pss + last * pss_n * 4, .n_u4 = @intCast((pss_n * 4) / 16) };
                    }
                    if (group.scores) {
                        log_cp.item[i] = .{ .dst = d.dlogits.ptr, .src = s.head_local + i * n_ids * 2, .n_u4 = @intCast(n_ids * 2) };
                    }
                    row0 += nx.len;
                }
                try p.upload(s.lanes_dev, dev[0..parts.dev_head_bytes]);
                try s.uploaded();
                s.lanes_dev_head_ok = true;
            }
            defer s.lanes_dev_head_ok = false;
            try pieces.runGroup(pieces.Group(Self, batch.Pass(Tri), Group){ .o = o, .p = &p, .group = group, .total = total }, score_rows);
            for (ds, nexts) |d, nx| d.len += nx.len;
        }

        /// Draft several lanes through the shared operator loop.
        pub fn draftMany(o: Self, ds: []const *Draft, nexts: []const []const u32, rows: []const u64, counts: []const usize, positions: []const u64, sms: []const ?Sampling, confidences: []const f64, outs: []const *Chain) !void {
            return module.draftMany(o, ds, nexts, rows, counts, positions, sms, confidences, outs);
        }

        /// One forward over the window `ids` from seq.fed: each row's scores in d.logits, its streams in d.streams.
        pub fn verify(o: Self, seq: *prompt.Seq, d: *Draft, ids: []const u32) !void {
            if (o.main) |m| return m.verify(m.ptr, seq, d, ids);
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
            const hooks: batch.Hooks = .{ .logits = .all, .logits_out = d.logits.ptr, .keep = if (keeps) &d.keep else null, .streams = d.streams.ptr, .host_logits = @import("cuda_batch_state.zig").verifyHostLogits(), .head_k = d.head_k };
            try verifyTail(o, seq, d, ids, hooks, keeps);
            d.open = keeps;
        }

        /// Several streams' windows in one forward, each left as its `verify` leaves it; `out` takes all rows' scores.
        pub fn verifyMany(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, idss: []const []const u32, out: u64) !void {
            return o.verifyManyBest(seqs, ds, idss, out, 0);
        }

        pub fn verifyManyBest(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, idss: []const []const u32, out: u64, head2_best: u64) !void {
            if (o.main != null) return error.UnsupportedRankOperation;
            // every window refused before any stream's state moves
            for (seqs, idss, ds) |seq, ids, d| {
                if (!mtp.rowsOk(ids.len)) return error.WindowTooWide;
                if (seq.fed + ids.len > seq.cap) return error.PromptTooLong;
                if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            }
            o.e.round_graph.clear();
            var wins_stk: [64]prompt.Engine.Window = undefined;
            const wins = if (seqs.len <= wins_stk.len) wins_stk[0..seqs.len] else try o.e.gpa.alloc(prompt.Engine.Window, seqs.len);
            defer if (seqs.len > wins_stk.len) o.e.gpa.free(wins);
            try gdn_recover.prepareVerifyMany(o, seqs, ds, idss, wins);
            try o.e.windowsBest(Tri, o.tri, wins, out, head2_best);
            try gdn_recover.finishVerifyMany(o, ds, idss, wins);
        }

        /// Whether an n-row window keeps a rollback; with a log its control word goes to the device (full: flushed).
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
            const word: u32 = d.log_first | (d.pending << 16);
            if (window_graph.zeroBubbleOn()) {
                if (try roll.stageLateCtl(st.d, st, d.log.?.ptr, word)) return;
            }
            try st.d.check(st.d.api.cuMemsetD32Async(d.log.?.ptr, word, 1, st.handle), "cuMemsetD32Async");
        }

        /// Graph-safe device-argument copy of RecoverSSM control word (`*d.log = *src_ctl_dev`).
        pub fn lateCtlDev(o: Self, d: *const Draft, src_ctl_dev: u64) !void {
            const log = d.log orelse return error.CannotRewind;
            const st = o.stream();
            try roll.lateCtlDev(st.d, st, log.ptr, src_ctl_dev);
        }

        /// Graph-safe device-argument RecoverSSM ring journal advance from `*kept_n_dev`.
        pub fn lateCtlAdvanceDev(o: Self, d: *const Draft, kept_n_dev: u64) !void {
            const log = d.log orelse return error.CannotRewind;
            const st = o.stream();
            const store_above: u32 = if (d.recover_ssm) Draft.recover_store_above else batch.late_store;
            try roll.lateCtlAdvanceDev(st.d, st, log.ptr, kept_n_dev, batch.late_rows, store_above);
        }

        /// Graph-safe device-scalar rollback reading `*kept_n_dev` on GPU (no-op when keep <= 0 || keep >= max_rows).
        pub fn lateRollDev(o: Self, seq: *prompt.Seq, d: *Draft, kept_n_dev: u64, max_rows: usize) !void {
            if (d.log == null) return error.CannotRewind;
            try roll.lateRollDev(o, seq, d, kept_n_dev, max_rows);
        }

        /// Fused graph-safe device-scalar rollback + RecoverSSM ring journal advance in 1 launch.
        pub fn lateRollAndCtlDev(o: Self, seq: *prompt.Seq, d: *Draft, kept_n_dev: u64, max_rows: usize) !void {
            if (d.log == null) return error.CannotRewind;
            const store_above: u32 = if (d.recover_ssm) Draft.recover_store_above else batch.late_store;
            try roll.lateRollAndCtlDev(o, seq, d, kept_n_dev, max_rows, store_above);
        }

        /// The pending rows applied to the DeltaNet states in place: they stand at seq.fed as without a log.
        pub fn flushLate(o: Self, seq: *prompt.Seq, d: *Draft) !void {
            if (d.log == null or d.pending == 0) return;
            if (d.open) return error.CannotRewind;
            try o.lateCtl(d);
            if (window_graph.zeroBubbleOn() and window_graph.enabled()) {
                try roll.flushLateGraphed(o, seq, d);
            } else {
                try roll.flushLateRun(o, seq, d);
            }
            d.log_first = 0;
            d.pending = 0;
        }

        /// The window's rows drawn at their keyed positions (fed0 + 1 + r), each within its `masks` row if any.
        pub fn draws(o: Self, d: *Draft, sm: ?Sampling, masks: []const u32, out: []u32) !void {
            return draw.draws(o.h, o.stream(), o.e.gpa, d, sm, masks, out);
        }

        /// Keep the window's first `keep` rows (Python forward.commit) from its saved rows; a repeat is a no-op.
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
                // pending rows: the kept rows stay in the log; the conv windows and n-gram tail move on in one launch
                if (window_graph.zeroBubbleOn()) {
                    try roll.lateRollGraphed(o, seq, d, keep);
                } else {
                    try roll.lateRoll(o, seq, d, keep);
                }
                d.keptLate(keep);
                d.rows = keep;
                d.open = false;
                return;
            }
            try roll.replay(e, s, seq, d, keep);
            d.rows = keep;
            d.open = false;
        }

        /// Roll back several open late-log drafts in one upload + one kernel launch.
        pub fn rollbackLateMany(o: Self, seqs: []const *prompt.Seq, ds: []const *Draft, keeps: []const usize) !void {
            if (o.main != null) return error.UnsupportedRankOperation;
            o.e.round_graph.clear();
            try roll.lateRollMany(o, seqs, ds, keeps);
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
    const f = @import("cuda_mtp_nonfinite_fixture.zig");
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
    // A valid recording head makes the defective rank branch observable instead of dereferencing undefined memory.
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

test "zero-bubble verifyTail routes greedy Head2/Head1b directly to best_out while keeping head_k == 0 untouched" {
    const f = @import("cuda_mtp_nonfinite_fixture.zig");
    const head2 = @import("cuda_head2.zig");
    const D = f.Device;
    const Scratch = struct { ple_nrow: u64 };
    const Engine = struct {
        stream: *const cuda.Stream,
        batch_s: ?*const Scratch,
        collective: ?*const anyopaque = null,
        head2: ?*const head2.Head2 = null,
        head_q: Q4,
        seen_head2_best: u64 = 0,
        seen_tail_head: bool = false,
        fn forward(e: *@This(), comptime Tri: type, _: Tri, _: *prompt.Seq, _: []const u32, hooks: batch.Hooks) !void {
            e.seen_head2_best = hooks.head2_best;
            e.seen_tail_head = if (hooks.tail) |tail| tail.head != null else false;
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
    _ = env.setenv("TF_THOR_ZERO_BUBBLE_GRAPH", "1", 1);
    defer _ = env.unsetenv("TF_THOR_ZERO_BUBBLE_GRAPH");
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
    var seq: prompt.Seq = undefined;
    seq.tail = .{ .d = &driver, .ptr = 0x6000, .len = 0 };
    const st: cuda.Stream = .{ .d = &driver, .handle = null };
    const scratch: Scratch = .{ .ple_nrow = 0x8800 };
    var fake_h2: head2.Head2 = undefined;
    fake_h2.check = null;
    var hq: Q4 = undefined;
    hq.n = vocab;
    hq.native = .{ .codes = 0x9000, .scales = 0, .scale = 1.0, .n = vocab, .k = dims, .npad = vocab, .mode = .bf16 };
    var e: Engine = .{ .stream = &st, .batch_s = &scratch, .head2 = &fake_h2, .head_q = hq };
    const o: Rig = .{ .e = &e, .h = &h };

    // Greedy verify (head_k == 1): Head1b/Head2 writes d.best directly inside the verify graph; no fn_row_best tail launch!
    D.reset();
    d.best_ahead = true;
    try verifyTail(o, &seq, &d, &.{ 1, 2, 3, 4 }, .{ .logits = .all, .host_logits = false, .head_k = 1 }, true);
    try std.testing.expect(d.best_queued);
    try std.testing.expectEqual(d.best.ptr, e.seen_head2_best);
    try std.testing.expect(!e.seen_tail_head);

    // Exact full-vocab BF16 (head_k == 0): MUST NOT set head2_best; falls back to graph-tail fn_row_best.
    D.reset();
    d.best_ahead = true;
    try verifyTail(o, &seq, &d, &.{ 1, 2, 3, 4 }, .{ .logits = .all, .host_logits = false, .head_k = 0 }, true);
    try std.testing.expect(d.best_queued);
    try std.testing.expectEqual(@as(u64, 0), e.seen_head2_best);
    try std.testing.expect(e.seen_tail_head);
}

fn directTopK(sms: []const ?Sampling, act: []const usize) usize {
    for (act) |i| {
        if (mtp.isSampled(sms[i]) and draw.usable(sms[i].?)) return sms[i].?.top_k;
    }
    return 0;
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
    var act: [max_lanes]usize = undefined;
    var n_act: usize = 0;
    for (counts, 0..) |c, i| if (c > 0) {
        act[n_act] = i;
        n_act += 1;
    };
    const is_main_null = !(if (@hasField(@TypeOf(o), "main")) o.main != null else false);
    const can_direct = h.draw_batch.on and is_main_null and @hasDecl(@TypeOf(o), "forwardHeadManyReduce");
    var active_rk: usize = if (can_direct and n_act == n_l) directTopK(sms, act[0..n_act]) else 0;
    var pre_reduced: bool = if (can_direct and n_act == n_l)
        try o.forwardHeadManyReduce(ds, nexts, rows, true, active_rk)
    else blk: {
        try o.forwardHeadMany(ds, nexts, rows, true);
        break :blk false;
    };
    var stops: [max_lanes]mtp.Stop = undefined;
    for (stops[0..ds.len], confidences) |*st, c| st.* = .{ .c = c, .draft_min = mtp.draftMin() };
    var j: usize = 0;
    var best_host: [max_lanes * 4]f32 = undefined;
    var step_ds: [max_lanes]*Draft = undefined;
    var step_next: [max_lanes][1]u32 = undefined;
    var step_nexts: [max_lanes][]const u32 = undefined;
    var step_rows: [max_lanes]u64 = undefined;
    while (n_act > 0 and j < max_chain) : (j += 1) {
        var ready: ?@import("cuda_draft_draw.zig").Ready = null;
        if (can_direct or (h.draw_batch.on and is_main_null)) {
            ready = if (pre_reduced)
                try @import("cuda_draft_draw.zig").loadDirect(h, o.stream(), n_act, active_rk)
            else
                try @import("cuda_draft_draw.zig").gather(h, o.stream(), ds, act[0..n_act], sms);
        } else {
            for (act[0..n_act], 0..) |i, r| try h.best(o.stream(), ds[i].dlogits.ptr, h.ids.len, h.ids.len, 1, h.draw_batch.device.ptr + r * 16);
            try download(o.stream(), std.mem.sliceAsBytes(best_host[0 .. n_act * 4]), h.draw_batch.device.ptr);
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
        pre_reduced = false;
        if (n_step > 0) {
            if (can_direct) {
                active_rk = directTopK(sms, act[0..next_act]);
                pre_reduced = try o.forwardHeadManyReduce(step_ds[0..n_step], step_nexts[0..n_step], step_rows[0..n_step], true, active_rk);
            } else {
                try o.forwardHeadMany(step_ds[0..n_step], step_nexts[0..n_step], step_rows[0..n_step], true);
            }
            for (step_ds[0..n_step]) |d| d.drafted += 1;
        }
        n_act = next_act;
    }
}
