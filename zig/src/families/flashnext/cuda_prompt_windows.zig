const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Several streams' drafted windows in one batched pass (Engine.windows), each row's bits its lone pass's.
        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const batch = prompt.batch;
        const pocket = @import("cuda_pocket.zig").NS(S);
        const vocab = @import("cuda_prompt_wt.zig").NS(S).vocab;
        const window_graph = @import("cuda_window_graph.zig").NS(S);
        const loop_graphs = @import("cuda_loop_graphs.zig").NS(S);
        const loop_pass = @import("cuda_loop_pass.zig").NS(S);
        const head_screen = @import("cuda_head_screen.zig").NS(S);
        const Engine = prompt.Engine;
        const Seq = prompt.Seq;

        /// A drafted window on one GPU as a graph; true once run.
        pub fn forwardGraph(e: *Engine, comptime Tri: type, p: *batch.Pass(Tri), seq: *Seq, ids: []const u32, hooks: batch.Hooks) !bool {
            if (!window_graph.enabled() or hooks.logits != .all or hooks.host_logits or hooks.moe_add != null) return false;
            if (ids.len > @import("cuda_mtp.zig").NS(S).max_rows or ids.len > p.s.cap or e.collective != null or seq.media != null or p.m.pocket != null) return false;
            // --loop-adapter: scratch and extra pass Keeps (spare states, logs) join key (cuda_loop_graphs.zig)
            if (e.loop != null and !loop_graphs.graphsOn()) return false;
            var key = window_graph.Key.init(seq, seq.fed, ids.len, p.s, p.seq.scores, @intFromPtr(p.m.layers.ptr), hooks);
            if (e.loop) |lp| {
                try loop_pass.ready(lp, p.s.cap);
                var d: loop_graphs.Digest = .{};
                d.scratch(lp);
                d.keep(hooks.keep);
                key = loop_graphs.extend(key, d.final());
            }
            try window_graph.stageWindow(p, ids, seq.fed);
            try e.graphs.window.run(e.gpa, e.stream.*, key, window_graph.Chunk(batch.Pass(Tri)){ .p = p, .ids = ids, .pos0 = seq.fed });
            seq.fed += ids.len;
            return true;
        }

        /// A stream's window in a shared pass: rows, rollback, hidden rows, taps and scores.
        pub const Window = struct { seq: *Seq, ids: []const u32, keep: ?*const batch.Keep = null, streams: u64 = 0, logits: u64 = 0, taps: u64 = 0 };

        /// Several streams' windows in one batched pass; `out` holds all scores.
        pub fn windows(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64) !void {
            return windowsWithTapsBest(e, Tri, tri, wins, out, null, .{});
        }

        /// Shared verify pass; when `greedy_best` is set, writes certified unmasked greedy [rows, 4] fp32 argmax.
        pub fn windowsBest(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, greedy_best: ?head_screen.GreedyBestOut) !void {
            return windowsWithTapsBest(e, Tri, tri, wins, out, greedy_best, .{});
        }

        /// Shared verify windows with optional target hidden-state taps for an external drafter (e.g. DFlash2).
        pub fn windowsWithTaps(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, taps: batch.Taps) !void {
            return windowsWithTapsBest(e, Tri, tri, wins, out, null, taps);
        }

        pub fn windowsWithTapsBest(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, greedy_best: ?head_screen.GreedyBestOut, taps: batch.Taps) !void {
            if (wins.len == 0) return error.UnexpectedTensor;
            const host_verify = @import("cuda_batch_state.zig").NS(S).verifyHostLogits();
            if (greedy_best != null and host_verify) return error.UnexpectedTensor;
            var total: usize = 0;
            var cap: usize = 0;
            for (wins) |w| {
                if (w.ids.len == 0 or w.seq.fed + w.ids.len > w.seq.cap) return error.UnexpectedTensor;
                total += w.ids.len;
                cap = @max(cap, w.seq.cap);
            }
            if (total > e.chunk) return error.UnexpectedTensor;
            const lanes = try e.gpa.alloc(batch.Lane, wins.len);
            defer e.gpa.free(lanes);
            const ids = try e.gpa.alloc(u32, total);
            defer e.gpa.free(ids);
            // an untaught stream's rows read no pocket, as in a round
            const untaught = try e.gpa.alloc(bool, total);
            defer e.gpa.free(untaught);
            const scales = try e.gpa.alloc(f32, total);
            defer e.gpa.free(scales);
            const s = try e.reserve(total);
            const scores = try e.reserveScores(cap, s.cap);
            var at: usize = 0;
            for (wins, lanes) |w, *l| {
                l.* = .{ .seq = w.seq.view(scores), .pos = w.seq.fed, .rows = w.ids.len, .keep = w.keep, .streams = w.streams, .logits = w.logits, .taps = w.taps };
                @memcpy(ids[at..][0..w.ids.len], w.ids);
                @memset(untaught[at..][0..w.ids.len], w.seq.untaught);
                at += w.ids.len;
            }
            const reads = pocket.reads(untaught, scales);
            defer e.taught_rows = 0;
            if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
            var p: batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = e.stream.*,
                .tri = tri,
                .k = &e.batch_k,
                .s = s,
                .m = if (reads == .none) e.shipped() else e.model(),
                .seq = lanes[0].seq,
                .lanes = lanes,
                .hooks = .{ .logits = .all, .logits_out = out, .greedy_best = greedy_best, .taps = taps },
            };
            const best_key: u64 = if (greedy_best) |gb| gb.ptr else 0;
            const media = for (wins) |w| {
                if (w.seq.media != null) break true;
            } else false;
            if (window_graph.enabled() and reads == .none and p.m.pocket == null and e.collective == null and !media and (e.loop == null or loop_graphs.graphsOn())) {
                // on one GPU: staged, then the pass as a graph keyed by every lane's buffers
                const attn = @import("cuda_batch_lanes.zig").NS(S).useAttn(&p, ids.len);
                var key = window_graph.SharedKey.initTapsBest(lanes, s, scores, @intFromPtr(p.m.layers.ptr), out, best_key, attn, taps);
                if (e.loop) |lp| {
                    try loop_pass.ready(lp, s.cap);
                    var d: loop_graphs.Digest = .{};
                    d.scratch(lp);
                    for (lanes) |l| d.keep(l.keep);
                    key = loop_graphs.extend(key, d.final());
                }
                try window_graph.stageWindow(&p, ids, 0);
                try e.graphs.shared.run(e.gpa, e.stream.*, key, window_graph.Chunk(batch.Pass(Tri)){ .p = &p, .ids = ids, .pos0 = 0 });
            } else try p.chunk(ids, 0, null);
            try e.complete();
            // each stream's last row in its host scores only when asked: the drafted windows' draws read `out`
            const d = e.stream.d;
            const host = greedy_best == null and host_verify;
            at = 0;
            for (wins) |w| {
                at += w.ids.len;
                if (host) try cuda.memory.download(d, out + (at - 1) * vocab * 2, std.mem.sliceAsBytes(w.seq.logits)[0 .. vocab * 2]);
                w.seq.fed += w.ids.len;
            }
        }
    };
}
