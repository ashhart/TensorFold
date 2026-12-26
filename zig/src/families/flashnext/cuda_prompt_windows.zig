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
            if (!window_graph.enabled() or hooks.stream_rows.bases.len > 0 or hooks.logits != .all or hooks.host_logits or hooks.moe_add != null) return false;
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
            if (canGraphShared(window_graph.enabled(), p.m.pocket != null, e.collective != null, media, e.loop != null, loop_graphs.graphsOn())) {
                // on one GPU: staged, then graphed (slot-agnostic when multi-lane kernels read device tables)
                const attn = @import("cuda_batch_lanes.zig").NS(S).useAttn(&p, ids.len);
                var key = if (attn and canStageAll(&p, lanes))
                    window_graph.SharedKey.initStagedBest(lanes, s, scores, @intFromPtr(p.m.layers.ptr), out, best_key, taps, gdnKeepsMask(&p, lanes))
                else
                    window_graph.SharedKey.initTapsBest(lanes, s, scores, @intFromPtr(p.m.layers.ptr), out, best_key, attn, taps);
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
                if (e.ngram.profile_io != null) {
                    try e.reportPleReceipt(w.seq, "verify", w.seq.fed, false);
                    const width = if (greedy_best != null) @as(usize, 4 * @sizeOf(f32)) else vocab * 2;
                    const source = if (greedy_best) |best| best.ptr else out;
                    const bytes = try e.gpa.alloc(u8, w.ids.len * width);
                    defer e.gpa.free(bytes);
                    const view: cuda.DeviceBuffer = .{ .d = d, .ptr = source + (at - w.ids.len) * width, .len = bytes.len };
                    try view.download(0, bytes);
                    e.reportPleLogits(if (greedy_best != null) "verify_best" else "verify", w.seq, w.seq.fed, bytes);
                }
            }
        }

        /// Whether a shared verify pass may capture/replay a CUDA graph (pockets gated by `p.m.pocket != null`).
        pub fn canGraphShared(enabled: bool, pocket_active: bool, collective: bool, media: bool, has_loop: bool, loop_graphs_on: bool) bool {
            return enabled and !pocket_active and !collective and !media and (!has_loop or loop_graphs_on);
        }

        /// Whether multi-lane kernels (attn, GDN, PLE, taps) read device-staged tables with no per-lane copies.
        pub fn canStageAll(p: anytype, lanes: []const batch.Lane) bool {
            const gdn_lanes = @import("cuda_batch_gdn_lanes.zig").NS(S);
            const ple_lanes = @import("cuda_batch_ple_lanes.zig").NS(S);
            const wt = @import("cuda_prompt_wt.zig").NS(S);
            const gdn = @import("cuda_gdn.zig").NS(S);
            if (comptime !@hasDecl(@TypeOf(p.tri), "pleConvLanesFn")) return false;
            if (!gdn_lanes.on() or lanes.len < 2 or lanes.len > gdn_lanes.gdn_lanes_max or lanes.len > ple_lanes.max_lanes) return false;
            if (p.m.collective != null or p.m.loop != null or p.tri.pleConvLanesFn() == null) return false;
            var has_linear = false;
            for (p.m.layers) |*lw| {
                if (!lw.linear) continue;
                has_linear = true;
                if (!lw.heads.eql(.full)) return false;
            }
            if (!has_linear) return false;
            var row0: usize = 0;
            for (lanes) |l| {
                if (l.streams != 0 or l.logits != 0 or l.rows >= 64) return false;
                if ((p.s.proj + row0 * gdn.proj_width * 2) % 16 != 0) return false;
                row0 += l.rows;
            }
            for (p.m.layers, 0..) |*lw, layer| {
                if (!lw.linear) continue;
                const li = wt.linearIndex(layer);
                for (lanes) |l| {
                    if (li >= l.seq.conv.len or li >= l.seq.state.len) return false;
                    const lk: batch.LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
                    if (lk.log != 0 and lk.state_out == 0) return false;
                    if (l.seq.conv[li].ptr % 16 != 0 or lk.proj % 16 != 0 or lk.hist % 16 != 0) return false;
                }
            }
            return true;
        }

        /// Bitmask of linear layers whose lanes require `fn_gdn_lanes_keep` rollback copies.
        pub fn gdnKeepsMask(p: anytype, lanes: []const batch.Lane) u64 {
            const wt = @import("cuda_prompt_wt.zig").NS(S);
            var mask: u64 = 0;
            for (p.m.layers, 0..) |*lw, layer| {
                if (!lw.linear) continue;
                const li = wt.linearIndex(layer);
                for (lanes) |l| {
                    const lk: batch.LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
                    if (lk.proj != 0 or lk.hist != 0) {
                        mask |= @as(u64, 1) << @intCast(li);
                        break;
                    }
                }
            }
            return mask;
        }
    };
}
