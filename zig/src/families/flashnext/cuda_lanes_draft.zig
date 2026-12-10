const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // A shared round's streams drafted in one head pass a step (cuda_lanes.zig's draftFn), and the depth log.
        const std = @import("std");
        const lanes = @import("lanes");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_ops = @import("cuda_mtp_ops.zig").NS(S);
        const exl3_draft = @import("exl3/model/exl3_draft_policy.zig");
        const be = lanes.backend;

        /// TF_FLASHNEXT_BATCH_HEADS=0 drafts a shared round's streams one at a time.
        pub fn batchHeads() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_BATCH_HEADS", true) catch true;
        }

        /// TF_FLASHNEXT_SAMPLED_HEADS=0 keeps sampled streams out of a batched head.
        pub fn sampledHeads() bool {
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_SAMPLED_HEADS", true) catch true;
        }

        /// TF_FLASHNEXT_DEPTH_LOG=1: every 200 draft calls, the drafts a stream got.
        var depth_hist: [5][max_hist]u64 = @splat(@splat(0));
        var depth_calls: u64 = 0;
        const max_hist = 17;

        /// A round's greedy chains: depth (main's 6 past `wideStreams()` drafting) and the configured stop.
        pub const Rule = struct { greedy: usize, greedy_stop: f64 };

        fn poolLines(self: anytype) usize {
            if (@hasField(@TypeOf(self.*), "exl3")) {
                if (self.exl3) return self.exl3_pool_lines;
            }
            return 0;
        }

        pub const shared_stop: f64 = 0.6;
        pub fn rule(self: anytype, width: usize) Rule {
            if (@hasField(@TypeOf(self.*), "exl3")) if (self.exl3) {
                const shared = sharedRule() and busy(&self.lanes);
                const wide_greedy = if (width <= wideStreams()) self.depth_greedy else @min(self.depth_greedy, mtp.default_depth);
                return .{ .greedy = exl3_draft.greedyDepth(poolLines(self), shared, wide_greedy), .greedy_stop = if (shared) shared_stop else self.confidence };
            };

            const greedy = if (width <= wideStreams()) self.depth_greedy else @min(self.depth_greedy, mtp.default_depth);
            const stop = self.confidence;
            return .{ .greedy = greedy, .greedy_stop = stop };
        }

        /// A chain's stop rule: a greedy stream's from the round, a sampled stream's from EXL3 policy or engine.
        pub fn stopFor(self: anytype, r: Rule, sm: ?mtp.Sampling) f64 {
            if (mtp.isSampled(sm)) return exl3_draft.sampledStop(poolLines(self), sharedRule() and busy(&self.lanes), self.confidence);
            return r.greedy_stop;
        }

        /// Chain depth cap for a stream in a round, applying EXL3 shared-round sampled limits when pooled.
        pub fn depthFor(self: anytype, r: Rule, sm: ?mtp.Sampling) usize {
            const sampled = exl3_draft.sampledDepth(poolLines(self), sharedRule() and busy(&self.lanes), self.depth);
            return mtp.depthFor(sm, sampled, r.greedy);
        }

        /// TF_FLASHNEXT_GREEDY_WIDE: the round width up to which greedy chains keep depth.
        pub const default_wide: usize = 4;
        fn wideStreams() usize {
            return @import("sys").environment.read(usize, "TF_FLASHNEXT_GREEDY_WIDE", default_wide) catch default_wide;
        }

        fn sharedRule() bool {
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_SHARED_DRAFTS", true) catch true;
        }

        /// More than one stream in `lanes` is neither finished nor paused: decoding, filling or resuming.
        pub fn busy(lanes_map: anytype) bool {
            var open: usize = 0;
            var it = lanes_map.keyIterator();
            while (it.next()) |st| {
                if (st.*.finished or st.*.paused) continue;
                open += 1;
                if (open > 1) return true;
            }
            return false;
        }

        /// Requests without trees or media drafted together: draftFn's rollbacks.
        pub fn batched(self: anytype, requests: []const be.DraftRequest, done: []bool) !void {
            const rl = rule(self, requests.len);
            var ds: [mtp_ops.max_lanes]*mtp.Draft = undefined;
            var nexts: [mtp_ops.max_lanes][]const u32 = undefined;
            var firsts: [mtp_ops.max_lanes][1]u32 = undefined;
            var rows: [mtp_ops.max_lanes]u64 = undefined;
            var counts: [mtp_ops.max_lanes]usize = undefined;
            var positions: [mtp_ops.max_lanes]u64 = undefined;
            var sms: [mtp_ops.max_lanes]?mtp.Sampling = undefined;
            var stops: [mtp_ops.max_lanes]f64 = undefined;
            var outs: [mtp_ops.max_lanes]*mtp.Chain = undefined;
            var which: [mtp_ops.max_lanes]usize = undefined;
            var n: usize = 0;
            for (requests, 0..) |r, ri| {
                if (r.lanes != null) continue;
                if (mtp.isSampled(r.stream.sampling) and !sampledHeads()) continue;
                const l = try self.lane(r.stream);
                const d = if (l.draft) |*x| x else continue;
                if (d.media != null) continue;
                if (r.rows) |path| {
                    for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                    if (r.follow.len < path.len) return error.PositionMismatch;
                }
                if (r.rows) |path| try self.ops().rollback(&l.seq, d, path.len) else {
                    if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
                }
                if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                const room = l.seq.cap - l.seq.fed - 1;
                counts[n] = @min(@min(r.depth, depthFor(self, rl, r.stream.sampling)), room);
                if (r.rows) |path| {
                    nexts[n] = r.follow[0..path.len];
                    rows[n] = d.streams.ptr;
                } else {
                    firsts[n] = .{self.value(r.first orelse return error.NoFirstToken)};
                    nexts[n] = &firsts[n];
                    rows[n] = d.prompt_last;
                }
                ds[n] = d;
                positions[n] = r.position;
                sms[n] = r.stream.sampling;
                stops[n] = stopFor(self, rl, r.stream.sampling);
                outs[n] = &l.chain;
                which[n] = ri;
                n += 1;
            }
            if (n < 2) {
                // one stream: it drafts alone below (its rollback is idempotent)
                return;
            }
            try self.ops().draftMany(ds[0..n], nexts[0..n], rows[0..n], counts[0..n], positions[0..n], sms[0..n], stops[0..n], outs[0..n]);
            for (which[0..n]) |ri| done[ri] = true;
        }

        /// TF_FLASHNEXT_DEPTH_LOG=1: each stream's chain length by how many streams drafted together.
        pub fn depthLog(self: anytype, requests: []const be.DraftRequest) void {
            const v = std.c.getenv("TF_FLASHNEXT_DEPTH_LOG") orelse return;
            if (!std.mem.eql(u8, std.mem.span(v), "1")) return;
            const w = @min(requests.len, 5) - 1;
            for (requests) |r| {
                const l = self.lane(r.stream) catch continue;
                depth_hist[w][@min(l.chain.n, max_hist - 1)] += 1;
            }
            depth_calls += 1;
            if (depth_calls % 200 != 0) return;
            for (depth_hist, 1..) |row, width| {
                var any: u64 = 0;
                for (row) |c| any += c;
                if (any == 0) continue;
                std.debug.print("DEPTH width={d}{s}", .{ width, if (width == 5) "+" else "" });
                for (row, 0..) |c, d| if (c > 0) std.debug.print(" {d}:{d}", .{ d, c });
                std.debug.print("\n", .{});
            }
        }

        test {
            _ = @import("cuda_lanes_draft_test.zig").NS(S);
        }
    };
}
