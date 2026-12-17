const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A shared round's streams drafted in one head pass a step (cuda_lanes.zig's draftFn), and the depth log.
        const std = @import("std");
        const lanes = @import("lanes");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_ops = @import("cuda_mtp_ops.zig").NS(S);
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

        pub fn rule(self: anytype, width: usize) Rule {
            const greedy = if (width <= wideStreams()) self.depth_greedy else @min(self.depth_greedy, mtp.default_depth);
            const stop = self.confidence;
            return .{ .greedy = greedy, .greedy_stop = stop };
        }

        /// A chain's stop rule: a greedy stream's from the round, a sampled stream's always the engine's.
        pub fn stopFor(self: anytype, r: Rule, sm: ?mtp.Sampling) f64 {
            return if (mtp.isSampled(sm)) self.confidence else r.greedy_stop;
        }

        /// TF_FLASHNEXT_GREEDY_WIDE: the round width up to which greedy chains keep depth.
        pub const default_wide: usize = 4;
        fn wideStreams() usize {
            return @import("sys").environment.read(usize, "TF_FLASHNEXT_GREEDY_WIDE", default_wide) catch default_wide;
        }

        /// Whether `n` requests draft in one batched head pass: two or more, and no more than its lanes.
        pub fn batchable(n: usize) bool {
            return n > 1 and n <= mtp_ops.max_lanes;
        }

        /// Drafts a `cap`-row cache fed to `fed` holds past its next row: none once full, never a wrapped count.
        pub fn roomAfter(cap: usize, fed: usize) usize {
            return cap -| (fed +| 1);
        }

        fn keepSlice(self: anytype, seqs: anytype, ds: []const *mtp.Draft, counts: []const usize) !void {
            if (comptime @hasField(@TypeOf(self.*), "ranks")) {
                if (self.ranks) |rk| {
                    if (comptime @hasDecl(@TypeOf(rk.*), "keepMany")) {
                        return rk.keepMany(@TypeOf(self.tri()), self.tri(), seqs, ds, counts);
                    }
                    return @import("cuda_rank_verify.zig").NS(S).keepMany(rk, @TypeOf(self.tri()), self.tri(), seqs, ds, counts);
                }
            }
            for (seqs, ds, counts) |q, d, keep| try self.ops().rollback(q, d, keep);
        }

        /// The per-stream fallback, shared by the serving callback and host operation fixtures.
        pub fn single(self: anytype, r: be.DraftRequest, rl: Rule) !void {
            if (r.lanes != null) return error.TreesNotBuilt;
            const l = try self.lane(r.stream);
            const d = if (l.draft) |*x| x else return error.NoDraftHead;
            const SeqPtr = *@TypeOf(l.seq);
            const sq = [_]SeqPtr{&l.seq};
            // the window's kept rows: rollback is idempotent, so a later keep finds it done
            if (r.rows) |path| {
                if (d.open or path.len != d.rows or path.len == 0) try keepSlice(self, sq[0..], &.{d}, &.{path.len});
            } else if (d.open) {
                try keepSlice(self, sq[0..], &.{d}, &.{d.rows});
            }
            if (r.position != l.seq.fed + 1) return error.PositionMismatch;
            // the window's rows past the cache's room cannot run: fewer drafts there
            const count = @min(@min(r.depth, mtp.depthFor(r.stream.sampling, self.depth, rl.greedy)), roomAfter(l.seq.cap, l.seq.fed));
            if (r.rows) |path| {
                for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                if (r.follow.len < path.len) return error.PositionMismatch;
                try self.ops().draft(d, r.follow[0..path.len], d.streams.ptr, r.position, count, r.stream.sampling, stopFor(self, rl, r.stream.sampling), &l.chain);
            } else {
                const first = self.value(r.first orelse return error.NoFirstToken);
                try self.ops().draft(d, &.{first}, d.prompt_last, r.position, count, r.stream.sampling, stopFor(self, rl, r.stream.sampling), &l.chain);
            }
        }

        /// Requests without trees or media drafted together: draftFn's rollbacks.
        pub fn batched(self: anytype, requests: []const be.DraftRequest, done: []bool) !void {
            if (!batchable(requests.len) or done.len < requests.len) return; // each drafts alone
            const rl = rule(self, requests.len);
            const LanePtr = @TypeOf(self.lane(requests[0].stream) catch unreachable);
            const SeqPtr = *@FieldType(@typeInfo(LanePtr).pointer.child, "seq");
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
            var lanes_sel: [mtp_ops.max_lanes]LanePtr = undefined;
            var rb_seqs: [mtp_ops.max_lanes]SeqPtr = undefined;
            var rb_ds: [mtp_ops.max_lanes]*mtp.Draft = undefined;
            var rb_counts: [mtp_ops.max_lanes]usize = undefined;
            var n: usize = 0;
            var rb_n: usize = 0;
            for (requests, 0..) |r, ri| {
                if (r.lanes != null) continue;
                if (mtp.isSampled(r.stream.sampling) and !sampledHeads()) continue;
                const l = try self.lane(r.stream);
                const d = if (l.draft) |*x| x else continue;
                if (d.media != null) continue;
                if (r.rows) |path| {
                    for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                    if (r.follow.len < path.len) return error.PositionMismatch;
                    rb_seqs[rb_n] = &l.seq;
                    rb_ds[rb_n] = d;
                    rb_counts[rb_n] = path.len;
                    rb_n += 1;
                } else if (d.open) {
                    rb_seqs[rb_n] = &l.seq;
                    rb_ds[rb_n] = d;
                    rb_counts[rb_n] = d.rows;
                    rb_n += 1;
                }
                lanes_sel[n] = l;
                ds[n] = d;
                which[n] = ri;
                n += 1;
            }
            if (n < 2) {
                // one stream: it drafts alone below (no state moved here)
                return;
            }
            if (rb_n > 0) try keepSlice(self, rb_seqs[0..rb_n], rb_ds[0..rb_n], rb_counts[0..rb_n]);
            for (0..n) |i| {
                const r = requests[which[i]];
                const l = lanes_sel[i];
                const d = ds[i];
                if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                const room = roomAfter(l.seq.cap, l.seq.fed);
                counts[i] = @min(@min(r.depth, mtp.depthFor(r.stream.sampling, self.depth, rl.greedy)), room);
                if (r.rows) |path| {
                    nexts[i] = r.follow[0..path.len];
                    rows[i] = d.streams.ptr;
                } else {
                    firsts[i] = .{self.value(r.first orelse return error.NoFirstToken)};
                    nexts[i] = &firsts[i];
                    rows[i] = d.prompt_last;
                }
                positions[i] = r.position;
                sms[i] = r.stream.sampling;
                stops[i] = stopFor(self, rl, r.stream.sampling);
                outs[i] = &l.chain;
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
            _ = @import("cuda_draft_entry_test.zig").NS(S);
        }
    };
}
