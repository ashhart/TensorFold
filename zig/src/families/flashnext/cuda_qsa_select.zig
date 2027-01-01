const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Top-block selection a CTA a row, or a cluster of CTAs a row for a few long rows: the same bytes.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const policy = @import("cuda_qsa_select_policy.zig");

        /// CTAs a cluster a row (fn_qsa_select_cl's kQsaClMax).
        pub const cluster: u32 = policy.cluster;
        /// Rows a launch at most for the cluster form (one stream's drafted round); 8 rows take two waves on GB10.
        pub const cluster_rows: usize = policy.cluster_rows;
        /// Complete blocks a row from which the cluster form pays on GB10 (128K tokens at ratio 4).
        pub const cluster_blocks: usize = policy.cluster_blocks;

        /// Whether `m` rows whose last row ends at `ends` take the cluster form.
        pub fn clustered(m: usize, ends: usize) bool {
            return policy.clustered(m, ends, wt.index_ratio);
        }

        /// Whether `m` rows ending at `ends` take the cluster kernel; captured graphs keep the exact 1-CTA form.
        pub fn useCluster(m: usize, ends: usize, capturing: bool) bool {
            return policy.useCluster(m, ends, wt.index_ratio, capturing);
        }

        /// Score blocks through the regular path unless the draft reuse hook owns those scores.
        pub fn scoreFresh(
            self: anytype,
            iq: u64,
            pooled: u64,
            pos: u64,
            scores: u64,
            nb: usize,
            m: usize,
            ends: usize,
            pg: anytype,
        ) !void {
            if (ends / wt.index_ratio <= wt.index_top) return;
            if (comptime @hasField(@TypeOf(self.*), "reuse")) {
                if (self.reuse != null) return;
            }
            try self.tri.qsaScores(iq, pooled, pos, scores, nb, m, @min(nb, (ends + wt.index_ratio - 1) / wt.index_ratio), pg);
        }

        /// Rows select into pass IDs/counts/flags; guarded reuse is draft-only and other callers stay fresh.
        pub fn run(self: anytype, m: usize, ends: usize, pos: u64, ids: u64, nkr: u64, spr: u64, nb: usize) !void {
            const reuse = @import("cuda_qsa_reuse.zig").NS(S);
            if (comptime reuse.supported and @hasField(@TypeOf(self.*), "reuse")) {
                if (self.reuse) |call| {
                    @import("std").debug.assert(m == 1 and self.lanes.len == 0 and self.seq.pooled.len == 1 and
                        ids == self.s.qids and nkr == self.s.qnk and spr == self.s.qspr);
                    try reuse.run(self, call, self.s.iq, self.seq.pooled[0].ptr, pos, nb, ends, runFresh);
                    return;
                }
            }
            return runFresh(self, m, ends, pos, ids, nkr, spr, nb);
        }

        fn runFresh(self: anytype, m: usize, ends: usize, pos: u64, ids: u64, nkr: u64, spr: u64, nb: usize) !void {
            var a: cuda.Args = .{};
            a.add(self.seq.scores);
            a.add(pos);
            a.add(ids);
            a.add(nkr);
            a.add(spr);
            a.add(wt.cint(nb));
            a.add(wt.cint(wt.index_idw));
            a.add(wt.cint(wt.index_top));
            a.add(wt.cint(wt.index_ratio));
            const rows: u32 = @intCast(m);
            if (self.k.select_cl) |f| if (clustered(m, ends)) {
                const capturing = (try cuda.graph.captureStatus(self.stream)) != .none;
                if (useCluster(m, ends, capturing)) {
                    const cfg: cuda.launch.Config = .{
                        .pdl = self.k.pdl,
                        .grid = .{ .x = cluster, .y = rows },
                        .block = .{ .x = 1024 },
                        .cluster = .{ .x = cluster },
                    };
                    return cuda.launch.launch(f, cfg, self.stream, &a);
                }
            };
            try cuda.launch.launch(self.k.select, .{ .pdl = self.k.pdl, .grid = .{ .x = rows }, .block = .{ .x = 1024 } }, self.stream, &a);
        }
    };
}

test "the cluster form takes few rows over long contexts only" {
    const sel = NS(flashnext_geom.qwen4_moe);
    try @import("std").testing.expect(sel.clustered(1, 1_000_000));
    try @import("std").testing.expect(sel.clustered(3, 4 * 32768));
    try @import("std").testing.expect(!sel.clustered(3, 4 * 32768 - 1));
    try @import("std").testing.expect(!sel.clustered(4, 1_000_000));
}

test "one-row MTP reuse does not queue the ordinary sparse score launch" {
    const t = @import("std").testing;
    const shape = flashnext_geom.qwen4_moe;
    const select = NS(shape);
    const Tri = struct {
        launches: *usize,
        pub fn qsaScores(self: @This(), _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype) !void {
            self.launches.* += 1;
        }
    };
    const Pass = struct {
        tri: Tri,
        reuse: ?@import("cuda_qsa_reuse.zig").Call = null,
    };

    var launches: usize = 0;
    const fresh = Pass{ .tri = .{ .launches = &launches } };
    try select.scoreFresh(&fresh, 0, 0, 0, 0, 1024, 1, 2052, 0);
    try t.expectEqual(@as(usize, 1), launches);

    const draft_miss = Pass{ .tri = .{ .launches = &launches }, .reuse = .{ .anchor = 1, .allow = false } };
    try select.scoreFresh(&draft_miss, 0, 0, 0, 0, 1024, 1, 2052, 0);
    try t.expectEqual(@as(usize, 1), launches);

    const draft_hit = Pass{ .tri = .{ .launches = &launches }, .reuse = .{ .anchor = 1, .allow = true } };
    try select.scoreFresh(&draft_hit, 0, 0, 0, 0, 1024, 1, 2052, 0);
    try t.expectEqual(@as(usize, 1), launches);
}
