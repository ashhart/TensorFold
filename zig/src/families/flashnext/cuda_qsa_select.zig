const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Top-block selection a CTA a row, or a cluster of CTAs a row for a few long rows: the same bytes.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        /// CTAs a cluster a row (fn_qsa_select_cl's kQsaClMax).
        pub const cluster: u32 = 8;
        /// Rows a launch at most for the cluster form (one stream's drafted round); 8 rows take two waves on GB10.
        pub const cluster_rows: usize = 3;
        /// Complete blocks a row from which the cluster form pays on GB10 (128K tokens at ratio 4).
        pub const cluster_blocks: usize = 32768;

        /// Whether `m` rows whose last row ends at `ends` take the cluster form.
        pub fn clustered(m: usize, ends: usize) bool {
            return m <= cluster_rows and ends / wt.index_ratio >= cluster_blocks;
        }

        /// Whether `m` rows ending at `ends` take the cluster kernel; captured graphs keep the exact 1-CTA form.
        pub fn useCluster(m: usize, ends: usize, capturing: bool) bool {
            return !capturing and clustered(m, ends);
        }

        /// `m` rows' selections from `scores` into the pass's id, count and flag rows.
        pub fn run(self: anytype, m: usize, ends: usize, pos: u64, ids: u64, nkr: u64, spr: u64, nb: usize) !void {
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
