const std = @import("std");
const flashnext_geom = @import("cuda_shape.zig");

pub const tp_shared_draws = "TF_FLASHNEXT_TP_SHARED_DRAWS";
/// The switch read once a process: 0 unread, 1 off, 2 on (tests store 1 or 2 here).
pub var tp_draws = std.atomic.Value(u8).init(0);

/// TF_FLASHNEXT_TP_SHARED_DRAWS=1: at TP=2 rank 0 draws a shared group's rows at once from the pass's scores.
pub fn tpSharedDraws() bool {
    const seen = tp_draws.load(.monotonic);
    if (seen != 0) return seen == 2;
    // the startup check refused every malformed value already, so a plain default stands here
    const on = @import("sys").environment.read(bool, tp_shared_draws, false) catch false;
    tp_draws.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A round's drafted windows grouped into shared verify passes (cuda_lanes.zig's verifyFn).
        const lanes = @import("lanes");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const be = lanes.backend;
        const pens = @import("cuda_penalties.zig").NS(S);
        const lp = @import("cuda_logprobs.zig").NS(S);

        /// Windows a shared pass takes at most (a round's streams).
        const round_streams = 32;

        /// The drafted windows verified in shared passes of up to `cap` rows (both ranks' at TP=2), then drawn.
        pub fn windows(self: anytype, wins: []const be.Window, out: []be.Verified, drafted: []const usize, row_ids: []const [mtp.max_rows]u32, cap: usize) !void {
            var seqs: [round_streams]*prompt.Seq = undefined;
            var ds: [round_streams]*mtp.Draft = undefined;
            var dls: [round_streams]*dflash2.Lane = undefined;
            var idss: [round_streams][]const u32 = undefined;
            var at: usize = 0;
            while (at < drafted.len) {
                var n: usize = 0;
                var rows: usize = 0;
                while (at + n < drafted.len and n < round_streams) : (n += 1) {
                    const w = wins[drafted[at + n]];
                    if (n > 0 and rows + w.rows() > cap) break;
                    const l = try self.lane(w.stream);
                    seqs[n] = &l.seq;
                    ds[n] = &l.draft.?;
                    if (comptime @hasField(@TypeOf(self.*), "dflash")) {
                        if (self.dflash != null) dls[n] = &l.dflash.?;
                    }
                    idss[n] = row_ids[drafted[at + n]][0..w.rows()];
                    rows += w.rows();
                }
                if (comptime @hasField(@TypeOf(self.*), "dflash")) {
                    if (self.dflash) |df| {
                        const tri = self.tri();
                        const shared = n > 1 and cap > 1;
                        if (!shared) {
                            for (seqs[0..n], ds[0..n], dls[0..n], idss[0..n]) |q, d, dl, ids| try df.verify(@TypeOf(tri), tri, self.engine, self.stream, q, d, dl, ids);
                        } else try df.verifyMany(@TypeOf(tri), tri, self.engine, self.stream, seqs[0..n], ds[0..n], dls[0..n], idss[0..n], self.logits.ptr);
                        const has_lp = comptime @hasField(@TypeOf(self.*), "lp");
                        const want_lp = if (has_lp) lp.anyLogprobs(wins, out, drafted[at..][0..n]) else false;
                        const pen_on = pens.anyActive(wins, drafted[at..][0..n]);
                        const raw_saved: ?[]u8 = if (has_lp) (if (want_lp and pen_on) try lp.saveRawDrafted(self, wins, out, drafted[at..][0..n], ds[0..n], shared) else null) else null;
                        defer if (has_lp) if (raw_saved) |b| self.gpa.free(b);
                        if (pen_on) try self.penalize(wins, drafted[at..][0..n], ds[0..n], shared);
                        if (shared) {
                            var sms: [round_streams]?mtp.Sampling = undefined;
                            var masks: [round_streams][]const u32 = undefined;
                            var outputs: [round_streams][]u32 = undefined;
                            for (drafted[at..][0..n], 0..) |wi, i| {
                                sms[i] = wins[wi].stream.sampling;
                                masks[i] = wins[wi].masks;
                                outputs[i] = out[wi].sampled[0..wins[wi].rows()];
                            }
                            try df.drawsMany(self.stream, self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
                        } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try df.draws(self.stream, d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
                        if (has_lp) if (want_lp) try lp.finishDrafted(self, wins, out, drafted[at..][0..n], ds[0..n], shared, raw_saved);
                        at += n;
                        continue;
                    }
                }
                if (n == 1 or cap <= 1) {
                    // TF_FLASHNEXT_GRAPH_TAIL: row-best condition (penalized rows wait until after edit)
                    for (drafted[at..][0..n], ds[0..n]) |wi, d| d.best_ahead = @import("cuda_mtp_draw.zig").NS(S).bestFirst(wins[wi].stream.sampling, wins[wi].masks) and !wins[wi].stream.penalties.active();
                    for (seqs[0..n], ds[0..n], idss[0..n]) |q, d, ids| try self.ops().verify(q, d, ids);
                } else if (self.ranks) |r| {
                    try r.verifyMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
                } else try self.ops().verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
                // rank 0's scores hold every window's rows as its own logits copy them (cuda_batch_head.zig)
                const shared_draws = n > 1 and cap > 1 and (self.ranks == null or tpSharedDraws());
                // penalized windows' rows lowered before any draw reads them (none: nothing runs)
                const has_lp = comptime @hasField(@TypeOf(self.*), "lp");
                const want_lp = if (has_lp) lp.anyLogprobs(wins, out, drafted[at..][0..n]) else false;
                const pen_on = pens.anyActive(wins, drafted[at..][0..n]);
                const raw_saved: ?[]u8 = if (has_lp) (if (want_lp and pen_on) try lp.saveRawDrafted(self, wins, out, drafted[at..][0..n], ds[0..n], shared_draws) else null) else null;
                defer if (has_lp) if (raw_saved) |b| self.gpa.free(b);
                if (pen_on) try self.penalize(wins, drafted[at..][0..n], ds[0..n], shared_draws);
                if (shared_draws) {
                    var sms: [round_streams]?mtp.Sampling = undefined;
                    var masks: [round_streams][]const u32 = undefined;
                    var outputs: [round_streams][]u32 = undefined;
                    for (drafted[at..][0..n], 0..) |wi, i| {
                        sms[i] = wins[wi].stream.sampling;
                        masks[i] = wins[wi].masks;
                        outputs[i] = out[wi].sampled[0..wins[wi].rows()];
                    }
                    try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
                } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try self.ops().draws(d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
                if (has_lp) if (want_lp) try lp.finishDrafted(self, wins, out, drafted[at..][0..n], ds[0..n], shared_draws, raw_saved);
                at += n;
            }
        }

        test {
            _ = @import("cuda_lanes_verify_test.zig").NS(S);
        }
    };
}
