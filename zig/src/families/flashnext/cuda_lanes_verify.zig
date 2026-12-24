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
        const head_screen = @import("cuda_head_screen.zig").NS(S);

        /// Windows a shared pass takes at most (a round's streams).
        const round_streams = 32;

        /// One window's logprob rows: the device rows at `src`, a pick a row at `picks`, the words into slot `slot`.
        pub const LogprobLaunch = struct {
            ctx: *anyopaque,
            launch: *const fn (ctx: *anyopaque, src: u64, picks: []const u32, k: u8, slot: usize) anyerror!void,
            /// A raw copy of `src`'s `rows` taken before `penalize` lowers them; returns the address to read instead.
            keep_raw: *const fn (ctx: *anyopaque, src: u64, rows: usize, slot: usize) anyerror!u64,
        };

        /// The drafted windows verified in shared passes of up to `cap` rows (both ranks' at TP=2), then drawn.
        pub fn windows(self: anytype, wins: []const be.Window, out: []be.Verified, drafted: []const usize, row_ids: []const [mtp.max_rows]u32, cap: usize, rows_hook: ?LogprobLaunch) !void {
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
                const any_pen = pens.anyActive(wins, drafted[at..][0..n]);
                var any_sampled = false;
                var any_masked = false;
                for (drafted[at..][0..n]) |wi| {
                    if (mtp.isSampled(wins[wi].stream.sampling)) any_sampled = true;
                    if (wins[wi].masks.len != 0) any_masked = true;
                }
                const verify_host = @import("cuda_batch_state.zig").NS(S).verifyHostLogits();
                const screen_on = if (comptime @hasField(@TypeOf(self.*), "engine")) self.engine.head_screen != null else false;
                if (comptime @hasField(@TypeOf(self.*), "dflash")) {
                    if (self.dflash) |df| {
                        const tri = self.tri();
                        const shared = n > 1 and cap > 1;
                        const greedy_best = head_screen.selectGreedyBest(.{
                            .shared = shared,
                            .rows = rows,
                            .single_rank = true,
                            .screen_on = screen_on,
                            .verify_host = verify_host,
                            .draw_batch_on = df.verify_ops.draw_batch.on,
                            .draw_batch_ptr = df.verify_ops.draw_batch.device.ptr,
                            .any_penalties = any_pen,
                            .any_sampled = any_sampled,
                            .any_masked = any_masked,
                        });
                        if (!shared) {
                            for (drafted[at..][0..n], ds[0..n]) |wi, d| d.best_ahead = @import("cuda_mtp_draw.zig").NS(S).bestFirst(wins[wi].stream.sampling, wins[wi].masks) and !wins[wi].stream.penalties.active();
                            for (seqs[0..n], ds[0..n], dls[0..n], idss[0..n]) |q, d, dl, ids| try df.verify(@TypeOf(tri), tri, self.engine, self.stream, q, d, dl, ids);
                        } else if (greedy_best != null) {
                            try df.verifyManyBest(@TypeOf(tri), tri, self.engine, self.stream, seqs[0..n], ds[0..n], dls[0..n], idss[0..n], self.logits.ptr, greedy_best);
                        } else try df.verifyMany(@TypeOf(tri), tri, self.engine, self.stream, seqs[0..n], ds[0..n], dls[0..n], idss[0..n], self.logits.ptr);
                        if (any_pen) try self.penalize(wins, drafted[at..][0..n], ds[0..n], shared);
                        if (shared) {
                            var sms: [round_streams]?mtp.Sampling = undefined;
                            var masks: [round_streams][]const u32 = undefined;
                            var outputs: [round_streams][]u32 = undefined;
                            for (drafted[at..][0..n], 0..) |wi, i| {
                                sms[i] = wins[wi].stream.sampling;
                                masks[i] = wins[wi].masks;
                                outputs[i] = out[wi].sampled[0..wins[wi].rows()];
                            }
                            if (greedy_best != null) {
                                try df.drawsManyReady(self.stream, self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n], true);
                            } else try df.drawsMany(self.stream, self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
                        } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try df.draws(self.stream, d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
                        at += n;
                        continue;
                    }
                }
                const draw_batch_info: struct { on: bool, ptr: u64 } = blk: {
                    if (comptime @hasField(@TypeOf(self.*), "head")) {
                        if (self.head) |h| break :blk .{ .on = h.draw_batch.on, .ptr = h.draw_batch.device.ptr };
                    }
                    break :blk .{ .on = false, .ptr = 0 };
                };
                // a round asking for logprob rows needs the full head's rows, which the greedy screen never writes
                const greedy_best = if (rows_hook != null) null else head_screen.selectGreedyBest(.{
                    .shared = n > 1 and cap > 1,
                    .rows = rows,
                    .single_rank = self.ranks == null,
                    .screen_on = screen_on,
                    .verify_host = verify_host,
                    .draw_batch_on = draw_batch_info.on,
                    .draw_batch_ptr = draw_batch_info.ptr,
                    .any_penalties = any_pen,
                    .any_sampled = any_sampled,
                    .any_masked = any_masked,
                });
                if (n == 1 or cap <= 1) {
                    // TF_FLASHNEXT_GRAPH_TAIL: row-best condition (penalized rows wait until after edit)
                    for (drafted[at..][0..n], ds[0..n]) |wi, d| d.best_ahead = @import("cuda_mtp_draw.zig").NS(S).bestFirst(wins[wi].stream.sampling, wins[wi].masks) and !wins[wi].stream.penalties.active();
                    // each lone window lowered and drawn before the next verifies: paged drafts score into one buffer
                    for (seqs[0..n], ds[0..n], idss[0..n], drafted[at..][0..n], 0..) |q, d, ids, wi, i| {
                        const in_lanes = d.logit_paged and self.ranks == null;
                        if (in_lanes) try self.ops().verifyIn(q, d, ids, self.logits.ptr) else try self.ops().verify(q, d, ids);
                        // an asking window's rows where its verify wrote them, copied raw before `penalize` lowers them
                        const asks = rows_hook != null and out[wi].rows.len > 0;
                        const src = if (in_lanes) self.logits.ptr else d.logits.ptr;
                        const raw = if (asks and wins[wi].stream.penalties.active()) try rows_hook.?.keep_raw(rows_hook.?.ctx, src, wins[wi].rows(), wi) else src;
                        if (wins[wi].stream.penalties.active()) try self.penalize(wins, drafted[at + i ..][0..1], ds[i..][0..1], false);
                        try self.ops().draws(d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
                        // read on the stream before the next lone verify overwrites the lanes' buffer
                        if (asks) try rows_hook.?.launch(rows_hook.?.ctx, raw, out[wi].sampled[0..wins[wi].rows()], wins[wi].stream.logprobs.?, wi);
                    }
                    at += n;
                    continue;
                }
                if (self.ranks) |r| {
                    try r.verifyMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
                } else if (comptime @hasDecl(@TypeOf(self.ops()), "verifyManyBest")) {
                    if (greedy_best != null) try self.ops().verifyManyBest(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, greedy_best) else try self.ops().verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
                } else try self.ops().verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
                // rank 0's scores hold every window's rows as its own logits copy them (cuda_batch_head.zig)
                const shared_draws = n > 1 and cap > 1 and (self.ranks == null or tpSharedDraws());
                // C2: copy an asking window's rows RAW before `penalize` lowers them, so drafted matches plain.
                const shared_hook = n > 1 and cap > 1 and self.ranks == null;
                var raw: [round_streams]u64 = undefined;
                if (rows_hook != null) {
                    var r0: usize = 0;
                    for (drafted[at..][0..n], 0..) |wi, i| {
                        const src = if (shared_hook) self.logits.ptr + r0 * prompt.vocabulary * 2 else ds[i].logits.ptr;
                        raw[i] = if (out[wi].rows.len > 0 and wins[wi].stream.penalties.active()) try rows_hook.?.keep_raw(rows_hook.?.ctx, src, wins[wi].rows(), wi) else src;
                        if (shared_hook) r0 += wins[wi].rows();
                    }
                }
                // penalized windows' rows lowered before any draw reads them (none: nothing runs)
                if (any_pen) try self.penalize(wins, drafted[at..][0..n], ds[0..n], shared_draws);
                if (shared_draws) {
                    var sms: [round_streams]?mtp.Sampling = undefined;
                    var masks: [round_streams][]const u32 = undefined;
                    var outputs: [round_streams][]u32 = undefined;
                    for (drafted[at..][0..n], 0..) |wi, i| {
                        sms[i] = wins[wi].stream.sampling;
                        masks[i] = wins[wi].masks;
                        outputs[i] = out[wi].sampled[0..wins[wi].rows()];
                    }
                    if (comptime @hasDecl(@TypeOf(self.ops()), "drawsManyReady")) {
                        if (greedy_best != null) try self.ops().drawsManyReady(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n], true) else try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
                    } else try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
                } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try self.ops().draws(d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
                // the group's rows are read before the next pass overwrites them; the words land in the reader's slot
                if (rows_hook) |hook| {
                    const shared_rows = n > 1 and cap > 1 and self.ranks == null;
                    var row0: usize = 0;
                    for (drafted[at..][0..n], 0..) |wi, i| {
                        const w_rows = wins[wi].rows();
                        if (out[wi].rows.len > 0)
                            try hook.launch(hook.ctx, raw[i], out[wi].sampled[0..w_rows], wins[wi].stream.logprobs.?, wi);
                        if (shared_rows) row0 += w_rows;
                    }
                }
                at += n;
            }
        }

        test {
            _ = @import("cuda_lanes_verify_test.zig").NS(S);
        }
    };
}
