//! A round's drafted windows grouped into shared verify passes (cuda_lanes.zig's verifyFn).
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const be = lanes.backend;
const draw = @import("cuda_mtp_draw.zig");

/// Windows a shared pass takes at most (a round's streams).
const round_streams = 64;

/// The drafted windows verified in shared passes of up to `cap` rows (both ranks' at TP=2), then drawn.
pub fn windows(self: anytype, wins: []const be.Window, out: []be.Verified, drafted: []const usize, row_ids: []const [mtp.max_rows]u32, cap: usize) !void {
    var seqs: [round_streams]*prompt.Seq = undefined;
    var ds: [round_streams]*mtp.Draft = undefined;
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
            idss[n] = row_ids[drafted[at + n]][0..w.rows()];
            rows += w.rows();
        }
        const batch_draw = @import("cuda_draw_batch.zig");
        const SelfT = @TypeOf(self.*);
        const has_head = @hasField(SelfT, "head");
        const has_engine = @hasField(SelfT, "engine");
        const draw_batch_on = if (has_head) self.head.?.draw_batch.on else true;
        const use_group_draw = n > 1 and cap > 1 and self.ranks == null and draw_batch_on and !@import("cuda_batch_state.zig").verifyHostLogits();
        var group_k: usize = 0;
        if (use_group_draw) {
            for (drafted[at..][0..n]) |wi| {
                const w = wins[wi];
                if (w.masks.len != 0) continue;
                const sm = w.stream.sampling;
                if (mtp.isSampled(sm) and group_k == 0 and draw.usable(sm.?)) group_k = sm.?.top_k;
            }
        }
        for (drafted[at..][0..n], ds[0..n]) |wi, d| {
            d.head_k = headK(wins[wi]);
            d.skip_logits = use_group_draw and batch_draw.matching(wins[wi].stream.sampling, wins[wi].masks, group_k);
        }
        var pre_best: u64 = 0;
        if (has_head and has_engine and use_group_draw and group_k == 0 and rows < @import("cuda").qmmf.prompt_rows and rows <= @import("cuda_head2.zig").max_rows) {
            if (self.engine.head2) |eh2| if (eh2.check == null) {
                if (self.engine.head_q.native) |hw| {
                    if (hw.mode == .bf16 and hw.scale == 1.0 and @import("cuda").qmmf.slices(hw) == 1) {
                        var all_h2 = true;
                        for (ds[0..n]) |d| {
                            if (d.head_k != 1 or !d.skip_logits) {
                                all_h2 = false;
                                break;
                            }
                        }
                        if (all_h2) pre_best = self.head.?.draw_batch.device.ptr;
                    }
                }
            };
        }
        if (n == 1 or cap <= 1) {
            // TF_FLASHNEXT_GRAPH_TAIL: draws' own condition for its row best, known before the pass
            for (drafted[at..][0..n], ds[0..n]) |wi, d| d.best_ahead = @import("cuda_mtp_draw.zig").bestFirst(wins[wi].stream.sampling, wins[wi].masks);
            for (seqs[0..n], ds[0..n], idss[0..n]) |q, d, ids| try self.ops().verify(q, d, ids);
        } else if (self.ranks) |r| {
            try r.verifyMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
        } else if (comptime @hasDecl(@TypeOf(self.ops()), "verifyManyBest")) {
            try self.ops().verifyManyBest(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, pre_best);
        } else try self.ops().verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
        if (n > 1 and cap > 1 and self.ranks == null) {
            var sms: [round_streams]?mtp.Sampling = undefined;
            var masks: [round_streams][]const u32 = undefined;
            var outputs: [round_streams][]u32 = undefined;
            for (drafted[at..][0..n], 0..) |wi, i| {
                sms[i] = wins[wi].stream.sampling;
                masks[i] = wins[wi].masks;
                outputs[i] = out[wi].sampled[0..wins[wi].rows()];
            }
            if (comptime @hasDecl(@TypeOf(self.ops()), "drawsManyEx")) {
                try self.ops().drawsManyEx(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n], pre_best != 0);
            } else try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
        } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try self.ops().draws(d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
        at += n;
    }
}

/// The two-stage head's k for a window's draws (cuda_head2.zig): 1 greedy, top_k when TF_FLASHNEXT_HEAD2_TOPK=1, else 0.
fn headK(w: be.Window) u8 {
    if (w.masks.len != 0) return 0;
    const sm = w.stream.sampling;
    if (!mtp.isSampled(sm)) return 1;
    if (draw.usable(sm.?) and @import("cuda_head2.zig").topkOn()) return @intCast(sm.?.top_k);
    return 0;
}

test {
    _ = @import("cuda_lanes_verify_test.zig");
}
