//! Single-sequence prompt passes borrow the current exact PLE lookahead owner.
const flashnext_geom = @import("cuda_shape.zig");
pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const ple = @import("cuda_ple.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const weights = @import("cuda_prompt_wt.zig").NS(S);
        const wide = weights.wide;
        const dims = weights.dims;
        pub fn reportLane(e: anytype, seq: anytype, ids: []const u32) void {
            if (e.ngram.profile_io == null) return;
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids), &digest, .{});
            const hex = std.fmt.bytesToHex(digest, .lower);
            std.debug.print("flashnext_ple_lane seq={d} prompt_sha256={s}\n", .{ seq.gen, &hex });
        }
        /// The batched pass over `ids` from `seq.fed` in chunks.
        pub fn forward(e: anytype, comptime Tri: type, tri: Tri, seq: anytype, ids: []const u32, hooks: batch.Hooks) !void {
            if (ids.len == 0 or seq.fed + ids.len > seq.cap) return error.UnexpectedTensor;
            if ((hooks.keep != null or hooks.logits == .all) and ids.len > e.chunk) return error.UnexpectedTensor;
            const initial_ple = seq.prepared_ple;
            const lane_owns_prepared = e.ngram.ownsPreparedOwner();
            var lane_cursor: ?ple.PreparedRows = null;
            if (lane_owns_prepared) {
                if (initial_ple) |rows| lane_cursor = rows.*;
            }
            seq.prepared_ple = null;
            const s = try e.reserve(@min(ids.len, e.chunk));
            const scores = try e.reserveScores(seq.cap, s.cap);
            var p: batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = e.stream.*,
                .tri = tri,
                .k = &e.batch_k,
                .s = s,
                .m = if (seq.untaught) e.shipped() else e.model(),
                .seq = seq.view(scores),
                .hooks = hooks,
                .ahead = &e.ahead,
                .prof = if (e.prof) |*p| p else null,
            };
            p.seq.prepared_ple = initial_ple;
            if (e.prof == null and try @import("cuda_prompt_windows.zig").NS(S).forwardGraph(e, Tri, &p, seq, ids, hooks)) return;
            if (hooks.tail) |t| try t.first(e.stream.*);
            var at: usize = 0;
            var next_ple: ?ple.PreparedRows = null;
            defer if (next_ple) |*rows| rows.deinit();
            while (at < ids.len) {
                const n = @min(s.cap, ids.len - at);
                const last = at + n == ids.len;
                // A lane owns this sequence's prepared rows; advance a borrowed cursor across this slice.
                var history_before: [ple.max_n]i64 = undefined;
                const history_len = e.ngram.hash.n - 1;
                @memcpy(history_before[0..history_len], p.seq.history[0..history_len]);
                const cached_prefix = if (lane_cursor) |*rows|
                    rows.matchingPrefix(e.ngram.hash, history_before[0..history_len], ids[at..][0..n])
                else
                    0;
                // Outside a serving-lane owner, this remains Engine.forward's existing asynchronous window.
                var ahead = if (e.ngram.prepared_rows and e.loop == null) @as(@import("cuda_ple_ahead.zig").NS(S).Ahead, .{}) else e.ngram.warmAsync(ids, at + n, @min(ids.len, at + n + s.cap));
                defer ahead.join();
                p.seq.prepared_ple = if (at == 0) initial_ple else if (lane_cursor) |*rows| rows else if (next_ple) |*rows| rows else null;
                p.hooks.logits = if (last) hooks.logits else .none;
                p.hooks.streams = if (hooks.streams != 0 and hooks.stream_rows.bases.len == 0) hooks.streams + at * wide * 2 else hooks.streams;
                p.hooks.stream_rows.from = hooks.stream_rows.from + @as(u32, @intCast(at));
                p.hooks.next = if (last) hooks.next else ids[at + n ..][0..@min(s.cap, ids.len - at - n)];
                p.hooks.taps.dst = if (hooks.taps.dst != 0) hooks.taps.dst + at * @as(usize, hooks.taps.count) * dims * 2 else 0;
                try p.chunk(ids[at..][0..n], seq.fed + at, if (last and hooks.logits != .none and hooks.host_logits) seq.logits else null);
                try e.reportPleReceipt(seq, "forward", seq.fed + at + n, last and hooks.logits != .none and hooks.host_logits);
                if (lane_cursor) |*rows| try rows.consume(cached_prefix);
                p.seq.prepared_ple = null;
                if (next_ple) |*rows| rows.deinit();
                next_ple = ahead.takeRows();
                at += n;
            }
            if (hooks.tail) |t| try t.last(e.stream.*, s.ple_nrow);
            if (hooks.logits == .none) try e.complete();
            seq.fed += ids.len;
        }
    };
}
