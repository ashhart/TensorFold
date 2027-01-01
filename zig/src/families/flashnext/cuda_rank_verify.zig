const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Control carries a shared verify pass: windows, then their ids.
        const std = @import("std");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const wire = @import("cuda_rank_wire.zig");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const Session = @import("cuda_rank_engine.zig").NS(S).Session;

        /// Windows a shared pass takes at most (a round's streams).
        pub const max_windows = 32;
        /// The bytes a frame can hold: every window's header, then a shared pass's rows of ids.
        pub const max_bytes = 12 * max_windows + 4 * mtp.round_rows;

        /// A decoded frame: window w is sequence ids[w], rows[w] token ids from `tokens` in window order.
        pub const Frame = struct {
            count: usize,
            ids: [max_windows]u64 = undefined,
            rows: [max_windows]u32 = undefined,
            tokens: []const u8,

            /// Window w's token ids, each read from the frame's little-endian words.
            pub fn window(f: *const Frame, w: usize, out: *[mtp.max_rows]u32) []const u32 {
                var at: usize = 0;
                for (f.rows[0..w]) |r| at += r;
                for (out[0..f.rows[w]], 0..) |*v, i| v.* = std.mem.readInt(u32, f.tokens[(at + i) * 4 ..][0..4], .little);
                return out[0..f.rows[w]];
            }
        };

        /// `count` windows from `payload`: exact length, at most `limit` rows.
        pub fn decode(payload: []const u8, count: usize, limit: usize) !Frame {
            if (count == 0 or count > max_windows or payload.len < 12 * count or payload.len > max_bytes) return error.BadRankFrame;
            var f: Frame = .{ .count = count, .tokens = payload[12 * count ..] };
            var rows: usize = 0;
            for (0..count) |w| {
                f.ids[w] = std.mem.readInt(u64, payload[w * 12 ..][0..8], .little);
                f.rows[w] = std.mem.readInt(u32, payload[w * 12 + 8 ..][0..4], .little);
                if (f.ids[w] == 0 or f.rows[w] == 0 or f.rows[w] > mtp.max_rows) return error.BadRankFrame;
                for (f.ids[0..w]) |prior| if (prior == f.ids[w]) return error.DuplicateRankSequence;
                rows += f.rows[w];
            }
            if (rows > limit or f.tokens.len != 4 * rows) return error.BadRankFrame;
            for (0..rows) |i| if (std.mem.readInt(u32, f.tokens[i * 4 ..][0..4], .little) >= wt.vocab) return error.InvalidToken;
            return f;
        }

        /// The frame for `ids[w]`'s window `idss[w]` into `out`; refuses what `decode` refuses at the same `limit`.
        pub fn encode(ids: []const u64, idss: []const []const u32, limit: usize, out: []u8) ![]const u8 {
            if (ids.len != idss.len) return error.BadRankFrame;
            var rows: usize = 0;
            for (idss) |w| rows += w.len;
            const n = 12 * ids.len + 4 * rows;
            if (n > out.len) return error.BadRankFrame;
            var at = 12 * ids.len;
            for (ids, idss, 0..) |id, w, i| {
                std.mem.writeInt(u64, out[i * 12 ..][0..8], id, .little);
                std.mem.writeInt(u32, out[i * 12 + 8 ..][0..4], @intCast(w.len), .little);
                for (w) |token| {
                    std.mem.writeInt(u32, out[at..][0..4], token, .little);
                    at += 4;
                }
            }
            _ = try decode(out[0..n], ids.len, limit);
            return out[0..n];
        }

        /// Every key in `map`, missing ones by `make(ctx, i)`, before any getPtr; a failed make's key stays absent.
        pub fn ensure(map: anytype, gpa: std.mem.Allocator, keys: []const u64, ctx: anytype, comptime make: anytype) !void {
            for (keys, 0..) |key, i| {
                const item = try map.getOrPut(gpa, key);
                if (item.found_existing) continue;
                errdefer _ = map.remove(key);
                item.value_ptr.* = try make(ctx, i);
            }
        }

        /// Rank 1's window state for a sequence: one draft row, the head's absorb rows (Session.window's form).
        pub fn makeWindow(s: *Session, q: *const prompt.Seq) !mtp.Draft {
            return mtp.Draft.init(s.gpa, s.engine.driver, s.engine.stream.*, q.cap, 1, s.engine.chunk, s.engine.heads);
        }

        fn limitOf(s: *const Session) usize {
            return @min(mtp.round_rows, s.engine.chunk);
        }

        /// Bytes a batched keep frame holds at most: count zero-row headers plus count keep counts.
        pub const max_keep_bytes = 16 * max_windows;

        /// A decoded batched keep frame: window w is sequence ids[w] keeping keeps[w] rows.
        pub const KeepFrame = struct {
            count: usize,
            ids: [max_windows]u64 = undefined,
            keeps: [max_windows]u32 = undefined,
        };

        /// True iff `payload` carries a batched keep frame (all `count` headers use rows == 0).
        pub fn isKeepPayload(payload: []const u8, count: usize) bool {
            if (count == 0 or count > max_windows or payload.len != 16 * count) return false;
            for (0..count) |w| {
                if (std.mem.readInt(u32, payload[w * 12 + 8 ..][0..4], .little) != 0) return false;
            }
            return true;
        }

        /// `count` keep entries from `payload`: exact length, zero row-tags, unique ids and bounded keeps.
        pub fn decodeKeep(payload: []const u8, count: usize) !KeepFrame {
            if (count == 0 or count > max_windows or payload.len != 16 * count) return error.BadRankFrame;
            var f: KeepFrame = .{ .count = count };
            const base = 12 * count;
            for (0..count) |w| {
                f.ids[w] = std.mem.readInt(u64, payload[w * 12 ..][0..8], .little);
                const tag = std.mem.readInt(u32, payload[w * 12 + 8 ..][0..4], .little);
                f.keeps[w] = std.mem.readInt(u32, payload[base + w * 4 ..][0..4], .little);
                if (f.ids[w] == 0 or tag != 0 or f.keeps[w] == 0 or f.keeps[w] > mtp.max_rows) return error.BadRankFrame;
                for (f.ids[0..w]) |prior| if (prior == f.ids[w]) return error.DuplicateRankSequence;
            }
            return f;
        }

        /// Encodes `ids[w]` keeping `keeps[w]` rows into `out`; refuses what `decodeKeep` refuses.
        pub fn encodeKeep(ids: []const u64, keeps: []const usize, out: []u8) ![]const u8 {
            if (ids.len != keeps.len) return error.BadRankFrame;
            const n = 16 * ids.len;
            if (n > out.len) return error.BadRankFrame;
            const base = 12 * ids.len;
            for (ids, keeps, 0..) |id, keep, i| {
                if (keep > mtp.max_rows) return error.BadRankFrame;
                std.mem.writeInt(u64, out[i * 12 ..][0..8], id, .little);
                std.mem.writeInt(u32, out[i * 12 + 8 ..][0..4], 0, .little);
                std.mem.writeInt(u32, out[base + i * 4 ..][0..4], @intCast(keep), .little);
            }
            _ = try decodeKeep(out[0..n], ids.len);
            return out[0..n];
        }

        /// Rank 0: the frame to rank 1, the same pass here, then rank 1's ack.
        pub fn send(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, idss: []const []const u32, out: u64) !void {
            if (!s.drafting or seqs.len == 0 or seqs.len > max_windows or seqs.len != ds.len or seqs.len != idss.len) return error.UnsupportedRankOperation;
            var ids: [max_windows]u64 = undefined;
            for (seqs, ds, idss, 0..) |q, d, w, i| {
                if (!mtp.rowsOk(w.len)) return error.WindowTooWide;
                if (q.rank_id == 0 or q.fed + w.len > q.cap) return error.UnsupportedRankOperation;
                if (!d.layout.heads.eql(q.heads)) return error.DraftHeads;
                ids[i] = q.rank_id;
            }
            var raw: [max_bytes]u8 = undefined;
            const bytes = try encode(ids[0..seqs.len], idss, limitOf(s), &raw);
            const h = try s.command(.{ .kind = .verify_many, .arg = seqs.len, .bytes = @intCast(bytes.len) }, bytes);
            errdefer s.poison();
            const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
            try ops.verifyMany(seqs, ds, idss, out);
            try s.ack(h);
        }

        /// Rank 1: every check before any state moves, every window draft made before any is borrowed, then the pass.
        pub fn receive(s: *Session, comptime Tri: type, tri: Tri, h: wire.Header, payload: []const u8, logits: u64) !void {
            if (!s.drafting) return error.UnsupportedRankOperation;
            if (isKeepPayload(payload, @intCast(h.arg))) return keepManyReceive(s, Tri, tri, h, payload);
            const f = try decode(payload, @intCast(h.arg), limitOf(s));
            var seqs: [max_windows]*prompt.Seq = undefined;
            for (f.ids[0..f.count], f.rows[0..f.count], 0..) |id, rows, w| {
                if (!mtp.rowsOk(rows)) return error.WindowTooWide;
                seqs[w] = s.seqs.get(id) orelse return error.UnknownRankSequence;
                if (seqs[w].fed + rows > seqs[w].cap) return error.PromptTooLong;
            }
            const Make = struct {
                s: *Session,
                seqs: []const *prompt.Seq,
                fn make(ctx: @This(), i: usize) !mtp.Draft {
                    return makeWindow(ctx.s, ctx.seqs[i]);
                }
            };
            try ensure(&s.windows, s.gpa, f.ids[0..f.count], Make{ .s = s, .seqs = seqs[0..f.count] }, Make.make);
            var ds: [max_windows]*mtp.Draft = undefined;
            var tokens: [max_windows][mtp.max_rows]u32 = undefined;
            var idss: [max_windows][]const u32 = undefined;
            for (0..f.count) |w| {
                ds[w] = s.windows.getPtr(f.ids[w]).?;
                idss[w] = f.window(w, &tokens[w]);
            }
            const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
            try ops.verifyMany(seqs[0..f.count], ds[0..f.count], idss[0..f.count], logits);
        }

        /// Rank 0: batch-keep active windows in one wire frame and at most one stream sync; settled no-ops skip.
        pub fn keepMany(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, counts: []const usize) !void {
            if (!s.drafting or seqs.len > max_windows or seqs.len != ds.len or seqs.len != counts.len) return error.UnsupportedRankOperation;
            if (seqs.len == 0) return;
            var seen: [max_windows]u64 = undefined;
            var act_ids: [max_windows]u64 = undefined;
            var act_seqs: [max_windows]*prompt.Seq = undefined;
            var act_ds: [max_windows]*mtp.Draft = undefined;
            var act_counts: [max_windows]usize = undefined;
            var active: usize = 0;
            for (seqs, ds, counts, 0..) |q, d, count, i| {
                if (q.rank_id == 0) return error.BadRankFrame;
                for (seen[0..i]) |prior| if (prior == q.rank_id) return error.DuplicateRankSequence;
                seen[i] = q.rank_id;
                if (count == 0 or count > d.rows) return error.CannotRewind;
                if (count < d.rows and !d.open) return error.CannotRewind;
                if (!d.layout.heads.eql(q.heads)) return error.DraftHeads;
                if (!d.open and count == d.rows) continue;
                act_ids[active] = q.rank_id;
                act_seqs[active] = q;
                act_ds[active] = d;
                act_counts[active] = count;
                active += 1;
            }
            if (active == 0) return;
            var raw: [max_keep_bytes]u8 = undefined;
            const bytes = try encodeKeep(act_ids[0..active], act_counts[0..active], &raw);
            const h = try s.command(.{ .kind = .verify_many, .arg = active, .bytes = @intCast(bytes.len) }, bytes);
            errdefer s.poison();
            const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
            var any_replay = false;
            for (act_seqs[0..active], act_ds[0..active], act_counts[0..active]) |q, d, count| {
                if (count < d.rows) any_replay = true;
                try ops.rollback(q, d, count);
            }
            if (any_replay) try s.collective.finish(s.engine.stream.*);
            try s.ack(h);
        }

        /// Follower: validate every keep entry before mutating state, then roll back with at most one sync.
        pub fn keepManyReceive(s: *Session, comptime Tri: type, tri: Tri, h: wire.Header, payload: []const u8) !void {
            if (!s.drafting) return error.UnsupportedRankOperation;
            const f = try decodeKeep(payload, @intCast(h.arg));
            var seqs: [max_windows]*prompt.Seq = undefined;
            var ds: [max_windows]*mtp.Draft = undefined;
            for (f.ids[0..f.count], f.keeps[0..f.count], 0..) |id, keep, w| {
                seqs[w] = s.seqs.get(id) orelse return error.UnknownRankSequence;
                ds[w] = s.windows.getPtr(id) orelse return error.CannotRewind;
                if (keep > ds[w].rows or (keep < ds[w].rows and !ds[w].open)) return error.CannotRewind;
            }
            const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
            var any_replay = false;
            for (0..f.count) |w| {
                const count: usize = f.keeps[w];
                if (count < ds[w].rows) any_replay = true;
                try ops.rollback(seqs[w], ds[w], count);
            }
            if (any_replay) try s.collective.finish(s.engine.stream.*);
        }

        /// Rank 0: keep one window; settled no-ops skip wire/sync/graph clear, full accept skips sync.
        pub fn keepOne(s: *Session, comptime Tri: type, tri: Tri, q: *prompt.Seq, d: *mtp.Draft, count: usize) !void {
            if (!s.drafting or count == 0 or count > d.rows) return error.CannotRewind;
            if (count < d.rows and !d.open) return error.CannotRewind;
            if (!d.layout.heads.eql(q.heads)) return error.DraftHeads;
            if (q.rank_id == 0) return error.BadRankFrame;
            if (!d.open and count == d.rows) return;
            const h = try s.command(.{ .kind = .keep, .object = q.rank_id, .arg = count }, &.{});
            errdefer s.poison();
            const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
            const replay = count < d.rows;
            try ops.rollback(q, d, count);
            if (replay) try s.collective.finish(s.engine.stream.*);
            try s.ack(h);
        }

        /// Follower: validate one keep entry before mutating state, syncing only when a rollback replay ran.
        pub fn keepOneReceive(s: *Session, comptime Tri: type, tri: Tri, h: wire.Header) !void {
            if (!s.drafting) return error.UnsupportedRankOperation;
            const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
            const d = s.windows.getPtr(h.object) orelse return error.CannotRewind;
            const count: usize = @intCast(h.arg);
            if (count == 0 or count > d.rows or (count < d.rows and !d.open)) return error.CannotRewind;
            if (!d.open and count == d.rows) return;
            const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
            const replay = count < d.rows;
            try ops.rollback(q, d, count);
            if (replay) try s.collective.finish(s.engine.stream.*);
        }

        test {
            _ = @import("cuda_rank_verify_test.zig").NS(S);
            _ = @import("cuda_rank_keep_test.zig").NS(S);
        }
    };
}
