//! Exact PLE history-to-row hashing shared by read-ahead and the next chunk's gather.

pub fn Module(comptime Hash: type, comptime max_n: usize, comptime lastIds: anytype) type {
    const std = @import("std");
    return struct {
        pub const PreparedRows = struct {
            gpa: std.mem.Allocator,
            hash: Hash,
            /// Owned so the cache remains valid across scheduler yields and stream resume.
            tokens: []u32,
            /// The first not-yet-consumed row in this owned window.
            /// Consumed prefixes are dropped by slicing the owned view; no row payload moves.
            offset: usize = 0,
            history_before: [max_n]i64 = undefined,
            history_after: [max_n]i64 = undefined,
            ids: []i64,
            /// Spare capacity lets a lane append newly hashed suffixes without copying its cached prefix.
            token_storage: ?[]u32 = null,
            id_storage: ?[]i64 = null,

            pub fn remainingTokens(p: *const PreparedRows) []const u32 {
                return p.tokens[@min(p.offset, p.tokens.len)..];
            }

            pub fn remainingIdCount(p: *const PreparedRows) usize {
                return (p.tokens.len - @min(p.offset, p.tokens.len)) * p.hash.heads;
            }

            /// Backing storage reserved by this window, including unused geometric-growth capacity.
            pub fn storageBytes(p: *const PreparedRows) usize {
                const token_capacity = if (p.token_storage) |storage| storage.len else p.tokens.len;
                const id_capacity = if (p.id_storage) |storage| storage.len else p.ids.len;
                return token_capacity * @sizeOf(u32) + id_capacity * @sizeOf(i64);
            }

            /// Number of leading tokens that match this exact hash history and owned window.
            pub fn matchingPrefix(p: *const PreparedRows, h: Hash, history: []const i64, tokens: []const u32) usize {
                const prepared_count = std.math.mul(usize, p.tokens.len, h.heads) catch return 0;
                if (history.len != h.n - 1 or p.offset > p.tokens.len or p.ids.len != prepared_count or !eqlHash(p.hash, h)) return 0;
                if (!std.mem.eql(i64, p.history_before[0..history.len], history)) return 0;
                const available = p.remainingTokens();
                const count = @min(tokens.len, available.len);
                var matched: usize = 0;
                while (matched < count and available[matched] == tokens[matched]) : (matched += 1) {}
                return matched;
            }

            /// Commit a successfully gathered prefix while retaining its prepared suffix.
            pub fn consume(p: *PreparedRows, count: usize) !void {
                if (p.offset > p.tokens.len or count > p.tokens.len - p.offset) return error.UnexpectedTensor;
                p.ensureStorage();
                const history_len = p.hash.n - 1;
                const token_start = p.offset;
                const id_start = std.math.mul(usize, token_start, p.hash.heads) catch return error.UnexpectedTensor;
                if (history_len > 0) {
                    for (p.tokens[token_start..][0..count]) |token| {
                        for (0..history_len - 1) |i| p.history_before[i] = p.history_before[i + 1];
                        p.history_before[history_len - 1] = token;
                    }
                }
                const consumed_ids = std.math.mul(usize, count, p.hash.heads) catch return error.UnexpectedTensor;
                p.tokens = p.tokens[token_start + count ..];
                p.ids = p.ids[id_start + consumed_ids ..];
                p.offset = 0;
            }

            /// Drop a divergent cached suffix after its matching prefix has been retained.
            pub fn truncateRemaining(p: *PreparedRows, count: usize) !void {
                if (p.offset > p.tokens.len or count > p.tokens.len - p.offset) return error.UnexpectedTensor;
                p.ensureStorage();
                const token_start = p.offset;
                const id_start = std.math.mul(usize, token_start, p.hash.heads) catch return error.UnexpectedTensor;
                const id_end = std.math.mul(usize, count, p.hash.heads) catch return error.UnexpectedTensor;
                p.tokens = p.tokens[token_start..][0..count];
                p.ids = p.ids[id_start..][0..id_end];
                p.offset = 0;
                var after = p.history_before;
                advanceHistory(after[0 .. p.hash.n - 1], p.remainingTokens()[0..count]);
                @memcpy(p.history_after[0 .. p.hash.n - 1], after[0 .. p.hash.n - 1]);
            }

            pub const CopyBytes = struct { tokens: usize = 0, ids: usize = 0 };

            /// Append newly hashed rows. Reclaim the consumed front only when there is insufficient
            /// tail room, so storage is bounded by the largest live window rather than prompt length.
            pub fn appendSuffix(p: *PreparedRows, suffix: *PreparedRows, keep: usize, copied: *CopyBytes) !void {
                if (p.offset > p.tokens.len or keep > p.tokens.len - p.offset or suffix.offset != 0 or
                    !eqlHash(p.hash, suffix.hash)) return error.UnexpectedTensor;
                var expected_history = p.history_before;
                advanceHistory(expected_history[0 .. p.hash.n - 1], p.remainingTokens()[0..keep]);
                if (!std.mem.eql(i64, expected_history[0 .. p.hash.n - 1], suffix.history_before[0 .. p.hash.n - 1]))
                    return error.UnexpectedTensor;
                const total = try std.math.add(usize, keep, suffix.tokens.len);
                const ids_total = try std.math.mul(usize, total, p.hash.heads);
                // On allocation failure the retained prefix is still valid and independently owned.
                try p.truncateRemaining(keep);
                try p.reserveTail(u32, &p.tokens, &p.token_storage, total, &copied.tokens);
                try p.reserveTail(i64, &p.ids, &p.id_storage, ids_total, &copied.ids);
                const token_storage = p.token_storage.?;
                const id_storage = p.id_storage.?;
                const token_offset = (@intFromPtr(p.tokens.ptr) - @intFromPtr(token_storage.ptr)) / @sizeOf(u32);
                const id_offset = (@intFromPtr(p.ids.ptr) - @intFromPtr(id_storage.ptr)) / @sizeOf(i64);
                @memcpy(token_storage[token_offset + keep ..][0..suffix.tokens.len], suffix.tokens);
                @memcpy(id_storage[id_offset + p.ids.len ..][0..suffix.ids.len], suffix.ids);
                copied.tokens += suffix.tokens.len * @sizeOf(u32);
                copied.ids += suffix.ids.len * @sizeOf(i64);
                p.tokens = token_storage[token_offset..][0..total];
                p.ids = id_storage[id_offset..][0..ids_total];
                @memcpy(p.history_after[0 .. p.hash.n - 1], suffix.history_after[0 .. p.hash.n - 1]);
            }

            fn reserveTail(p: *PreparedRows, comptime T: type, view: *[]T, backing: *?[]T, needed: usize, copied: *usize) !void {
                const storage = backing.*.?;
                const offset = (@intFromPtr(view.ptr) - @intFromPtr(storage.ptr)) / @sizeOf(T);
                if (needed <= storage.len - offset) return;
                const n = view.len;
                if (needed <= storage.len) {
                    std.mem.copyForwards(T, storage[0..n], view.*);
                    view.* = storage[0..n];
                } else {
                    // Explicitly copy only live rows; realloc may copy an entire consumed prefix.
                    const replacement = try p.gpa.alloc(T, try growth(storage.len, needed));
                    @memcpy(replacement[0..n], view.*);
                    p.gpa.free(storage);
                    backing.* = replacement;
                    view.* = replacement[0..n];
                }
                copied.* += n * @sizeOf(T);
            }

            /// Preserve the exact allocation slices before any operation shortens a view.
            fn ensureStorage(p: *PreparedRows) void {
                if (p.token_storage == null) p.token_storage = p.tokens;
                if (p.id_storage == null) p.id_storage = p.ids;
            }

            pub fn growth(current: usize, needed: usize) !usize {
                if (needed <= current) return current;
                const doubled = if (current > std.math.maxInt(usize) / 2) needed else current * 2;
                return @max(needed, @max(doubled, 16));
            }

            /// Exact token prefixes are reusable when their starting hash history is unchanged.
            pub fn matches(p: *const PreparedRows, h: Hash, history: []const i64, tokens: []const u32) bool {
                if (p.offset > p.tokens.len or tokens.len > p.tokens.len - p.offset) return false;
                return p.matchingPrefix(h, history, tokens) == tokens.len;
            }

            pub fn deinit(p: *PreparedRows) void {
                p.gpa.free(p.token_storage orelse p.tokens);
                p.gpa.free(p.id_storage orelse p.ids);
                p.* = undefined;
            }
        };

        pub const Rows = struct {
            gpa: std.mem.Allocator,
            ids: []const i64,
            history_after: [max_n]i64 = undefined,
            owned_ids: ?[]i64 = null,
            reused_ids: usize = 0,
            hashed_ids: usize = 0,
            copied_ids: usize = 0,

            /// Report actual row IDs consumed, including shorter windows and reference gathers.
            pub fn report(rows: *const Rows, prepared: ?*const PreparedRows, history: []const i64, consumed: bool, complete: bool) void {
                const reason: []const u8 = if (rows.hashed_ids == 0) "hit" else if (rows.reused_ids > 0) "prefix" else if (prepared) |p|
                    if (std.mem.eql(i64, p.history_before[0..history.len], history)) "tokens_or_policy" else "history"
                else
                    "unprepared";
                const discarded_ids = if (complete) 0 else rows.hashed_ids;
                std.debug.print("ple_hash_rows_reused={d} ple_hash_rows_fallback={d} ple_match={s} ple_hash_ids_copied={d} ple_hash_id_copy_bytes={d} ple_fallback_id_bytes={d} ple_owned_id_buffer_bytes={d}\n", .{
                    rows.reused_ids,
                    rows.hashed_ids,
                    reason,
                    rows.copied_ids,
                    rows.copied_ids * @sizeOf(i64),
                    rows.hashed_ids * @sizeOf(i64),
                    if (rows.owned_ids != null) rows.ids.len * @sizeOf(i64) else 0,
                });
                std.debug.print("ple_ids_planned={d} ple_ids_attempted={d} ple_ids_completed={d} ple_ids_consumed={d} ple_ids_discarded={d}\n", .{
                    rows.ids.len,
                    rows.hashed_ids,
                    rows.hashed_ids,
                    if (consumed) rows.ids.len else 0,
                    discarded_ids,
                });
            }

            pub fn deinit(rows: *Rows) void {
                if (rows.owned_ids) |ids| rows.gpa.free(ids);
                rows.* = undefined;
            }
        };

        pub fn reportTiming(hash_ns: i96, gather_ns: i96, decoded: usize, sums: usize) void {
            std.debug.print("ple_hash_or_match_ns={d} ple_gather_ns={d} ple_decoded_bytes={d} ple_sum_bytes={d}\n", .{
                hash_ns, gather_ns, decoded * @sizeOf(u16), sums * @sizeOf(f32),
            });
        }

        pub fn eqlHash(a: Hash, b: Hash) bool {
            if (a.n != b.n or a.per != b.per or a.heads != b.heads or a.eos != b.eos or a.dh != b.dh or a.shards != b.shards) return false;
            return std.mem.eql(i64, a.sizes[0..a.heads], b.sizes[0..b.heads]) and
                std.mem.eql(i64, a.offsets[0..a.heads], b.offsets[0..b.heads]) and
                std.mem.eql(i64, a.mult[0..a.n], b.mult[0..b.n]) and
                std.mem.eql(i64, a.starts[0 .. a.shards + 1], b.starts[0 .. b.shards + 1]);
        }

        /// Hash one window and visit each token's ordered row IDs before hashing the next token.
        pub fn hashRowsVisit(h: Hash, history: []const i64, tokens: []const u32, ids: []i64, history_after: []i64, visitor: anytype) !void {
            var attempted_ids: usize = 0;
            var completed_ids: usize = 0;
            return hashRowsVisitCounted(h, history, tokens, ids, history_after, &attempted_ids, &completed_ids, visitor);
        }

        /// Count attempted row IDs before each hash call so failed worker preparation is not reported as complete.
        pub fn hashRowsVisitCounted(h: Hash, history: []const i64, tokens: []const u32, ids: []i64, history_after: []i64, attempted_ids: *usize, completed_ids: *usize, visitor: anytype) !void {
            const count = std.math.mul(usize, tokens.len, h.heads) catch return error.UnexpectedTensor;
            if (history.len != h.n - 1 or ids.len != count or history_after.len != history.len) return error.UnexpectedTensor;
            var hist: [max_n]i64 = undefined;
            @memcpy(hist[0..history.len], history);
            for (tokens, 0..) |token, t| {
                const row_ids = ids[t * h.heads ..][0..h.heads];
                attempted_ids.* += h.heads;
                try lastIds(h, hist[0..history.len], @intCast(token), row_ids);
                completed_ids.* += h.heads;
                try visitor.visit(t, row_ids);
                for (0..history.len - 1) |i| hist[i] = hist[i + 1];
                hist[history.len - 1] = token;
            }
            @memcpy(history_after, hist[0..history.len]);
        }

        /// Hash a token slice once and return the row IDs and final history that its gather will commit.
        pub fn hashRows(h: Hash, history: []const i64, tokens: []const u32, ids: []i64, history_after: []i64) !void {
            const Noop = struct {
                fn visit(_: @This(), _: usize, _: []const i64) !void {}
            };
            try hashRowsVisit(h, history, tokens, ids, history_after, Noop{});
        }

        pub fn prepareRows(gpa: std.mem.Allocator, h: Hash, history: []const i64, tokens: []const u32, prepared: ?*const PreparedRows) !Rows {
            if (history.len != h.n - 1) return error.UnexpectedTensor;
            if (prepared) |rows| {
                const reused_tokens = rows.matchingPrefix(h, history, tokens);
                if (reused_tokens > 0) {
                    const count = std.math.mul(usize, tokens.len, h.heads) catch return error.UnexpectedTensor;
                    const reused_ids = std.math.mul(usize, reused_tokens, h.heads) catch return error.UnexpectedTensor;
                    const offset = std.math.mul(usize, rows.offset, h.heads) catch return error.UnexpectedTensor;
                    var prefix_history: [max_n]i64 = undefined;
                    if (reused_tokens == rows.remainingTokens().len) {
                        @memcpy(prefix_history[0..history.len], rows.history_after[0..history.len]);
                    } else {
                        @memcpy(prefix_history[0..history.len], history);
                        advanceHistory(prefix_history[0..history.len], tokens[0..reused_tokens]);
                    }
                    if (reused_tokens == tokens.len) {
                        var out: Rows = .{ .gpa = gpa, .ids = rows.ids[offset..][0..count], .reused_ids = reused_ids };
                        @memcpy(out.history_after[0..history.len], prefix_history[0..history.len]);
                        return out;
                    }
                    const ids = try gpa.alloc(i64, count);
                    errdefer gpa.free(ids);
                    @memcpy(ids[0..reused_ids], rows.ids[offset..][0..reused_ids]);
                    // The normal gather consumes one contiguous ordered-ID slice. Only this partial-prefix fallback copies cached IDs into it; full hits above borrow the cache directly.
                    var out: Rows = .{ .gpa = gpa, .ids = ids, .owned_ids = ids, .reused_ids = reused_ids, .hashed_ids = count - reused_ids, .copied_ids = reused_ids };
                    try hashRows(h, prefix_history[0..history.len], tokens[reused_tokens..], ids[reused_ids..], out.history_after[0..history.len]);
                    return out;
                }
            }
            const count = std.math.mul(usize, tokens.len, h.heads) catch return error.UnexpectedTensor;
            const ids = try gpa.alloc(i64, count);
            errdefer gpa.free(ids);
            var rows: Rows = .{ .gpa = gpa, .ids = ids, .owned_ids = ids, .hashed_ids = count };
            try hashRows(h, history, tokens, ids, rows.history_after[0..history.len]);
            return rows;
        }

        fn advanceHistory(history: []i64, tokens: []const u32) void {
            if (history.len == 0) return;
            for (tokens) |token| {
                for (0..history.len - 1) |i| history[i] = history[i + 1];
                history[history.len - 1] = token;
            }
        }

        test "prepared PLE rows match exact token prefixes and preserve history" {
            const testing = std.testing;
            const h = try Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            const history = [_]i64{ 99, 7 };
            const tokens = [_]u32{ 3, 99, 22, 4, 7, 9 };
            const same_tokens = try testing.allocator.dupe(u32, &tokens);
            defer testing.allocator.free(same_tokens);

            const full_count = tokens.len * h.heads;
            var prepared: PreparedRows = .{
                .gpa = testing.allocator,
                .hash = h,
                .tokens = try testing.allocator.dupe(u32, &tokens),
                .ids = try testing.allocator.alloc(i64, full_count),
            };
            defer prepared.deinit();
            @memcpy(prepared.history_before[0..history.len], &history);
            try hashRows(h, &history, &tokens, prepared.ids, prepared.history_after[0..history.len]);

            try testing.expect(prepared.matches(h, &history, same_tokens));
            try testing.expect(prepared.matches(h, &history, same_tokens[0..3]));
            const changed_hash = try Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 5678, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            try testing.expect(!prepared.matches(changed_hash, &history, same_tokens[0..3]));
            var short = try prepareRows(testing.allocator, h, &history, same_tokens[0..3], &prepared);
            defer short.deinit();
            try testing.expect(short.owned_ids == null);
            try testing.expectEqual(@as(usize, 0), short.copied_ids);
            try testing.expectEqualSlices(i64, prepared.ids[0 .. 3 * h.heads], short.ids);

            var expected_history = history;
            for (tokens[0..3]) |token| {
                expected_history[0] = expected_history[1];
                expected_history[1] = token;
            }
            try testing.expectEqualSlices(i64, &expected_history, short.history_after[0..history.len]);

            var rolling = history;
            for (tokens, 0..) |token, i| {
                const one_token = [_]u32{token};
                var one = try prepareRows(testing.allocator, h, &rolling, &one_token, null);
                defer one.deinit();
                try testing.expectEqualSlices(i64, prepared.ids[i * h.heads ..][0..h.heads], one.ids);
                @memcpy(rolling[0..], one.history_after[0..rolling.len]);
            }
            try testing.expectEqualSlices(i64, prepared.history_after[0..history.len], &rolling);

            try prepared.consume(2);
            const consumed_history = [_]i64{ 3, 99 };
            try testing.expectEqualSlices(i64, &consumed_history, prepared.history_before[0..history.len]);
            try testing.expect(prepared.matches(h, &consumed_history, same_tokens[2..5]));
            var consumed_prefix = try prepareRows(testing.allocator, h, &consumed_history, same_tokens[2..5], &prepared);
            defer consumed_prefix.deinit();
            try testing.expect(consumed_prefix.owned_ids == null);
            try testing.expectEqualSlices(i64, prepared.ids[0 .. 3 * h.heads], consumed_prefix.ids);
            try testing.expectEqualSlices(i64, &.{ 4, 7 }, consumed_prefix.history_after[0..history.len]);

            // A chunk wider than the remaining cache reuses its exact prefix and hashes only the missing tail.
            const extended_tokens = [_]u32{ 22, 4, 7, 9, 55 };
            var partial = try prepareRows(testing.allocator, h, &consumed_history, &extended_tokens, &prepared);
            defer partial.deinit();
            try testing.expect(partial.owned_ids != null);
            try testing.expectEqual(@as(usize, 4 * h.heads), partial.reused_ids);
            try testing.expectEqual(@as(usize, h.heads), partial.hashed_ids);
            try testing.expectEqual(partial.reused_ids, partial.copied_ids);
            const expected_partial_ids = try testing.allocator.alloc(i64, extended_tokens.len * h.heads);
            defer testing.allocator.free(expected_partial_ids);
            var expected_partial_history: [max_n]i64 = undefined;
            try hashRows(h, &consumed_history, &extended_tokens, expected_partial_ids, expected_partial_history[0..history.len]);
            try testing.expectEqualSlices(i64, expected_partial_ids, partial.ids);
            try testing.expectEqualSlices(i64, expected_partial_history[0..history.len], partial.history_after[0..history.len]);

            // Divergence inside an available prepared window still reuses the longest exact leading prefix.
            const diverged_tokens = [_]u32{ 22, 4, 77, 7, 9 };
            try testing.expectEqual(@as(usize, 2), prepared.matchingPrefix(h, &consumed_history, &diverged_tokens));
            var diverged = try prepareRows(testing.allocator, h, &consumed_history, &diverged_tokens, &prepared);
            defer diverged.deinit();
            try testing.expectEqual(@as(usize, 2 * h.heads), diverged.reused_ids);
            try testing.expectEqual(@as(usize, 3 * h.heads), diverged.hashed_ids);
            try testing.expectEqual(diverged.reused_ids, diverged.copied_ids);
            const expected_diverged = try testing.allocator.alloc(i64, diverged_tokens.len * h.heads);
            defer testing.allocator.free(expected_diverged);
            var expected_diverged_history: [max_n]i64 = undefined;
            try hashRows(h, &consumed_history, &diverged_tokens, expected_diverged, expected_diverged_history[0..history.len]);
            try testing.expectEqualSlices(i64, expected_diverged, diverged.ids);
            try testing.expectEqualSlices(i64, expected_diverged_history[0..history.len], diverged.history_after[0..history.len]);

            const wrong_tokens = [_]u32{ 3, 8, 22 };
            try testing.expect(!prepared.matches(h, &history, &wrong_tokens));
            const wrong_history = [_]i64{ 99, 8 };
            try testing.expect(!prepared.matches(h, &wrong_history, same_tokens[0..3]));
            const longer_tokens = [_]u32{ 3, 9, 22, 4, 7, 9, 55 };
            try testing.expect(!prepared.matches(h, &history, &longer_tokens));

            var fallback = try prepareRows(testing.allocator, h, &history, &wrong_tokens, &prepared);
            defer fallback.deinit();
            try testing.expect(fallback.owned_ids != null);
            const expected_ids = try testing.allocator.alloc(i64, wrong_tokens.len * h.heads);
            defer testing.allocator.free(expected_ids);
            var expected_after: [max_n]i64 = undefined;
            try hashRows(h, &history, &wrong_tokens, expected_ids, expected_after[0..history.len]);
            try testing.expectEqualSlices(i64, expected_ids, fallback.ids);
            try testing.expectEqualSlices(i64, expected_after[0..history.len], fallback.history_after[0..history.len]);

            var longer = try prepareRows(testing.allocator, h, &history, &longer_tokens, &prepared);
            defer longer.deinit();
            try testing.expect(longer.owned_ids != null);
            try testing.expectEqual(longer_tokens.len * h.heads, longer.ids.len);
            const longer_expected = try testing.allocator.alloc(i64, longer_tokens.len * h.heads);
            defer testing.allocator.free(longer_expected);
            var longer_history: [max_n]i64 = undefined;
            try hashRows(h, &history, &longer_tokens, longer_expected, longer_history[0..history.len]);
            try testing.expectEqualSlices(i64, longer_expected, longer.ids);
            try testing.expectEqualSlices(i64, longer_history[0..history.len], longer.history_after[0..history.len]);
        }
        test "prepared PLE rows keep sliding-window storage bounded" {
            const a = std.testing.allocator;
            const h = try Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            var window: PreparedRows = .{ .gpa = a, .hash = h, .tokens = try a.dupe(u32, &.{ 3, 4, 5, 6 }), .ids = try a.alloc(i64, 4 * h.heads) };
            defer window.deinit();
            @memcpy(window.history_before[0..2], &[_]i64{ 99, 7 });
            try hashRows(h, window.history_before[0..2], window.tokens, window.ids, window.history_after[0..2]);
            for (0..100) |i| {
                try window.consume(1);
                var suffix: PreparedRows = .{ .gpa = a, .hash = h, .tokens = try a.dupe(u32, &.{@as(u32, @intCast(i % 98))}), .ids = try a.alloc(i64, h.heads) };
                defer suffix.deinit();
                @memcpy(suffix.history_before[0..2], window.history_after[0..2]);
                try hashRows(h, suffix.history_before[0..2], suffix.tokens, suffix.ids, suffix.history_after[0..2]);
                var copied: PreparedRows.CopyBytes = .{};
                try window.appendSuffix(&suffix, 3, &copied);
                var expected: [4 * 4]i64 = undefined;
                var after: [max_n]i64 = undefined;
                try hashRows(h, window.history_before[0..2], window.tokens, expected[0 .. 4 * h.heads], after[0..2]);
                try std.testing.expectEqualSlices(i64, expected[0 .. 4 * h.heads], window.ids);
                try std.testing.expectEqualSlices(i64, after[0..2], window.history_after[0..2]);
                try std.testing.expect(window.storageBytes() <= 16 * (@sizeOf(u32) + h.heads * @sizeOf(i64)));
                try std.testing.expect(copied.tokens >= @sizeOf(u32) and copied.ids >= h.heads * @sizeOf(i64));
            }
        }
    };
}
