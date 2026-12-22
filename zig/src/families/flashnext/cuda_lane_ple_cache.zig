const flashnext_geom = @import("cuda_shape.zig");
const std = @import("std");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    const ple = @import("cuda_ple.zig").NS(S);
    const Ahead = @import("cuda_ple_ahead.zig").NS(S).Ahead;
    return struct {
        const Self = @This();
        rows: if (flashnext_geom.isQwen4Moe(S)) ?ple.PreparedRows else void = if (flashnext_geom.isQwen4Moe(S)) null else {},
        peak_storage_bytes: usize = 0,

        /// Per-serving-step view: borrow rows for this gather and project the next start without moving the owner.
        pub const Step = struct {
            cache: *Self,
            current: ?*const ple.PreparedRows = null,
            projected: ?ple.PreparedRows = null,
            count: usize,

            pub fn gatherRows(step: *const @This()) ?*const ple.PreparedRows {
                return step.current;
            }

            pub fn aheadRows(step: *@This()) ?*const ple.PreparedRows {
                return if (step.projected) |*rows| rows else null;
            }

            /// Advance only after the serving gather and forward completed successfully.
            pub fn commit(step: *@This()) !void {
                if (step.current != null) try step.cache.consume(step.count);
                step.current = null;
                step.projected = null;
            }
        };

        pub fn borrow(self: *@This()) ?*const ple.PreparedRows {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return null;
            return if (self.rows) |*rows| rows else null;
        }

        pub fn consume(self: *@This(), count: usize) !void {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return;
            if (self.rows) |*rows| try rows.consume(count);
        }

        pub fn beginStep(self: *Self, hash: ple.Hash, history: []const i64, tokens: []const u32) !Step {
            var step: Step = .{ .cache = self, .count = tokens.len };
            if (self.borrow()) |rows| {
                const reused_tokens = rows.matchingPrefix(hash, history, tokens);
                if (reused_tokens > 0) {
                    var projected = rows.*;
                    try projected.consume(reused_tokens);
                    step.current = rows;
                    step.projected = projected;
                    step.count = reused_tokens;
                }
            }
            return step;
        }

        pub fn finish(self: *@This(), seq_rows: *?*const ple.PreparedRows, ahead: *Ahead, completed: bool) void {
            seq_rows.* = null;
            if (comptime !flashnext_geom.isQwen4Moe(S)) return ahead.join();
            if (completed) {
                const previous_ids = if (self.rows) |*rows| rows.remainingIdCount() else 0;
                const replacement = ahead.takeRows();
                if (replacement) |replacement_rows| {
                    var suffix = replacement_rows;
                    if (ahead.preserve_existing) {
                        if (self.rows) |*rows| {
                            var copied: ple.PreparedRows.CopyBytes = .{};
                            rows.appendSuffix(&suffix, ahead.retained_tokens, &copied) catch {
                                rows.truncateRemaining(ahead.retained_tokens) catch unreachable;
                                ahead.discarded_ids += ahead.completed_ids;
                            };
                            ahead.copied_id_bytes = copied.ids;
                            ahead.copied_token_bytes = copied.tokens;
                            suffix.deinit();
                        } else {
                            suffix.deinit();
                            ahead.discarded_ids += ahead.completed_ids;
                        }
                    } else {
                        if (self.rows) |*old_rows| old_rows.deinit();
                        self.rows = suffix;
                    }
                } else if (!ahead.preserve_existing) {
                    if (self.rows) |*old_rows| old_rows.deinit();
                    self.rows = null;
                } else if (self.rows) |*rows| {
                    rows.truncateRemaining(ahead.retained_tokens) catch unreachable;
                    ahead.discarded_ids += ahead.completed_ids;
                } else {
                    ahead.discarded_ids += ahead.completed_ids;
                }
                const discarded = if (ahead.preserve_existing or replacement != null) ahead.discarded_ids else previous_ids + (ahead.completed_ids);
                ahead.discarded_ids = discarded;
                const current_storage_bytes = if (self.rows) |*rows| rows.storageBytes() else 0;
                self.peak_storage_bytes = @max(self.peak_storage_bytes, current_storage_bytes);
                if (ahead.profile_io != null) std.debug.print("ple_prepared_ids_retained={d} ple_prepared_ids_recomputed={d} ple_prepared_ids_discarded={d} ple_ahead_ids_planned={d} ple_ahead_ids_attempted={d} ple_ahead_ids_completed={d} ple_ahead_ids_consumed=0 ple_cache_ids_consumed_current={d} ple_ahead_ids_discarded={d} ple_append_id_copy_bytes={d} ple_append_token_copy_bytes={d} ple_cache_storage_bytes={d} ple_cache_storage_peak_bytes={d}\n", .{
                    if (ahead.preserve_existing) ahead.retained_ids else 0,
                    ahead.recomputed_ids,
                    discarded,
                    ahead.planned_ids,
                    ahead.attempted_ids,
                    ahead.completed_ids,
                    ahead.consumed_ids,
                    discarded,
                    ahead.copied_id_bytes,
                    ahead.copied_token_bytes,
                    current_storage_bytes,
                    self.peak_storage_bytes,
                });
            } else {
                ahead.join();
                const discarded = ahead.completed_ids;
                ahead.discarded_ids = discarded;
                const current_storage_bytes = if (self.rows) |*rows| rows.storageBytes() else 0;
                self.peak_storage_bytes = @max(self.peak_storage_bytes, current_storage_bytes);
                if (ahead.profile_io != null) std.debug.print("ple_ahead_ids_planned={d} ple_ahead_ids_attempted={d} ple_ahead_ids_completed={d} ple_ahead_ids_consumed=0 ple_cache_ids_consumed_current={d} ple_ahead_ids_discarded={d} ple_append_id_copy_bytes=0 ple_append_token_copy_bytes=0 ple_cache_storage_bytes={d} ple_cache_storage_peak_bytes={d}\n", .{
                    ahead.planned_ids,
                    ahead.attempted_ids,
                    ahead.completed_ids,
                    ahead.consumed_ids,
                    discarded,
                    current_storage_bytes,
                    self.peak_storage_bytes,
                });
            }
        }

        pub fn deinit(self: *@This()) void {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return;
            if (self.rows) |*rows| rows.deinit();
            self.rows = null;
        }

        test "prepared lane caches keep canceled work isolated and free replaced rows once" {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return error.SkipZigTest;
            const testing = std.testing;
            const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            var cache: @This() = .{};
            cache.rows = .{
                .gpa = testing.allocator,
                .hash = hash,
                .tokens = try testing.allocator.dupe(u32, &.{ 7, 3, 9 }),
                .ids = try testing.allocator.alloc(i64, 12),
            };
            var ahead: Ahead = .{};
            var sequence_rows = cache.borrow();
            const retained = sequence_rows.?;

            var other_lane: @This() = .{};
            other_lane.rows = .{
                .gpa = testing.allocator,
                .hash = hash,
                .tokens = try testing.allocator.dupe(u32, &.{ 8, 6, 4 }),
                .ids = try testing.allocator.alloc(i64, 12),
            };
            const other_rows = other_lane.borrow().?;
            try testing.expect(other_rows != retained);
            try testing.expect(!other_rows.matches(hash, &.{ 3, 9 }, &.{ 7, 3, 9 }));

            cache.finish(&sequence_rows, &ahead, false);
            try testing.expect(sequence_rows == null);
            try testing.expect(cache.borrow() != null and cache.borrow().? == retained);
            try testing.expect(other_lane.borrow().? == other_rows);

            cache.finish(&sequence_rows, &ahead, true);
            try testing.expect(sequence_rows == null and cache.borrow() == null);
            try testing.expect(other_lane.borrow().? == other_rows);
            other_lane.deinit();

            cache.rows = .{
                .gpa = testing.allocator,
                .hash = hash,
                .tokens = try testing.allocator.dupe(u32, &.{ 4, 2 }),
                .ids = try testing.allocator.alloc(i64, 8),
            };
            cache.deinit();
            try testing.expect(cache.rows == null);
        }
    };
}
