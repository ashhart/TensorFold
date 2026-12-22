const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Gather the next pass's n-gram rows during this pass; reuse requires matching history and ids.

        const std = @import("std");
        const ple = @import("cuda_ple.zig").NS(S);
        const dims = @import("cuda_prompt_wt.zig").NS(S).dims;

        pub const Next = struct {
            thread: ?std.Thread = null,
            /// The history before the first id and the ids the rows are gathered for; rows 0: nothing gathered.
            history: [ple.max_n]i64 = undefined,
            hist_len: usize = 0,
            ids: std.ArrayList(u32) = .empty,
            row_ids: std.ArrayList(i64) = .empty,
            peak_storage_bytes: usize = 0,
            rows: usize = 0,
            offset: usize = 0,
            retained: usize = 0,
            owner: ?*const ple.Ngram = null,
            hash: ple.Hash = undefined,
            emb: []u16 = &.{},
            xs: []f32 = &.{},
            failed: bool = false,

            /// Joins the gather, then frees the rows.
            pub fn deinit(a: *Next, gpa: std.mem.Allocator) void {
                a.join();
                a.ids.deinit(gpa);
                a.row_ids.deinit(gpa);
                gpa.free(a.emb);
                gpa.free(a.xs);
                a.* = .{};
            }

            fn join(a: *Next) void {
                if (a.thread) |th| th.join();
                a.thread = null;
            }

            pub fn matchingPrefix(a: *const Next, history: []const i64, ids: []const u32) usize {
                if (a.rows == 0 or a.hist_len != history.len or !std.mem.eql(i64, a.history[0..a.hist_len], history)) return 0;
                const cached = a.ids.items[a.offset..][0..a.rows];
                var keep: usize = 0;
                while (keep < @min(cached.len, ids.len) and cached[keep] == ids[keep]) : (keep += 1) {}
                return keep;
            }

            pub fn covers(a: *const Next, history: []const i64, ids: []const u32) bool {
                return ids.len != 0 and a.matchingPrefix(history, ids) == ids.len;
            }

            pub const TakeCounts = struct {
                consumed_ids: usize = 0,
                fallback_ids: usize = 0,
                discarded_ids: usize = 0,
                copy_bytes: usize = 0,
            };

            /// Consume a covered prefix and use the existing exact gather for any missing suffix.
            pub fn take(a: *Next, ngram: *const ple.Ngram, history: []i64, ids: []const u32, emb: []u16, xs: []f32) !TakeCounts {
                a.join();
                const heads = ngram.hash.heads;
                const cached_rows = if (a.failed) @min(a.retained, a.rows) else a.rows;
                var counts: TakeCounts = .{ .discarded_ids = if (cached_rows == 0) 0 else cached_rows * a.hash.heads };
                defer if (ngram.profile_io != null) std.debug.print("ple_next_ids_consumed={d} ple_next_ids_fallback={d} ple_next_copy_bytes={d} ple_next_ids_discarded={d}\n", .{ counts.consumed_ids, counts.fallback_ids, counts.copy_bytes, counts.discarded_ids });
                const keep = if (!a.failed and a.owner == ngram and ple.eqlHash(a.hash, ngram.hash)) a.matchingPrefix(history, ids) else 0;
                if (keep == 0 or (!ngram.prepared_rows and keep != ids.len)) {
                    a.rows = 0;
                    a.offset = 0;
                    try ngram.rows(history, ids, emb, xs);
                    counts.fallback_ids = ids.len * heads;
                    return counts;
                }
                const row_offset = a.offset;
                var hist = a.history;
                const remaining = a.rows - keep;
                @memcpy(emb[0 .. keep * dims], a.emb[row_offset * dims ..][0 .. keep * dims]);
                @memcpy(xs[0 .. keep * (dims / 32)], a.xs[row_offset * (dims / 32) ..][0 .. keep * (dims / 32)]);
                counts.copy_bytes = keep * (dims * @sizeOf(u16) + (dims / 32) * @sizeOf(f32));
                advance(hist[0..history.len], ids[0..keep]);
                if (keep < ids.len) {
                    a.rows = 0;
                    a.offset = 0;
                    const observed = if (ngram.profile_io != null) try ngram.gpa.alloc(i64, ids.len * heads) else null;
                    defer if (observed) |buf| ngram.gpa.free(buf);
                    if (observed) |buf| @memcpy(buf[0 .. keep * heads], a.row_ids.items[row_offset * heads ..][0 .. keep * heads]);
                    try ngram.rowsForAhead(hist[0..history.len], ids[keep..], emb[keep * dims ..], xs[keep * (dims / 32) ..], if (observed) |buf| buf[keep * heads ..] else null);
                    counts.fallback_ids = (ids.len - keep) * heads;
                    if (observed) |buf| ple.Ngram.reportExact(buf, ids, emb, xs, history, hist[0..history.len]);
                } else {
                    if (ngram.profile_io != null) ple.Ngram.reportExact(a.row_ids.items[row_offset * heads ..][0 .. keep * heads], ids, emb, xs, history, hist[0..history.len]);
                    a.rows = if (ngram.prepared_rows) remaining else 0;
                    a.offset = if (a.rows > 0) row_offset + keep else 0;
                    @memcpy(a.history[0..history.len], hist[0..history.len]);
                }
                @memcpy(history, hist[0..history.len]);
                counts.consumed_ids = keep * heads;
                counts.discarded_ids = if (keep < ids.len or !ngram.prepared_rows) remaining * heads else 0;
                return counts;
            }

            fn advance(history: []i64, ids: []const u32) void {
                for (ids) |id| {
                    std.mem.copyForwards(i64, history[0 .. history.len - 1], history[1..]);
                    history[history.len - 1] = id;
                }
            }

            /// Keep the matching suffix of a consumed window in the existing gather's buffers.
            /// A missing suffix is gathered by the same Ngram.rows worker, without repeating its prefix.
            pub fn start(a: *Next, gpa: std.mem.Allocator, ngram: *const ple.Ngram, history: []const i64, next: []const u32) void {
                if (next.len == 0) return;
                a.join();
                const keep = if (ngram.prepared_rows and !a.failed and a.owner == ngram and ple.eqlHash(a.hash, ngram.hash)) a.matchingPrefix(history, next) else 0;
                // A shorter scheduling cut cannot invalidate the still-matching longer suffix.
                if (keep == next.len) return;
                const discarded_rows = if (a.failed) @min(a.retained, a.rows) else a.rows - keep;
                const discarded_ids = if (discarded_rows == 0) 0 else discarded_rows * a.hash.heads;
                a.rows = 0;
                var published = false;
                defer if (!published and keep > 0) {
                    // Allocation or spawn failure still leaves the retained prefix valid.
                    a.rows = keep;
                    a.ids.items.len = a.offset + keep;
                    if (ngram.profile_io != null) a.row_ids.items.len = (a.offset + keep) * ngram.hash.heads;
                };
                if (history.len > ple.max_n or history.len == 0) return;
                if (keep == 0) a.offset = 0;
                var copied: usize = 0;
                const needed = std.math.add(usize, a.offset, next.len) catch return;
                if (needed > a.emb.len / dims or needed > a.ids.capacity) {
                    if (a.offset != 0) {
                        std.mem.copyForwards(u32, a.ids.items[0..keep], a.ids.items[a.offset..][0..keep]);
                        if (ngram.profile_io != null) {
                            std.mem.copyForwards(i64, a.row_ids.items[0 .. keep * ngram.hash.heads], a.row_ids.items[a.offset * ngram.hash.heads ..][0 .. keep * ngram.hash.heads]);
                            copied += keep * ngram.hash.heads * @sizeOf(i64);
                        }
                        std.mem.copyForwards(u16, a.emb[0 .. keep * dims], a.emb[a.offset * dims ..][0 .. keep * dims]);
                        std.mem.copyForwards(f32, a.xs[0 .. keep * (dims / 32)], a.xs[a.offset * (dims / 32) ..][0 .. keep * (dims / 32)]);
                        copied += keep * (@sizeOf(u32) + dims * @sizeOf(u16) + (dims / 32) * @sizeOf(f32));
                        a.offset = 0;
                    }
                    if (a.emb.len / dims < next.len) {
                        const capacity = if (ngram.prepared_rows) std.math.mul(usize, next.len, 2) catch next.len else next.len;
                        a.growKeeping(gpa, capacity, keep) catch return;
                        copied += keep * (dims * @sizeOf(u16) + (dims / 32) * @sizeOf(f32));
                    }
                }
                a.ids.items.len = a.offset + keep;
                const old_ptr = a.ids.items.ptr;
                const old_id_bytes = a.ids.capacity * @sizeOf(u32);
                if (ngram.prepared_rows) a.ids.ensureTotalCapacity(gpa, a.emb.len / dims) catch return;
                a.ids.resize(gpa, a.offset + next.len) catch return;
                if (a.ids.items.ptr != old_ptr) copied += (a.offset + keep) * @sizeOf(u32);
                if (a.ids.items.ptr != old_ptr) a.peak_storage_bytes = @max(a.peak_storage_bytes, a.storageBytes() + old_id_bytes);
                if (ngram.profile_io != null) {
                    a.row_ids.items.len = (a.offset + keep) * ngram.hash.heads;
                    const source = a.row_ids.items.ptr;
                    const old_row_bytes = a.row_ids.capacity * @sizeOf(i64);
                    const live = a.row_ids.items.len;
                    a.row_ids.resize(gpa, (a.offset + next.len) * ngram.hash.heads) catch return;
                    if (source != a.row_ids.items.ptr) {
                        copied += live * @sizeOf(i64);
                        a.peak_storage_bytes = @max(a.peak_storage_bytes, a.storageBytes() + old_row_bytes);
                    }
                }
                @memcpy(a.ids.items[a.offset + keep ..], next[keep..]);
                copied += (next.len - keep) * @sizeOf(u32);
                @memcpy(a.history[0..history.len], history);
                a.hist_len = history.len;
                a.owner = ngram;
                a.hash = ngram.hash;
                a.failed = false;
                a.retained = keep;
                if (keep != next.len) a.thread = std.Thread.spawn(.{}, run, .{ a, ngram }) catch return;
                a.rows = next.len;
                published = true;
                a.peak_storage_bytes = @max(a.peak_storage_bytes, a.storageBytes());
                if (ngram.profile_io != null) std.debug.print("ple_next_rows_retained={d} ple_next_rows_planned={d} ple_next_ids_discarded={d} ple_next_copy_bytes={d} ple_next_storage_bytes={d} ple_next_storage_peak_upper_bytes={d}\n", .{ keep, next.len - keep, discarded_ids, copied, a.storageBytes(), a.peak_storage_bytes });
            }

            fn storageBytes(a: *const Next) usize {
                return a.emb.len * @sizeOf(u16) + a.xs.len * @sizeOf(f32) + a.ids.capacity * @sizeOf(u32) + a.row_ids.capacity * @sizeOf(i64);
            }

            fn grow(a: *Next, gpa: std.mem.Allocator, n: usize) !void {
                return a.growKeeping(gpa, n, 0);
            }

            fn growKeeping(a: *Next, gpa: std.mem.Allocator, n: usize, keep: usize) !void {
                if (a.emb.len >= n * dims) return;
                const emb = try gpa.alloc(u16, n * dims);
                errdefer gpa.free(emb);
                a.peak_storage_bytes = @max(a.peak_storage_bytes, a.storageBytes() + emb.len * @sizeOf(u16));
                const xs = try gpa.alloc(f32, n * (dims / 32));
                a.peak_storage_bytes = @max(a.peak_storage_bytes, a.storageBytes() + emb.len * @sizeOf(u16) + xs.len * @sizeOf(f32));
                @memcpy(emb[0 .. keep * dims], a.emb[0 .. keep * dims]);
                @memcpy(xs[0 .. keep * (dims / 32)], a.xs[0 .. keep * (dims / 32)]);
                gpa.free(a.emb);
                gpa.free(a.xs);
                a.emb = emb;
                a.xs = xs;
            }

            fn run(a: *Next, ngram: *const ple.Ngram) void {
                var hist = a.history;
                const from = a.offset + a.retained;
                const n = a.ids.items.len;
                advance(hist[0..a.hist_len], a.ids.items[a.offset..from]);
                ngram.rowsForAhead(hist[0..a.hist_len], a.ids.items[from..n], a.emb[from * dims .. n * dims], a.xs[from * (dims / 32) .. n * (dims / 32)], if (ngram.profile_io != null) a.row_ids.items[from * ngram.hash.heads .. n * ngram.hash.heads] else null) catch {
                    a.failed = true;
                };
            }
        };

        const t = std.testing;
        const lanes_test = @import("cuda_ple_gather_lanes.zig").NS(S);

        test "gather ahead: failed xs allocation leaves the previous pair intact for a retry" {
            for ([_]usize{ 0, 1 }) |initial| {
                var failing = t.FailingAllocator.init(t.allocator, .{});
                const gpa = failing.allocator();
                var a: Next = .{};
                defer a.deinit(gpa);
                try a.grow(gpa, initial);
                failing.fail_index = failing.alloc_index + 1;
                try t.expectError(error.OutOfMemory, a.grow(gpa, 2));
                try t.expectEqual(initial * dims, a.emb.len);
                try t.expectEqual(initial * (dims / 32), a.xs.len);

                failing.fail_index = std.math.maxInt(usize);
                try a.grow(gpa, 2);
                try t.expectEqual(2 * dims, a.emb.len);
                try t.expectEqual(2 * (dims / 32), a.xs.len);
            }
        }

        test "gather ahead: a covered prefix takes the rows and history the pass's own gather writes, on both formats" {
            const ids = [_]u32{ 7, 12, 3, 5, 40, 1, 9, 2, 7, 12 };
            for ([_]lanes_test.Kind{ .nvfp4, .mlx }) |kind| {
                var tmp = t.tmpDir(.{});
                defer tmp.cleanup();
                var g = try lanes_test.load(&tmp, kind);
                defer g.deinit();
                var a: Next = .{};
                defer a.deinit(t.allocator);
                const start_hist = [2]i64{ 12, 99 };
                for ([_]usize{ ids.len, 6, 1 }) |n| {
                    a.start(t.allocator, &g, &start_hist, &ids);
                    try t.expect(a.covers(&start_hist, ids[0..n]));
                    var want_hist = start_hist;
                    var got_hist = start_hist;
                    const want = try t.allocator.alloc(u16, n * dims);
                    defer t.allocator.free(want);
                    const got = try t.allocator.alloc(u16, n * dims);
                    defer t.allocator.free(got);
                    var want_xs: [ids.len * (dims / 32)]f32 = undefined;
                    var got_xs: [ids.len * (dims / 32)]f32 = @splat(-1);
                    try g.rows(&want_hist, ids[0..n], want, want_xs[0 .. n * (dims / 32)]);
                    const counts = try a.take(&g, &got_hist, ids[0..n], got, got_xs[0 .. n * (dims / 32)]);
                    try t.expectEqual(n * g.hash.heads, counts.consumed_ids);
                    try t.expectEqual(@as(usize, 0), counts.fallback_ids);
                    try t.expectEqual((ids.len - n) * g.hash.heads, counts.discarded_ids);
                    try t.expectEqualSlices(u16, want, got);
                    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_xs[0 .. n * (dims / 32)]), std.mem.sliceAsBytes(got_xs[0 .. n * (dims / 32)]));
                    try t.expectEqualSlices(i64, &want_hist, &got_hist);
                    // taken once: the next pass gathers its own rows unless another start names them
                    try t.expect(!a.covers(&start_hist, ids[0..n]));
                }
            }
        }

        test "gather ahead: another history, other ids, a longer pass or no start are not covered" {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            var g = try lanes_test.load(&tmp, .nvfp4);
            defer g.deinit();
            var a: Next = .{};
            defer a.deinit(t.allocator);
            const ids = [_]u32{ 7, 12, 3, 5 };
            const hist = [2]i64{ 99, 99 };
            try t.expect(!a.covers(&hist, &ids));
            a.start(t.allocator, &g, &hist, &ids);
            try t.expect(a.covers(&hist, &ids));
            try t.expect(!a.covers(&[2]i64{ 99, 7 }, &ids));
            try t.expect(!a.covers(&[1]i64{99}, ids[0..1]));
            try t.expect(!a.covers(&hist, &[_]u32{ 7, 12, 4 }));
            try t.expect(!a.covers(&hist, &[_]u32{ 7, 12, 3, 5, 1 }));
            try t.expect(!a.covers(&hist, ids[0..0]));
            // a pass with no next (a verify window between prompt passes) keeps them for the next prompt pass
            a.start(t.allocator, &g, &hist, ids[0..0]);
            try t.expect(a.covers(&hist, &ids));
            // another sequence's prompt pass takes the slot: its rows, not the first one's
            a.start(t.allocator, &g, &[2]i64{ 5, 40 }, ids[1..]);
            try t.expect(!a.covers(&hist, &ids));
            try t.expect(a.covers(&[2]i64{ 5, 40 }, ids[1..]));
        }
        test "gather ahead: Qwen4 retains the exact overlapping suffix without rehashing it" {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return error.SkipZigTest;
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            var g = try lanes_test.load(&tmp, .nvfp4);
            defer g.deinit();
            g.prepared_rows = true;
            var a: Next = .{};
            defer a.deinit(t.allocator);
            const ids = [_]u32{ 7, 12, 3, 5, 40, 1, 9, 2 };
            var hist = [2]i64{ 12, 99 };
            a.start(t.allocator, &g, &hist, ids[0..4]);
            const first = try t.allocator.alloc(u16, dims);
            defer t.allocator.free(first);
            const first_xs = try t.allocator.alloc(f32, dims / 32);
            defer t.allocator.free(first_xs);
            const first_counts = try a.take(&g, &hist, ids[0..1], first, first_xs);
            try t.expectEqual(g.hash.heads, first_counts.consumed_ids);
            try t.expectEqual(@as(usize, 0), first_counts.discarded_ids);
            try t.expectEqual(@as(usize, 3), a.rows);
            a.start(t.allocator, &g, &hist, ids[1..2]);
            try t.expectEqual(@as(usize, 3), a.rows);
            const at = a.offset;
            a.start(t.allocator, &g, &hist, ids[1..5]);
            try t.expectEqual(@as(usize, 3), a.retained);
            try t.expectEqual(at, a.offset);
            const expected = try t.allocator.alloc(u16, 4 * dims);
            defer t.allocator.free(expected);
            const actual = try t.allocator.alloc(u16, 4 * dims);
            defer t.allocator.free(actual);
            const expected_xs = try t.allocator.alloc(f32, 4 * (dims / 32));
            defer t.allocator.free(expected_xs);
            const actual_xs = try t.allocator.alloc(f32, 4 * (dims / 32));
            defer t.allocator.free(actual_xs);
            var reference = hist;
            try g.rows(&reference, ids[1..5], expected, expected_xs);
            _ = try a.take(&g, &hist, ids[1..5], actual, actual_xs);
            try t.expectEqualSlices(u16, expected, actual);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_xs), std.mem.sliceAsBytes(actual_xs));
            try t.expectEqualSlices(i64, &reference, &hist);
            a.start(t.allocator, &g, &hist, ids[5..6]);
            var expected_history = hist;
            try g.rows(&expected_history, ids[5..8], expected[0 .. 3 * dims], expected_xs[0 .. 3 * (dims / 32)]);
            try t.expectEqual(@as(usize, 1), a.matchingPrefix(&hist, ids[5..8]));
            const partial_counts = try a.take(&g, &hist, ids[5..8], actual[0 .. 3 * dims], actual_xs[0 .. 3 * (dims / 32)]);
            try t.expectEqual(g.hash.heads, partial_counts.consumed_ids);
            try t.expectEqual(2 * g.hash.heads, partial_counts.fallback_ids);
            try t.expectEqual(@as(usize, 0), partial_counts.discarded_ids);
            try t.expectEqualSlices(u16, expected[0 .. 3 * dims], actual[0 .. 3 * dims]);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_xs[0 .. 3 * (dims / 32)]), std.mem.sliceAsBytes(actual_xs[0 .. 3 * (dims / 32)]));
            try t.expectEqualSlices(i64, &expected_history, &hist);

            // Divergent tokens abandon the cached window and gather only the actual request.
            a.start(t.allocator, &g, &hist, ids[1..3]);
            expected_history = hist;
            try g.rows(&expected_history, ids[0..1], expected[0..dims], expected_xs[0 .. dims / 32]);
            const miss_counts = try a.take(&g, &hist, ids[0..1], actual[0..dims], actual_xs[0 .. dims / 32]);
            try t.expectEqual(@as(usize, 0), miss_counts.consumed_ids);
            try t.expectEqual(g.hash.heads, miss_counts.fallback_ids);
            try t.expectEqual(2 * g.hash.heads, miss_counts.discarded_ids);
            try t.expectEqualSlices(u16, expected[0..dims], actual[0..dims]);
            try t.expectEqualSlices(i64, &expected_history, &hist);
        }
    };
}
