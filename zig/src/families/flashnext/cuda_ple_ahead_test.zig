const flashnext_geom = @import("cuda_shape.zig");
pub fn NS(comptime S: flashnext_geom.Shape, comptime A: type) type {
    return struct {
        const std = @import("std");
        const ple = @import("cuda_ple.zig").NS(S);
        const Completion = @import("cuda_ple_completion.zig").Completion;
        const TestGate = A.TestSupport.Gate;
        const plan = A.TestSupport.planFor;
        const makeWorker = A.TestSupport.worker;
        const startPrepared = A.TestSupport.start;
        const warm = A.warm;
        const warmAsync = A.warmAsync;
        const warmAsyncWithPrepared = A.warmAsyncWithPrepared;
        const wait = A.wait;
        const holdPreparedOwner = A.holdPreparedOwner;
        const ownsPreparedOwner = A.ownsPreparedOwner;
        test "PLE read-ahead: future hashes equal a full token history and flags leave no borrowed work" {
            const Recorder = struct {
                var ids: [128]i64 = undefined;
                var count: usize = 0;
                start: i64,
                pub fn hint(r: @This(), row: usize) void {
                    ids[count] = r.start + @as(i64, @intCast(row));
                    count += 1;
                }
            };
            const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            var g: struct { hash: ple.Hash, warm_ahead: bool = false, format: enum { nvfp4, mlx, fp8, nf4 } = .nvfp4, readers: [2]Recorder } = .{ .hash = hash, .readers = .{ .{ .start = hash.starts[0] }, .{ .start = hash.starts[1] } } };
            const tokens = [_]u32{ 7, 3, 9, 22, 4, 7, 9, 3 };
            const defaults: ple.Ngram = .{ .gpa = std.testing.allocator, .io = std.testing.io, .hash = hash, .scale = 1 };
            try std.testing.expect(!defaults.warm_ahead);
            Recorder.count = 0;
            g.warm_ahead = false;
            warm(&g, &tokens, 4, tokens.len);
            try std.testing.expectEqual(@as(usize, 0), Recorder.count);
            g.warm_ahead = true;
            warm(&g, &tokens, 4, tokens.len);
            var hist = [_]i64{ 99, 99 };
            var ids: [ple.max_heads]i64 = undefined;
            var at: usize = 0;
            for (tokens, 0..) |token, i| {
                try ple.lastIds(hash, &hist, token, ids[0..hash.heads]);
                if (i >= 4) {
                    try std.testing.expectEqualSlices(i64, ids[0..hash.heads], Recorder.ids[at..][0..hash.heads]);
                    at += hash.heads;
                }
                hist = .{ hist[1], token };
            }
            try std.testing.expectEqual(at, Recorder.count);
            const before = Recorder.count;
            g.warm_ahead = false;
            warm(&g, &tokens, 4, tokens.len);
            g.warm_ahead = true;
            g.format = .mlx;
            warm(&g, &tokens, 4, tokens.len);
            g.format = .nvfp4;
            warm(&g, &tokens, 1, tokens.len);
            warm(&g, &tokens, 4, tokens.len + 1);
            warm(&g, &tokens, tokens.len, tokens.len);
            try std.testing.expectEqual(before, Recorder.count);
            const nvfp4 = Recorder.ids;
            Recorder.count = 0;
            g.format = .fp8;
            warm(&g, &tokens, 4, tokens.len);
            try std.testing.expectEqualSlices(i64, nvfp4[0..before], Recorder.ids[0..Recorder.count]);
        }

        test "PLE read-ahead async: matches sync hints, joins idempotently, and respects flags" {
            const Recorder = struct {
                var ids: [128]i64 = undefined;
                var count: usize = 0;
                var tid: ?std.Thread.Id = null;
                start: i64,
                gate: ?*TestGate = null,
                pub fn hint(r: @This(), row: usize) void {
                    if (r.gate) |gate| gate.block();
                    tid = std.Thread.getCurrentId();
                    ids[count] = r.start + @as(i64, @intCast(row));
                    count += 1;
                }
            };
            const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            const defaults: ple.Ngram = .{ .gpa = std.testing.allocator, .io = std.testing.io, .hash = hash, .scale = 1 };
            try std.testing.expect(!defaults.warm_ahead);
            try std.testing.expect(defaults.warm_async);
            try std.testing.expect(defaults.ahead == null);
            var g: struct {
                hash: ple.Hash,
                gpa: std.mem.Allocator,
                io: std.Io,
                warm_ahead: bool = false,
                warm_async: bool = false,
                prepared_rows: bool = false,
                ahead_mutex: std.Io.Mutex = .init,
                ahead: ?*Completion = null,
                format: enum { nvfp4, mlx, fp8, nf4 } = .nvfp4,
                readers: [2]Recorder,
            } = .{ .hash = hash, .gpa = std.testing.allocator, .io = std.testing.io, .readers = .{ .{ .start = hash.starts[0] }, .{ .start = hash.starts[1] } } };
            const tokens = [_]u32{ 7, 3, 9, 22, 4, 7, 9, 3 };
            const caller_tid = std.Thread.getCurrentId();

            // Baseline synchronous hint sequence.
            Recorder.count = 0;
            Recorder.tid = null;
            g.warm_ahead = true;
            warm(&g, &tokens, 4, tokens.len);
            const sync_count = Recorder.count;
            const sync_ids = Recorder.ids;
            try std.testing.expect(sync_count > 0);

            // warm_ahead = false issues 0 hints and never spawns even when warm_async = true.
            Recorder.count = 0;
            Recorder.tid = null;
            g.warm_ahead = false;
            g.warm_async = true;
            var off = warmAsync(&g, &tokens, 4, tokens.len);
            try std.testing.expect(off.completion == null and g.ahead == null);
            off.join();
            off.join();
            try std.testing.expectEqual(@as(usize, 0), Recorder.count);

            // warm_async = false runs synchronously on the caller without spawning.
            Recorder.count = 0;
            Recorder.tid = null;
            g.warm_ahead = true;
            g.warm_async = false;
            var sync_h = warmAsync(&g, &tokens, 4, tokens.len);
            try std.testing.expect(sync_h.completion == null and g.ahead == null);
            sync_h.join();
            try std.testing.expectEqual(caller_tid, Recorder.tid.?);
            try std.testing.expectEqualSlices(i64, sync_ids[0..sync_count], Recorder.ids[0..Recorder.count]);

            // warm_async = true spawns a helper thread, tracks g.ahead, matches sync hints, and join() is idempotent.
            g.warm_async = true;
            for ([_]@TypeOf(g.format){ .nvfp4, .fp8, .nf4 }) |fmt| {
                Recorder.count = 0;
                Recorder.tid = null;
                g.format = fmt;
                var async_h = warmAsync(&g, &tokens, 4, tokens.len);
                defer async_h.join();
                try std.testing.expect(async_h.completion != null and g.ahead != null);
                // Nested empty-range call (e.g. Engine.forward from cuda_lanes.step) is a clean no-op.
                var nested = warmAsync(&g, &tokens, tokens.len, tokens.len);
                try std.testing.expect(nested.completion == null);
                nested.join();
                async_h.join();
                try std.testing.expect(async_h.completion == null and g.ahead != null);
                async_h.join();
                wait(&g);
                try std.testing.expect(g.ahead == null);
                try std.testing.expect(Recorder.tid != null and Recorder.tid.? != caller_tid);
                try std.testing.expectEqualSlices(i64, sync_ids[0..sync_count], Recorder.ids[0..Recorder.count]);
            }

            // Nested non-empty work returns without implicitly joining or synchronizing the outer owner.
            Recorder.count = 0;
            g.format = .nvfp4;
            var nested_gate = TestGate{};
            g.readers[0].gate = &nested_gate;
            g.readers[1].gate = &nested_gate;
            var outer_nested = warmAsync(&g, &tokens, 4, tokens.len);
            defer outer_nested.join();
            defer nested_gate.released.store(true, .release);
            while (!nested_gate.entered.load(.acquire)) std.Thread.yield() catch {};
            const outer_identity = g.ahead.?;
            var inner_nested = warmAsync(&g, &tokens, tokens.len - 2, tokens.len);
            try std.testing.expect(inner_nested.completion == null and g.ahead != null);
            try std.testing.expect(g.ahead.? == outer_identity);
            try std.testing.expect(!outer_identity.isJoined() and !nested_gate.released.load(.acquire));
            inner_nested.join();
            try std.testing.expect(g.ahead.? == outer_identity);
            nested_gate.released.store(true, .release);
            outer_nested.join();
            wait(&g);
            try std.testing.expectEqualSlices(i64, sync_ids[0..sync_count], Recorder.ids[0..Recorder.count]);
            Recorder.count = 0;

            if (comptime flashnext_geom.isQwen4Moe(S)) {
                // A synchronous lane owner still suppresses nested preparation without an active worker slot.
                g.prepared_rows = true;
                g.warm_async = false;
                var synchronous_owner = warmAsync(&g, &tokens, 4, tokens.len);
                try std.testing.expect(synchronous_owner.completion == null and g.ahead == null);
                var owner_scope = holdPreparedOwner(&g);
                defer owner_scope.deinit();
                try std.testing.expect(ownsPreparedOwner(&g));
                var other_g = g;
                var nested_owner_scope = holdPreparedOwner(&other_g);
                try std.testing.expect(!ownsPreparedOwner(&g) and ownsPreparedOwner(&other_g));
                nested_owner_scope.deinit();
                try std.testing.expect(ownsPreparedOwner(&g) and !ownsPreparedOwner(&other_g));
                var synchronous_nested = warmAsync(&g, &tokens, tokens.len - 2, tokens.len);
                try std.testing.expect(synchronous_nested.work == null and synchronous_nested.completion == null);
                synchronous_nested.join();
                owner_scope.deinit();
                try std.testing.expect(!ownsPreparedOwner(&g));
                var synchronous_rows = synchronous_owner.takeRows() orelse return error.MissingPreparedRows;
                defer synchronous_rows.deinit();
                try std.testing.expectEqualSlices(i64, sync_ids[0..sync_count], synchronous_rows.ids);
                g.warm_async = true;
            }

            // Teardown wait() joins an unjoined worker safely, and a later Ahead.join() stays idempotent.
            Recorder.count = 0;
            Recorder.tid = null;
            g.format = .nvfp4;
            var unjoined = warmAsync(&g, &tokens, 4, tokens.len);
            defer unjoined.join();
            try std.testing.expect(g.ahead != null);
            wait(&g);
            try std.testing.expect(g.ahead == null);
            try std.testing.expectEqualSlices(i64, sync_ids[0..sync_count], Recorder.ids[0..Recorder.count]);
            unjoined.join();
            try std.testing.expect(unjoined.completion == null and g.ahead == null);

            // ABA regression: an old Ahead remains usable after teardown and a replacement worker starts.
            Recorder.count = 0;
            var old = warmAsync(&g, &tokens, 4, tokens.len);
            defer old.join();
            const old_identity = old.completion.?;
            wait(&g);
            var replacement_gate = TestGate{};
            g.readers[0].gate = &replacement_gate;
            g.readers[1].gate = &replacement_gate;
            var replacement = warmAsync(&g, &tokens, 4, tokens.len);
            defer replacement.join();
            defer wait(&g);
            defer replacement_gate.released.store(true, .release);
            const replacement_identity = replacement.completion.?;
            while (!replacement_gate.entered.load(.acquire)) std.Thread.yield() catch {};
            try std.testing.expect(old_identity != replacement_identity);
            old.join();
            try std.testing.expect(g.ahead.? == replacement_identity);
            try std.testing.expect(!replacement_identity.isJoined());
            try std.testing.expect(!replacement_gate.released.load(.acquire));
            replacement_gate.released.store(true, .release);
            wait(&g);
            replacement.join();
            try std.testing.expect(g.ahead == null);
            g.readers[0].gate = null;
            g.readers[1].gate = null;

            // Unsupported format or out-of-range slices do not spawn and issue 0 hints.
            Recorder.count = 0;
            g.format = .mlx;
            var skip_mlx = warmAsync(&g, &tokens, 4, tokens.len);
            try std.testing.expect(skip_mlx.completion == null and g.ahead == null);
            skip_mlx.join();
            g.format = .nvfp4;
            for ([_][2]usize{ .{ 1, tokens.len }, .{ 4, tokens.len + 1 }, .{ tokens.len, tokens.len } }) |r| {
                var skip = warmAsync(&g, &tokens, r[0], r[1]);
                try std.testing.expect(skip.completion == null and g.ahead == null);
                skip.join();
            }
            try std.testing.expectEqual(@as(usize, 0), Recorder.count);
        }

        test "Qwen4 PLE read-ahead owns prepared rows, reuses prefixes, and falls back on allocation failure" {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return error.SkipZigTest;
            const Recorder = struct {
                var ids: [128]i64 = undefined;
                var count: usize = 0;
                start: i64,
                gate: ?*TestGate = null,
                pub fn hint(r: @This(), row: usize) void {
                    if (r.gate) |gate| gate.block();
                    ids[count] = r.start + @as(i64, @intCast(row));
                    count += 1;
                }
            };
            const ThreadQuota = struct {
                fn fail(_: anytype) error{ThreadQuotaExceeded}!std.Thread {
                    return error.ThreadQuotaExceeded;
                }
            };
            const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            const Fake = struct {
                hash: ple.Hash,
                gpa: std.mem.Allocator,
                io: std.Io,
                warm_ahead: bool = true,
                warm_async: bool = true,
                prepared_rows: bool = true,
                ahead_mutex: std.Io.Mutex = .init,
                ahead: ?*Completion = null,
                format: enum { nvfp4, mlx, fp8, nf4 } = .nvfp4,
                readers: [2]Recorder,
            };
            const make = struct {
                fn fake(h: ple.Hash, allocator: std.mem.Allocator) Fake {
                    return .{ .hash = h, .gpa = allocator, .io = std.testing.io, .readers = .{ .{ .start = h.starts[0] }, .{ .start = h.starts[1] } } };
                }
            }.fake;
            var tokens = [_]u32{ 99, 99, 7, 3, 9, 22, 4, 7, 9, 3 };
            const history = [_]i64{ 7, 3 };
            const expected_tokens = [_]u32{ 9, 22, 4, 7, 9, 3 };
            var g = make(hash, std.testing.allocator);
            Recorder.count = 0;
            var ahead = warmAsync(&g, &tokens, 4, tokens.len);
            defer ahead.join();
            var rows = ahead.takeRows() orelse return error.MissingPreparedRows;
            defer rows.deinit();
            wait(&g);
            try std.testing.expect(g.ahead == null);
            try std.testing.expect(ahead.takeRows() == null);
            ahead.join();
            try std.testing.expectEqualSlices(u32, &expected_tokens, rows.tokens);
            try std.testing.expect(rows.tokens.ptr != tokens[4..].ptr);
            try std.testing.expect(rows.matches(hash, &history, tokens[4..]));

            var expected_ids: [expected_tokens.len * 4]i64 = undefined;
            var hist = history;
            for (expected_tokens, 0..) |token, i| {
                try ple.lastIds(hash, &hist, token, expected_ids[i * hash.heads ..][0..hash.heads]);
                hist = .{ hist[1], token };
            }
            try std.testing.expectEqualSlices(i64, &expected_ids, rows.ids);
            try std.testing.expectEqualSlices(i64, &expected_ids, Recorder.ids[0..Recorder.count]);

            // A divergent candidate still reuses the longest prefix with matching hash identity and history.
            const Cache = @import("cuda_lane_ple_cache.zig").NS(S);
            var prefix_cache: Cache = .{};
            defer prefix_cache.deinit();
            prefix_cache.rows = .{
                .gpa = std.testing.allocator,
                .hash = hash,
                .tokens = try std.testing.allocator.dupe(u32, &expected_tokens),
                .ids = try std.testing.allocator.dupe(i64, &expected_ids),
            };
            @memcpy(prefix_cache.rows.?.history_before[0..history.len], &history);
            @memcpy(prefix_cache.rows.?.history_after[0..history.len], &hist);
            const divergent = [_]u32{ 99, 99, 7, 3, 9, 22, 55, 7, 8, 9 };
            Recorder.count = 0;
            var divergent_ahead = warmAsyncWithPrepared(&g, &divergent, 4, 9, prefix_cache.borrow());
            defer divergent_ahead.join();
            try std.testing.expectEqual(@as(usize, 2 * hash.heads), divergent_ahead.retained_ids);
            var seq_rows = prefix_cache.borrow();
            prefix_cache.finish(&seq_rows, &divergent_ahead, true);
            wait(&g);
            try std.testing.expectEqual(@as(usize, 3 * hash.heads), divergent_ahead.recomputed_ids);
            const divergent_tokens = [_]u32{ 9, 22, 55, 7, 8 };
            try std.testing.expect(prefix_cache.borrow().?.matches(hash, &history, &divergent_tokens));
            var divergent_ids: [divergent_tokens.len * 4]i64 = undefined;
            var divergent_history = history;
            for (divergent_tokens, 0..) |token, i| {
                try ple.lastIds(hash, &divergent_history, token, divergent_ids[i * hash.heads ..][0..hash.heads]);
                divergent_history = .{ divergent_history[1], token };
            }
            try std.testing.expectEqualSlices(i64, &divergent_ids, prefix_cache.borrow().?.ids);

            // Nested prepared work is a no-op under an outer owner and leaves its worker untouched.
            var nested_g = make(hash, std.testing.allocator);
            defer wait(&nested_g);
            Recorder.count = 0;
            var nested_gate = TestGate{};
            nested_g.readers[0].gate = &nested_gate;
            nested_g.readers[1].gate = &nested_gate;
            var outer_nested = warmAsync(&nested_g, &tokens, 4, tokens.len);
            defer outer_nested.join();
            defer nested_gate.released.store(true, .release);
            while (!nested_gate.entered.load(.acquire)) std.Thread.yield() catch {};
            const outer_identity = nested_g.ahead.?;
            var inner_nested = warmAsync(&nested_g, &tokens, 6, tokens.len);
            try std.testing.expect(inner_nested.completion == null and inner_nested.work == null);
            inner_nested.join();
            try std.testing.expect(nested_g.ahead.? == outer_identity and !outer_identity.isJoined());
            try std.testing.expect(!nested_gate.released.load(.acquire));
            nested_gate.released.store(true, .release);
            var outer_rows = outer_nested.takeRows() orelse return error.MissingPreparedRows;
            defer outer_rows.deinit();
            wait(&nested_g);
            try std.testing.expect(nested_g.ahead == null);
            try std.testing.expectEqualSlices(i64, &expected_ids, outer_rows.ids);
            try std.testing.expectEqualSlices(i64, &expected_ids, Recorder.ids[0..expected_ids.len]);

            const Counter = struct {
                var calls: usize = 0;
                fn count(h: ple.Hash, before: []const i64, token: i64, ids: []i64) !void {
                    calls += 1;
                    try ple.lastIds(h, before, token, ids);
                }
            };
            const Counted = @import("cuda_ple_history.zig").Module(ple.Hash, ple.max_n, Counter.count);
            const counted: Counted.PreparedRows = .{
                .gpa = std.testing.allocator,
                .hash = hash,
                .tokens = rows.tokens,
                .ids = rows.ids,
                .history_before = rows.history_before,
                .history_after = rows.history_after,
            };
            Counter.calls = 0;
            var hit = try Counted.prepareRows(std.testing.allocator, hash, &history, expected_tokens[0..1], &counted);
            defer hit.deinit();
            try std.testing.expectEqual(@as(usize, 0), Counter.calls);
            try std.testing.expectEqualSlices(i64, &.{ 3, 9 }, hit.history_after[0..2]);
            var miss = try Counted.prepareRows(std.testing.allocator, hash, &history, &expected_tokens, null);
            defer miss.deinit();
            try std.testing.expectEqual(expected_tokens.len, Counter.calls);
            try std.testing.expectEqualSlices(i64, rows.ids, miss.ids);

            // A thread-creation failure runs the same owned worker synchronously and still transfers rows.
            var spawn_failed_g = make(hash, std.testing.allocator);
            Recorder.count = 0;
            const spawn_plan = plan(&spawn_failed_g, &tokens, 4, tokens.len, null);
            const spawn_failed_worker = (try makeWorker(&spawn_failed_g, &tokens, 4, spawn_plan, null)) orelse return error.MissingWorker;
            var spawn_failed = startPrepared(spawn_failed_worker, ThreadQuota.fail);
            defer spawn_failed.join();
            var spawn_rows = spawn_failed.takeRows() orelse return error.MissingPreparedRows;
            defer spawn_rows.deinit();
            try std.testing.expect(spawn_failed_g.ahead == null);
            try std.testing.expectEqualSlices(i64, &expected_ids, spawn_rows.ids);
            try std.testing.expectEqualSlices(i64, &expected_ids, Recorder.ids[0..Recorder.count]);

            var prefix = try ple.prepareRows(std.testing.allocator, hash, &history, expected_tokens[0..2], &rows);
            defer prefix.deinit();
            try std.testing.expect(prefix.owned_ids == null);
            try std.testing.expectEqualSlices(i64, rows.ids[0 .. 2 * hash.heads], prefix.ids);

            // With reuse bypassed, warm-ahead emits the same ordered hints but transfers no row buffer.
            var reference = make(hash, std.testing.allocator);
            reference.prepared_rows = false;
            reference.warm_async = true;
            Recorder.count = 0;
            var no_reuse = warmAsync(&reference, &tokens, 4, tokens.len);
            defer no_reuse.join();
            try std.testing.expect(no_reuse.takeRows() == null);
            wait(&reference);
            try std.testing.expectEqualSlices(i64, &expected_ids, Recorder.ids[0..Recorder.count]);

            // A canceled serving step discards completed replacement work and keeps the prior lane window intact.
            var cache: Cache = .{};
            const cached_tokens = expected_tokens[0..4];
            cache.rows = .{
                .gpa = std.testing.allocator,
                .hash = hash,
                .tokens = try std.testing.allocator.dupe(u32, cached_tokens),
                .ids = try std.testing.allocator.alloc(i64, cached_tokens.len * hash.heads),
            };
            defer cache.deinit();
            var cache_history = history;
            if (cache.rows) |*cached| {
                @memcpy(cached.history_before[0..history.len], &history);
                for (cached_tokens, 0..) |token, i| {
                    try ple.lastIds(hash, &cache_history, token, cached.ids[i * hash.heads ..][0..hash.heads]);
                    cache_history = .{ cache_history[1], token };
                }
                @memcpy(cached.history_after[0..history.len], &cache_history);
            }
            const cached_ids = try std.testing.allocator.dupe(i64, cache.rows.?.ids);
            defer std.testing.allocator.free(cached_ids);
            const extended = [_]u32{ 7, 3, 9, 22, 4, 7, 55, 66 };
            var cancel_g = make(hash, std.testing.allocator);
            var cancel_gate = TestGate{};
            cancel_g.readers[0].gate = &cancel_gate;
            cancel_g.readers[1].gate = &cancel_gate;
            Recorder.count = 0;
            var canceled_step = warmAsyncWithPrepared(&cancel_g, &extended, 2, extended.len, cache.borrow());
            defer canceled_step.join();
            defer wait(&cancel_g);
            defer cancel_gate.released.store(true, .release);
            while (!cancel_gate.entered.load(.acquire)) std.Thread.yield() catch {};
            var sequence_rows = cache.borrow();
            cancel_gate.released.store(true, .release);
            wait(&cancel_g);
            cache.finish(&sequence_rows, &canceled_step, false);
            wait(&cancel_g);
            try std.testing.expect(sequence_rows == null and cancel_g.ahead == null);
            try std.testing.expect(canceled_step.work == null and canceled_step.completed_ids == canceled_step.planned_ids);
            try std.testing.expectEqual((extended.len - 2 - cached_tokens.len) * hash.heads, canceled_step.discarded_ids);
            try std.testing.expect(cache.borrow().?.matches(hash, &history, cached_tokens));
            try std.testing.expectEqualSlices(i64, cached_ids, cache.borrow().?.ids);
            cancel_g.readers[0].gate = null;
            cancel_g.readers[1].gate = null;

            // Cancellation joins the real worker and discards its result exactly once.
            Recorder.count = 0;
            g.warm_async = true;
            var canceled = warmAsync(&g, &tokens, 4, tokens.len);
            canceled.join();
            canceled.join();
            wait(&g);
            try std.testing.expect(g.ahead == null and canceled.takeRows() == null);
            try std.testing.expectEqualSlices(i64, &expected_ids, Recorder.ids[0..Recorder.count]);

            // The cache owns its exact comparison tokens, even if the caller's prompt storage changes.
            tokens[4] = 88;
            try std.testing.expectEqualSlices(u32, &expected_tokens, rows.tokens);

            // Fail each allocation in turn. The async reference worker must still hint every row.
            for (0..3) |fail_index| {
                var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
                var failed_g = make(hash, failing.allocator());
                Recorder.count = 0;
                var failed = warmAsync(&failed_g, &tokens, 4, tokens.len);
                defer failed.join();
                try std.testing.expect(failed.takeRows() == null);
                try std.testing.expectEqual(@as(usize, (tokens.len - 4) * hash.heads), failed.planned_ids);
                try std.testing.expectEqual(@as(usize, 0), failed.attempted_ids);
                try std.testing.expectEqual(@as(usize, 0), failed.completed_ids);
                try std.testing.expectEqual(@as(usize, 0), failed.discarded_ids);
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
                try std.testing.expectEqual(@as(usize, expected_tokens.len * hash.heads), Recorder.count);
                wait(&failed_g);
                try std.testing.expect(failed_g.ahead == null);
            }
        }

        test "PLE table warm-up: no read-ahead thread unless TF_FLASHNEXT_TABLE_WARM=1" {
            if (try @import("sys").environment.read(bool, "TF_FLASHNEXT_TABLE_WARM", false)) return error.SkipZigTest;
            const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
            var g: ple.Ngram = .{ .gpa = std.testing.allocator, .io = std.testing.io, .hash = hash, .scale = 1 };
            g.warm();
            try std.testing.expect(g.warmer == null);
        }
    };
}
