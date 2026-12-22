const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Synthetic mapped shards exercise the production gather, threading and chunk-history boundaries.
        const std = @import("std");
        const core = @import("core");
        const ple = @import("cuda_ple.zig").NS(S);
        const a = std.testing.allocator;
        const io = std.testing.io;
        const base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";

        fn exactGather(g: *ple.Ngram, history: *[1]i64, tokens: []const u32, prepared: ?*const ple.PreparedRows) !void {
            if (tokens.len > 16) return error.UnexpectedTensor;
            var expected_history = history.*;
            var actual_history = history.*;
            var expected: [16 * 32]u16 = undefined;
            var actual: [16 * 32]u16 = undefined;
            var expected_sums: [16]f32 = undefined;
            var actual_sums: [16]f32 = undefined;
            try g.rows(&expected_history, tokens, expected[0 .. tokens.len * 32], expected_sums[0..tokens.len]);
            try g.rowsPrepared(&actual_history, tokens, actual[0 .. tokens.len * 32], actual_sums[0..tokens.len], prepared);
            try std.testing.expectEqualSlices(u16, expected[0 .. tokens.len * 32], actual[0 .. tokens.len * 32]);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_sums[0..tokens.len]), std.mem.sliceAsBytes(actual_sums[0..tokens.len]));
            try std.testing.expectEqualSlices(i64, &expected_history, &actual_history);
            history.* = actual_history;
        }

        fn fixture(dir: std.Io.Dir, include_scale: bool) !void {
            const config =
                \\{"text_config":{"num_hidden_layers":2,"hidden_size":32,"vocab_size":100,"ple_layer_ids":[2],
                \\ "ngram_size":2,"heads_per_ngram":2,"ngram_vocab_size_base":13,"make_ngram_vocab_size_divisible_by":2,
                \\ "split_ngram_parts":2,"ple_embed_dim":32,"eos_token_id":99}}
            ;
            try dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
            const h = try ple.Hash.init(.{ .vocab = 100, .ngram = 2, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 32, .ple_index = 0 });
            var header: std.Io.Writer.Allocating = .init(a);
            defer header.deinit();
            var index: std.Io.Writer.Allocating = .init(a);
            defer index.deinit();
            var data: std.ArrayList(u8) = .empty;
            defer data.deinit(a);
            try header.writer.writeByte('{');
            try index.writer.writeAll("{\"weight_map\":{");
            for (0..2) |shard| {
                const rows: usize = @intCast(h.starts[shard + 1] - h.starts[shard]);
                for ([_][]const u8{ "weight", "weight_scale" }, 0..) |part, component| {
                    const cols: usize = if (component == 0) 8 else 1;
                    const dtype = if (component == 0) "U8" else "F8_E4M3";
                    const begin = data.items.len;
                    for (0..rows) |row| {
                        const id: usize = @intCast(h.starts[shard] + @as(i64, @intCast(row)));
                        const code: u8 = if (component == 0) @intCast(id % 16 + ((id + 3) % 16) * 16) else 0x38;
                        try data.appendNTimes(a, code, cols);
                    }
                    if (begin > 0) {
                        try header.writer.writeByte(',');
                        try index.writer.writeByte(',');
                    }
                    try header.writer.print("\"{s}.shard_{d}.{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ base, shard, part, dtype, rows, cols, begin, data.items.len });
                    try index.writer.print("\"{s}.shard_{d}.{s}\":\"table.safetensors\"", .{ base, shard, part });
                }
            }
            if (include_scale) {
                const begin = data.items.len;
                const bytes = std.mem.toBytes(@as(u32, @bitCast(@as(f32, 0.375))));
                try data.appendSlice(a, &bytes);
                try header.writer.print(",\"{s}.weight_scale_2\":{{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[{d},{d}]}}", .{ base, begin, data.items.len });
                try index.writer.print(",\"{s}.weight_scale_2\":\"table.safetensors\"", .{base});
            }
            try header.writer.writeByte('}');
            try index.writer.writeAll("}}");
            var image: std.Io.Writer.Allocating = .init(a);
            defer image.deinit();
            const size = std.mem.toBytes(std.mem.nativeToLittle(u64, header.written().len));
            try image.writer.writeAll(&size);
            try image.writer.writeAll(header.written());
            try image.writer.writeAll(data.items);
            try dir.writeFile(io, .{ .sub_path = "table.safetensors", .data = image.written() });
            try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
        }

        test "PLE prepared gather preserves mapped bytes, sums and resumed history" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir, true);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            var g = try ple.Ngram.init(a, io, path);
            defer g.deinit();
            g.warm_ahead = true;
            g.prepared_rows = true;
            const tokens = [_]u32{ 9, 3, 99, 7, 8, 7, 8, 99, 3, 7, 8 };
            for ([_]bool{ false, true }) |async_hints| {
                g.warm_async = async_hints;
                var ahead = g.warmAsync(&tokens, 2, tokens.len);
                defer ahead.join();
                if (comptime !flashnext_geom.isQwen4Moe(S)) {
                    try std.testing.expect(ahead.takeRows() == null);
                    continue;
                }
                var prepared = ahead.takeRows() orelse return error.MissingPreparedRows;
                defer prepared.deinit();
                var stalled_history = [_]i64{tokens[1]};
                var damaged: [32]u16 = undefined;
                var damaged_sum: [1]f32 = undefined;
                const correct = prepared.ids[0];
                prepared.ids[0] = -1;
                try std.testing.expectError(error.UnexpectedTensor, g.rowsPrepared(&stalled_history, tokens[2..3], &damaged, &damaged_sum, &prepared));
                try std.testing.expectEqualSlices(i64, &.{tokens[1]}, &stalled_history);
                prepared.ids[0] = correct;
                for ([_]usize{ 1, 4, tokens.len - 2 }) |n| {
                    const window = tokens[2..][0..n];
                    var expected: [tokens.len * 32]u16 = undefined;
                    var actual: [tokens.len * 32]u16 = undefined;
                    var sums: [tokens.len]f32 = undefined;
                    var got_sums: [tokens.len]f32 = undefined;
                    var history = [_]i64{tokens[1]};
                    var resumed = history;
                    try g.rows(&history, window, expected[0 .. n * 32], sums[0..n]);
                    try g.rowsPrepared(&resumed, window, actual[0 .. n * 32], got_sums[0..n], &prepared);
                    try std.testing.expectEqualSlices(u16, expected[0 .. n * 32], actual[0 .. n * 32]);
                    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(sums[0..n]), std.mem.sliceAsBytes(got_sums[0..n]));
                    try std.testing.expectEqualSlices(i64, &history, &resumed);
                    if (n == 1) {
                        // A valid but wrong row ID must change the mapped staged bytes.
                        var alternate: [2]i64 = undefined;
                        const different = for (0..100) |token| {
                            try ple.lastIds(g.hash, &.{tokens[1]}, @intCast(token), &alternate);
                            if (@mod(alternate[0], 16) != @mod(prepared.ids[0], 16)) break alternate[0];
                        } else return error.NoDifferentPleRow;
                        const original = prepared.ids[0];
                        prepared.ids[0] = different;
                        defer prepared.ids[0] = original;
                        resumed = .{tokens[1]};
                        try g.rowsPrepared(&resumed, window, actual[0..32], got_sums[0..1], &prepared);
                        try std.testing.expect(!std.mem.eql(u16, expected[0..32], actual[0..32]));
                    }
                }
            }
        }

        test "serving PLE lane steps retain suffixes across failures, interruption, restore and lane reuse" {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return error.SkipZigTest;
            const Cache = @import("cuda_lane_ple_cache.zig").NS(S);
            const Chunk = @import("cuda_chunk.zig").NS(S);
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir, true);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            var g = try ple.Ngram.init(a, io, path);
            defer g.deinit();
            g.warm_ahead = true;
            g.warm_async = true;
            g.prepared_rows = true;

            const ScheduleLane = struct { filled: ?usize };
            var schedule: std.AutoHashMapUnmanaged(u32, ScheduleLane) = .empty;
            defer schedule.deinit(a);
            try schedule.put(a, 0, .{ .filled = 0 });
            const solo_rows = Chunk.passRows(&schedule, 0, 4, 2);
            try std.testing.expectEqual(@as(usize, 4), solo_rows);
            try schedule.put(a, 1, .{ .filled = null });
            const busy_rows = Chunk.passRows(&schedule, 0, 4, 2);
            try std.testing.expectEqual(@as(usize, 2), busy_rows);
            schedule.getPtr(1).?.filled = 3072;
            try std.testing.expectEqual(solo_rows, Chunk.passRows(&schedule, 0, 4, 2));

            const tokens_a = [_]u32{ 9, 3, 99, 7, 8, 7, 8, 99, 3, 7, 8, 4, 6, 2, 5, 1 };
            const tokens_b = [_]u32{ 5, 2, 11, 8, 4, 6, 12, 3, 9, 1, 7, 10 };
            const tokens_next = [_]u32{ 8, 6, 22, 4, 9, 3, 7, 1 };
            var lane_a: Cache = .{};
            defer lane_a.deinit();
            var lane_b: Cache = .{};
            defer lane_b.deinit();
            var seq_rows: ?*const ple.PreparedRows = null;

            var initial = g.warmAsyncWithPrepared(&tokens_a, 2, 9, null);
            defer initial.join();
            lane_a.finish(&seq_rows, &initial, true);
            try std.testing.expectEqualSlices(u32, tokens_a[2..9], lane_a.borrow().?.tokens);

            // A planted bad row makes the real mapped gather fail without advancing history or cache.
            var history_a = [_]i64{tokens_a[1]};
            var failed_step = try lane_a.beginStep(g.hash, &history_a, tokens_a[2 .. 2 + solo_rows]);
            var failed_ahead = g.warmAsyncWithPrepared(&tokens_a, 2 + solo_rows, 2 + 2 * solo_rows, failed_step.aheadRows());
            defer failed_ahead.join();
            seq_rows = failed_step.gatherRows();
            const original_id = lane_a.rows.?.ids[0];
            lane_a.rows.?.ids[0] = -1;
            var failed_emb: [4 * 32]u16 = undefined;
            var failed_sums: [4]f32 = undefined;
            try std.testing.expectError(error.UnexpectedTensor, g.rowsPrepared(&history_a, tokens_a[2 .. 2 + solo_rows], &failed_emb, &failed_sums, failed_step.gatherRows()));
            try std.testing.expectEqual(@as(i64, tokens_a[1]), history_a[0]);
            lane_a.rows.?.ids[0] = original_id;
            lane_a.finish(&seq_rows, &failed_ahead, false);
            try std.testing.expectEqual(@as(usize, 0), lane_a.borrow().?.offset);

            // A solo-width chunk consumes four cached rows and extends the next window by one new row.
            const cached_id_storage = lane_a.borrow().?.id_storage.?.ptr;
            const cached_token_storage = lane_a.borrow().?.token_storage.?.ptr;
            var first_step = try lane_a.beginStep(g.hash, &history_a, tokens_a[2 .. 2 + solo_rows]);
            var first_ahead = g.warmAsyncWithPrepared(&tokens_a, 2 + solo_rows, 2 + 2 * solo_rows, first_step.aheadRows());
            defer first_ahead.join();
            try std.testing.expectEqual(@as(usize, 3 * g.hash.heads), first_ahead.retained_ids);
            seq_rows = first_step.gatherRows();
            try exactGather(&g, &history_a, tokens_a[2 .. 2 + solo_rows], first_step.gatherRows());
            try first_step.commit();
            lane_a.finish(&seq_rows, &first_ahead, true);
            try std.testing.expectEqual(@as(usize, g.hash.heads), first_ahead.planned_ids);
            try std.testing.expectEqual(@as(usize, g.hash.heads), first_ahead.attempted_ids);
            try std.testing.expectEqual(@as(usize, g.hash.heads), first_ahead.completed_ids);
            try std.testing.expectEqual(first_ahead.completed_ids, first_ahead.recomputed_ids);
            try std.testing.expectEqual(@as(usize, 4 * g.hash.heads), first_ahead.retained_ids + first_ahead.completed_ids);
            try std.testing.expectEqualSlices(u32, tokens_a[6..10], lane_a.borrow().?.remainingTokens());
            try std.testing.expectEqual(cached_id_storage, lane_a.borrow().?.id_storage.?.ptr);
            try std.testing.expectEqual(cached_token_storage, lane_a.borrow().?.token_storage.?.ptr);
            const solo_history = [_]i64{@intCast(tokens_a[5])};
            const expected_solo_ids = try a.alloc(i64, 4 * g.hash.heads);
            defer a.free(expected_solo_ids);
            var solo_after: [ple.max_n]i64 = undefined;
            try ple.hashRows(g.hash, &solo_history, tokens_a[6..10], expected_solo_ids, solo_after[0 .. g.hash.n - 1]);
            try std.testing.expectEqualSlices(i64, expected_solo_ids, lane_a.borrow().?.ids);

            // A busy-width chunk after the solo pass keeps its prepared suffix if the lane is interrupted.
            var interrupted_step = try lane_a.beginStep(g.hash, &history_a, tokens_a[6 .. 6 + busy_rows]);
            var interrupted_ahead = g.warmAsyncWithPrepared(&tokens_a, 6 + busy_rows, 6 + 2 * busy_rows, interrupted_step.aheadRows());
            defer interrupted_ahead.join();
            try std.testing.expectEqual(@as(usize, 2 * g.hash.heads), interrupted_ahead.retained_ids);
            try std.testing.expectEqual(@as(usize, 0), interrupted_ahead.recomputed_ids);
            seq_rows = interrupted_step.gatherRows();
            lane_a.finish(&seq_rows, &interrupted_ahead, false);
            try std.testing.expectEqual(@as(usize, 0), lane_a.borrow().?.offset);
            try std.testing.expectEqualSlices(u32, tokens_a[6..10], lane_a.borrow().?.remainingTokens());

            // Retry the busy pass, then a solo pass reuses the shorter prefix and hashes only its missing rows.
            var second_step = try lane_a.beginStep(g.hash, &history_a, tokens_a[6 .. 6 + busy_rows]);
            var second_ahead = g.warmAsyncWithPrepared(&tokens_a, 6 + busy_rows, 6 + 2 * busy_rows, second_step.aheadRows());
            defer second_ahead.join();
            try std.testing.expectEqual(@as(usize, 2 * g.hash.heads), second_ahead.retained_ids);
            try std.testing.expectEqual(@as(usize, 0), second_ahead.recomputed_ids);
            try std.testing.expectEqual(@as(usize, 0), second_ahead.discarded_ids);
            seq_rows = second_step.gatherRows();
            try exactGather(&g, &history_a, tokens_a[6 .. 6 + busy_rows], second_step.gatherRows());
            try second_step.commit();
            lane_a.finish(&seq_rows, &second_ahead, true);
            try std.testing.expectEqualSlices(u32, tokens_a[8..10], lane_a.borrow().?.tokens);
            try std.testing.expectEqualSlices(u32, tokens_a[8..10], lane_a.borrow().?.remainingTokens());
            try std.testing.expectEqual(@as(usize, 0), lane_a.borrow().?.offset);
            const extension_history = [_]i64{@intCast(tokens_a[7])};
            const expected_extension_ids = try a.alloc(i64, 2 * g.hash.heads);
            defer a.free(expected_extension_ids);
            var extension_after: [ple.max_n]i64 = undefined;
            try ple.hashRows(g.hash, &extension_history, tokens_a[8..10], expected_extension_ids, extension_after[0 .. g.hash.n - 1]);
            try std.testing.expectEqualSlices(i64, expected_extension_ids, lane_a.borrow().?.ids);

            // A solo-width prefix restore reuses the short prepared prefix and hashes only the rest of the chunk.
            var restored_history = history_a;
            var wrong_restored_history = restored_history;
            wrong_restored_history[0] -= 1;
            var wrong_restore_step = try lane_a.beginStep(g.hash, &wrong_restored_history, tokens_a[8 .. 8 + solo_rows]);
            try std.testing.expect(wrong_restore_step.gatherRows() == null);
            try exactGather(&g, &wrong_restored_history, tokens_a[8 .. 8 + solo_rows], wrong_restore_step.gatherRows());
            try wrong_restore_step.commit();
            var restored_step = try lane_a.beginStep(g.hash, &restored_history, tokens_a[8 .. 8 + solo_rows]);
            try std.testing.expect(restored_step.gatherRows() != null);
            try std.testing.expectEqual(@as(usize, 2), restored_step.count);
            var mixed_rows = try ple.prepareRows(a, g.hash, &restored_history, tokens_a[8 .. 8 + solo_rows], restored_step.gatherRows());
            defer mixed_rows.deinit();
            try std.testing.expectEqual(@as(usize, 2 * g.hash.heads), mixed_rows.reused_ids);
            try std.testing.expectEqual(@as(usize, 2 * g.hash.heads), mixed_rows.hashed_ids);
            var restore_ahead = g.warmAsyncWithPrepared(&tokens_a, 8 + solo_rows, 8 + 2 * solo_rows, restored_step.aheadRows());
            defer restore_ahead.join();
            try std.testing.expectEqual(@as(usize, 0), restore_ahead.retained_ids);
            seq_rows = restored_step.gatherRows();
            try exactGather(&g, &restored_history, tokens_a[8 .. 8 + solo_rows], restored_step.gatherRows());
            try restored_step.commit();
            lane_a.finish(&seq_rows, &restore_ahead, true);
            try std.testing.expectEqual(@as(usize, 4 * g.hash.heads), restore_ahead.recomputed_ids);
            try std.testing.expectEqual(@as(usize, 4 * g.hash.heads), restore_ahead.completed_ids);
            try std.testing.expectEqualSlices(u32, tokens_a[12..16], lane_a.borrow().?.tokens);

            // Two active lane caches can alternate gathers without sharing rows or history.
            var other_initial = g.warmAsyncWithPrepared(&tokens_b, 2, 7, null);
            defer other_initial.join();
            lane_b.finish(&seq_rows, &other_initial, true);
            try std.testing.expect(lane_a.borrow().? != lane_b.borrow().?);
            var history_b = [_]i64{tokens_b[1]};
            var lane_a_step = try lane_a.beginStep(g.hash, &restored_history, tokens_a[12..13]);
            var lane_b_step = try lane_b.beginStep(g.hash, &history_b, tokens_b[2..4]);
            var lane_a_ahead = g.warmAsyncWithPrepared(&tokens_a, 13, tokens_a.len, lane_a_step.aheadRows());
            defer lane_a_ahead.join();
            var lane_b_ahead = g.warmAsyncWithPrepared(&tokens_b, 4, 7, lane_b_step.aheadRows());
            defer lane_b_ahead.join();
            try exactGather(&g, &restored_history, tokens_a[12..13], lane_a_step.gatherRows());
            try exactGather(&g, &history_b, tokens_b[2..4], lane_b_step.gatherRows());
            seq_rows = lane_a_step.gatherRows();
            try lane_a_step.commit();
            lane_a.finish(&seq_rows, &lane_a_ahead, true);
            seq_rows = lane_b_step.gatherRows();
            try lane_b_step.commit();
            lane_b.finish(&seq_rows, &lane_b_ahead, true);

            // Lane removal frees its cache; the next request starts with no inherited history or IDs.
            lane_b.deinit();
            try std.testing.expect(lane_b.borrow() == null);
            var next_ahead = g.warmAsyncWithPrepared(&tokens_next, 2, 6, lane_b.borrow());
            defer next_ahead.join();
            lane_b.finish(&seq_rows, &next_ahead, true);
            try std.testing.expectEqualSlices(u32, tokens_next[2..6], lane_b.borrow().?.tokens);
            const old_history_b = [_]i64{@intCast(tokens_b[1])};
            var next_history = [_]i64{@intCast(tokens_next[1])};
            try std.testing.expect(!lane_b.borrow().?.matches(g.hash, &old_history_b, tokens_next[2..3]));
            var next_step = try lane_b.beginStep(g.hash, &next_history, tokens_next[2..4]);
            try std.testing.expect(next_step.gatherRows() != null);
            try exactGather(&g, &next_history, tokens_next[2..4], next_step.gatherRows());
            try next_step.commit();

            // Ngram teardown owns and joins its active worker before closing mapped readers.
            var teardown = try ple.Ngram.init(a, io, path);
            var teardown_open = true;
            defer if (teardown_open) teardown.deinit();
            teardown.warm_ahead = true;
            teardown.warm_async = true;
            teardown.prepared_rows = true;
            var teardown_ahead = teardown.warmAsyncWithPrepared(&tokens_next, 2, 6, null);
            defer teardown_ahead.join();
            try std.testing.expect(teardown.ahead != null);
            teardown.deinit();
            teardown_open = false;
            teardown_ahead.join();
            try std.testing.expect(teardown_ahead.completion == null);
        }

        test "NVFP4 mapped PLE rows equal token decode across prompt chunks and threaded gathers" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir, true);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            var g = try ple.Ngram.init(a, io, path);
            defer g.deinit();
            try std.testing.expectEqual(@as(usize, 1), g.files.items.len);
            var tokens: [64]u32 = undefined;
            for (&tokens, 0..) |*v, i| v.* = @intCast((i * 7) % 100);
            var full: [64 * 32]u16 = undefined;
            var xs_full: [64]f32 = undefined;
            var history = [_]i64{99};
            try g.rows(&history, &tokens, &full, &xs_full);
            var chunked: [64 * 32]u16 = undefined;
            var xs_chunked: [64]f32 = undefined;
            var chunk_hist = [_]i64{99};
            try g.rows(&chunk_hist, tokens[0..17], chunked[0 .. 17 * 32], xs_chunked[0..17]);
            try g.rows(&chunk_hist, tokens[17..], chunked[17 * 32 ..], xs_chunked[17..]);
            try std.testing.expectEqualSlices(u16, &full, &chunked);
            try std.testing.expectEqualSlices(f32, &xs_full, &xs_chunked);
            var single_hist = [_]i64{99};
            const values = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
            for (tokens, 0..) |token, row| {
                var ids: [2]i64 = undefined;
                try ple.lastIds(g.hash, &single_hist, token, &ids);
                var one: [32]u16 = undefined;
                var xs: [1]f32 = undefined;
                try g.rows(&single_hist, &.{token}, &one, &xs);
                try std.testing.expectEqualSlices(u16, full[row * 32 ..][0..32], &one);
                for (ids, 0..) |id, head| for (0..16) |col| {
                    const code: usize = @intCast(@mod(id + @as(i64, if (col % 2 == 0) 0 else 3), 16));
                    const v = values[code % 8] * @as(f32, if (code < 8) 1 else -1) * 0.375;
                    try std.testing.expectEqual(core.quant.convert.bf16(v), one[head * 16 + col]);
                };
            }
            try std.testing.expectEqualSlices(i64, &history, &single_hist);
            try std.testing.expectEqualSlices(i64, &history, &chunk_hist);
        }

        test "NVFP4 PLE requires its global table scale" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir, false);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            try std.testing.expectError(error.MissingTensor, ple.Ngram.init(a, io, path));
        }

        test "PLE gather: NVFP4 pool and caller preserve every output byte at partition edges" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir, true);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            var g = try ple.Ngram.init(a, io, path);
            defer g.deinit();
            var tokens: [513]u32 = undefined;
            for (&tokens, 0..) |*v, i| v.* = @intCast((i * 11 + 3) % 100);
            var expected: [513 * 32]u16 = undefined;
            var actual: [513 * 32]u16 = undefined;
            var want_xs: [513]f32 = undefined;
            var got_xs: [513]f32 = undefined;
            for ([_]usize{ 0, 1, 3, 4, 5, 16, 17, 63, 64, 129, 513 }) |n| {
                var want_history = [_]i64{99};
                var got_history = want_history;
                {
                    const parked = g.pool;
                    g.pool = null;
                    defer g.pool = parked;
                    try g.rows(&want_history, tokens[0..n], expected[0 .. n * 32], want_xs[0..n]);
                }
                @memset(&actual, 0xdead);
                try g.rows(&got_history, tokens[0..n], actual[0 .. n * 32], got_xs[0..n]);
                try std.testing.expectEqualSlices(u16, expected[0 .. n * 32], actual[0 .. n * 32]);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_xs[0..n]), std.mem.sliceAsBytes(got_xs[0..n]));
                try std.testing.expectEqualSlices(i64, &want_history, &got_history);
                for (actual[n * 32 ..]) |v| try std.testing.expectEqual(@as(u16, 0xdead), v);
            }
        }

        test "PLE positional reads: mapped bytes, pool callers and short reads preserve history and destination" {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try fixture(tmp.dir, true);
            const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer a.free(path);
            var g = try ple.Ngram.init(a, io, path);
            defer g.deinit();
            const tokens = [_]u32{ 7, 7, 12, 7, 3, 9, 12, 7, 1 };
            var want: [tokens.len * 32]u16 = undefined;
            var got: [tokens.len * 32]u16 = undefined;
            var want_xs: [tokens.len]f32 = undefined;
            var got_xs: [tokens.len]f32 = undefined;
            var first = [_]i64{99};
            var second = first;
            g.read_mode = .mmap;
            try g.rows(&first, &tokens, &want, &want_xs);
            g.read_mode = .pread;
            try g.rows(&second, tokens[0..3], got[0 .. 3 * 32], got_xs[0..3]);
            try g.rows(&second, tokens[3..], got[3 * 32 ..], got_xs[3..]);
            try std.testing.expectEqualSlices(u16, &want, &got);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_xs), std.mem.sliceAsBytes(&got_xs));
            try std.testing.expectEqualSlices(i64, &first, &second);
            const before = second;
            for (g.readers[0..g.hash.shards]) |*reader| reader.codes_at = 1 << 60;
            @memset(&got, 0xbeef);
            try std.testing.expectError(error.PleShortRead, g.rows(&second, &tokens, &got, &got_xs));
            try std.testing.expectEqualSlices(i64, &before, &second);
            for (got) |v| try std.testing.expectEqual(@as(u16, 0xbeef), v);
        }
    };
}
