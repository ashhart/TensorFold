const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next CUDA penalties without GPU: staging, shared/host rows, drafts, rollback, switch.
        const std = @import("std");
        const lanes = @import("lanes");
        const pens = @import("cuda_penalties.zig").NS(S);
        const be = lanes.backend;
        const Entries = lanes.penalty_rows.Entries;
        const lower = lanes.penalty_rows.lower;
        const t = std.testing;
        const V: usize = 64; // a small vocabulary for the host rows

        fn fake(context: []const u32, prompt_len: usize, p: lanes.Penalties) lanes.Stream {
            var s: lanes.Stream = undefined;
            s.context = .fromOwnedSlice(@constCast(context));
            s.prompt_len = prompt_len;
            s.penalties = p;
            s.sampling = null;
            return s;
        }

        /// Segment i's (row, token, amount bits) triples, sorted, read back from the staged upload bytes.
        fn segmentTriples(gpa: std.mem.Allocator, r: *const pens.Rows, i: usize) ![]u96 {
            const seg = r.segments.items[i];
            const b = r.bytes.items[seg.at..][0 .. seg.n * 12];
            var out = try gpa.alloc(u96, seg.n);
            for (0..seg.n) |k| {
                const row = std.mem.readInt(u32, b[4 * k ..][0..4], .little);
                const tok = std.mem.readInt(u32, b[4 * seg.n + 4 * k ..][0..4], .little);
                const sub = std.mem.readInt(u32, b[8 * seg.n + 4 * k ..][0..4], .little);
                out[k] = @as(u96, row) << 64 | @as(u96, tok) << 32 | sub;
            }
            std.mem.sort(u96, out, {}, std.sort.asc(u96));
            return out;
        }

        fn entryTriples(gpa: std.mem.Allocator, e: *const Entries, row_shift: u32) ![]u96 {
            var out = try gpa.alloc(u96, e.len());
            for (e.rows.items, e.toks.items, e.subs.items, 0..) |r, tok, s, k| out[k] = @as(u96, r + row_shift) << 64 | @as(u96, tok) << 32 | @as(u32, @bitCast(s));
            std.mem.sort(u96, out, {}, std.sort.asc(u96));
            return out;
        }

        test "flashnext cuda penalties: zero penalties stage nothing, so a round runs no launch and no copy" {
            const gpa = t.allocator;
            var a = fake(&.{ 1, 2, 3 }, 1, .{});
            var b = fake(&.{ 1, 2, 3 }, 1, .{ .presence = 0, .frequency = 0 });
            const wins = [_]be.Window{
                .{ .stream = &a, .pending = 3, .held = 0, .tokens = &.{ 4, 5 }, .parents = null, .positions = &.{ 3, 4, 5 } },
                .{ .stream = &b, .pending = 3, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{3} },
            };
            try t.expect(!pens.anyActive(&wins, null));
            try t.expect(!pens.anyActive(&wins, &.{ 0, 1 }));
            var r: pens.Rows = .{};
            defer r.deinit(gpa);
            var copies: [4]pens.Copy = undefined;
            for ([_]?u64{ null, 0x9000 }) |shared| {
                const n = try pens.stageRound(&r, gpa, &wins, &.{ 0, 1 }, &.{ 0x1000, 0x2000 }, shared, V, &copies);
                try t.expectEqual(@as(usize, 0), n);
                try t.expectEqual(@as(usize, 0), r.segments.items.len);
                try t.expectEqual(@as(usize, 0), r.bytes.items.len);
            }
            // a host row is left as main's
            var row: [V]u16 = @splat(0x3f80);
            const before = row;
            try pens.lowerWindowRow(gpa, wins[1], &row);
            try pens.lowerFirstRow(gpa, &a, 3, &row);
            try t.expectEqualSlices(u16, &before, &row);
        }

        test "flashnext cuda penalties: lone windows edit their own scores from row 0, one launch each" {
            const gpa = t.allocator;
            const p: lanes.Penalties = .{ .presence = 1.5, .frequency = 0.25 };
            var a = fake(&.{ 9, 5, 7, 5 }, 1, p); // reply 5 7, pending 5 at cache_len 3
            var b = fake(&.{ 9, 9 }, 1, .{}); // unpenalized: skipped
            var c = fake(&.{ 8, 2, 2 }, 1, .{ .frequency = 1 }); // reply 2, pending 2 at cache_len 2
            const wins = [_]be.Window{
                .{ .stream = &a, .pending = 5, .held = 0, .tokens = &.{ 7, 3 }, .parents = null, .positions = &.{ 4, 5, 6 } },
                .{ .stream = &b, .pending = 9, .held = 0, .tokens = &.{1}, .parents = null, .positions = &.{ 2, 3 } },
                .{ .stream = &c, .pending = 2, .held = 0, .tokens = &.{2}, .parents = null, .positions = &.{ 3, 4 } },
            };
            var r: pens.Rows = .{};
            defer r.deinit(gpa);
            var copies: [4]pens.Copy = undefined;
            const n = try pens.stageRound(&r, gpa, &wins, &.{ 0, 1, 2 }, &.{ 0x1000, 0x2000, 0x3000 }, null, V, &copies);
            try t.expectEqual(@as(usize, 0), n);
            try t.expectEqual(@as(usize, 2), r.segments.items.len);
            try t.expectEqual(@as(u64, 0x1000), r.segments.items[0].logits);
            try t.expectEqual(@as(u64, 0x3000), r.segments.items[1].logits);
            for ([_]usize{ 0, 2 }, 0..) |wi, si| {
                var want: Entries = .{};
                defer want.deinit(gpa);
                try want.stageWindow(gpa, wins[wi], wins[wi].tokens, 0);
                const w = try entryTriples(gpa, &want, 0);
                defer gpa.free(w);
                const got = try segmentTriples(gpa, &r, si);
                defer gpa.free(got);
                try t.expect(w.len > 0);
                try t.expectEqualSlices(u96, w, got);
            }
        }

        test "flashnext cuda penalties: a shared pass edits its rows at each window's offset and copies them back" {
            const gpa = t.allocator;
            const p: lanes.Penalties = .{ .presence = 0.5 };
            var a = fake(&.{ 4, 6, 6 }, 1, p); // reply 6, pending 6
            var b = fake(&.{ 4, 1, 1 }, 1, .{});
            var c = fake(&.{ 4, 3, 2 }, 2, .{ .frequency = 2 }); // reply 2 is the pending token at cache_len 2
            const wins = [_]be.Window{
                .{ .stream = &a, .pending = 6, .held = 0, .tokens = &.{ 7, 7 }, .parents = null, .positions = &.{ 3, 4, 5 } },
                .{ .stream = &b, .pending = 1, .held = 0, .tokens = &.{ 1, 1, 1 }, .parents = null, .positions = &.{ 3, 4, 5, 6 } },
                .{ .stream = &c, .pending = 2, .held = 0, .tokens = &.{5}, .parents = null, .positions = &.{ 3, 4 } },
            };
            var r: pens.Rows = .{};
            defer r.deinit(gpa);
            var copies: [4]pens.Copy = undefined;
            const base: u64 = 0x10_0000;
            const n = try pens.stageRound(&r, gpa, &wins, &.{ 0, 1, 2 }, &.{ 0x1000, 0x2000, 0x3000 }, base, V, &copies);
            // one launch over the shared rows; window 2's rows start after 3 + 4 rows
            try t.expectEqual(@as(usize, 1), r.segments.items.len);
            try t.expectEqual(base, r.segments.items[0].logits);
            try t.expectEqual(@as(usize, 2), n);
            try t.expectEqual(pens.Copy{ .dst = 0x1000, .src = base, .bytes = 3 * V * 2 }, copies[0]);
            try t.expectEqual(pens.Copy{ .dst = 0x3000, .src = base + 7 * V * 2, .bytes = 2 * V * 2 }, copies[1]);
            var want: Entries = .{};
            defer want.deinit(gpa);
            try want.stageWindow(gpa, wins[0], wins[0].tokens, 0);
            try want.stageWindow(gpa, wins[2], wins[2].tokens, 7);
            const w = try entryTriples(gpa, &want, 0);
            defer gpa.free(w);
            const got = try segmentTriples(gpa, &r, 0);
            defer gpa.free(got);
            try t.expectEqualSlices(u96, w, got);
        }

        test "flashnext cuda penalties: a paged draft's rows are edited where its verify wrote them, never copied" {
            const gpa = t.allocator;
            var a = fake(&.{ 4, 6, 6 }, 1, .{ .presence = 0.5 });
            var c = fake(&.{ 4, 3, 2 }, 2, .{ .frequency = 2 });
            const wins = [_]be.Window{
                .{ .stream = &a, .pending = 6, .held = 0, .tokens = &.{ 7, 7 }, .parents = null, .positions = &.{ 3, 4, 5 } },
                .{ .stream = &c, .pending = 2, .held = 0, .tokens = &.{5}, .parents = null, .positions = &.{ 3, 4 } },
            };
            const base: u64 = 0x10_0000;
            const Fake = struct { logit_paged: bool, window_scores: u64, logits: struct { ptr: u64 } };
            const paged: Fake = .{ .logit_paged = true, .window_scores = base, .logits = .{ .ptr = 0 } };
            const own: Fake = .{ .logit_paged = false, .window_scores = 0, .logits = .{ .ptr = 0x3000 } };
            try t.expectEqual(base, pens.ownScores(paged)); // never its empty buffer at 0
            try t.expectEqual(@as(u64, 0x3000), pens.ownScores(own));
            var r: pens.Rows = .{};
            defer r.deinit(gpa);
            var copies: [4]pens.Copy = undefined;
            // shared: window 0 on pieces reads the shared rows themselves, window 1 has its own buffer
            const n = try pens.stageRound(&r, gpa, &wins, &.{ 0, 1 }, &.{ pens.ownScores(paged), pens.ownScores(own) }, base, V, &copies);
            try t.expectEqual(@as(usize, 1), r.segments.items.len);
            try t.expectEqual(@as(usize, 1), n);
            try t.expectEqual(pens.Copy{ .dst = 0x3000, .src = base + 3 * V * 2, .bytes = 2 * V * 2 }, copies[0]);
            // lone: the paged window's segment edits the lanes' buffer its verify scored into
            r.entries.clear();
            r.segments.clearRetainingCapacity();
            try t.expectEqual(@as(usize, 0), try pens.stageRound(&r, gpa, wins[0..1], &.{0}, &.{pens.ownScores(paged)}, null, V, &copies));
            try t.expectEqual(base, r.segments.items[0].logits);
        }

        /// Row `r` of a drafted window lowered as the device lowers it (entries applied to a copy of `logits`).
        fn draftedRow(gpa: std.mem.Allocator, w: be.Window, r: u32, logits: []const u16) ![V]u16 {
            var e: Entries = .{};
            defer e.deinit(gpa);
            try e.stageWindow(gpa, w, w.tokens, 0);
            var row: [V]u16 = undefined;
            @memcpy(&row, logits);
            e.applyRow(r, &row);
            return row;
        }

        test "flashnext cuda penalties: drafted rows equal the undrafted host rows; accepted drafts count, rejected ones roll back" {
            const gpa = t.allocator;
            const p: lanes.Penalties = .{ .presence = 1.5, .frequency = 0.5 };
            var rng = std.Random.DefaultPrng.init(6);
            var logits: [V]u16 = undefined;
            for (&logits) |*x| x.* = 0x3f00 + @as(u16, rng.random().int(u8)); // finite, varied
            // committed: prompt 10 11, reply 3 4; pending 3 at cache_len 4. Drafts 4 5 9.
            var ctx_buf = [_]u32{ 10, 11, 3, 4, 3, 0, 0, 0, 0 };
            var s = fake(ctx_buf[0..5], 2, p);
            const w: be.Window = .{ .stream = &s, .pending = 3, .held = 0, .tokens = &.{ 4, 5, 9 }, .parents = null, .positions = &.{ 5, 6, 7, 8 } };
            // every row r equals the plain round after feeding pending + drafts[0..r] (the undrafted reply's row)
            for (0..4) |r| {
                var alone_ctx: [9]u32 = undefined;
                @memcpy(alone_ctx[0..5], ctx_buf[0..5]);
                @memcpy(alone_ctx[5..][0..r], w.tokens[0..r]);
                const len = 5 + r;
                var alone = fake(alone_ctx[0..len], 2, p);
                const plain: be.Window = .{ .stream = &alone, .pending = alone_ctx[len - 1], .held = 0, .tokens = &.{}, .parents = null, .positions = &.{@as(u64, len)} };
                var host = logits;
                try pens.lowerWindowRow(gpa, plain, &host);
                const dev = try draftedRow(gpa, w, @intCast(r), &logits);
                try t.expectEqualSlices(u16, &host, &dev);
            }
            // two drafts accepted, third rejected: core commits pending 3, drafts 4 5 and draw at row 2 (7)
            ctx_buf[5] = 4;
            ctx_buf[6] = 5;
            ctx_buf[7] = 7;
            var after = fake(ctx_buf[0..8], 2, p);
            const next: be.Window = .{ .stream = &after, .pending = 7, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{8} };
            var e: Entries = .{};
            defer e.deinit(gpa);
            try e.stageWindow(gpa, next, &.{}, 0);
            var counts = std.AutoHashMap(u32, f32).init(gpa);
            defer counts.deinit();
            for (e.toks.items, e.subs.items) |tok, sub| try counts.put(tok, sub);
            // reply 3 4 3 4 5 + pending 7: 3 and 4 twice, 5 and 7 once, the rejected 9 not at all
            try t.expectEqual(@as(f32, 2.5), counts.get(3).?);
            try t.expectEqual(@as(f32, 2.5), counts.get(4).?);
            try t.expectEqual(@as(f32, 2.0), counts.get(5).?);
            try t.expectEqual(@as(f32, 2.0), counts.get(7).?);
            try t.expect(counts.get(9) == null);
            try t.expect(counts.get(10) == null and counts.get(11) == null); // prompt tokens are not counted (vLLM)
        }

        test "flashnext cuda penalties: a first token after a fresh prompt is unpenalized; a resumed reply counts what it fed" {
            const gpa = t.allocator;
            const p: lanes.Penalties = .{ .presence = 1, .frequency = 1 };
            var row: [V]u16 = @splat(0x4000); // 2.0
            const before = row;
            var fresh = fake(&.{ 5, 6, 7 }, 3, p);
            try pens.lowerFirstRow(gpa, &fresh, 3, &row);
            try t.expectEqualSlices(u16, &before, &row);
            var resumed = fake(&.{ 5, 6, 7, 2, 2 }, 3, p); // reply 2 2 fed, the next draw at position 5
            try pens.lowerFirstRow(gpa, &resumed, 5, &row);
            try t.expectEqual(lower(0x4000, 3), row[2]); // 2 - (1 + 1*2) = -1
            try t.expectEqual(@as(u16, 0x4000), row[5]);
            try t.expectError(error.PositionMismatch, pens.lowerFirstRow(gpa, &resumed, 9, &row));
        }

        test "flashnext cuda penalties: a grammar mask after the penalty leaves masked tokens at -inf, either order" {
            const gpa = t.allocator;
            var s = fake(&.{ 1, 4, 4 }, 1, .{ .presence = 2 });
            const w: be.Window = .{ .stream = &s, .pending = 4, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{3} };
            var row: [V]u16 = @splat(0x3f80);
            row[4] = 0xff80; // masked already
            try pens.lowerWindowRow(gpa, w, &row);
            try t.expectEqual(@as(u16, 0xff80), row[4]);
        }

        test "flashnext cuda penalties: offered on one GPU unless TF_FLASHNEXT_PENALTIES=0" {
            const env = @import("sys").env;
            _ = env.unsetenv("TF_FLASHNEXT_PENALTIES");
            try t.expect(pens.offered(false));
            try t.expect(!pens.offered(true));
            _ = env.setenv("TF_FLASHNEXT_PENALTIES", "0", 1);
            defer _ = env.unsetenv("TF_FLASHNEXT_PENALTIES");
            try t.expect(!pens.offered(false));
            _ = env.setenv("TF_FLASHNEXT_PENALTIES", "1", 1);
            try t.expect(pens.offered(false));
        }

        test "flashnext cuda penalties: growing the device staging buffer drains before freeing" {
            const cuda = @import("cuda");
            const abi = cuda.abi;
            const Fake = struct {
                const Ev = enum { sync, ctx_sync, free, alloc, copy };
                var sync_fails = false;
                var ctx_fails = false;
                var events: [16]Ev = undefined;
                var len: usize = 0;
                fn push(ev: Ev) void {
                    if (len < events.len) {
                        events[len] = ev;
                        len += 1;
                    }
                }
                fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
                    push(.sync);
                    return if (sync_fails) abi.error_not_ready else 0;
                }
                fn ctxSync() callconv(.c) abi.Result {
                    push(.ctx_sync);
                    return if (ctx_fails) abi.error_not_ready else 0;
                }
                fn freeMem(_: u64) callconv(.c) abi.Result {
                    push(.free);
                    return 0;
                }
                var alloc_ptr: u64 = 0x3000_0000;
                fn allocMem(out: *u64, _: usize) callconv(.c) abi.Result {
                    push(.alloc);
                    out.* = alloc_ptr;
                    alloc_ptr += 0x1000_0000;
                    return 0;
                }
                fn copyHtoD(_: u64, _: ?*const anyopaque, _: usize, _: abi.Stream) callconv(.c) abi.Result {
                    push(.copy);
                    return 0;
                }
                var host_buf: [64 << 10]u8 align(16) = undefined;
                var host_live = false;
                fn hostAlloc(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) abi.Result {
                    if (n > host_buf.len or host_live) return abi.error_not_ready;
                    out.* = &host_buf;
                    host_live = true;
                    return 0;
                }
                fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
                    if (!host_live or ptr != @as(*anyopaque, &host_buf)) return 1;
                    host_live = false;
                    return 0;
                }
                fn evCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
                    out.* = @ptrFromInt(0x77);
                    return 0;
                }
                fn evDestroy(_: abi.Event) callconv(.c) abi.Result {
                    return 0;
                }
                fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
                    return 0;
                }
                fn evSync(_: abi.Event) callconv(.c) abi.Result {
                    return 0;
                }
                fn evQuery(_: abi.Event) callconv(.c) abi.Result {
                    return 0;
                }
                fn launch(_: abi.Function, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
                    return 0;
                }
            };
            const prev = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x6111));
            defer cuda.copy_source.setCurrent(prev);
            var d = pens.stubDriver();
            d.api.cuStreamSynchronize = Fake.streamSync;
            d.api.cuCtxSynchronize = Fake.ctxSync;
            d.api.cuMemFree_v2 = Fake.freeMem;
            d.api.cuMemAlloc_v2 = Fake.allocMem;
            d.api.cuMemHostAlloc = Fake.hostAlloc;
            d.api.cuMemFreeHost = Fake.hostFree;
            d.api.cuEventCreate = Fake.evCreate;
            d.api.cuEventDestroy_v2 = Fake.evDestroy;
            d.api.cuEventRecord = Fake.evRecord;
            d.api.cuEventSynchronize = Fake.evSync;
            d.api.cuEventQuery = Fake.evQuery;
            d.api.cuMemcpyHtoDAsync_v2 = Fake.copyHtoD;
            d.api.cuLaunchKernel = Fake.launch;
            defer {
                Fake.sync_fails = false;
                Fake.ctx_fails = false;
                cuda.copy_source.synchronizeContext(&d) catch {};
                cuda.copy_source.dropSpares(&d, @ptrFromInt(0x6111));
                std.debug.assert(!Fake.host_live);
            }
            var host: ?*anyopaque = null;
            try t.expectEqual(@as(abi.Result, 0), d.api.cuMemHostAlloc(&host, Fake.host_buf.len, 0));
            try t.expectEqual(@as(usize, 0), @intFromPtr(host.?) % 16);
            try t.expectEqual(@as(abi.Result, 0), d.api.cuMemFreeHost(host));
            try t.expect(!Fake.host_live);
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x22) };
            Fake.alloc_ptr = 0x3000_0000;
            const dummy_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x1) };
            const draws: cuda.sample.Draws = .{
                .draw_fn = dummy_fn,
                .draw_ids_fn = dummy_fn,
                .logprob_rows_fn = dummy_fn,
                .topk_slices_fn = dummy_fn,
                .topk_merge_fn = dummy_fn,
                .penalize_fn = dummy_fn,
            };
            var r: pens.Rows = .{
                .draws = draws,
                .dev = try cuda.DeviceBuffer.alloc(&d, 8),
            };
            defer r.deinit(t.allocator);

            // Both syncs fail: old buffer stays live and cuMemFree is never called.
            Fake.sync_fails = true;
            Fake.ctx_fails = true;
            Fake.len = 0;
            try r.bytes.appendNTimes(t.allocator, 0, 24);
            try r.segments.append(t.allocator, .{ .logits = 0x9000, .at = 0, .n = 2 });
            try t.expectError(error.NotReady, r.apply(&d, stream, V));
            try t.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.len]);
            try t.expect(r.dev != null and r.dev.?.ptr == 0x3000_0000);

            // Stream sync succeeds: drain runs strictly before cuMemFree and new allocation.
            Fake.sync_fails = false;
            Fake.len = 0;
            try r.bytes.appendNTimes(t.allocator, 0, 24);
            try r.segments.append(t.allocator, .{ .logits = 0x9000, .at = 0, .n = 2 });
            try r.apply(&d, stream, V);
            try t.expectEqualSlices(Fake.Ev, &.{ .sync, .free, .alloc, .copy }, Fake.events[0..Fake.len]);
            try t.expect(r.dev != null and r.dev.?.ptr == 0x4000_0000);
        }
    };
}
