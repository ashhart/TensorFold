const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Shared verify dispatch with a recording owner: TP=2 groups go to the ranks, a lone window verifies alone.
        const std = @import("std");
        const lanes = @import("lanes");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const head_screen = @import("cuda_head_screen.zig").NS(S);
        const verify = @import("cuda_lanes_verify.zig").NS(S);
        const be = lanes.backend;
        const t = std.testing;

        /// Each call a pass made: 0 a lone verify (50 into the lanes' buffer), n a shared pass (100 + n on ranks).
        const Log = struct {
            calls: [16]usize = undefined,
            n: usize = 0,
            best_calls: usize = 0,
            best_ptr: u64 = 0,
            draw_groups: usize = 0,
            draw_ready_groups: usize = 0,
            /// Each penalize call: its windows, then 1000 if shared (the order against passes and draws in `order`).
            pens: [8]usize = undefined,
            pens_n: usize = 0,
            order: [32]u8 = undefined, // 'v' a pass, 'p' penalties, 'd' a draw group or a lone draw
            order_n: usize = 0,
            /// The score buffer as the verifies left it: at each address, the first id of the window scored there.
            at: [4]u64 = @splat(0),
            score: [4]u32 = @splat(0),
            /// What each draw read at its window's scores, in draw order.
            drawn: [4]u32 = undefined,
            draws: usize = 0,
            fn mark(l: *Log, c: u8) void {
                l.order[l.order_n] = c;
                l.order_n += 1;
            }
            fn add(l: *Log, v: usize) void {
                l.calls[l.n] = v;
                l.n += 1;
                l.mark('v');
            }
        };

        const Owner = struct {
            const Lane = struct { seq: prompt.Seq = undefined, draft: ?mtp.Draft = @as(mtp.Draft, undefined), chain: mtp.Chain = .{} };
            const Head = struct {
                draw_batch: struct { on: bool = true, device: struct { ptr: u64 = 0x4000 } = .{} } = .{},
            };
            const Ranks = struct {
                log: *Log,
                keep_calls: usize = 0,
                keep_streams: [8]usize = undefined,
                keep_counts: [8]usize = undefined,
                keep_n: usize = 0,
                rewind_fed: bool = true,
                pub fn verifyMany(r: *Ranks, comptime Tri: type, _: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, idss: []const []const u32, _: u64) !void {
                    try t.expect(seqs.len == ds.len and seqs.len == idss.len);
                    r.log.add(100 + seqs.len);
                }
                pub fn keepMany(r: *Ranks, comptime Tri: type, _: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, counts: []const usize) !void {
                    try t.expect(seqs.len == ds.len and seqs.len == counts.len);
                    r.keep_calls += 1;
                    for (seqs, ds, counts) |q, d, c| {
                        r.keep_streams[r.keep_n] = @intCast(q.rank_id);
                        r.keep_counts[r.keep_n] = c;
                        r.keep_n += 1;
                        if (r.rewind_fed) q.fed = d.fed0 + c;
                        d.rows = c;
                        d.open = false;
                    }
                }
            };
            const Ops = struct {
                log: *Log,
                rollbacks: *usize,
                draft_many: *usize,
                pub fn verify(o: Ops, _: *prompt.Seq, _: *mtp.Draft, _: []const u32) !void {
                    o.log.add(0);
                }
                pub fn verifyIn(o: Ops, _: *prompt.Seq, d: *mtp.Draft, ids: []const u32, out: u64) !void {
                    // inside the lanes' buffer
                    try t.expect(out >= 0x1000 and out < 0x1000 + 4 * prompt.vocabulary * 2);
                    o.log.add(50);
                    d.window_scores = out; // as cuda_mtp_ops.verifyIn: its draws read the rows written here
                    const i = std.mem.indexOfScalar(u64, &o.log.at, out) orelse std.mem.indexOfScalar(u64, &o.log.at, 0).?;
                    o.log.at[i] = out;
                    o.log.score[i] = ids[0];
                }
                pub fn verifyMany(o: Ops, seqs: []const *prompt.Seq, _: []const *mtp.Draft, _: []const []const u32, _: u64) !void {
                    o.log.add(seqs.len);
                }
                pub fn verifyManyBest(o: Ops, seqs: []const *prompt.Seq, _: []const *mtp.Draft, _: []const []const u32, _: u64, greedy_best: ?head_screen.GreedyBestOut) !void {
                    o.log.add(seqs.len);
                    if (greedy_best) |gb| {
                        o.log.best_calls += 1;
                        o.log.best_ptr = gb.ptr;
                    }
                }
                pub fn drawsMany(o: Ops, _: u64, _: []const *mtp.Draft, _: []const ?mtp.Sampling, _: []const []const u32, _: []const []u32) !void {
                    o.log.draw_groups += 1;
                    o.log.mark('d');
                }
                pub fn drawsManyReady(o: Ops, _: u64, _: []const *mtp.Draft, _: []const ?mtp.Sampling, _: []const []const u32, _: []const []u32, ready: bool) !void {
                    o.log.draw_groups += 1;
                    if (ready) o.log.draw_ready_groups += 1;
                    o.log.mark('d');
                }
                pub fn draws(o: Ops, d: *mtp.Draft, _: anytype, _: []const u32, _: []u32) !void {
                    o.log.mark('d');
                    // the ranks' verify scores elsewhere: not recorded here
                    if (!d.logit_paged or d.window_scores == 0) return;
                    const i = std.mem.indexOfScalar(u64, &o.log.at, d.window_scores) orelse return error.TestUnexpectedResult;
                    o.log.drawn[o.log.draws] = o.log.score[i];
                    o.log.draws += 1;
                }
                pub fn rollback(o: Ops, q: *prompt.Seq, d: *mtp.Draft, count: usize) !void {
                    o.rollbacks.* += 1;
                    q.fed = d.fed0 + count;
                    d.rows = count;
                    d.open = false;
                }
                pub fn draft(_: Ops, _: *mtp.Draft, _: []const u32, _: u64, _: u64, count: usize, _: ?mtp.Sampling, _: f64, out: *mtp.Chain) !void {
                    out.n = count;
                }
                pub fn draftMany(o: Ops, ds: []const *mtp.Draft, _: []const []const u32, _: []const u64, _: []const usize, _: []const u64, _: []const ?mtp.Sampling, _: []const f64, outs: []const *mtp.Chain) !void {
                    try t.expectEqual(ds.len, outs.len);
                    o.draft_many.* += 1;
                    for (outs, 0..) |out, i| out.n = i + 1;
                }
            };
            log: Log = .{},
            rollbacks: usize = 0,
            draft_many: usize = 0,
            depth: usize = 6,
            depth_greedy: usize = 8,
            confidence: f64 = -0.4,
            lanes_: [4]Lane = .{ .{}, .{}, .{}, .{} },
            streams: [4]lanes.Stream = undefined,
            ranks: ?*Ranks = null,
            logits: struct { ptr: u64 = 0x1000 } = .{},
            engine: struct { head_screen: ?*const u8 = null } = .{},
            head: ?*const Head = null,
            calls: [8]Call = undefined,
            calls_n: usize = 0,
            raw_calls: [8]Raw = undefined,
            raw_n: usize = 0,

            pub fn hook(o: *Owner) verify.LogprobLaunch {
                return .{ .ctx = o, .launch = recordLaunch, .keep_raw = recordRaw };
            }
            pub fn lane(o: *Owner, s: *lanes.Stream) !*Lane {
                for (&o.streams, 0..) |*x, i| if (x == s) return &o.lanes_[i];
                return error.UnknownStream;
            }
            pub fn penalize(o: *Owner, _: []const be.Window, which: []const usize, ds: []const *mtp.Draft, shared: bool) !void {
                try t.expectEqual(which.len, ds.len);
                o.log.pens[o.log.pens_n] = which.len + @as(usize, if (shared) 1000 else 0);
                o.log.pens_n += 1;
                o.log.mark('p');
            }
            pub fn tri(_: *Owner) u8 {
                return 0;
            }
            pub fn value(_: *Owner, feed: be.Feed) u32 {
                return feed.value;
            }
            pub fn ops(o: *Owner) Ops {
                return .{ .log = &o.log, .rollbacks = &o.rollbacks, .draft_many = &o.draft_many };
            }
        };

        const Opts = struct {
            penalized: []const usize = &.{},
            sampled: []const usize = &.{},
            masked: []const usize = &.{},
            paged: bool = false, // every window's draft on pieces (TF_FLASHNEXT_STATE_PAGES)
        };
        /// One logprob launch the hook recorded: the row source, the picks' count, the count and the slot.
        const Call = struct { src: u64, n: usize, k: u8, slot: usize };

        /// A raw copy the hook asked for: recorded so a test can prove a penalized asker was read from it.
        const Raw = struct { src: u64, rows: usize, slot: usize };

        fn recordRaw(ctx: *anyopaque, src: u64, rows: usize, slot: usize) anyerror!u64 {
            const o: *Owner = @ptrCast(@alignCast(ctx));
            o.raw_calls[o.raw_n] = .{ .src = src, .rows = rows, .slot = slot };
            o.raw_n += 1;
            return 0x9000 + slot; // a distinct scratch address per slot
        }

        fn recordLaunch(ctx: *anyopaque, src: u64, picks: []const u32, k: u8, slot: usize) anyerror!void {
            const o: *Owner = @ptrCast(@alignCast(ctx));
            o.calls[o.calls_n] = .{ .src = src, .n = picks.len, .k = k, .slot = slot };
            o.calls_n += 1;
        }

        fn run(o: *Owner, rows: []const usize, cap: usize) !void {
            return runWith(o, rows, cap, .{});
        }

        fn runPenalized(o: *Owner, rows: []const usize, cap: usize, penalized: []const usize) !void {
            return runWith(o, rows, cap, .{ .penalized = penalized });
        }

        fn runPaged(o: *Owner, rows: []const usize, cap: usize, paged: bool) !void {
            return runWith(o, rows, cap, .{ .paged = paged });
        }

        fn runWith(o: *Owner, rows: []const usize, cap: usize, opts: Opts) !void {
            var wins: [4]be.Window = undefined;
            var out: [4]be.Verified = undefined;
            var sampled_buf: [4][mtp.max_rows]u32 = undefined;
            var drafted: [4]usize = undefined;
            var row_ids: [4][mtp.max_rows]u32 = undefined;
            const mask_tokens = [_]u32{ 10, 20 };
            for (rows, 0..) |r, i| {
                o.streams[i].sampling = if (std.mem.indexOfScalar(usize, opts.sampled, i) != null) .{ .seed = 1, .temperature = 0.8, .top_k = 40 } else null;
                o.streams[i].penalties = if (std.mem.indexOfScalar(usize, opts.penalized, i) != null) .{ .presence = 1.5 } else .{};
                wins[i] = .{
                    .stream = &o.streams[i],
                    .pending = 0,
                    .held = @intCast(r - 1),
                    .tokens = &.{},
                    .parents = null,
                    .positions = &.{},
                    .masks = if (std.mem.indexOfScalar(usize, opts.masked, i) != null) &mask_tokens else &.{},
                };
                out[i] = .{ .sampled = &sampled_buf[i], .drafts = &.{} };
                drafted[i] = i;
                o.lanes_[i].draft.?.logit_paged = opts.paged;
                o.lanes_[i].draft.?.window_scores = 0; // a reused draft's last verify is not this run's
                // distinct scores a stream's draw must read back as its own
                row_ids[i] = @splat(@as(u32, @intCast(10 + i)));
            }
            o.log = .{};
            try verify.windows(o, wins[0..rows.len], out[0..rows.len], drafted[0..rows.len], row_ids[0..rows.len], cap, null);
        }

        test "shared verify dispatch: at TP=2 a group goes to the ranks, a lone window and a split group verify alone" {
            var log: Log = .{};
            var ranks: Owner.Ranks = .{ .log = &log };
            var o: Owner = .{};
            o.ranks = &ranks;
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqual(@as(usize, 1), log.n);
            try t.expectEqual(@as(usize, 103), log.calls[0]);
            try t.expectEqual(@as(usize, 0), o.log.n);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            log = .{};
            try run(&o, &.{4}, 64);
            try t.expectEqual(@as(usize, 0), log.n);
            try t.expectEqualSlices(usize, &.{0}, o.log.calls[0..o.log.n]);
            // a cap of 4 rows splits two 3-row windows into two lone verifies
            try run(&o, &.{ 3, 3 }, 4);
            try t.expectEqual(@as(usize, 0), log.n);
            try t.expectEqualSlices(usize, &.{ 0, 0 }, o.log.calls[0..o.log.n]);
            // one rank: the shared pass stays on this engine
            o.ranks = null;
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqualSlices(usize, &.{3}, o.log.calls[0..o.log.n]);
            try t.expectEqual(@as(usize, 1), o.log.draw_groups);
        }

        test "shared verify dispatch: TF_FLASHNEXT_TP_SHARED_DRAWS=1 draws a TP=2 group at once; unset keeps each window's draw" {
            const root = @import("cuda_lanes_verify.zig");
            defer root.tp_draws.store(0, .monotonic);
            var log: Log = .{};
            var ranks: Owner.Ranks = .{ .log = &log };
            var o: Owner = .{};
            o.ranks = &ranks;
            root.tp_draws.store(1, .monotonic);
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            try t.expectEqualStrings("ddd", o.log.order[0..o.log.order_n]);
            root.tp_draws.store(2, .monotonic);
            log = .{};
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqualSlices(usize, &.{103}, log.calls[0..log.n]);
            try t.expectEqual(@as(usize, 0), o.log.n);
            try t.expectEqual(@as(usize, 1), o.log.draw_groups);
            try t.expectEqualStrings("d", o.log.order[0..o.log.order_n]);
            // a lone window and a split group still draw alone; penalties follow the draw's choice
            try run(&o, &.{4}, 64);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            try run(&o, &.{ 3, 3 }, 4);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            try runPenalized(&o, &.{ 2, 3, 2 }, 64, &.{1});
            try t.expectEqualSlices(usize, &.{1003}, o.log.pens[0..o.log.pens_n]);
            try t.expectEqualStrings("pd", o.log.order[0..o.log.order_n]);
        }

        test "shared verify dispatch: TF_FLASHNEXT_TP_SHARED_DRAWS is exactly 0 or 1, off when unset" {
            const env = @import("sys").environment;
            const name = @import("cuda_lanes_verify.zig").tp_shared_draws;
            try t.expect(!try env.value(bool, name, null, false));
            try t.expect(!try env.value(bool, name, "0", false));
            try t.expect(try env.value(bool, name, "1", false));
            for ([_][]const u8{ "", " ", "2", "on", "true", "1 " }) |raw| try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
        }

        test "shared verify dispatch: penalized windows are lowered after their pass and before any draw; none: no call" {
            var o: Owner = .{};
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqual(@as(usize, 0), o.log.pens_n);
            // a shared pass: one call over the group, shared, between the pass and the group's draws
            try runPenalized(&o, &.{ 2, 3, 2 }, 64, &.{1});
            try t.expectEqualSlices(usize, &.{1003}, o.log.pens[0..o.log.pens_n]);
            try t.expectEqualStrings("vpd", o.log.order[0..o.log.order_n]);
            // a split group: each lone pass, then its penalties, then its lone draw
            try runPenalized(&o, &.{ 3, 3 }, 4, &.{ 0, 1 });
            try t.expectEqualSlices(usize, &.{ 1, 1 }, o.log.pens[0..o.log.pens_n]);
            try t.expectEqualStrings("vpdvpd", o.log.order[0..o.log.order_n]);
            // a group with no penalized window in it makes no call
            try runPenalized(&o, &.{ 3, 3 }, 4, &.{1});
            try t.expectEqualStrings("vdvpd", o.log.order[0..o.log.order_n]);
        }

        test "shared verify dispatch: draft.batched at TP=2 issues one keepMany before draftMany and catches KV drift" {
            const draft = @import("cuda_lanes_draft.zig").NS(S);
            const p2 = [_]u32{ 0, 1 };
            const p1 = [_]u32{0};
            const p3 = [_]u32{ 0, 1, 2 };
            const p4 = [_]u32{ 0, 1, 2, 3 };
            const paths = [_][]const u32{ &p2, &p1, &p3, &p4 };
            const follow = [_]u32{ 11, 12, 13, 14 };
            for ([_]usize{ 2, 3, 4 }) |count| {
                var log: Log = .{};
                var ranks: Owner.Ranks = .{ .log = &log };
                var o: Owner = .{};
                o.ranks = &ranks;
                var reqs: [4]be.DraftRequest = undefined;
                for (0..count) |i| {
                    o.streams[i].sampling = null;
                    o.lanes_[i].seq.rank_id = 20 + i;
                    o.lanes_[i].seq.cap = 256;
                    o.lanes_[i].seq.fed = 40 + i * 10 + 5;
                    o.lanes_[i].draft.?.media = null;
                    o.lanes_[i].draft.?.fed0 = 40 + i * 10;
                    o.lanes_[i].draft.?.rows = 5;
                    o.lanes_[i].draft.?.open = true;
                    o.lanes_[i].draft.?.streams.ptr = 0x5000 + i * 0x100;
                    reqs[i] = .{ .stream = &o.streams[i], .follow = &follow, .rows = paths[i], .start = 40 + i * 10, .position = 40 + i * 10 + paths[i].len + 1, .depth = 6 };
                }
                var done: [4]bool = @splat(false);
                try draft.batched(&o, reqs[0..count], done[0..count]);
                try t.expectEqual(@as(usize, 1), ranks.keep_calls);
                try t.expectEqual(count, ranks.keep_n);
                try t.expectEqual(@as(usize, 0), o.rollbacks);
                for (0..count) |i| {
                    try t.expectEqual(@as(usize, 20 + i), ranks.keep_streams[i]);
                    try t.expectEqual(paths[i].len, ranks.keep_counts[i]);
                    try t.expectEqual(@as(usize, 40 + i * 10 + paths[i].len), o.lanes_[i].seq.fed);
                    try t.expect(done[i]);
                }
                try t.expectEqual(@as(usize, 1), o.draft_many);
                // TP=1 preserves exact per-stream rollback calls
                o.ranks = null;
                o.rollbacks = 0;
                o.draft_many = 0;
                done = @splat(false);
                for (0..count) |i| {
                    o.lanes_[i].seq.fed = 40 + i * 10 + 5;
                    o.lanes_[i].draft.?.rows = 5;
                    o.lanes_[i].draft.?.open = true;
                }
                try draft.batched(&o, reqs[0..count], done[0..count]);
                try t.expectEqual(count, o.rollbacks);
                try t.expectEqual(@as(usize, 1), o.draft_many);
            }
            // Single settled stream skips redundant keep RPC at TP=2
            {
                var log: Log = .{};
                var ranks: Owner.Ranks = .{ .log = &log };
                var o: Owner = .{};
                o.ranks = &ranks;
                o.streams[0].sampling = null;
                o.lanes_[0].seq.rank_id = 40;
                o.lanes_[0].seq.cap = 256;
                o.lanes_[0].seq.fed = 52;
                o.lanes_[0].draft.?.media = null;
                o.lanes_[0].draft.?.fed0 = 50;
                o.lanes_[0].draft.?.rows = 2;
                o.lanes_[0].draft.?.open = false;
                o.lanes_[0].draft.?.streams.ptr = 0x5000;
                const req: be.DraftRequest = .{ .stream = &o.streams[0], .follow = &follow, .rows = &p2, .start = 50, .position = 53, .depth = 6 };
                try draft.single(&o, req, draft.rule(&o, 1));
                try t.expectEqual(@as(usize, 0), ranks.keep_calls);
                try t.expectEqual(@as(usize, 6), o.lanes_[0].chain.n);
            }
            // Planted negative control: wrong KV slot after keepMany is caught before draftMany runs
            var log: Log = .{};
            var ranks: Owner.Ranks = .{ .log = &log, .rewind_fed = false };
            var o: Owner = .{};
            o.ranks = &ranks;
            var reqs: [3]be.DraftRequest = undefined;
            for (0..3) |i| {
                o.streams[i].sampling = null;
                o.lanes_[i].seq.rank_id = 30 + i;
                o.lanes_[i].seq.cap = 256;
                o.lanes_[i].seq.fed = 40 + i * 10 + 5;
                o.lanes_[i].draft.?.media = null;
                o.lanes_[i].draft.?.fed0 = 40 + i * 10;
                o.lanes_[i].draft.?.rows = 5;
                o.lanes_[i].draft.?.open = true;
                o.lanes_[i].draft.?.streams.ptr = 0x5000 + i * 0x100;
                reqs[i] = .{ .stream = &o.streams[i], .follow = &follow, .rows = paths[i], .start = 40 + i * 10, .position = 40 + i * 10 + paths[i].len + 1, .depth = 6 };
            }
            var done: [3]bool = @splat(false);
            o.lanes_[1].seq.fed = 999;
            try t.expectError(error.PositionMismatch, draft.batched(&o, &reqs, &done));
            try t.expectEqual(@as(usize, 0), o.draft_many);
            try t.expectEqualSlices(bool, &.{ false, false, false }, &done);
        }

        test "shared verify dispatch: head screen dispatches only on unmasked, unpenalized greedy >16-row batches" {
            const screen_marker: u8 = 1;
            const head_on: Owner.Head = .{ .draw_batch = .{ .on = true, .device = .{ .ptr = 0x4000 } } };
            const head_off: Owner.Head = .{ .draw_batch = .{ .on = false, .device = .{ .ptr = 0x4000 } } };
            var o: Owner = .{};
            o.engine.head_screen = &screen_marker;
            o.head = &head_on;

            // (a) Eligible unmasked, unpenalized greedy shared batch (20 rows > 16) uses screen + drawsManyReady(true).
            try runWith(&o, &.{ 10, 10 }, 64, .{});
            try t.expectEqual(@as(usize, 1), o.log.best_calls);
            try t.expectEqual(@as(u64, 0x4000), o.log.best_ptr);
            try t.expectEqual(@as(usize, 1), o.log.draw_ready_groups);

            // (b) Any sampled / top-k consumer bypasses the screen and keeps exact BF16 verifyMany + drawsMany.
            try runWith(&o, &.{ 10, 10 }, 64, .{ .sampled = &.{1} });
            try t.expectEqual(@as(usize, 0), o.log.best_calls);
            try t.expectEqual(@as(usize, 0), o.log.draw_ready_groups);
            try t.expectEqual(@as(usize, 1), o.log.draw_groups);

            // (c) Any masked consumer bypasses the screen.
            try runWith(&o, &.{ 10, 10 }, 64, .{ .masked = &.{0} });
            try t.expectEqual(@as(usize, 0), o.log.best_calls);
            try t.expectEqual(@as(usize, 0), o.log.draw_ready_groups);

            // (d) Any penalized consumer bypasses the screen.
            try runWith(&o, &.{ 10, 10 }, 64, .{ .penalized = &.{1} });
            try t.expectEqual(@as(usize, 0), o.log.best_calls);
            try t.expectEqual(@as(usize, 0), o.log.draw_ready_groups);

            // (e) <= 16 rows, draw_batch off, or screen off all bypass the screen.
            try runWith(&o, &.{ 8, 8 }, 64, .{});
            try t.expectEqual(@as(usize, 0), o.log.best_calls);
            o.head = &head_off;
            try runWith(&o, &.{ 10, 10 }, 64, .{});
            try t.expectEqual(@as(usize, 0), o.log.best_calls);
            o.head = &head_on;
            o.engine.head_screen = null;
            try runWith(&o, &.{ 10, 10 }, 64, .{});
            try t.expectEqual(@as(usize, 0), o.log.best_calls);
        }

        test "a lone window on a paged draft verifies into the lanes' buffer; a shared pass and the ranks are as before" {
            var o: Owner = .{};
            try runPaged(&o, &.{4}, 64, true);
            try t.expectEqualSlices(usize, &.{50}, o.log.calls[0..o.log.n]);
            try runPaged(&o, &.{ 3, 3 }, 4, true);
            try t.expectEqualSlices(usize, &.{ 50, 50 }, o.log.calls[0..o.log.n]);
            try runPaged(&o, &.{ 2, 3, 2 }, 64, true);
            try t.expectEqualSlices(usize, &.{3}, o.log.calls[0..o.log.n]);
            var log: Log = .{};
            var ranks: Owner.Ranks = .{ .log = &log };
            o.ranks = &ranks; // with ranks a lone window keeps the plain verify, which refuses a paged draft by name
            try runPaged(&o, &.{4}, 64, true);
            try t.expectEqualSlices(usize, &.{0}, o.log.calls[0..o.log.n]);
        }

        test "two one-row paged drafts at TP1 and one window row: each draw reads its own stream's scores, never the last's" {
            var o: Owner = .{};
            for ([_]usize{ 0, 1 }) |cap| {
                try runPaged(&o, &.{ 1, 1 }, cap, true);
                try t.expectEqualSlices(usize, &.{ 50, 50 }, o.log.calls[0..o.log.n]);
                try t.expectEqualSlices(u32, &.{ 10, 11 }, o.log.drawn[0..o.log.draws]);
            }
            try runPaged(&o, &.{ 1, 1, 1 }, 1, true); // three: the third's scores never reach the first two's draws
            try t.expectEqualSlices(u32, &.{ 10, 11, 12 }, o.log.drawn[0..o.log.draws]);
            // penalized: each window's rows lowered after its own pass, before its draw and the next pass
            try runWith(&o, &.{ 1, 1 }, 1, .{ .penalized = &.{ 0, 1 }, .paged = true });
            try t.expectEqualStrings("vpdvpd", o.log.order[0..o.log.order_n]);
            try t.expectEqualSlices(usize, &.{ 1, 1 }, o.log.pens[0..o.log.pens_n]);
            try t.expectEqualSlices(u32, &.{ 10, 11 }, o.log.drawn[0..o.log.draws]);
        }

        test "mixed round: a penalized logprobs asker is served RAW, and a plain stream in the same round is not failed" {
            // An error out of `verify` fails every stream in the round: the asker gets the hook, not a refusal.
            var o: Owner = .{};
            var wins: [2]be.Window = undefined;
            var out: [2]be.Verified = undefined;
            var sampled: [2][mtp.max_rows]u32 = undefined;
            var rows: [2][mtp.max_rows]lanes.LogprobRow = undefined;
            var row_ids: [2][mtp.max_rows]u32 = undefined;
            const widths = [_]usize{ 2, 1 };
            for (widths, 0..) |r, wi| {
                o.streams[wi].sampling = null;
                o.streams[wi].logprobs = 1;
                // window 0 asks for logprobs AND carries a penalty; window 1 is plain
                o.streams[wi].penalties = if (wi == 0) .{ .presence = 1.5 } else .{};
                wins[wi] = .{ .stream = &o.streams[wi], .pending = 0, .held = @intCast(r - 1), .tokens = &.{}, .parents = null, .positions = &.{} };
                out[wi] = .{ .sampled = &sampled[wi], .drafts = &.{}, .rows = rows[wi][0..r] };
                row_ids[wi] = @splat(1);
                o.lanes_[wi].draft.?.logits.ptr = 0x2000 + wi;
            }
            o.log = .{};
            o.raw_n = 0;
            // no error: the round completes with both streams' tokens
            try verify.windows(&o, &wins, &out, &.{ 0, 1 }, &row_ids, 64, o.hook());
            try t.expectEqual(@as(usize, 2), o.calls_n); // both windows launched a row
            try t.expectEqual(@as(usize, 1), o.raw_n); // only the penalized asker paid for a raw copy
            try t.expectEqual(@as(usize, 0), o.raw_calls[0].slot);
            try t.expectEqual(@as(usize, 2), o.raw_calls[0].rows);
            // the penalized asker reads the scratch copy, not the row `penalize` is about to lower
            try t.expect(o.calls[0].src != 0x1000);
            try t.expectEqual(@as(u64, 0x9000), o.calls[0].src);
            // the plain window reads the round's own address, untouched
            try t.expectEqual(@as(u64, 0x1000 + 2 * prompt.vocabulary * 2), o.calls[1].src);
        }

        test "logprob launches: a round asking for logprobs takes the full-head verify, never the greedy screen" {
            const screen_marker: u8 = 1;
            const head_on: Owner.Head = .{ .draw_batch = .{ .on = true, .device = .{ .ptr = 0x4000 } } };
            var o: Owner = .{};
            o.engine.head_screen = &screen_marker;
            o.head = &head_on;
            var wins: [2]be.Window = undefined;
            var out: [2]be.Verified = undefined;
            var sampled: [2][mtp.max_rows]u32 = undefined;
            var row_lps: [2][mtp.max_rows]lanes.LogprobRow = undefined;
            var row_ids: [2][mtp.max_rows]u32 = undefined;
            const widths = [_]usize{ 10, 10 }; // 20 greedy, unmasked, unpenalized rows: the screen's own case
            for (widths, 0..) |r, wi| {
                o.streams[wi].sampling = null;
                o.streams[wi].logprobs = 1;
                o.streams[wi].penalties = .{};
                wins[wi] = .{ .stream = &o.streams[wi], .pending = 0, .held = @intCast(r - 1), .tokens = &.{}, .parents = null, .positions = &.{} };
                out[wi] = .{ .sampled = &sampled[wi], .drafts = &.{}, .rows = row_lps[wi][0..r] };
                row_ids[wi] = @splat(1);
            }
            // control: with no hook the same round takes the screen, so the case below is not the screen being off
            o.log = .{};
            try verify.windows(&o, &wins, &out, &.{ 0, 1 }, &row_ids, 64, null);
            try t.expectEqual(@as(usize, 1), o.log.best_calls);
            // with a hook the screen is skipped (it writes no rows) and every asking window launches
            o.log = .{};
            o.calls_n = 0;
            try verify.windows(&o, &wins, &out, &.{ 0, 1 }, &row_ids, 64, o.hook());
            try t.expectEqual(@as(usize, 0), o.log.best_calls);
            try t.expectEqual(@as(usize, 2), o.calls_n);
        }

        test "logprob launches: a shared pass reads the round's rows at each window's offset, a lone verify the draft's" {
            var o: Owner = .{};
            var wins: [3]be.Window = undefined;
            var out: [3]be.Verified = undefined;
            var sampled: [3][mtp.max_rows]u32 = undefined;
            var row_lps: [3][mtp.max_rows]lanes.LogprobRow = undefined;
            var row_ids: [3][mtp.max_rows]u32 = undefined;
            const widths = [_]usize{ 2, 3, 2 };
            for (widths, 0..) |r, wi| {
                o.streams[wi].logprobs = 1;
                o.streams[wi].penalties = .{}; // no penalties: every row is read from the round's own address
                wins[wi] = .{ .stream = &o.streams[wi], .pending = 0, .held = @intCast(r - 1), .tokens = &.{}, .parents = null, .positions = &.{} };
                sampled[wi][0] = @intCast(10 + wi);
                out[wi] = .{ .sampled = &sampled[wi], .drafts = &.{}, .rows = row_lps[wi][0..r] };
                row_ids[wi] = @splat(1);
                o.lanes_[wi].draft.?.logits.ptr = 0x2000 + wi;
            }
            // three windows in one shared pass: the rows are the round's, window wi at its offset
            try verify.windows(&o, &wins, &out, &.{ 0, 1, 2 }, &row_ids, 64, o.hook());
            try t.expectEqual(@as(usize, 3), o.calls_n);
            for (widths, 0..) |r, wi| {
                var row0: usize = 0;
                for (widths[0..wi]) |p| row0 += p;
                try t.expectEqual(@as(u64, 0x1000 + row0 * prompt.vocabulary * 2), o.calls[wi].src);
                try t.expectEqual(r, o.calls[wi].n);
                try t.expectEqual(@as(u8, 1), o.calls[wi].k);
                try t.expectEqual(wi, o.calls[wi].slot);
            }
            // a cap that splits the group into lone verifies: each draft's own buffer holds its rows
            o.calls_n = 0;
            try verify.windows(&o, &wins, &out, &.{ 0, 1, 2 }, &row_ids, 4, o.hook());
            try t.expectEqual(@as(usize, 3), o.calls_n);
            for (widths, 0..) |_, wi| try t.expectEqual(@as(u64, 0x2000 + wi), o.calls[wi].src);
            // no hook, no launch: the existing dispatch is unchanged
            o.calls_n = 0;
            try verify.windows(&o, &wins, &out, &.{ 0, 1, 2 }, &row_ids, 64, null);
            try t.expectEqual(@as(usize, 0), o.calls_n);
            // paged drafts' lone verifies write the lanes' buffer: each window's rows are read there
            for (0..3) |wi| o.lanes_[wi].draft.?.logit_paged = true;
            o.log = .{};
            try verify.windows(&o, &wins, &out, &.{ 0, 1, 2 }, &row_ids, 4, o.hook());
            try t.expectEqual(@as(usize, 3), o.calls_n);
            for (0..3) |wi| try t.expectEqual(@as(u64, 0x1000), o.calls[wi].src);
        }
    };
}
