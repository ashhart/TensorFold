const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Host contracts for Flash Next's lane prices: the sweep's resets, the facts it feeds and the plans they pick.
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const costs = @import("cuda_lane_costs.zig").NS(S);
        const Costs = costs.Costs;
        const test_alloc = std.testing.allocator;

        /// A block of plausible prices over every width 1..32, the shape a load measures.
        fn priced(c: *Costs, windows: usize, shareds: usize, step: f64) void {
            for (1..windows + 1) |w| c.window[w - 1] = .{ .width = @intCast(w), .ms = 10 + 0.2 * @as(f64, @floatFromInt(w)) };
            for (1..shareds + 1) |w| c.shared[w - 1] = .{ .width = @intCast(w), .ms = 8 + 0.1 * @as(f64, @floatFromInt(w)) };
            c.windows = windows;
            c.shareds = shareds;
            c.step_ms = step;
        }

        test "measured prices reach the lane facts and the setup tables" {
            var c: Costs = undefined;
            priced(&c, 8, 8, 0.35);
            const m = costs.facts(true, true, &c, 6, 8, false);
            try std.testing.expectEqual(@as(usize, 8), m.window_costs.len);
            try std.testing.expectEqual(@as(usize, 8), m.shared_costs.len);
            try std.testing.expect(m.shared_heads); // priced shared rounds may grant head drafts
            try std.testing.expectEqual(@as(f64, 0.35), m.mtp_step_ms);
            try std.testing.expectEqual(@as(f64, 0), m.draft_step_ms); // a lone head pass drafts one chain a step
            try std.testing.expect(!m.draft_probabilities); // priced rounds choose their depth from the tables
            try std.testing.expectEqual(@as(f64, 0.35), costs.facts(true, true, &c, 6, 8, true).draft_step_ms);
            try std.testing.expect(costs.facts(true, true, &c, 6, 8, true).draft_probabilities == false);
            var cfg = try lanes.Config.init(test_alloc, m, m.exact_width, m.drafts);
            defer cfg.deinit(test_alloc);
            try std.testing.expectEqual(@as(?f64, 11.6), cfg.family_costs.get(8));
            try std.testing.expectEqual(@as(?f64, 8.8), cfg.shared_costs.get(8));
            try std.testing.expectEqual(@as(f64, 0.35), cfg.mtp_step_ms);
        }

        test "no measured prices leave every table empty and keep main's node-chance path" {
            const plain = costs.facts(true, true, null, 6, 8, false);
            try std.testing.expectEqual(@as(usize, 0), plain.window_costs.len);
            try std.testing.expectEqual(@as(usize, 0), plain.shared_costs.len);
            try std.testing.expectEqual(@as(f64, 0), plain.mtp_step_ms);
            try std.testing.expect(!plain.window_costs_lone);
            try std.testing.expect(!plain.shared_heads); // no shared table: lone rounds alone draft
            try std.testing.expect(plain.draft_probabilities); // no prices: main's grant rule drafts the full chain
            var cfg = try lanes.Config.init(test_alloc, plain, plain.exact_width, plain.drafts);
            defer cfg.deinit(test_alloc);
            try std.testing.expect(cfg.family_costs.empty());
            try std.testing.expect(cfg.shared_costs.empty());
            var c: Costs = undefined;
            priced(&c, 8, 8, 0.35);
            const warm = costs.facts(true, true, &c, 6, 8, false);
            try std.testing.expect(warm.window_costs.len != plain.window_costs.len);
            try std.testing.expect(warm.mtp_step_ms > plain.mtp_step_ms);
            var setup = try lanes.Config.init(test_alloc, warm, warm.exact_width, warm.drafts);
            defer setup.deinit(test_alloc);
            try std.testing.expect(!setup.shared_costs.empty());
        }

        test "a zero, negative, non-finite or out-of-order entry refuses the whole table" {
            var c: Costs = undefined;
            priced(&c, 4, 4, 0.25);
            try std.testing.expect(costs.valid(&c));
            for ([_]f64{ 0, -1, std.math.inf(f64), std.math.nan(f64) }) |bad| {
                var window = c;
                window.window[1].ms = bad;
                try std.testing.expect(!costs.valid(&window));
                try std.testing.expectEqual(@as(usize, 0), costs.facts(true, true, &window, 6, 8, false).window_costs.len);
                var shared = c;
                shared.shared[3].ms = bad;
                try std.testing.expect(!costs.valid(&shared));
                var step = c;
                step.step_ms = bad;
                try std.testing.expect(!costs.valid(&step));
                try std.testing.expectEqual(@as(f64, 0), costs.facts(true, true, &step, 6, 8, false).mtp_step_ms);
            }
            var order = c;
            order.window[2].width = 9; // a width out of order prices rows no round asks for
            try std.testing.expect(!costs.valid(&order));
            var dip = c;
            dip.shared[2].ms = 0.5; // a wider pass that prices under the one before it is noise, not a table
            try std.testing.expect(!costs.valid(&dip));
            var short = c;
            short.shareds = 3; // a lone window's rows stay in the shared table
            try std.testing.expect(!costs.valid(&short));
        }

        test "shared lane policy: measured windows turn the depth rule from a guess into a priced pick" {
            var c: Costs = undefined;
            priced(&c, 24, 24, 0.1);
            const chosen = costs.facts(true, true, &c, 6, 8, false);
            const plain = costs.facts(true, true, null, 6, 8, false);
            const guess = try pick(plain);
            const chose = try pick(chosen);
            try std.testing.expectEqual(@as(i64, 2), guess); // main's heuristic for a first draft landing 85% of the time
            try std.testing.expect(chose > guess); // cheap rows and a 0.1 ms step make the deeper chain pay
            var dear = chosen;
            dear.mtp_step_ms = 20; // the same windows with a step that costs more than the round it fills
            try std.testing.expect(try pick(dear) < chose);
        }

        /// The depth a stream's first round asks for under `model`.
        fn pick(model: lanes.Model) !i64 {
            var cfg = try lanes.Config.init(test_alloc, model, model.exact_width, model.drafts);
            defer cfg.deinit(test_alloc);
            var fake: lanes.fake.Fake = .{ .gpa = test_alloc };
            defer fake.deinit();
            var clock: lanes.fake.FixedClock = .{};
            var e = lanes.Engine.init(test_alloc, &cfg, fake.backend(), clock.clock());
            defer e.deinit();
            var s = try lanes.Stream.init(test_alloc, .{ .id = "priced", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
            defer s.deinit(test_alloc);
            return e.rule.depth(lanes.windows.who(&s));
        }

        test "shared lane policy: a chained step priced at the load sizes a shared round's budgets" {
            var c: Costs = undefined;
            priced(&c, 32, 32, 0.1);
            const base = costs.facts(true, true, &c, 6, 8, true);
            var cheap = base;
            cheap.mtp_step_ms = 0.05;
            cheap.draft_step_ms = 0.05;
            var dear = base;
            dear.mtp_step_ms = 40;
            dear.draft_step_ms = 40;
            const many = try budget(cheap);
            const few = try budget(dear);
            try std.testing.expect(many > 0);
            try std.testing.expect(few < many); // the same chances, a step 800x dearer: fewer rows pay
        }

        /// The drafts a shared round of four streams budgets its first stream under `model`.
        fn budget(model: lanes.Model) !i64 {
            var cfg = try lanes.Config.init(test_alloc, model, model.exact_width, model.drafts);
            defer cfg.deinit(test_alloc);
            var fake: lanes.fake.Fake = .{ .gpa = test_alloc };
            defer fake.deinit();
            var clock: lanes.fake.FixedClock = .{};
            var e = lanes.Engine.init(test_alloc, &cfg, fake.backend(), clock.clock());
            defer e.deinit();
            e.alone = false;
            var streams: [4]lanes.Stream = undefined;
            var made: usize = 0;
            defer for (streams[0..made]) |*s| s.deinit(test_alloc);
            var who: [4]lanes.depth.Who = undefined;
            for (&streams, &who, 0..) |*s, *w, i| {
                s.* = try lanes.Stream.init(test_alloc, .{ .id = "priced", .prompt = &.{ 7, 13, @intCast(29 + i) }, .max_new = 64 });
                made += 1;
                @memset(try e.rule.rates(lanes.windows.who(s)), 0.95);
                w.* = lanes.windows.who(s);
            }
            var out: [4]i64 = undefined;
            try e.rule.budgets(&who, lanes.windows.probe(&e), false, &out);
            return out[0];
        }

        test "shared lane policy: measured shared rows price a round's fixed overhead where an empty table leaves the default" {
            var c: Costs = undefined;
            priced(&c, 32, 32, 0.1);
            const priced_model = costs.facts(true, true, &c, 6, 8, false);
            var plain = priced_model;
            plain.shared_costs = &.{};
            try std.testing.expectEqual(@as(f64, 8), try overhead(plain));
            const measured = try overhead(priced_model);
            // 20 ms at 16 rows, 9.6 ms of forward and 0.5 ms of head steps: 9.9 ms beyond both
            try std.testing.expectApproxEqAbs(@as(f64, 9.9), measured, 1e-9);
        }

        /// The fixed overhead a rule keeps for four streams after one timed 16-row round.
        fn overhead(model: lanes.Model) !f64 {
            var cfg = try lanes.Config.init(test_alloc, model, model.exact_width, model.drafts);
            defer cfg.deinit(test_alloc);
            var fake: lanes.fake.Fake = .{ .gpa = test_alloc };
            defer fake.deinit();
            var clock: lanes.fake.FixedClock = .{};
            var e = lanes.Engine.init(test_alloc, &cfg, fake.backend(), clock.clock());
            defer e.deinit();
            try e.rule.observeOverhead(4, 16, 20, false, 0.5);
            return e.rule.fixedMs(4, false);
        }

        /// Caller the sweep times: every pass starts at prefix end and overshooting it is the blocker.
        const Mock = struct {
            width_v: usize = 8,
            rows_v: usize = 32,
            shared_on: bool = true,
            lone_fed: usize = costs.scratch_prefix,
            shared_fed: usize = costs.scratch_prefix,
            post: usize = costs.scratch_prefix - 1,
            head_len: usize = costs.scratch_prefix - 1,
            passes: usize = 0,
            resets: usize = 0,
            finishes: usize = 0,
            chains: [2]usize = .{ 0, 0 },
            fail_at: usize = std.math.maxInt(usize),
            rewind: bool = true,
            rewind_head: bool = true,

            pub fn width(s: *Mock) usize {
                return s.width_v;
            }
            pub fn rows(s: *Mock) usize {
                return s.rows_v;
            }
            pub fn sharedOn(s: *Mock) bool {
                return s.shared_on;
            }
            pub fn reset(s: *Mock) void {
                s.resets += 1;
                if (!s.rewind) return;
                s.lone_fed = costs.scratch_prefix;
                s.shared_fed = costs.scratch_prefix;
                if (s.rewind_head) s.head_len = s.post;
            }
            pub fn lone(s: *Mock, n: usize) !f64 {
                return s.pass(n, &s.lone_fed, s.width_v);
            }
            pub fn shared(s: *Mock, n: usize) !f64 {
                return s.pass(n, &s.shared_fed, s.rows_v);
            }
            /// A chain from the post-prefill head rows: a two-row absorb, then one row a later draft.
            pub fn chained(s: *Mock, count: usize) !f64 {
                s.passes += 1;
                if (s.passes == s.fail_at) return error.Injected;
                if (s.head_len != s.post) return error.PositionMismatch; // a chain begun mid-row would refresh the head's graph
                s.head_len += 2 + count - 1;
                s.chains[@intFromBool(count > 1)] += 1;
                return 5 + 0.5 * @as(f64, @floatFromInt(count));
            }
            pub fn finish(s: *Mock) void {
                s.finishes += 1;
            }
            fn pass(s: *Mock, n: usize, fed: *usize, most: usize) !f64 {
                s.passes += 1;
                if (s.passes == s.fail_at) return error.Injected;
                if (fed.* + n > costs.scratch_prefix + most) return error.PromptTooLong;
                fed.* += n;
                return 10 + 0.5 * @as(f64, @floatFromInt(n));
            }
        };

        test "mock driver: two warm passes an anchor, resets before every pass, and ascending tables from the anchors" {
            var mock: Mock = .{};
            var c: Costs = .{};
            try costs.measure(&mock, &c);
            try std.testing.expectEqual(@as(usize, 1), mock.finishes);
            try std.testing.expectEqual(mock.passes, mock.resets); // one before every pass, the step included
            try std.testing.expectEqual(@as(usize, 77), mock.passes); // 6 lone x (2 warm + 7) + 1 shared x (2 + 3) + 18 step
            try std.testing.expectEqualSlices(usize, &.{ 9, 9 }, &mock.chains); // 2 warm + 7 timed of one and of eight
            try std.testing.expect(costs.valid(&c));
            try std.testing.expectEqual(@as(usize, 8), c.windows);
            try std.testing.expectEqual(@as(usize, 32), c.shareds);
            for (c.window[0..8], 0..) |x, i| try std.testing.expectApproxEqAbs(10 + 0.5 * @as(f64, @floatFromInt(i + 1)), x.ms, 1e-9);
            for (c.shared[0..8], c.window[0..8]) |x, w| try std.testing.expectEqual(w.ms, x.ms);
            for (c.shared[7..c.shareds], 8..) |x, r| try std.testing.expectApproxEqAbs(10 + 0.5 * @as(f64, @floatFromInt(r)), x.ms, 1e-9);
            try std.testing.expectEqual(@as(f64, 0.5), c.step_ms);
        }

        test "mock driver: a chain not rewound to the post-prefill rows is refused before it runs" {
            var mock: Mock = .{ .rewind_head = false };
            try std.testing.expectError(error.PositionMismatch, costs.measureStep(&mock));
            try std.testing.expectEqual(@as(usize, 2), mock.passes); // the first chain ran, the second found a moved head
            mock.rewind_head = true;
            mock.head_len = mock.post;
            mock.passes = 0;
            mock.resets = 0;
            try std.testing.expectEqual(@as(f64, 0.5), try costs.measureStep(&mock));
            try std.testing.expectEqual(@as(usize, 18), mock.resets);
            try std.testing.expectEqual(@as(usize, 18), mock.passes);
        }

        test "mock driver: a caller that never rewinds overruns its scratch, and the sweep still finishes" {
            var mock: Mock = .{ .rewind = false };
            var c: Costs = .{};
            try std.testing.expectError(error.PromptTooLong, costs.measure(&mock, &c));
            try std.testing.expectEqual(@as(usize, 1), mock.finishes);
        }

        test "mock driver: a failed pass still runs the caller's cleanup" {
            var mock: Mock = .{ .fail_at = 5 };
            var c: Costs = .{};
            try std.testing.expectError(error.Injected, costs.measure(&mock, &c));
            try std.testing.expectEqual(@as(usize, 1), mock.finishes);
            var narrow: Mock = .{ .width_v = 0 };
            try std.testing.expectError(error.UnsupportedLaneCosts, costs.measure(&narrow, &c));
            try std.testing.expectEqual(@as(usize, 1), narrow.finishes);
        }

        test "measured lane prices keep every stream's tokens the same, alone and shared, greedy and keyed" {
            var c: Costs = undefined;
            priced(&c, 24, 24, 0.2);
            const drafted = costs.facts(true, true, &c, 6, 8, false);
            const unpriced = costs.facts(true, true, null, 6, 8, false);
            var profile = costs.facts(true, false, null, 6, 8, false);
            costs.sharedMtp(&profile, false, 1);
            for ([_]?u64{ null, 1234 }) |seed| {
                const got = try tokens(drafted, seed);
                defer test_alloc.free(got);
                var plain = drafted;
                plain.mtp = false;
                plain.speculate = false;
                const serial = try tokens(plain, seed);
                defer test_alloc.free(serial);
                try std.testing.expectEqualSlices(u32, serial, got);
                const main_like = try tokens(unpriced, seed);
                defer test_alloc.free(main_like);
                try std.testing.expectEqualSlices(u32, serial, main_like);
                const restored = try tokens(profile, seed);
                defer test_alloc.free(restored);
                try std.testing.expectEqualSlices(u32, serial, restored);
            }
        }

        /// Four streams' tokens through the real lane core: prompted together, drafted or plain, and joined.
        fn tokens(model: lanes.Model, seed: ?u64) ![]u32 {
            var cfg = try lanes.Config.init(test_alloc, model, model.exact_width, model.drafts);
            defer cfg.deinit(test_alloc);
            var fake: lanes.fake.Fake = .{ .gpa = test_alloc };
            defer fake.deinit();
            var clock: lanes.fake.FixedClock = .{};
            var e = lanes.Engine.init(test_alloc, &cfg, fake.backend(), clock.clock());
            defer e.deinit();
            const streams = try test_alloc.alloc(lanes.Stream, 4);
            defer test_alloc.free(streams);
            var made: usize = 0;
            defer for (streams[0..made]) |*s| s.deinit(test_alloc);
            for (streams, 0..) |*s, i| {
                const ids = [_]u32{ 7, 13, @intCast(29 + i) };
                s.* = try lanes.Stream.init(test_alloc, .{ .id = "priced", .prompt = &ids, .max_new = 24, .eos = &.{}, .sampling = if (seed) |v| .{ .seed = v, .temperature = 1, .top_p = 0.95 } else null });
                made += 1;
                try e.addStream(s);
            }
            while (e.activeCount() > 0) try e.step();
            const out = try test_alloc.alloc(u32, streams.len * 24);
            errdefer test_alloc.free(out);
            for (streams, 0..) |s, i| {
                try std.testing.expectEqual(@as(usize, 24), s.emitted().len);
                @memcpy(out[i * 24 ..][0..24], s.emitted());
            }
            return out;
        }

        /// Every fact equal; a table by its length (the parent's are all empty).
        fn same(a: lanes.Model, b: lanes.Model) !void {
            inline for (@typeInfo(lanes.Model).@"struct".field_names) |name| {
                const x = @field(a, name);
                const y = @field(b, name);
                switch (@typeInfo(@TypeOf(x))) {
                    .pointer => try std.testing.expectEqual(x.len, y.len),
                    else => try std.testing.expectEqual(x, y),
                }
            }
        }

        test "lane prices: failed timing, other shapes, ranks and plain loads keep the guard" {
            const t = std.testing;
            var missing = costs.facts(true, true, null, 6, 8, false);
            costs.sharedMtp(&missing, true, 1);
            try t.expect(!missing.shared_heads and missing.shared_price_policy == .require_table);
            var ranked = costs.baseFacts(true, false, null, 6, 8, false);
            costs.sharedMtp(&ranked, false, 2);
            try t.expect(!ranked.shared_heads and ranked.shared_price_policy == .require_table);
            var plain = costs.facts(false, false, null, 6, 8, false);
            costs.sharedMtp(&plain, false, 1);
            try t.expect(!plain.shared_heads and plain.shared_price_policy == .require_table);
            if (flashnext_geom.isQwen4Moe(S)) {
                var qwen = costs.facts(true, false, null, 6, 8, false);
                costs.sharedMtp(&qwen, false, 1);
                try t.expect(!qwen.shared_heads and qwen.shared_price_policy == .require_table);
            }
        }

        test "lane prices: the loader's facts carry the untimed profile; one lane or two ranks serve the base facts" {
            for ([_]bool{ false, true }) |batched| {
                const base = costs.baseFacts(true, false, null, 6, 8, batched);
                const loaded = costs.facts(true, false, null, 6, 8, batched);
                if (flashnext_geom.isQwen4Moe(S)) {
                    try same(base, loaded);
                    continue;
                }
                try std.testing.expect(loaded.shared_heads and loaded.shared_price_policy == .flashnext_cuda_mtp);
                try same(loaded, loaded.servedBy(1, 8)); // the native host's default lanes
                try same(loaded, loaded.servedBy(1, 0));
                try same(base, loaded.servedBy(1, 1)); // the loader's one_stream
                try same(base, loaded.servedBy(2, 8));
                try same(base.servedBy(2, 8), base); // facts without the profile pass through
                try same(costs.baseFacts(true, true, null, 6, 8, batched), costs.facts(true, true, null, 6, 8, batched));
            }
        }

        test "lane prices: default Flash Next MTP can draft after admission with two live streams" {
            if (flashnext_geom.isQwen4Moe(S)) return;
            const t = std.testing;
            for ([_]bool{ true, false }) |batched| {
                var m = costs.facts(true, false, null, 6, 8, batched);
                costs.sharedMtp(&m, false, 1);
                var cfg = try lanes.Config.init(test_alloc, m, m.exact_width, m.drafts);
                defer cfg.deinit(test_alloc);
                try cfg.checkSharedPrices();
                try t.expect(cfg.shared_costs.empty() and cfg.node_probabilities);
                try t.expect(cfg.shared_heads and cfg.shared_price_policy == .flashnext_cuda_mtp);
                var bad = cfg;
                bad.allocate_shared_drafts = true;
                try t.expectError(error.UnpricedSharedDrafts, bad.checkSharedPrices());
                var fake = lanes.fake.Fake{ .gpa = test_alloc };
                defer fake.deinit();
                var clock = lanes.fake.FixedClock{};
                var e = lanes.Engine.init(test_alloc, &cfg, fake.backend(), clock.clock());
                defer e.deinit();
                var first = try lanes.Stream.init(test_alloc, .{ .id = "a", .prompt = &.{ 1, 2, 3 }, .max_new = 160 });
                defer first.deinit(test_alloc);
                var second = try lanes.Stream.init(test_alloc, .{ .id = "b", .prompt = &.{ 4, 5, 6 }, .max_new = 160 });
                defer second.deinit(test_alloc);
                try e.addStream(&first);
                try e.addStream(&second);
                try e.step();
                try t.expect(first.next.?.count > 0 and second.next.?.count > 0);
                try t.expectEqual(0, e.reprobe_clock);
            }
        }

        test "lane prices: base facts before the served MTP policy only use valid prices when requested" {
            const mtp = @import("cuda_mtp.zig").NS(S);
            var c: Costs = .{};
            priced(&c, 16, 32, 0.35);
            try std.testing.expect(costs.valid(&c));
            for ([_]bool{ false, true }) |batched| {
                // The parent's facts, as cuda_lanes.zig built them before prices.
                const parent: lanes.Model = .{
                    .exact_width = @intCast(mtp.window()),
                    .first_copy_rows = mtp.max_chain + 1,
                    .gpu_tokens = false,
                    .mtp = true,
                    .speculate = true,
                    .speculate_early = false,
                    .drafts = 8,
                    .draft_probabilities = true,
                    .streams_exact = true,
                    .hidden_rows = true,
                    .batch_rows = mtp.round_rows,
                    .max_streams = 32,
                    .draft_streams = batched,
                    .shared_heads = false,
                };
                try same(parent, costs.baseFacts(true, false, &c, 6, 8, batched));
                const on = costs.facts(true, true, &c, 6, 8, batched);
                try std.testing.expect(!on.draft_probabilities and on.window_costs.len == 16 and on.shared_costs.len == 32);
                try std.testing.expectEqual(@as(f64, 0.35), on.mtp_step_ms);
            }
        }

        test "lane prices: drainGraphs requires stream or context completion before clearing" {
            const Fake = struct {
                const Ev = enum { sync, ctx_sync, clear };
                var sync_fails = false;
                var ctx_fails = false;
                var events: [8]Ev = undefined;
                var len: usize = 0;
                fn push(ev: Ev) void {
                    if (len < events.len) {
                        events[len] = ev;
                        len += 1;
                    }
                }
                fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    push(.sync);
                    return if (sync_fails) cuda.abi.error_not_ready else 0;
                }
                fn ctxSync() callconv(.c) cuda.abi.Result {
                    push(.ctx_sync);
                    return if (ctx_fails) cuda.abi.error_not_ready else 0;
                }
                const Graphs = struct {
                    cleared: usize = 0,
                    pub fn clear(g: *@This(), _: std.mem.Allocator) void {
                        g.cleared += 1;
                        push(.clear);
                    }
                };
            };
            const prev = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5110));
            defer cuda.copy_source.setCurrent(prev);
            var d: cuda.Driver = undefined;
            d.api.cuStreamSynchronize = Fake.streamSync;
            d.api.cuCtxSynchronize = Fake.ctxSync;
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x11) };
            var g: Fake.Graphs = .{};

            // Both syncs fail: graphs stay un-cleared and drained is false so pending buffers cannot be freed.
            Fake.sync_fails = true;
            Fake.ctx_fails = true;
            Fake.len = 0;
            const both = costs.drainGraphs(stream, &g, test_alloc);
            try std.testing.expect(!both.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), both.err);
            try std.testing.expectEqual(@as(usize, 0), g.cleared);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.len]);

            // Context fallback succeeds: graphs clear after context sync and stream error still surfaces.
            Fake.ctx_fails = false;
            Fake.len = 0;
            const fallback = costs.drainGraphs(stream, &g, test_alloc);
            try std.testing.expect(fallback.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), fallback.err);
            try std.testing.expectEqual(@as(usize, 1), g.cleared);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync, .clear }, Fake.events[0..Fake.len]);

            // Stream sync succeeds: clears directly without context sync and returns no error.
            Fake.sync_fails = false;
            Fake.len = 0;
            const ok = costs.drainGraphs(stream, &g, test_alloc);
            try std.testing.expect(ok.drained and ok.err == null);
            try std.testing.expectEqual(@as(usize, 2), g.cleared);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .clear }, Fake.events[0..Fake.len]);
        }

        test "lane prices: TF_FLASHNEXT_TP_SHARED_MTP=1 admits TP=2 shared MTP rounds and keeps default off" {
            const root = @import("cuda_lane_costs.zig");
            const t = std.testing;
            defer root.tp_shared_mtp_state.store(0, .monotonic);
            const base = costs.baseFacts(true, false, null, 6, 8, true);
            const loaded = costs.facts(true, false, null, 6, 8, true);
            // Default off: TP=2 stays on base facts without shared head drafts.
            root.tp_shared_mtp_state.store(1, .monotonic);
            var off2 = base;
            costs.sharedMtp(&off2, false, 2);
            try t.expect(!off2.shared_heads and off2.shared_price_policy == .require_table);
            try same(base, loaded.servedByWith(2, 8, false));
            // Opt-in on: Flash Next TP=2 keeps shared MTP only for ranks==2 and lanes!=1.
            root.tp_shared_mtp_state.store(2, .monotonic);
            var on2 = base;
            costs.sharedMtp(&on2, false, 2);
            var on4 = base;
            costs.sharedMtp(&on4, false, 4);
            try t.expect(!on4.shared_heads and on4.shared_price_policy == .require_table);
            var req2 = base;
            costs.sharedMtp(&req2, true, 2);
            try t.expect(!req2.shared_heads and req2.shared_price_policy == .require_table);
            if (flashnext_geom.isQwen4Moe(S)) {
                try same(base, on2);
                try same(base, loaded.servedByWith(2, 8, true));
                return;
            }
            try t.expect(on2.shared_heads and on2.shared_price_policy == .flashnext_cuda_mtp);
            const served2 = loaded.servedByWith(2, 8, true);
            try same(loaded, served2);
            try same(loaded, loaded.servedByWith(2, 0, true));
            try same(base, loaded.servedByWith(2, 1, true));
            try same(base, loaded.servedByWith(4, 8, true));
            // End-to-end 2-stream shared round drafts both streams without reprobe when served at TP=2.
            var cfg = try lanes.Config.init(test_alloc, served2, served2.exact_width, served2.drafts);
            defer cfg.deinit(test_alloc);
            try cfg.checkSharedPrices();
            try t.expect(cfg.shared_heads and cfg.shared_price_policy == .flashnext_cuda_mtp);
            var fake = lanes.fake.Fake{ .gpa = test_alloc };
            defer fake.deinit();
            var clock = lanes.fake.FixedClock{};
            var e = lanes.Engine.init(test_alloc, &cfg, fake.backend(), clock.clock());
            defer e.deinit();
            var a = try lanes.Stream.init(test_alloc, .{ .id = "tp2-a", .prompt = &.{ 1, 2, 3 }, .max_new = 160 });
            defer a.deinit(test_alloc);
            var b = try lanes.Stream.init(test_alloc, .{ .id = "tp2-b", .prompt = &.{ 4, 5, 6 }, .max_new = 160 });
            defer b.deinit(test_alloc);
            try e.addStream(&a);
            try e.addStream(&b);
            try e.step();
            try t.expect(a.next.?.count > 0 and b.next.?.count > 0);
            try t.expectEqual(0, e.reprobe_clock);
        }
    };
}
