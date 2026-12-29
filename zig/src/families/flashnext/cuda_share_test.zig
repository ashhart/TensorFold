const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! TF_KV_SHARE on Flash Next: the load's decision and plan, lanes' own states, adopted pages, kept states.
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const kv = @import("core").kv_pool;
        const kp = @import("core").kv_prompts;
        const snap = @import("cuda_snap.zig").NS(S);
        const pages = @import("cuda_kv_lanes.zig").NS(S);
        const share = @import("cuda_lanes_share.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const snap_lanes = @import("cuda_lanes_snap.zig").NS(S);
        const E = prompt.Engine;
        const D = cuda.paging_test_device.Device;
        const t = std.testing;

        var queue: cuda.Stream = undefined;
        fn engine(d: *cuda.Driver) E {
            var e: E = undefined;
            e.driver = d;
            queue = .{ .d = d, .handle = D.stream };
            e.stream = &queue;
            e.eos = 0;
            e.round_graph = .{};
            e.heads = .full;
            return e;
        }

        /// TF_KV_SHARE's layout for a 64-token window of 16-token pages: each lane's states its own.
        fn ownLayout() kv.Layout {
            return pages.ownStates(pages.layout(64, 16, null, 0));
        }

        /// A sequence's own pieces: its DeltaNet conv windows and states, and its n-gram tail.
        fn ownPieces(seq: *const prompt.Seq) [3][]const cuda.DeviceBuffer {
            return .{ seq.conv, seq.state, (&seq.tail)[0..1] };
        }

        test "Flash Next share: the load decides once: states asked, pages, one rank, a prompt cache; else refused by name, or off" {
            const Decision = share.Decision;
            try t.expectEqual(Decision.on, try share.decide(4, 256, 1, null, null));
            try t.expectEqual(Decision.on, try share.decide(4, 256, 1, 2, false)); // KEEP_INPASS=0: cut at marks anyway
            // --prompt-cache-gib 0: no store, so share off, like other families without one; the host reads this
            try t.expectEqual(Decision.off, try share.decide(4, 256, 1, 0, null));
            try t.expectEqual(Decision.off, try share.decide(4, 256, 1, 0, true));
            try t.expectEqual(Decision.off, try share.decide(0, 256, 1, null, true)); // unset: off where it could keep
            try t.expectEqual(Decision.cannot, try share.decide(0, 256, 2, null, null)); // unset: never
            try t.expectEqual(Decision.cannot, try share.decide(0, 0, 1, null, null));
            try t.expectError(error.FlashNextShareNeedsPages, share.decide(4, 0, 1, null, null)); // never copies
            try t.expectError(error.FlashNextShareNeedsPages, share.decide(4, 0, 1, 0, null));
            try t.expectError(error.FlashNextShareOnRanks, share.decide(4, 256, 2, null, null));
            try t.expectError(error.FlashNextShareInPass, share.decide(4, 256, 1, null, true)); // never quietly ignored
        }

        test "Flash Next share: charged snapshots use the held-page representation" {
            const FakePool = struct {
                const Layout = struct {
                    pub fn pageBytes(_: @This()) usize {
                        return 4096;
                    }
                };
                layout: Layout = .{},
                pub fn blobPages(_: *const @This(), _: usize) usize {
                    return 9;
                }
            };
            const TestCuda = struct {
                kv: struct { share: bool, pool: ?*FakePool },
                snapshot_policy: snap_lanes.SnapshotPolicy = .full,
                engine: *E,
                head: ?*u8 = null,
                dflash: ?*u8 = null,
            };

            var pool: FakePool = .{};
            var d = D.driver();
            var e = engine(&d);
            defer cuda.completion.drain(&d, e.stream.*, "the test driver must drain before it leaves");
            var c: TestCuda = .{ .kv = .{ .share = true, .pool = &pool }, .engine = &e };
            var saved: share.Held = .{ .at = 16, .history = .{ 0, 0 }, .ids = &.{} };

            const callbacks = snap_lanes.Snaps(TestCuda);
            const charged = callbacks.charged(@ptrCast(&c), @ptrCast(&saved));
            try t.expectEqual(@as(u64, 9 * 4096), charged);
        }

        test "Flash Next share: at --parallel 1 the one stream's window is pages set aside first, under a page past its own window" {
            for ([_]usize{ 4096, 65536, prompt.max_tokens - pages.windowRows() }) |context| for ([_]?pages.Head{ null, .{ .draft_n = 32768, .rows = 2048 } }) |head| {
                const window = context + pages.windowRows();
                // unshared: the engine's own stream allocates its window whole (the load's stream_bytes)
                const alone = try prompt.seqBytesPaged(window, 0, .full) + if (head) |hd| Draft.bytes(window, hd.draft_n, hd.rows, .full) else 0;
                const base = pages.layout(context, 256, head, 0);
                const l = pages.ownStates(base);
                try t.expectEqual(base.fixed_bytes + base.run_bytes, l.fixed_bytes);
                try t.expectEqual(@as(usize, 0), l.runPages());
                const need = l.fixed_bytes + l.pages(window) * l.pageBytes();
                try t.expect(need > alone and need - alone < l.pageBytes()); // its window rounded up to pages
                // native's plan: served() takes the lane's fixed part (stream_bytes), the window's pages, then cache
                const p = try kv.plan(l, .{ .room = need - l.fixed_bytes, .engine = 0, .lanes = 1, .cache = 1 << 30, .window = window, .engine_paged = true, .kept_ppm = 1_000_000 });
                try t.expectEqual(@as(u32, 1), p.lanes);
                try t.expect(p.pages >= l.pages(window)); // a window-long prompt is admitted wherever it loads
                try t.expectError(error.NoStream, kv.plan(l, .{ .room = need - l.fixed_bytes - 1, .engine = 0, .lanes = 1, .window = window, .engine_paged = true }));
            };
        }

        test "Flash Next share: the engine's own stream is a lane too, each lane's states its own; off (no cache), the unshared pool" {
            var d = D.driver();
            var e = engine(&d);
            defer cuda.completion.drain(&d, e.stream.*, "the test driver must drain before it leaves");
            const l = pages.layout(64, 16, null, 0);
            for ([_]?f64{ null, 0 }) |cache| {
                const on = try share.decide(4, 16, 1, cache, null) == .on;
                var st: pages.State = .{ .layout = if (on) pages.ownStates(l) else l, .share = on };
                try st.attach(t.allocator, &e, 64, 2, 3 * l.runPages() + 16, null, null);
                defer st.pool.?.deinit();
                try t.expectEqual(@as(usize, if (on) 3 else 2), st.pool.?.lanes.len);
                for (st.pool.?.lanes) |x| try t.expectEqual(on, x.states != null);
                try t.expectEqual(on or pages.pagedOnly(), st.paged_only);
                try t.expectEqual(if (on or pages.pagedOnly()) pages.From.pool else pages.From.own, st.choose());
                try t.expectEqual(@as(usize, 0), st.pool.?.pool.census().leased); // no run claimed before an open
            }
        }

        test "Flash Next share: a lane's states are its own buffer; opens and closes move only their streams' pages" {
            const shared = ownLayout();
            var d = D.driver();
            var e = engine(&d);
            defer cuda.completion.drain(&d, e.stream.*, "the test driver must drain before it leaves");
            const p = try pages.Pool.initOn(t.allocator, &e, shared, 64, null, 2, 2 * shared.pages(64), true, null, null);
            defer p.deinit();
            try t.expect(p.fits(64));
            var a = try p.open(64);
            var b = try p.open(64);
            try t.expectEqual(2 * shared.pages(64), p.pool.census().leased);
            for ([_]*const prompt.Seq{ &a, &b }, p.lanes) |seq, x| { // the lanes in the order they opened
                const own = x.states.?;
                for (ownPieces(seq)) |group| for (group) |v| try t.expect(v.ptr >= own.ptr and v.ptr + v.len <= own.ptr + own.len);
                try t.expect(own.ptr + own.len <= p.arena.buf.ptr or own.ptr >= p.arena.buf.ptr + p.arena.buf.len);
            }
            try t.expect(!p.fits(1));
            try t.expectError(error.LaneMemory, p.open(1));
            try t.expect(p.close(&a));
            try t.expect(p.close(&b));
            const c = p.pool.census();
            try t.expectEqual(@as(usize, 0), c.leased);
            try t.expectEqual(@as(usize, 0), c.promised);
            try t.expectEqual(c.total, c.free);
        }

        test "Flash Next share: an open adopts the store's pages first and uploads them; a failure after gives each hold back once" {
            const shared = ownLayout();
            var d = D.driver();
            var e = engine(&d);
            defer cuda.completion.drain(&d, e.stream.*, "the test driver must drain before it leaves");
            const p = try pages.Pool.initOn(t.allocator, &e, shared, 64, null, 1, 8, true, null, null);
            defer p.deinit();
            var store: [2]u32 = undefined;
            try t.expect(p.pool.hold(&store)); // the tree's pages of a kept prompt
            defer for (store) |id| p.pool.release(id);
            // each plan holds them once more (prompt_radix's take); the open takes that hold or gives it back
            for ([_]usize{ 1 << 20, 16 }) |cap| { // past the pool's rows; fewer rows than the pages adopted
                for (store) |id| p.pool.retain(id);
                try t.expectError(error.PromptTooLong, p.openWith(cap, &store));
                try t.expectEqual(@as(u32, 1), p.pool.holders(store[0]));
            }
            var other: [5]u32 = undefined;
            try t.expect(p.pool.hold(&other)); // the rest of the pool held: 2 more pages cannot be promised
            for (store) |id| p.pool.retain(id);
            try t.expectError(error.LaneMemory, p.openWith(64, &store));
            try t.expectEqual(@as(u32, 1), p.pool.holders(store[1]));
            for (other) |id| p.pool.release(id);
            for ([_]usize{ 1, 2 }) |nth| { // the adopted entries' upload fails, or the table's next entries' after them
                for (store) |id| p.pool.retain(id);
                D.fail_wait_in = nth;
                try t.expect(if (p.openWith(64, &store)) |_| false else |_| true);
                for (store) |id| try t.expectEqual(@as(u32, 1), p.pool.holders(id));
                const c = p.pool.census();
                try t.expect(c.promised == 0 and c.leased == 0 and !p.lanes[0].used);
            }
            for (store) |id| p.pool.retain(id);
            var c = try p.openWith(64, &store);
            const ids = c.paged.?.ids;
            try t.expectEqual(shared.pages(64), ids.len);
            try t.expectEqualSlices(u32, &store, ids[0..2]);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ids), D.bytes(c.paged.?.table.ptr, 4 * ids.len));
            try t.expectEqual(@as(u32, 2), p.pool.holders(store[0]));
            try t.expectEqual(@as(usize, 0), p.pool.census().promised);
            for (store) |id| p.pool.retain(id);
            try t.expectError(error.LaneMemory, p.openWith(64, &store)); // no lane left
            try t.expectEqual(@as(u32, 2), p.pool.holders(store[0]));
            try t.expect(p.close(&c));
            try t.expectEqual(@as(u32, 1), p.pool.holders(store[0]));
            try t.expectEqual(@as(usize, 0), p.pool.census().leased);
        }

        /// A lane as share.Share reads it.
        const Lane = struct { seq: prompt.Seq, draft: ?Draft = null, dflash: ?dflash2.Lane = null, filled: ?usize = 0, shared: share.Lane = .{} };

        /// What share.Share reads of the backend: its pool and store, one lane for every stream, no head.
        const Host = struct {
            gpa: std.mem.Allocator,
            stream: cuda.Stream,
            engine: *E,
            kv: pages.State,
            one: *Lane,
            dflash: ?*dflash2.Drafter = null,

            pub fn lane(h: *Host, _: *lanes.Stream) !*Lane {
                return h.one;
            }
            pub fn ops(_: *Host) Ops {
                return .{};
            }
            const Ops = struct {
                pub fn flushLate(_: Ops, _: *prompt.Seq, _: anytype) !void {}
            };
        };

        test "Flash Next share: a kept state's own pieces land in held pages and come back at its mark; its pages wait for its copies" {
            const shared = ownLayout();
            var d = D.driver();
            var e = engine(&d);
            defer cuda.completion.drain(&d, e.stream.*, "the test driver must drain before it leaves");
            const held_n = kp.Blob.pagesFor(snap.ownBytes(.full), shared.pageBytes(), 1);
            const p = try pages.Pool.initOn(t.allocator, &e, shared, 64, null, 1, shared.pages(64) + held_n, true, null, null);
            defer p.deinit();
            var one: Lane = .{ .seq = try p.open(64) };
            defer _ = p.close(&one.seq);
            var host: Host = .{ .gpa = t.allocator, .stream = e.stream.*, .engine = &e, .kv = .{ .pool = p, .layout = shared, .share = true }, .one = &one };
            const Sh = share.Share(Host);
            const states = p.lanes[0].states.?;
            const live = D.bytes(states.ptr, states.len);
            for (live, 0..) |*x, i| x.* = @truncate(i *% 31 +% 7); // the stream's DeltaNet states and n-gram tail
            const want = try t.allocator.dupe(u8, live);
            defer t.allocator.free(want);
            one.seq.history = .{ 3, 4 };
            one.seq.fed = 32;
            const prompt_ids: [64]u32 = @splat(1);
            var s = try lanes.Stream.init(t.allocator, .{ .id = "k", .prompt = &prompt_ids, .max_new = 4 });
            defer s.deinit(t.allocator);
            var owner: share.Owner = .{ .s = &s };
            try t.expectError(error.NotAtMark, Sh.save(&host, &owner, 16));
            try t.expectEqual(@as(u32, 0), one.shared.kept); // a state counts only once it is kept
            const free = p.pool.available();
            const kept = try Sh.save(&host, &owner, 32);
            try t.expectEqual(@as(u32, 1), one.shared.kept);
            try t.expectEqual(held_n, kept.ids.len);
            try t.expectEqual(free - held_n, p.pool.available());
            try t.expectEqual(Sh.bytes(&host), kept.ids.len * shared.pageBytes()); // the store counts what save holds
            @memset(live, 0); // the lane reused: a resume at the mark puts its pieces back
            one.seq.history = .{ 0, 0 };
            one.seq.fed = 0;
            s.cached = 0;
            // a state not the plan's resume, or a resume without one, is refused at run time, the lane untouched
            try t.expectError(error.KeptStateMismatch, Sh.resumeAt(&host, &s, &one, &share.Begun{ .pending = kept, .from = 16 }));
            try t.expectError(error.KeptStateMismatch, Sh.resumeAt(&host, &s, &one, &share.Begun{ .from = 32 }));
            try t.expectEqual(@as(usize, 0), one.seq.fed);
            try Sh.resumeAt(&host, &s, &one, &share.Begun{ .pending = kept, .from = 32 });
            for (ownPieces(&one.seq)) |group| for (group) |v| {
                const at: usize = @intCast(v.ptr - states.ptr);
                try t.expectEqualSlices(u8, want[at..][0..v.len], live[at..][0..v.len]);
            };
            try t.expectEqual(@as(usize, 32), one.seq.fed);
            try t.expectEqual(@as(?usize, 32), one.filled);
            try t.expectEqual(@as(u32, 32), s.cached);
            try t.expectEqual([2]i64{ 3, 4 }, one.seq.history);
            const Watch = struct {
                var pool: *kv.Pool = undefined;
                var held: usize = 0;
                fn still() bool {
                    return pool.available() == held; // the pages a queued copy reads stay the store's until it is done
                }
            };
            Watch.pool = &p.pool;
            Watch.held = free - held_n;
            D.observe = Watch.still;
            defer D.observe = null;
            D.pending = true; // a copy out of its pages still queued
            Sh.drop(&host, kept);
            try t.expect(!D.pending and !D.early and D.proofs > 0);
            try t.expectEqual(free, p.pool.available());
        }

        test "Flash Next share: a drafter's kept state holds its rings in held pages; a drafting lane never resumes without them" {
            const shared = ownLayout();
            var d = D.driver();
            var e = engine(&d);
            defer cuda.completion.drain(&d, e.stream.*, "the test driver must drain before it leaves");
            const held_n = kp.Blob.pagesFor(snap.ownBytes(.full), shared.pageBytes(), 1);
            const ring_n = kp.Blob.pagesFor(dflash2.ringBytes(), shared.pageBytes(), 1);
            const p = try pages.Pool.initOn(t.allocator, &e, shared, 64, null, 1, shared.pages(64) + held_n + ring_n, true, null, null);
            defer p.deinit();
            var one: Lane = .{ .seq = try p.open(64), .dflash = try dflash2.Lane.init(&d, 64) };
            defer _ = p.close(&one.seq);
            defer one.dflash.?.deinit();
            var drafter: dflash2.Drafter = undefined; // never read: the store asks only whether one is loaded
            var host: Host = .{ .gpa = t.allocator, .stream = e.stream.*, .engine = &e, .kv = .{ .pool = p, .layout = shared, .share = true }, .one = &one, .dflash = &drafter };
            const Sh = share.Share(Host);
            const dl = &one.dflash.?;
            const want = try t.allocator.alloc(u8, dflash2.ringBytes());
            defer t.allocator.free(want);
            var at: usize = 0;
            for (dl.k, dl.v) |k, v| for ([_]cuda.DeviceBuffer{ k, v }) |b| { // each ring's rows, told apart
                for (D.bytes(b.ptr, b.len), 0..) |*x, i| x.* = @truncate((at + i) *% 13 +% 5);
                @memcpy(want[at..][0..b.len], D.bytes(b.ptr, b.len));
                at += b.len;
            };
            try t.expectEqual(want.len, at);
            one.seq.fed = 32;
            dl.from = 5;
            dl.end = 30;
            const prompt_ids: [64]u32 = @splat(1);
            var s = try lanes.Stream.init(t.allocator, .{ .id = "k", .prompt = &prompt_ids, .max_new = 4 });
            defer s.deinit(t.allocator);
            var owner: share.Owner = .{ .s = &s };
            try t.expectError(error.NotAtMark, Sh.save(&host, &owner, 32)); // the rings' rows end short of the mark
            dl.end = 32;
            const free = p.pool.available();
            const kept = try Sh.save(&host, &owner, 32);
            try t.expectEqual(ring_n, kept.ring.len);
            try t.expectEqual(free - held_n - ring_n, p.pool.available());
            // the store counts the rings
            try t.expectEqual(Sh.bytes(&host), (kept.ids.len + kept.ring.len) * shared.pageBytes());
            for (dl.k, dl.v) |k, v| for ([_]cuda.DeviceBuffer{ k, v }) |b| @memset(D.bytes(b.ptr, b.len), 0);
            dl.resetAt(0);
            one.seq.fed = 0;
            // a state kept by a lane without a drafter
            var ringless: share.Held = .{ .at = 32, .history = .{ 0, 0 }, .ids = kept.ids };
            try t.expectError(error.KeptStateMismatch, Sh.resumeAt(&host, &s, &one, &share.Begun{ .pending = &ringless, .from = 32 }));
            try t.expectEqual(@as(usize, 0), one.seq.fed);
            try Sh.resumeAt(&host, &s, &one, &share.Begun{ .pending = kept, .from = 32 });
            at = 0;
            for (dl.k, dl.v) |k, v| for ([_]cuda.DeviceBuffer{ k, v }) |b| {
                try t.expectEqualSlices(u8, want[at..][0..b.len], D.bytes(b.ptr, b.len));
                at += b.len;
            };
            try t.expectEqual(@as(u64, 5), dl.from);
            try t.expectEqual(@as(u64, 32), dl.end);
            Sh.drop(&host, kept);
            try t.expectEqual(free, p.pool.available());
        }

        test "Flash Next share: a keep whose table upload fails fails the pass, its lease still its own pages; else they swap" {
            const shared = ownLayout();
            var d = D.driver();
            var e = engine(&d);
            defer cuda.completion.drain(&d, e.stream.*, "the test driver must drain before it leaves");
            const p = try pages.Pool.initOn(t.allocator, &e, shared, 64, null, 1, 2 * shared.pages(64), true, null, null);
            defer p.deinit();
            var one: Lane = .{ .seq = try p.open(64) };
            defer _ = p.close(&one.seq);
            var tree: [2]u32 = undefined; // the store's pages of the same 32 tokens, kept by an earlier pass
            try t.expect(p.pool.hold(&tree));
            defer for (tree) |id| p.pool.release(id);
            const Store = struct { // the store holds those rows: `path` names its pages, which replace the lane's
                var held: []const u32 = &.{};
                fn begin(_: *anyopaque, _: kp.Query, _: u32, _: []const u32, _: *anyopaque, _: *std.ArrayList(u32)) anyerror!kp.Plan {
                    return .{};
                }
                fn keep(_: *anyopaque, _: kp.Query, _: u32, _: *anyopaque, _: []const u32, path: []u32) usize {
                    @memcpy(path, held[0..path.len]);
                    return path.len;
                }
                fn report(_: *anyopaque, _: usize, _: u32, _: u64) void {}
                fn free(_: *anyopaque, _: []const u32) void {}
                const vtable: kp.Prompts.VTable = .{ .begin = begin, .keep = keep, .report = report, .free = free };
            };
            Store.held = &tree;
            var ctx: u8 = 0;
            var host: Host = .{ .gpa = t.allocator, .stream = e.stream.*, .engine = &e, .kv = .{ .pool = p, .layout = shared, .share = true, .prompts = .{ .ctx = &ctx, .vtable = &Store.vtable } }, .one = &one };
            const prompt_ids: [64]u32 = @splat(1);
            var s = try lanes.Stream.init(t.allocator, .{ .id = "k", .prompt = &prompt_ids, .max_new = 4 });
            defer s.deinit(t.allocator);
            one.shared.query = kp.Query.of(&prompt_ids);
            one.shared.marks = &.{32};
            const Sh = share.Share(Host);
            const mine = try t.allocator.dupe(u32, one.seq.paged.?.ids[0..2]);
            defer t.allocator.free(mine);
            D.fail_wait_in = 1; // the table's upload never completes
            try t.expect(if (Sh.reached(&host, &s, &one, 32, false)) |_| false else |_| true);
            try t.expectEqualSlices(u32, mine, one.seq.paged.?.ids[0..2]); // the lease still holds its own pages
            try t.expectEqual(@as(u32, 1), p.pool.holders(tree[0]));
            try Sh.reached(&host, &s, &one, 32, false);
            try t.expectEqualSlices(u32, &tree, one.seq.paged.?.ids[0..2]); // store's pages, held twice
            try t.expectEqual(@as(u32, 2), p.pool.holders(tree[0]));
        }

        test "Flash Next share: a pass's start gives back pages, its query's images and its marks when no lane took them" {
            var pool = try kv.Pool.init(t.allocator, 8, 1);
            defer pool.deinit();
            var store: [2]u32 = undefined;
            try t.expect(pool.hold(&store));
            defer for (store) |id| pool.release(id);
            for ([_]bool{ false, true }) |opened| {
                for (store) |id| pool.retain(id);
                const ims = try t.allocator.alloc(kp.Image, 1);
                ims[0] = .{ .at = 1, .tokens = 4, .gh = 2, .gw = 2, .hash = 0xa };
                var b: share.Begun = .{ .lane = .{ .images = ims, .marks = try t.allocator.dupe(u32, &.{ 256, 512 }) }, .from = 128 };
                errdefer b.deinit(t.allocator, null);
                try b.adopt.appendSlice(t.allocator, &store);
                var lane: share.Lane = .{};
                defer lane.deinit(t.allocator);
                if (opened) {
                    try t.expectEqualSlices(u32, &store, b.pages()); // reading them takes nothing
                    try t.expect(!b.taken);
                    b.handed(); // the lane's open holds them from here
                    lane = b.take();
                    try t.expectEqual(@as(u32, 128), b.from);
                    try t.expectEqual(@as(u64, 0xa), lane.images[0].hash);
                }
                b.deinit(t.allocator, &pool);
                try t.expectEqual(@as(u32, if (opened) 2 else 1), pool.holders(store[0]));
                if (opened) for (store) |id| pool.release(id); // the lane's close
            }
        }

        test "Flash Next share: a drafting stream's prompts live apart; logprobs, lessons, odd keys and unkeyed images keep none" {
            const prompt_ids = [_]u32{ 5, 6, 7, 8 };
            const starts = [_]u32{ 1, 3 };
            var s = try lanes.Stream.init(t.allocator, .{ .id = "q", .prompt = &prompt_ids, .max_new = 4, .message_starts = &starts });
            defer s.deinit(t.allocator);
            s.cache_salt = 9;
            const plain = share.query(&s, false, &.{}).?;
            const drafting = share.query(&s, true, &.{}).?;
            try t.expectEqualSlices(u32, &prompt_ids, plain.key);
            try t.expectEqualSlices(u32, plain.key, drafting.key);
            try t.expectEqualSlices(u32, &starts, plain.message_starts); // the store keeps the latest, page-floored
            try t.expect(plain.namespace != drafting.namespace);
            try t.expectEqual(@as(?u64, 9), drafting.salt);
            const key = [_]u32{ 1, 2, 3, 4 };
            s.key = &key;
            try t.expectEqualSlices(u32, &key, share.query(&s, false, &.{}).?.key);
            s.key = key[0..3];
            try t.expect(share.query(&s, false, &.{}) == null);
            s.key = &.{};
            s.prompt_logprobs = 1;
            try t.expect(share.query(&s, false, &.{}) == null);
            s.prompt_logprobs = null;
            s.untaught = true;
            try t.expect(share.query(&s, false, &.{}) == null);
            s.untaught = false;
            // an image prompt keeps under the server's content key, its pictures compared by place, grid and hash
            const image = [_]@typeInfo(@TypeOf(s.images)).pointer.child{.{ .pixels = &.{}, .gh = 2, .gw = 2, .at = 1, .tokens = 4, .hash = 0xa }};
            s.images = &image;
            try t.expect(share.query(&s, true, &.{}) == null); // its placeholder words alone name no picture
            s.key = &key;
            const ims = try kp.images(t.allocator, s.images);
            defer t.allocator.free(ims);
            const q = share.query(&s, true, ims).?;
            try t.expectEqualSlices(u32, &key, q.key);
            try t.expectEqual(@as(u64, 0xa), q.images[0].hash);
        }

        test "Flash Next share: TF_KV_SHARE on ranks, without pages, with in-pass keeps or state pages is refused at load; a drafter shares" {
            if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
            const env = @import("sys").env;
            const names = [_][*:0]const u8{ "TF_KV_SHARE", "TF_FLASHNEXT_KV_PAGES", "TF_FLASHNEXT_KEEP_INPASS", "TF_FLASHNEXT_STATE_PAGES" };
            var before: [names.len]?[:0]u8 = @splat(null);
            defer {
                for (names, before) |n, b| {
                    if (b) |v| {
                        _ = env.setenv(n, v, 1);
                        t.allocator.free(v);
                    } else _ = env.unsetenv(n);
                }
            }
            for (names, &before) |n, *b| b.* = if (std.c.getenv(n)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
            // every driver entry point undefined: the refusal comes before the first call
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            const Case = struct { share: ?[*:0]const u8, pages: ?[*:0]const u8, tp: usize, cache: ?f64 = null, in_pass: ?[*:0]const u8 = null, drafter: ?[]const u8 = null, state: ?[*:0]const u8 = null, refused: ?anyerror };
            for ([_]Case{
                .{ .share = "4", .pages = null, .tp = 1, .refused = error.FlashNextShareNeedsPages },
                .{ .share = "4", .pages = null, .tp = 1, .cache = 0, .refused = error.FlashNextShareNeedsPages },
                .{ .share = "4", .pages = "256", .tp = 2, .refused = error.FlashNextShareOnRanks },
                .{ .share = "4", .pages = null, .tp = 2, .refused = error.FlashNextShareOnRanks },
                .{ .share = null, .pages = "256", .tp = 2, .refused = null },
                .{ .share = "4", .pages = "256", .tp = 1, .refused = null },
                .{ .share = "4", .pages = "256", .tp = 1, .in_pass = "1", .refused = error.FlashNextShareInPass },
                .{ .share = "4", .pages = "256", .tp = 1, .in_pass = "0", .refused = null },
                .{ .share = "4", .pages = "256", .tp = 1, .in_pass = "1", .cache = 0, .refused = null }, // off
                .{ .share = null, .pages = "256", .tp = 1, .in_pass = "1", .refused = null },
                .{ .share = "4", .pages = "256", .tp = 1, .drafter = "df2", .refused = null }, // its rings keep too
                .{ .share = null, .pages = "256", .tp = 1, .drafter = "df2", .refused = null }, // DFlash2 on pages
                .{ .share = "4", .pages = "256", .tp = 1, .state = "1", .refused = error.FlashNextStatePagesWithShare },
                .{ .share = "4", .pages = "256", .tp = 1, .cache = 0, .state = "1", .refused = null }, // off
                // pieces without TF_KV_SHARE
                .{ .share = null, .pages = "256", .tp = 1, .state = "1", .refused = null },
            }) |c| {
                for (names, [_]?[*:0]const u8{ c.share, c.pages, c.in_pass, c.state }) |n, v| _ = if (v) |x| env.setenv(n, x, 1) else env.unsetenv(n);
                const F = @import("cuda_launch.zig").native;
                if (c.drafter != null and !F.takes_drafter) continue; // --drafter: a -Dflashnext-qwen4-moe build's cases
                const got = F.open(t.allocator, t.io, &ctx, "no-such-checkpoint", null, .{ .context = 4096, .drafts = c.drafter != null, .drafter = c.drafter, .tp = c.tp, .prompt_cache_gib = c.cache });
                const named = [_]anyerror{ error.FlashNextShareOnRanks, error.FlashNextShareNeedsPages, error.FlashNextShareInPass, error.FlashNextStatePagesWithShare };
                // a drafter's case passes the pages gate too
                if (c.refused) |e| try t.expectError(e, got) else try t.expect(if (got) |_| false else |e| std.mem.indexOfScalar(anyerror, &named, e) == null and (c.drafter == null or e != error.FlashNextPagesUnsupported));
            }
        }
    };
}
