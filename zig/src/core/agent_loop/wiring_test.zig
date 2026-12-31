//! Live integration tests for agent_loop wiring into lanes and LaneHost.
const std = @import("std");
const api = @import("../engine_api.zig");
const lanes = @import("lanes");
const pc = @import("../prompt_cache.zig");
const host_mod = @import("../lane_host.zig");
const prefix_mod = @import("../lane_host_prefix.zig");
const end_mod = @import("../lane_host_end.zig");
const admit_mod = @import("../lane_host_admit.zig");
const wiring = @import("runtime_wiring.zig");

const LaneHost = host_mod.LaneHost;
const Job = LaneHost.Job;
const t = std.testing;

fn makeLaneConfig(gpa: std.mem.Allocator) !lanes.Config {
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    return lanes.Config.init(gpa, .{
        .exact_width = 16,
        .gpu_tokens = true,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 4,
        .window_costs = &costs,
        .mtp_step_ms = 0.5,
        .hidden_rows = true,
        .batch_rows = 32,
        .max_streams = 8,
        .draft_streams = true,
    }, 16, 15);
}

const SwapStub = struct {
    fake: lanes.fake.Fake,
    free_pages: u32 = 64,
    evicts: u32 = 0,
    restores: u32 = 0,
    drops: u32 = 0,
    next_swap_id: u64 = 1,

    fn backend(self: *SwapStub) lanes.backend.Backend {
        const base = self.fake.backend();
        const Wrap = struct {
            var vt: lanes.backend.Backend.VTable = undefined;
            fn selfPtr(ptr: *anyopaque) *SwapStub {
                return @ptrCast(@alignCast(ptr));
            }
            fn streamPages(_: *anyopaque, _: *lanes.Stream) u32 {
                return 4;
            }
            fn poolStats(ptr: *anyopaque) lanes.backend.PoolStats {
                return .{ .total_pages = 64, .free_pages = selfPtr(ptr).free_pages };
            }
            fn evictLane(ptr: *anyopaque, _: *lanes.Stream) anyerror!lanes.backend.SwapHandle {
                const s = selfPtr(ptr);
                s.evicts += 1;
                const id = s.next_swap_id;
                s.next_swap_id += 1;
                return .{ .ptr = @ptrFromInt(id * 16), .pages = 4, .digest = @splat(@intCast(id & 0xff)) };
            }
            fn restoreLane(ptr: *anyopaque, _: *lanes.Stream, _: lanes.backend.SwapHandle) anyerror!void {
                selfPtr(ptr).restores += 1;
            }
            fn dropSwap(ptr: *anyopaque, _: lanes.backend.SwapHandle) void {
                selfPtr(ptr).drops += 1;
            }
            fn make(orig: lanes.backend.Backend.VTable) *const lanes.backend.Backend.VTable {
                vt = orig;
                vt.stream_pages = streamPages;
                vt.pool_stats = poolStats;
                vt.evict_lane = evictLane;
                vt.restore_lane = restoreLane;
                vt.drop_swap = dropSwap;
                return &vt;
            }
        };
        var out = base;
        out.ptr = self;
        out.vtable = Wrap.make(base.vtable.*);
        return out;
    }
};

fn noopEmit(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

fn dummySink() api.Sink {
    return .{ .ctx = undefined, .event = noopEmit };
}

fn makeDummyStore(gpa: std.mem.Allocator, dummy: *u8) pc.Store {
    const DummySnap = struct {
        fn bytes(_: *anyopaque, _: u32) u64 {
            return 1024;
        }
        fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
            return @ptrFromInt(16);
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
        fn drop(_: *anyopaque, _: pc.Saved) void {}
    };
    return pc.Store.init(gpa, .{
        .ptr = dummy,
        .vtable = &.{
            .bytes = DummySnap.bytes,
            .save = DummySnap.save,
            .restore = DummySnap.restore,
            .drop = DummySnap.drop,
        },
    }, .{ .min_gap = 16 }, 1 << 20);
}

test "agent loop wiring: adaptive cap below probe_rows under lone-cost calibration stays in bounds" {
    const gpa = t.allocator;
    var fake: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var cfg = try makeLaneConfig(gpa);
    defer cfg.deinit(gpa);
    cfg.lone_cost_tile = 4;
    cfg.timed = true;
    cfg.plain_guard = true;
    cfg.node_probabilities = false;
    cfg.draft_confidence = null;

    var eng = lanes.Engine.init(gpa, &cfg, fake.backend(), clk.clock());
    defer eng.deinit();
    eng.alone = true;

    var s = try lanes.Stream.init(gpa, .{ .id = "probe-cap", .prompt = &.{ 1, 2, 3 }, .max_new = 32 });
    defer s.deinit(gpa);
    s.pending = 7;
    s.drafts = true;
    s.next = .{ .count = 4 };
    s.depth = .{ .p = try gpa.dupe(f64, &.{ 0.9, 0.8, 0.7, 0.6 }), .probe = 4 };

    var adapter = try wiring.AdaptiveDraftAdapter.init(.{ .max_draft_tokens = 2, .min_active_draft_tokens = 2 }, .{ .code_symbol_ratio_bps = 3_000 });
    s.draft_budget = adapter.draftBudget();

    var plans = [_]lanes.windows.Plan{try lanes.windows.plan(&eng, &s, null)};
    try t.expectEqual(@as(usize, 2), plans[0].count());
    try t.expectEqual(@as(?u32, 2), plans[0].probe_rows);
    try lanes.windows.allocate(&eng, &plans);
    try t.expect(plans[0].count() <= 2);

    // Direct keepProbe defense-in-depth clamp when probe_rows exceeds retained plan count.
    plans[0].probe_rows = 9;
    var counts = [_]u32{1};
    lanes.windows.keepProbe(&plans[0], &counts);
    try t.expect(counts[0] <= plans[0].count());
}

test "agent loop wiring: adaptive budget zero suppresses chain, tree, draft_hint, and context_copy proposals" {
    const gpa = t.allocator;
    var fake: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var cfg = try makeLaneConfig(gpa);
    defer cfg.deinit(gpa);

    var eng = lanes.Engine.init(gpa, &cfg, fake.backend(), clk.clock());
    defer eng.deinit();
    eng.alone = true;

    var zero_adapter = try wiring.AdaptiveDraftAdapter.init(.{ .max_draft_tokens = 0 }, .{ .code_symbol_ratio_bps = 3_000 });
    var two_adapter = try wiring.AdaptiveDraftAdapter.init(.{ .max_draft_tokens = 2, .min_active_draft_tokens = 2 }, .{ .code_symbol_ratio_bps = 3_000 });

    var s = try lanes.Stream.init(gpa, .{ .id = "cap-all", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 32 });
    defer s.deinit(gpa);
    s.pending = 7;
    s.drafts = true;

    // Tree with 2-word row masks, grafts, and probe_rows: cap 2 keeps exact mask words; cap 0 clears drafts.
    const tree_tokens = [_]u32{ 11, 12, 13, 14 };
    const tree_parents = [_]i32{ -1, 0, 0, 1 };
    const masks = [_]u32{ 0x10, 0x11, 0x20, 0x21, 0x30, 0x31, 0x40, 0x41, 0x50, 0x51 };
    const recalled = [_]bool{ true, false };
    var p_tree: lanes.windows.Plan = .{
        .stream = &s,
        .position = 4,
        .kind = .head,
        .tokens = &tree_tokens,
        .parents = &tree_parents,
        .masks = &masks,
        .branch_from = 3,
        .graft_recalled = &recalled,
        .probe_rows = 4,
    };
    s.draft_budget = two_adapter.draftBudget();
    try lanes.window_cut.applyDraftBudget(eng.arena.allocator(), &s, &p_tree);
    try t.expectEqual(@as(usize, 2), p_tree.count());
    try t.expectEqualSlices(u32, &.{ 0x10, 0x11, 0x20, 0x21, 0x30, 0x31 }, p_tree.masks);
    try t.expectEqual(@as(?u32, 2), p_tree.probe_rows);
    try t.expectEqual(@as(u32, 0), p_tree.branch_from);

    s.draft_budget = zero_adapter.draftBudget();
    try lanes.window_cut.applyDraftBudget(eng.arena.allocator(), &s, &p_tree);
    try t.expectEqual(@as(usize, 0), p_tree.count());
    try t.expectEqual(lanes.windows.Kind.none, p_tree.kind);
    try t.expect(p_tree.parents == null);
    try t.expectEqualSlices(u32, &.{ 0x10, 0x11 }, p_tree.masks);
    try t.expectEqual(@as(?u32, null), p_tree.probe_rows);

    // Live Engine.step with draft_hint and SuffixLookup under zero cap emits 0 drafted tokens and exact output.
    const ForcedHint = struct {
        want: []const u32,
        at: usize = 0,
        fn cast(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn accept(ptr: *anyopaque, tok: u32) anyerror!bool {
            const self = cast(ptr);
            if (self.at >= self.want.len or tok != self.want[self.at]) return false;
            self.at += 1;
            return true;
        }
        fn rollback(ptr: *anyopaque, n: usize) anyerror!void {
            cast(ptr).at -|= n;
        }
        fn terminated(ptr: *anyopaque) bool {
            const self = cast(ptr);
            return self.at >= self.want.len;
        }
        fn fill(_: *anyopaque, words: []u32) anyerror!void {
            @memset(words, std.math.maxInt(u32));
        }
        fn drafts(ptr: *anyopaque, out: []u32) anyerror!usize {
            const self = cast(ptr);
            const n = @min(out.len, self.want.len -| self.at);
            @memcpy(out[0..n], self.want[self.at..][0..n]);
            return n;
        }
        fn free(_: *anyopaque) void {}
    };
    var fh: ForcedHint = .{ .want = &.{ 55, 56, 57 } };
    var hint_obj = lanes.draft_hint.Hint.init(.{
        .ptr = &fh,
        .vtable = &.{ .accept = ForcedHint.accept, .rollback = ForcedHint.rollback, .terminated = ForcedHint.terminated, .fill = ForcedHint.fill, .drafts = ForcedHint.drafts, .free = ForcedHint.free },
    }, null, .{});
    defer hint_obj.deinit();

    var proposer = try lanes.SuffixLookup.init(gpa, .{});
    defer proposer.deinit();
    var s2 = try lanes.Stream.init(gpa, .{ .id = "hint-zero", .prompt = &.{ 1, 2, 3, 4, 1, 2, 3, 4 }, .max_new = 4 });
    defer s2.deinit(gpa);
    s2.drafts = true;
    s2.proposer = proposer.proposer();
    s2.draft_hint = &hint_obj;
    s2.draft_budget = zero_adapter.draftBudget();
    try eng.addStream(&s2);
    _ = try eng.step();
    try t.expectEqual(@as(u64, 0), s2.drafted);
    try t.expectEqual(@as(u64, 1), zero_adapter.controller.total_rounds);
}

test "agent loop wiring: real LaneHost cancel, timeout, and failed join retain zero prefix jobs over 100 waves" {
    const gpa = t.allocator;
    var fake: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var cfg = try makeLaneConfig(gpa);
    defer cfg.deinit(gpa);
    var dummy: u8 = 0;
    var store = makeDummyStore(gpa, &dummy);
    defer store.deinit();

    var core_eng = lanes.Engine.init(gpa, &cfg, fake.stepped(), clk.clock());
    defer core_eng.deinit();
    var h: LaneHost = .{
        .gpa = gpa,
        .io = t.io,
        .core = &core_eng,
        .info_ = .{ .name = "test-model", .lanes = 4, .prefill_step = 256, .prompt_cache = true },
        .cache = &store,
    };
    defer {
        @import("../lane_host_status.zig").freeSlots(&h); // frees the prefix waits as well
        h.filling.deinit(gpa);
        h.queued.deinit(gpa);
        h.admitted.deinit(gpa);
        h.cancels.deinit(gpa);
    }

    var prompt_buf: [512]u32 = @splat(1);
    const marks_arr = [_]u32{ 256, 511 };

    // 100 waves > default 64-job coordinator cap: verify zero leaks across cancel, timeout, and leader abort.
    for (0..100) |wave| {
        prompt_buf[0] = @intCast(wave + 10);
        prompt_buf[1] = @intCast(wave + 1000);
        const req: api.Request = .{ .prompt = &prompt_buf, .max_tokens = 16, .cache_salt = 7, .salted = true };

        const leader = try gpa.create(Job);
        leader.* = .{ .host = &h, .id = @intCast(wave * 10 + 1), .request = &req, .sink = dummySink(), .started = true, .cut = .{511} };
        leader.marks = try gpa.dupe(u32, &marks_arr);
        leader.key = try gpa.alloc(u32, 0);
        leader.stream = try lanes.Stream.init(gpa, .{ .id = "ldr", .prompt = &prompt_buf, .max_new = 16 });
        leader.proposer = try lanes.SuffixLookup.init(gpa, .{});
        try h.filling.append(gpa, leader);
        try h.admitted.append(gpa, leader);

        const waiter = try gpa.create(Job);
        waiter.* = .{ .host = &h, .id = @intCast(wave * 10 + 2), .request = &req, .sink = dummySink() };
        waiter.marks = try gpa.alloc(u32, 0);
        waiter.key = try gpa.alloc(u32, 0);
        try h.queued.append(gpa, waiter);

        const joined = prefix_mod.waits(&h, waiter);
        try t.expect(joined);
        try t.expect(waiter.prefix.whole);
        try t.expect(waiter.prefix.waiter_ticket != null);
        try t.expectEqual(@as(usize, 1), h.prefix.inflight.activeJobs());

        if (wave < 40) {
            // Real queued waiter cancellation via takeCancels -> h.finish -> ledger.release -> prefix.retireJob.
            try h.cancels.append(gpa, waiter.id);
            end_mod.takeCancels(&h);
            try t.expectEqual(@as(usize, 0), h.queued.items.len);
            try t.expectEqual(@as(usize, 0), h.prefix.inflight.activeJobs());
            try t.expectEqual(@as(usize, 0), h.prefix.inflight.leaderCount());
            _ = h.filling.pop();
            _ = h.admitted.pop();
            h.finish(leader, .stop, "");
        } else if (wave < 80) {
            // Real waiter timeout via prefix_mod.release must immediately drop both waiter and abandoned leader.
            h.prefix.ns = 1;
            waiter.prefix.since = 0;
            prefix_mod.release(&h);
            try t.expect(waiter.prefix.leader == null);
            try t.expect(waiter.prefix.waiter_ticket == null);
            try t.expectEqual(@as(usize, 0), h.prefix.inflight.activeJobs());
            try t.expectEqual(@as(usize, 0), h.prefix.inflight.leaderCount());
            _ = h.queued.pop();
            h.finish(waiter, .cancelled, "");
            _ = h.filling.pop();
            _ = h.admitted.pop();
            h.finish(leader, .stop, "");
            h.prefix.ns = @as(i96, prefix_mod.Wait.default_ms) * std.time.ns_per_ms;
        } else {
            // Real leader cancellation while waiter is queued via takeCancels + prefix_mod.release.
            try h.cancels.append(gpa, leader.id);
            end_mod.takeCancels(&h);
            try t.expectEqual(@as(usize, 0), h.prefix.inflight.activeJobs());
            prefix_mod.release(&h);
            try t.expect(waiter.prefix.leader == null);
            try t.expect(waiter.prefix.waiter_ticket == null);
            try t.expectEqual(@as(usize, 0), h.prefix.inflight.leaderCount());
            _ = h.queued.pop();
            h.finish(waiter, .cancelled, "");
        }
    }
    try t.expectEqual(@as(u64, 40), h.prefix.timeouts);
    try t.expectEqual(@as(usize, 0), h.prefix.inflight.activeJobs());
    try t.expectEqual(@as(usize, 0), h.prefix.inflight.leaderCount());

    // Failed join right after fresh leader creation (OOM on waiter registration) must roll back cleanly.
    var tracker: wiring.InflightPrefixTracker = .{};
    defer tracker.deinit();
    var failing_alloc = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 2 });
    const rev = wiring.modelRevisionHash(h.info_);
    const failed_ticket = tracker.registerOrJoin(failing_alloc.allocator(), 0xdeadbeef, 999, 1000, rev, &prompt_buf, 123);
    try t.expect(failed_ticket == null);
    try t.expectEqual(@as(usize, 0), tracker.activeJobs());
    try t.expectEqual(@as(usize, 0), tracker.leaderCount());
}

test "agent loop wiring: the tracker does not attach a waiter to a different filling request" {
    var tracker: wiring.InflightPrefixTracker = .{};
    defer tracker.deinit();
    const rev: [32]u8 = @splat(7);
    const prompt: []const u32 = &.{ 1, 2, 3, 4 };
    const first = tracker.registerOrJoin(t.allocator, 10, 100, 101, rev, prompt, 42).?;
    // An independently filling request may still have the same prefix key after a wait timed out.
    try t.expectEqual(null, tracker.registerOrJoin(t.allocator, 20, 200, 201, rev, prompt, 42));
    try t.expectEqual(null, tracker.registerOrJoin(t.allocator, 10, 200, 201, rev, prompt, 42));
    try t.expectEqual(@as(usize, 1), tracker.activeJobs());
    tracker.detachWaiter(first);
    try t.expectEqual(@as(usize, 0), tracker.activeJobs());
    const second = tracker.registerOrJoin(t.allocator, 20, 200, 201, rev, prompt, 42).?;
    tracker.detachWaiter(second);
    try t.expectEqual(@as(usize, 0), tracker.activeJobs());
}

test "agent loop wiring: detaching a stale ticket preserves other waiters and later fills" {
    var tracker: wiring.InflightPrefixTracker = .{};
    defer tracker.deinit();
    const rev: [32]u8 = @splat(7);
    const prompt: []const u32 = &.{ 1, 2, 3, 4 };
    const first = tracker.registerOrJoin(t.allocator, 10, 100, 101, rev, prompt, 42).?;
    const sibling = tracker.registerOrJoin(t.allocator, 10, 100, 102, rev, prompt, 42).?;
    tracker.detachWaiter(first);
    tracker.detachWaiter(first);
    try t.expectEqual(@as(usize, 1), tracker.activeJobs());
    tracker.detachWaiter(sibling);
    try t.expectEqual(@as(usize, 0), tracker.activeJobs());

    const next = tracker.registerOrJoin(t.allocator, 10, 100, 101, rev, prompt, 42).?;
    try t.expect(first.job_id != next.job_id);
    tracker.detachWaiter(first);
    try t.expectEqual(@as(usize, 1), tracker.activeJobs());
    tracker.detachWaiter(next);
    try t.expectEqual(@as(usize, 0), tracker.activeJobs());
    try t.expectEqual(@as(usize, 0), tracker.leaderCount());
}

test "agent loop wiring: preempt provenance captures committed cache_len, rejects mismatches in readmit, and drives resumeEdited" {
    const gpa = t.allocator;
    var stub: SwapStub = .{ .fake = .{ .gpa = gpa }, .free_pages = 32 };
    defer stub.fake.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var cfg = try makeLaneConfig(gpa);
    defer cfg.deinit(gpa);
    var eng = lanes.Engine.init(gpa, &cfg, stub.backend(), clk.clock());
    defer eng.deinit();

    const rev_a: [32]u8 = @splat(0xaa);
    const rev_b: [32]u8 = @splat(0xbb);
    const meta_a: lanes.stream.CheckpointMeta = .{
        .weight_revision_hash = rev_a,
        .kv_layout_tag = 42,
        .reasoning_boundary_tag = 1,
        .recurrent_only = true,
        .stamped = true,
    };
    const meta_b: lanes.stream.CheckpointMeta = .{
        .weight_revision_hash = rev_b,
        .kv_layout_tag = 42,
        .reasoning_boundary_tag = 1,
        .recurrent_only = true,
        .stamped = true,
    };
    eng.preempt.active_meta = meta_a;
    eng.preempt.resume_validator = wiring.PartialResumeAdapter.validator();
    eng.preempt.policy.cooldown_rounds = 0;

    var s_a = try lanes.Stream.init(gpa, .{ .id = "s-a", .prompt = &.{ 10, 20, 30, 40 }, .max_new = 16 });
    defer s_a.deinit(gpa);
    var s_b = try lanes.Stream.init(gpa, .{ .id = "s-b", .prompt = &.{ 10, 20, 30, 40 }, .max_new = 16 });
    defer s_b.deinit(gpa);
    var s_c = try lanes.Stream.init(gpa, .{ .id = "s-c", .prompt = &.{ 10, 20, 30, 40 }, .max_new = 16 });
    defer s_c.deinit(gpa);

    for ([_]*lanes.Stream{ &s_a, &s_b, &s_c }) |st| {
        st.checkpoint_meta = meta_a;
        try eng.addStream(st);
        // open() commits 4 prompt tokens (cache_len == 4) and adds 1 uncommitted token (context.len == 5).
        try t.expectEqual(@as(u64, 4), st.cache_len);
        try t.expectEqual(@as(usize, 5), st.context.items.len);
    }

    try t.expect(try lanes.preempt.evict(&eng, &s_a));
    try t.expect(try lanes.preempt.evict(&eng, &s_b));
    try t.expect(try lanes.preempt.evict(&eng, &s_c));

    // Committed KV extent must be 4 (excluding uncommitted pending token 5), with stable monotonic IDs 1, 2, 3.
    try t.expectEqual(@as(u32, 4), eng.preempt.paused.items[0].provenance.committed_kv_len);
    const id_b = eng.preempt.paused.items[1].provenance.checkpoint_id;
    const id_c = eng.preempt.paused.items[2].provenance.checkpoint_id;
    try t.expect(id_b > eng.preempt.paused.items[0].provenance.checkpoint_id and id_c > id_b);

    // Dropping s_a reorders the paused queue, yet s_b and s_c keep their exact immutable checkpoint IDs.
    eng.preempt.dropStream(eng.backend, &s_a);
    try t.expectEqual(id_b, eng.preempt.paused.items[0].provenance.checkpoint_id);
    try t.expectEqual(id_c, eng.preempt.paused.items[1].provenance.checkpoint_id);

    // Weight-revision mismatch during readmit must reject and drop swaps without restoring stale KV.
    eng.preempt.active_meta = meta_b;
    try lanes.preempt.readmit(&eng);
    try t.expectEqual(@as(u32, 0), stub.restores);
    try t.expectEqual(@as(u64, 2), eng.preempt.provenance_rejections);
    try t.expect(s_b.finished and s_c.finished);

    // Live resumeEdited: exact zero-recompute match restores swap; edited prompt rebuilds via fresh prefill.
    eng.preempt.active_meta = meta_a;
    var s_d = try lanes.Stream.init(gpa, .{ .id = "s-d", .prompt = &.{ 10, 20, 30, 40 }, .max_new = 16 });
    defer s_d.deinit(gpa);
    s_d.checkpoint_meta = meta_a;
    try eng.addStream(&s_d);
    try t.expect(try lanes.preempt.evict(&eng, &s_d));
    const id_d = eng.preempt.paused.items[0].provenance.checkpoint_id;
    const ok_res = try lanes.preempt.resumeEdited(&eng, &s_d, &.{ 10, 20, 30, 40 }, meta_a, &.{});
    switch (ok_res) {
        .restored => |dec| {
            try t.expectEqual(@as(u32, 4), dec.reuse_tokens);
            try t.expectEqual(@as(u32, 0), dec.recompute_tokens);
            try t.expectEqual(@as(?u64, id_d), dec.checkpoint_slot);
            try t.expect(dec.can_restore_swap);
        },
        else => return error.TestUnexpectedResult,
    }
    try t.expectEqual(@as(u32, 1), stub.restores);

    try t.expect(try lanes.preempt.evict(&eng, &s_d));
    const edit_res = try lanes.preempt.resumeEdited(&eng, &s_d, &.{ 10, 20, 999, 40 }, meta_a, &.{});
    switch (edit_res) {
        .rebuilt => |dec| {
            try t.expectEqual(@as(u32, 0), dec.reuse_tokens);
            try t.expect(!dec.can_restore_swap);
        },
        else => return error.TestUnexpectedResult,
    }
    try t.expectEqualSlices(u32, &.{ 10, 20, 999, 40 }, s_d.prompt());
    try t.expectEqual(@as(u32, 1), stub.restores);

    try t.expect(try lanes.preempt.evict(&eng, &s_d));
    try t.expectError(error.EngineMetadataMismatch, lanes.preempt.resumeEdited(&eng, &s_d, &.{ 10, 20, 30, 40 }, meta_b, &.{}));
    try t.expect(s_d.paused);
    try t.expectEqual(@as(usize, 1), eng.preempt.paused.items.len);
}

test "agent loop wiring: opted-in SPF ages only actual lane admissions" {
    const gpa = t.allocator;
    var fake: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var cfg = try makeLaneConfig(gpa);
    defer cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &cfg, fake.backend(), clk.clock());
    defer core_eng.deinit();
    var h: LaneHost = .{
        .gpa = gpa,
        .io = t.io,
        .core = &core_eng,
        .info_ = .{ .name = "spf-test", .lanes = 2 },
    };
    defer h.queued.deinit(gpa);
    defer h.admitted.deinit(gpa);
    try admit_mod.configureSpf(&h, false);
    try t.expect(!h.share.balance.spf_enabled);
    core_eng.backend.chunk_invariant = false;
    try t.expectError(error.ShortestPrefillUnsupported, admit_mod.configureSpf(&h, true));
    core_eng.backend.chunk_invariant = true;
    try admit_mod.configureSpf(&h, true);
    try t.expect(h.share.balance.spf_enabled);
    try h.share.balance.enableSpf(.{
        .parallel_limit = 2,
        .max_prefill_quantum = 512,
        .aging_tokens_per_tick = 100,
        .max_wait_ticks = 2,
    });

    var long_prompt: [2048]u32 = @splat(5);
    var short_a: [64]u32 = @splat(6);
    var short_b: [96]u32 = @splat(7);
    var short_c: [128]u32 = @splat(8);

    const r_long: api.Request = .{ .prompt = &long_prompt, .max_tokens = 8 };
    const r_a: api.Request = .{ .prompt = &short_a, .max_tokens = 8 };
    const r_b: api.Request = .{ .prompt = &short_b, .max_tokens = 8 };
    const r_c: api.Request = .{ .prompt = &short_c, .max_tokens = 8 };
    var j_long: Job = .{ .host = &h, .id = 1, .request = &r_long, .sink = dummySink() };
    var j_a: Job = .{ .host = &h, .id = 2, .request = &r_a, .sink = dummySink() };
    var j_b: Job = .{ .host = &h, .id = 3, .request = &r_b, .sink = dummySink() };
    var j_c: Job = .{ .host = &h, .id = 4, .request = &r_c, .sink = dummySink() };

    try h.queued.appendSlice(gpa, &.{ &j_long, &j_a, &j_b, &j_c });

    // A readiness probe cannot age waiters or consume the next pick.
    try t.expectEqual(@as(usize, 1), admit_mod.pick(&h).?.admit);
    try t.expectEqual(@as(usize, 1), admit_mod.pick(&h).?.admit);
    try t.expectEqual(@as(u64, 0), j_long.spf_wait_ticks);

    const first = h.takeJob();
    try t.expectEqual(&j_a, first.job);
    try t.expectEqual(@as(u64, 1), j_long.spf_wait_ticks);
    try t.expectEqual(&j_a, h.admitted.pop().?);

    // A cancellation arriving after the loop drained cancels cannot advance aging or take a lane.
    defer h.cancels.deinit(gpa);
    try h.cancels.append(gpa, j_c.id);
    const second = h.takeJob();
    try t.expectEqual(&j_b, second.job);
    try t.expectEqual(@as(u64, 2), j_long.spf_wait_ticks);
    try t.expectEqual(@as(u64, 1), j_c.spf_wait_ticks);
    try t.expectEqual(&j_b, h.admitted.pop().?);

    h.cancels.clearRetainingCapacity();
    const third = h.takeJob();
    try t.expectEqual(&j_long, third.job);
    try t.expectEqual(@as(u64, 0), j_long.spf_wait_ticks);
}

test "agent loop wiring: kvLayoutTag keeps unsalted null distinct from explicit cache_salt 0 and isolates tenants" {
    const info: api.Info = .{ .name = "test", .context_window = 4096, .lanes = 4, .prefill_step = 512 };
    const unsalted = wiring.kvLayoutTag(info, null);
    const salted_zero = wiring.kvLayoutTag(info, 0);
    const salted_one = wiring.kvLayoutTag(info, 1);
    const salted_two = wiring.kvLayoutTag(info, 2);
    try t.expect(unsalted != salted_zero);
    try t.expect(salted_zero != salted_one);
    try t.expect(salted_one != salted_two);
    try t.expectEqual(wiring.combineLayoutAndTenant(wiring.engineKvLayoutTag(info), 0), unsalted);
    try t.expectEqual(wiring.combineLayoutAndTenant(wiring.engineKvLayoutTag(info), wiring.tenantSaltHash(0)), salted_zero);
}

test {
    _ = @import("resume_and_cut_test.zig");
}
