//! Regression tests for mixed held/host cuts, multi-salt preemption, and transactional edited resume.
const std = @import("std");
const api = @import("../engine_api.zig");
const lanes = @import("lanes");
const host_mod = @import("../lane_host.zig");
const lane_stream = @import("../lane_stream.zig");
const wiring = @import("runtime_wiring.zig");
const LaneHost = host_mod.LaneHost;
const Job = LaneHost.Job;
const t = std.testing;

const FixedBudget = struct {
    cap: u16,

    fn hook(self: *FixedBudget) lanes.stream.DraftBudget {
        return .{ .ctx = self, .max_drafts = maxDrafts, .observe = observe };
    }

    fn maxDrafts(ctx: *anyopaque) u16 {
        return @as(*FixedBudget, @ptrCast(@alignCast(ctx))).cap;
    }

    fn observe(_: *anyopaque, _: u16, _: u16) void {}
};

fn dummySink() api.Sink {
    const H = struct {
        fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}
    };
    return .{ .ctx = @ptrCast(@constCast(&dummySink)), .event = H.event };
}

fn makeTestConfig(gpa: std.mem.Allocator) !lanes.Config {
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.5 * @as(f64, @floatFromInt(w)) };
    return lanes.Config.init(gpa, .{
        .exact_width = 16,
        .gpu_tokens = false,
        .mtp = false,
        .speculate = false,
        .speculate_early = false,
        .drafts = 0,
        .window_costs = &costs,
        .mtp_step_ms = 0.5,
        .hidden_rows = false,
        .batch_rows = 32,
        .max_streams = 8,
        .draft_streams = false,
    }, 16, 0);
}

fn runFreshPaged(gpa: std.mem.Allocator, prompt: []const u32, max_new: u32) ![]u32 {
    var back: lanes.preempt_fake.PagedFake = .{ .a = gpa, .total_pages = 64 };
    defer back.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lcfg = try makeTestConfig(gpa);
    defer lcfg.deinit(gpa);
    var eng = lanes.Engine.init(gpa, &lcfg, back.backend(), clk.clock());
    defer eng.deinit();
    var s = try lanes.Stream.init(gpa, .{ .id = "fresh", .prompt = prompt, .max_new = max_new, .drafts = false });
    defer s.deinit(gpa);
    try eng.addStream(&s);
    while (!s.finished) try eng.step();
    return gpa.dupe(u32, s.emitted());
}

test "agent loop wiring: mixed held and host chain truncation preserves held bound and metadata" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var s = try lanes.Stream.init(gpa, .{ .id = "mixed-chain", .prompt = &.{ 1, 2, 3 }, .max_new = 8 });
    defer s.deinit(gpa);
    var budget: FixedBudget = .{ .cap = 5 };
    s.draft_budget = budget.hook();

    const parents = [_]i32{ -1, 0, 1, 2, 3, 4, 5 };
    const host_tokens = [_]u32{ 10, 11, 12, 13, 14 };
    const recalled = [_]bool{ true, false, true, false, true };
    const deferred = [_]u32{ 70, 71, 72, 73, 74, 75 };
    var masks: [8 * 2]u32 = undefined;
    for (0..8) |r| {
        masks[r * 2] = @intCast(100 + r);
        masks[r * 2 + 1] = @intCast(200 + r);
    }
    var plan: lanes.windows.Plan = .{
        .stream = &s,
        .position = 3,
        .kind = .head,
        .held = 2,
        .tokens = &host_tokens,
        .parents = &parents,
        .branch_from = 3,
        .graft_recalled = &recalled,
        .probe_rows = 6,
        .deferred_copy = &deferred,
        .masks = &masks,
        .hint_from = 6,
    };

    // Initial adaptive cap 5 trims mixed 2 held + 5 host rows into 2 held + 3 host keeping non-null parents.
    try lanes.window_cut.applyDraftBudget(a, &s, &plan);
    try t.expectEqual(@as(u32, 2), plan.held);
    try t.expectEqual(@as(usize, 3), plan.tokens.len);
    try t.expectEqual(@as(usize, 5), plan.count());
    try t.expectEqualSlices(i32, &.{ -1, 0, 1, 2, 3 }, plan.parents.?);
    try t.expectEqual(@as(usize, 6 * 2), plan.masks.len);
    try t.expectEqual(@as(?u32, 5), plan.probe_rows);
    try t.expectEqual(@as(u32, 0), plan.hint_from);
    try t.expectEqual(@as(usize, 5), plan.deferred_copy.len);

    // Subsequent allocation trim to 4 MUST keep held <= 2, host tokens == 2, and non-null prefix parents.
    try lanes.window_cut.prefix(a, &plan, 4);
    try t.expectEqual(@as(u32, 2), plan.held);
    try t.expectEqual(@as(usize, 2), plan.tokens.len);
    try t.expectEqual(@as(usize, 4), plan.count());
    try t.expectEqualSlices(i32, &.{ -1, 0, 1, 2 }, plan.parents.?);
    try t.expectEqual(@as(usize, 5 * 2), plan.masks.len);
    try t.expectEqual(@as(?u32, 4), plan.probe_rows);
    try t.expectEqual(@as(usize, 2), plan.graft_recalled.len);

    // Reapplying final adaptive budget 5 MUST keep count == 4 and held == 2 (never growing held or total).
    try lanes.window_cut.applyDraftBudget(a, &s, &plan);
    try t.expectEqual(@as(u32, 2), plan.held);
    try t.expectEqual(@as(usize, 2), plan.tokens.len);
    try t.expectEqual(@as(usize, 4), plan.count());

    // Cutting below held (budget 1) shrinks held to 1, drops all host tokens, and clears graft metadata.
    budget.cap = 1;
    try lanes.window_cut.applyDraftBudget(a, &s, &plan);
    try t.expectEqual(@as(u32, 1), plan.held);
    try t.expectEqual(@as(usize, 0), plan.tokens.len);
    try t.expectEqual(@as(usize, 1), plan.count());
    try t.expectEqual(@as(u32, 0), plan.branch_from);
    try t.expectEqual(@as(usize, 0), plan.graft_recalled.len);
    try t.expectEqual(@as(?u32, 1), plan.probe_rows);
    try t.expectEqual(@as(usize, 2 * 2), plan.masks.len);

    // Cutting to 0 clears all draft rows, masks tail, probes, and deferred copy.
    budget.cap = 0;
    try lanes.window_cut.applyDraftBudget(a, &s, &plan);
    try t.expectEqual(@as(usize, 0), plan.count());
    try t.expectEqual(@as(?u32, null), plan.probe_rows);
    try t.expectEqual(@as(usize, 2), plan.masks.len);
    try t.expectEqual(@as(usize, 0), plan.deferred_copy.len);
}

test "agent loop wiring: differently salted and unsalted streams readmit in both orders on PagedFake" {
    const gpa = t.allocator;
    const info: api.Info = .{ .name = "salt-model", .policy = "tfq", .startup = "ready", .context_window = 2048, .lanes = 4, .prefill_step = 64 };
    const prompts = [_][]const u32{ &.{ 5, 11, 17, 23 }, &.{ 7, 13, 19, 29 }, &.{ 3, 9, 15, 21 } };
    const orders = [_][3]?u64{
        .{ 0xAA01, 0xBB02, null },
        .{ 0xBB02, null, 0xAA01 },
    };

    for (orders) |salts| {
        var back: lanes.preempt_fake.PagedFake = .{ .a = gpa, .total_pages = 64 };
        defer back.deinit();
        var clk: lanes.fake.FixedClock = .{};
        var lcfg = try makeTestConfig(gpa);
        defer lcfg.deinit(gpa);
        var eng = lanes.Engine.init(gpa, &lcfg, back.backend(), clk.clock());
        defer eng.deinit();
        eng.preempt.policy.cooldown_rounds = 0;

        var h: LaneHost = .{ .gpa = gpa, .io = t.io, .core = &eng, .info_ = info };
        defer {
            h.prefix.deinit();
            h.filling.deinit(gpa);
            h.queued.deinit(gpa);
            h.admitted.deinit(gpa);
            h.cancels.deinit(gpa);
        }

        var reqs: [3]api.Request = undefined;
        var jobs: [3]*Job = undefined;
        for (0..3) |i| {
            reqs[i] = .{
                .prompt = prompts[i],
                .max_tokens = 6,
                .salted = salts[i] != null,
                .cache_salt = salts[i] orelse 0,
            };
            jobs[i] = try gpa.create(Job);
            jobs[i].* = .{ .host = &h, .id = @intCast(i + 1), .request = &reqs[i], .sink = dummySink() };
            jobs[i].marks = try gpa.alloc(u32, 0);
            jobs[i].key = try gpa.alloc(u32, 0);
            try t.expect(lane_stream.open(&h, jobs[i]));
            jobs[i].stream.drafts = false;
            try eng.addStream(&jobs[i].stream);
        }
        defer for (jobs) |j| {
            j.stream.deinit(gpa);
            j.proposer.deinit();
            gpa.free(j.marks);
            gpa.free(j.key);
            gpa.destroy(j);
        };

        // Engine-global active_meta stays unsalted (0) while each stream keeps its own tenant_salt_hash.
        try t.expect(eng.preempt.active_meta.stamped);
        try t.expectEqual(@as(u64, 0), eng.preempt.active_meta.tenant_salt_hash);
        for (0..3) |i| {
            const want = wiring.tenantSaltHash(salts[i]);
            try t.expectEqual(want, jobs[i].stream.checkpoint_meta.tenant_salt_hash);
        }

        for (jobs) |j| try t.expect(try lanes.preempt.evict(&eng, &j.stream));
        try t.expectEqual(@as(usize, 3), back.live_swaps);
        try lanes.preempt.readmit(&eng);
        try t.expectEqual(@as(u64, 0), eng.preempt.provenance_rejections);
        try t.expectEqual(@as(u64, 3), eng.preempt.readmissions);
        try t.expectEqual(@as(usize, 0), back.live_swaps);

        while (!jobs[0].stream.finished or !jobs[1].stream.finished or !jobs[2].stream.finished) try eng.step();
        for (0..3) |i| {
            const fresh = try runFreshPaged(gpa, prompts[i], 6);
            defer gpa.free(fresh);
            try t.expectEqualSlices(u32, fresh, jobs[i].stream.emitted());
        }
    }

    // Genuine engine layout or cross-tenant salt mismatch still rejects and drops the stale swap.
    const engine_meta: lanes.stream.CheckpointMeta = .{
        .weight_revision_hash = wiring.modelRevisionHash(info),
        .kv_layout_tag = wiring.engineKvLayoutTag(info),
        .reasoning_boundary_tag = 0,
        .stamped = true,
    };
    var back_bad: lanes.preempt_fake.PagedFake = .{ .a = gpa, .total_pages = 64 };
    defer back_bad.deinit();
    var clk_bad: lanes.fake.FixedClock = .{};
    var lcfg_bad = try makeTestConfig(gpa);
    defer lcfg_bad.deinit(gpa);
    var eng_bad = lanes.Engine.init(gpa, &lcfg_bad, back_bad.backend(), clk_bad.clock());
    defer eng_bad.deinit();
    eng_bad.preempt.active_meta = engine_meta;
    eng_bad.preempt.resume_validator = wiring.PartialResumeAdapter.validator();
    eng_bad.preempt.policy.cooldown_rounds = 0;

    var s_rev = try lanes.Stream.init(gpa, .{ .id = "rev-bad", .prompt = prompts[0], .max_new = 4, .drafts = false });
    defer s_rev.deinit(gpa);
    var m_rev = engine_meta;
    m_rev.tenant_salt_hash = wiring.tenantSaltHash(0xAA01);
    s_rev.checkpoint_meta = m_rev;
    try eng_bad.addStream(&s_rev);
    try t.expect(try lanes.preempt.evict(&eng_bad, &s_rev));
    eng_bad.preempt.active_meta.kv_layout_tag ^= 0x55;
    try lanes.preempt.readmit(&eng_bad);
    try t.expect(s_rev.finished);
    try t.expectEqual(@as(u64, 1), eng_bad.preempt.provenance_rejections);
    try t.expectEqual(@as(usize, 0), back_bad.live_swaps);

    eng_bad.preempt.active_meta = engine_meta;
    var s_ten = try lanes.Stream.init(gpa, .{ .id = "ten-bad", .prompt = prompts[1], .max_new = 4, .drafts = false });
    defer s_ten.deinit(gpa);
    s_ten.checkpoint_meta = m_rev;
    try eng_bad.addStream(&s_ten);
    try t.expect(try lanes.preempt.evict(&eng_bad, &s_ten));
    s_ten.checkpoint_meta.tenant_salt_hash = wiring.tenantSaltHash(0xCC99);
    try lanes.preempt.readmit(&eng_bad);
    try t.expect(s_ten.finished);
    try t.expectEqual(@as(u64, 2), eng_bad.preempt.provenance_rejections);
    try t.expectEqual(@as(usize, 0), back_bad.live_swaps);
}

test "agent loop wiring: transactional resumeEdited matches fresh PagedFake output and isolates errors" {
    const gpa = t.allocator;
    const base_prompt = [_]u32{ 10, 20, 30, 40 };
    const edited_prompt = [_]u32{ 10, 20, 99, 40, 55 };
    const extended_prompt = [_]u32{ 10, 20, 30, 40, 50 };
    const meta: lanes.stream.CheckpointMeta = .{
        .weight_revision_hash = @splat(0x31),
        .kv_layout_tag = 0x9988,
        .tenant_salt_hash = 0x1234,
        .stamped = true,
    };

    // Case 1: exact match restores real PagedFake swap and matches fresh execution bit-for-bit.
    var back: lanes.preempt_fake.PagedFake = .{ .a = gpa, .total_pages = 64 };
    defer back.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lcfg = try makeTestConfig(gpa);
    defer lcfg.deinit(gpa);
    var eng = lanes.Engine.init(gpa, &lcfg, back.backend(), clk.clock());
    defer eng.deinit();
    eng.preempt.active_meta = meta;
    eng.preempt.resume_validator = wiring.PartialResumeAdapter.validator();
    eng.preempt.policy.cooldown_rounds = 999;

    var s1 = try lanes.Stream.init(gpa, .{ .id = "exact", .prompt = &base_prompt, .max_new = 6, .drafts = false });
    defer s1.deinit(gpa);
    s1.checkpoint_meta = meta;
    try eng.addStream(&s1);
    try t.expect(try lanes.preempt.evict(&eng, &s1));
    try t.expectEqual(@as(usize, 0), back.lanes.count());
    const r1 = try lanes.preempt.resumeEdited(&eng, &s1, &base_prompt, meta, &.{});
    try t.expect(r1 == .restored);
    try t.expectEqual(@as(usize, 1), back.lanes.count());
    while (!s1.finished) try eng.step();
    const fresh_base = try runFreshPaged(gpa, &base_prompt, 6);
    defer gpa.free(fresh_base);
    try t.expectEqualSlices(u32, fresh_base, s1.emitted());

    // Case 2 & 3: diverged edit AND appended suffix with recompute_tokens > 0 both rebuild bit-exact.
    for ([_][]const u32{ &edited_prompt, &extended_prompt }) |next_prompt| {
        var s = try lanes.Stream.init(gpa, .{ .id = "edit", .prompt = &base_prompt, .max_new = 6, .drafts = false });
        defer s.deinit(gpa);
        s.checkpoint_meta = meta;
        try eng.addStream(&s);
        try t.expect(try lanes.preempt.evict(&eng, &s));
        const res = try lanes.preempt.resumeEdited(&eng, &s, next_prompt, meta, &.{});
        try t.expect(res == .rebuilt);
        try t.expect(!s.paused);
        while (!s.finished) try eng.step();
        const fresh_edit = try runFreshPaged(gpa, next_prompt, 6);
        defer gpa.free(fresh_edit);
        try t.expectEqualSlices(u32, fresh_edit, s.emitted());
    }

    // Case 4: transient LaneMemory & validation errors keep stream paused; corrupt swap finishes cleanly.
    var s_hold = try lanes.Stream.init(gpa, .{ .id = "hold", .prompt = &base_prompt, .max_new = 6, .drafts = false });
    defer s_hold.deinit(gpa);
    s_hold.checkpoint_meta = meta;
    try eng.addStream(&s_hold);

    var s_err = try lanes.Stream.init(gpa, .{ .id = "err", .prompt = &base_prompt, .max_new = 4, .drafts = false });
    defer s_err.deinit(gpa);
    s_err.checkpoint_meta = meta;
    try eng.addStream(&s_err);
    try t.expect(try lanes.preempt.evict(&eng, &s_err));

    try t.expectError(error.CannotRebuildEditedStream, lanes.preempt.resumeEdited(&eng, &s_err, &.{}, meta, &.{}));
    try t.expect(s_err.paused and !s_err.finished);
    try t.expectEqual(@as(usize, 1), back.live_swaps);
    try eng.step();
    try t.expect(s_err.paused and !s_err.finished);

    const saved_used = back.used_pages;
    back.used_pages = back.total_pages;
    try t.expectError(error.LaneMemory, lanes.preempt.resumeEdited(&eng, &s_err, &base_prompt, meta, &.{}));
    try t.expect(s_err.paused and !s_err.finished);
    try t.expectEqual(@as(usize, 1), back.live_swaps);
    back.used_pages = saved_used;

    // Restoring the intact swap succeeds, then re-evicting with corruption must fail and terminate cleanly.
    try t.expect((try lanes.preempt.resumeEdited(&eng, &s_err, &base_prompt, meta, &.{})) == .restored);
    back.corrupt_next_swap = true;
    try t.expect(try lanes.preempt.evict(&eng, &s_err));
    try t.expectError(error.SwapDigestMismatch, lanes.preempt.resumeEdited(&eng, &s_err, &base_prompt, meta, &.{}));
    try t.expect(s_err.finished and !s_err.paused);
    try t.expectEqual(@as(usize, 0), back.live_swaps);
    try t.expectEqual(@as(usize, 1), eng.live.items.len);
    while (!s_hold.finished) try eng.step();
    try t.expectEqual(@as(usize, 0), eng.live.items.len);

    // Case 5: fresh-prefill rebuild OOM drops old swap and finishes stream rather than leaving it runnable.
    var s_oom = try lanes.Stream.init(gpa, .{ .id = "oom", .prompt = &base_prompt, .max_new = 4, .drafts = false });
    defer s_oom.deinit(gpa);
    s_oom.checkpoint_meta = meta;
    try eng.addStream(&s_oom);
    try t.expect(try lanes.preempt.evict(&eng, &s_oom));
    back.used_pages = back.total_pages;
    try t.expectError(error.LaneMemory, lanes.preempt.resumeEdited(&eng, &s_oom, &edited_prompt, meta, &.{}));
    try t.expect(s_oom.finished and !s_oom.paused);
    try t.expectEqual(@as(usize, 0), back.live_swaps);
    try t.expectEqual(@as(usize, 0), eng.live.items.len);
    back.used_pages = 0;
    try eng.step();
}

test "agent loop wiring: resumeEdited restores initial_think_open, clears stale reuse, and releases on post-prefill error" {
    const gpa = t.allocator;
    const base_prompt = [_]u32{ 10, 20, 30, 40 };
    const edited_prompt = [_]u32{ 10, 20, 99, 40, 55 };
    const close_seq = [_]u32{ 999, 888 };
    const meta: lanes.stream.CheckpointMeta = .{
        .weight_revision_hash = @splat(0x44),
        .kv_layout_tag = 0x7711,
        .tenant_salt_hash = 0x2233,
        .stamped = true,
    };

    // Subtest A: think_budget=1 with think_close flips think_open=false on initial open; rebuild must match fresh.
    var fresh_back: lanes.preempt_fake.PagedFake = .{ .a = gpa, .total_pages = 64 };
    defer fresh_back.deinit();
    var clk_f: lanes.fake.FixedClock = .{};
    var cfg_f = try makeTestConfig(gpa);
    defer cfg_f.deinit(gpa);
    var eng_f = lanes.Engine.init(gpa, &cfg_f, fresh_back.backend(), clk_f.clock());
    defer eng_f.deinit();
    var s_fresh = try lanes.Stream.init(gpa, .{
        .id = "fresh-think",
        .prompt = &edited_prompt,
        .max_new = 6,
        .drafts = false,
        .think_budget = 1,
        .think_close = &close_seq,
        .think_open = true,
    });
    defer s_fresh.deinit(gpa);
    try eng_f.addStream(&s_fresh);
    while (!s_fresh.finished) try eng_f.step();

    // Wrapper backend verifying s.reuse.saved is cleared before rebuild prefill and optionally failing first().
    const GuardedBack = struct {
        inner: *lanes.preempt_fake.PagedFake,
        forbid_saved: bool = false,
        fail_next_first: bool = false,
        vt: lanes.backend.Backend.VTable = undefined,

        fn init(inner: *lanes.preempt_fake.PagedFake) @This() {
            var w: @This() = .{ .inner = inner };
            w.vt = inner.backend().vtable.*;
            w.vt.prefill = prefillFn;
            w.vt.first = firstFn;
            w.vt.first_masked = firstMaskedFn;
            w.vt.release = releaseFn;
            w.vt.evict_lane = evictFn;
            w.vt.restore_lane = restoreFn;
            w.vt.drop_swap = dropFn;
            w.vt.pool_stats = poolStatsFn;
            w.vt.stream_pages = streamPagesFn;
            w.vt.verify = verifyFn;
            w.vt.grow = growFn;
            w.vt.keep = keepFn;
            w.vt.read = readFn;
            w.vt.queue = queueFn;
            w.vt.draft = draftFn;
            w.vt.held = heldFn;
            w.vt.unspeculate = unspecFn;
            return w;
        }
        fn be(self: *@This()) lanes.backend.Backend {
            var b = self.inner.backend();
            b.ptr = self;
            b.vtable = &self.vt;
            return b;
        }
        fn me(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self = me(ptr);
            if (self.forbid_saved and s.reuse.saved != null) return error.StalePrefixReused;
            return self.inner.backend().vtable.prefill(self.inner, s);
        }
        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
            const self = me(ptr);
            if (self.fail_next_first) {
                self.fail_next_first = false;
                return error.SimulatedDrawFailure;
            }
            return self.inner.backend().vtable.first(self.inner, s, pos);
        }
        fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) anyerror!u64 {
            const self = me(ptr);
            if (self.fail_next_first) {
                self.fail_next_first = false;
                return error.SimulatedDrawFailure;
            }
            return self.inner.backend().vtable.first_masked.?(self.inner, s, pos, mask);
        }
        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            me(ptr).inner.backend().vtable.release(me(ptr).inner, s);
        }
        fn evictFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!lanes.backend.SwapHandle {
            return me(ptr).inner.backend().vtable.evict_lane.?(me(ptr).inner, s);
        }
        fn restoreFn(ptr: *anyopaque, s: *lanes.Stream, sw: lanes.backend.SwapHandle) anyerror!void {
            return me(ptr).inner.backend().vtable.restore_lane.?(me(ptr).inner, s, sw);
        }
        fn dropFn(ptr: *anyopaque, sw: lanes.backend.SwapHandle) void {
            me(ptr).inner.backend().vtable.drop_swap.?(me(ptr).inner, sw);
        }
        fn poolStatsFn(ptr: *anyopaque) lanes.backend.PoolStats {
            return me(ptr).inner.backend().vtable.pool_stats.?(me(ptr).inner);
        }
        fn streamPagesFn(ptr: *anyopaque, s: *lanes.Stream) u32 {
            return me(ptr).inner.backend().vtable.stream_pages.?(me(ptr).inner, s);
        }
        fn verifyFn(ptr: *anyopaque, ws: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
            return me(ptr).inner.backend().vtable.verify(me(ptr).inner, ws, out);
        }
        fn growFn(ptr: *anyopaque, w: lanes.backend.Window) bool {
            return me(ptr).inner.backend().vtable.grow.?(me(ptr).inner, w);
        }
        fn keepFn(ptr: *anyopaque, ws: []const lanes.backend.Window, ps: []const []const u32) anyerror!void {
            return me(ptr).inner.backend().vtable.keep(me(ptr).inner, ws, ps);
        }
        fn readFn(ptr: *anyopaque, h: u64) anyerror!u32 {
            return me(ptr).inner.backend().vtable.read(me(ptr).inner, h);
        }
        fn queueFn(ptr: *anyopaque, s: *lanes.Stream, f: lanes.backend.Feed, pos: u64) anyerror!u64 {
            return me(ptr).inner.backend().vtable.queue(me(ptr).inner, s, f, pos);
        }
        fn draftFn(ptr: *anyopaque, reqs: []const lanes.backend.DraftRequest) anyerror!void {
            return me(ptr).inner.backend().vtable.draft(me(ptr).inner, reqs);
        }
        fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
            return me(ptr).inner.backend().vtable.held.?(me(ptr).inner, s, out);
        }
        fn unspecFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            return me(ptr).inner.backend().vtable.unspeculate.?(me(ptr).inner, s);
        }
    };

    var back: lanes.preempt_fake.PagedFake = .{ .a = gpa, .total_pages = 64 };
    defer back.deinit();
    var wrap = GuardedBack.init(&back);
    var clk: lanes.fake.FixedClock = .{};
    var cfg = try makeTestConfig(gpa);
    defer cfg.deinit(gpa);
    var eng = lanes.Engine.init(gpa, &cfg, wrap.be(), clk.clock());
    defer eng.deinit();
    eng.preempt.active_meta = meta;
    eng.preempt.resume_validator = wiring.PartialResumeAdapter.validator();
    eng.preempt.policy.cooldown_rounds = 999;

    var dummy_saved: u8 = 1;
    var s_think = try lanes.Stream.init(gpa, .{
        .id = "edit-think",
        .prompt = &base_prompt,
        .max_new = 6,
        .drafts = false,
        .think_budget = 1,
        .think_close = &close_seq,
        .think_open = true,
        .reuse = .{ .saved = &dummy_saved, .at = 4 },
    });
    defer s_think.deinit(gpa);
    s_think.checkpoint_meta = meta;
    try eng.addStream(&s_think);
    try t.expect(!s_think.think_open);
    try t.expect(try lanes.preempt.evict(&eng, &s_think));

    // Diverged rebuild must restore initial_think_open, clear stale s.reuse.saved, and match fresh output.
    wrap.forbid_saved = true;
    const res = try lanes.preempt.resumeEdited(&eng, &s_think, &edited_prompt, meta, &.{});
    try t.expect(res == .rebuilt);
    try t.expect(s_think.reuse.saved == null);
    while (!s_think.finished) try eng.step();
    try t.expectEqualSlices(u32, s_fresh.emitted(), s_think.emitted());

    // Subtest B: post-prefill draw failure during rebuild MUST release the newly allocated backend lane/pages.
    var s_fail = try lanes.Stream.init(gpa, .{ .id = "fail-draw", .prompt = &base_prompt, .max_new = 4, .drafts = false });
    defer s_fail.deinit(gpa);
    s_fail.checkpoint_meta = meta;
    try eng.addStream(&s_fail);
    try t.expect(try lanes.preempt.evict(&eng, &s_fail));
    wrap.fail_next_first = true;
    try t.expectError(error.SimulatedDrawFailure, lanes.preempt.resumeEdited(&eng, &s_fail, &edited_prompt, meta, &.{}));
    try t.expect(s_fail.finished and !s_fail.paused);
    try t.expectEqual(@as(usize, 0), back.lanes.count());
    try t.expectEqual(@as(u32, 0), back.used_pages);
    try t.expectEqual(@as(usize, 0), back.live_swaps);
    try t.expectEqual(@as(usize, 0), eng.live.items.len);

    // Subsequent stream runs cleanly with all pages reclaimed.
    var s_after = try lanes.Stream.init(gpa, .{ .id = "after-fail", .prompt = &edited_prompt, .max_new = 4, .drafts = false });
    defer s_after.deinit(gpa);
    try eng.addStream(&s_after);
    while (!s_after.finished) try eng.step();
    try t.expectEqual(@as(usize, 0), back.lanes.count());
    try t.expectEqual(@as(u32, 0), back.used_pages);
}
