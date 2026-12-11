//! Cadence coalescing, turn deduplication, forks, in-flight cold-seed recovery, and drain maximal tips.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const waits = @import("rows_test_wait.zig");
const fx = @import("rows_async_fixture.zig");
const Fake = @import("rows_fake.zig").Fake;
const fresh = @import("rows_fake.zig").fresh;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const t = std.testing;
const gpa = t.allocator;

const Fixture = struct {
    root: []u8,
    f: Fake,
    s: pc.Store,
    r: *rows.Rows,

    fn open(tag: []const u8, spill: rows.Spill, sync: bool, policy: rows.cadence.Policy, budget: u64, slots: ?usize) !*Fixture {
        const x = try gpa.create(Fixture);
        errdefer gpa.destroy(x);
        const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
        const root = try std.fmt.allocPrint(gpa, "{s}/tf-cad-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
        errdefer gpa.free(root);
        x.* = .{ .root = root, .f = .{ .gpa = gpa }, .s = undefined, .r = undefined };
        x.s = pc.Store.init(gpa, x.f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, budget);
        errdefer x.s.deinit();
        x.r = try rows.attach(gpa, &x.s, .{
            .root = root,
            .identity = 23,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .lookahead = 1,
            .spill = spill,
            .sync_writes = sync,
            .staging_bytes = 2 << 20,
            .slots = slots,
            .cadence = policy,
        });
        return x;
    }

    fn close(x: *Fixture) void {
        x.s.deinit();
        x.r.deinit();
        rmTree(x.root);
        gpa.free(x.root);
        gpa.destroy(x);
    }

    fn keep(x: *Fixture, tokens: []const u32, at: u32) !void {
        x.f.prompt = tokens;
        x.f.at = at;
        try t.expect(x.s.keep(tokens, at, null, &.{}, &.{}));
    }

    fn drainSync(x: *Fixture) void {
        while (rows.write.step(x.r)) {}
    }

    fn settleAsync(x: *Fixture) !void {
        const end = waits.deadline();
        while (rows.write.pending(x.r)) {
            if (rows.write.nowNs() >= end) return error.WriterTimedOut;
            if (rows.write.ready(x.r)) _ = rows.write.step(x.r) else rows.write.io.nap();
        }
        rows.write.reap(x.r);
    }
};

fn buildBranch(base: []const u32, tag: u32, comptime total: usize) [total]u32 {
    var out: [total]u32 = undefined;
    @memcpy(out[0..base.len], base);
    for (out[base.len..], base.len..) |*x, i| x.* = tag *% 100003 +% @as(u32, @intCast(i));
    return out;
}

test "rows cadence: cold seed immediate, then coalesce until min_new_tokens or min_turns across forking chains" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 500, .min_new_tokens = 300, .min_turns = 3 };
    const x = try Fixture.open("fork-coalesce", .off, true, policy, 1 << 30, null);
    defer x.close();
    const shared = buildBranch(&.{}, 1, 505);
    const branch_a = buildBranch(&shared, 2, 1100);
    const branch_b = buildBranch(&shared, 3, 1100);
    // Turn 1: cold seed at 500 writes immediately.
    try x.keep(&shared, 500);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    // Branch A turn 2 (+80 tokens, 1 turn): deferred.
    try x.keep(&branch_a, 580);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    // Branch B turn 2 (+80 tokens, 1 turn): independent from A, deferred.
    try x.keep(&branch_b, 580);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    // Branch A turn 3 (+160 tokens, 2 turns): still deferred.
    try x.keep(&branch_a, 660);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    // Branch B turn 3 (+310 tokens >= min_new_tokens=300): triggers on token delta independently.
    try x.keep(&branch_b, 810);
    x.drainSync();
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(u32, 810), x.r.states.items[1].at);
    // Branch A turn 4 (+240 tokens < 300, 3 turns >= min_turns=3): triggers on turn threshold independently.
    try x.keep(&branch_a, 740);
    x.drainSync();
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
    try t.expectEqual(@as(u32, 740), x.r.states.items[2].at);
    // Branch A turn 5 (+50 tokens, 1 turn after 740): deferred again.
    try x.keep(&branch_a, 790);
    x.drainSync();
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
}

test "rows cadence: multiple marks in one request pass count as one turn via monotonic request generation" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 300, .min_new_tokens = 0, .min_turns = 2 };
    const x = try Fixture.open("multi-mark", .off, true, policy, 1 << 30, null);
    defer x.close();
    const conv = buildBranch(&.{}, 9, 1000);
    // Request 1 via begin(): emits two marks (300 and 380) in the SAME request generation.
    {
        x.f.prompt = conv[0..400];
        const plan = try x.s.begin(gpa, conv[0..400], 380, &.{300}, &.{}, null, &.{});
        defer gpa.free(plan.marks);
        try t.expectEqual(@as(usize, 2), plan.marks.len);
        _ = x.f.pass(&x.s, plan);
        x.drainSync();
        // Only the cold seed at 300 wrote; mark 380 in the same request did NOT count as a second turn.
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u32, 300), x.r.states.items[0].at);
    }
    // Request 2 via begin(): emits multiple marks (stable + shared + history) -> counts as 1 turn (< min_turns=2).
    {
        x.f.prompt = conv[0..540];
        const plan = try x.s.begin(gpa, conv[0..540], 520, &.{450}, &.{}, null, &.{});
        defer gpa.free(plan.marks);
        try t.expect(plan.marks.len >= 2);
        _ = x.f.pass(&x.s, plan);
        x.drainSync();
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    }
    // Request 3 via begin(): turn 2 (>= min_turns=2) writes its first mark once and defers later marks.
    {
        x.f.prompt = conv[0..620];
        const plan = try x.s.begin(gpa, conv[0..620], 600, &.{}, &.{}, null, &.{});
        defer gpa.free(plan.marks);
        _ = x.f.pass(&x.s, plan);
        x.drainSync();
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try t.expectEqual(plan.marks[0], x.r.states.items[1].at);
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u32, 600), x.r.states.items[x.r.best(conv[0..620], &.{}, &.{}, 0).?].at);
    }
}

test "rows cadence: tight RAM eviction of intermediate deferred entries preserves turn count" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 300, .min_new_tokens = 0, .min_turns = 3 };
    const x = try Fixture.open("tight-ram", .off, true, policy, 1 << 30, 1);
    defer x.close();
    const conv = buildBranch(&.{}, 11, 800);
    try x.keep(&conv, 300);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    // Each keep evicts the previous RAM entry before queuing the next; turn count still reaches 3.
    try x.keep(&conv, 340);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try x.keep(&conv, 380);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try x.keep(&conv, 420);
    x.drainSync();
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(u32, 420), x.r.states.items[1].at);
}

test "rows cadence: queued and in-flight cold-seed detection plus failed-seed recovery in sync mode" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 500, .min_new_tokens = 300 };
    const x = try Fixture.open("inflight-sync", .off, true, policy, 1 << 30, null);
    defer x.close();
    const conv = buildBranch(&.{}, 15, 1100);
    // Turn 1 cold-seeds into r.queue (not yet started).
    try x.keep(&conv, 520);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    // Turn 2 sees queued 520 as base -> delta 60 < 300 -> deferred (not a second cold seed).
    try x.keep(&conv, 580);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
    // Start Turn 1 (now in-flight in r.job). Turn 3 sees in-flight r.job -> deferred.
    try t.expect(rows.write.step(x.r));
    try t.expect(x.r.job != null);
    try x.keep(&conv, 640);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 2), x.r.cadence.deferred.items.len);
    // Force Turn 1's in-flight write to fail.
    x.f.gathers = 0;
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.failed);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expect(x.r.job == null);
    // Restore gathers and clear failure backoff: Turn 4 sees NO prefix and seeds fresh immediately.
    x.f.gathers = null;
    x.r.admission.retry_at = 0;
    try x.keep(&conv, 700);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    x.drainSync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(u32, 700), x.r.states.items[0].at);
}

test "rows cadence: in-flight cold-seed detection and failed-seed recovery in async worker mode" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 500, .min_new_tokens = 300 };
    const x = try Fixture.open("inflight-async", .off, false, policy, 1 << 30, null);
    defer x.close();
    var gate: fx.Gate = .{ .mode = .first_fails };
    defer gate.release.store(true, .release);
    x.r.file_io = gate.io();
    const conv = buildBranch(&.{}, 17, 1100);
    // Turn 1 stages into async worker and pauses on gate.
    try x.keep(&conv, 520);
    try t.expect(rows.write.step(x.r));
    try fx.Gate.wait(&gate.entered);
    // While Turn 1 is live in-flight on worker, Turn 2 recognizes it and defers.
    try x.keep(&conv, 600);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
    // Release gate: Turn 1 fails with NoSpaceLeft and is reaped without entering r.states.
    gate.release.store(true, .release);
    try x.settleAsync();
    try t.expectEqual(@as(u64, 1), x.r.counts.failed);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    // Clear failure backoff: Turn 3 sees no persisted or in-flight prefix -> seeds fresh and publishes cleanly.
    gate.mode = .good;
    x.r.admission.retry_at = 0;
    try x.keep(&conv, 680);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try x.settleAsync();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(u32, 680), x.r.states.items[0].at);
}

test "rows cadence: drain flushes maximal tips preserving equal-length sibling forks in both modes" {
    for ([_]bool{ true, false }) |sync| {
        const policy: rows.cadence.Policy = .{ .min_tokens = 500, .min_new_tokens = 400 };
        const x = try Fixture.open(if (sync) "tips-sync" else "tips-async", .off, sync, policy, 1 << 30, null);
        defer x.close();
        const root_p = buildBranch(&.{}, 31, 520);
        const mid_p = buildBranch(&root_p, 32, 610);
        const fork_a = buildBranch(&mid_p, 33, 750);
        const fork_b = buildBranch(&mid_p, 34, 750);
        // Cold seed root at 500.
        try x.keep(&root_p, 500);
        if (sync) x.drainSync() else try x.settleAsync();
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        // Defer intermediate mid (600) and two equal-length sibling forks (700 each).
        try x.keep(&mid_p, 600);
        try x.keep(&fork_a, 700);
        try x.keep(&fork_b, 700);
        try t.expectEqual(@as(usize, 3), x.r.cadence.deferred.items.len);
        // Clean drain must flush ONLY fork_a(700) and fork_b(700), skipping non-maximal mid(600).
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 3), x.r.counts.writes);
        try t.expectEqual(@as(usize, 3), x.r.states.items.len);
        try t.expectEqual(@as(u32, 700), x.r.states.items[x.r.best(&fork_a, &.{}, &.{}, 0).?].at);
        try t.expectEqual(@as(u32, 700), x.r.states.items[x.r.best(&fork_b, &.{}, &.{}, 0).?].at);
        // Verify bit-identical restore after reopening the store.
        var f2: Fake = .{ .gpa = gpa };
        const r2 = try rows.Rows.open(gpa, f2.snapshots(), .{
            .root = x.root,
            .identity = 23,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .lookahead = 1,
            .cadence = .{},
        });
        defer r2.deinit();
        var s2 = pc.Store.init(gpa, f2.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 30);
        defer s2.deinit();
        s2.disk = r2;
        for ([_][]const u32{ &fork_a, &fork_b }) |branch| {
            f2.prompt = branch;
            const plan = try s2.begin(gpa, branch, 720, &.{}, &.{}, null, &.{});
            defer gpa.free(plan.marks);
            try t.expectEqual(@as(u32, 700), plan.from);
            try t.expectEqual(fresh(branch), f2.pass(&s2, plan));
            try t.expect(f2.restored_ok);
        }
    }
}

test "rows cadence: drain respects daily budget, cap, staging limit, and expired deadline" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 500, .min_new_tokens = 400 };
    const conv = buildBranch(&.{}, 41, 900);
    // Expired deadline starts no work and reports unwritten maximal tip.
    {
        const x = try Fixture.open("drain-deadline", .off, false, policy, 1 << 30, null);
        defer x.close();
        try x.keep(&conv, 500);
        try x.settleAsync();
        try x.keep(&conv, 700);
        try t.expectEqual(@as(usize, 1), rows.write.drain(x.r, rows.write.nowNs()));
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    }
    // Exhausted daily budget skips promoted maximal tip through existing admission path.
    {
        const x = try Fixture.open("drain-budget", .off, true, policy, 1 << 30, null);
        defer x.close();
        try x.keep(&conv, 500);
        x.drainSync();
        try x.keep(&conv, 700);
        x.r.daily = x.r.counts.written;
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
    }
    // Tight sliced permit still writes one oversized file alone on drain; tight eviction permit skips StagingFull.
    {
        const x = try Fixture.open("drain-staging", .off, false, policy, 1 << 30, null);
        defer x.close();
        try x.keep(&conv, 500);
        try x.settleAsync();
        try x.keep(&conv, 700);
        if (x.r.worker) |w| w.limit = 1;
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    }
    {
        const x = try Fixture.open("evict-staging", .finish, false, policy, 1 << 30, null);
        defer x.close();
        try x.keep(&conv, 500);
        try x.settleAsync();
        try x.keep(&conv, 700);
        if (x.r.worker) |w| w.limit = 1;
        x.s.remove(1);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
    }
    // OverCap and UnderFreeDiskFloor skip promoted maximal tips cleanly on drain.
    {
        const x = try Fixture.open("drain-cap", .off, true, policy, 1 << 30, null);
        defer x.close();
        try x.keep(&conv, 500);
        x.drainSync();
        try x.keep(&conv, 700);
        x.r.cap = 1;
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
    }
    {
        const x = try Fixture.open("drain-floor", .off, true, policy, 1 << 30, null);
        defer x.close();
        try x.keep(&conv, 500);
        x.drainSync();
        try x.keep(&conv, 700);
        x.r.admission.floor = std.math.maxInt(u64);
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
    }
}

test "rows cadence: planned flushTips classifies all tips before freeing starts (no UAF on out-of-order prefix)" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 4000, .min_new_tokens = 1000 };
    const x = try Fixture.open("planned-uaf", .off, true, policy, 1 << 30, null);
    defer x.close();
    x.f.planned = true;
    x.s.rules.planned = true;
    x.r.keying.planned = true;
    x.r.grid = 1;
    const conv = buildBranch(&.{}, 61, 4400);
    // Cold seed at 4000, then defer A@4200, shorter prefix B@4100, and dominator C@4300.
    try x.keep(&conv, 4000);
    x.drainSync();
    try x.keep(&conv, 4200);
    try x.keep(&conv, 4100);
    try x.keep(&conv, 4300);
    try t.expectEqual(@as(usize, 3), x.r.cadence.deferred.items.len);
    try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(u32, 4300), x.r.states.items[1].at);
}

test "rows cadence: stale or restore-failed tip does not dominate a shorter valid tip, and failed admit keeps fallback" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 500, .min_new_tokens = 300 };
    // Stale (!whole) or restore-failed expired longer tip cannot knock out a valid shorter deferred tip.
    {
        const x = try Fixture.open("ineligible-tip", .off, true, policy, 1 << 30, null);
        defer x.close();
        const conv = buildBranch(&.{}, 71, 900);
        try x.keep(&conv, 500);
        x.drainSync();
        try x.keep(&conv, 600);
        try x.keep(&conv, 700);
        try x.keep(&conv, 750);
        const e700 = x.s.entries.items[2];
        const e750 = x.s.entries.items[3];
        e750.expired = true;
        e750.removed_as = .restore_failed;
        var img = x.r.img.*;
        const Whole = struct {
            var stale: pc.Saved = undefined;
            fn ok(_: *anyopaque, saved: pc.Saved) bool {
                return saved != stale;
            }
        };
        Whole.stale = e700.saved;
        img.whole = Whole.ok;
        x.r.img = &img;
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try t.expectEqual(@as(u32, 600), x.r.states.items[1].at);
    }
    // Failed admitted incremental write leaves earlier deferred prefix available as a fallback on drain.
    {
        const x = try Fixture.open("fallback-tip", .off, true, policy, 1 << 30, null);
        defer x.close();
        const conv = buildBranch(&.{}, 72, 950);
        try x.keep(&conv, 500);
        x.drainSync();
        try x.keep(&conv, 650);
        x.f.gathers = 0;
        try x.keep(&conv, 850);
        x.drainSync();
        try t.expectEqual(@as(u64, 1), x.r.counts.failed);
        x.f.gathers = null;
        x.r.admission.retry_at = 0;
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try t.expectEqual(@as(u32, 650), x.r.states.items[1].at);
    }
    // Equal-length keep against existing disk state refreshes disk recency clock.
    {
        const x = try Fixture.open("touch-recency", .off, true, .{ .min_tokens = 500 }, 1 << 30, null);
        defer x.close();
        const conv = buildBranch(&.{}, 73, 700);
        try x.keep(&conv, 500);
        x.drainSync();
        const before = x.r.states.items[0].used;
        x.s.remove(0);
        try x.keep(&conv, 500);
        try t.expect(x.r.states.items[0].used > before);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    }
}

test "rows cadence: >64 interleaved conversations still fire min_turns accurately without LRU starvation" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 200, .min_new_tokens = 0, .min_turns = 3 };
    const x = try Fixture.open("many-chains", .off, true, policy, 1 << 30, null);
    defer x.close();
    const target = buildBranch(&.{}, 900, 900);
    const shared_other = buildBranch(&.{}, 901, 210);
    // Cold-seed target and one shared anchor for 70 distractor branches.
    try x.keep(&target, 200);
    try x.keep(&shared_other, 200);
    x.drainSync();
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    var dist: [70][300]u32 = undefined;
    for (&dist, 0..) |*buf, idx| buf.* = buildBranch(&shared_other, @intCast(1000 + idx), 300);
    // Advance target and 70 distractors 6 turns; target must land on turns 3 (320) and 6 (440), never starved.
    const want_at = [_]u32{ 200, 200, 320, 320, 320, 440 };
    for (0..6) |turn| {
        const at: u32 = @intCast(240 + turn * 40);
        try x.keep(&target, at);
        x.drainSync();
        try t.expectEqual(want_at[turn], x.r.states.items[x.r.best(&target, &.{}, &.{}, 0).?].at);
        for (&dist, 0..) |*buf, idx| try x.keep(buf, @intCast(220 + turn * 8 + (idx % 3)));
    }
    // 2 seeds + 2 target writes (turns 3 & 6) + 70 distractor writes (turn 3) = 74 total writes.
    try t.expectEqual(@as(u64, 74), x.r.counts.writes);
}

test "rows cadence: dropped queued seed re-seeds, concurrent request_gen scopes isolate, and planned grid works" {
    // 1. Dropped queued cold seed (Spill.off) lets the next turn cold-seed fresh.
    {
        const x = try Fixture.open("drop-seed", .off, true, .{ .min_tokens = 400, .min_new_tokens = 300 }, 1 << 30, null);
        defer x.close();
        const conv = buildBranch(&.{}, 81, 800);
        try x.keep(&conv, 450);
        try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
        x.s.remove(0);
        try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
        try x.keep(&conv, 500);
        try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
        x.drainSync();
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u32, 500), x.r.states.items[0].at);
    }
    // 2. Interleaved concurrent request_gen scopes keep two streams' multi-mark turns independent.
    {
        const x = try Fixture.open("interleaved-gen", .off, true, .{ .min_tokens = 200, .min_turns = 2 }, 1 << 30, null);
        defer x.close();
        const a = buildBranch(&.{}, 82, 700);
        const b = buildBranch(&.{}, 83, 700);
        try x.keep(&a, 200);
        try x.keep(&b, 200);
        x.drainSync();
        const gen_a: u64 = 101;
        const gen_b: u64 = 102;
        x.s.request_gen = gen_a;
        try x.keep(&a, 240);
        x.s.request_gen = gen_b;
        try x.keep(&b, 240);
        x.s.request_gen = gen_a;
        try x.keep(&a, 280);
        x.s.request_gen = gen_b;
        try x.keep(&b, 280);
        x.s.request_gen = 0;
        x.drainSync();
        // Both A and B emitted 2 marks in 1 generation -> neither reached min_turns=2 yet.
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try x.keep(&a, 320);
        try x.keep(&b, 320);
        x.drainSync();
        try t.expectEqual(@as(u64, 4), x.r.counts.writes);
    }
    // 3. Planned grid mode (starts empty, grid=256) coalesces turns and flushes maximal tip cleanly.
    {
        const x = try Fixture.open("planned-grid", .off, true, .{ .min_tokens = 256, .min_turns = 3 }, 1 << 30, null);
        defer x.close();
        x.f.planned = true;
        x.s.rules.planned = true;
        x.s.rules.grid = 256;
        x.r.keying.planned = true;
        x.r.grid = 256;
        const conv = buildBranch(&.{}, 84, 1200);
        try x.keep(&conv, 256);
        x.drainSync();
        try x.keep(&conv, 512);
        try x.keep(&conv, 768);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try t.expectEqual(@as(u32, 768), x.r.states.items[1].at);
    }
}
