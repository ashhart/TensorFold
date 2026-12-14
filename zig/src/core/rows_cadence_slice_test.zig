//! Regression tests for opt-in write cadence combined with sliced write-behind gathers and age expiry.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const waits = @import("rows_test_wait.zig");
const fx = @import("rows_async_fixture.zig");
const Fake = @import("rows_fake.zig").Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const t = std.testing;
const gpa = t.allocator;

fn makeSeq(seed: u32, comptime len: usize) [len]u32 {
    var out: [len]u32 = undefined;
    for (&out, 0..) |*x, i| x.* = seed *% 10007 +% @as(u32, @intCast(i));
    return out;
}

const Harness = struct {
    root: []u8,
    f: Fake,
    s: pc.Store,
    r: *rows.Rows,
    gen: u64 = 0,

    fn open(tag: []const u8, spill: rows.Spill, staging_bytes: u64, max_age_s: u64, policy: rows.cadence.Policy) !*Harness {
        const h = try gpa.create(Harness);
        errdefer gpa.destroy(h);
        const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
        const root = try std.fmt.allocPrint(gpa, "{s}/tf-cad-slice-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
        errdefer gpa.free(root);
        rmTree(root);
        h.* = .{ .root = root, .f = .{ .gpa = gpa }, .s = undefined, .r = undefined };
        h.s = pc.Store.init(gpa, h.f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 30);
        errdefer h.s.deinit();
        h.r = try rows.attach(gpa, &h.s, .{
            .root = root,
            .identity = 83,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .lookahead = 1,
            .spill = spill,
            .sync_writes = false,
            .staging_bytes = staging_bytes,
            .longest = 1100,
            .max_age_s = max_age_s,
            .cadence = policy,
        });
        return h;
    }

    fn close(h: *Harness) void {
        h.s.deinit();
        h.r.deinit();
        rmTree(h.root);
        gpa.free(h.root);
        gpa.destroy(h);
    }

    fn keepAt(h: *Harness, tokens: []const u32, at: u32) !void {
        h.gen += 1;
        h.s.request_gen = h.gen;
        h.f.prompt = tokens;
        h.f.at = at;
        try t.expect(h.s.keepBorn(tokens, @intCast(tokens.len), at, null, &.{}, h.f.spans));
    }

    fn entryAt(h: *Harness, at: u32) usize {
        for (h.s.entries.items, 0..) |e, i| if (e.at == at) return i;
        unreachable;
    }
};

fn waitEntered(gate: *fx.Gate) !void {
    const end = waits.deadline();
    while (!gate.entered.load(.acquire)) {
        if (rows.write.nowNs() >= end) return error.WaitTimedOut;
        rows.write.io.nap();
    }
}

test "rows cadence: mid-gather sliced seed defers extension, deduplicates entry, and re-seeds on abandon" {
    const h = try Harness.open("mid-gather-seed", .off, 6000, 0, .{ .min_tokens = 256, .min_new_tokens = 400 });
    defer h.close();
    var gate: fx.Gate = .{};
    defer gate.release.store(true, .release);
    h.r.file_io = gate.io();
    const conv = makeSeq(91, 1300);

    try h.keepAt(&conv, 1000); // >3 files so stepBudget(r, 0) pauses with r.sliced.active != null
    try t.expect(rows.write.stepBudget(h.r, 0));
    try t.expect(h.r.sliced.active != null);
    try t.expectEqual(@as(usize, 0), h.r.queue.items.len);
    try waitEntered(&gate);

    // Extension within delta < min_new_tokens defers behind live r.sliced.active.
    try h.keepAt(&conv, 1100);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
    try t.expectEqual(@as(usize, 0), h.r.queue.items.len);

    // Re-queueing the entry currently in r.sliced.active is deduplicated by alreadyTracked with zero leak.
    const e1000 = h.s.entries.items[h.entryAt(1000)];
    rows.write.queuedGen(h.r, e1000, &.{}, 99);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
    try t.expectEqual(@as(usize, 0), h.r.queue.items.len);

    // Dropping the active entry abandons its sliced gather; a subsequent keep re-seeds fresh immediately.
    h.s.remove(h.entryAt(1000));
    try t.expect(h.r.sliced.active == null);
    try t.expectEqual(@as(u64, 1), h.r.sliced.abandoned);
    gate.release.store(true, .release);
    try waits.published(h.r);
    try t.expectEqual(@as(usize, 0), h.r.states.items.len);

    try h.keepAt(&conv, 1150);
    try t.expectEqual(@as(usize, 1), h.r.queue.items.len);
    try waits.published(h.r);
    try t.expectEqual(@as(usize, 1), h.r.states.items.len);
    try t.expectEqual(@as(u32, 1150), h.r.states.items[0].at);
}

const RejectOne = struct {
    var bad: ?pc.Saved = null;
    fn whole(_: *anyopaque, saved: pc.Saved) bool {
        return bad == null or saved != bad.?;
    }
};

test "rows cadence: drain finishes live sliced gather or falls back to deferred tip on mid-gather abandon" {
    const conv = makeSeq(92, 1200);
    const policy: rows.cadence.Policy = .{ .min_tokens = 256, .min_new_tokens = 400 };
    // Subcase A: live r.sliced.active succeeds during drain; covered deferred tip is dropped without extra write.
    {
        const h = try Harness.open("drain-slice-ok", .off, 6000, 0, policy);
        defer h.close();
        try h.keepAt(&conv, 500);
        try waits.published(h.r);
        try h.keepAt(&conv, 650); // deferred
        try h.keepAt(&conv, 1000); // due (delta 500 >= 400)
        try t.expect(rows.write.stepBudget(h.r, 0));
        try t.expect(h.r.sliced.active != null);
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
        try t.expectEqual(@as(u64, 2), h.r.counts.writes);
        try t.expectEqual(@as(usize, 2), h.r.states.items.len);
        try t.expectEqual(@as(u32, 1000), h.r.states.items[1].at);
    }
    // Subcase B: live r.sliced.active abandons mid-gather (NotWhole); drain pass 1 falls back to deferred tip 650.
    {
        const h = try Harness.open("drain-slice-abandon", .off, 6000, 0, policy);
        defer h.close();
        var custom_img = h.r.img.*;
        custom_img.whole = RejectOne.whole;
        RejectOne.bad = null;
        defer RejectOne.bad = null;
        h.r.img = &custom_img;

        try h.keepAt(&conv, 500);
        try waits.published(h.r);
        try h.keepAt(&conv, 650); // deferred
        try h.keepAt(&conv, 1000); // due -> enters r.sliced.active
        try t.expect(rows.write.stepBudget(h.r, 0));
        try t.expect(h.r.sliced.active != null);
        RejectOne.bad = h.s.entries.items[h.entryAt(1000)].saved;

        try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
        try t.expectEqual(@as(u64, 1), h.r.sliced.abandoned);
        try t.expect(h.r.counts.failed >= 1);
        try t.expectEqual(@as(u64, 2), h.r.counts.writes);
        try t.expectEqual(@as(usize, 2), h.r.states.items.len);
        try t.expectEqual(@as(u32, 650), h.r.states.items[1].at);
    }
}

test "rows cadence: Spill.finish eviction of deferred prefix succeeds while extension is mid-gather then abandons" {
    const h = try Harness.open("spill-vs-slice", .finish, 6000, 0, .{ .min_tokens = 256, .min_new_tokens = 400 });
    defer h.close();
    // One shared block and the own file fit the two slots while the earlier sliced writer is deliberately held.
    h.r.keying.block = 512;
    const conv = makeSeq(93, 1200);
    try h.keepAt(&conv, 500);
    try waits.published(h.r);

    var gate: fx.Gate = .{};
    defer gate.release.store(true, .release);
    h.r.file_io = gate.io();
    if (h.r.worker) |w| w.io = gate.io();

    try h.keepAt(&conv, 700); // deferred
    try h.keepAt(&conv, 1000); // due -> starts sliced gather
    try t.expect(rows.write.stepBudget(h.r, 0));
    try t.expect(h.r.sliced.active != null);
    try waitEntered(&gate);

    // Evicting deferred 700 promotes & stages it via eviction pool (promisedForEviction excludes 1000's blocks).
    h.s.remove(h.entryAt(700));
    // Evicting active 1000 abandons its sliced gather.
    h.s.remove(h.entryAt(1000));
    try t.expectEqual(@as(u64, 1), h.r.sliced.abandoned);

    gate.release.store(true, .release);
    try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
    try t.expectEqual(@as(u64, 0), h.r.counts.skipped);
    try t.expectEqual(@as(u64, 2), h.r.counts.writes);
    try t.expectEqual(@as(usize, 2), h.r.states.items.len);
    try t.expectEqual(@as(u32, 700), h.r.states.items[1].at);
}

test "rows cadence: equal-length sibling deferred behind live sliced gather flushes on drain after abandon" {
    const h = try Harness.open("sibling-slice-abandon", .off, 6000, 0, .{ .min_tokens = 256, .min_new_tokens = 400 });
    defer h.close();
    var gate: fx.Gate = .{};
    defer gate.release.store(true, .release);
    h.r.file_io = gate.io();
    const conv = makeSeq(94, 1000);

    h.s.salt = 1;
    try h.keepAt(&conv, 800);
    try t.expect(rows.write.stepBudget(h.r, 0));
    try t.expect(h.r.sliced.active != null);
    try waitEntered(&gate);

    // Distinct tenant with identical tokens at 800 defers behind the live sliced gather (base == e.at).
    h.s.salt = 2;
    try h.keepAt(&conv, 800);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);

    // Drop tenant 1 -> abandons active sliced gather; drain must publish tenant 2's deferred copy.
    h.s.remove(0);
    try t.expectEqual(@as(u64, 1), h.r.sliced.abandoned);
    gate.release.store(true, .release);
    try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    try t.expectEqual(@as(usize, 1), h.r.states.items.len);
    try t.expectEqual(@as(u32, 800), h.r.states.items[0].at);
}

test "rows cadence: age expiry removing persisted base resets cadence to cold seed without losing deferred tip" {
    const h = try Harness.open("expiry-reset", .off, 1 << 20, 60, .{ .min_tokens = 256, .min_turns = 3 });
    defer h.close();
    const conv = makeSeq(95, 800);

    try h.keepAt(&conv, 500);
    try waits.published(h.r);
    try t.expectEqual(@as(usize, 1), h.r.states.items.len);

    // Turn 1 past persisted base 500 defers 540.
    try h.keepAt(&conv, 540);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);

    // Expire persisted base 500; deferred 540 stays intact in RAM.
    h.r.states.items[0].written_s = 1;
    h.r.expire(true);
    try t.expectEqual(@as(usize, 0), h.r.states.items.len);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);

    // Next turn sees longestBase == null -> cold-seeds 580 immediately; drain drops dominated 540 without extra write.
    try h.keepAt(&conv, 580);
    try waits.published(h.r);
    try t.expectEqual(@as(usize, 1), h.r.states.items.len);
    try t.expectEqual(@as(u32, 580), h.r.states.items[0].at);
    try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
    try t.expectEqual(@as(u64, 2), h.r.counts.writes);
    try t.expectEqual(@as(usize, 1), h.r.states.items.len);
}
