//! Borrowed keeps retain live rows across permit waits and stream images larger than the whole permit.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fixture = @import("rows_async_fixture.zig");
const fake = @import("rows_fake.zig");
const waits = @import("rows_test_wait.zig");
const t = std.testing;
const notes = @import("prompt_cache_note.zig");

fn transient(_: *anyopaque, _: pc.Saved) bool {
    return true;
}

fn restore(x: *fixture.Fixture, tokens: []const u32, at: u32) !void {
    return restored(x, tokens, at) catch |err| {
        std.debug.print("borrowed restore at {d}: {s}; {d} states, {d} writes, {d} skips\n", .{ at, @errorName(err), x.r.states.items.len, x.r.counts.writes, x.r.counts.skipped });
        return err;
    };
}

fn restored(x: *fixture.Fixture, tokens: []const u32, at: u32) !void {
    for (x.s.entries.items) |e| {
        x.s.expired(e.saved);
        const k: *fake.Kept = @ptrCast(@alignCast(e.saved));
        @memset(k.img, 0xa5);
    }
    x.s.collectExpired();
    try waits.published(x.r);
    const best = x.r.best(tokens, &.{}, &.{}, 0) orelse return error.MissingNewest;
    try t.expectEqual(at, x.r.states.items[best].at);
    x.f.gathers = 0;
    const plan = try x.s.begin(fixture.a, tokens, 0, &.{}, &.{}, null, &.{});
    defer fixture.a.free(plan.marks);
    try t.expectEqual(at, plan.from);
    _ = x.f.pass(&x.s, plan);
    try t.expect(x.f.restored_ok);
    try t.expectEqual(fake.fresh(tokens), x.f.sum);
}

const Keep = struct {
    x: *fixture.Fixture,
    tokens: []const u32,
    at: u32 = 1000,
    idle_step: bool = true,
    waiting: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    earlier_published: bool = false,
    err: ?anyerror = null,
    heard: notes.Heard = .{},

    fn run(k: *@This()) void {
        k.heard.signal = &k.waiting;
        k.heard.signal_text = "1000 borrowed tokens";
        notes.sink = &k.heard;
        defer notes.sink = null;
        if (k.idle_step) {
            k.x.keep(k.tokens, k.at) catch |err| {
                k.err = err;
            };
        } else {
            k.x.f.prompt = k.tokens;
            k.x.f.at = k.at;
            t.expect(k.x.s.keep(k.tokens, k.at, null, k.x.f.starts, k.x.f.spans)) catch |err| {
                k.err = err;
            };
        }
        for (k.x.r.states.items) |state| if (state.at == 900) {
            k.earlier_published = true;
            break;
        };
        k.done.store(true, .release);
    }

    fn reachedWait(k: *@This()) !bool {
        const end = waits.deadline();
        while (!k.waiting.load(.acquire) and !k.done.load(.acquire)) {
            if (rows.write.nowNs() >= end) return error.KeepTimedOut;
            rows.write.io.nap();
        }
        return k.waiting.load(.acquire);
    }
};

test "borrowed spill: a newest keep waits for the earlier write and restores after its rows expire" {
    for ([_]bool{ false, true }) |oversized| for ([_]rows.Spill{ .off, .finish, .evicted }) |spill| {
        const x = try fixture.Fixture.open("borrowed-busy", spill, false, 9 << 20);
        defer x.close();
        var image = x.r.img.*;
        image.transient = transient;
        x.r.img = &image;
        var hold: fixture.Gate = .{};
        defer hold.release.store(true, .release);
        x.r.file_io = hold.io();
        const tokens = fixture.prompt(73);
        var earlier: Keep = .{ .x = x, .tokens = &tokens, .at = 900, .idle_step = false };
        const earlier_thread = try std.Thread.spawn(.{}, Keep.run, .{&earlier});
        defer {
            hold.release.store(true, .release);
            earlier_thread.join();
        }
        try fixture.Gate.wait(&hold.entered);
        const used = x.r.worker.?.bytes();
        // One image fills the permit; a shared prefix can stage later, while a cold image needs the fallback.
        const limit = used;
        x.r.worker.?.limit = limit;
        const next = if (oversized) fixture.prompt(76) else tokens;
        var keep: Keep = .{ .x = x, .tokens = &next };
        const thread = try std.Thread.spawn(.{}, Keep.run, .{&keep});
        const waiting = keep.reachedWait();
        hold.release.store(true, .release);
        thread.join();
        try t.expect(try waiting);
        if (earlier.err) |err| return err;
        if (keep.err) |err| return err;
        try t.expect(keep.earlier_published);
        const reason = if (oversized) "StagingFull" else "StagingBusy";
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, keep.heard.text(), reason));
        try t.expect(std.mem.indexOf(u8, keep.heard.text(), "1000 borrowed tokens") != null);
        const action: []const u8 = if (oversized) "streaming bounded pieces" else "waiting for staging permit";
        try t.expect(std.mem.indexOf(u8, keep.heard.text(), action) != null);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
        try t.expectEqual(oversized, x.r.stage.len > 0);
        try restore(x, &next, 1000);
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try t.expectEqual(limit, x.r.worker.?.limit);
    };
}

test "borrowed spill: an image larger than the whole permit streams before expiry" {
    for ([_]bool{ false, true }) |sync| for ([_]rows.Spill{ .off, .finish, .evicted }) |spill| {
        const x = try fixture.Fixture.open("borrowed-big", spill, sync, 1024);
        defer x.close();
        var image = x.r.img.*;
        image.transient = transient;
        x.r.img = &image;
        var tokens: [2200]u32 = undefined;
        for (&tokens, 0..) |*token, i| token.* = @intCast(i + 74);
        try x.keep(&tokens, 2000);
        try t.expectEqual(@as(u64, 1024), x.r.staging_bytes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        // The fallback owns a piece, never a permit-sized arena of the complete image.
        try t.expect(x.r.stage.len < x.s.entries.items[0].bytes);
        // Its retained `stage` scratch (rows_file.stage, aligned 16 KiB) is outside the staging permits.
        try t.expect(x.r.stage.len >= 1 << 14);
        if (x.r.worker) |w| {
            try t.expectEqual(@as(u64, 0), w.bytes());
            try t.expect(w.bytes() <= rows.write.hostBytes(x.r));
        }
        try restore(x, &tokens, 2000);
    };
}

test "borrowed spill: the startup ceiling names the whole-image allowance a spill-off borrow still stages in" {
    const x = try fixture.Fixture.sized("borrowed-ceiling", .off, false, 6000, 1100);
    defer x.close();
    var image = x.r.img.*;
    image.transient = transient;
    x.r.img = &image;
    const allowance = rows.write.slice.evictionAllowance(x.r);
    try t.expect(allowance > x.r.staging_bytes);
    try t.expectEqual(x.r.staging_bytes + allowance, rows.write.hostBytes(x.r));
    var buf: [rows.write.slice.plan_len]u8 = undefined;
    const plan = rows.write.formatHostPlan(x.r, &buf);
    try t.expect(std.mem.indexOf(u8, plan, "borrowed whole images") != null);
    try t.expect(std.mem.indexOf(u8, plan, "one file over the sliced cap may go alone in its pool") != null);
    var hold: fixture.Gate = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(221);
    var staging: Keep = .{ .x = x, .tokens = &tokens, .idle_step = false };
    const staging_thread = try std.Thread.spawn(.{}, Keep.run, .{&staging});
    defer {
        hold.release.store(true, .release);
        staging_thread.join();
    }
    try fixture.Gate.wait(&hold.entered);
    // A borrowed keep stages its bounded handoff past the sliced cap, and the ceiling the plan names covers it.
    const held = x.r.worker.?.bytes();
    try t.expect(held > x.r.staging_bytes);
    try t.expect(x.r.staging_bytes + held <= rows.write.hostBytes(x.r));
    hold.release.store(true, .release);
    try x.idle(1);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
}

test "borrowed spill: a nontransient family still defers an eviction-only save" {
    const x = try fixture.Fixture.open("borrowed-ordinary", .evicted, false, 9 << 20);
    defer x.close();
    const tokens = fixture.prompt(75);
    try x.keep(&tokens, 1000);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), x.f.gathered);
    try t.expect(x.r.worker == null);
    x.s.remove(0);
    try x.settle();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
}

/// The same-name keep's own handshake; the wait event is heard from the data path, not a scheduler guess.
const SameKeep = struct {
    x: *fixture.Fixture,
    tokens: []const u32,
    waiting: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    heard: notes.Heard = .{},

    fn run(k: *SameKeep) void {
        k.heard.signal = &k.waiting;
        k.heard.signal_text = "waiting for the earlier write";
        notes.sink = &k.heard;
        defer notes.sink = null;
        k.x.keep(k.tokens, 200) catch |err| {
            k.err = err;
        };
    }
};

/// One admission tick and a steady free-space answer, so the retry refusal does not depend on host disk churn.
const FixedDisk = struct {
    fn tick() ?u64 {
        return 100;
    }
    fn free(_: [:0]const u8) ?u64 {
        return 1 << 30;
    }
};

test "borrowed spill: a same-name keep waits for the older write instead of losing its save" {
    var hold: fixture.Gate = .{ .mode = .first_fails };
    const x = try fixture.Fixture.open("borrowed-same-name", .off, false, 9 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    x.r.admission.clock = FixedDisk.tick;
    x.r.admission.free = FixedDisk.free;
    var image = x.r.img.*;
    image.transient = transient;
    x.r.img = &image;
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(77);
    try x.keep(&tokens, 200); // One file fits a slot, so source ownership ends before the held append
    try fixture.Gate.wait(&hold.entered);
    x.s.remove(0); // A leaves RAM; its write in flight will fail after release
    var keep: SameKeep = .{ .x = x, .tokens = &tokens };
    const thread = try std.Thread.spawn(.{}, SameKeep.run, .{&keep});
    const end = rows.write.nowNs() + 2 * std.time.ns_per_s;
    while (!keep.waiting.load(.acquire) and rows.write.nowNs() < end) rows.write.io.nap();
    const reached = keep.waiting.load(.acquire);
    hold.release.store(true, .release);
    thread.join();
    try t.expect(reached); // the borrowed wait itself was heard before the older writer was released
    if (keep.err) |err| return err;
    // The older write fails; the retry is refused by the brake it armed, and the refusal is recorded.
    try t.expectEqual(@as(u64, 1), x.r.counts.failed);
    try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
    try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    try t.expectEqual(error.UnderFreeDiskFloor, x.r.failures.records[1].?.err);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
}
