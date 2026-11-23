//! Staging: a block still being written is charged and gathered once, and a save that fits the permit waits for it.
const std = @import("std");
const waits = @import("rows_test_wait.zig");
const rows = @import("rows_store.zig");
const fixture = @import("rows_async_fixture.zig");
const Fixture = fixture.Fixture;
const Hold = fixture.Gate;
const t = std.testing;

/// A prompt that shares its first 513 tokens with `fixture.prompt(17)`, so their first two blocks are the same files.
fn sibling(salt: u32) [1100]u32 {
    var p = fixture.prompt(salt);
    const base = fixture.prompt(17);
    @memcpy(p[0..513], base[0..513]);
    return p;
}

fn pair() struct { first: [1100]u32, second: [1100]u32 } {
    return .{ .first = fixture.prompt(17), .second = sibling(18) };
}

/// Bounded staging streams on its caller; a save beside a held writer needs its own thread.
const Stager = struct {
    x: *Fixture,
    tokens: []const u32,
    at: u32,
    err: ?anyerror = null,
    evict: bool = false,

    fn run(s: *Stager) void {
        s.x.keep(s.tokens, s.at) catch |err| {
            s.err = err;
            return;
        };
        if (s.evict) s.x.s.remove(0);
    }
};

fn pendingAtLeast(r: *rows.Rows, n: usize) !void {
    const end = waits.deadline();
    while ((if (r.worker) |w| w.pending() else 0) < n) {
        if (rows.write.nowNs() >= end) return error.WriterTimedOut;
        rows.write.io.nap();
    }
}

test "rows stage: a block still being written is charged and gathered once" {
    const x = try Fixture.open("stage-share", .finish, false, 18 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const p = pair();
    var stage1 = Stager{ .x = x, .tokens = &p.first, .at = 900 };
    var stage2 = Stager{ .x = x, .tokens = &p.second, .at = 900 };
    {
        const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
        defer {
            hold.release.store(true, .release);
            thread1.join();
        }
        try Hold.wait(&hold.entered);
        const thread2 = try std.Thread.spawn(.{}, Stager.run, .{&stage2});
        defer {
            hold.release.store(true, .release);
            thread2.join();
        }
        try pendingAtLeast(x.r, 2);
        try t.expectEqual(@as(usize, 2), x.r.worker.?.pending());
        const charged = x.r.worker.?.reserved();
        hold.release.store(true, .release);
        try x.settle();
        try t.expectEqual(@as(usize, 2), x.r.states.items.len);
        try t.expectEqual(x.r.held(), charged);
        try t.expectEqual(x.r.blocks.count() + 2, x.f.gathered);
    }
    try t.expectEqual(@as(?anyerror, null), stage1.err);
    try t.expectEqual(@as(?anyerror, null), stage2.err);
    const saved = try rows.read.read(x.r, 1);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
    try x.f.snapshots().vtable.restore(&x.f, null, saved);
    try t.expect(x.f.restored_ok);
}

test "rows stage: a state whose earlier job failed to write its block is not published" {
    const x = try Fixture.open("stage-lost", .finish, false, 18 << 20);
    defer x.close();
    // A two-chunk handoff backpressures a staged save while its writer is gated; stagers get threads.
    var failing: Hold = .{ .mode = .first_fails, .hold_ns = 10 * std.time.ns_per_s };
    defer failing.release.store(true, .release);
    var fast: Hold = .{ .release = .init(true) };
    x.r.file_io = failing.io();
    const p = pair();
    var stage1 = Stager{ .x = x, .tokens = &p.first, .at = 900 };
    const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
    defer thread1.join();
    try pendingAtLeast(x.r, 1);
    try Hold.wait(&failing.entered);
    x.r.worker.?.io = fast.io(); // job 1 keeps the failing gate; the next job writes through `fast`
    var stage2 = Stager{ .x = x, .tokens = &p.second, .at = 900 };
    const thread2 = try std.Thread.spawn(.{}, Stager.run, .{&stage2});
    defer thread2.join();
    try pendingAtLeast(x.r, 2); // job 2 was submitted while job 1 still promised the shared block
    failing.release.store(true, .release); // fail job 1 only after job 2 skipped that block
    try x.settle();
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
    try t.expectEqual(@as(u64, 2), x.r.failures.count);
    try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    try t.expectEqual(error.MissingBlock, x.r.failures.records[1].?.err);
    try t.expectEqual(@as(u64, 2), x.r.counts.failed);
    try t.expectEqual(@as(u64, 0), x.r.counts.writes);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
}

test "rows stage: a block its writer failed to write is written by the next save, though a job that skipped it is in flight" {
    const x = try Fixture.open("stage-chain", .finish, false, 18 << 20);
    defer x.close();
    var failing: Hold = .{ .mode = .first_fails, .hold_ns = 10 * std.time.ns_per_s };
    defer failing.release.store(true, .release);
    var held: Hold = .{ .hold_ns = 10 * std.time.ns_per_s };
    defer held.release.store(true, .release);
    var fast: Hold = .{ .release = .init(true) };
    x.r.file_io = failing.io();
    const first = fixture.prompt(17);
    const second = sibling(18);
    const third = sibling(19);
    var stage1 = Stager{ .x = x, .tokens = &first, .at = 900 };
    const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
    defer thread1.join();
    try pendingAtLeast(x.r, 1);
    try Hold.wait(&failing.entered);
    x.r.worker.?.io = fast.io();
    var stage2 = Stager{ .x = x, .tokens = &second, .at = 900 };
    const thread2 = try std.Thread.spawn(.{}, Stager.run, .{&stage2});
    defer thread2.join();
    try pendingAtLeast(x.r, 2);
    x.r.worker.?.io = held.io(); // the skipped job's files hold this gate in flight
    failing.release.store(true, .release);
    try Hold.wait(&held.entered);
    const end = waits.deadline();
    while (x.r.failures.count < 1 and rows.write.nowNs() < end) {
        rows.write.reap(x.r);
        rows.write.io.nap();
    }
    x.r.admission.retry_at = 0; // the back-off the first failure set has run out
    try t.expectEqual(@as(usize, 1), x.r.worker.?.pending());
    x.r.worker.?.io = fast.io(); // the next save writes while the skipped job is still in flight
    var stage3 = Stager{ .x = x, .tokens = &third, .at = 900 };
    const thread3 = try std.Thread.spawn(.{}, Stager.run, .{&stage3});
    defer thread3.join();
    try pendingAtLeast(x.r, 2);
    held.release.store(true, .release);
    try x.settle();
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    try t.expectEqual(error.MissingBlock, x.r.failures.records[1].?.err);
    try t.expectEqual(@as(u64, 2), x.r.counts.failed);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
    const saved = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
    try x.f.snapshots().vtable.restore(&x.f, null, saved);
    try t.expect(x.f.restored_ok);
}

test "rows stage: a job a fence cancelled promises no block, so the next save writes its own" {
    const x = try Fixture.open("stage-fence", .finish, false, 18 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const p = pair();
    var stage1 = Stager{ .x = x, .tokens = &p.first, .at = 900 };
    var stage2 = Stager{ .x = x, .tokens = &p.second, .at = 900 };
    {
        const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
        defer {
            hold.release.store(true, .release);
            thread1.join();
        }
        try Hold.wait(&hold.entered);
        rows.write.fence(x.r);
        const thread2 = try std.Thread.spawn(.{}, Stager.run, .{&stage2});
        defer {
            hold.release.store(true, .release);
            thread2.join();
        }
        try pendingAtLeast(x.r, 2);
        hold.release.store(true, .release);
        try x.settle();
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
        try t.expectEqual(@as(u64, 1), x.r.counts.failed);
        try t.expectEqual(error.Cancelled, x.r.failures.records[0].?.err);
    }
    try t.expectEqual(@as(?anyerror, null), stage1.err);
    try t.expectEqual(@as(?anyerror, null), stage2.err);
    const saved = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
    try x.f.snapshots().vtable.restore(&x.f, null, saved);
    try t.expect(x.f.restored_ok);
}

test "rows stage: a normal save larger than the permit waits while full, then writes sliced under the cap" {
    const x = try Fixture.open("stage-big", .finish, false, 1 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(22);
    try x.keep(&first, 600);
    try Hold.wait(&hold.entered);
    x.r.worker.?.limit = x.r.worker.?.bytes();
    const second = fixture.prompt(23);
    try x.keep(&second, 1000);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 1), x.r.worker.?.pending());
    try t.expect(!rows.write.ready(x.r));
    hold.release.store(true, .release);
    try x.idle(2);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 2), x.r.states.items.len);
}

test "rows stage: longest sizes the eviction allowance while keeping the sliced permit bounded" {
    for ([_]u32{ 0, 1100, 1 << 28 }) |longest| {
        const x = try Fixture.sized("stage-longest", .evicted, false, 4 << 10, longest);
        defer x.close();
        const cold = try rows.write.coldCharge(x.r, longest);
        if (longest > 1100) try t.expect(cold > 1 << 30);
        try t.expectEqual(@as(u64, 4 << 10), x.r.staging_bytes);
        try t.expectEqual(@max(4 << 10, @min(cold, x.s.budget)), rows.write.slice.evictionAllowance(x.r));
        var hold: Hold = .{};
        defer hold.release.store(true, .release);
        x.r.file_io = hold.io();
        const p = fixture.prompt(29);
        try x.keep(&p, 1000);
        x.s.remove(0);
        if (longest == 0) {
            try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
            try t.expectEqual(error.StagingFull, x.r.failures.records[0].?.err);
            continue;
        }
        try Hold.wait(&hold.entered);
        try t.expect(x.r.worker.?.bytes() <= try rows.write.coldCharge(x.r, 1000)); // the bound holds the real charge
        hold.release.store(true, .release);
        try x.settle();
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
        const saved = try rows.read.read(x.r, 0);
        defer x.f.snapshots().vtable.drop(&x.f, saved);
        try x.f.snapshots().vtable.restore(&x.f, null, saved);
        try t.expect(x.f.restored_ok);
        try t.expectEqual(@import("rows_fake.zig").fresh(&p), x.f.pass(&x.s, .{ .from = 1000 }));
        try t.expectEqual(@as(u32, p.len), x.f.at);
    }
}

test "rows stage: an eviction cannot wait, so a full permit skips the copy" {
    const x = try Fixture.open("stage-evict", .evicted, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(24);
    var stage1 = Stager{ .x = x, .tokens = &first, .at = 600, .evict = true };
    {
        const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
        defer {
            hold.release.store(true, .release);
            thread1.join();
        }
        try pendingAtLeast(x.r, 1);
        try Hold.wait(&hold.entered);
        x.r.worker.?.limit = x.r.worker.?.bytes();
        const second = fixture.prompt(25);
        try x.keep(&second, 600);
        x.s.remove(0);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
        try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
        try t.expectEqual(error.StagingFull, x.r.failures.records[0].?.err);
        hold.release.store(true, .release);
        try x.settle();
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    }
    try t.expectEqual(@as(?anyerror, null), stage1.err);
}

test "rows stage: a newer save that fits beside the jobs in flight is staged ahead of one that waits" {
    const x = try Fixture.open("stage-ahead", .finish, false, 18 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(26);
    try x.keep(&first, 600);
    try Hold.wait(&hold.entered);
    const used = x.r.worker.?.bytes();
    x.r.worker.?.limit = used + 2500; // fits a 100-token state's own file, not a 600-token state's first block
    const second = fixture.prompt(27);
    try x.keep(&second, 600);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expect(!rows.write.ready(x.r));
    const third = fixture.prompt(28);
    try x.keep(&third, 100);
    try t.expectEqual(@as(usize, 2), x.r.worker.?.pending());
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    hold.release.store(true, .release);
    try x.idle(3);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
}

test "rows stage: a close writes the saves that waited for room" {
    for ([_]rows.Spill{ .off, .finish }) |spill| {
        const x = try Fixture.open("stage-close", spill, false, 9 << 20);
        defer x.close();
        var hold: Hold = .{};
        defer hold.release.store(true, .release);
        x.r.file_io = hold.io();
        const first = fixture.prompt(29);
        var stage1 = Stager{ .x = x, .tokens = &first, .at = 600 };
        {
            const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
            defer {
                hold.release.store(true, .release);
                thread1.join();
            }
            try pendingAtLeast(x.r, 1);
            try Hold.wait(&hold.entered);
            x.r.worker.?.limit = x.r.worker.?.bytes();
            const second = fixture.prompt(30);
            try x.keep(&second, 600);
            try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
            hold.release.store(true, .release);
            try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
            try t.expectEqual(@as(usize, 2), x.r.states.items.len);
            try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
        }
        try t.expectEqual(@as(?anyerror, null), stage1.err);
    }
}

test "rows stage: a save that waited for room and lost its entry is counted as skipped" {
    const x = try Fixture.open("stage-lost-entry", .off, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(31);
    var stage1 = Stager{ .x = x, .tokens = &first, .at = 600 };
    {
        const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
        defer {
            hold.release.store(true, .release);
            thread1.join();
        }
        try pendingAtLeast(x.r, 1);
        try Hold.wait(&hold.entered);
        x.r.worker.?.limit = x.r.worker.?.bytes();
        const second = fixture.prompt(32);
        try x.keep(&second, 600);
        try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
        for (x.s.entries.items, 0..) |e, i| if (e == x.r.waiting.?) {
            x.s.remove(i);
            break;
        };
        try t.expect(x.r.waiting == null);
        try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
        try t.expectEqual(error.StagingFull, x.r.failures.records[0].?.err);
        hold.release.store(true, .release);
        try x.settle();
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    }
    try t.expectEqual(@as(?anyerror, null), stage1.err);
}

test "rows stage: losing the older of two waiting saves counts it as skipped" {
    const x = try Fixture.open("stage-two-waiters", .off, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(41);
    try x.keep(&first, 600);
    try Hold.wait(&hold.entered);
    x.r.worker.?.limit = x.r.worker.?.bytes();
    const second = fixture.prompt(42);
    try x.keep(&second, 600);
    const older = x.r.waiting.?;
    const third = fixture.prompt(43);
    try x.keep(&third, 600);
    try t.expectEqual(@as(usize, 2), x.r.queue.items.len);
    const newer = x.r.waiting.?;
    try t.expect(newer != older);
    for (x.s.entries.items, 0..) |e, i| if (e == older) {
        x.s.remove(i);
        break;
    };
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
    try t.expectEqual(error.StagingFull, x.r.failures.records[0].?.err);
    try t.expect(x.r.waiting == newer);
    try t.expect(x.r.queue.items[0].entry == newer and x.r.queue.items[0].waited);
    hold.release.store(true, .release);
    try x.idle(2);
    try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
}

test "rows stage: an eviction refused by a same-name write records it and charges nothing" {
    var hold: Hold = .{};
    const x = try Fixture.open("stage-same-name-evict", .finish, false, 1 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(61);
    try x.keep(&tokens, 1000); // its sliced job starts and gathers every file while the worker is held
    try Hold.wait(&hold.entered);
    while (x.r.sliced.active != null) _ = rows.write.step(x.r);
    try t.expectEqual(@as(usize, 1), x.r.worker.?.pending());
    x.s.remove(0); // the entry leaves RAM; its fully gathered job is still writing
    x.f.prompt = &tokens;
    x.f.at = 1000;
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans)); // a new entry with the same state name
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    x.s.remove(0); // an eviction cannot wait: the refusal is recorded, not silent
    try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
    try t.expectEqual(error.AlreadyWriting, x.r.failures.records[0].?.err);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    hold.release.store(true, .release);
    try x.settle();
    try t.expectEqual(@as(usize, 1), x.r.states.items.len); // the older job still publishes its state
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
}

test "rows stage: a save that waited and loses its entry after a reap still counts, under an id no job holds" {
    const x = try Fixture.open("stage-lost-after-reap", .off, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(51);
    var stage1 = Stager{ .x = x, .tokens = &first, .at = 600 };
    {
        const thread1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
        defer {
            hold.release.store(true, .release);
            thread1.join();
        }
        try pendingAtLeast(x.r, 1);
        try Hold.wait(&hold.entered);
        const limit = x.r.worker.?.limit;
        x.r.worker.?.limit = x.r.worker.?.bytes();
        const second = fixture.prompt(52);
        try x.keep(&second, 600);
        const lost = x.r.waiting.?;
        hold.release.store(true, .release);
        try x.settle();
        try t.expect(x.r.waiting == null);
        try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
        x.r.worker.?.limit = limit;
        const third = fixture.prompt(53);
        try x.keep(&third, 600);
        const staged_as = x.r.next_job;
        try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
        for (x.s.entries.items, 0..) |e, i| if (e == lost) {
            x.s.remove(i);
            break;
        };
        try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
        try t.expectEqual(error.StagingFull, x.r.failures.records[0].?.err);
        try t.expect(x.r.failures.records[0].?.id != staged_as);
        try x.settle();
        try t.expectEqual(@as(usize, 2), x.r.states.items.len);
    }
    try t.expectEqual(@as(?anyerror, null), stage1.err);
}

/// A monotonic admission clock and a free-space answer, so a brake is visible as one fixed tick.
const ReviewDisk = struct {
    fn tick() ?u64 {
        return 100;
    }
    fn free(_: [:0]const u8) ?u64 {
        return 1 << 30;
    }
    fn use(x: *Fixture) void {
        x.r.admission.clock = tick;
        x.r.admission.free = free;
    }
};

test "rows stage: a same-name re-keep survives the older job failing" {
    var hold: Hold = .{ .mode = .first_fails };
    const x = try Fixture.open("stage-same-name", .off, false, 1 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    ReviewDisk.use(x);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(217);
    x.f.prompt = &tokens;
    x.f.at = 1000;
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans));
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    while (x.r.sliced.active != null) try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expectEqual(@as(usize, 1), x.r.worker.?.pending());
    x.s.remove(0);
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans));
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expect(!rows.write.stepBudget(x.r, 0));
    // The re-keep waits on the older job instead of being consumed by its name.
    try t.expect(x.r.sliced.waiting_name != null);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    hold.release.store(true, .release);
    try x.settle();
    try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    // The brake cleared, the kept save is still pending and publishes without a second charge.
    x.r.admission.retry_at = 0;
    try x.idle(1);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
}

test "rows stage: a same-name re-keep coalesces only after the older job publishes" {
    var hold: Hold = .{};
    const x = try Fixture.open("stage-same-ok", .off, false, 1 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(220);
    x.f.prompt = &tokens;
    x.f.at = 1000;
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans));
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    while (x.r.sliced.active != null) try t.expect(rows.write.stepBudget(x.r, 0));
    x.s.remove(0);
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans));
    try t.expect(!rows.write.stepBudget(x.r, 0));
    try t.expect(x.r.sliced.waiting_name != null);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    hold.release.store(true, .release);
    try x.settle();
    // The published state satisfies the held save; the retry touches it instead of writing again.
    try t.expect(rows.write.step(x.r));
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(u64, 0), x.r.counts.failed);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
}

/// Allocates normally and holds the payload free for a bounded spell, placing the test inside worker cleanup.
const PausedFree = struct {
    entered: std.atomic.Value(bool) = .init(false),

    fn allocate(_: *anyopaque, bytes: usize, align_: std.mem.Alignment, ret: usize) ?[*]u8 {
        return std.heap.page_allocator.rawAlloc(bytes, align_, ret);
    }

    fn free(ctx: *anyopaque, payload: []u8, align_: std.mem.Alignment, ret: usize) void {
        const p: *PausedFree = @ptrCast(@alignCast(ctx));
        const until = rows.write.nowNs() + 200 * std.time.ns_per_ms;
        p.entered.store(true, .release);
        while (rows.write.nowNs() < until) rows.write.io.nap();
        std.heap.page_allocator.rawFree(payload, align_, ret);
    }

    fn allocator(p: *PausedFree) std.mem.Allocator {
        return .{ .ptr = p, .vtable = &.{ .alloc = allocate, .resize = std.mem.Allocator.noResize, .remap = std.mem.Allocator.noRemap, .free = free } };
    }
};

test "rows stage: stop treats a job still in cleanup as a neutral cancellation" {
    var hold: Hold = .{ .mode = .full };
    var paused: PausedFree = .{};
    const x = try Fixture.open("stage-stop-held", .off, false, 1 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    ReviewDisk.use(x);
    x.r.file_io = hold.io();
    x.r.sliced.payload_allocator = paused.allocator();
    const tokens = fixture.prompt(238);
    x.f.prompt = &tokens;
    x.f.at = 1000;
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans));
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    hold.release.store(true, .release);
    // The failed append has set the worker's flags and paused inside cleanup, before its completion store.
    try Hold.wait(&paused.entered);
    try t.expect(!x.r.sliced.active.?.job.done.load(.acquire));
    rows.write.stop(x.r, rows.write.nowNs() + 2 * std.time.ns_per_s);
    try t.expectEqual(error.Cancelled, x.r.failures.records[0].?.err);
    try t.expectEqual(@as(u8, 0), x.r.admission.failures);
    try t.expectEqual(@as(u64, 0), x.r.admission.retry_at);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
}

test "rows stage: stop records a completed worker failure and arms the brake" {
    var hold: Hold = .{ .mode = .full };
    const x = try Fixture.open("stage-stop-failed", .off, false, 1 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    ReviewDisk.use(x);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(239);
    x.f.prompt = &tokens;
    x.f.at = 1000;
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans));
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    hold.release.store(true, .release);
    try Hold.wait(&x.r.sliced.active.?.job.done);
    rows.write.stop(x.r, rows.write.nowNs() + 2 * std.time.ns_per_s);
    try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    try t.expectEqual(@as(u8, 1), x.r.admission.failures);
    try t.expectEqual(@as(u64, 101), x.r.admission.retry_at);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
}

test "rows stage: a synchronous prepublication abort returns its reservation without clearing the brake" {
    const x = try Fixture.open("stage-sync-abort", .off, true, 1 << 20);
    defer x.close();
    ReviewDisk.use(x);
    x.r.admission.failures = 3;
    x.r.admission.retry_at = 160;
    x.r.admission.failed_free = 1; // a free-space increase lets the attempt reserve without resetting the brake
    const tokens = fixture.prompt(237);
    x.f.prompt = &tokens;
    x.f.at = 1000;
    try t.expect(x.s.keep(&tokens, 1000, null, x.f.starts, x.f.spans));
    try t.expect(rows.write.stepBudget(x.r, 0)); // begin only: the reservation is taken, no unit is written
    try t.expect(x.r.admission.reserved > 0);
    x.s.remove(0);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(u64, 0), x.r.counts.written);
    try t.expectEqual(@as(u64, 160), x.r.admission.retry_at);
    try t.expectEqual(@as(u8, 3), x.r.admission.failures);
}
