//! Staging lifecycle: same-name retries, worker shutdown, and admission failure accounting.
const std = @import("std");
const rows = @import("rows_store.zig");
const fixture = @import("rows_async_fixture.zig");
const Fixture = fixture.Fixture;
const Hold = fixture.Gate;
const t = std.testing;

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
