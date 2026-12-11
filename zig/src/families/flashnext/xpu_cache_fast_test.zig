//! Fast registry ownership, pointer reuse, partial device setup and teardown while a transfer holds a reference.
const std = @import("std");
const fwd = @import("xpu_forward.zig");
const st = @import("xpu_state.zig");
const fast = @import("xpu_host_cache_fast.zig");
const fixture = @import("xpu_cache_isolation_test.zig");
const t = std.testing;

fn owner(mem: std.mem.Allocator, host: bool) !*fwd.Runner {
    const r = try t.allocator.create(fwd.Runner);
    r.* = undefined;
    r.gpa = mem;
    r.host_cache = host;
    return r;
}

test "XPU cache fast: disabled or VRAM-only configuration makes no metadata allocation" {
    var fail: t.FailingAllocator = .init(t.allocator, .{ .fail_index = 0 });
    const r = try owner(fail.allocator(), true);
    defer t.allocator.destroy(r);
    try fast.enable(r, false);
    try t.expect(!fast.enabled(r));
    try t.expect((try fast.acquire(r)) == null);
    r.host_cache = false;
    try fast.enable(r, true);
    fast.deinit(r);
    try t.expect(!fail.has_induced_failure);
    try t.expectEqual(@as(usize, 0), fail.allocations);
}

test "XPU cache fast: multiple runners, idempotent registration and reused addresses remain isolated" {
    var allocations: t.FailingAllocator = .init(t.allocator, .{});
    const r1 = try owner(allocations.allocator(), true);
    defer t.allocator.destroy(r1);
    const r2 = try owner(allocations.allocator(), true);
    defer t.allocator.destroy(r2);
    defer fast.deinit(r1);
    defer fast.deinit(r2);
    try fast.enable(r1, true);
    try fast.enable(r1, true);
    try fast.enable(r2, true);
    try t.expectEqual(@as(usize, 2), allocations.allocations);
    fast.deinit(r1);
    try t.expect(!fast.enabled(r1) and fast.enabled(r2));
    try fast.enable(r1, true);
    {
        const c = (try fast.acquire(r1)).?;
        defer c.release();
        for (c.slots) |slot| {
            try t.expect(slot.device == null and slot.second.len == 0);
            try t.expect(slot.events[0] == null and slot.events[1] == null);
        }
    }
    fast.deinit(r1);
    fast.deinit(r2);
    try t.expectEqual(@as(usize, 3), allocations.allocations);
    try t.expectEqual(allocations.allocated_bytes, allocations.freed_bytes);
}

test "XPU cache fast: metadata allocation failure leaves no entry and permits retry" {
    var fail: t.FailingAllocator = .init(t.allocator, .{ .fail_index = 0 });
    const r = try owner(fail.allocator(), true);
    defer t.allocator.destroy(r);
    try t.expectError(error.OutOfMemory, fast.enable(r, true));
    try t.expect(!fast.enabled(r));
    r.gpa = t.allocator;
    try fast.enable(r, true);
    fast.deinit(r);
    try t.expect(!fast.enabled(r));
}

test "XPU cache fast: real snapshot and restore use lazy external staging and release everything" {
    fixture.reset();
    fixture.allow_events = true;
    const r = try fixture.createFixture(true, false);
    try fast.enable(r, true);
    try t.expectEqual(@as(usize, 0), fixture.requests('h'));
    fixture.fillPayload();
    const saved = fixture.payload();
    const sn = try st.snapSave(r, 1);
    try t.expectEqual(@as(usize, 2), fixture.requests('h'));
    try t.expectEqual(@as(usize, 1), fixture.requests('p'));
    try t.expectEqual(@as(usize, 2), fixture.requests('e'));
    fixture.poisonPayload();
    for (saved, fixture.payload()) |want, now| try t.expect(want != now);
    r.cur.pos = 2;
    r.cur.history = .{ 91, 92 };
    r.cur.win_open = true;
    r.cur.win_rows = 1;
    try st.snapRestore(r, sn);
    try t.expectEqualSlices(u8, &saved, &fixture.payload());
    try t.expectEqual(@as(u32, 1), r.cur.pos);
    try t.expectEqual([2]i64{ 17, 18 }, r.cur.history);
    try t.expect(!r.cur.win_open);
    try t.expectEqual(@as(u32, 0), r.cur.win_rows);
    st.snapDrop(r, sn);
    r.deinit();
    try fixture.expectFreed();
    try t.expect(!fast.enabled(r));
    try t.expectEqual(@as(usize, 4), fixture.requests('x'));
}

test "XPU cache fast: failure at second staging allocation or event creation drains and frees partial setup" {
    for ([_]bool{ false, true }) |event_failure| {
        fixture.reset();
        fixture.allow_events = true;
        fixture.fail_events = event_failure;
        fixture.fail_host_at = if (event_failure) null else 1;
        const r = try fixture.createFixture(true, false);
        try fast.enable(r, true);
        try t.expectError(error.ZeFailed, st.snapSave(r, 1));
        r.deinit();
        try fixture.expectFreed();
        try t.expect(!fast.enabled(r));
        try t.expectEqual(if (event_failure) @as(usize, 3) else 1, fixture.requests('x'));
    }
}

test "XPU cache fast: teardown waits for an active transfer reference" {
    fixture.reset();
    const r = try fixture.createFixture(true, false);
    defer r.deinit();
    try fast.enable(r, true);
    defer fast.deinit(r);
    const c = (try fast.acquire(r)).?;
    const Work = struct {
        done: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This(), runner: *fwd.Runner) void {
            fast.deinit(runner);
            self.done.store(true, .release);
        }
    };
    var work: Work = .{};
    const thread = std.Thread.spawn(.{}, Work.run, .{ &work, r }) catch |err| {
        c.release();
        return err;
    };
    var released = false;
    var joined = false;
    defer {
        if (!released) c.release();
        if (!joined) thread.join();
    }
    while (fast.enabled(r)) std.atomic.spinLoopHint();
    try t.expect(!work.done.load(.acquire));
    try t.expectError(error.HostCacheClosing, fast.enable(r, true));
    try t.expectError(error.HostCacheClosing, fast.acquire(r));
    try t.expectError(error.HostCacheClosing, st.snapSave(r, 1));
    try t.expectEqual(@as(usize, 0), fixture.requests('h'));
    c.release();
    released = true;
    thread.join();
    joined = true;
    try t.expect(work.done.load(.acquire));
}

test "XPU cache fast: concurrent independent runners can register, transfer and release repeatedly" {
    const Work = struct {
        fn run(r: *fwd.Runner, failed: *std.atomic.Value(bool)) void {
            for (0..32) |_| {
                fast.enable(r, true) catch {
                    failed.store(true, .release);
                    return;
                };
                const c = (fast.acquire(r) catch {
                    failed.store(true, .release);
                    return;
                }) orelse {
                    failed.store(true, .release);
                    return;
                };
                c.release();
                fast.deinit(r);
            }
        }
    };
    var failed: std.atomic.Value(bool) = .init(false);
    var runners: [4]*fwd.Runner = undefined;
    var threads: [4]?std.Thread = @splat(null);
    var made: usize = 0;
    defer for (runners[0..made], threads[0..made]) |r, thread| {
        if (thread) |th| th.join();
        fast.deinit(r);
        t.allocator.destroy(r);
    };
    for (&runners, &threads) |*r, *thread| {
        r.* = try owner(t.allocator, true);
        made += 1;
        thread.* = try std.Thread.spawn(.{}, Work.run, .{ r.*, &failed });
    }
    for (&threads) |*thread| {
        thread.*.?.join();
        thread.* = null;
    }
    try t.expect(!failed.load(.acquire));
    for (runners) |r| try t.expect(!fast.enabled(r));
}

test "XPU cache fast: failed enabled configuration tears down the already constructed runner" {
    fixture.reset();
    const r = try fixture.createFixture(true, false);
    var fail: t.FailingAllocator = .init(r.gpa, .{ .fail_index = 0 });
    r.gpa = fail.allocator();
    try t.expectError(error.OutOfMemory, @import("xpu_host_cache.zig").configureFast(r, true));
    try t.expect(!fast.enabled(r));
    try fixture.expectFreed();
    try t.expectEqual(@as(usize, 1), fail.deallocations);
    try t.expectEqual(@as(usize, 1), fixture.requests('x'));
}
