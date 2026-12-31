//! Pressure shedding and lossless eviction reuse go through the real RAM store and attached disk owner.
const std = @import("std");
const support = @import("active_kv_spill_fixture.zig");
const t = support.t;
const pc = support.pc;
const rows = support.rows;
const Fixture = support.Fixture;
const a = t.allocator;

test "active KV spill: pressure reaches its watermark in one visit while borrowed active state stays live" {
    var f: @import("prompt_cache_fake.zig").Fake = .{ .gpa = a };
    var s = pc.Store.init(a, f.snapshots(), .{ .min_prompt = 0, .min_gap = 1 }, 1000);
    defer s.deinit();
    const prompts = [_][5]u32{ .{ 1, 2, 3, 4, 5 }, .{ 5, 6, 7, 8, 9 }, .{ 9, 10, 11, 12, 13 } };
    for (prompts) |p| {
        f.at = 3;
        try t.expect(s.keep(&p, 3, null, &.{}, &.{}));
    }
    const active = s.entries.items[0];
    active.borrowers = 1;
    defer s.release(active);
    try t.expect(@import("prompt_cache_shed.zig").shed(&s, active.bytes));
    try t.expectEqual(active.bytes, s.held);
    try t.expectEqual(@as(usize, 1), s.entries.items.len);
    try t.expectEqual(active, s.entries.items[0]);
}

test "active KV spill: eviction availability and sync checks run off the engine thread" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("thread", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(87);
    try x.keep(&p, 300);
    x.s.remove(0);
    if (comptime @hasField(rows.Rows, "eviction")) {
        const tier = x.r.eviction.?;
        try support.wait(tier, struct {
            fn ready(s: @TypeOf(tier)) bool {
                return s.written.load(.acquire) == 1;
            }
        }.ready);
    } else {
        while (x.r.worker) |w| {
            rows.write.reap(x.r);
            if (w.pending() == 0) break;
            rows.write.io.nap();
        }
    }
    try t.expect(x.probe.entered.load(.acquire));
    try t.expectEqual(@as(usize, 0), x.probe.on_engine.load(.acquire));
}

test "active KV spill: an evicted canonical image restores byte for byte with salts and exact prefix metadata" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("exact", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(888);
    x.s.salt = 7;
    try x.keep(&p, 300);
    const K = @import("rows_fake.zig").Kept;
    const saved: *K = @ptrCast(@alignCast(x.s.entries.items[0].saved));
    const wanted = try a.dupe(u8, saved.img);
    defer a.free(wanted);
    x.s.remove(0);
    if (comptime @hasField(rows.Rows, "eviction")) {
        const tier = x.r.eviction.?;
        try support.wait(tier, struct {
            fn ready(s: @TypeOf(tier)) bool {
                return s.written.load(.acquire) == 1;
            }
        }.ready);
        const first = @import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{});
        if (first) |e| x.s.release(e);
        try support.wait(tier, struct {
            fn ready(s: @TypeOf(tier)) bool {
                return s.read.load(.acquire) > 0;
            }
        }.ready);
        x.s.salt = 8;
        try t.expect(@import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{}) == null);
        x.s.salt = 7;
        const e = @import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{}) orelse return error.NoEvictedPrefix;
        defer x.s.release(e);
        const restored: *K = @ptrCast(@alignCast(e.saved));
        try t.expectEqualSlices(u8, wanted, restored.img);
        try t.expectEqual(@as(u32, 300), e.at);
    } else try t.expect(false);
}

test "active KV spill: disk sync failure publishes no partial state and releases bounded staging" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("sync-fault", 1 << 20);
    defer x.close();
    x.probe.fail_at.store(2, .release);
    const p = support.fx.prompt(902);
    try x.keep(&p, 300);
    x.s.remove(0);
    if (comptime @hasField(rows.Rows, "eviction")) {
        const tier = x.r.eviction.?;
        try support.wait(tier, struct {
            fn ready(s: @TypeOf(tier)) bool {
                return s.failed.load(.acquire) > 0 and s.staged.load(.acquire) == 0;
            }
        }.ready);
        try t.expect(x.probe.syncs.load(.acquire) >= 2);
        try t.expectEqual(@as(u64, 0), tier.held.load(.acquire));
        try t.expectEqual(@as(usize, 0), support.fx.files(tier.dir, ".ev"));
        try t.expectEqual(@as(usize, 0), support.fx.files(tier.dir, ".part"));
        x.probe.fail_sync.store(false, .release);
        try x.keep(&p, 300);
        x.s.remove(0);
        try support.wait(tier, struct {
            fn ready(s: @TypeOf(tier)) bool {
                return s.written.load(.acquire) == 1;
            }
        }.ready);
    } else try t.expect(false);
}

test "active KV spill: expiry collection keeps an in-flight pinned state until its last pin returns" {
    var f: @import("prompt_cache_fake.zig").Fake = .{ .gpa = a, .at = 3 };
    var s = pc.Store.init(a, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer s.deinit();
    try t.expect(s.keep(&.{ 1, 2, 3, 4 }, 3, null, &.{}, &.{}));
    const e = s.entries.items[0];
    e.spill_pins = 1;
    e.expired = true;
    s.collectExpired();
    try t.expectEqual(@as(usize, 1), s.entries.items.len);
    e.spill_pins = 0;
    s.collectExpired();
    try t.expectEqual(@as(usize, 0), s.entries.items.len);
}

test "active KV spill: Windows refuses the POSIX disk tier" {
    if (@import("builtin").os.tag != .windows) return error.SkipZigTest;
    const Store = @import("eviction_spill.zig").Store;
    try t.expectError(error.SpillPlatform, Store.open(".", 1 << 20, 0, 1 << 30, 1 << 22, .{}));
}

test "active KV spill: with wait_lock, pending() and hasPending() answer once the lock's holder lets go" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("held-lock", 1 << 20);
    defer x.close();
    const tier = x.r.eviction.?;
    const Asker = struct {
        busy: std.atomic.Value(u8) = .init(unsaid),
        const unsaid = 2;
        fn ask(self: *@This(), s: @TypeOf(tier), all: bool) void {
            self.busy.store(@intFromBool(if (all) s.hasPending() else s.pending(@splat(0))), .release);
        }
    };
    for ([_]bool{ false, true }) |all| {
        var asker: Asker = .{};
        while (!tier.mutex.tryLock()) std.Thread.yield() catch {};
        const thread = std.Thread.spawn(.{}, Asker.ask, .{ &asker, tier, all }) catch |err| {
            tier.mutex.unlock();
            return err;
        };
        std.Io.sleep(t.io, .fromMilliseconds(20), .awake) catch {}; // a call that did not wait has answered by now
        const early = asker.busy.load(.acquire);
        tier.mutex.unlock();
        thread.join();
        try t.expectEqual(Asker.unsaid, early);
        try t.expectEqual(0, asker.busy.load(.acquire)); // nothing was ever kept
    }
}
