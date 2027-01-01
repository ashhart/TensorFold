//! Durable point tickets: exact publish association, refusal, eviction and metadata-only touch.
const std = @import("std");
const t = std.testing;
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const chain = @import("rows_chain.zig");
const images = @import("cache_images.zig");
const keep = @import("prompt_cache_keep.zig");
const fixture = @import("rows_async_fixture.zig");
const Fixture = fixture.Fixture;
const ask_mod = @import("rows_ask.zig");

fn keepAt(x: *Fixture, tokens: []const u32, at: u32, frame: u32) ?keep.Kept {
    x.f.prompt = tokens;
    x.f.at = at;
    if (frame != 0) return images.keepBornFramePoint(&x.s, tokens, at, at, null, &.{}, &.{}, &.{}, frame);
    return keep.keepBornPoint(&x.s, tokens, at, at, null, &.{}, &.{});
}

fn keepStarts(x: *Fixture, tokens: []const u32, at: u32, starts: []const u32) ?keep.Kept {
    x.f.prompt = tokens;
    x.f.at = at;
    x.f.starts = starts;
    return keep.keepBornPoint(&x.s, tokens, at, at, null, starts, &.{});
}

/// Count allocation calls and poison freed bytes, so a read after a free cannot silently pass.
const Poison = struct {
    child: std.mem.Allocator,
    fn allocator(p: *Poison) std.mem.Allocator {
        return .{ .ptr = p, .vtable = &vtable };
    }
    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const p: *Poison = @ptrCast(@alignCast(ctx));
        return p.child.rawAlloc(n, alignment, ra);
    }
    fn resize(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, n: usize, ra: usize) bool {
        const p: *Poison = @ptrCast(@alignCast(ctx));
        return p.child.rawResize(old, alignment, n, ra);
    }
    fn remap(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const p: *Poison = @ptrCast(@alignCast(ctx));
        return p.child.rawRemap(old, alignment, n, ra);
    }
    fn free(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const p: *Poison = @ptrCast(@alignCast(ctx));
        @memset(old, 1);
        p.child.rawFree(old, alignment, ra);
    }
    const vtable: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };
};

test "durable point: RAM-only image keeps mint no ticket" {
    const x = try Fixture.open("point-image", .off, false, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(3);
    const kept = keepAt(x, &tokens, 600, 1).?;
    try t.expect(kept.ok and kept.ticket == null);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
}

test "durable point: queued touches wait for publish, then found, then eviction misses" {
    const x = try Fixture.open("point-race", .off, true, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(5);
    const kept = keepAt(x, &tokens, 700, 0).?;
    try t.expect(kept.ok and kept.ticket != null);
    const name = kept.ticket.?;
    try t.expectEqual(rows.write.Touch.pending, rows.write.touchPoint(x.r, name));
    var steps: usize = 0;
    while (x.r.states.items.len == 0 and steps < 256) : (steps += 1) {
        try t.expectEqual(rows.write.Touch.pending, rows.write.touchPoint(x.r, name));
        _ = rows.write.stepBudget(x.r, 100 * std.time.ns_per_ms);
    }
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    const gathered = x.f.gathered;
    try t.expectEqual(rows.write.Touch.found, rows.write.touchPoint(x.r, name));
    try t.expectEqual(gathered, x.f.gathered);
    x.r.remove(0);
    try t.expectEqual(rows.write.Touch.missing, rows.write.touchPoint(x.r, name));
}

test "durable point: a refused save never becomes found and an unpublished ticket waits" {
    const x = try Fixture.open("point-refuse", .off, true, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(7);
    const kept = keepAt(x, &tokens, 700, 0).?;
    try t.expect(kept.ok and kept.ticket != null);
    const name = kept.ticket.?;
    x.r.cap = 1;
    var steps: usize = 0;
    while (rows.write.touchPoint(x.r, name) == .pending and steps < 256) : (steps += 1) {
        _ = rows.write.stepBudget(x.r, 100 * std.time.ns_per_ms);
    }
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(rows.write.Touch.missing, rows.write.touchPoint(x.r, name));
    try t.expect(x.r.failures.count == 0);
    try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
}

test "durable point: repeat keeps of a pending sync save retain their exact ticket" {
    const x = try Fixture.open("point-repeat-ticket", .off, true, 1 << 20);
    defer x.close();
    x.r.second_sight = .{ .configured = true, .enabled = true };
    const tokens = fixture.prompt(5);
    const first = keepAt(x, &tokens, 700, 0).?;
    try t.expect(first.ok and first.ticket == null); // first sight is refused
    const queued = keepAt(x, &tokens, 700, 0).?;
    try t.expect(queued.ok and queued.ticket != null);
    const name = queued.ticket.?;
    const pending = keepAt(x, &tokens, 700, 0).?;
    try t.expect(pending.ok and pending.ticket != null);
    try t.expect(std.mem.eql(u8, &pending.ticket.?, &name));
    _ = rows.write.step(x.r);
    try t.expect(x.r.job != null);
    const job = keepAt(x, &tokens, 700, 0).?;
    try t.expect(job.ok and job.ticket != null);
    try t.expect(std.mem.eql(u8, &job.ticket.?, &name));
}

test "durable point: a second-sight queued or job save keeps its original starts" {
    const x = try Fixture.keyed("point-starts-ticket", .off, true, 1 << 20, 0, 1, true);
    defer x.close();
    x.r.second_sight = .{ .configured = true, .enabled = true };
    const tokens = fixture.prompt(5);
    const a_starts = [_]u32{ 100, 300 };
    const b_starts = [_]u32{ 100, 150 };
    const first = keepStarts(x, &tokens, 700, &a_starts).?;
    try t.expect(first.ok and first.ticket == null); // first sight is refused
    const queued = keepStarts(x, &tokens, 700, &a_starts).?;
    try t.expect(queued.ok and queued.ticket != null);
    const pending = keepStarts(x, &tokens, 700, &b_starts).?;
    try t.expect(pending.ok and pending.ticket != null);
    try t.expect(std.mem.eql(u8, &pending.ticket.?, &queued.ticket.?));
    _ = rows.write.step(x.r);
    try t.expect(x.r.job != null);
    const job = keepStarts(x, &tokens, 700, &b_starts).?;
    try t.expect(job.ok and job.ticket != null);
    try t.expect(std.mem.eql(u8, &job.ticket.?, &queued.ticket.?));
}

test "durable point: an async worker save keeps its ticket when starts change" {
    const x = try Fixture.keyed("point-worker-ticket", .off, false, 1 << 20, 0, 1, true);
    defer x.close();
    var gate: fixture.Gate = .{};
    x.r.file_io = gate.io();
    defer x.leave(&gate); // the gate is in this frame: its writer leaves before the frame does
    x.r.second_sight = .{ .configured = true, .enabled = true };
    const tokens = fixture.prompt(5);
    const a_starts = [_]u32{ 100, 300 };
    const b_starts = [_]u32{ 100, 150 };
    const first = keepStarts(x, &tokens, 700, &a_starts).?;
    try t.expect(first.ok and first.ticket == null); // first sight is refused
    const queued = keepStarts(x, &tokens, 700, &a_starts).?;
    try t.expect(queued.ok and queued.ticket != null);
    _ = rows.write.step(x.r);
    var spins: usize = 0;
    while (spins < 512) : (spins += 1) {
        if (x.r.sliced.active == null and x.r.queue.items.len == 0 and (if (x.r.worker) |w| w.pending() > 0 else false)) break;
        _ = rows.write.stepBudget(x.r, 100 * std.time.ns_per_ms);
        std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
    }
    try t.expect(x.r.worker != null and x.r.worker.?.pending() > 0);
    const again = keepStarts(x, &tokens, 700, &b_starts).?;
    try t.expect(again.ok and again.ticket != null);
    try t.expect(std.mem.eql(u8, &again.ticket.?, &queued.ticket.?));
}

test "durable point: a gated writer leaves a test that returns with files still to stage" {
    const x = try Fixture.keyed("point-gate-early", .off, false, 1 << 20, 0, 1, true);
    defer x.close();
    var gate: fixture.Gate = .{};
    x.r.file_io = gate.io();
    x.r.second_sight = .{ .configured = true, .enabled = true };
    const tokens = fixture.prompt(5);
    const starts = [_]u32{ 100, 300 };
    {
        defer x.leave(&gate);
        _ = keepStarts(x, &tokens, 700, &starts); // first sight is refused
        try t.expect(keepStarts(x, &tokens, 700, &starts).?.ticket != null);
        try t.expect(rows.write.stepBudget(x.r, 0));
        try t.expect(x.r.sliced.active != null); // one file is staged, the others are not
        try fixture.Gate.wait(&gate.entered);
    }
    try t.expect(gate.left.load(.acquire));
    try t.expect(x.r.sliced.active == null and x.r.worker.?.pending() == 0);
    try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
}

test "durable point: a published point is ticketed before second sight or cadence gates" {
    const x = try Fixture.open("point-published-ticket", .off, true, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(5);
    const first = keepAt(x, &tokens, 700, 0).?;
    try t.expect(first.ok and first.ticket != null);
    const name = first.ticket.?;
    _ = rows.write.drain(x.r, rows.write.nowNs() + 5 * std.time.ns_per_s);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    x.r.second_sight = .{ .configured = true, .enabled = true };
    const second = keepAt(x, &tokens, 700, 0).?;
    try t.expect(second.ok and second.ticket != null);
    try t.expect(std.mem.eql(u8, &second.ticket.?, &name));
    x.r.cadence.policy = .{ .min_tokens = 1000 };
    const third = keepAt(x, &tokens, 700, 0).?;
    try t.expect(third.ok and third.ticket != null);
    try t.expect(std.mem.eql(u8, &third.ticket.?, &name));
}

test "durable point: cadence-held new keep keeps no ticket" {
    const x = try Fixture.open("point-cadence-held", .off, true, 1 << 20);
    defer x.close();
    x.r.cadence.policy = .{ .min_tokens = 1000 };
    const tokens = fixture.prompt(5);
    const kept = keepAt(x, &tokens, 700, 0).?;
    try t.expect(kept.ok and kept.ticket == null);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
}

test "durable point: an evicted-spill queued save publishes its ticket on drain" {
    const x = try Fixture.open("point-evicted-ticket", .evicted, false, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(5);
    const kept = keepAt(x, &tokens, 700, 0).?;
    try t.expect(kept.ok and kept.ticket != null);
    const name = kept.ticket.?;
    _ = rows.write.drain(x.r, rows.write.nowNs() + 5 * std.time.ns_per_s);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(rows.write.Touch.found, rows.write.touchPoint(x.r, name));
}

test "durable point: answerTouch after caller timeout never reads the freed ask" {
    var poison: Poison = .{ .child = t.allocator };
    const gpa = poison.allocator();
    const a = try gpa.create(ask_mod.Ask);
    a.* = .{ .op = .touch, .owner = gpa };
    a.retainOwned();
    try t.expect(a.withdraw());
    a.releaseOwned(); // caller timed out; the engine still holds one reference
    const got = a.answerTouch(null);
    try t.expectEqual(@as(?bool, false), got);
}

test "durable point: the touch queue is bounded and removal preserves FIFO order" {
    var disk: ask_mod.Disk = .{};
    var asks: [ask_mod.Disk.touch_limit + 1]ask_mod.Ask = @splat(.{ .op = .touch });
    defer disk.close(t.allocator);
    for (asks[0..ask_mod.Disk.touch_limit]) |*a| try t.expect(disk.push(t.allocator, a));
    const overflow = &asks[ask_mod.Disk.touch_limit];
    try t.expect(!disk.push(t.allocator, overflow));
    try t.expectEqual(ask_mod.Disk.touch_limit, disk.touches.items.len);
    try t.expect(disk.removeTouch(&asks[1]));
    try t.expect(!disk.removeTouch(&asks[1]));
    try t.expect(disk.push(t.allocator, overflow));
    try t.expectEqual(ask_mod.Disk.touch_limit, disk.touches.items.len);
    try t.expectEqual(&asks[0], disk.touches.items[0]);
    try t.expectEqual(&asks[2], disk.touches.items[1]);
    try t.expectEqual(overflow, disk.touches.items[ask_mod.Disk.touch_limit - 1]);
}

test "durable point: a canceled pending touch cannot be requeued and releases its engine reference" {
    const x = try Fixture.open("point-canceled-pending", .off, true, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(5);
    const kept = keepAt(x, &tokens, 700, 0).?;
    const a = try t.allocator.create(ask_mod.Ask);
    a.* = .{ .op = .touch, .owner = t.allocator, .ticket = kept.ticket.? };
    defer a.releaseOwned();
    a.retainOwned();
    try t.expectEqual(@as(?bool, null), a.answerTouch(&x.s));
    try t.expect(a.withdraw());
    var disk: ask_mod.Disk = .{};
    defer disk.close(t.allocator);
    try t.expect(!disk.push(t.allocator, a));
    try t.expect(!disk.pushTouch(t.allocator, a));
    try t.expectEqual(@as(usize, 0), disk.touches.items.len);
    try t.expectEqual(@as(?bool, false), a.answerTouch(&x.s));
    try t.expectEqual(@as(u8, 1), a.owners.load(.acquire));
    try t.expect(!a.done.load(.acquire));
}

test "durable point: a canceled touch releases its engine reference without touching a published state" {
    const x = try Fixture.open("point-canceled-published", .off, true, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(5);
    const kept = keepAt(x, &tokens, 700, 0).?;
    _ = rows.write.drain(x.r, rows.write.nowNs() + 5 * std.time.ns_per_s);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    const used = x.r.states.items[0].used;
    const a = try t.allocator.create(ask_mod.Ask);
    a.* = .{ .op = .touch, .owner = t.allocator, .ticket = kept.ticket.? };
    defer a.releaseOwned();
    a.retainOwned();
    try t.expect(a.withdraw());
    try t.expectEqual(@as(?bool, false), a.answerTouch(&x.s));
    try t.expectEqual(used, x.r.states.items[0].used);
    try t.expectEqual(@as(u8, 1), a.owners.load(.acquire));
    try t.expect(!a.done.load(.acquire));
}

test "durable point: Disk.close answers a pending touch without an error" {
    var disk: ask_mod.Disk = .{};
    var a: ask_mod.Ask = .{ .op = .touch };
    try t.expect(disk.push(t.allocator, &a));
    disk.close(t.allocator);
    try t.expect(a.done.load(.acquire));
    try t.expectEqual(@as(?anyerror, null), a.failed);
    try t.expect(!a.found);
}
