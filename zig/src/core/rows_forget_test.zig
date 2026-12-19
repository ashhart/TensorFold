//! Selective RAM and disk forgetting: shared blocks, queued saves, restarts, failure atomicity and borrowing.
const std = @import("std");
const t = std.testing;
const fixture = @import("rows_async_fixture.zig");
const rows = @import("rows_store.zig");
const pc = @import("prompt_cache.zig");
const Ask = @import("rows_ask.zig").Ask;

fn ask(x: *fixture.Fixture, prefix: []const u32) Ask {
    var a: Ask = .{ .op = .forget_one, .prompt = prefix };
    a.answer(&x.s, .{});
    return a;
}

fn replay(x: *fixture.Fixture, prompt: []const u32, from: u32) !void {
    x.f.prompt = prompt;
    const plan = try x.s.begin(t.allocator, prompt, 1000, &.{}, &.{}, null, &.{});
    defer t.allocator.free(plan.marks);
    try t.expectEqual(from, plan.from);
    try t.expectEqual(@import("rows_fake.zig").fresh(prompt), x.f.pass(&x.s, plan));
    try t.expect(x.f.restored_ok);
}

test "forget one: RAM and disk descendants go, shared blocks and sibling resume survive a restart" {
    for ([_]bool{ true, false }) |sync| {
        const x = try fixture.Fixture.open(if (sync) "forget-sync" else "forget-async", .off, sync, 1 << 20);
        defer x.close();
        const p = fixture.prompt(40);
        var sibling = p;
        sibling[600] += 1;
        try x.keep(&p, 900);
        try x.keep(&sibling, 1000);
        try x.idle(2);
        const before = x.r.held();
        const blocks = x.r.blocks.count();
        const a = ask(x, p[0..601]);
        try t.expect(a.done.load(.acquire));
        try t.expectEqual(@as(?anyerror, null), a.failed);
        try t.expectEqual(@as(u32, 1), a.dropped);
        try t.expectEqual(@as(u32, 1), a.disk_dropped);
        try t.expectEqual(before - x.r.held(), a.freed);
        try t.expect(a.freed > 0 and a.ram_freed > 0);
        try t.expect(x.r.blocks.count() < blocks and x.r.blocks.count() > 0);
        try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
        try t.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
        try t.expect(x.r.best(&p, &.{}, &.{}, 0) == null);
        try replay(x, &sibling, 1000);
        // Drop RAM without spilling, then reopen the same directory and verify the surviving disk state.
        for (x.s.entries.items) |e| e.expired = true;
        x.s.collectExpired();
        x.s.disk = null;
        x.r.deinit();
        x.r = try rows.attach(t.allocator, &x.s, .{ .root = x.root, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .lookahead = 1, .sync_writes = sync });
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
        try replay(x, &sibling, 1000);
        try replay(x, &p, 0);
    }
}

test "forget one: unknown and empty prefixes change nothing; legacy forget only drops disk" {
    const x = try fixture.Fixture.open("forget-legacy", .off, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(42);
    try x.keep(&p, 900);
    try x.idle(1);
    const held = x.r.held();
    const unknown = ask(x, &.{999});
    try t.expectEqual(@as(?anyerror, null), unknown.failed);
    try t.expectEqual(@as(u32, 0), unknown.dropped + unknown.disk_dropped);
    try t.expectEqual(@as(u64, 0), unknown.freed + unknown.ram_freed);
    const empty = ask(x, &.{});
    try t.expectEqual(@as(?anyerror, error.EmptyPrefix), empty.failed);
    try t.expectEqual(held, x.r.held());
    var legacy: Ask = .{ .op = .forget };
    legacy.answer(&x.s, .{});
    try t.expectEqual(held, legacy.freed);
    try t.expectEqual(@as(usize, 1), x.s.entries.items.len);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try replay(x, &p, 900);
}

test "forget one: queued and cadence-deferred writes are cancelled without losing sibling writes" {
    const x = try fixture.Fixture.open("forget-queued", .finish, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(44);
    const q = fixture.prompt(45);
    try x.keep(&p, 900);
    try x.keep(&q, 900);
    try t.expectEqual(@as(usize, 2), x.r.queue.items.len);
    _ = ask(x, p[0..1]);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    _ = rows.write.drain(x.r, rows.write.nowNs() + std.time.ns_per_s);
    try t.expect(x.r.best(&p, &.{}, &.{}, 0) == null);
    try t.expect(x.r.best(&q, &.{}, &.{}, 0) != null);
    x.r.cadence.policy = .{ .min_new_tokens = 10000 };
    try x.keep(&q, 1000);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
    _ = ask(x, q[0..1]);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
    _ = rows.write.drain(x.r, rows.write.nowNs() + std.time.ns_per_s);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
}

test "forget one: preflight OOM leaves state and block ownership intact and a retry frees everything" {
    const x = try fixture.Fixture.open("forget-oom", .off, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(46);
    try x.keep(&p, 900);
    try x.idle(1);
    const held = x.r.held();
    var failures: usize = 0;
    for (0..40) |fail_at| {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at });
        x.r.gpa = failing.allocator();
        const result = x.r.forgetPrefix(p[0..1]);
        x.r.gpa = t.allocator;
        if (result) |out| {
            try t.expectEqual(held, out.bytes);
            try t.expectEqual(@as(u32, 1), out.states);
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expectEqual(held, x.r.held());
            try t.expectEqual(@as(usize, 1), x.r.states.items.len);
            var it = x.r.blocks.valueIterator();
            while (it.next()) |b| try t.expectEqual(@as(u32, 1), b.refs);
            failures += 1;
        }
    } else return error.NoSuccessfulForget;
    try t.expect(failures > 3);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
}

test "forget one: borrowed snapshots remain readable and salted peers with identical words survive" {
    const x = try fixture.Fixture.open("forget-borrowed", .off, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(48);
    x.s.salt = 10;
    try x.keep(&p, 900);
    const kept = x.s.entries.items[0];
    kept.borrowers += 1;
    x.s.salt = 20;
    try x.keep(&p, 1000);
    const before = x.f.live;
    const out = x.s.forgetPrefix(p[0..1], 10);
    try t.expectEqual(@as(u32, 1), out.states);
    try t.expectEqual(before, x.f.live);
    try t.expect(kept.expired);
    try x.f.snapshots().vtable.restore(&x.f, null, kept.saved);
    x.s.release(kept);
    try t.expectEqual(before - 1, x.f.live);
    try t.expectEqual(@as(usize, 1), x.s.entries.items.len);
    try t.expectEqual(@as(?u64, 20), x.s.entries.items[0].salt);
}

test "forget one: a withdrawn owned question is freed when the engine releases its queue" {
    const Disk = @import("rows_ask.zig").Disk;
    var disk: Disk = .{};
    const a = try t.allocator.create(Ask);
    a.* = .{ .op = .forget_one, .owner = t.allocator };
    a.prompt = try t.allocator.dupe(u32, &.{ 1, 2 });
    a.retainOwned();
    try t.expect(disk.push(t.allocator, a));
    try t.expect(disk.holding());
    try t.expect(a.withdraw());
    try t.expect(!disk.holding());
    a.releaseOwned();
    disk.close(t.allocator);
}

test "forget one: an active synchronous save returns orphan bytes and leaves the sibling queue intact" {
    const x = try fixture.Fixture.open("forget-sync-active", .off, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(50);
    const sibling = fixture.prompt(51);
    try x.keep(&sibling, 1000);
    try x.keep(&p, 900);
    while (x.r.blocks.count() == 0) try t.expect(rows.write.step(x.r));
    try t.expect(x.r.job != null);
    const before = x.r.held();
    const out = ask(x, p[0..1]);
    try t.expectEqual(@as(?anyerror, null), out.failed);
    try t.expectEqual(before, out.freed);
    try t.expect(x.r.job == null);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
    try x.idle(1);
    try t.expect(x.r.best(&p, &.{}, &.{}, 0) == null);
    try t.expect(x.r.best(&sibling, &.{}, &.{}, 0) != null);
}

test "forget one: a staged asynchronous save settles shared dependencies without cancelling the sibling" {
    const x = try fixture.Fixture.open("forget-async-active", .off, false, 1 << 20);
    defer x.close();
    const p = fixture.prompt(52);
    var sibling = p;
    sibling[600] += 1;
    try x.keep(&p, 900);
    try x.keep(&sibling, 1000);
    try t.expect(x.r.worker != null);
    const out = ask(x, p[0..601]);
    try t.expectEqual(@as(?anyerror, null), out.failed);
    try t.expectEqual(@as(u32, 1), out.dropped);
    try t.expectEqual(@as(usize, 1), x.s.entries.items.len);
    try x.idle(1);
    try t.expect(x.r.best(&p, &.{}, &.{}, 0) == null);
    try t.expect(x.r.best(&sibling, &.{}, &.{}, 0) != null);
    try t.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
    try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
}

const UnlinkFault = struct {
    ext: []const u8,
    fail_on: usize,
    seen: usize = 0,
    failed: bool = false,
    persistent: bool = false,

    fn io(f: *UnlinkFault) rows.file.IO {
        return .{ .ctx = f, .unlink = unlink };
    }

    fn unlink(ctx: ?*anyopaque, p: [:0]const u8) !void {
        const f: *UnlinkFault = @ptrCast(@alignCast(ctx.?));
        if (std.mem.endsWith(u8, p, f.ext)) {
            f.seen += 1;
            if (f.seen >= f.fail_on and (!f.failed or f.persistent)) {
                f.failed = true;
                return error.RowsUnlink;
            }
        }
        return rows.file.IO.unlinkDefault(null, p);
    }
};

test "forget one: transient block-unlink failure retries to completion and preserves siblings" {
    const x = try fixture.Fixture.open("forget-blk-retry", .off, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(54);
    var sibling = p;
    sibling[600] += 1;
    try x.keep(&p, 900);
    try x.keep(&sibling, 1000);
    try x.idle(2);
    var fault: UnlinkFault = .{ .ext = ".blk", .fail_on = 1 };
    x.r.file_io = fault.io();
    const first = ask(x, p[0..601]);
    try t.expectEqual(@as(?anyerror, error.RowsUnlink), first.failed);
    try t.expectEqual(@as(u32, 0), first.dropped + first.disk_dropped);
    try t.expectEqual(@as(u64, 0), first.freed + first.ram_freed);
    try t.expectEqual(@as(usize, 2), x.s.entries.items.len);
    try t.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
    var zero_refs: usize = 0;
    var it = x.r.blocks.valueIterator();
    while (it.next()) |b| zero_refs += @intFromBool(b.refs == 0);
    try t.expect(zero_refs > 0);
    try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
    const unknown = ask(x, &.{999});
    try t.expectEqual(@as(?anyerror, null), unknown.failed);
    try t.expectEqual(@as(u64, 0), unknown.freed + unknown.ram_freed);
    const before_retry = x.r.held();
    const retry = ask(x, p[0..601]);
    try t.expectEqual(@as(?anyerror, null), retry.failed);
    try t.expectEqual(@as(u32, 1), retry.dropped);
    try t.expectEqual(@as(u32, 0), retry.disk_dropped);
    try t.expectEqual(before_retry - x.r.held(), retry.freed);
    try t.expect(retry.freed > 0 and retry.ram_freed > 0);
    try t.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
    try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
    var it2 = x.r.blocks.valueIterator();
    while (it2.next()) |b| try t.expectEqual(@as(u32, 1), b.refs);
    try replay(x, &sibling, 1000);
    const repeat = ask(x, p[0..601]);
    try t.expectEqual(@as(?anyerror, null), repeat.failed);
    try t.expectEqual(@as(u32, 0), repeat.dropped + repeat.disk_dropped);
    try t.expectEqual(@as(u64, 0), repeat.freed + repeat.ram_freed);
    for (x.s.entries.items) |e| e.expired = true;
    x.s.collectExpired();
    x.s.disk = null;
    x.r.deinit();
    x.r = try rows.attach(t.allocator, &x.s, .{ .root = x.root, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .lookahead = 1, .sync_writes = true });
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try replay(x, &sibling, 1000);
    try replay(x, &p, 0);
}

test "forget one: state-unlink failure partway through multiple states retries cleanly" {
    const x = try fixture.Fixture.open("forget-st-retry", .off, true, 1 << 20);
    defer x.close();
    const a1 = fixture.prompt(56);
    var a2 = a1;
    a2[310] += 1;
    var sibling = a1;
    sibling[260] += 1;
    try x.keep(&a1, 900);
    try x.keep(&a2, 900);
    try x.keep(&sibling, 1000);
    try x.idle(3);
    var fault: UnlinkFault = .{ .ext = ".st", .fail_on = 2 };
    x.r.file_io = fault.io();
    const first = ask(x, a1[0..301]);
    try t.expectEqual(@as(?anyerror, error.RowsUnlink), first.failed);
    try t.expectEqual(@as(usize, 3), x.s.entries.items.len);
    try t.expectEqual(@as(usize, 2), fixture.files(x.r.dir, ".st"));
    var zero_refs: usize = 0;
    var it = x.r.blocks.valueIterator();
    while (it.next()) |b| zero_refs += @intFromBool(b.refs == 0);
    try t.expect(zero_refs > 0);
    // Retrying only the already-unlinked state's sub-prefix clears its orphan blocks without touching the other.
    const gone_prompt: []const u32 = if (x.r.best(&a1, &.{}, &.{}, 0) == null) &a1 else &a2;
    const before_sub = x.r.held();
    const only_gone = ask(x, gone_prompt[0..311]);
    try t.expectEqual(@as(?anyerror, null), only_gone.failed);
    try t.expectEqual(@as(u32, 1), only_gone.dropped);
    try t.expectEqual(@as(u32, 0), only_gone.disk_dropped);
    try t.expectEqual(before_sub - x.r.held(), only_gone.freed);
    try t.expect(only_gone.freed > 0 and only_gone.ram_freed > 0);
    try t.expectEqual(@as(usize, 2), fixture.files(x.r.dir, ".st"));
    const before_retry = x.r.held();
    const retry = ask(x, a1[0..301]);
    try t.expectEqual(@as(?anyerror, null), retry.failed);
    try t.expectEqual(@as(u32, 1), retry.dropped);
    try t.expectEqual(@as(u32, 1), retry.disk_dropped);
    try t.expectEqual(before_retry - x.r.held(), retry.freed);
    try t.expect(retry.freed > 0 and retry.ram_freed > 0);
    try t.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
    try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
    var it2 = x.r.blocks.valueIterator();
    while (it2.next()) |b| try t.expectEqual(@as(u32, 1), b.refs);
    try t.expect(x.r.best(&a1, &.{}, &.{}, 0) == null);
    try t.expect(x.r.best(&a2, &.{}, &.{}, 0) == null);
    try replay(x, &sibling, 1000);
}

fn expectFile(x: *fixture.Fixture, name: anytype, ext: []const u8, present: bool) !void {
    const platform = @import("sys");
    var buf: [1200]u8 = undefined;
    const path = try rows.file.path(&buf, x.r.dir, &rows.chain.hex(name), ext, false);
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd >= 0) {
        defer _ = platform.c.close(fd);
        try t.expect(present);
    } else {
        try t.expect(!present);
        try t.expectEqual(.NOENT, platform.c.errno(fd));
    }
}

fn digest(x: *fixture.Fixture, name: anytype, ext: []const u8) ![32]u8 {
    var buf: [80]u8 = undefined;
    const filename = try std.fmt.bufPrint(&buf, "{s}{s}", .{ rows.chain.hex(name), ext });
    return fixture.digest(x.r.dir, filename);
}

test "forget one: collection during a persistent unlink fault retains pending deletion and sibling files" {
    for ([_]bool{ false, true }) |collect_first| {
        const x = try fixture.Fixture.open("forget-collect-retry", .off, true, 1 << 20);
        defer x.close();
        const p = fixture.prompt(58);
        var sibling = p;
        sibling[600] += 1;
        try x.keep(&p, 900);
        try x.keep(&sibling, 1000);
        try x.idle(2);
        const removed = x.r.states.items[x.r.best(&p, &.{}, &.{}, 0).?].name;
        const ram_bytes = x.s.entries.items[0].bytes;
        const kept = &x.r.states.items[x.r.best(&sibling, &.{}, &.{}, 0).?];
        const kept_name = kept.name;
        const kept_hash = try digest(x, kept_name, ".st");
        var wants: std.ArrayList(rows.write.Want) = .empty;
        defer wants.deinit(t.allocator);
        try x.r.wantsOf(t.allocator, kept, &wants);
        const hashes = try t.allocator.alloc([32]u8, wants.items.len);
        defer t.allocator.free(hashes);
        for (wants.items, hashes) |w, *h| h.* = try digest(x, rows.chain.stem(w.name), ".blk");
        var fault: UnlinkFault = .{ .ext = ".blk", .fail_on = 1, .persistent = true };
        x.r.file_io = fault.io();
        const first = ask(x, p[0..601]);
        try t.expectEqual(@as(?anyerror, error.RowsUnlink), first.failed);
        try t.expectEqual(@as(u32, 0), first.dropped + first.disk_dropped);
        try t.expectEqual(@as(u64, 0), first.freed + first.ram_freed);
        try expectFile(x, removed, ".st", false);
        try t.expectEqual(@as(usize, 1), x.r.forget_pending.entries.items.len);
        var orphans: std.ArrayList(rows.chain.Stem) = .empty;
        defer orphans.deinit(t.allocator);
        var bytes: u64 = 0;
        var it = x.r.blocks.iterator();
        while (it.next()) |kv| if (kv.value_ptr.refs == 0) {
            try orphans.append(t.allocator, kv.key_ptr.*);
            bytes += kv.value_ptr.bytes;
        };
        try t.expect(orphans.items.len > 0);
        const before_collect = x.r.held();
        const seen = fault.seen;
        x.r.collect();
        try t.expectEqual(seen + orphans.items.len, fault.seen);
        try t.expectEqual(before_collect, x.r.held());
        for (orphans.items) |stem| {
            try expectFile(x, stem, ".blk", true);
            try t.expectEqual(@as(u32, 0), x.r.blocks.get(stem).?.refs);
        }
        try t.expectEqual(@as(usize, 2), x.s.entries.items.len);
        fault.persistent = false;
        if (collect_first) x.r.collect();
        const retry = ask(x, p[0..601]);
        try t.expectEqual(@as(?anyerror, null), retry.failed);
        try t.expectEqual(@as(u32, 1), retry.dropped);
        try t.expectEqual(@as(u32, 0), retry.disk_dropped);
        try t.expectEqual(if (collect_first) @as(u64, 0) else bytes, retry.freed);
        try t.expectEqual(ram_bytes, retry.ram_freed);
        try t.expectEqual(before_collect - bytes, x.r.held());
        try t.expectEqual(@as(usize, 0), x.r.forget_pending.entries.items.len);
        for (orphans.items) |stem| try expectFile(x, stem, ".blk", false);
        try t.expectEqual(kept_hash, try digest(x, kept_name, ".st"));
        for (wants.items, hashes) |w, h| {
            const stem = rows.chain.stem(w.name);
            try t.expectEqual(h, try digest(x, stem, ".blk"));
            try t.expectEqual(@as(u32, 1), x.r.blocks.get(stem).?.refs);
        }
        try t.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
        try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
        try replay(x, &sibling, 1000);
        const repeat = ask(x, p[0..601]);
        try t.expectEqual(@as(?anyerror, null), repeat.failed);
        try t.expectEqual(@as(u32, 0), repeat.dropped + repeat.disk_dropped);
        try t.expectEqual(@as(u64, 0), repeat.freed + repeat.ram_freed);
        try replay(x, &p, 0);
    }
}

test "forget one: pending stems missing from the index still require successful unlink" {
    const x = try fixture.Fixture.open("forget-unindexed-retry", .off, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(60);
    const sibling = fixture.prompt(61);
    try x.keep(&p, 900);
    try x.keep(&sibling, 1000);
    try x.idle(2);
    var fault: UnlinkFault = .{ .ext = ".blk", .fail_on = 1, .persistent = true };
    x.r.file_io = fault.io();
    try t.expectEqual(@as(?anyerror, error.RowsUnlink), ask(x, p[0..1]).failed);
    const stems = try t.allocator.dupe(rows.chain.Stem, x.r.forget_pending.entries.items[0].stems);
    defer t.allocator.free(stems);
    for (stems) |stem| {
        try t.expectEqual(@as(u32, 0), x.r.blocks.get(stem).?.refs);
        try t.expect(x.r.blocks.remove(stem));
    }
    const still_faulted = ask(x, p[0..1]);
    for (stems) |stem| try expectFile(x, stem, ".blk", true);
    try t.expectEqual(@as(?anyerror, error.RowsUnlink), still_faulted.failed);
    try t.expectEqual(@as(usize, 1), x.r.forget_pending.entries.items.len);
    fault.persistent = false;
    const retry = ask(x, p[0..1]);
    try t.expectEqual(@as(?anyerror, null), retry.failed);
    try t.expectEqual(@as(u32, 1), retry.dropped);
    try t.expectEqual(@as(u32, 0), retry.disk_dropped);
    try t.expectEqual(@as(u64, 0), retry.freed);
    try t.expect(retry.ram_freed > 0);
    for (stems) |stem| try expectFile(x, stem, ".blk", false);
    try t.expectEqual(@as(usize, 0), x.r.forget_pending.entries.items.len);
    try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
    try replay(x, &sibling, 1000);
    const repeat = ask(x, p[0..1]);
    try t.expectEqual(@as(?anyerror, null), repeat.failed);
    try t.expectEqual(@as(u32, 0), repeat.dropped + repeat.disk_dropped);
    try t.expectEqual(@as(u64, 0), repeat.freed + repeat.ram_freed);
}

test "forget one: ordinary collection retains failed orphan unlinks without pending forget metadata" {
    const x = try fixture.Fixture.open("forget-collect-normal", .off, true, 1 << 20);
    defer x.close();
    const p = fixture.prompt(62);
    const sibling = fixture.prompt(63);
    try x.keep(&p, 900);
    try x.keep(&sibling, 1000);
    try x.idle(2);
    var fault: UnlinkFault = .{ .ext = ".blk", .fail_on = 1, .persistent = true };
    x.r.file_io = fault.io();
    x.r.remove(x.r.best(&p, &.{}, &.{}, 0).?);
    try t.expect(fault.failed);
    try t.expectEqual(@as(usize, 0), x.r.forget_pending.entries.items.len);
    var bytes: u64 = 0;
    var it = x.r.blocks.valueIterator();
    while (it.next()) |b| if (b.refs == 0) {
        bytes += b.bytes;
    };
    try t.expect(bytes > 0);
    const before = x.r.held();
    fault.persistent = false;
    x.r.collect();
    try t.expectEqual(before - bytes, x.r.held());
    try t.expectEqual(x.r.blocks.count(), fixture.files(x.r.dir, ".blk"));
    var it2 = x.r.blocks.valueIterator();
    while (it2.next()) |b| try t.expectEqual(@as(u32, 1), b.refs);
    x.r.collect();
    try t.expectEqual(before - bytes, x.r.held());
    try replay(x, &sibling, 1000);
}
