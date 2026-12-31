//! Blocked disk work, exact six-hour expiry, durable recovery and capacity have independent controls.
const std = @import("std");
const support = @import("active_kv_spill_fixture.zig");
const t = support.t;
const tier_mod = @import("eviction_spill.zig");
const Store = tier_mod.Store;
const Meta = tier_mod.data.Meta;
const Fixture = support.Fixture;
const Clock = support.Clock;
fn initialized(s: *Store) bool {
    return s.initialized.load(.acquire);
}
fn written1(s: *Store) bool {
    return s.written.load(.acquire) >= 1;
}
fn written2(s: *Store) bool {
    return s.written.load(.acquire) >= 2;
}
fn written3(s: *Store) bool {
    return s.written.load(.acquire) >= 3;
}
fn read1(s: *Store) bool {
    return s.read.load(.acquire) >= 1;
}
fn all(_: void, _: Meta) bool {
    return true;
}
fn token(want: u32, m: Meta) bool {
    return m.tokens.len > 0 and m.tokens[0] == want;
}
fn take(s: *Store) !*tier_mod.data.Blob {
    const until = std.Io.Clock.awake.now(t.io).toNanoseconds() + std.time.ns_per_s;
    while (true) {
        if (s.recall({}, all, 0)) |b| return b;
        if (std.Io.Clock.awake.now(t.io).toNanoseconds() > until) return error.NoReadySpill;
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
}

test "active KV spill: blocked availability cannot stall pressure reclamation beside an active borrower" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("blocked", 1 << 20);
    defer x.close();
    x.probe.block.store(true, .release);
    const q = support.fx.prompt(91);
    try x.keep(&q, 300);
    x.s.remove(0);
    try support.wait(&x.probe, struct {
        fn ready(p: *support.Probe) bool {
            return p.entered.load(.acquire);
        }
    }.ready);
    const p = [_][1100]u32{ support.fx.prompt(92), support.fx.prompt(93), support.fx.prompt(94) };
    for (&p) |*prompt| try x.keep(prompt, 300);
    const active = x.s.entries.items[0];
    active.borrowers = 1;
    defer x.s.release(active);
    try t.expect(@import("prompt_cache_shed.zig").shed(&x.s, active.bytes));
    try t.expectEqual(active.bytes, x.s.held);
    try t.expect(!x.probe.allow.load(.acquire));
    try t.expectEqual(@as(usize, 0), x.probe.on_engine.load(.acquire));
    const snapshot = x.r.eviction.?.snapshot();
    try t.expect(snapshot.staged > 0 and snapshot.staged <= x.r.eviction.?.limit);
}

test "active KV spill: serving refuses at once while the worker holds the lock" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("refuse", 1 << 20);
    defer x.close();
    const p = [_][1100]u32{ support.fx.prompt(95), support.fx.prompt(96) };
    try x.keep(&p[0], 300);
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);
    try x.keep(&p[1], 300);
    while (tier.staged.load(.acquire) != 0) std.Thread.yield() catch {}; // so that hasPending() needs the lock
    try t.expect(!(tier_mod.Options{}).wait_lock);
    tier.o.wait_lock = false;
    {
        while (!tier.mutex.tryLock()) std.Thread.yield() catch {};
        defer tier.mutex.unlock();
        const skipped = tier.skipped.load(.acquire);
        x.s.remove(0);
        try t.expectEqual(skipped + 1, tier.skipped.load(.acquire));
        try t.expect(tier.plan({}, all, 0) == null);
        try t.expect(tier.recall({}, all, 0) == null);
        try t.expect(tier.flight == null);
        try t.expect(tier.pending(@splat(0)) and tier.hasPending()); // a busy worker reads as pending
    }
    tier.o.wait_lock = true;
    try t.expect(tier.plan({}, all, 0) != null); // the image was there to be found
}

test "active KV spill: six-hour expiry follows successful disk reuse and expires at the exact idle boundary" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("lru-expiry", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(101);
    try x.keep(&p, 300);
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);
    Clock.tick.store(100000 + tier_mod.lifetime_s - 1, .release);
    const b = try take(tier);
    tier.drop(b);
    try t.expect(tier.held.load(.acquire) > 0);
    Clock.tick.store(100000 + tier_mod.lifetime_s * 2 - 2, .release);
    try std.Io.sleep(t.io, .fromMilliseconds(5), .awake);
    try t.expect(tier.held.load(.acquire) > 0);
    Clock.tick.store(100000 + tier_mod.lifetime_s * 2 - 1, .release);
    try support.wait(tier, struct {
        fn ready(s: *Store) bool {
            return s.held.load(.acquire) == 0 and s.staged.load(.acquire) == 0;
        }
    }.ready);
    try t.expect(tier.recall({}, all, 0) == null);
}

test "active KV spill: bounded disk capacity evicts the least recently reused state" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("cap", 15000);
    defer x.close();
    const tier = x.r.eviction.?;
    const p = [_][1100]u32{ support.fx.prompt(201), support.fx.prompt(202), support.fx.prompt(203) };
    try x.keep(&p[0], 300);
    x.s.remove(0);
    try support.wait(tier, written1);
    Clock.tick.store(100001, .release);
    try x.keep(&p[1], 300);
    x.s.remove(0);
    try support.wait(tier, written2);
    Clock.tick.store(100002, .release);
    _ = tier.recall(p[0][0], token, 0);
    try support.wait(tier, read1);
    const b = try take(tier);
    tier.drop(b);
    Clock.tick.store(100003, .release);
    try x.keep(&p[2], 300);
    x.s.remove(0);
    try support.wait(tier, written3);
    try t.expect(tier.held.load(.acquire) <= 15000);
    while (!tier.mutex.tryLock()) std.Thread.yield() catch {};
    var seen: [3]bool = @splat(false);
    for (tier.records) |record| if (record) |r| {
        for (p, 0..) |prompt, i| if (r.meta.tokens[0] == prompt[0]) {
            seen[i] = true;
        };
    };
    tier.mutex.unlock();
    try t.expectEqual([3]bool{ true, false, true }, seen);
    try t.expectEqual(@as(usize, 2), support.fx.files(tier.dir, ".ev"));
}

test "active KV spill: restart rechecks atomic files and a second owner cannot exceed the shared namespace cap" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("restart", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(301);
    try x.keep(&p, 300);
    x.s.remove(0);
    const previous = x.r.eviction.?;
    try support.wait(previous, written1);
    const other = try Store.open(x.r.dir, 1 << 20, 0, 1 << 30, 1 << 22, .{ .clock = Clock.now });
    defer other.close();
    try support.wait(other, initialized);
    try t.expect(other.disabled.load(.acquire));
    try t.expect(other.failed.load(.acquire) > 0);
    const directory = try t.allocator.dupe(u8, previous.dir);
    defer t.allocator.free(directory);
    previous.close();
    var abandoned = try @import("rows_file.zig").Writer.openUnique(directory, "abandoned", ".ev", 999);
    try abandoned.append("incomplete image");
    _ = @import("sys").c.close(abandoned.fd);
    x.r.eviction = try Store.open(x.r.dir, 1 << 20, 0, 1 << 30, 1 << 22, .{ .clock = Clock.now });
    const tier = x.r.eviction.?;
    try support.wait(tier, initialized);
    try t.expect(tier.held.load(.acquire) > 0);
    try t.expectEqual(@as(usize, 0), support.fx.files(tier.dir, ".part"));
    const b = try take(tier);
    defer tier.drop(b);
    try t.expectEqual(@as(u32, 300), b.meta.at);
    try t.expectEqualSlices(u32, p[0..301], b.meta.tokens);
    const expected = try t.allocator.alloc(u8, b.length);
    defer t.allocator.free(expected);
    x.f.prompt = &p;
    x.f.build(300, expected);
    try t.expectEqualSlices(u8, expected, b.payload[0..b.length]);
}

test "active KV spill: staging refusal is bounded and clear invalidates a ready read before deferred deletion" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("clear", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(401);
    try x.keep(&p, 300);
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);
    try t.expect(!tier.reserve(tier.limit + 1));
    _ = tier.recall({}, all, 0);
    try support.wait(tier, read1);
    _ = tier.forget();
    try t.expect(tier.recall({}, all, 0) == null);
    try support.wait(tier, struct {
        fn ready(s: *Store) bool {
            return s.held.load(.acquire) == 0 and s.staged.load(.acquire) == 0;
        }
    }.ready);
}

test "active KV spill: clear fences an old blocked write and preserves a later generation" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("generation", 1 << 20);
    defer x.close();
    x.probe.block.store(true, .release);
    const old = support.fx.prompt(501);
    const fresh = support.fx.prompt(502);
    try x.keep(&old, 300);
    x.s.remove(0);
    try support.wait(&x.probe, struct {
        fn ready(p: *support.Probe) bool {
            return p.entered.load(.acquire);
        }
    }.ready);
    const tier = x.r.eviction.?;
    _ = tier.forget();
    try x.keep(&fresh, 300);
    x.s.remove(0);
    x.probe.allow.store(true, .release);
    try support.wait(tier, written1);
    const b = try take(tier);
    defer tier.drop(b);
    try t.expectEqual(fresh[0], b.meta.tokens[0]);
    try t.expectEqual(@as(usize, 1), support.fx.files(tier.dir, ".ev"));
}

test "active KV spill: a ready disk restore reclaims idle RAM without touching live borrowers" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("ram-room", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(601);
    const other = support.fx.prompt(602);
    try x.keep(&p, 300);
    x.s.budget = x.s.held;
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);
    try x.keep(&other, 300);
    const first = @import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{});
    if (first) |e| x.s.release(e);
    try support.wait(tier, read1);
    const e = @import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{}) orelse return error.NoSpillRoom;
    defer x.s.release(e);
    try t.expectEqual(p[0], e.tokens[0]);
    try t.expectEqual(@as(usize, 1), x.s.entries.items.len);
    try t.expect(x.s.held <= x.s.budget);
}

test "active KV spill: failed cleanup cannot grow orphan files beyond the disk cap" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("orphan-cap", 10000);
    defer x.close();
    const tier = x.r.eviction.?;
    x.probe.block.store(true, .release);
    x.probe.fail_unlink.store(true, .release);
    const old = support.fx.prompt(701);
    try x.keep(&old, 300);
    x.s.remove(0);
    try support.wait(&x.probe, struct {
        fn ready(p: *support.Probe) bool {
            return p.entered.load(.acquire);
        }
    }.ready);
    _ = tier.forget();
    x.probe.allow.store(true, .release);
    try support.wait(tier, struct {
        fn ready(s: *Store) bool {
            return s.failed.load(.acquire) >= 1 and s.staged.load(.acquire) == 0;
        }
    }.ready);
    try t.expectEqual(@as(usize, 1), support.fx.files(tier.dir, ".ev"));
    for (0..3) |i| {
        const fresh = support.fx.prompt(@intCast(702 + i));
        try x.keep(&fresh, 300);
        x.s.remove(0);
        const Wanted = struct { s: *Store, failures: u64 };
        try support.wait(Wanted{ .s = tier, .failures = i + 2 }, struct {
            fn ready(w: Wanted) bool {
                return w.s.failed.load(.acquire) >= w.failures and w.s.staged.load(.acquire) == 0;
            }
        }.ready);
        try t.expectEqual(@as(usize, 1), support.fx.files(tier.dir, ".ev"));
        try t.expectEqual(@as(u64, 0), tier.written.load(.acquire));
    }
    x.probe.fail_unlink.store(false, .release);
    const good = support.fx.prompt(710);
    try x.keep(&good, 300);
    x.s.remove(0);
    try support.wait(tier, written1);
    try t.expect(tier.held.load(.acquire) <= tier.cap);
    try t.expectEqual(@as(usize, 1), support.fx.files(tier.dir, ".ev"));
}

test "active KV spill: a corrupted payload is refused before allocating a family restore target" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const platform = @import("sys");
    const x = try Fixture.open("corrupt", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(801);
    try x.keep(&p, 300);
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);
    const held = tier.held.load(.acquire);
    try t.expect(held > 0);
    x.probe.fail_unlink.store(true, .release);
    while (!tier.mutex.tryLock()) std.Thread.yield() catch {};
    const name = tier.records[0].?.meta.name;
    tier.mutex.unlock();
    var buf: [1200]u8 = undefined;
    const path = try tier_mod.data.path(&buf, tier.dir, name);
    const fd = platform.c.open(path, .{ .ACCMODE = .RDWR, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
    try t.expect(fd >= 0);
    var byte: [1]u8 = .{0};
    try t.expectEqual(@as(isize, 1), platform.c.pread(fd, &byte, 1, 0));
    byte[0] ^= 1;
    try t.expectEqual(@as(isize, 1), platform.c.pwrite(fd, &byte, 1, 0));
    _ = platform.c.close(fd);
    try t.expect(@import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{}) == null);
    try support.wait(tier, struct {
        fn ready(s: *Store) bool {
            return s.failed.load(.acquire) > 0 and !s.hasPending();
        }
    }.ready);
    try t.expectEqual(@as(u64, 0), tier.staged.load(.acquire));
    try t.expectEqual(held, tier.held.load(.acquire));
    try t.expectEqual(@as(usize, 1), support.fx.files(tier.dir, ".ev"));
    try t.expect(tier.plan({}, all, 0) == null);

    x.probe.fail_unlink.store(false, .release);
    _ = tier.forget();
    try support.wait(tier, struct {
        fn ready(s: *Store) bool {
            return s.failed.load(.acquire) > 0 and s.held.load(.acquire) == 0 and s.staged.load(.acquire) == 0;
        }
    }.ready);
    while (!tier.mutex.tryLock()) std.Thread.yield() catch {};
    const cleared = tier.records[0] == null;
    tier.mutex.unlock();
    try t.expect(cleared);
    try t.expectEqual(@as(usize, 0), support.fx.files(tier.dir, ".ev"));
    try t.expectEqual(@as(usize, 0), x.f.blanks);
    try t.expectEqual(@as(usize, 0), x.s.entries.items.len);
}

test "active KV spill: daily allowance survives restart and refuses a second image until the next day" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("daily", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(901);
    try x.keep(&p, 300);
    x.s.remove(0);
    try support.wait(x.r.eviction.?, written1);
    x.r.eviction.?.close();
    x.r.eviction = try Store.open(x.r.dir, 1 << 20, 0, 10000, 1 << 22, .{ .clock = Clock.now, .wait_lock = true });
    const worker = x.r.eviction.?;
    try support.wait(worker, initialized);
    const q = support.fx.prompt(902);
    try x.keep(&q, 300);
    x.s.remove(0);
    try support.wait(worker, struct {
        fn refused(s: *Store) bool {
            return s.failed.load(.acquire) > 0 and s.staged.load(.acquire) == 0;
        }
    }.refused);
    try t.expectEqual(@as(u64, 0), worker.written.load(.acquire));
    Clock.tick.store(100000 + 86400, .release);
    try x.keep(&q, 300);
    x.s.remove(0);
    try support.wait(worker, written1);
}

test "active KV spill: a restored RAM prefix can spill again after its old disk copy expires" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("restored-eviction", 1 << 20);
    defer x.close();
    const p = support.fx.prompt(1001);
    try x.keep(&p, 300);
    x.s.remove(0);
    const worker = x.r.eviction.?;
    try support.wait(worker, written1);
    _ = @import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{});
    try support.wait(worker, read1);
    const e = @import("prompt_cache_lifetime.zig").borrow(&x.s, &p, p.len, &.{}, &.{}) orelse return error.NoRestoredPrefix;
    x.s.release(e);
    Clock.tick.store(100000 + tier_mod.lifetime_s, .release);
    try support.wait(worker, struct {
        fn expired(s: *Store) bool {
            return s.held.load(.acquire) == 0;
        }
    }.expired);
    x.s.remove(0);
    try support.wait(worker, written2);
    const b = try take(worker);
    defer worker.drop(b);
    try t.expectEqual(Clock.now().?, b.meta.evicted_s);
    try t.expectEqualSlices(u32, p[0..301], b.meta.tokens);
}

test "active KV spill: opt-in and sync switches use the registered strict parser" {
    const environment = @import("sys").environment;
    for ([_][:0]const u8{ "TF_ACTIVE_KV_SSD_SPILL", "TENSORFOLD_ROWS_SYNC" }) |name| {
        try t.expectEqual(false, try environment.value(bool, name, null, false));
        try t.expectEqual(false, try environment.value(bool, name, "0", true));
        try t.expectEqual(true, try environment.value(bool, name, "1", false));
        try t.expectError(error.InvalidEnvironment, environment.value(bool, name, "invalid", false));
    }
}

test "active KV spill: a rows store opened directly reads TENSORFOLD_ROWS_SYNC through the strict parser" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const env = @import("sys").env;
    const name = "TENSORFOLD_ROWS_SYNC";
    defer _ = env.unsetenv(name);
    const root = try std.fmt.allocPrint(t.allocator, "/tmp/tf-rows-sync-{d}", .{@import("sys").c.getpid()});
    defer t.allocator.free(root);
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var f: support.Fake = .{ .gpa = t.allocator };
    const o: support.rows.Options = .{ .root = root, .identity = 872, .cap = 1 << 20, .floor = 0, .daily = 1 << 20, .lookahead = 1 };
    for ([_][:0]const u8{ "yes", " 1", "" }) |raw| {
        _ = env.setenv(name, raw, 1);
        try t.expectError(error.InvalidEnvironment, support.rows.Rows.open(t.allocator, f.snapshots(), o));
    }
    for ([_][:0]const u8{ "0", "1" }, [_]bool{ false, true }) |raw, sync| {
        _ = env.setenv(name, raw, 1);
        const r = try support.rows.Rows.open(t.allocator, f.snapshots(), o);
        defer r.deinit();
        try t.expectEqual(sync, r.sync_writes);
    }
}

test "active KV spill: keep-others refuses an unrelated restore without evicting its RAM prefix" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("keep-others", 1 << 20);
    defer x.close();
    const prompt = support.fx.prompt(801);
    const other = support.fx.prompt(802);
    try x.keep(&prompt, 300);
    x.s.budget = x.s.held;
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);
    x.s.keep_others = true;
    try x.keep(&other, 300);
    const before = x.s.counts.evicted;
    const first = @import("prompt_cache_lifetime.zig").borrow(&x.s, &prompt, prompt.len, &.{}, &.{});
    if (first) |entry| x.s.release(entry);
    try support.wait(tier, read1);
    const restored = @import("prompt_cache_lifetime.zig").borrow(&x.s, &prompt, prompt.len, &.{}, &.{});
    if (restored) |entry| x.s.release(entry);
    try t.expect(restored == null);
    try t.expectEqual(before, x.s.counts.evicted);
    try t.expectEqual(@as(usize, 1), x.s.entries.items.len);
    try t.expectEqual(other[0], x.s.entries.items[0].tokens[0]);
}

test "active KV spill: read completes immediately while background spill write is blocked" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("read-bypasses-write", 1 << 20);
    defer x.close();
    const p1 = support.fx.prompt(1101);
    const p2 = support.fx.prompt(1102);
    const p3 = support.fx.prompt(1103);
    try x.keep(&p1, 300);
    const K = @import("rows_fake.zig").Kept;
    const saved: *K = @ptrCast(@alignCast(x.s.entries.items[0].saved));
    const expected = try t.allocator.dupe(u8, saved.img);
    defer t.allocator.free(expected);
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);

    // Block the write lane inside free() and queue two more spills behind it.
    x.probe.entered.store(false, .release);
    x.probe.block.store(true, .release);
    try x.keep(&p2, 300);
    x.s.remove(0);
    try support.wait(&x.probe, struct {
        fn ready(p: *support.Probe) bool {
            return p.entered.load(.acquire);
        }
    }.ready);
    try x.keep(&p3, 300);
    x.s.remove(0);

    // While the write thread is blocked, reading back p1 must complete on the dedicated read lane.
    try t.expect(tier.plan({}, all, 0) != null);
    try support.wait(tier, read1);
    const b = try take(tier);
    defer tier.drop(b);
    try t.expectEqualSlices(u8, expected, b.payload[0..b.length]);
    try t.expectEqual(@as(u64, 1), tier.written.load(.acquire));

    // Unblock writes and verify remaining queued spills drain cleanly.
    x.probe.allow.store(true, .release);
    try support.wait(tier, written3);
    try t.expectEqual(@as(usize, 0), x.probe.on_engine.load(.acquire));
}

const LoadGate = struct {
    entered: std.Io.Event = .unset,
    proceed: std.Io.Event = .unset,
    fn load(ctx: ?*anyopaque, dir: []const u8, name: tier_mod.data.Name, cap: u64) !*tier_mod.data.Blob {
        const g: *@This() = @ptrCast(@alignCast(ctx.?));
        g.entered.set(t.io);
        g.proceed.waitUncancelable(t.io);
        return tier_mod.data.load(dir, name, cap);
    }
    fn freeOk(_: ?*anyopaque, _: [:0]const u8) ?u64 {
        return std.math.maxInt(u64);
    }
};

test "active KV spill: active read pins its record against concurrent prune until load completes" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("pin-read", 1 << 20);
    defer x.close();
    const p1 = support.fx.prompt(1201);
    try x.keep(&p1, 300);
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);

    var gate: LoadGate = .{};
    defer gate.proceed.set(t.io);
    const old = tier.o;
    defer tier.o = old;
    tier.o.ctx = &gate;
    tier.o.load = LoadGate.load;
    tier.o.free = LoadGate.freeOk;
    try t.expect(tier.plan({}, all, 0) != null);
    try gate.entered.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } });

    // Bump generation so the writer's prune() runs while load() is still holding the record.
    _ = tier.forget();
    try std.Io.sleep(t.io, .fromMilliseconds(15), .awake);
    try t.expectEqual(@as(usize, 1), support.fx.files(tier.dir, ".ev"));

    // Release load(): reader drops the stale generation cleanly, then writer prunes the .ev file.
    gate.proceed.set(t.io);
    try support.wait(tier, struct {
        fn done(s: *Store) bool {
            return s.held.load(.acquire) == 0 and !s.hasPending();
        }
    }.done);
    try t.expectEqual(@as(usize, 0), support.fx.files(tier.dir, ".ev"));
}

test "active KV spill: close keeps .owner flock held until an in-flight read finishes" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const c = @import("sys").c;
    const flock_fn = struct {
        extern "c" fn flock(fd: c_int, operation: c_int) c_int;
    }.flock;
    const x = try Fixture.open("owner-lock-read", 1 << 20);
    defer x.close();
    const p1 = support.fx.prompt(1301);
    try x.keep(&p1, 300);
    x.s.remove(0);
    const tier = x.r.eviction.?;
    try support.wait(tier, written1);
    var lock_buf: [1200]u8 = undefined;
    const lock_path = try std.fmt.bufPrintSentinel(&lock_buf, "{s}/.owner", .{tier.dir}, 0);
    var gate: LoadGate = .{};
    tier.o.ctx = &gate;
    tier.o.load = LoadGate.load;
    tier.o.free = LoadGate.freeOk;
    try t.expect(tier.plan({}, all, 0) != null);
    try gate.entered.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } });
    x.r.eviction = null;
    const closer = try std.Thread.spawn(.{}, Store.close, .{tier});
    var joined = false;
    errdefer {
        gate.proceed.set(t.io);
        if (!joined) closer.join();
    }
    try std.Io.sleep(t.io, .fromMilliseconds(20), .awake);
    const probe_fd = c.open(lock_path, .{ .ACCMODE = .RDWR, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0o600));
    try t.expect(probe_fd >= 0);
    defer _ = c.close(probe_fd);
    try t.expect(flock_fn(probe_fd, 2 | 4) != 0);
    gate.proceed.set(t.io);
    closer.join();
    joined = true;
    try t.expectEqual(@as(c_int, 0), flock_fn(probe_fd, 2 | 4));
}
