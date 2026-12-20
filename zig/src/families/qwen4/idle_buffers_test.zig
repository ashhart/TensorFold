const std = @import("std");
const t = std.testing;
const support = @import("lanes_adapter_test.zig");

fn reclaim(e: anytype, slots: bool) !void {
    if (comptime @hasDecl(@TypeOf(e.*), "reclaimIdle")) try e.reclaimIdle(slots);
}

test "Metal idle release: transient arena leaves at idle and unused slots leave after grace" {
    var f = try support.Fixture.open();
    defer f.close();
    const initial = f.b.held;
    try reclaim(f.e, false);
    try t.expectEqual(initial - f.e.plan.scratch, f.b.held);
    try t.expectError(error.Qwen4ScratchMark, f.e.scratch.rewind(0));
    var slot_bytes: usize = 0;
    for (f.e.slots) |slot| slot_bytes += slot.state.bytes + f.e.plan.last_logits;
    try reclaim(f.e, true);
    try t.expectEqual(initial - f.e.plan.scratch - slot_bytes, f.b.held);
    const low = f.b.held;
    try reclaim(f.e, true);
    try t.expectEqual(low, f.b.held);
    const slot = try f.e.lease();
    try t.expectEqual(low + f.e.plan.scratch + slot.state.bytes + f.e.plan.last_logits, f.b.held);
    try t.expectEqual(@as(usize, 0), slot.state.pos);
    try f.e.release(slot);
}

test "Metal idle release: live slots and failed completion retain every allocation" {
    var f = try support.Fixture.open();
    defer f.close();
    const initial = f.b.held;
    const slot = try f.e.lease();
    try t.expectError(error.Qwen4LiveSlots, reclaim(f.e, true));
    try t.expectEqual(initial, f.b.held);
    try f.e.release(slot);
    f.b.fail_drain = true;
    defer f.b.fail_drain = false;
    try t.expectError(error.PlantedDrain, reclaim(f.e, true));
    try t.expectEqual(initial, f.b.held);
    f.b.fail_drain = false;
    try reclaim(f.e, true);
    try t.expect(f.b.held < initial);
}

test "Metal idle release: allocation failure on restore keeps the slot unleased and retryable" {
    for (1..4) |offset| {
        var f = try support.Fixture.open();
        defer f.close();
        try reclaim(f.e, true);
        f.b.fail_alloc = f.b.allocs + offset;
        const e = f.e;
        try t.expectError(error.PlantedAllocation, e.lease());
        for (e.slots) |slot| try t.expect(!slot.leased);
        f.b.fail_alloc = 0;
        const slot = try e.lease();
        try t.expectEqual(@as(usize, 0), slot.state.pos);
        try e.release(slot);
    }
}

test "Metal idle release: retained prompt snapshots restore after all idle slot buffers are reclaimed" {
    var f = try support.Fixture.open();
    defer f.close();
    const Api = @import("core").api;
    const L = @import("core").lanes;
    var hooks: @import("lane_snapshots.zig").Hooks(support.A, Api.prompt_cache) = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const snaps = hooks.snapshots();
    const be = f.adapter.backend();
    var first = try L.Stream.init(t.allocator, .{ .id = "idle-save", .prompt = &.{ 1, 2, 3 }, .max_new = 1 });
    defer first.deinit(t.allocator);
    try be.prefill(&first);
    const saved = try snaps.vtable.save(snaps.ptr, &first, 3);
    defer snaps.vtable.drop(snaps.ptr, saved);
    be.release(&first);
    const charge = snaps.vtable.bytes(snaps.ptr, 3);
    try reclaim(f.e, true);
    try t.expectEqual(charge, snaps.vtable.bytes(snaps.ptr, 3));
    var second = try L.Stream.init(t.allocator, .{ .id = "idle-restore", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 1, .reuse = .{ .saved = saved, .at = 3 } });
    defer second.deinit(t.allocator);
    try be.prefill(&second);
    try t.expectEqual(@as(u32, 3), second.cached);
    try t.expect(!second.reuse_failed);
    be.release(&second);
}

test "Metal idle release: recreated buffers reproduce every nonzero BF16 output bit" {
    const numeric = @import("../../../tests/qwen4/numeric_gpu.zig");
    var f = try @import("numeric_engine_test.zig").Fixture.open();
    defer f.deinit();
    const E = @TypeOf(f.e.*);
    const Capture = struct {
        words: []u16,
        pub fn encode(c: @This(), _: *numeric.G, logits: numeric.Tensor, _: []const E.Segment) !void {
            try t.expectEqual(c.words.len, numeric.bits(logits).len);
            @memcpy(c.words, numeric.bits(logits));
        }
    };
    var problem: @import("config.zig").Problem = .{};
    const count = f.doc.value.tokens.len * f.e.c.vocab;
    const before = try t.allocator.alloc(u16, count);
    defer t.allocator.free(before);
    const after = try t.allocator.alloc(u16, count);
    defer t.allocator.free(after);
    const left = try f.e.lease();
    try f.e.forward(&.{.{ .state = &left.state, .tokens = f.doc.value.tokens }}, Capture{ .words = before }, &problem);
    try f.e.keep(left, f.doc.value.tokens.len);
    try f.e.release(left);
    const initial = f.b.held;
    try reclaim(f.e, true);
    try t.expect(f.b.held < initial);
    const right = try f.e.lease();
    try f.e.forward(&.{.{ .state = &right.state, .tokens = f.doc.value.tokens }}, Capture{ .words = after }, &problem);
    try t.expectEqualSlices(u16, before, after);
    try f.e.keep(right, f.doc.value.tokens.len);
    try f.e.release(right);
}

test "Metal idle release: grace is exactly ten idle seconds and resets on work or clock reversal" {
    const Host = @import("core").api.LaneHost;
    if (comptime @hasDecl(Host, "IdleReclaim")) {
        const R = Host.IdleReclaim;
        const Calls = struct {
            transient: usize = 0,
            slots: usize = 0,
            fail: bool = false,
            fn call(ctx: *anyopaque, slots: bool) !void {
                const c: *@This() = @ptrCast(@alignCast(ctx));
                if (c.fail) return error.PlantedDrain;
                if (slots) c.slots += 1 else c.transient += 1;
            }
        };
        var calls: Calls = .{};
        var owner: R.Owner = .{ .ctx = &calls, .reclaim = Calls.call };
        owner.poll(0, false);
        try t.expectEqual(@as(usize, 1), calls.transient);
        owner.poll(R.grace_ns - 1, false);
        try t.expectEqual(@as(usize, 0), calls.slots);
        owner.poll(R.grace_ns, false);
        owner.poll(2 * R.grace_ns, false);
        try t.expectEqual(@as(usize, 1), calls.slots);
        owner.poll(2 * R.grace_ns, true);
        owner.poll(3 * R.grace_ns, false);
        try t.expectEqual(@as(usize, 2), calls.transient);
        try t.expectEqual(@as(usize, 1), calls.slots);
        owner.poll(2 * R.grace_ns, false);
        owner.poll(3 * R.grace_ns - 1, false);
        try t.expectEqual(@as(usize, 1), calls.slots);
        owner.poll(3 * R.grace_ns, false);
        try t.expectEqual(@as(usize, 2), calls.slots);
        owner.poll(4 * R.grace_ns, true);
        calls.fail = true;
        owner.poll(5 * R.grace_ns, false);
        try t.expectEqual(@as(usize, 2), calls.transient);
        calls.fail = false;
        owner.poll(5 * R.grace_ns, false);
        try t.expectEqual(@as(usize, 3), calls.transient);
    } else try t.expect(false);
}

test "Metal idle release: a concurrent arrival waits for idle completion then restores the real owner" {
    var f = try support.Fixture.open();
    defer f.close();
    const E = @TypeOf(f.e.*);
    if (comptime @hasDecl(E, "reclaimIdle")) {
        const Race = struct {
            e: *E,
            mutex: std.atomic.Mutex = .unlocked,
            began: std.atomic.Value(bool) = .init(false),
            allow: std.atomic.Value(bool) = .init(false),
            attempted: std.atomic.Value(bool) = .init(false),
            entered: std.atomic.Value(bool) = .init(false),
            failure: ?anyerror = null,
            slot: ?*E.Slot = null,
            fn lock(r: *@This()) void {
                while (!r.mutex.tryLock()) std.Thread.yield() catch {};
            }
            fn wait(flag: *std.atomic.Value(bool)) bool {
                for (0..1_000_000) |_| {
                    if (flag.load(.acquire)) return true;
                    std.Thread.yield() catch {};
                }
                return false;
            }
            fn drained(ctx: *anyopaque) void {
                const r: *@This() = @ptrCast(@alignCast(ctx));
                r.began.store(true, .release);
                while (!r.allow.load(.acquire)) std.Thread.yield() catch {};
            }
            fn release(r: *@This()) void {
                r.lock();
                defer r.mutex.unlock();
                r.e.reclaimIdle(true) catch |err| {
                    r.failure = err;
                };
            }
            fn arrive(r: *@This()) void {
                r.attempted.store(true, .release);
                r.lock();
                defer r.mutex.unlock();
                r.slot = r.e.lease() catch |err| {
                    r.failure = err;
                    return;
                };
                r.entered.store(true, .release);
            }
        };
        var race: Race = .{ .e = f.e };
        f.b.drain_hook = .{ .ctx = &race, .call = Race.drained };
        defer f.b.drain_hook = null;
        const releaser = try std.Thread.spawn(.{}, Race.release, .{&race});
        if (!Race.wait(&race.began)) {
            race.allow.store(true, .release);
            releaser.join();
            return error.IdleReleaseDidNotReachDrain;
        }
        const arrival = std.Thread.spawn(.{}, Race.arrive, .{&race}) catch |err| {
            race.allow.store(true, .release);
            releaser.join();
            return err;
        };
        const attempted = Race.wait(&race.attempted);
        const entered_before = race.entered.load(.acquire);
        const held = !race.mutex.tryLock();
        if (!held) race.mutex.unlock();
        race.allow.store(true, .release);
        releaser.join();
        arrival.join();
        try t.expect(attempted and held and !entered_before);
        try t.expect(race.failure == null);
        try t.expect(race.entered.load(.acquire));
        try t.expectEqual(@as(usize, 0), race.slot.?.state.pos);
        try f.e.release(race.slot.?);
    } else try t.expect(false);
}

test "Metal idle release: the real lane worker serializes an arrival behind idle reclamation" {
    const Api = @import("core").api;
    const L = @import("core").lanes;
    const Host = Api.LaneHost;
    if (comptime !@hasDecl(Host, "IdleReclaim")) return t.expect(false);
    var cfg = try L.Config.init(t.allocator, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(t.allocator);
    var target: L.fake.Fake = .{ .gpa = t.allocator };
    defer target.deinit();
    var clock: L.fake.FixedClock = .{};
    var core = L.Engine.init(t.allocator, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = Host.init(t.allocator, t.io, &core, .{ .lanes = 2 });
    const Race = struct {
        host: *Host,
        began: std.atomic.Value(bool) = .init(false),
        allow: std.atomic.Value(bool) = .init(false),
        attempted: std.atomic.Value(bool) = .init(false),
        submitted: std.atomic.Value(bool) = .init(false),
        done: std.atomic.Value(bool) = .init(false),
        tokens: usize = 0,
        failure: ?anyerror = null,
        reason: Api.Reason = .failed,
        fn wait(flag: *std.atomic.Value(bool)) bool {
            for (0..1_000_000) |_| {
                if (flag.load(.acquire)) return true;
                std.Thread.yield() catch {};
            }
            return false;
        }
        fn reclaim(ctx: *anyopaque, _: bool) !void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.began.store(true, .release);
            while (!r.allow.load(.acquire)) std.Thread.yield() catch {};
        }
        fn event(ctx: *anyopaque, _: Api.Id, e: *const Api.Event) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            switch (e.*) {
                .tokens => |tokens| r.tokens += tokens.len,
                .finished => |f| {
                    r.reason = f.reason;
                    r.done.store(true, .release);
                },
                else => {},
            }
        }
        fn arrive(r: *@This()) void {
            const request: Api.Request = .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 64 };
            r.attempted.store(true, .release);
            r.host.engine().submit(1, &request, .{ .ctx = r, .event = event }) catch |err| {
                r.failure = err;
                return;
            };
            r.submitted.store(true, .release);
            if (!wait(&r.done)) r.failure = error.RequestDidNotFinish;
        }
    };
    var race: Race = .{ .host = &host };
    host.idle_reclaim = .{ .ctx = &race, .reclaim = Race.reclaim };
    try host.start();
    defer host.stop();
    defer race.allow.store(true, .release);
    try t.expect(Race.wait(&race.began));
    const arrival = try std.Thread.spawn(.{}, Race.arrive, .{&race});
    const attempted = Race.wait(&race.attempted);
    const early = race.submitted.load(.acquire);
    const held = !host.mutex.tryLock();
    if (!held) host.unlock();
    race.allow.store(true, .release);
    arrival.join();
    try t.expect(attempted and held and !early);
    try t.expect(race.failure == null);
    try t.expect(race.done.load(.acquire));
    try t.expectEqual(Api.Reason.length, race.reason);
    try t.expectEqual(@as(usize, 64), race.tokens);
}
