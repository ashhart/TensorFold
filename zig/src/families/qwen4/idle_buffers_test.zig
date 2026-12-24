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
            slot_tries: usize = 0,
            fail_transient: bool = false,
            fail_slots: bool = false,
            fn call(ctx: *anyopaque, slots: bool) !void {
                const c: *@This() = @ptrCast(@alignCast(ctx));
                if (slots) c.slot_tries += 1;
                if (if (slots) c.fail_slots else c.fail_transient) return error.PlantedDrain;
                if (slots) c.slots += 1 else c.transient += 1;
            }
            fn expect(c: *const @This(), transient: usize, slots: usize) !void {
                try t.expectEqual(transient, c.transient);
                try t.expectEqual(slots, c.slots);
            }
        };
        const g = R.grace_ns;
        var calls: Calls = .{};
        var owner: R.Owner = .{ .ctx = &calls, .reclaim = Calls.call };
        owner.poll(0, false);
        owner.poll(g / 2, false);
        owner.poll(g - 1, false);
        try calls.expect(0, 0); // back-to-back requests inside the grace keep every Metal buffer
        owner.poll(g, false);
        try calls.expect(1, 1);
        owner.poll(2 * g, false);
        try calls.expect(1, 1);
        owner.poll(2 * g, true);
        owner.poll(2 * g, false);
        owner.poll(3 * g - 1, false);
        try calls.expect(1, 1);
        owner.poll(3 * g, false);
        try calls.expect(2, 2);
        owner.poll(4 * g, true);
        owner.poll(4 * g, false);
        owner.poll(3 * g, false); // a reversed clock restarts the grace from the earlier reading
        owner.poll(4 * g - 1, false);
        try calls.expect(2, 2);
        owner.poll(4 * g, false);
        try calls.expect(3, 3);
        owner.poll(5 * g, true);
        calls.fail_transient = true;
        owner.poll(5 * g, false);
        owner.poll(6 * g, false);
        try calls.expect(3, 3);
        try t.expectEqual(@as(usize, 3), calls.slot_tries);
        calls.fail_transient = false;
        calls.fail_slots = true;
        owner.poll(6 * g, false);
        try calls.expect(4, 3);
        calls.fail_slots = false;
        owner.poll(6 * g, false);
        try calls.expect(4, 4);
        try t.expectEqual(@as(usize, 5), calls.slot_tries);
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
    host.idle_reclaim = .{ .ctx = &race, .reclaim = Race.reclaim, .since = -Host.IdleReclaim.grace_ns };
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

test "Metal idle release: feature rings reclaim at idle and restore on lease for final and tapped drafters" {
    const cases = [_][]const u32{ &.{}, &.{ 0, 1 } };
    for (cases) |taps| {
        var f = try support.Fixture.open();
        defer f.close();
        try f.e.keepFeatures(taps);
        const E = @TypeOf(f.e.*);
        const ring_bytes = f.e.featureRows() * f.e.featureRowBytes();
        const with_rings = f.b.held;
        try reclaim(f.e, false);
        try t.expectEqual(with_rings - f.e.plan.scratch - f.e.slots.len * ring_bytes, f.b.held);
        for (f.e.slots) |slot| try t.expect(slot.rows == null);

        const first = try f.e.lease();
        try t.expect(first.rows != null);
        try t.expectEqual(with_rings - (f.e.slots.len - 1) * ring_bytes, f.b.held);
        var problem: @import("config.zig").Problem = .{};
        try f.e.forward(&.{.{ .state = &first.state, .tokens = &.{ 1, 2, 3 } }}, E.NoDraw{}, &problem);
        try f.e.keep(first, 3);
        try t.expectEqual(@as(usize, 3), first.rows_end);
        try t.expectEqual(@as(usize, 0), try f.e.featureRow(first, 0));
        if (taps.len > 0) {
            const copied = try f.b.allocate(3 * f.e.featureRowBytes());
            defer f.b.release(copied);
            try f.e.copyTaps(first, 0, 3, copied, 0);
        }

        const second = try f.e.lease();
        try t.expect(second.rows != null);
        try f.e.forward(&.{.{ .state = &second.state, .tokens = &.{ 4, 5 } }}, E.NoDraw{}, &problem);
        try f.e.keep(second, 2);
        try f.e.release(second);
        try f.e.release(first);

        try reclaim(f.e, true);
        const low = f.b.held;
        for (f.e.slots) |slot| try t.expect(slot.rows == null);
        const third = try f.e.lease();
        try t.expect(third.rows != null);
        try t.expectEqual(low + f.e.plan.scratch + ring_bytes + third.state.bytes + f.e.plan.last_logits, f.b.held);
        try f.e.forward(&.{.{ .state = &third.state, .tokens = &.{ 1, 2, 3 } }}, E.NoDraw{}, &problem);
        try f.e.keep(third, 3);
        try f.e.release(third);
    }
}

test "Metal idle release: feature ring restoration failure rolls back cleanly and remains retryable" {
    for ([_]bool{ false, true }) |slots| {
        const limit: usize = if (slots) 5 else 3;
        for (1..limit) |offset| {
            var f = try support.Fixture.open();
            defer f.close();
            try f.e.keepFeatures(&.{});
            try reclaim(f.e, slots);
            f.b.fail_alloc = f.b.allocs + offset;
            try t.expectError(error.PlantedAllocation, f.e.lease());
            for (f.e.slots) |slot| {
                try t.expect(!slot.leased);
                try t.expect(slot.rows == null);
                try t.expectEqual(slots, slot.state.isReleased());
            }
            f.b.fail_alloc = 0;
            const slot = try f.e.lease();
            try t.expect(slot.rows != null);
            var problem: @import("config.zig").Problem = .{};
            try f.e.forward(&.{.{ .state = &slot.state, .tokens = &.{ 1, 2 } }}, @TypeOf(f.e.*).NoDraw{}, &problem);
            try f.e.keep(slot, 2);
            try f.e.release(slot);
        }
    }
}

test "Metal idle release: recreated feature rings reproduce exact BF16 logits and ring bytes" {
    const numeric = @import("../../../tests/qwen4/numeric_gpu.zig");
    const cases = [_][]const u32{ &.{}, &.{ 0, 1 } };
    for (cases) |taps| {
        var f = try @import("numeric_engine_test.zig").Fixture.open();
        defer f.deinit();
        try f.e.keepFeatures(taps);
        const E = @TypeOf(f.e.*);
        const Capture = struct {
            words: []u16,
            pub fn encode(c: @This(), _: *numeric.G, logits: numeric.Tensor, _: []const E.Segment) !void {
                try t.expectEqual(c.words.len, numeric.bits(logits).len);
                @memcpy(c.words, numeric.bits(logits));
            }
        };
        var problem: @import("config.zig").Problem = .{};
        const tokens = f.doc.value.tokens;
        const count = tokens.len * f.e.c.vocab;
        const ring_bytes = f.e.featureRows() * f.e.featureRowBytes();
        const before_logits = try t.allocator.alloc(u16, count);
        defer t.allocator.free(before_logits);
        const before_ring = try t.allocator.alloc(u8, ring_bytes);
        defer t.allocator.free(before_ring);
        const cur_logits = try t.allocator.alloc(u16, count);
        defer t.allocator.free(cur_logits);

        const left = try f.e.lease();
        @memset(left.rows.?, 0);
        try f.e.forward(&.{.{ .state = &left.state, .tokens = tokens }}, Capture{ .words = before_logits }, &problem);
        @memcpy(before_ring, left.rows.?);
        try f.e.keep(left, tokens.len);
        try f.e.release(left);

        for ([_]bool{ false, true }) |slots| {
            try reclaim(f.e, slots);
            const next = try f.e.lease();
            if (next.rows) |r| @memset(r, 0);
            try f.e.forward(&.{.{ .state = &next.state, .tokens = tokens }}, Capture{ .words = cur_logits }, &problem);
            try t.expectEqualSlices(u16, before_logits, cur_logits);
            try t.expectEqualSlices(u8, before_ring, next.rows.?);
            try f.e.keep(next, tokens.len);
            try f.e.release(next);
        }
    }
}
