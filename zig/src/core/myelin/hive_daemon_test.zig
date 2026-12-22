const std = @import("std");
const t = std.testing;
const config = @import("hive_config.zig");
const HiveConfig = config.HiveConfig;
const daemon = @import("hive_daemon.zig");
const HiveDaemon = daemon.HiveDaemon;
test {
    _ = @import("hive_config_test.zig");
}
fn expectNumber(v: std.json.Value, want: f64) !void {
    const got: f64 = switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => return error.NotNumber,
    };
    try t.expectApproxEqAbs(want, got, 0.001);
}
const FakeClock = struct {
    now_ms: i64 = 0,
    wall_ms: i64 = 1_700_000_000_000,
    fn monotonic(ctx: ?*anyopaque) i64 {
        const self: *FakeClock = @ptrCast(@alignCast(ctx.?));
        return self.now_ms;
    }
    fn wall(ctx: ?*anyopaque) i64 {
        const self: *FakeClock = @ptrCast(@alignCast(ctx.?));
        return self.wall_ms;
    }
    fn clock(self: *FakeClock) daemon.Clock {
        return .{ .ctx = @ptrCast(self), .monotonic_fn = monotonic, .wall_fn = wall };
    }
};
const FakeTransport = struct {
    result: daemon.SyncResult = .synced,
    calls: usize = 0,
    fn sync(ctx: *anyopaque) daemon.SyncResult {
        const self: *FakeTransport = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        return self.result;
    }
    fn transport(self: *FakeTransport) daemon.Transport {
        return .{ .ctx = @ptrCast(self), .sync_fn = sync };
    }
};
const Cand = struct { id_buf: [32]u8 = undefined, id_len: u8 = 0, gain: f64 = 0 };
const Item = struct { geom_buf: [32]u8 = undefined, geom_len: u8 = 0, id_buf: [32]u8 = undefined, id_len: u8 = 0 };
const FakeEngine = struct {
    fake_clock: *FakeClock,
    model_key: [64]u8 = @splat('m'),
    idle_script: [16]bool = @splat(true),
    idle_len: usize = 1,
    idle_pos: usize = 0,
    verify_result: daemon.VerifyResult = .verified,
    activate_result: daemon.ActivateResult = .activated,
    publish_result: daemon.PublishResult = .published,
    verify_advance_ms: i64 = 0,
    activate_advance_ms: i64 = 0,
    publish_advance_ms: i64 = 0,
    verify_calls: usize = 0,
    activate_calls: usize = 0,
    publish_calls: usize = 0,
    candidate_len: usize = 0,
    item_len: usize = 0,
    spin_iters: usize = 0,
    active: std.atomic.Value(u32) = .init(0),
    overlap: std.atomic.Value(bool) = .init(false),
    candidates: [520]Cand = undefined,
    items: [520]Item = undefined,
    fn setScript(self: *FakeEngine, script: []const bool) void {
        @memcpy(self.idle_script[0..script.len], script);
        self.idle_len = script.len;
        self.idle_pos = 0;
    }
    fn addCandidate(self: *FakeEngine, id: []const u8, gain: f64) void {
        const c = &self.candidates[self.candidate_len];
        @memcpy(c.id_buf[0..id.len], id);
        c.id_len = @intCast(id.len);
        c.gain = gain;
        self.candidate_len += 1;
    }
    fn addItem(self: *FakeEngine, geom: []const u8, id: []const u8) void {
        const it = &self.items[self.item_len];
        @memcpy(it.geom_buf[0..geom.len], geom);
        it.geom_len = @intCast(geom.len);
        @memcpy(it.id_buf[0..id.len], id);
        it.id_len = @intCast(id.len);
        self.item_len += 1;
    }
    fn idle(ctx: *anyopaque) bool {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        if (self.spin_iters > 0) {
            const prev = self.active.fetchAdd(1, .acq_rel);
            if (prev > 0) self.overlap.store(true, .release);
            var n = self.spin_iters;
            while (n > 0) : (n -= 1) std.atomic.spinLoopHint();
            _ = self.active.fetchSub(1, .acq_rel);
        }
        const pos = @min(self.idle_pos, self.idle_len - 1);
        const result = self.idle_script[pos];
        if (self.idle_pos < self.idle_len) self.idle_pos += 1;
        return result;
    }
    fn modelKey(ctx: *anyopaque, out: *[64]u8) bool {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        out.* = self.model_key;
        return true;
    }
    fn candidateCount(ctx: *anyopaque) usize {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        return self.candidate_len;
    }
    fn candidateAt(ctx: *anyopaque, index: usize) ?daemon.VerifyCandidate {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        if (index >= self.candidate_len) return null;
        const c = &self.candidates[index];
        return .{ .genome_id = c.id_buf[0..c.id_len], .gain_pct = c.gain };
    }
    fn verify(ctx: *anyopaque, candidate: daemon.VerifyCandidate) daemon.VerifyResult {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        _ = candidate;
        self.verify_calls += 1;
        self.fake_clock.now_ms += self.verify_advance_ms;
        return self.verify_result;
    }
    fn activate(ctx: *anyopaque, candidate: daemon.VerifyCandidate) daemon.ActivateResult {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        _ = candidate;
        self.activate_calls += 1;
        self.fake_clock.now_ms += self.activate_advance_ms;
        return self.activate_result;
    }
    fn publishCount(ctx: *anyopaque) usize {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        return self.item_len;
    }
    fn publishAt(ctx: *anyopaque, index: usize) ?daemon.PublishItem {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        if (index >= self.item_len) return null;
        const it = &self.items[index];
        return .{ .geometry_digest = it.geom_buf[0..it.geom_len], .genome_id = it.id_buf[0..it.id_len] };
    }
    fn publish(ctx: *anyopaque, item: daemon.PublishItem) daemon.PublishResult {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx));
        _ = item;
        self.publish_calls += 1;
        self.fake_clock.now_ms += self.publish_advance_ms;
        return self.publish_result;
    }
    fn engine(self: *FakeEngine) daemon.Engine {
        return .{
            .ctx = @ptrCast(self),
            .idle_fn = idle,
            .model_key_fn = modelKey,
            .candidate_count_fn = candidateCount,
            .candidate_at_fn = candidateAt,
            .verify_fn = verify,
            .activate_fn = activate,
            .publish_count_fn = publishCount,
            .publish_at_fn = publishAt,
            .publish_fn = publish,
        };
    }
};
fn makeDaemon(io: std.Io, clock: *FakeClock, engine: *FakeEngine, transport: *FakeTransport) HiveDaemon {
    return HiveDaemon.init(io, engine.engine(), transport.transport(), clock.clock());
}
test "idle guard double-checks before work and aborts before activation" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc };
    eng.addCandidate("g1", 10);
    eng.setScript(&.{ true, true, false });
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    const cfg = HiveConfig{ .enabled = true, .auto_pull = true, .auto_activate_verified = true };
    d.setConfig(cfg);
    const out = d.tick();
    try t.expect(out.skipped_busy);
    try t.expectEqual(@as(usize, 1), eng.verify_calls);
    try t.expectEqual(@as(usize, 0), eng.activate_calls);
    try t.expectEqual(@as(u64, 0), d.auto_activated);
    try t.expectEqual(@as(usize, 0), d.retryCount());
}
test "busy skip clears retry backoff and retries immediately when idle" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .verify_result = .transient_error };
    eng.addCandidate("g1", 10);
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .idle_cadence_s = 2.0 });
    _ = d.tick();
    try t.expectEqual(@as(usize, 1), eng.verify_calls);
    try t.expectEqual(@as(usize, 1), d.retryCount());
    fc.now_ms = 10_000;
    eng.setScript(&.{false});
    const busy = d.tick();
    try t.expect(busy.skipped_busy);
    try t.expectEqual(@as(usize, 1), eng.verify_calls);
    try t.expectEqual(@as(usize, 0), d.retryCount());
    eng.setScript(&.{true});
    eng.verify_result = .verified;
    _ = d.tick();
    try t.expectEqual(@as(usize, 2), eng.verify_calls);
    try t.expectEqual(@as(u64, 1), d.auto_activated);
}
test "thermal budget charges verify and errors, throttles and recovers after window" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .verify_advance_ms = 150 };
    eng.addCandidate("g1", 10);
    eng.addCandidate("g2", 9);
    eng.addCandidate("g3", 8);
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .thermal_budget_ms_per_min = 200 });
    const out = d.tick();
    try t.expect(out.budget_throttled);
    try t.expectEqual(@as(usize, 2), eng.verify_calls);
    try t.expectEqual(@as(u64, 2), d.auto_activated);
    try t.expect(d.budgetUsedMs(fc.now_ms) >= 300.0);
    fc.now_ms += 60_001;
    try t.expectEqual(@as(f64, 0.0), d.budgetUsedMs(fc.now_ms));
    eng.candidate_len = 1;
    eng.verify_advance_ms = 0;
    const recovered = d.tick();
    try t.expect(!recovered.budget_throttled);
    var err_eng = FakeEngine{ .fake_clock = &fc, .verify_advance_ms = 500, .verify_result = .transient_error };
    err_eng.addCandidate("g1", 10);
    var err_d = makeDaemon(t.io, &fc, &err_eng, &tr);
    err_d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .thermal_budget_ms_per_min = 200 });
    _ = err_d.tick();
    try t.expect(err_d.budgetUsedMs(fc.now_ms) >= 500.0);
    try t.expectEqual(@as(f64, 500.0), err_d.verify_ms);
    try t.expect(err_d.budget_throttled);
    fc.now_ms += 60_001;
    err_eng.verify_advance_ms = 0;
    err_eng.verify_result = .verified;
    const ok = err_d.tick();
    try t.expect(ok.ok and !ok.budget_throttled);
    const status = try err_d.renderStatusJson(t.allocator);
    defer t.allocator.free(status);
    var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, status, .{});
    defer parsed.deinit();
    try t.expectEqualStrings("", parsed.value.object.get("last_error").?.string);
}
test "retry backoff doubles, caps at sixty seconds, clears on success" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .verify_result = .transient_error };
    eng.addCandidate("g1", 10);
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .idle_cadence_s = 2.0 });
    _ = d.tick();
    try t.expectEqual(@as(usize, 1), eng.verify_calls);
    fc.now_ms = 3_999;
    _ = d.tick();
    try t.expectEqual(@as(usize, 1), eng.verify_calls);
    fc.now_ms = 4_000;
    _ = d.tick();
    try t.expectEqual(@as(usize, 2), eng.verify_calls);
    fc.now_ms = 11_999;
    _ = d.tick();
    try t.expectEqual(@as(usize, 2), eng.verify_calls);
    fc.now_ms = 12_000;
    _ = d.tick();
    try t.expectEqual(@as(usize, 3), eng.verify_calls);
    fc.now_ms = 27_999;
    _ = d.tick();
    try t.expectEqual(@as(usize, 3), eng.verify_calls);
    fc.now_ms = 28_000;
    eng.verify_result = .verified;
    _ = d.tick();
    try t.expectEqual(@as(usize, 4), eng.verify_calls);
    try t.expectEqual(@as(usize, 0), d.retryCount());
    var cap_eng = FakeEngine{ .fake_clock = &fc, .verify_result = .transient_error };
    cap_eng.addCandidate("g1", 10);
    var cap_d = makeDaemon(t.io, &fc, &cap_eng, &tr);
    cap_d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .idle_cadence_s = 30.0 });
    _ = cap_d.tick();
    fc.now_ms += 59_999;
    _ = cap_d.tick();
    try t.expectEqual(@as(usize, 1), cap_eng.verify_calls);
    fc.now_ms += 1;
    _ = cap_d.tick();
    try t.expectEqual(@as(usize, 2), cap_eng.verify_calls);
}
test "definitive refusals are permanent and bounded tables cap at 512" {
    for ([_]daemon.VerifyResult{ .refused_signature, .refused_exactness }) |refusal| {
        var fc = FakeClock{};
        var eng = FakeEngine{ .fake_clock = &fc, .verify_result = refusal };
        eng.addCandidate("g1", 10);
        var tr = FakeTransport{};
        var d = makeDaemon(t.io, &fc, &eng, &tr);
        d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .idle_cadence_s = 2.0 });
        _ = d.tick();
        try t.expectEqual(@as(usize, 1), eng.verify_calls);
        fc.now_ms += 600_000;
        _ = d.tick();
        try t.expectEqual(@as(usize, 1), eng.verify_calls);
        try t.expectEqual(@as(usize, 1), d.retryCount());
        eng.setScript(&.{false});
        _ = d.tick();
        eng.setScript(&.{true});
        _ = d.tick();
        try t.expectEqual(@as(usize, 1), eng.verify_calls);
        try t.expectEqual(@as(usize, 1), d.retryCount());
    }
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .verify_result = .transient_error };
    for (0..513) |i| {
        var buf: [32]u8 = undefined;
        const id = try std.fmt.bufPrint(&buf, "g{d}", .{i});
        eng.addCandidate(id, 1.0);
    }
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .thermal_budget_ms_per_min = 60000.0 });
    _ = d.tick();
    try t.expectEqual(@as(usize, 513), eng.verify_calls);
    try t.expectEqual(@as(usize, 512), d.retryCount());
    eng.candidate_len = 0;
    eng.addCandidate("g512", 1);
    eng.addCandidate("g0", 1);
    _ = d.tick();
    try t.expectEqual(@as(usize, 514), eng.verify_calls);
    var pub_eng = FakeEngine{ .fake_clock = &fc };
    for (0..513) |i| {
        var geom: [32]u8 = undefined;
        var id: [32]u8 = undefined;
        const g = try std.fmt.bufPrint(&geom, "geom-{d}", .{i});
        const s = try std.fmt.bufPrint(&id, "genome-{d}", .{i});
        pub_eng.addItem(g, s);
    }
    var pub_d = makeDaemon(t.io, &fc, &pub_eng, &tr);
    pub_d.setConfig(.{ .enabled = true, .auto_publish = true, .thermal_budget_ms_per_min = 60000.0 });
    _ = pub_d.tick();
    try t.expectEqual(@as(usize, 513), pub_eng.publish_calls);
    try t.expectEqual(@as(usize, 512), pub_d.publishedCount());
    pub_eng.item_len = 0;
    pub_eng.addItem("geom-512", "genome-512");
    pub_eng.addItem("geom-0", "genome-0");
    _ = pub_d.tick();
    try t.expectEqual(@as(usize, 514), pub_eng.publish_calls);
}
test "publish dedup uses stable geometry digest and charges publish_ms" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .publish_advance_ms = 120 };
    eng.addItem("geom-a", "genome-a");
    eng.addItem("geom-a", "genome-a");
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_publish = true });
    _ = d.tick();
    try t.expectEqual(@as(usize, 1), eng.publish_calls);
    try t.expectEqual(@as(u64, 1), d.auto_published);
    try t.expectEqual(@as(f64, 120.0), d.publish_ms);
    try t.expectEqual(@as(f64, 120.0), d.budgetUsedMs(fc.now_ms));
    _ = d.tick();
    try t.expectEqual(@as(usize, 1), eng.publish_calls);
    eng.addItem("geom-b", "genome-a");
    _ = d.tick();
    try t.expectEqual(@as(usize, 2), eng.publish_calls);
    try t.expectEqual(@as(usize, 2), d.publishedCount());
    const a1 = daemon.geometryDigestKey("geom-a");
    const a2 = daemon.geometryDigestKey("geom-a");
    const b = daemon.geometryDigestKey("geom-b");
    try t.expectEqualSlices(u8, &a1, &a2);
    try t.expect(!std.mem.eql(u8, &a1, &b));
}
test "status JSON renders exact operator fields and clears last_error" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .verify_advance_ms = 10, .publish_advance_ms = 25 };
    eng.addCandidate("g1", 10);
    eng.addItem("geom-a", "genome-a");
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_publish = true, .auto_activate_verified = true });
    d.start();
    const out = d.tick();
    try t.expect(out.ok);
    const status = try d.renderStatusJson(t.allocator);
    defer t.allocator.free(status);
    var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, status, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const expected = [_][]const u8{
        "running",                 "ticks",                 "last_sync_ts",     "auto_activated", "auto_published",
        "budget_used_ms_last_60s", "budget_cap_ms_per_min", "budget_throttled", "publish_ms",     "last_error",
    };
    try t.expectEqual(expected.len, obj.count());
    for (expected) |key| try t.expect(obj.get(key) != null);
    try t.expect(obj.get("running").?.bool);
    try t.expectEqual(@as(i64, 1), obj.get("ticks").?.integer);
    try t.expectEqual(fc.wall_ms, obj.get("last_sync_ts").?.integer);
    try t.expectEqual(@as(i64, 1), obj.get("auto_activated").?.integer);
    try t.expectEqual(@as(i64, 1), obj.get("auto_published").?.integer);
    try expectNumber(obj.get("budget_used_ms_last_60s").?, 35.0);
    try expectNumber(obj.get("budget_cap_ms_per_min").?, 1500.0);
    try t.expect(!obj.get("budget_throttled").?.bool);
    try expectNumber(obj.get("publish_ms").?, 25.0);
    try t.expectEqualStrings("", obj.get("last_error").?.string);
    tr.result = .transient_error;
    try t.expect(!d.tick().ok);
    const err_json = try d.renderStatusJson(t.allocator);
    defer t.allocator.free(err_json);
    var err_parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, err_json, .{});
    defer err_parsed.deinit();
    try t.expectEqualStrings("sync failed", err_parsed.value.object.get("last_error").?.string);
    tr.result = .synced;
    try t.expect(d.tick().ok);
    const clean_json = try d.renderStatusJson(t.allocator);
    defer t.allocator.free(clean_json);
    var clean_parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, clean_json, .{});
    defer clean_parsed.deinit();
    try t.expectEqualStrings("", clean_parsed.value.object.get("last_error").?.string);
    d.stop();
    const stopped = try d.renderStatusJson(t.allocator);
    defer t.allocator.free(stopped);
    var stop_parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, stopped, .{});
    defer stop_parsed.deinit();
    try t.expect(!stop_parsed.value.object.get("running").?.bool);
}
const ThreadRunner = struct {
    fn runDue(d: *HiveDaemon) void {
        _ = d.tickIfDue(0);
    }
    fn run(d: *HiveDaemon) void {
        _ = d.tick();
    }
};
test "tick calls serialize across threads" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .spin_iters = 50_000 };
    eng.setScript(&.{false});
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true });
    var threads: [2]std.Thread = undefined;
    for (&threads) |*th| th.* = try std.Thread.spawn(.{}, ThreadRunner.run, .{&d});
    for (threads) |th| th.join();
    try t.expect(!eng.overlap.load(.acquire));
    try t.expectEqual(@as(u64, 2), d.ticks);
}

test "audit scheduled calls reserve cadence across threads" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .spin_iters = 1_000_000 };
    eng.setScript(&.{false});
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true });
    var threads: [8]std.Thread = undefined;
    for (&threads) |*th| th.* = try std.Thread.spawn(.{}, ThreadRunner.runDue, .{&d});
    for (threads) |th| th.join();
    try t.expectEqual(@as(u64, 1), d.ticks);
    try t.expect(d.tickIfDue(29_999) == null);
    try t.expect(d.tickIfDue(30_000) != null);
}

test "audit direct configuration normalizes nonfinite scheduling values" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc };
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .idle_cadence_s = std.math.nan(f64), .thermal_budget_ms_per_min = std.math.inf(f64) });
    try t.expectEqual(@as(i64, 30_000), d.cadenceMs());
    try t.expectEqual(config.default_thermal_budget_ms_per_min, d.config().thermal_budget_ms_per_min);
}

test "audit full budget history retains every unexpired charge" {
    var fc = FakeClock{};
    var eng = FakeEngine{ .fake_clock = &fc, .verify_advance_ms = 1 };
    for (0..520) |i| {
        var buf: [32]u8 = undefined;
        eng.addCandidate(try std.fmt.bufPrint(&buf, "g{d}", .{i}), 1);
    }
    var tr = FakeTransport{};
    var d = makeDaemon(t.io, &fc, &eng, &tr);
    d.setConfig(.{ .enabled = true, .auto_pull = true, .auto_activate_verified = true, .thermal_budget_ms_per_min = 60000 });
    _ = d.tick();
    _ = d.tick();
    try t.expectEqual(@as(f64, 1040), d.budgetUsedMs(fc.now_ms));
    fc.now_ms += 60_001;
    try t.expectEqual(@as(f64, 0), d.budgetUsedMs(fc.now_ms));
}
