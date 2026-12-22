const std = @import("std");
const t = std.testing;
const e = @import("hive_engine.zig");
const Stage = enum { clock, signature, benchmark, vote, promote, publish, next };

const Rig = struct {
    engine: e.HiveEngine = undefined,
    now: i64 = 0,
    signature_ok: bool = true,
    signature_error: e.EngineError = error.SignatureInvalid,
    probe: bool = false,
    unlocked: bool = true,
    calls: usize = 0,
    votes: usize = 0,
    promotions: usize = 0,
    publications: usize = 0,
    benchmark_calls: usize = 0,
    candidate_len: u8 = 0,
    change_at: ?Stage = null,
    disable: bool = false,
    reenter: bool = false,
    error_at: ?Stage = null,
    allocator: std.mem.Allocator = t.allocator,
    allocate: bool = false,
    block_benchmark: bool = false,
    entered: std.atomic.Value(bool) = .init(false),
    released: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    worker_error: ?e.EngineError = null,
    result: e.BenchmarkResult = .{ .bit_exact = true, .gain_pct = 10, .elapsed_ms = 1 },

    fn init(r: *Rig) void {
        r.engine = e.HiveEngine.init(t.io, .{ .ctx = r, .promote_fn = promote }, .{
            .ctx = r,
            .next_candidate_fn = next,
            .vote_fn = vote,
            .publish_fn = publish,
        }, .{ .ctx = r, .verify_signature_fn = signature, .benchmark_fn = benchmark }, .{ .ctx = r, .now_ms_fn = clock });
        r.engine.setConfig(.{ .enabled = true, .publish_enabled = true, .idle_cadence_s = 2 });
    }
    fn get(ctx: ?*anyopaque) *Rig {
        return @ptrCast(@alignCast(ctx.?));
    }
    fn visit(r: *Rig, stage: Stage) e.EngineError!void {
        if (r.probe) {
            if (!r.engine.mutex.tryLock()) {
                r.unlocked = false;
                return error.BenchmarkFailed;
            }
            r.engine.mutex.unlock(t.io);
            _ = r.engine.statusSnapshot(true);
            r.calls += 1;
        }
        if (r.change_at == stage) r.engine.setConfig(.{
            .enabled = !r.disable,
            .publish_enabled = true,
            .model_key = "other-model",
        });
        if (r.error_at == stage) return error.ClientFailure;
        if (!r.allocate or stage == .clock) return;
        const first = r.allocator.alloc(u8, 16) catch return error.OutOfMemory;
        defer r.allocator.free(first);
        const second = r.allocator.alloc(u8, 32) catch return error.OutOfMemory;
        defer r.allocator.free(second);
    }
    fn signature(ctx: ?*anyopaque, _: []const u8) e.EngineError!void {
        const r = get(ctx);
        try r.visit(.signature);
        if (!r.signature_ok) return r.signature_error;
    }
    fn benchmark(ctx: ?*anyopaque, _: []const u8) e.EngineError!e.BenchmarkResult {
        const r = get(ctx);
        try r.visit(.benchmark);
        r.benchmark_calls += 1;
        if (r.reenter) {
            if (r.engine.verifyGenome("nested")) |_| return error.BenchmarkFailed else |err| if (err != error.HiveBusy) return error.BenchmarkFailed;
            if (r.engine.publishGenome("nested")) |_| return error.BenchmarkFailed else |err| if (err != error.HiveBusy) return error.BenchmarkFailed;
            if (r.engine.tick(0, 0)) |_| return error.BenchmarkFailed else |err| if (err != error.HiveBusy) return error.BenchmarkFailed;
            if (r.engine.sync(0, 0)) |_| return error.BenchmarkFailed else |err| if (err != error.HiveBusy) return error.BenchmarkFailed;
        }
        if (r.block_benchmark) {
            r.entered.store(true, .release);
            while (!r.released.load(.acquire)) std.atomic.spinLoopHint();
        }
        return r.result;
    }
    fn next(ctx: ?*anyopaque, out: *[e.max_genome_id_bytes]u8, len: *u8) e.EngineError!bool {
        const r = get(ctx);
        try r.visit(.next);
        if (r.candidate_len == 0) return false;
        @memset(out, 'g');
        len.* = r.candidate_len;
        r.candidate_len = 0;
        return true;
    }
    fn vote(ctx: ?*anyopaque, _: []const u8, _: f64) e.EngineError!void {
        const r = get(ctx);
        try r.visit(.vote);
        r.votes += 1;
    }
    fn promote(ctx: ?*anyopaque, _: []const u8, _: f64) e.EngineError!void {
        const r = get(ctx);
        try r.visit(.promote);
        r.promotions += 1;
    }
    fn publish(ctx: ?*anyopaque, _: []const u8) e.EngineError!void {
        const r = get(ctx);
        try r.visit(.publish);
        r.publications += 1;
    }
    fn clock(ctx: ?*anyopaque) i64 {
        const r = get(ctx);
        r.visit(.clock) catch {};
        return r.now;
    }
    fn worker(r: *Rig) void {
        _ = r.engine.verifyGenome("candidate") catch |err| {
            r.worker_error = err;
        };
        r.done.store(true, .release);
    }
};

fn released(r: *Rig) !void {
    try t.expect(r.engine.mutex.tryLock());
    r.engine.mutex.unlock(t.io);
    try t.expect(!r.engine.in_flight);
    _ = r.engine.statusSnapshot(false);
}

test "hive regression: failed re-verification revokes an older success" {
    for ([_]e.EngineError{ error.SignatureInvalid, error.DigestInvalid }) |err| {
        var r: Rig = .{};
        r.init();
        _ = try r.engine.verifyGenome("candidate");
        r.signature_ok = false;
        r.signature_error = err;
        try t.expectError(err, r.engine.verifyGenome("candidate"));
        try t.expectError(error.NotVerified, r.engine.publishGenome("candidate"));
        try t.expectEqual(@as(usize, 1), r.votes);
        try t.expectEqual(@as(usize, 1), r.promotions);
        try t.expectEqual(@as(usize, 0), r.publications);
    }
}

test "hive regression: every external callback can read status without a held mutex" {
    var r: Rig = .{};
    r.init();
    r.probe = true;
    _ = try r.engine.verifyGenome("candidate");
    try r.engine.publishGenome("candidate");
    _ = try r.engine.sync(100, 0);
    try t.expect(r.unlocked);
    try t.expectEqual(@as(usize, 7), r.calls);
}

test "hive regression: clock extremes do not overflow cadence or thermal accounting" {
    var r: Rig = .{};
    r.init();
    _ = try r.engine.tick(std.math.minInt(i64), 0);
    _ = try r.engine.tick(std.math.maxInt(i64), 0);
    const back = try r.engine.tick(std.math.minInt(i64), 0);
    try t.expectEqual(e.SkipReason.cadence, back.skipped);
    try t.expect((try r.engine.tick(std.math.minInt(i64) + 2000, 0)).ran);
}

test "hive regression: backwards clocks cannot erase thermal charges or stall cadence forever" {
    var r: Rig = .{};
    r.init();
    r.result.elapsed_ms = 250;
    r.engine.setConfig(.{ .enabled = true, .idle_cadence_s = 2, .thermal_budget_ms_per_min = 200 });
    r.candidate_len = 1;
    _ = try r.engine.tick(10_000, 0);
    try t.expectEqual(e.SkipReason.cadence, (try r.engine.tick(-10_000, 0)).skipped);
    try t.expectEqual(e.SkipReason.thermal, (try r.engine.tick(-8000, 0)).skipped);
    try t.expectError(error.ThermalBudgetExhausted, r.engine.verifyGenome("another"));
    try t.expectApproxEqAbs(@as(f64, 250), r.engine.statusSnapshot(true).spent_ms_this_window, 0);
}

test "hive regression: invalid elapsed and failed exactness cannot reuse a receipt" {
    const elapsed = [_]f64{ -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), 0x1p63, std.math.floatMax(f64) };
    for (elapsed) |bad| {
        var r: Rig = .{};
        r.init();
        _ = try r.engine.verifyGenome("candidate");
        r.result.elapsed_ms = bad;
        try t.expectError(error.InvalidElapsed, r.engine.verifyGenome("candidate"));
        try t.expectError(error.NotVerified, r.engine.publishGenome("candidate"));
        try t.expectEqual(@as(usize, 1), r.votes);
        try released(&r);
    }
    var r: Rig = .{};
    r.init();
    _ = try r.engine.verifyGenome("candidate");
    r.result.bit_exact = false;
    try t.expectError(error.NotBitExact, r.engine.verifyGenome("candidate"));
    try t.expectError(error.NotVerified, r.engine.publishGenome("candidate"));
}

test "hive regression: invalid gains never vote promote or publish even after prior success" {
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), -1, 501 }) |gain| {
        var r: Rig = .{};
        r.init();
        _ = try r.engine.verifyGenome("candidate");
        r.result.gain_pct = gain;
        try t.expectError(error.InvalidGain, r.engine.verifyGenome("candidate"));
        try t.expectError(error.NotVerified, r.engine.publishGenome("candidate"));
        try t.expectEqual(@as(usize, 1), r.votes);
        try t.expectEqual(@as(usize, 1), r.promotions);
        try t.expectEqual(@as(usize, 0), r.publications);
    }
}

test "hive regression: config changes inside callbacks stop later side effects" {
    for ([_]Stage{ .clock, .signature, .benchmark }) |stage| for ([_]bool{ false, true }) |disabled| {
        var r: Rig = .{};
        r.init();
        r.probe = true;
        r.change_at = stage;
        r.disable = disabled;
        try t.expectError(if (disabled) error.HiveDisabled else error.ConfigChanged, r.engine.verifyGenome("candidate"));
        try t.expectEqual(@as(usize, 0), r.votes);
        try t.expectEqual(@as(usize, 0), r.promotions);
        try t.expect(r.unlocked);
        try released(&r);
    };
}

test "hive regression: model and registry changes revoke receipts and mutations reject reentry" {
    var r: Rig = .{};
    r.init();
    r.reenter = true;
    r.probe = true;
    _ = try r.engine.verifyGenome("candidate");
    r.engine.setConfig(.{ .enabled = true, .publish_enabled = true, .model_key = "changed" });
    try t.expectError(error.NotVerified, r.engine.publishGenome("candidate"));
    _ = try r.engine.verifyGenome("candidate");
    r.engine.setConfig(.{ .enabled = true, .publish_enabled = true, .model_key = "changed", .registry_url = "https://registry.example" });
    try t.expectError(error.NotVerified, r.engine.publishGenome("candidate"));
    try t.expect(r.unlocked);
}

test "hive regression: status and config remain responsive during a blocked benchmark" {
    var r: Rig = .{};
    r.init();
    r.block_benchmark = true;
    const thread = try std.Thread.spawn(.{}, Rig.worker, .{&r});
    var joined = false;
    defer if (!joined) {
        r.released.store(true, .release);
        thread.join();
    };
    while (!r.entered.load(.acquire) and !r.done.load(.acquire)) std.atomic.spinLoopHint();
    try t.expect(r.entered.load(.acquire));
    try t.expect(r.engine.mutex.tryLock());
    r.engine.mutex.unlock(t.io);
    _ = r.engine.statusSnapshot(true);
    r.engine.setConfig(.{ .enabled = false });
    try t.expectError(error.HiveDisabled, r.engine.sync(0, 0));
    r.released.store(true, .release);
    thread.join();
    joined = true;
    try t.expectEqual(@as(?e.EngineError, error.HiveDisabled), r.worker_error);
    try t.expectEqual(@as(usize, 0), r.votes);
    try released(&r);
}

test "hive regression: forged candidate lengths cannot become truncated valid identifiers" {
    var r: Rig = .{};
    r.init();
    r.candidate_len = 65;
    const result = try r.engine.sync(0, 0);
    try t.expectEqual(@as(u32, 1), result.pulled);
    try t.expectEqual(@as(u32, 0), result.verified);
    try t.expectEqual(@as(usize, 0), r.benchmark_calls);
    try t.expectEqual(@as(usize, 0), r.votes);
}

test "hive regression: repeated IDs and ring eviction cannot revive refused verification" {
    var r: Rig = .{};
    r.init();
    _ = try r.engine.verifyGenome("candidate");
    r.signature_ok = false;
    try t.expectError(error.SignatureInvalid, r.engine.verifyGenome("candidate"));
    r.signature_ok = true;
    var buf: [24]u8 = undefined;
    for (0..32) |i| {
        const id = try std.fmt.bufPrint(&buf, "other-{d}", .{i});
        _ = try r.engine.verifyGenome(id);
        try t.expectError(error.NotVerified, r.engine.publishGenome("candidate"));
    }
    try t.expectEqual(@as(usize, 16), r.engine.statusSnapshot(true).recentVerifications().len);
    try r.engine.publishGenome("other-31");
    try t.expectError(error.NotVerified, r.engine.publishGenome("other-0"));
}

test "hive regression: backoff shifts and all counters saturate without wrapping" {
    for ([_]u32{ 10, 32, 63, 64, 65, std.math.maxInt(u32) }) |failures|
        try t.expectEqual(@as(u64, 600), e.backoffSeconds(failures));
    var r: Rig = .{};
    r.init();
    r.engine.consecutive_failures = std.math.maxInt(u32);
    r.signature_ok = false;
    try t.expectError(error.SignatureInvalid, r.engine.verifyGenome("candidate"));
    try t.expectEqual(std.math.maxInt(u32), r.engine.statusSnapshot(true).consecutive_failures);
    r.signature_ok = true;
    r.engine.ticks = std.math.maxInt(u64);
    r.engine.syncs = std.math.maxInt(u64);
    r.engine.votes = std.math.maxInt(u64);
    r.engine.promotions = std.math.maxInt(u64);
    r.engine.verifications = std.math.maxInt(u64);
    r.engine.publications = std.math.maxInt(u64);
    _ = try r.engine.tick(0, 0);
    _ = try r.engine.sync(0, 0);
    _ = try r.engine.verifyGenome("candidate");
    try r.engine.publishGenome("candidate");
    const snap = r.engine.statusSnapshot(true);
    try t.expectEqual(std.math.maxInt(u64), snap.ticks);
    try t.expectEqual(std.math.maxInt(u64), snap.syncs);
    try t.expectEqual(std.math.maxInt(u64), snap.votes);
    try t.expectEqual(std.math.maxInt(u64), snap.promotions);
    try t.expectEqual(std.math.maxInt(u64), snap.verifications);
    try t.expectEqual(std.math.maxInt(u64), snap.publications);
}

fn allocatingScenario(allocator: std.mem.Allocator) !void {
    var r: Rig = .{ .allocator = allocator, .allocate = true };
    r.init();
    _ = r.engine.verifyGenome("candidate") catch |err| {
        try released(&r);
        return err;
    };
    r.engine.publishGenome("candidate") catch |err| {
        try released(&r);
        return err;
    };
    _ = r.engine.sync(0, 0) catch |err| {
        try released(&r);
        return err;
    };
    try released(&r);
}

test "hive regression: happy and every callback OOM path release locks and leak no allocations" {
    try t.checkAllAllocationFailures(t.allocator, allocatingScenario, .{});
}

test "hive regression: every callback error releases operation ownership" {
    for ([_]Stage{ .signature, .benchmark, .vote, .promote, .publish, .next }) |stage| {
        var r: Rig = .{};
        r.init();
        if (stage == .publish or stage == .next) _ = try r.engine.verifyGenome("candidate");
        r.error_at = stage;
        switch (stage) {
            .publish => try t.expectError(error.ClientFailure, r.engine.publishGenome("candidate")),
            .next => try t.expectError(error.ClientFailure, r.engine.sync(0, 0)),
            else => try t.expectError(error.ClientFailure, r.engine.verifyGenome("candidate")),
        }
        try released(&r);
        r.error_at = null;
        _ = try r.engine.verifyGenome("recovery");
    }
}

test "hive regression: huge finite measurements saturate thermal usage without overflow" {
    var r: Rig = .{};
    r.init();
    r.result.elapsed_ms = 0x1p62;
    _ = try r.engine.verifyGenome("candidate");
    const snap = r.engine.statusSnapshot(true);
    try t.expect(std.math.isFinite(snap.spent_ms_this_window));
    try t.expectEqual(@as(f64, e.thermal_window_ms), snap.spent_ms_this_window);
    try t.expectError(error.ThermalBudgetExhausted, r.engine.verifyGenome("another"));
}
