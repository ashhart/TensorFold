const std = @import("std");
const t = std.testing;
const engine = @import("hive_engine.zig");
const HiveEngine = engine.HiveEngine;
const EngineError = engine.EngineError;
const BenchmarkResult = engine.BenchmarkResult;
const VerificationOutcome = engine.VerificationOutcome;
const VerifierVTable = engine.VerifierVTable;
const ClientVTable = engine.ClientVTable;
const StoreVTable = engine.StoreVTable;
const ClockVTable = engine.ClockVTable;

const FakeClock = struct {
    now_ms: i64 = 0,

    fn nowMs(ctx: ?*anyopaque) i64 {
        const self: *FakeClock = @ptrCast(@alignCast(ctx.?));
        return self.now_ms;
    }

    fn vtable(self: *FakeClock) ClockVTable {
        return .{ .ctx = @ptrCast(self), .now_ms_fn = nowMs };
    }
};

const FakeVerifier = struct {
    sig_ok: bool = true,
    sig_err: EngineError = error.SignatureInvalid,
    bench_fail: bool = false,
    result: BenchmarkResult = .{ .bit_exact = true, .gain_pct = 10.0, .elapsed_ms = 5.0 },
    sig_calls: usize = 0,
    bench_calls: usize = 0,

    fn verifySignature(ctx: ?*anyopaque, _: []const u8) EngineError!void {
        const self: *FakeVerifier = @ptrCast(@alignCast(ctx.?));
        self.sig_calls += 1;
        if (!self.sig_ok) return self.sig_err;
    }

    fn benchmark(ctx: ?*anyopaque, _: []const u8) EngineError!BenchmarkResult {
        const self: *FakeVerifier = @ptrCast(@alignCast(ctx.?));
        self.bench_calls += 1;
        if (self.bench_fail) return error.BenchmarkFailed;
        return self.result;
    }

    fn vtable(self: *FakeVerifier) VerifierVTable {
        return .{ .ctx = @ptrCast(self), .verify_signature_fn = verifySignature, .benchmark_fn = benchmark };
    }
};

const FakeClient = struct {
    candidates: []const []const u8 = &.{},
    cursor: usize = 0,
    vote_count: usize = 0,
    publish_count: usize = 0,
    vote_fail: bool = false,
    publish_fail: bool = false,
    last_vote_buf: [engine.max_genome_id_bytes]u8 = @splat(0),
    last_vote_len: usize = 0,
    last_vote_gain: f64 = 0,
    last_publish_buf: [engine.max_genome_id_bytes]u8 = @splat(0),
    last_publish_len: usize = 0,

    fn copyId(dst: []u8, len: *usize, id: []const u8) void {
        const n = @min(id.len, dst.len);
        @memcpy(dst[0..n], id[0..n]);
        len.* = n;
    }

    fn nextCandidate(ctx: ?*anyopaque, out_buf: *[engine.max_genome_id_bytes]u8, out_len: *u8) EngineError!bool {
        const self: *FakeClient = @ptrCast(@alignCast(ctx.?));
        if (self.cursor >= self.candidates.len) return false;
        const id = self.candidates[self.cursor];
        self.cursor += 1;
        const n = @min(id.len, engine.max_genome_id_bytes);
        @memcpy(out_buf[0..n], id[0..n]);
        out_len.* = @intCast(n);
        return true;
    }

    fn vote(ctx: ?*anyopaque, genome_id: []const u8, gain_pct: f64) EngineError!void {
        const self: *FakeClient = @ptrCast(@alignCast(ctx.?));
        self.vote_count += 1;
        self.last_vote_gain = gain_pct;
        copyId(self.last_vote_buf[0..], &self.last_vote_len, genome_id);
        if (self.vote_fail) return error.ClientFailure;
    }

    fn publish(ctx: ?*anyopaque, genome_id: []const u8) EngineError!void {
        const self: *FakeClient = @ptrCast(@alignCast(ctx.?));
        self.publish_count += 1;
        copyId(self.last_publish_buf[0..], &self.last_publish_len, genome_id);
        if (self.publish_fail) return error.ClientFailure;
    }

    fn vtable(self: *FakeClient) ClientVTable {
        return .{
            .ctx = @ptrCast(self),
            .next_candidate_fn = nextCandidate,
            .vote_fn = vote,
            .publish_fn = publish,
        };
    }

    fn lastVoteId(self: *const FakeClient) []const u8 {
        return self.last_vote_buf[0..self.last_vote_len];
    }

    fn lastPublishId(self: *const FakeClient) []const u8 {
        return self.last_publish_buf[0..self.last_publish_len];
    }
};

const FakeStore = struct {
    promote_count: usize = 0,
    promote_fail: bool = false,
    last_id_buf: [engine.max_genome_id_bytes]u8 = @splat(0),
    last_id_len: usize = 0,
    last_gain: f64 = 0,

    fn promote(ctx: ?*anyopaque, genome_id: []const u8, gain_pct: f64) EngineError!void {
        const self: *FakeStore = @ptrCast(@alignCast(ctx.?));
        self.promote_count += 1;
        self.last_gain = gain_pct;
        FakeClient.copyId(self.last_id_buf[0..], &self.last_id_len, genome_id);
        if (self.promote_fail) return error.StoreFailure;
    }

    fn vtable(self: *FakeStore) StoreVTable {
        return .{ .ctx = @ptrCast(self), .promote_fn = promote };
    }

    fn lastId(self: *const FakeStore) []const u8 {
        return self.last_id_buf[0..self.last_id_len];
    }
};

const Harness = struct {
    clock: FakeClock = .{},
    verifier: FakeVerifier = .{},
    client: FakeClient = .{},
    store: FakeStore = .{},
    engine: HiveEngine = undefined,

    fn init(self: *Harness, io: std.Io) void {
        self.engine = HiveEngine.init(io, self.store.vtable(), self.client.vtable(), self.verifier.vtable(), self.clock.vtable());
    }
};

test "default-off engine refuses every mutation and clamps config" {
    var h: Harness = .{};
    h.init(t.io);
    try t.expectError(error.HiveDisabled, h.engine.tick(0, 0));
    try t.expectError(error.HiveDisabled, h.engine.sync(0, 0));
    try t.expectError(error.HiveDisabled, h.engine.verifyGenome("genome-1"));
    try t.expectError(error.HiveDisabled, h.engine.publishGenome("genome-1"));
    try t.expectEqual(@as(usize, 0), h.verifier.sig_calls);
    try t.expectEqual(@as(usize, 0), h.client.vote_count);
    try t.expectEqual(@as(usize, 0), h.store.promote_count);
    var snap = h.engine.statusSnapshot(true);
    try t.expect(!snap.enabled and !snap.publish_enabled and snap.verify_enabled);
    try t.expectEqual(engine.default_idle_cadence_s, snap.idle_cadence_s);
    try t.expectEqual(engine.default_thermal_budget_ms_per_min, snap.thermal_budget_ms_per_min);
    h.engine.setConfig(.{ .enabled = true, .idle_cadence_s = -5.0, .thermal_budget_ms_per_min = 1.0 });
    snap = h.engine.statusSnapshot(true);
    try t.expectEqual(@as(f64, 2.0), snap.idle_cadence_s);
    try t.expectEqual(@as(f64, 200.0), snap.thermal_budget_ms_per_min);
    h.engine.setConfig(.{ .enabled = true, .idle_cadence_s = 9999.0, .thermal_budget_ms_per_min = 999999.0 });
    snap = h.engine.statusSnapshot(true);
    try t.expectEqual(@as(f64, 600.0), snap.idle_cadence_s);
    try t.expectEqual(@as(f64, 60000.0), snap.thermal_budget_ms_per_min);
    h.engine.setConfig(.{ .enabled = true, .idle_cadence_s = std.math.nan(f64), .thermal_budget_ms_per_min = std.math.nan(f64) });
    snap = h.engine.statusSnapshot(true);
    try t.expectEqual(engine.default_idle_cadence_s, snap.idle_cadence_s);
    try t.expectEqual(engine.default_thermal_budget_ms_per_min, snap.thermal_budget_ms_per_min);
}

test "tick defers on active load, cadence and thermal rollover" {
    var h: Harness = .{};
    h.init(t.io);
    h.client.candidates = &.{"genome-1"};
    h.verifier.result = .{ .bit_exact = true, .gain_pct = 10.0, .elapsed_ms = 250.0 };
    h.engine.setConfig(.{ .enabled = true, .idle_cadence_s = 2.0, .thermal_budget_ms_per_min = 200.0 });
    var r = try h.engine.tick(1000, 3);
    try t.expect(!r.ran and r.skipped == .busy);
    try t.expectEqual(@as(usize, 0), h.verifier.sig_calls);
    r = try h.engine.tick(1000, 0);
    try t.expect(r.ran and r.skipped == .none);
    try t.expectEqual(@as(u32, 1), r.verified);
    try t.expectEqual(@as(usize, 1), h.verifier.sig_calls);
    r = try h.engine.tick(2500, 0);
    try t.expect(!r.ran and r.skipped == .cadence);
    r = try h.engine.tick(3001, 0);
    try t.expect(!r.ran and r.skipped == .thermal and r.throttled);
    try t.expectEqual(@as(usize, 1), h.verifier.sig_calls);
    h.client.cursor = 0;
    r = try h.engine.tick(70000, 0);
    try t.expect(r.ran and r.skipped == .none);
    try t.expectEqual(@as(u32, 1), r.verified);
    try t.expectEqual(@as(usize, 2), h.verifier.sig_calls);
}

test "pull verify signed vote local promote and opt-in publish lifecycle" {
    var h: Harness = .{};
    h.init(t.io);
    h.clock.now_ms = 5000;
    h.client.candidates = &.{"genome-ok"};
    h.verifier.result = .{ .bit_exact = true, .gain_pct = 42.5, .elapsed_ms = 25.0 };
    h.engine.setConfig(.{
        .enabled = true,
        .publish_enabled = true,
        .registry_url = "https://hive.tensorfold.example",
        .model_key = "m5-model",
    });
    const tick = try h.engine.tick(1000, 0);
    try t.expect(tick.ran);
    try t.expectEqual(@as(u32, 1), tick.pulled);
    try t.expectEqual(@as(u32, 1), tick.verified);
    try t.expectEqual(@as(u32, 1), tick.voted);
    try t.expectEqual(@as(u32, 1), tick.promoted);
    try t.expectEqual(@as(u32, 1), tick.published);
    try t.expectEqual(@as(usize, 1), h.client.vote_count);
    try t.expectEqualStrings("genome-ok", h.client.lastVoteId());
    try t.expectApproxEqAbs(42.5, h.client.last_vote_gain, 1e-9);
    try t.expectEqual(@as(usize, 1), h.store.promote_count);
    try t.expectEqualStrings("genome-ok", h.store.lastId());
    try t.expectApproxEqAbs(42.5, h.store.last_gain, 1e-9);
    try t.expectEqual(@as(usize, 1), h.client.publish_count);
    try t.expectEqualStrings("genome-ok", h.client.lastPublishId());
    const snap = h.engine.statusSnapshot(true);
    try t.expectEqual(@as(u64, 1), snap.ticks);
    try t.expectEqual(@as(u64, 1), snap.verifications);
    try t.expectEqual(@as(u64, 1), snap.votes);
    try t.expectEqual(@as(u64, 1), snap.promotions);
    try t.expectEqual(@as(u64, 1), snap.publications);
    try t.expectEqual(@as(usize, 1), snap.recentVerifications().len);
    try t.expectEqual(VerificationOutcome.verified, snap.recentVerifications()[0].outcome);
    try t.expect(snap.recentVerifications()[0].bit_exact);
    try t.expectApproxEqAbs(25.0, snap.spent_ms_this_window, 1e-9);
}

test "fail-closed verification rejects bad signature, inexactness, invalid gains and disabled publish" {
    var h: Harness = .{};
    h.init(t.io);
    h.engine.setConfig(.{ .enabled = true, .publish_enabled = false });
    h.clock.now_ms = 10;
    h.verifier.sig_ok = false;
    try t.expectError(error.SignatureInvalid, h.engine.verifyGenome("genome-1"));
    try t.expectEqual(@as(usize, 0), h.verifier.bench_calls);
    try t.expectEqual(@as(usize, 0), h.client.vote_count);
    try t.expectEqual(@as(usize, 0), h.store.promote_count);
    h.verifier.sig_ok = true;
    h.verifier.result = .{ .bit_exact = false, .gain_pct = 12.0, .elapsed_ms = 5.0 };
    try t.expectError(error.NotBitExact, h.engine.verifyGenome("genome-1"));
    try t.expectEqual(@as(usize, 1), h.verifier.bench_calls);
    try t.expectEqual(@as(usize, 0), h.client.vote_count);
    const bad_gains = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), -0.001, 500.001 };
    for (bad_gains) |gain| {
        h.verifier.result = .{ .bit_exact = true, .gain_pct = gain, .elapsed_ms = 5.0 };
        h.clock.now_ms += 1;
        try t.expectError(error.InvalidGain, h.engine.verifyGenome("genome-1"));
    }
    try t.expectEqual(@as(usize, 0), h.client.vote_count);
    try t.expectEqual(@as(usize, 0), h.store.promote_count);
    h.verifier.bench_fail = true;
    h.clock.now_ms += 1;
    try t.expectError(error.BenchmarkFailed, h.engine.verifyGenome("genome-1"));
    try t.expectEqual(@as(usize, 0), h.client.vote_count);
    h.verifier.bench_fail = false;
    h.verifier.result = .{ .bit_exact = true, .gain_pct = 0.0, .elapsed_ms = 5.0 };
    h.clock.now_ms += 1;
    const rec = try h.engine.verifyGenome("genome-1");
    try t.expectEqual(VerificationOutcome.verified, rec.outcome);
    try t.expectEqual(@as(usize, 1), h.client.vote_count);
    try t.expectEqual(@as(usize, 1), h.store.promote_count);
    try t.expectError(error.PublishDisabled, h.engine.publishGenome("genome-1"));
    try t.expectEqual(@as(usize, 0), h.client.publish_count);
}

test "verification rejects invalid genome identifiers and keeps counters clean" {
    var h: Harness = .{};
    h.init(t.io);
    h.engine.setConfig(.{ .enabled = true });
    var overlong_buf: [65]u8 = undefined;
    @memset(&overlong_buf, 'a');
    const bad = [_][]const u8{ "", "../x", "g1/../x", "g1 x", "g1\n", ".", "g1;rm", "g1\x00", overlong_buf[0..] };
    for (bad) |id| try t.expectError(error.InvalidGenomeId, h.engine.verifyGenome(id));
    try t.expectEqual(@as(usize, 0), h.verifier.sig_calls);
    try t.expectEqual(@as(usize, 0), h.client.vote_count);
    try t.expectEqual(@as(usize, 0), h.store.promote_count);
    const snap = h.engine.statusSnapshot(true);
    try t.expectEqual(@as(usize, 0), snap.recentVerifications().len);
    const good = "Genome_1-ok";
    const rec = try h.engine.verifyGenome(good);
    try t.expectEqualStrings(good, rec.genomeId());
    try t.expectEqual(@as(usize, 1), h.verifier.sig_calls);
}

test "recent verification ring evicts oldest after sixteen and bounds publish receipts" {
    var h: Harness = .{};
    h.init(t.io);
    h.engine.setConfig(.{ .enabled = true, .publish_enabled = true });
    var id_buf: [32]u8 = undefined;
    for (0..17) |i| {
        const id = try std.fmt.bufPrint(&id_buf, "genome-{d}", .{i});
        h.clock.now_ms += 1;
        const rec = try h.engine.verifyGenome(id);
        try t.expectEqualStrings(id, rec.genomeId());
    }
    const snap = h.engine.statusSnapshot(true);
    const recent = snap.recentVerifications();
    try t.expectEqual(@as(usize, 16), recent.len);
    try t.expectEqualStrings("genome-1", recent[0].genomeId());
    try t.expectEqualStrings("genome-16", recent[15].genomeId());
    try t.expectEqual(@as(u64, 17), snap.verifications);
    try t.expectEqual(@as(usize, 17), h.store.promote_count);
    try t.expectError(error.NotVerified, h.engine.publishGenome("genome-0"));
    try h.engine.publishGenome("genome-16");
    try t.expectEqual(@as(usize, 1), h.client.publish_count);
}

test "backoff caps at 600s, errors are bounded and non-owner status is redacted" {
    var h: Harness = .{};
    h.init(t.io);
    h.engine.setConfig(.{
        .enabled = true,
        .registry_url = "https://hive.tensorfold.example",
        .model_key = "model-key-abc",
    });
    h.verifier.sig_ok = false;
    try t.expectError(error.SignatureInvalid, h.engine.verifyGenome("genome-1"));
    var snap = h.engine.statusSnapshot(true);
    try t.expectEqual(@as(u32, 1), snap.consecutive_failures);
    try t.expectEqual(@as(u64, 2), snap.next_backoff_s);
    try t.expectEqualStrings("SignatureInvalid", snap.lastError());
    try t.expectEqualStrings("https://hive.tensorfold.example", snap.registryUrl());
    try t.expectEqualStrings("model-key-abc", snap.modelKey());
    try t.expectEqual(@as(usize, 1), snap.recentVerifications().len);
    const long_err = try t.allocator.alloc(u8, 300);
    defer t.allocator.free(long_err);
    @memset(long_err, 'x');
    h.engine.recordError(long_err);
    snap = h.engine.statusSnapshot(true);
    try t.expectEqual(@as(usize, engine.max_last_error_bytes), snap.lastError().len);
    for (1..11) |i| {
        h.clock.now_ms += 1;
        try t.expectError(error.SignatureInvalid, h.engine.verifyGenome("genome-1"));
        snap = h.engine.statusSnapshot(true);
        try t.expectEqual(@as(u32, @intCast(i + 1)), snap.consecutive_failures);
    }
    try t.expectEqual(@as(u64, 600), snap.next_backoff_s);
    try t.expectEqual(@as(u64, 600), engine.backoffSeconds(32));
    try t.expect(engine.backoffSeconds(2) < engine.backoffSeconds(3));
    const public_snap = h.engine.statusSnapshot(false);
    try t.expect(!public_snap.for_owner);
    try t.expectEqual(@as(usize, 0), public_snap.lastError().len);
    try t.expectEqual(@as(usize, 0), public_snap.registryUrl().len);
    try t.expectEqual(@as(usize, 0), public_snap.modelKey().len);
    try t.expectEqual(@as(usize, 0), public_snap.recentVerifications().len);
    for (public_snap.last_error_buf) |b| try t.expectEqual(@as(u8, 0), b);
    for (public_snap.registry_url_buf) |b| try t.expectEqual(@as(u8, 0), b);
    for (public_snap.model_key_buf) |b| try t.expectEqual(@as(u8, 0), b);
    for (std.mem.asBytes(&public_snap.recent)) |b| try t.expectEqual(@as(u8, 0), b);
}

test "sync respects active load and omits publish unless opted in" {
    var h: Harness = .{};
    h.init(t.io);
    h.client.candidates = &.{"genome-sync"};
    h.verifier.result = .{ .bit_exact = true, .gain_pct = 15.0, .elapsed_ms = 250.0 };
    h.engine.setConfig(.{ .enabled = true, .publish_enabled = false, .thermal_budget_ms_per_min = 200.0 });
    var r = try h.engine.sync(100, 2);
    try t.expect(!r.ran and r.skipped == .busy);
    r = try h.engine.sync(100, 0);
    try t.expect(r.ran and r.pulled == 1 and r.verified == 1 and r.voted == 1 and r.promoted == 1 and r.published == 0);
    try t.expectEqual(@as(usize, 0), h.client.publish_count);
    try t.expectEqual(@as(usize, 1), h.verifier.sig_calls);
    r = try h.engine.sync(200, 0);
    try t.expect(!r.ran and r.skipped == .thermal and r.throttled);
    const snap = h.engine.statusSnapshot(true);
    try t.expectEqual(@as(u64, 1), snap.syncs);
    try t.expectError(error.PublishDisabled, h.engine.publishGenome("genome-sync"));
}

test "vote and promote errors never leave a publishable receipt" {
    var h: Harness = .{};
    h.init(t.io);
    h.engine.setConfig(.{ .enabled = true, .publish_enabled = true });
    h.client.vote_fail = true;
    try t.expectError(error.ClientFailure, h.engine.verifyGenome("genome-1"));
    try t.expectEqual(@as(usize, 0), h.store.promote_count);
    h.client.vote_fail = false;
    h.store.promote_fail = true;
    try t.expectError(error.StoreFailure, h.engine.verifyGenome("genome-1"));
    try t.expectEqual(@as(usize, 2), h.client.vote_count);
    try t.expectEqual(@as(usize, 1), h.store.promote_count);
    const snap = h.engine.statusSnapshot(true);
    try t.expectEqual(VerificationOutcome.refused_error, snap.recentVerifications()[1].outcome);
    try t.expect(!snap.recentVerifications()[1].bit_exact);
    try t.expectError(error.NotVerified, h.engine.publishGenome("genome-1"));
    try t.expectEqual(@as(usize, 0), h.client.publish_count);
}

test {
    _ = @import("hive_engine_regression_test.zig");
}
