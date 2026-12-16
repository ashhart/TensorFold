//! Exhaustive host tests for exactness-gated autotuner catalog parity, A-B-B-A sweep, profiles, and env precedence.

const std = @import("std");
const sys = @import("sys");
const environment = sys.environment;
const tune_catalog = sys.tune_catalog;
const tune_profile = @import("tune_profile.zig");
const tune_runner = @import("tune_runner.zig");

const base_tokens_hash: [32]u8 = @splat(0x2a);
const base_logits_hash: [32]u8 = @splat(0x5c);

fn hasOverride(ovs: []const tune_profile.Override, name: []const u8, val: []const u8) bool {
    for (ovs) |ov| if (std.mem.eql(u8, ov.name, name) and std.mem.eql(u8, ov.value, val)) return true;
    return false;
}

fn findTrial(trials: []const tune_runner.TrialRecord, name: []const u8, val: []const u8) ?tune_runner.TrialRecord {
    for (trials) |tr| if (std.mem.eql(u8, tr.knob_name, name) and std.mem.eql(u8, tr.candidate_value, val)) return tr;
    return null;
}

test "catalog has 100% parity with platform/environment.zig rules" {
    for (tune_catalog.knobs) |k| {
        try std.testing.expectEqualStrings(k.name, environment.rule(k.name).name);
        for (k.candidates) |cand| {
            _ = try environment.parse(k.name, cand);
            try tune_catalog.validateOverride(k.name, cand, true);
        }
    }
    try std.testing.expectError(error.OrderAffectingBlocked, tune_catalog.validateOverride("TF_PROMPT_ROWS", "512", false));
    try tune_catalog.validateOverride("TF_PROMPT_ROWS", "512", true);
    try std.testing.expectError(error.UnknownKnob, tune_catalog.validateOverride("TF_DOES_NOT_EXIST", "1", true));
    try std.testing.expectError(error.InvalidCandidateValue, tune_catalog.validateOverride("TF_QWEN_PDL", "2", false));
}

test "1-bit logit hash drift is strictly rejected even at +50% speedup" {
    const Ctx = struct {
        fn measure(_: *anyopaque, ovs: []const tune_profile.Override) anyerror!tune_runner.ProbeResult {
            var logits = base_logits_hash;
            if (hasOverride(ovs, "TF_QWEN_PDL", "1")) {
                logits[31] ^= 0x01;
                return .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = logits, .median_tok_s = 150.0, .p95_ms = 6.6 };
            }
            return .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = base_logits_hash, .median_tok_s = 100.0, .p95_ms = 10.0 };
        }
    };
    var dummy: u8 = 0;
    const subset = [_]tune_catalog.Knob{tune_catalog.find("TF_QWEN_PDL").?};
    var res = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = &dummy, .measureFn = Ctx.measure }, .{ .knobs = &subset });
    defer res.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 0), res.overrides.len);
    const tr = findTrial(res.trials, "TF_QWEN_PDL", "1").?;
    try std.testing.expect(!tr.accepted);
    try std.testing.expectEqual(tune_runner.RejectionReason.logit_hash_mismatch, tr.reason);
}

test "1-bit token hash mismatch is strictly rejected even when logits match and +50% faster" {
    const Ctx = struct {
        fn measure(_: *anyopaque, ovs: []const tune_profile.Override) anyerror!tune_runner.ProbeResult {
            var toks = base_tokens_hash;
            if (hasOverride(ovs, "TF_GLM_GRAPHS", "1")) {
                toks[0] ^= 0x80;
                return .{ .tokens_sha256 = toks, .logits_sha256 = base_logits_hash, .median_tok_s = 150.0, .p95_ms = 6.6 };
            }
            return .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = base_logits_hash, .median_tok_s = 100.0, .p95_ms = 10.0 };
        }
    };
    var dummy: u8 = 0;
    const subset = [_]tune_catalog.Knob{tune_catalog.find("TF_GLM_GRAPHS").?};
    var res = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = &dummy, .measureFn = Ctx.measure }, .{ .knobs = &subset });
    defer res.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 0), res.overrides.len);
    const tr = findTrial(res.trials, "TF_GLM_GRAPHS", "1").?;
    try std.testing.expect(!tr.accepted);
    try std.testing.expectEqual(tune_runner.RejectionReason.token_mismatch, tr.reason);
}

test "A-B-B-A filter rejects noisy B spikes and upward baseline drift" {
    const NoiseCtx = struct {
        calls: usize = 0,
        fn measure(raw: *anyopaque, ovs: []const tune_profile.Override) anyerror!tune_runner.ProbeResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const speed: f64 = if (hasOverride(ovs, "TF_QWEN_PDL", "1")) blk: {
                self.calls += 1;
                break :blk if (self.calls == 1) 118.0 else 101.0;
            } else 100.0;
            return .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = base_logits_hash, .median_tok_s = speed, .p95_ms = 10.0 };
        }
    };
    var nctx: NoiseCtx = .{};
    const subset = [_]tune_catalog.Knob{.{
        .name = "TF_QWEN_PDL",
        .exactness = .order_preserving,
        .backend = .cuda,
        .candidates = &.{"1"},
        .summary = "test",
    }};
    var res1 = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = &nctx, .measureFn = NoiseCtx.measure }, .{ .knobs = &subset, .min_gain_pct = 2.0 });
    defer res1.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 0), res1.overrides.len);
    try std.testing.expectEqual(tune_runner.RejectionReason.abba_noise, res1.trials[0].reason);

    const DriftCtx = struct {
        step: usize = 0,
        fn measure(raw: *anyopaque, _: []const tune_profile.Override) anyerror!tune_runner.ProbeResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const seq = [_]f64{ 100.0, 100.0, 106.0, 107.0, 105.0 };
            const s = seq[@min(self.step, seq.len - 1)];
            self.step += 1;
            return .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = base_logits_hash, .median_tok_s = s, .p95_ms = 10.0 };
        }
    };
    var dctx: DriftCtx = .{};
    var res2 = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = &dctx, .measureFn = DriftCtx.measure }, .{ .knobs = &subset, .min_gain_pct = 2.0 });
    defer res2.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 0), res2.overrides.len);
    try std.testing.expectEqual(tune_runner.RejectionReason.abba_noise, res2.trials[0].reason);
}

test "coordinate descent accepts verified exact multi-knob winners and respects budget" {
    const Ctx = struct {
        fn measure(_: *anyopaque, ovs: []const tune_profile.Override) anyerror!tune_runner.ProbeResult {
            var tok_s: f64 = 100.0;
            if (hasOverride(ovs, "TF_CUDA_SCHED", "spin")) tok_s *= 1.12;
            if (hasOverride(ovs, "TF_CUDA_SCHED", "yield")) tok_s *= 1.05;
            if (hasOverride(ovs, "TF_CUDA_SCHED", "blocking")) tok_s *= 0.97;
            if (hasOverride(ovs, "TF_QWEN_PDL", "1")) tok_s *= 1.10;
            if (hasOverride(ovs, "TF_GLM_PDL", "1")) tok_s *= 1.01;
            return .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = base_logits_hash, .median_tok_s = tok_s, .p95_ms = 1000.0 / tok_s };
        }
    };
    var dummy: u8 = 0;
    const subset = [_]tune_catalog.Knob{
        tune_catalog.find("TF_CUDA_SCHED").?,
        tune_catalog.find("TF_QWEN_PDL").?,
        tune_catalog.find("TF_GLM_PDL").?,
        tune_catalog.find("TF_GLM_VISION_FUSED").?,
    };
    var res = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = &dummy, .measureFn = Ctx.measure }, .{ .knobs = &subset, .min_gain_pct = 2.0 });
    defer res.deinit(std.testing.allocator);

    try std.testing.expect(res.exact_verified);
    try std.testing.expect(!res.budget_exhausted);
    try std.testing.expectEqual(@as(usize, 2), res.overrides.len);
    try std.testing.expect(hasOverride(res.overrides, "TF_CUDA_SCHED", "spin"));
    try std.testing.expect(hasOverride(res.overrides, "TF_QWEN_PDL", "1"));
    try std.testing.expectApproxEqAbs(@as(f64, 23.2), res.median_gain_pct, 0.05);
    try std.testing.expectEqual(tune_runner.RejectionReason.insufficient_gain, findTrial(res.trials, "TF_GLM_PDL", "1").?.reason);
    try std.testing.expectEqual(tune_runner.RejectionReason.order_affecting_blocked, findTrial(res.trials, "TF_GLM_VISION_FUSED", "0").?.reason);

    var prof = try res.toProfile(std.testing.allocator, std.testing.io, "sm120-dev0", "qwen35-27b", "1.4.0");
    defer prof.deinit(std.testing.allocator);
    try tune_profile.verifyProfile(prof, true);

    // Deterministic budget exhaustion check
    const Clock = struct {
        ns: i128 = 0,
        fn now(raw: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cur = self.ns;
            self.ns += 2 * std.time.ns_per_s;
            return cur;
        }
    };
    var clk: Clock = .{};
    var res_b = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = &dummy, .measureFn = Ctx.measure }, .{
        .knobs = &subset,
        .budget_seconds = 1.0,
        .now_ns_ctx = &clk,
        .nowNsFn = Clock.now,
    });
    defer res_b.deinit(std.testing.allocator);
    try std.testing.expect(res_b.budget_exhausted);
}

test "order-affecting opt-in marks profile non-exact and fails exact verification" {
    const Ctx = struct {
        fn measure(_: *anyopaque, ovs: []const tune_profile.Override) anyerror!tune_runner.ProbeResult {
            const s: f64 = if (hasOverride(ovs, "TF_GLM_VISION_FUSED", "1")) 120.0 else 100.0;
            return .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = base_logits_hash, .median_tok_s = s, .p95_ms = 8.0 };
        }
    };
    var dummy: u8 = 0;
    const subset = [_]tune_catalog.Knob{tune_catalog.find("TF_GLM_VISION_FUSED").?};
    var res = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = &dummy, .measureFn = Ctx.measure }, .{
        .knobs = &subset,
        .allow_order_affecting = true,
    });
    defer res.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 1), res.overrides.len);
    try std.testing.expect(!res.exact_verified);
    var prof = try res.toProfile(std.testing.allocator, std.testing.io, "sm120-dev0", "glm-53", "1.4.0");
    defer prof.deinit(std.testing.allocator);
    try std.testing.expectError(error.NotExactVerified, tune_profile.verifyProfile(prof, true));
}

test "user environment variables always take precedence over tuned profile values" {
    const a = std.testing.allocator;
    const prof_ovs = [_]tune_profile.Override{
        .{ .name = "TF_CUDA_SCHED", .value = "spin" },
        .{ .name = "TF_QWEN_PDL", .value = "1" },
    };
    const prof: tune_profile.Profile = .{
        .device_fingerprint = "sm120-dev0",
        .checkpoint_id = "qwen35-27b",
        .binary_version = "1.4.0",
        .baseline_logit_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        .exact_verified = true,
        .overrides = &prof_ovs,
        .median_gain_pct = 9.5,
        .measured_at_utc = "2026-12-06T12:00:00Z",
    };

    try std.testing.expectEqualStrings("yield", tune_profile.effectiveValue(prof, "TF_CUDA_SCHED", "yield").?);
    try std.testing.expectEqualStrings("spin", tune_profile.effectiveValue(prof, "TF_CUDA_SCHED", null).?);
    try std.testing.expect(tune_profile.effectiveValue(prof, "TF_GLM_GRAPHS", null) == null);

    const user_ovs = [_]tune_profile.Override{.{ .name = "TF_CUDA_SCHED", .value = "blocking" }};
    const merged = try tune_profile.resolveOverrides(a, prof, &user_ovs);
    defer a.free(merged);
    try std.testing.expectEqual(@as(usize, 2), merged.len);
    try std.testing.expect(hasOverride(merged, "TF_CUDA_SCHED", "blocking"));
    try std.testing.expect(hasOverride(merged, "TF_QWEN_PDL", "1"));

    // Unverified profile must never apply overrides
    var unverified = prof;
    unverified.exact_verified = false;
    try std.testing.expect(tune_profile.effectiveValue(unverified, "TF_CUDA_SCHED", null) == null);
    try std.testing.expectEqualStrings("yield", tune_profile.effectiveValue(unverified, "TF_CUDA_SCHED", "yield").?);
    const merged_unv = try tune_profile.resolveOverrides(a, unverified, &user_ovs);
    defer a.free(merged_unv);
    try std.testing.expectEqual(@as(usize, 1), merged_unv.len);
    try std.testing.expect(hasOverride(merged_unv, "TF_CUDA_SCHED", "blocking"));
}

test "atomic save/reload, path-traversal refusal, and malformed JSON refusal" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const ovs = [_]tune_profile.Override{
        .{ .name = "TF_CUDA_SCHED", .value = "spin" },
        .{ .name = "TF_LOAD_PREFETCH", .value = "4" },
    };
    const saved: tune_profile.Profile = .{
        .device_fingerprint = "apple-m4-max_0",
        .checkpoint_id = "qwen3.5-27b-q4",
        .binary_version = "1.4.0",
        .baseline_logit_sha256 = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        .exact_verified = true,
        .overrides = &ovs,
        .median_gain_pct = 8.25,
        .measured_at_utc = "2026-12-06T12:34:56Z",
    };

    try tune_profile.save(a, io, home, saved);
    var loaded = try tune_profile.load(a, io, home, saved.device_fingerprint, saved.checkpoint_id);
    defer loaded.deinit(a);
    try std.testing.expectEqual(saved.schema_version, loaded.schema_version);
    try std.testing.expectEqualStrings(saved.device_fingerprint, loaded.device_fingerprint);
    try std.testing.expectEqualStrings(saved.checkpoint_id, loaded.checkpoint_id);
    try std.testing.expectEqualStrings(saved.baseline_logit_sha256, loaded.baseline_logit_sha256);
    try std.testing.expectEqual(saved.exact_verified, loaded.exact_verified);
    try std.testing.expectApproxEqAbs(saved.median_gain_pct, loaded.median_gain_pct, 1e-6);
    try std.testing.expectEqual(@as(usize, 2), loaded.overrides.len);
    try tune_profile.verifyProfile(loaded, true);

    try std.testing.expect(try tune_profile.remove(a, io, home, saved.device_fingerprint, saved.checkpoint_id));
    try std.testing.expect(!(try tune_profile.remove(a, io, home, saved.device_fingerprint, saved.checkpoint_id)));

    // Path traversal, separator, and null-byte refusals
    const bad_segments = [_][]const u8{ "", ".", "..", "../etc", "a..b", "a/b", "a\\b", ".hidden", "bad\x00seg", "has space" };
    for (bad_segments) |seg| {
        try std.testing.expect(!tune_profile.isSafeSegment(seg));
        try std.testing.expectError(error.InvalidPathSegment, tune_profile.profilePath(a, home, seg, "ckpt"));
        try std.testing.expectError(error.InvalidPathSegment, tune_profile.profilePath(a, home, "dev0", seg));
    }

    // Malformed JSON and schema refusal cases
    try std.testing.expectError(error.MalformedJson, tune_profile.parseJson(a, "{not json"));
    try std.testing.expectError(error.MalformedJson, tune_profile.parseJson(a, "[]"));
    const wrong_ver =
        \\{"schema_version":2,"device_fingerprint":"d0","checkpoint_id":"c0","binary_version":"1.4.0","baseline_logit_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","exact_verified":true,"overrides":[],"median_gain_pct":0,"measured_at_utc":"2026-12-06T00:00:00Z"}
    ;
    try std.testing.expectError(error.UnsupportedSchemaVersion, tune_profile.parseJson(a, wrong_ver));
    const bad_hash =
        \\{"schema_version":1,"device_fingerprint":"d0","checkpoint_id":"c0","binary_version":"1.4.0","baseline_logit_sha256":"short","exact_verified":true,"overrides":[],"median_gain_pct":0,"measured_at_utc":"2026-12-06T00:00:00Z"}
    ;
    try std.testing.expectError(error.InvalidBaselineHash, tune_profile.parseJson(a, bad_hash));
    const dup_ov =
        \\{"schema_version":1,"device_fingerprint":"d0","checkpoint_id":"c0","binary_version":"1.4.0","baseline_logit_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","exact_verified":true,"overrides":[{"name":"TF_QWEN_PDL","value":"1"},{"name":"TF_QWEN_PDL","value":"0"}],"median_gain_pct":0,"measured_at_utc":"2026-12-06T00:00:00Z"}
    ;
    try std.testing.expectError(error.DuplicateOverride, tune_profile.parseJson(a, dup_ov));
}

/// Probe whose kept TF_QWEN_PDL=1 measures +10% and exact until call `fail_on` with exactly that setting, which drifts.
const LaterDrift = struct {
    fail_on: usize,
    flip_tokens: bool,
    /// The drifting call also reports an unusable rate (0 tok/s).
    invalid_rate: bool = false,
    calls: usize = 0,
    fn measure(raw: *anyopaque, ovs: []const tune_profile.Override) anyerror!tune_runner.ProbeResult {
        const self: *@This() = @ptrCast(@alignCast(raw));
        var res: tune_runner.ProbeResult = .{ .tokens_sha256 = base_tokens_hash, .logits_sha256 = base_logits_hash, .median_tok_s = 100.0, .p95_ms = 10.0 };
        if (!hasOverride(ovs, "TF_QWEN_PDL", "1")) return res;
        res.median_tok_s = 110.0;
        if (ovs.len != 1) return res;
        self.calls += 1;
        if (self.calls == self.fail_on) {
            if (self.flip_tokens) res.tokens_sha256[3] ^= 0x10 else res.logits_sha256[30] ^= 0x01;
            if (self.invalid_rate) res.median_tok_s = 0.0;
        }
        return res;
    }
};

const later_knobs = [_]tune_catalog.Knob{
    .{ .name = "TF_QWEN_PDL", .exactness = .order_preserving, .backend = .cuda, .candidates = &.{"1"}, .summary = "test" },
    .{ .name = "TF_GLM_PDL", .exactness = .order_preserving, .backend = .cuda, .candidates = &.{"1"}, .summary = "test" },
};

fn expectSweepInvalidated(ctx: *LaterDrift, reason: tune_runner.RejectionReason) !void {
    var res = try tune_runner.runSweep(std.testing.allocator, std.testing.io, .{ .ctx = ctx, .measureFn = LaterDrift.measure }, .{ .knobs = &later_knobs });
    defer res.deinit(std.testing.allocator);
    try std.testing.expectEqual(ctx.fail_on, ctx.calls);
    try std.testing.expectEqual(@as(usize, 0), res.overrides.len);
    try std.testing.expect(!res.exact_verified);
    try std.testing.expectEqual(@as(f64, 100.0), res.final_tok_s);
    try std.testing.expectEqual(@as(f64, 0.0), res.median_gain_pct);
    for (res.trials) |tr| try std.testing.expect(!tr.accepted);
    try std.testing.expectEqual(tune_runner.RejectionReason.none, findTrial(res.trials, "TF_QWEN_PDL", "1").?.reason);
    try std.testing.expectEqual(reason, findTrial(res.trials, "TF_GLM_PDL", "1").?.reason);
    var prof = try res.toProfile(std.testing.allocator, std.testing.io, "sm120-dev0", "qwen35-27b", "1.4.0");
    defer prof.deinit(std.testing.allocator);
    try std.testing.expectError(error.NotExactVerified, tune_profile.verifyProfile(prof, true));
}

test "a kept setting whose next A1 fails the token hash invalidates the sweep" {
    // calls 1-2: TF_QWEN_PDL's own B1/B2; call 3: TF_GLM_PDL's A1, right after TF_QWEN_PDL was kept.
    var ctx: LaterDrift = .{ .fail_on = 3, .flip_tokens = true };
    try expectSweepInvalidated(&ctx, .token_mismatch);
}

test "a kept setting whose later A2 fails the logit hash invalidates the sweep" {
    // call 3 (A1) passes; call 4: TF_GLM_PDL's A2, after both of its B passes.
    var ctx: LaterDrift = .{ .fail_on = 4, .flip_tokens = false };
    try expectSweepInvalidated(&ctx, .logit_hash_mismatch);
}

test "a kept setting whose next A1 fails the hash with an unusable rate still invalidates the sweep" {
    // call 3: TF_GLM_PDL's A1 drifts and reports 0 tok/s; the hash failure must win over the invalid metric.
    var ctx: LaterDrift = .{ .fail_on = 3, .flip_tokens = true, .invalid_rate = true };
    try expectSweepInvalidated(&ctx, .token_mismatch);
}

test "a kept setting whose later A2 fails the hash with an unusable rate still invalidates the sweep" {
    var ctx: LaterDrift = .{ .fail_on = 4, .flip_tokens = false, .invalid_rate = true };
    try expectSweepInvalidated(&ctx, .logit_hash_mismatch);
}

test {
    _ = @import("tune_select.zig");
}
