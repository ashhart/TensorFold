//! Host tests for the corpus search: hard token and logit gates, the 3% floor, ranking and the final confirmation.

const std = @import("std");
const sys = @import("sys");
const tune_catalog = sys.tune_catalog;
const driver = @import("tune_driver.zig");
const recipe = @import("tune_recipe.zig");
const registry = @import("tune_registry.zig");
const runner = @import("tune_runner.zig");
const sample_fp = @import("tune_registry_test.zig").sample_fp;

const a = std.testing.allocator;
const io = std.testing.io;
const target: registry.Target = .{ .backend = .cuda, .sm = 120, .model_type = "qwen3_5" };

/// One setting's effect on the fake engine: a speed factor, and whether it changes a token or a logit byte.
const Rule = struct { name: []const u8, value: []const u8, factor: f64 = 1.0, token_flip: bool = false, logit_flip: bool = false };

/// A deterministic engine: 6 tokens a prompt at 100 tok/s unless a rule's setting is active.
const Fake = struct {
    rules: []const Rule = &.{},
    active: []const driver.Override = &.{},
    tokens: [6]u32 = undefined,
    begins: usize = 0,
    /// The second baseline differs in one token: an engine that is not deterministic at all.
    nondeterministic: bool = false,
    /// Active rules lose their speed from this begin on (thermal drift during the confirmation).
    drift_from: ?usize = null,
    /// The defaults themselves change a token from this begin on.
    defaults_break_from: ?usize = null,
    ends: usize = 0,
    /// This end and every later one fail: a child that outlived its termination.
    stuck_at: ?usize = null,

    fn harness(f: *Fake) driver.Harness {
        return .{ .ctx = f, .evidence = .full_logits, .beginFn = begin, .runFn = run, .endFn = end };
    }
    fn begin(raw: *anyopaque, ovs: []const driver.Override) anyerror!void {
        const f: *Fake = @ptrCast(@alignCast(raw));
        f.begins += 1;
        f.active = ovs;
    }
    fn end(raw: *anyopaque) anyerror!void {
        const f: *Fake = @ptrCast(@alignCast(raw));
        f.active = &.{};
        f.ends += 1;
        if (f.stuck_at) |at| if (f.ends >= at) return error.ChildNotReaped;
    }
    fn on(f: *const Fake, r: Rule) bool {
        for (f.active) |ov| if (std.mem.eql(u8, ov.name, r.name) and std.mem.eql(u8, ov.value, r.value)) return true;
        return false;
    }
    fn run(raw: *anyopaque, index: usize, prompt: []const u8, max_tokens: u32) anyerror!driver.PromptRun {
        const f: *Fake = @ptrCast(@alignCast(raw));
        try std.testing.expect(prompt.len > 0 and max_tokens > 0);
        for (&f.tokens, 0..) |*t, j| t.* = @intCast(index * 100 + j);
        var logits: [32]u8 = @splat(@intCast(index));
        var factor: f64 = 1.0;
        for (f.rules) |r| if (f.on(r)) {
            if (f.drift_from == null or f.begins < f.drift_from.?) factor *= r.factor;
            if (r.token_flip and index == 3) f.tokens[2] ^= 1;
            if (r.logit_flip and index == 5) logits[31] ^= 0x01;
        };
        if (f.nondeterministic and f.begins == 2 and index == 0) f.tokens[0] += 1;
        if (f.defaults_break_from) |from| if (f.begins >= from and f.active.len == 0 and index == 1) {
            f.tokens[1] += 7;
        };
        const ns: f64 = 60.0 * std.time.ns_per_ms / factor;
        return .{ .tokens = &f.tokens, .logits_sha256 = logits, .decode_ns = @intFromFloat(ns), .ttft_ns = 20 * std.time.ns_per_ms };
    }
};

fn knob(comptime name: []const u8, comptime values: []const []const u8) tune_catalog.Knob {
    var k = tune_catalog.find(name).?;
    k.candidates = values;
    return k;
}

fn options(knobs: []const tune_catalog.Knob) driver.Options {
    return .{ .target = target, .fingerprint = sample_fp, .created_utc = "2026-12-13T12:00:00Z", .knobs = knobs };
}

fn trial(res: runner.SweepResult, name: []const u8, value: []const u8) runner.TrialRecord {
    for (res.trials) |t| if (std.mem.eql(u8, t.knob_name, name) and std.mem.eql(u8, t.candidate_value, value)) return t;
    unreachable;
}

test "tune driver: a 10% exact win becomes a verified, sealed recipe with its receipt" {
    var fake: Fake = .{ .rules = &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.10 }} };
    const knobs = [_]tune_catalog.Knob{knob("TF_QWEN_DECODE_W2", &.{"1"})};
    var out = try driver.tune(a, io, fake.harness(), options(&knobs));
    defer out.deinit(a);
    try std.testing.expectEqual(driver.Verdict.winner, out.verdict);
    const body = out.body.?;
    try std.testing.expectEqual(@as(usize, 1), body.overrides.len);
    try std.testing.expectEqualStrings("TF_QWEN_DECODE_W2", body.overrides[0].name);
    try std.testing.expectEqual(@as(u32, driver.builtin_corpus.prompts.len), body.receipt.prompts);
    try std.testing.expectEqual(recipe.Evidence.full_logits, body.receipt.logit_evidence);
    try std.testing.expectApproxEqRel(@as(f64, 10.0), body.receipt.gain_pct, 1e-6);
    try std.testing.expectApproxEqRel(@as(f64, 20.0), body.receipt.baseline_ttft_ms, 1e-9);
    const corpus = std.fmt.bytesToHex(driver.corpusSha256(driver.builtin_corpus), .lower);
    try std.testing.expectEqualStrings(&corpus, body.receipt.corpus_sha256);
    try recipe.verify(body, sample_fp, target);
    const encoded = try recipe.encode(a, body);
    defer a.free(encoded);
    var d = try recipe.decode(a, encoded);
    defer d.deinit();
    try recipe.verify(d.body(), sample_fp, target);
    // two baselines, the sweep's own baseline, four measurements for the one trial, four for the confirmation
    try std.testing.expectEqual(@as(usize, 11), fake.begins);
}

test "tune driver: one changed token id is a hard rejection even at +50%" {
    var fake: Fake = .{ .rules = &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.5, .token_flip = true }} };
    const knobs = [_]tune_catalog.Knob{knob("TF_QWEN_DECODE_W2", &.{"1"})};
    var out = try driver.tune(a, io, fake.harness(), options(&knobs));
    defer out.deinit(a);
    try std.testing.expectEqual(driver.Verdict.no_gain, out.verdict);
    try std.testing.expect(out.body == null);
    const t = trial(out.sweep.?, "TF_QWEN_DECODE_W2", "1");
    try std.testing.expect(!t.accepted);
    try std.testing.expectEqual(runner.RejectionReason.token_mismatch, t.reason);
}

test "tune driver: one changed logit bit is a hard rejection even at +50% with identical tokens" {
    var fake: Fake = .{ .rules = &.{.{ .name = "TF_QWEN_PROMPT_COOP", .value = "1", .factor = 1.5, .logit_flip = true }} };
    const knobs = [_]tune_catalog.Knob{knob("TF_QWEN_PROMPT_COOP", &.{"1"})};
    var out = try driver.tune(a, io, fake.harness(), options(&knobs));
    defer out.deinit(a);
    try std.testing.expectEqual(driver.Verdict.no_gain, out.verdict);
    try std.testing.expectEqual(runner.RejectionReason.logit_hash_mismatch, trial(out.sweep.?, "TF_QWEN_PROMPT_COOP", "1").reason);
}

test "tune driver: gains under the 3% floor never replace the defaults, and a lower floor is refused" {
    var small: Fake = .{ .rules = &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.02 }} };
    const knobs = [_]tune_catalog.Knob{knob("TF_QWEN_DECODE_W2", &.{"1"})};
    var out = try driver.tune(a, io, small.harness(), options(&knobs));
    defer out.deinit(a);
    try std.testing.expectEqual(driver.Verdict.no_gain, out.verdict);
    try std.testing.expectEqual(runner.RejectionReason.insufficient_gain, out.sweep.?.trials[0].reason);
    var enough: Fake = .{ .rules = &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.035 }} };
    var won = try driver.tune(a, io, enough.harness(), options(&knobs));
    defer won.deinit(a);
    try std.testing.expectEqual(driver.Verdict.winner, won.verdict);
    var low = options(&knobs);
    low.min_gain_pct = 2.0;
    try std.testing.expectError(error.GainBelowFloor, driver.tune(a, io, small.harness(), low));
    low.min_gain_pct = std.math.nan(f64);
    try std.testing.expectError(error.GainBelowFloor, driver.tune(a, io, small.harness(), low));
}

test "tune driver: the fastest exact value wins, slower and inexact ones lose, and winners across knobs combine" {
    var fake: Fake = .{ .rules = &.{
        .{ .name = "TF_QWEN_PDL", .value = "0", .factor = 1.05 },
        .{ .name = "TF_QWEN_PDL", .value = "1", .factor = 1.12 },
        .{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.30, .token_flip = true },
        .{ .name = "TF_QWEN_INT8_TILES", .value = "1", .factor = 1.06 },
    } };
    const knobs = [_]tune_catalog.Knob{
        knob("TF_QWEN_PDL", &.{ "0", "1" }),
        knob("TF_QWEN_DECODE_W2", &.{"1"}),
        knob("TF_QWEN_INT8_TILES", &.{"1"}),
    };
    var out = try driver.tune(a, io, fake.harness(), options(&knobs));
    defer out.deinit(a);
    try std.testing.expectEqual(driver.Verdict.winner, out.verdict);
    const ovs = out.body.?.overrides;
    try std.testing.expectEqual(@as(usize, 2), ovs.len);
    try std.testing.expectEqualStrings("TF_QWEN_PDL", ovs[0].name);
    try std.testing.expectEqualStrings("1", ovs[0].value);
    try std.testing.expectEqualStrings("TF_QWEN_INT8_TILES", ovs[1].name);
    const sweep = out.sweep.?;
    try std.testing.expect(trial(sweep, "TF_QWEN_PDL", "1").accepted);
    try std.testing.expect(!trial(sweep, "TF_QWEN_PDL", "0").accepted);
    try std.testing.expectEqual(runner.RejectionReason.token_mismatch, trial(sweep, "TF_QWEN_DECODE_W2", "1").reason);
    try std.testing.expectApproxEqRel(@as(f64, 1.12 * 1.06 * 100.0 - 100.0), out.body.?.receipt.gain_pct, 1e-6);
}

test "tune driver: a baseline that is not reproducible stops the search before any trial" {
    var fake: Fake = .{ .nondeterministic = true, .rules = &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.2 }} };
    const knobs = [_]tune_catalog.Knob{knob("TF_QWEN_DECODE_W2", &.{"1"})};
    try std.testing.expectError(error.NondeterministicBaseline, driver.tune(a, io, fake.harness(), options(&knobs)));
    try std.testing.expectEqual(@as(usize, 2), fake.begins);
}

test "tune driver: the confirmation catches a win that drifted away or defaults that stopped reproducing" {
    const knobs = [_]tune_catalog.Knob{knob("TF_QWEN_DECODE_W2", &.{"1"})};
    var drift: Fake = .{ .drift_from = 8, .rules = &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.2 }} };
    var slow = try driver.tune(a, io, drift.harness(), options(&knobs));
    defer slow.deinit(a);
    try std.testing.expectEqual(driver.Verdict.confirm_below_gain, slow.verdict);
    try std.testing.expect(slow.body == null);
    var broken: Fake = .{ .defaults_break_from = 8, .rules = &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.2 }} };
    var mismatch = try driver.tune(a, io, broken.harness(), options(&knobs));
    defer mismatch.deinit(a);
    try std.testing.expectEqual(driver.Verdict.confirm_mismatch, mismatch.verdict);
    try std.testing.expect(mismatch.body == null);
}

test "tune driver: nothing eligible means no trial, and an inexact knob cannot be injected" {
    var fake: Fake = .{};
    var none = try driver.tune(a, io, fake.harness(), .{
        .target = .{ .backend = .hip, .model_type = "no_such_family" },
        .fingerprint = sample_fp,
        .created_utc = "2026-12-13T12:00:00Z",
    });
    defer none.deinit(a);
    try std.testing.expect(none.verdict == .no_candidates or none.verdict == .no_gain);
    const lossy = [_]tune_catalog.Knob{tune_catalog.find("TF_ANE_COLUMNS").?};
    try std.testing.expectError(error.NotExactKnob, driver.tune(a, io, fake.harness(), options(&lossy)));
    const empty: driver.Corpus = .{ .prompts = &.{}, .max_tokens = 8 };
    var bad = options(&.{});
    bad.corpus = empty;
    try std.testing.expectError(error.InvalidConfig, driver.tune(a, io, fake.harness(), bad));
}

test "tune driver: the corpus hash covers every prompt byte, boundary and the token limit" {
    const base = driver.corpusSha256(driver.builtin_corpus);
    try std.testing.expectEqualSlices(u8, &base, &driver.corpusSha256(driver.builtin_corpus));
    const split: driver.Corpus = .{ .prompts = &.{ "ab", "c" }, .max_tokens = 8 };
    const joined: driver.Corpus = .{ .prompts = &.{ "a", "bc" }, .max_tokens = 8 };
    const longer: driver.Corpus = .{ .prompts = &.{ "ab", "c" }, .max_tokens = 9 };
    try std.testing.expect(!std.mem.eql(u8, &driver.corpusSha256(split), &driver.corpusSha256(joined)));
    try std.testing.expect(!std.mem.eql(u8, &driver.corpusSha256(split), &driver.corpusSha256(longer)));
}

test "tune driver: a failed child teardown anywhere stops the run: no later begin, trial or recipe" {
    const rules = [_]Rule{.{ .name = "TF_QWEN_DECODE_W2", .value = "1", .factor = 1.10 }};
    const knobs = [_]tune_catalog.Knob{knob("TF_QWEN_DECODE_W2", &.{"1"})};
    var clean: Fake = .{ .rules = &rules };
    var won = try driver.tune(a, io, clean.harness(), options(&knobs));
    won.deinit(a);
    const total = clean.begins;
    try std.testing.expect(total >= 7 and clean.ends == total);
    // each teardown in turn fails: a baseline's, a sweep trial's and the final confirmation's last one
    for (1..total + 1) |at| {
        var fake: Fake = .{ .rules = &rules, .stuck_at = at };
        try std.testing.expectError(error.ChildTeardownFailed, driver.tune(a, io, fake.harness(), options(&knobs)));
        try std.testing.expectEqual(at, fake.begins);
        try std.testing.expectEqual(at, fake.ends);
    }
}

test "tune driver: a teardown failure outranks the measurement's error, and the probe stays latched" {
    var fake: Fake = .{ .stuck_at = 1 };
    var cp: driver.CorpusProbe = .{ .harness = fake.harness(), .corpus = .{ .prompts = &.{""}, .max_tokens = 4 } };
    const probe = cp.probe();
    try std.testing.expectError(error.ChildTeardownFailed, probe.measure(&.{}));
    try std.testing.expect(cp.stuck);
    try std.testing.expectError(error.ChildTeardownFailed, probe.measure(&.{}));
    try std.testing.expectEqual(@as(usize, 1), fake.begins);
    try std.testing.expectEqual(@as(usize, 1), cp.measurements);
}
