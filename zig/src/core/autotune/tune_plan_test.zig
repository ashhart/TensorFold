//! Tune parsing refusals, deterministic telemetry and public startup summaries.

const std = @import("std");
const t = std.testing;
const plan = @import("tune_plan.zig");
const fx = @import("autotune_test.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const idle = @import("idle_scheduler_test.zig");
const a = t.allocator;
const model = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const target = [_][]const u8{ "--model-sha", model, "--workload", "mixed" };

test "tune explicit target exact verification dry run inspection and reset contracts" {
    const run = try plan.parse(&(target ++ [_][]const u8{
        "--verify", "exact", "--trials", "64", "--budget-ms", "100", "--trial-us", "250", "--cooldown-ms", "2",
    }));
    try t.expect(run.executesTrials());
    try t.expectEqual(@as(u32, 64), run.budget.max_trials);
    try t.expectEqual(@as(u64, 100_000_000), run.budget.wall_ns);
    try t.expectEqual(@as(u64, 250_000), run.budget.trial_ns);
    try t.expectEqual(@as(u64, 2_000_000), run.budget.cooldown_ns);
    const dry = try plan.parse(&(target ++ [_][]const u8{"--dry-run"}));
    try t.expect(dry.dry_run and !dry.executesTrials());
    const inspect = try plan.parse(&(target ++ [_][]const u8{"--inspect"}));
    const reset = try plan.parse(&(target ++ [_][]const u8{"--reset"}));
    try t.expect(inspect.action == .inspect and !inspect.executesTrials());
    try t.expect(reset.action == .reset and !reset.executesTrials());
    var key = try fx.storeKey();
    @memcpy(&key.model, model);
    try t.expect(run.matches(key));
    key.model[0] = 'f';
    try t.expect(!run.matches(key));
    for ([_][]const u8{ "code", "json", "prose", "mixed" }) |workload| {
        _ = try plan.parse(&.{ "--model-sha", model, "--workload", workload });
    }
}

test "tune refuses absent malformed duplicate conflicting and approximate arguments" {
    try t.expectError(error.MissingTarget, plan.parse(&.{}));
    try t.expectError(error.MissingTarget, plan.parse(&.{ "--model-sha", model }));
    try t.expectError(error.MissingValue, plan.parse(&.{"--workload"}));
    try t.expectError(error.BadWorkload, plan.parse(&.{ "--model-sha", model, "--workload", "unknown" }));
    try t.expectError(error.BadModel, plan.parse(&.{ "--model-sha", "../bad", "--workload", "code" }));
    try t.expectError(error.UnknownArgument, plan.parse(&(target ++ [_][]const u8{"--fast"})));
    try t.expectError(error.BadVerify, plan.parse(&(target ++ [_][]const u8{ "--verify", "approximate" })));
    try t.expectError(error.DuplicateArgument, plan.parse(&(target ++ [_][]const u8{ "--workload", "mixed" })));
    try t.expectError(error.Conflict, plan.parse(&(target ++ [_][]const u8{ "--inspect", "--reset" })));
    try t.expectError(error.Conflict, plan.parse(&(target ++ [_][]const u8{ "--inspect", "--dry-run" })));
    try t.expectError(error.Conflict, plan.parse(&(target ++ [_][]const u8{ "--reset", "--trials", "1" })));
    for ([_][]const u8{ "--trials", "--budget-ms", "--trial-us", "--cooldown-ms" }) |flag| {
        for ([_][]const u8{ "0", "-1", "+1", " 1", "1 ", "1.5", "", "18446744073709551615", "18446744073709551616" }) |value| {
            try t.expectError(error.BadBudget, plan.parse(&(target ++ [_][]const u8{ flag, value })));
        }
    }
    try t.expectError(error.BadBudget, plan.parse(&(target ++ [_][]const u8{ "--trials", "4097" })));
    try t.expectError(error.BadBudget, plan.parse(&(target ++ [_][]const u8{ "--trial-us", "1001" })));
    try t.expectError(error.BadBudget, plan.parse(&(target ++ [_][]const u8{ "--budget-ms", "60001" })));
    var invalid = try plan.parse(&target);
    invalid.budget.max_trials = 0;
    try t.expect(!invalid.executesTrials());
}

test "status JSON and banner snapshot carry only verified speedups and the exact seal" {
    const receipt = try gate.seal(&fx.ref_tokens, .fromFloats(&fx.ref_logits));
    const digest = receipt.seal();
    var snapshot: plan.Snapshot = .{
        .state = .idle,
        .active_requests = 0,
        .counts = .{ .tested = 3, .blacklisted = 1, .promoted = 1 },
        .winner = .{ .id = try fx.fast150.id(), .gain_bps = 150, .verified = true, .reference = digest, .candidate = digest },
    };
    var buf: [512]u8 = undefined;
    var expected_buf: [512]u8 = undefined;
    const expected = try std.fmt.bufPrint(
        &expected_buf,
        "{{\"state\":\"idle\",\"active_requests\":0,\"verified_speedup_percent\":1.50," ++
            "\"candidates_tested\":3,\"candidates_blacklisted\":1,\"candidates_promoted\":1," ++
            "\"exactness_seal_sha256\":\"{s}\"}}",
        .{&std.fmt.bytesToHex(digest, .lower)},
    );
    try t.expectEqualStrings(expected, try snapshot.json(&buf));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, expected, .{});
    defer parsed.deinit();
    try t.expectEqualStrings(&std.fmt.bytesToHex(digest, .lower), parsed.value.object.get("exactness_seal_sha256").?.string);
    const banner = try snapshot.banner(&buf);
    try t.expect(std.mem.startsWith(u8, banner, "TF Autopilot: measured latency speedup 1.50% | SHA-256 exact seal "));
    try t.expect(std.mem.endsWith(u8, banner, &std.fmt.bytesToHex(digest, .lower)));
    snapshot.winner.?.candidate[0] ^= 1;
    try t.expectEqualStrings("TF Autopilot: idle | no verified speedup", try snapshot.banner(&buf));
    try t.expect(std.mem.endsWith(u8, try snapshot.json(&buf), "\"exactness_seal_sha256\":null}"));
    var tiny: [4]u8 = undefined;
    try t.expectError(error.NoSpaceLeft, snapshot.json(&tiny));
    try t.expectError(error.NoSpaceLeft, snapshot.banner(&tiny));
}

test "status snapshots reflect active yielding cooldown and persisted verified winners" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: idle.Fake = .{};
    var s = try f.scheduler(&p, &.{fx.fast150});
    try f.signals.requestBegin();
    _ = try s.tick();
    var buf: [512]u8 = undefined;
    try t.expectEqualStrings(
        "{\"state\":\"active\",\"active_requests\":1,\"verified_speedup_percent\":0.00," ++
            "\"candidates_tested\":0,\"candidates_blacklisted\":0,\"candidates_promoted\":0,\"exactness_seal_sha256\":null}",
        try plan.Snapshot.capture(&s).json(&buf),
    );
    try f.signals.requestEnd();
    f.time = s.ready_at;
    _ = try s.tick();
    try f.signals.requestBegin();
    _ = try s.tick();
    try t.expectEqual(.yielding, plan.Snapshot.capture(&s).state);
    try f.signals.requestEnd();
    f.signals.thermal_blocked.store(true, .release);
    _ = try s.tick();
    try t.expectEqual(.cooldown, plan.Snapshot.capture(&s).state);
    f.signals.thermal_blocked.store(false, .release);
    try idle.drive(&s, &f);
    try t.expectEqual(.completed, plan.Snapshot.capture(&s).state);
    try t.expect(std.mem.indexOf(u8, try plan.Snapshot.capture(&s).json(&buf), "\"verified_speedup_percent\":1.50") != null);
}
