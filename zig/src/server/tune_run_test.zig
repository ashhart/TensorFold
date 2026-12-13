//! Host tests for `tensorfold tune --run`'s arguments and its serve child's command line and environment.
const std = @import("std");
const run = @import("tune_run.zig");
const serve = @import("tune_serve.zig");

const a = std.testing.allocator;

test "tune run: arguments parse, and a gain floor under 3% or an unknown option is refused" {
    var why: []const u8 = "";
    const o = run.parseArgs(&.{ "--run", "org/Model", "--device", "1", "--min-gain", "5", "--budget", "600", "--dry-run", "--json" }, &why).?;
    try std.testing.expectEqualStrings("org/Model", o.model);
    try std.testing.expectEqual(@as(?u32, 1), o.device);
    try std.testing.expectEqual(@as(f64, 5), o.min_gain_pct);
    try std.testing.expectEqual(@as(f64, 600), o.budget_seconds);
    try std.testing.expect(o.dry_run and o.json);
    try std.testing.expect(run.wanted(&.{ "--json", "--run", "m" }));
    try std.testing.expect(!run.wanted(&.{"--catalog"}));
    const refused = [_][]const []const u8{
        &.{ "--run", "m", "--min-gain", "2.5" },
        &.{ "--run", "m", "--min-gain", "nan" },
        &.{ "--run", "m", "--device", "-1" },
        &.{ "--run", "m", "--startup-timeout", "0" },
        &.{ "--run", "m", "--frobnicate", "1" },
        &.{ "--run", "m", "--device" },
        &.{"--dry-run"},
    };
    for (refused) |args| {
        try std.testing.expect(run.parseArgs(args, &why) == null);
        try std.testing.expect(why.len > 0);
    }
}

test "tune run: the serve child serves alone, without a recipe, prompt reuse or snapshots" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const args = try serve.argv(arena.allocator(), .{ .exe = "/bin/tf", .dir = "/models/q", .backend = "cuda", .max_tokens = 128, .device = 1, .drafter = "none" });
    const joined = try std.mem.join(arena.allocator(), " ", args);
    for ([_][]const u8{ "serve /models/q", "--no-recipe", "--prompt-cache-gib 0", "--max-snapshots 0", "--parallel 1", "--device 1", "--drafter none", "--max-tokens 128", "--port 0" }) |part| {
        try std.testing.expect(std.mem.indexOf(u8, joined, part) != null);
    }
    const plain = try serve.argv(arena.allocator(), .{ .exe = "/bin/tf", .dir = "/m", .backend = "mlx", .max_tokens = 8 });
    const plain_joined = try std.mem.join(arena.allocator(), " ", plain);
    try std.testing.expect(std.mem.indexOf(u8, plain_joined, "--drafter") == null);
}

test "tune run: the child's environment drops every cataloged knob and the recipe switch, then adds the trial's" {
    var parent: std.process.Environ.Map = .init(a);
    defer parent.deinit();
    try parent.put("TF_QWEN_PDL", "0");
    try parent.put("TF_METAL4", "1");
    try parent.put("TF_TUNE_RECIPE", "1");
    try parent.put("TENSORFOLD_API_KEY", "secret");
    try parent.put("PATH", "/usr/bin");
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var base = try serve.childEnviron(arena.allocator(), &parent, &.{});
    try std.testing.expect(base.get("TF_QWEN_PDL") == null and base.get("TF_METAL4") == null);
    try std.testing.expect(base.get("TF_TUNE_RECIPE") == null and base.get("TENSORFOLD_API_KEY") == null);
    try std.testing.expectEqualStrings("/usr/bin", base.get("PATH").?);
    var trial = try serve.childEnviron(arena.allocator(), &parent, &.{.{ .name = "TF_QWEN_DECODE_W2", .value = "1" }});
    try std.testing.expectEqualStrings("1", trial.get("TF_QWEN_DECODE_W2").?);
    try std.testing.expect(trial.get("TF_QWEN_PDL") == null);
}

test "tune run: the summary names every trial with its signed gain, and the JSON names the verdict" {
    const core = @import("core");
    const runner = core.tune_runner;
    const fp: core.tune_fingerprint.Fingerprint = .{ .backend = "cuda", .device = "NVIDIA GeForce RTX 5090", .arch = "sm_120", .memory_tier_gib = 32, .driver = "580.95.05", .engine = "1.4.0", .model_type = "qwen3_5", .model_format = "modelopt", .model_id = "aa" };
    const base: runner.ProbeResult = .{ .tokens_sha256 = @splat(1), .logits_sha256 = @splat(2), .median_tok_s = 100, .p95_ms = 12, .ttft_ms = 40 };
    var trials = [_]runner.TrialRecord{
        .{ .knob_name = "TF_QWEN_PDL", .candidate_value = "1", .accepted = false, .reason = .insufficient_gain, .gain_pct = 1.25, .a1_tok_s = 100, .b1_tok_s = 101, .b2_tok_s = 101, .a2_tok_s = 100 },
        .{ .knob_name = "TF_QWEN_DECODE_W2", .candidate_value = "1", .accepted = false, .reason = .token_mismatch, .gain_pct = -2.5, .a1_tok_s = 100, .b1_tok_s = 97, .b2_tok_s = 98, .a2_tok_s = 100 },
    };
    var none = [_]runner.Override{};
    var out: core.tune_driver.Outcome = .{ .verdict = .no_gain, .baseline = base, .arena = .init(a), .sweep = .{
        .baseline = base,
        .final_tok_s = 100,
        .median_gain_pct = 0,
        .exact_verified = true,
        .budget_exhausted = false,
        .overrides = &none,
        .trials = &trials,
    } };
    defer out.arena.deinit();
    var text: std.Io.Writer.Allocating = .init(a);
    defer text.deinit();
    try run.prose(&text.writer, out, fp, null, false);
    for ([_][]const u8{ "TF_QWEN_PDL=1: rejected (insufficient_gain, +1.25%)", "TF_QWEN_DECODE_W2=1: rejected (token_mismatch, -2.50%)", "no recipe (no_gain)" }) |part| {
        try std.testing.expect(std.mem.indexOf(u8, text.written(), part) != null);
    }
    text.clearRetainingCapacity();
    try run.report(&text.writer, out, fp, null);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, text.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("no_gain", parsed.value.object.get("verdict").?.string);
    try std.testing.expectEqual(@as(usize, 2), parsed.value.object.get("trials").?.array.items.len);
    try std.testing.expect(parsed.value.object.get("recipe").? == .null);
}

test "tune run: after a failed child teardown the serve harness starts no child and keeps failing" {
    var parent: std.process.Environ.Map = .init(a);
    defer parent.deinit();
    const argv = [_][]const u8{"/nonexistent/tensorfold"};
    var s = serve.Serve.init(a, std.testing.io, &parent, &argv, "/nonexistent/tune-runs", 1);
    defer s.deinit();
    s.teardown_failed = true;
    s.problem = "tensorfold tune: serve did not exit after termination; cleanup is incomplete";
    const h = s.harness();
    try std.testing.expectError(error.ChildTeardownFailed, h.beginFn(h.ctx, &.{}));
    try std.testing.expect(s.child == null);
    try std.testing.expectError(error.ChildTeardownFailed, h.endFn(h.ctx));
    try std.testing.expectEqualStrings("tensorfold tune: serve did not exit after termination; cleanup is incomplete", s.problem);
}
