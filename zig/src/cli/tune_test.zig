//! Host tests for `tensorfold tune` CLI argument parsing and subcommand execution.

const std = @import("std");
const tune = @import("tune.zig");
const tune_profile = @import("core").tune_profile;

fn sampleProfile(exact_verified: bool, ovs: []const tune_profile.Override) tune_profile.Profile {
    return .{
        .schema_version = tune_profile.current_schema_version,
        .device_fingerprint = "sm120-gpu0",
        .checkpoint_id = "qwen-27b",
        .binary_version = "1.4.0",
        .baseline_logit_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        .exact_verified = exact_verified,
        .overrides = ovs,
        .median_gain_pct = 6.5,
        .measured_at_utc = "2026-12-06T12:00:00Z",
    };
}

test "tune parseArgs handles valid commands and rejects invalid combinations" {
    try std.testing.expect(tune.parseArgs(&.{}) == null);
    try std.testing.expectEqual(tune.Action.help, tune.parseArgs(&.{"--help"}).?.action);
    try std.testing.expectEqual(tune.Action.help, tune.parseArgs(&.{"-h"}).?.action);
    try std.testing.expect(tune.parseArgs(&.{ "--help", "--json" }) == null);

    const cat = tune.parseArgs(&.{ "--catalog", "--backend", "cuda", "--json" }).?;
    try std.testing.expectEqual(tune.Action.catalog, cat.action);
    try std.testing.expectEqual(.cuda, cat.backend);
    try std.testing.expect(cat.json);
    try std.testing.expect(!cat.include_order_affecting);

    const show = tune.parseArgs(&.{ "--show", "--device", "fp1", "--checkpoint", "ckpt1", "--json" }).?;
    try std.testing.expectEqual(tune.Action.show, show.action);
    try std.testing.expectEqualStrings("fp1", show.device.?);
    try std.testing.expectEqualStrings("ckpt1", show.checkpoint.?);
    try std.testing.expect(show.json);

    const reset = tune.parseArgs(&.{ "--reset", "--device", "fp1" }).?;
    try std.testing.expectEqual(tune.Action.reset, reset.action);
    try std.testing.expectEqualStrings("fp1", reset.device.?);
    try std.testing.expect(reset.checkpoint == null);

    const verify = tune.parseArgs(&.{ "--verify-profile", "/tmp/p.json" }).?;
    try std.testing.expectEqual(tune.Action.verify_profile, verify.action);
    try std.testing.expectEqualStrings("/tmp/p.json", verify.verify_path.?);

    try std.testing.expect(tune.parseArgs(&.{ "--catalog", "--show" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--catalog", "--backend", "vulkan" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--reset", "--checkpoint", "only-ckpt" }) == null);
    try std.testing.expect(tune.parseArgs(&.{"--verify-profile"}) == null);
    try std.testing.expect(tune.parseArgs(&.{"--unknown"}) == null);
}

test "tune --catalog lists order-preserving knobs in text and json modes" {
    const a = std.testing.allocator;
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();

    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    defer err.deinit();

    const rc = try tune.run(a, std.testing.io, &out.writer, &err.writer, &env, &.{ "--catalog", "--json" });
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expectEqual(@as(usize, 0), err.written().len);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed.deinit();
    const arr = parsed.value.object.get("knobs").?.array.items;
    try std.testing.expect(arr.len > 0);
    for (arr) |item| {
        try std.testing.expectEqualStrings("order_preserving", item.object.get("exactness").?.string);
    }
}

test "tune --show, --verify-profile, and --reset round-trip against temporary HOME" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const ovs = [_]tune_profile.Override{.{ .name = "TF_CUDA_SCHED", .value = "spin" }};
    try tune_profile.save(a, io, home, sampleProfile(true, &ovs));

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try env.put("HOME", home);

    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    defer err.deinit();

    const show_rc = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--show", "--device", "sm120-gpu0", "--checkpoint", "qwen-27b", "--json" });
    try std.testing.expectEqual(@as(u8, 0), show_rc);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "TF_CUDA_SCHED") != null);

    const ppath = try tune_profile.profilePath(a, home, "sm120-gpu0", "qwen-27b");
    defer a.free(ppath);

    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const ver_ok = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--verify-profile", ppath });
    try std.testing.expectEqual(@as(u8, 0), ver_ok);

    // Non-exact profile must fail --verify-profile
    const bad_path = try std.fs.path.join(a, &.{ home, "non_exact.json" });
    defer a.free(bad_path);
    try tune_profile.saveAtPath(a, io, bad_path, sampleProfile(false, &ovs));
    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const ver_bad = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--verify-profile", bad_path });
    try std.testing.expectEqual(@as(u8, 1), ver_bad);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "NotExactVerified") != null);

    // Path traversal refused with exit code 2
    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const bad_seg = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--show", "--device", "../escape", "--checkpoint", "qwen-27b" });
    try std.testing.expectEqual(@as(u8, 2), bad_seg);

    // Reset removes profile
    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const reset_rc = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--reset", "--device", "sm120-gpu0", "--checkpoint", "qwen-27b" });
    try std.testing.expectEqual(@as(u8, 0), reset_rc);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "removed") != null);

    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const after_rc = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--show", "--device", "sm120-gpu0", "--checkpoint", "qwen-27b" });
    try std.testing.expectEqual(@as(u8, 1), after_rc);
}

test "tune --json prints the shared catalog and verdict documents the MCP tune tools answer with" {
    const a = std.testing.allocator;
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    const tune_catalog = @import("sys").tune_catalog;
    const cases = [_]struct { args: []const []const u8, scope: tune_catalog.BackendScope, all: bool }{
        .{ .args = &.{ "--catalog", "--json" }, .scope = .all, .all = false },
        .{ .args = &.{ "--catalog", "--backend", "metal", "--all", "--json" }, .scope = .metal, .all = true },
    };
    for (cases) |c| {
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        var err: std.Io.Writer.Allocating = .init(a);
        defer err.deinit();
        try std.testing.expectEqual(@as(u8, 0), try tune.run(a, std.testing.io, &out.writer, &err.writer, &env, c.args));
        const want = try tune_catalog.catalogJson(a, c.scope, c.all);
        defer a.free(want);
        try std.testing.expectEqualStrings(want, out.written()[0 .. out.written().len - 1]);
        try std.testing.expectEqualStrings("\n", out.written()[out.written().len - 1 ..]);
    }
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    defer err.deinit();
    const missing = "/nonexistent-tune-profile.json";
    try std.testing.expectEqual(@as(u8, 1), try tune.run(a, std.testing.io, &out.writer, &err.writer, &env, &.{ "--verify-profile", missing, "--json" }));
    const want = try tune_profile.verdictJson(a, .{ .valid = false, .detail = "FileNotFound" }, missing);
    defer a.free(want);
    try std.testing.expectEqualStrings(want, std.mem.trimEnd(u8, out.written(), "\n"));
}

test "tune parseArgs validates --summary and roofline flags fail-closed" {
    const ok = tune.parseArgs(&.{ "--summary", "/tmp/p.json", "--hardware", "RTX 5090", "--bw-gbps", "412.5", "--ceiling-gbps", "500.0", "--json" }).?;
    try std.testing.expectEqual(tune.Action.summary, ok.action);
    try std.testing.expectEqualStrings("/tmp/p.json", ok.summary_path.?);
    try std.testing.expectEqualStrings("RTX 5090", ok.hardware.?);
    try std.testing.expectApproxEqAbs(@as(f64, 412.5), ok.achieved_gbps.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 500.0), ok.ceiling_gbps.?, 1e-9);
    try std.testing.expect(ok.json);

    try std.testing.expect(tune.parseArgs(&.{"--summary"}) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--summary", "/tmp/p.json", "--bw-gbps", "400" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--summary", "/tmp/p.json", "--ceiling-gbps", "500" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--summary", "/tmp/p.json", "--bw-gbps", "0", "--ceiling-gbps", "500" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--summary", "/tmp/p.json", "--bw-gbps", "NaN", "--ceiling-gbps", "500" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--summary", "/tmp/p.json", "--bw-gbps", "inf", "--ceiling-gbps", "500" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--summary", "/tmp/p.json", "--hardware", "\xff" }) == null);
    try std.testing.expect(tune.parseArgs(&.{ "--show", "--device", "fp1", "--checkpoint", "c1", "--hardware", "GPU" }) == null);
}

test "tune --show and --verify-profile emit sealed banner only when exactness seal holds" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const ovs = [_]tune_profile.Override{.{ .name = "TF_CUDA_SCHED", .value = "spin" }};
    try tune_profile.save(a, io, home, sampleProfile(true, &ovs));
    var unsealed = sampleProfile(false, &ovs);
    unsealed.checkpoint_id = "qwen-unsealed";
    try tune_profile.save(a, io, home, unsealed);

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try env.put("HOME", home);

    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    defer err.deinit();

    const show_ok = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--show", "--device", "sm120-gpu0", "--checkpoint", "qwen-27b" });
    try std.testing.expectEqual(@as(u8, 0), show_ok);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Auto-tuned for sm120-gpu0 (+6.5% median, SHA-256 exact) | seal=0123456789ab") != null);

    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const show_unsealed = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--show", "--device", "sm120-gpu0", "--checkpoint", "qwen-unsealed" });
    try std.testing.expectEqual(@as(u8, 0), show_unsealed);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "verified_gain=unsealed") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "refused speedup claim (NotExactVerified)") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "+6.5%") == null);

    const ppath = try tune_profile.profilePath(a, home, "sm120-gpu0", "qwen-27b");
    defer a.free(ppath);
    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const ver_ok = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--verify-profile", ppath });
    try std.testing.expectEqual(@as(u8, 0), ver_ok);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Auto-tuned for sm120-gpu0 (+6.5% median, SHA-256 exact)") != null);
}

test "tune --summary verifies Autopilot sealed profiles with roofline ceiling and fails closed on tampering" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const hex_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const hex_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const hex_c = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    const seal_ok = "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef";
    const seal_bad = "fedcba0987654321fedcba0987654321fedcba0987654321fedcba0987654321";

    const good_json =
        "{\"schema\":1,\"hw\":\"" ++ hex_a ++ "\",\"model\":\"" ++ hex_b ++ "\",\"binary\":\"" ++ hex_c ++
        "\",\"poisoned\":false,\"winners\":[{\"id\":\"a1000032\",\"gain_bps\":450,\"verified\":true,\"reference\":\"" ++
        seal_ok ++ "\",\"candidate\":\"" ++ seal_ok ++ "\"}],\"blacklisted\":[]}\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "good.json", .data = good_json });
    const good_path = try std.fs.path.join(a, &.{ root, "good.json" });
    defer a.free(good_path);

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    defer err.deinit();

    const rc_txt = try tune.run(a, io, &out.writer, &err.writer, &env, &.{
        "--summary", good_path, "--hardware", "M4 Max", "--bw-gbps", "412.5", "--ceiling-gbps", "500.0",
    });
    try std.testing.expectEqual(@as(u8, 0), rc_txt);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Auto-tuned for M4 Max (+4.5% verified speedup, SHA-256 exact) | ceiling=82.5% (412.5/500.0 GB/s) | seal=1234567890ab") != null);

    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    const rc_json = try tune.run(a, io, &out.writer, &err.writer, &env, &.{
        "--summary", good_path, "--hardware", "M4 Max", "--bw-gbps", "412.5", "--ceiling-gbps", "500.0", "--json",
    });
    try std.testing.expectEqual(@as(u8, 0), rc_json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("sealed").?.bool);
    try std.testing.expectEqualStrings("SHA-256 exact", parsed.value.object.get("exactness").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), parsed.value.object.get("verified_gain_percent").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 82.5), parsed.value.object.get("roofline_ceiling_pct").?.float, 0.01);
    try std.testing.expectEqualStrings(seal_ok, parsed.value.object.get("exactness_seal_sha256").?.string);

    const bad_cases = [_]struct { name: []const u8, body: []const u8, why: []const u8 }{
        .{
            .name = "mismatch.json",
            .body = "{\"schema\":1,\"hw\":\"" ++ hex_a ++ "\",\"model\":\"" ++ hex_b ++ "\",\"binary\":\"" ++ hex_c ++
                "\",\"poisoned\":false,\"winners\":[{\"id\":\"a1000032\",\"gain_bps\":450,\"verified\":true,\"reference\":\"" ++
                seal_ok ++ "\",\"candidate\":\"" ++ seal_bad ++ "\"}],\"blacklisted\":[]}\n",
            .why = "SealMismatch",
        },
        .{
            .name = "unverified.json",
            .body = "{\"schema\":1,\"hw\":\"" ++ hex_a ++ "\",\"model\":\"" ++ hex_b ++ "\",\"binary\":\"" ++ hex_c ++
                "\",\"poisoned\":false,\"winners\":[{\"id\":\"a1000032\",\"gain_bps\":450,\"verified\":false,\"reference\":\"" ++
                seal_ok ++ "\",\"candidate\":\"" ++ seal_ok ++ "\"}],\"blacklisted\":[]}\n",
            .why = "UnverifiedWinner",
        },
        .{
            .name = "poisoned.json",
            .body = "{\"schema\":1,\"hw\":\"" ++ hex_a ++ "\",\"model\":\"" ++ hex_b ++ "\",\"binary\":\"" ++ hex_c ++
                "\",\"poisoned\":true,\"winners\":[],\"blacklisted\":[]}\n",
            .why = "ProfilePoisoned",
        },
        .{
            .name = "blacklisted_alias.json",
            .body = "{\"schema\":1,\"hw\":\"" ++ hex_a ++ "\",\"model\":\"" ++ hex_b ++ "\",\"binary\":\"" ++ hex_c ++
                "\",\"poisoned\":false,\"winners\":[{\"id\":\"a2000042\",\"gain_bps\":450,\"verified\":true,\"reference\":\"" ++
                seal_ok ++ "\",\"candidate\":\"" ++ seal_ok ++ "\"}],\"blacklisted\":[{\"id\":\"a1000032\",\"verdict\":\"logit_bit_mismatch\"}]}\n",
            .why = "BlacklistedWinner",
        },
        .{
            .name = "empty_winners.json",
            .body = "{\"schema\":1,\"hw\":\"" ++ hex_a ++ "\",\"model\":\"" ++ hex_b ++ "\",\"binary\":\"" ++ hex_c ++
                "\",\"poisoned\":false,\"winners\":[],\"blacklisted\":[]}\n",
            .why = "NoSealedWinner",
        },
    };
    for (bad_cases) |tc| {
        try tmp.dir.writeFile(io, .{ .sub_path = tc.name, .data = tc.body });
        const p = try std.fs.path.join(a, &.{ root, tc.name });
        defer a.free(p);
        out.clearRetainingCapacity();
        err.clearRetainingCapacity();
        const rc = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--summary", p });
        try std.testing.expectEqual(@as(u8, 1), rc);
        try std.testing.expectEqual(@as(usize, 0), out.written().len);
        try std.testing.expect(std.mem.indexOf(u8, err.written(), tc.why) != null);
        try std.testing.expect(std.mem.indexOf(u8, err.written(), "+4.5%") == null);

        out.clearRetainingCapacity();
        err.clearRetainingCapacity();
        const rc_j = try tune.run(a, io, &out.writer, &err.writer, &env, &.{ "--summary", p, "--json" });
        try std.testing.expectEqual(@as(u8, 1), rc_j);
        const jp = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
        defer jp.deinit();
        try std.testing.expect(!jp.value.object.get("sealed").?.bool);
        try std.testing.expect(jp.value.object.get("verified_gain_percent").? == .null);
        try std.testing.expectEqualStrings(tc.why, jp.value.object.get("reason").?.string);
    }

    try std.testing.expectEqual(@as(f64, 0.0), tune.receipt.siliconCeilingPercent(std.math.nan(f64), 500.0));
    try std.testing.expectEqual(@as(f64, 0.0), tune.receipt.siliconCeilingPercent(400.0, 0.0));
    try std.testing.expectEqual(@as(f64, 100.0), tune.receipt.siliconCeilingPercent(900.0, 500.0));
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), tune.receipt.siliconCeilingPercent(250.0, 500.0), 1e-9);
}
