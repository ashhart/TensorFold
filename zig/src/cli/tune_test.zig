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
