const std = @import("std");
const core = @import("core");
const fit = @import("fit.zig");
const runtime = @import("fit_runtime.zig");
const fixture = @import("fit_test.zig");
const t = std.testing;

const Args = struct {
    auto_fit: bool = true,
    context: ?i64 = null,
    parallel: []const u8 = "auto",
    parallel_named: bool = false,
    prompt_cache_gib: ?f64 = null,
    kv_cache: []const u8 = "bf16",
    ssd_experts_gib: ?f64 = null,
    embedding_residency: ?u8 = null,
    sentinel: u32 = 71,
};

test "auto fit: runtime applies the complete tuple and the same tuple replans to fit" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture.checkpoint(a, &tmp, "mock");
    var source: fixture.Recorder = .{};
    var args: Args = .{};
    const r = try fit.receipt(a, t.io, dir, fit.serveFlags(args), source.source());
    try runtime.apply(a, &args, r);
    try t.expectEqual(@as(?i64, 12288), args.context);
    try t.expectEqualStrings("1", args.parallel);
    try t.expect(args.parallel_named);
    try t.expectEqual(@as(?f64, 1), args.prompt_cache_gib);
    try t.expectEqualStrings("bf16", args.kv_cache);
    try t.expectEqual(@as(u32, 71), args.sentinel);
    const check = try fit.receipt(a, t.io, dir, fit.serveFlags(args), source.source());
    try t.expectEqual(core.fit_receipt.Reason.fits, check.reason);
    try t.expectEqual(r.context, check.context);
    try t.expectEqual(r.streams, check.streams);
    try t.expectEqual(r.peaks.?, check.peaks.?);
}

test "auto fit: runtime preserves fixed flags verbatim and default-off changes nothing" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture.checkpoint(a, &tmp, "mock");
    var source: fixture.Recorder = .{};
    var args: Args = .{ .context = 2048, .parallel = " 2 ", .parallel_named = true, .prompt_cache_gib = 0.5 };
    const before = args;
    const r = try fit.receipt(a, t.io, dir, fit.serveFlags(args), source.source());
    try runtime.apply(a, &args, r);
    try t.expectEqualDeep(before, args);
    args.auto_fit = false;
    const stock = args;
    var refused = r;
    refused.reason = .weights;
    try runtime.apply(a, &args, refused);
    try t.expectEqualDeep(stock, args);
}

test "auto fit: runtime refuses OOM, impossibility, stale flags and unknown placement without partial changes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture.checkpoint(a, &tmp, "mock");
    var source: fixture.Recorder = .{};
    var args: Args = .{};
    const before = args;
    const r = try fit.receipt(a, t.io, dir, fit.serveFlags(args), source.source());
    var failing: std.testing.FailingAllocator = .init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, runtime.apply(failing.allocator(), &args, r));
    try t.expectEqualDeep(before, args);
    try t.expect(std.mem.indexOf(u8, runtime.failure(error.OutOfMemory), "no model load attempted") != null);
    var bad = r;
    bad.reason = .weights;
    try t.expectError(error.Refused, runtime.apply(a, &args, bad));
    try t.expectEqualDeep(before, args);
    bad = r;
    bad.placement = "ssd";
    try t.expectError(error.UnsupportedPlacement, runtime.apply(a, &args, bad));
    try t.expectEqualDeep(before, args);
    bad = r;
    bad.streams = 0;
    try t.expectError(error.InvalidPlan, runtime.apply(a, &args, bad));
    try t.expectEqualDeep(before, args);
    args.context = 2048;
    const named = args;
    try t.expectError(error.StaleRequest, runtime.apply(a, &args, r));
    try t.expectEqualDeep(named, args);
    const impossible = try fit.receipt(a, t.io, dir, .{ .context = 65536 }, source.source());
    args.context = 65536;
    const fixed = args;
    try t.expectError(error.Refused, runtime.apply(a, &args, impossible));
    try t.expectEqualDeep(fixed, args);
}
