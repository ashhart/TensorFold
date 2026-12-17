const std = @import("std");
const boot = @import("root.zig");
const t = std.testing;

test "boot progress: phases only advance and terminal outcomes cannot be overwritten" {
    var state: boot.State = .{ .started_ms = 100 };
    for ([_]boot.Phase{ .starting, .downloading, .loading_shards, .warming_up, .ready }) |phase| {
        if (phase != .starting) try t.expect(state.transition(phase));
        try t.expectEqual(phase, state.phase());
        try t.expect(!state.transition(phase));
        try t.expect(!state.transition(.starting));
    }
    try t.expect(!state.fail(.download_failed));
    try t.expectEqual(@as(u8, 100), state.snapshot(100).percent);
    var failed: boot.State = .{ .started_ms = 0 };
    try t.expect(failed.fail(.download_failed));
    try t.expect(!failed.transition(.ready));
    try t.expect(!failed.fail(.startup_failed));
    try t.expectEqualStrings("download_failed", failed.snapshot(0).error_code.?);
}

test "boot progress: bounds include empty totals overflow and clocks before start" {
    var state: boot.State = .{ .started_ms = 100 };
    try t.expectEqual(@as(u8, 0), state.snapshot(-1).percent);
    try t.expectEqual(@as(u64, 0), state.snapshot(-1).elapsed_ms);
    state.totals(40, std.math.maxInt(u64));
    state.bytes_loaded.store(std.math.maxInt(u64) - 1, .monotonic);
    try t.expect(state.snapshot(110).percent < 100);
    boot.saturatingAdd(&state.bytes_loaded, 100);
    boot.saturatingAdd(&state.shards_loaded, std.math.maxInt(u64));
    try t.expectEqual(std.math.maxInt(u64), state.bytes_loaded.load(.monotonic));
    try t.expectEqual(@as(u64, 40), state.snapshot(120).shards_loaded);
    try t.expect(state.snapshot(120).percent <= 99);
    const prior = state.snapshot(120).percent;
    state.bytes_loaded.store(0, .monotonic);
    try t.expect(state.snapshot(120).percent >= prior);
    try t.expect(state.transition(.warming_up));
    try t.expectEqual(@as(u8, 99), state.snapshot(130).percent);
}

fn report(paths: []const []const u8, go: *std.atomic.Value(bool)) void {
    while (!go.load(.acquire)) std.atomic.spinLoopHint();
    for (0..100) |_| for (paths) |path| boot.mapped(path);
}

test "boot progress: concurrent duplicate shard notifications count each planned shard once" {
    const paths = [_][]const u8{ "model-01.safetensors", "model-02.safetensors", "model-03.safetensors" };
    var entries: [paths.len]boot.Entry = undefined;
    for (paths, &entries) |path, *entry| entry.* = .{ .id = boot.fileId(path), .bytes = 20 };
    const plan: boot.Plan = .{ .entries = &entries };
    var state: boot.State = .{ .started_ms = 0 };
    state.totals(3, 60);
    state.plan.store(&plan, .release);
    try t.expect(state.transition(.loading_shards));
    boot.active.store(&state, .release);
    defer boot.active.store(null, .release);
    var threads: [8]std.Thread = undefined;
    var started: usize = 0;
    var go: std.atomic.Value(bool) = .init(false);
    defer {
        go.store(true, .release);
        for (threads[0..started]) |thread| thread.join();
    }
    for (&threads) |*thread| {
        thread.* = try std.Thread.spawn(.{}, report, .{ &paths, &go });
        started += 1;
    }
    go.store(true, .release);
    for (threads) |thread| thread.join();
    started = 0;
    boot.mapped("unplanned.safetensors");
    const s = state.snapshot(42);
    try t.expectEqual(@as(u64, 3), s.shards_loaded);
    try t.expectEqual(@as(u64, 60), s.bytes_loaded);
    try t.expectEqual(@as(u64, 42), s.elapsed_ms);
}

test "boot progress: download counters are monotonic bounded and terminal failure is sanitized JSON" {
    var state: boot.State = .{ .started_ms = 0 };
    try t.expect(state.transition(.downloading));
    state.download(20, 100);
    state.download(1, 100);
    try t.expectEqual(@as(u64, 20), state.snapshot(0).bytes_loaded);
    state.download(std.math.maxInt(u64), 100);
    try t.expectEqual(@as(u64, 100), state.snapshot(0).bytes_loaded);
    try t.expect(state.fail(.none));
    try t.expectEqual(@as(u64, 100), state.snapshot(5).bytes_loaded);
    try t.expectEqual(@as(u64, 100), state.snapshot(5).bytes_total);
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try state.snapshot(5).json(&out.writer);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, out.written(), .{});
    defer parsed.deinit();
    try t.expectEqualStrings("failed", parsed.value.object.get("phase").?.string);
    try t.expectEqualStrings("startup_failed", parsed.value.object.get("error_code").?.string);
    try t.expect(std.mem.indexOf(u8, out.written(), "/") == null);
    var escaped = state.snapshot(5);
    escaped.status = "quote\"slash\\newline\n";
    out.clearRetainingCapacity();
    try escaped.json(&out.writer);
    const roundtrip = try std.json.parseFromSlice(std.json.Value, t.allocator, out.written(), .{});
    defer roundtrip.deinit();
    try t.expectEqualStrings(escaped.status, roundtrip.value.object.get("status").?.string);
}
