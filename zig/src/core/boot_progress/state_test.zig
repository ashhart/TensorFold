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

test "boot progress: delayed duplicate shard across phase advances and terminal outcomes" {
    const paths = [_][]const u8{ "model-01.safetensors", "model-02.safetensors" };
    var entries: [2]boot.Entry = undefined;
    for (paths, &entries) |path, *entry| entry.* = .{ .id = boot.fileId(path), .bytes = 20 };
    const plan: boot.Plan = .{ .entries = &entries };
    var state: boot.State = .{ .started_ms = 0 };
    state.totals(2, 40);
    state.plan.store(&plan, .release);
    try t.expect(state.transition(.loading_shards));
    boot.active.store(&state, .release);
    defer boot.active.store(null, .release);
    boot.mapped(paths[0]);
    boot.mapped(paths[0]);
    try t.expect(state.transition(.warming_up));
    boot.mapped(paths[0]);
    var s = state.snapshot(5);
    try t.expectEqual(boot.Phase.warming_up, s.phase);
    try t.expectEqualStrings("loading", s.status);
    try t.expect(!s.ready);
    try t.expectEqual(@as(u64, 1), s.shards_loaded);
    try t.expectEqual(@as(u64, 2), s.shards_total);
    try t.expectEqual(@as(u64, 20), s.bytes_loaded);
    try t.expectEqual(@as(u64, 40), s.bytes_total);
    try t.expectEqual(@as(u8, 99), s.percent);
    try t.expect(state.transition(.ready));
    boot.mapped(paths[1]);
    s = state.snapshot(6);
    try t.expect(s.ready);
    try t.expectEqualStrings("ok", s.status);
    try t.expectEqual(boot.Phase.ready, s.phase);
    try t.expectEqual(@as(u8, 100), s.percent);
    try t.expectEqual(@as(u64, 1), s.shards_loaded);
    try t.expectEqual(@as(u64, 20), s.bytes_loaded);
    var zero: boot.State = .{ .started_ms = 0 };
    try t.expect(zero.transition(.loading_shards));
    try t.expect(zero.transition(.warming_up));
    try t.expect(zero.transition(.ready));
    boot.active.store(&zero, .release);
    boot.mapped(paths[0]);
    zero.download(50, 100);
    s = zero.snapshot(10);
    try t.expect(s.ready and s.status.len == 2);
    try t.expectEqual(@as(u8, 100), s.percent);
    try t.expectEqual(@as(u64, 0), s.shards_loaded);
    try t.expectEqual(@as(u64, 0), s.bytes_loaded);
    for (&entries) |*entry| entry.done.store(false, .release);
    var failed = boot.State{ .started_ms = 0 };
    failed.totals(2, 40);
    failed.plan.store(&plan, .release);
    try t.expect(failed.transition(.loading_shards));
    boot.active.store(&failed, .release);
    boot.mapped(paths[0]);
    try t.expect(failed.transition(.warming_up));
    try t.expect(failed.fail(.startup_failed));
    boot.mapped(paths[1]);
    failed.download(10, 100);
    s = failed.snapshot(12);
    try t.expectEqual(boot.Phase.failed, s.phase);
    try t.expectEqualStrings("failed", s.status);
    try t.expect(!s.ready);
    try t.expectEqualStrings("startup_failed", s.error_code.?);
    try t.expectEqual(@as(u64, 1), s.shards_loaded);
    try t.expectEqual(@as(u64, 20), s.bytes_loaded);
    try t.expectEqual(@as(u8, 99), s.percent);
    var down = boot.State{ .started_ms = 0 };
    try t.expect(down.transition(.downloading));
    down.download(10, 100);
    try t.expect(down.fail(.download_failed));
    down.download(90, 100);
    s = down.snapshot(3);
    try t.expectEqual(boot.Phase.failed, s.phase);
    try t.expectEqualStrings("download_failed", s.error_code.?);
    try t.expectEqual(@as(u64, 10), s.bytes_loaded);
    try t.expectEqual(@as(u64, 100), s.bytes_total);
}

const Event = enum { report, duplicate, advance, fail };

test "boot progress: every linearization of shard report, duplicate, advance and failure matches a scalar model" {
    const paths = [_][]const u8{"model-01.safetensors"};
    const orders = [_][4]Event{
        .{ .report, .duplicate, .advance, .fail }, .{ .report, .advance, .duplicate, .fail },
        .{ .report, .advance, .fail, .duplicate }, .{ .advance, .report, .duplicate, .fail },
        .{ .advance, .fail, .report, .duplicate }, .{ .fail, .report, .duplicate, .advance },
    };
    for (orders) |order| {
        var entries = [_]boot.Entry{.{ .id = boot.fileId(paths[0]), .bytes = 40 }};
        const plan: boot.Plan = .{ .entries = &entries };
        var state: boot.State = .{ .started_ms = 0 };
        state.totals(1, 40);
        state.plan.store(&plan, .release);
        try t.expect(state.transition(.loading_shards));
        boot.active.store(&state, .release);
        defer boot.active.store(null, .release);
        var model = struct {
            phase: boot.Phase = .loading_shards,
            seen: bool = false,
            failed: bool = false,
            loaded: u64 = 0,
            bytes: u64 = 0,
        }{};
        for (order) |event| switch (event) {
            .report, .duplicate => {
                if (model.phase == .loading_shards and !model.seen) {
                    model.seen = true;
                    model.loaded = 1;
                    model.bytes = 40;
                }
                boot.mapped(paths[0]);
            },
            .advance => {
                const ok = model.phase == .loading_shards;
                if (ok) model.phase = .warming_up;
                try t.expectEqual(ok, state.transition(.warming_up));
            },
            .fail => {
                const ok = !model.failed and @backingInt(model.phase) < @backingInt(boot.Phase.ready);
                if (ok) {
                    model.failed = true;
                    model.phase = .failed;
                }
                try t.expectEqual(ok, state.fail(.startup_failed));
            },
        };
        const s = state.snapshot(7);
        try t.expectEqual(model.phase, s.phase);
        try t.expectEqual(model.loaded, s.shards_loaded);
        try t.expectEqual(model.bytes, s.bytes_loaded);
        try t.expectEqual(@as(u64, 1), s.shards_total);
        try t.expectEqual(@as(u64, 40), s.bytes_total);
        try t.expectEqual(model.failed, !s.ready and s.phase == .failed);
        if (model.failed) {
            try t.expectEqualStrings("startup_failed", s.error_code.?);
            try t.expect(!state.transition(.ready));
            try t.expect(!state.fail(.download_failed));
        } else {
            try t.expect(state.transition(.ready));
            const ready = state.snapshot(8);
            try t.expectEqual(@as(u8, 100), ready.percent);
            try t.expect(ready.ready and ready.error_code == null);
            boot.mapped(paths[0]);
            try t.expectEqual(model.loaded, state.snapshot(9).shards_loaded);
        }
    }
}
