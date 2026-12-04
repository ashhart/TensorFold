//! Future token hashes issue bounded file hints synchronously or on a scoped thread joined before return.
const std = @import("std");
const ple = @import("cuda_ple.zig");

/// Scoped read-ahead worker; borrows immutable g and tokens until join() (callers must defer join()).
pub const Ahead = struct {
    thread: ?std.Thread = null,

    pub fn join(a: *Ahead) void {
        if (a.thread) |t| t.join();
        a.thread = null;
    }
};

fn eligible(g: anytype, tokens: []const u32, from: usize, to: usize) bool {
    return g.warm_ahead and (g.format == .nvfp4 or g.format == .fp8) and from < to and to <= tokens.len and from >= g.hash.n - 1;
}

pub fn warm(g: anytype, tokens: []const u32, from: usize, to: usize) void {
    if (!eligible(g, tokens, from, to)) return;
    var history: [ple.max_n]i64 = undefined;
    const hist = history[0 .. g.hash.n - 1];
    for (tokens[from - hist.len .. from], hist) |token, *h| h.* = token;
    var ids: [ple.max_heads]i64 = undefined;
    for (tokens[from..to]) |token| {
        ple.lastIds(g.hash, hist, token, ids[0..g.hash.heads]) catch return;
        for (ids[0..g.hash.heads]) |id| {
            const at = g.hash.locate(id) catch return;
            g.readers[at.shard].hint(at.local);
        }
        for (0..hist.len - 1) |i| hist[i] = hist[i + 1];
        hist[hist.len - 1] = token;
    }
}

/// Runs warm on a scoped helper thread; g and tokens must stay immutable and live until Ahead.join().
pub fn warmAsync(g: anytype, tokens: []const u32, from: usize, to: usize) Ahead {
    comptime std.debug.assert(@typeInfo(@TypeOf(g)) == .pointer);
    if (!eligible(g, tokens, from, to)) return .{};
    if (!g.warm_async) {
        warm(g, tokens, from, to);
        return .{};
    }
    const thread = std.Thread.spawn(.{}, warm, .{ g, tokens, from, to }) catch {
        warm(g, tokens, from, to);
        return .{};
    };
    return .{ .thread = thread };
}

test "PLE read-ahead: future hashes equal a full token history and flags leave no borrowed work" {
    const Recorder = struct {
        var ids: [128]i64 = undefined;
        var count: usize = 0;
        start: i64,
        pub fn hint(r: @This(), row: usize) void {
            ids[count] = r.start + @as(i64, @intCast(row));
            count += 1;
        }
    };
    const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
    var g: struct { hash: ple.Hash, warm_ahead: bool = false, format: enum { nvfp4, mlx, fp8 } = .nvfp4, readers: [2]Recorder } = .{ .hash = hash, .readers = .{ .{ .start = hash.starts[0] }, .{ .start = hash.starts[1] } } };
    const tokens = [_]u32{ 7, 3, 9, 22, 4, 7, 9, 3 };
    const defaults: ple.Ngram = .{ .gpa = std.testing.allocator, .hash = hash, .scale = 1 };
    try std.testing.expect(!defaults.warm_ahead);
    Recorder.count = 0;
    g.warm_ahead = false;
    warm(&g, &tokens, 4, tokens.len);
    try std.testing.expectEqual(@as(usize, 0), Recorder.count);
    g.warm_ahead = true;
    warm(&g, &tokens, 4, tokens.len);
    var hist = [_]i64{ 99, 99 };
    var ids: [ple.max_heads]i64 = undefined;
    var at: usize = 0;
    for (tokens, 0..) |token, i| {
        try ple.lastIds(hash, &hist, token, ids[0..hash.heads]);
        if (i >= 4) {
            try std.testing.expectEqualSlices(i64, ids[0..hash.heads], Recorder.ids[at..][0..hash.heads]);
            at += hash.heads;
        }
        hist = .{ hist[1], token };
    }
    try std.testing.expectEqual(at, Recorder.count);
    const before = Recorder.count;
    g.warm_ahead = false;
    warm(&g, &tokens, 4, tokens.len);
    g.warm_ahead = true;
    g.format = .mlx;
    warm(&g, &tokens, 4, tokens.len);
    g.format = .nvfp4;
    warm(&g, &tokens, 1, tokens.len);
    warm(&g, &tokens, 4, tokens.len + 1);
    warm(&g, &tokens, tokens.len, tokens.len);
    try std.testing.expectEqual(before, Recorder.count);
    const nvfp4 = Recorder.ids;
    Recorder.count = 0;
    g.format = .fp8;
    warm(&g, &tokens, 4, tokens.len);
    try std.testing.expectEqualSlices(i64, nvfp4[0..before], Recorder.ids[0..Recorder.count]);
}

test "PLE read-ahead async: matches sync hints, joins idempotently, and respects flags" {
    const Recorder = struct {
        var ids: [128]i64 = undefined;
        var count: usize = 0;
        var tid: ?std.Thread.Id = null;
        start: i64,
        pub fn hint(r: @This(), row: usize) void {
            tid = std.Thread.getCurrentId();
            ids[count] = r.start + @as(i64, @intCast(row));
            count += 1;
        }
    };
    const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
    const defaults: ple.Ngram = .{ .gpa = std.testing.allocator, .hash = hash, .scale = 1 };
    try std.testing.expect(!defaults.warm_ahead);
    try std.testing.expect(!defaults.warm_async);
    var g: struct {
        hash: ple.Hash,
        warm_ahead: bool = false,
        warm_async: bool = false,
        format: enum { nvfp4, mlx, fp8 } = .nvfp4,
        readers: [2]Recorder,
    } = .{ .hash = hash, .readers = .{ .{ .start = hash.starts[0] }, .{ .start = hash.starts[1] } } };
    const tokens = [_]u32{ 7, 3, 9, 22, 4, 7, 9, 3 };
    const caller_tid = std.Thread.getCurrentId();

    // Baseline synchronous hint sequence.
    Recorder.count = 0;
    Recorder.tid = null;
    g.warm_ahead = true;
    warm(&g, &tokens, 4, tokens.len);
    const sync_count = Recorder.count;
    const sync_ids = Recorder.ids;
    try std.testing.expect(sync_count > 0);

    // warm_ahead = false issues 0 hints and never spawns even when warm_async = true.
    Recorder.count = 0;
    Recorder.tid = null;
    g.warm_ahead = false;
    g.warm_async = true;
    var off = warmAsync(&g, &tokens, 4, tokens.len);
    try std.testing.expect(off.thread == null);
    off.join();
    off.join();
    try std.testing.expectEqual(@as(usize, 0), Recorder.count);

    // warm_async = false runs synchronously on the caller without spawning.
    Recorder.count = 0;
    Recorder.tid = null;
    g.warm_ahead = true;
    g.warm_async = false;
    var sync_h = warmAsync(&g, &tokens, 4, tokens.len);
    try std.testing.expect(sync_h.thread == null);
    sync_h.join();
    try std.testing.expectEqual(caller_tid, Recorder.tid.?);
    try std.testing.expectEqualSlices(i64, sync_ids[0..sync_count], Recorder.ids[0..Recorder.count]);

    // warm_async = true spawns a helper thread, matches sync hints for nvfp4 & fp8, and join() is idempotent.
    g.warm_async = true;
    for ([_]@TypeOf(g.format){ .nvfp4, .fp8 }) |fmt| {
        Recorder.count = 0;
        Recorder.tid = null;
        g.format = fmt;
        var async_h = warmAsync(&g, &tokens, 4, tokens.len);
        try std.testing.expect(async_h.thread != null);
        async_h.join();
        try std.testing.expect(async_h.thread == null);
        async_h.join();
        try std.testing.expect(Recorder.tid != null and Recorder.tid.? != caller_tid);
        try std.testing.expectEqualSlices(i64, sync_ids[0..sync_count], Recorder.ids[0..Recorder.count]);
    }

    // Unsupported format or out-of-range slices do not spawn and issue 0 hints.
    Recorder.count = 0;
    g.format = .mlx;
    var skip_mlx = warmAsync(&g, &tokens, 4, tokens.len);
    try std.testing.expect(skip_mlx.thread == null);
    skip_mlx.join();
    g.format = .nvfp4;
    for ([_][2]usize{ .{ 1, tokens.len }, .{ 4, tokens.len + 1 }, .{ tokens.len, tokens.len } }) |r| {
        var skip = warmAsync(&g, &tokens, r[0], r[1]);
        try std.testing.expect(skip.thread == null);
        skip.join();
    }
    try std.testing.expectEqual(@as(usize, 0), Recorder.count);
}

test "PLE table warm-up: no read-ahead thread unless TF_FLASHNEXT_TABLE_WARM=1" {
    if (try @import("sys").environment.read(bool, "TF_FLASHNEXT_TABLE_WARM", false)) return error.SkipZigTest;
    const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
    var g: ple.Ngram = .{ .gpa = std.testing.allocator, .hash = hash, .scale = 1 };
    g.warm();
    try std.testing.expect(g.warmer == null);
}
