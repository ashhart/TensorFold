//! Future token hashes issue bounded file hints. `warmAsync` runs them on a joined helper thread
//! before the pass returns so no worker outlives the prompt or shard (TF_FLASHNEXT_WARM_ASYNC=0: sync).
const std = @import("std");
const ple = @import("cuda_ple.zig");
pub fn warm(g: anytype, tokens: []const u32, from: usize, to: usize) void {
    if (!g.warm_ahead or (g.format != .nvfp4 and g.format != .fp8) or from >= to or to > tokens.len or from < g.hash.n - 1) return;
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

/// A helper thread's hints for `warm`'s rows; `join` before the prompt or the table can go away.
pub const Ahead = struct {
    thread: ?std.Thread = null,
    pub fn join(a: *Ahead) void {
        if (a.thread) |t| t.join();
        a.thread = null;
    }
};

/// Whether warmAsync threads the hints: TF_FLASHNEXT_WARM_ASYNC, default on, "0" off.
pub fn asyncOn(value: ?[]const u8) bool {
    return if (value) |v| !std.mem.eql(u8, v, "0") else true;
}

pub fn warmAsync(g: anytype, tokens: []const u32, from: usize, to: usize) Ahead {
    if (!g.warm_ahead or from >= to) return .{};
    const on = asyncOn(if (std.c.getenv("TF_FLASHNEXT_WARM_ASYNC")) |v| std.mem.span(v) else null);
    if (on) {
        if (std.Thread.spawn(.{}, warm, .{ g, tokens, from, to })) |t| return .{ .thread = t } else |_| {}
    }
    warm(g, tokens, from, to);
    return .{};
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

test "PLE table warm-up: no read-ahead thread unless TF_FLASHNEXT_TABLE_WARM=1" {
    if (try @import("sys").environment.read(bool, "TF_FLASHNEXT_TABLE_WARM", false)) return error.SkipZigTest;
    const hash = try ple.Hash.init(.{ .vocab = 100, .ngram = 3, .per = 2, .base = 13, .divisor = 2, .shards = 2, .seed = 1234, .eos = 99, .ple_dim = 64, .ple_index = 0 });
    var g: ple.Ngram = .{ .gpa = std.testing.allocator, .hash = hash, .scale = 1 };
    g.warm();
    try std.testing.expect(g.warmer == null);
}

test "PLE read-ahead thread: on unless TF_FLASHNEXT_WARM_ASYNC=0" {
    try std.testing.expect(asyncOn(null));
    try std.testing.expect(asyncOn("1"));
    try std.testing.expect(!asyncOn("0"));
}
