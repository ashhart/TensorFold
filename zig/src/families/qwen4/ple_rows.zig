//! A window's PLE rows staged from the mapped table; with read-ahead their pages are advised before the first read.
const std = @import("std");
const ngram = @import("hybrid_ngram");
const mapped = @import("core").safetensors.mapped_rows;

/// `tokens`' PLE rows after `history` into `embedding` rows from `offset`, staged through `o`'s backend when it can.
pub fn gather(o: anytype, w: anytype, history: []const u32, tokens: []const u32, embedding: anytype, offset: usize) !void {
    const c = o.model.c;
    const heads = (c.ngram - 1) * c.ngram_heads;
    const width = c.ple_dim / heads;
    const ahead = @hasField(@TypeOf(o.gpu.*), "ple_readahead") and o.gpu.ple_readahead;
    const at = embedding.offset + offset * c.ple_dim * 2;
    if (comptime @hasDecl(@TypeOf(o.scratch.backend.*), "beginStage")) {
        var window: Window = .{};
        defer window.deinit(o.host);
        const ids_all = try window.select(o.host, w.policy, @intCast(c.ple_eos), history, tokens);
        if (ahead) adviseIds(o.host, o.model.weights, w.table, ids_all, width, o.problem, .{}) catch {};
        const count = try std.math.mul(usize, tokens.len, c.ple_dim);
        const staged = try o.scratch.backend.beginStage(count * 2);
        errdefer o.scratch.backend.release(staged);
        const dst: [*]u16 = @ptrCast(@alignCast(staged.contents()));
        try o.model.weights.lookupPleBatch(w.table, ids_all, tokens.len, heads, width, dst[0..count], o.problem);
        return o.scratch.backend.commitStage(embedding.buffer, at, staged, count * 2);
    }
    const segment = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, c.ple_dim));
    defer o.host.free(segment);
    const sink: Rows = .{ .segment = segment, .dim = c.ple_dim, .width = width };
    try stage(o.host, o.model.weights, w.table, w.policy, @intCast(c.ple_eos), history, tokens, width, o.problem, sink, if (ahead) .{} else null);
    try o.scratch.backend.write(embedding.buffer, at, std.mem.sliceAsBytes(segment));
}

const Rows = struct {
    segment: []u16,
    dim: usize,
    width: usize,
    pub fn put(s: Rows, r: usize, j: usize, row: []const u16) !void {
        @memcpy(s.segment[r * s.dim + j * s.width ..][0..s.width], row);
    }
};

/// Every row `tokens` read after `history` to `sink.put(token, head, row)`; `advise` first advises all their pages.
pub fn stage(a: std.mem.Allocator, weights: anytype, table: []const u8, policy: ngram.View, eos: u32, history: []const u32, tokens: []const u32, width: usize, problem: anytype, sink: anytype, advise: ?mapped.Advise) !void {
    const heads = (policy.ngram - 1) * policy.heads_per_ngram;
    var keys: Scratch(usize, 32) = .{};
    defer keys.deinit(a);
    const ids = try keys.take(a, heads);
    var context: Scratch(u32, 8) = .{};
    defer context.deinit(a);
    const tail = try context.take(a, policy.ngram - 1);
    if (advise) |to| adviseWindow(a, weights, table, policy, eos, history, tokens, width, problem, to) catch {};
    seed(tail, eos, history);
    var values: Scratch(u16, 512) = .{};
    defer values.deinit(a);
    const row = try values.take(a, width);
    for (tokens, 0..) |token, r| {
        try policy.step(tail, token, ids);
        for (ids, 0..) |id, j| {
            try weights.lookup(table, id, row, problem);
            try sink.put(r, j, row);
        }
    }
}

/// The n-gram tail before the window: `history`'s last tokens, end-of-sequence before them.
fn seed(tail: []u32, eos: u32, history: []const u32) void {
    @memset(tail, eos);
    const kept = @min(tail.len, history.len);
    @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
}

/// Advises the pages for `tokens` after `history` without reading row payloads.
pub fn adviseWindow(a: std.mem.Allocator, weights: anytype, table: []const u8, policy: ngram.View, eos: u32, history: []const u32, tokens: []const u32, width: usize, problem: anytype, to: mapped.Advise) !void {
    var w: Window = .{};
    defer w.deinit(a);
    const ids = try w.select(a, policy, eos, history, tokens);
    try adviseIds(a, weights, table, ids, width, problem, to);
}

fn Scratch(comptime T: type, comptime count: usize) type {
    return struct {
        local: [count]T = undefined,
        extra: ?[]T = null,

        fn take(s: *@This(), a: std.mem.Allocator, n: usize) ![]T {
            if (n <= count) return s.local[0..n];
            if (s.extra) |v| {
                if (v.len >= n) return v[0..n];
                s.deinit(a);
            }
            s.extra = try a.alloc(T, n);
            return s.extra.?;
        }

        fn deinit(s: *@This(), a: std.mem.Allocator) void {
            if (s.extra) |v| a.free(v);
            s.extra = null;
        }
    };
}

pub const Window = struct {
    ids: Scratch(usize, 256) = .{},

    pub fn deinit(w: *Window, a: std.mem.Allocator) void {
        w.ids.deinit(a);
    }

    pub fn select(w: *Window, a: std.mem.Allocator, policy: ngram.View, eos: u32, history: []const u32, tokens: []const u32) ![]usize {
        const heads = try std.math.mul(usize, policy.ngram - 1, policy.heads_per_ngram);
        const ids = try w.ids.take(a, try std.math.mul(usize, tokens.len, heads));
        var context: Scratch(u32, 8) = .{};
        defer context.deinit(a);
        const tail = try context.take(a, policy.ngram - 1);
        seed(tail, eos, history);
        for (tokens, 0..) |token, r| try policy.step(tail, token, ids[r * heads ..][0..heads]);
        return ids;
    }
};

pub fn adviseIds(a: std.mem.Allocator, weights: anytype, table: []const u8, ids: []const usize, width: usize, problem: anytype, to: mapped.Advise) !void {
    if (!@hasDecl(@TypeOf(weights.*), "rowBytes")) return;
    var pages: mapped.Ahead = .{};
    defer pages.deinit(a);
    for (ids) |id| if (try weights.rowBytes(table, id, width, problem)) |bytes| try pages.add(a, bytes);
    pages.send(to);
}
