//! Stage a window's PLE rows from the mapped table, optionally advising their pages before reading.
const std = @import("std");
const ngram = @import("hybrid_ngram");
const mapped = @import("core").safetensors.mapped_rows;

pub const Staged = struct {
    segment: []u16,
    dim: usize,
    width: usize,
    pub fn put(s: Staged, r: usize, j: usize, row: []const u16) !void {
        @memcpy(s.segment[r * s.dim + j * s.width ..][0..s.width], row);
    }
};

/// Read tokens after history into `sink.put(token, head, row)`, optionally advising their pages first.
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
    for (ids) |id| {
        if (@hasDecl(@TypeOf(weights.*), "rowPair")) if (try weights.rowPair(table, id, width)) |pair| {
            for (pair) |bytes| try pages.add(a, bytes);
            continue;
        };
        if (try weights.rowBytes(table, id, width, problem)) |bytes| try pages.add(a, bytes);
    }
    pages.send(to);
}
