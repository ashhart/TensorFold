//! A window's PLE rows staged from the mapped table; with read-ahead their pages are advised before the first read.
const std = @import("std");
const ngram = @import("hybrid_ngram");
const mapped = @import("core").safetensors.mapped_rows;

/// Every row `tokens` read after `history` to `sink.put(token, head, row)`; `advise` first advises all their pages.
pub fn stage(a: std.mem.Allocator, weights: anytype, table: []const u8, policy: ngram.View, eos: u32, history: []const u32, tokens: []const u32, width: usize, problem: anytype, sink: anytype, advise: ?mapped.Advise) !void {
    const heads = (policy.ngram - 1) * policy.heads_per_ngram;
    const ids = try a.alloc(usize, heads);
    defer a.free(ids);
    const tail = try a.alloc(u32, policy.ngram - 1);
    defer a.free(tail);
    if (advise) |to| ahead(a, weights, table, policy, eos, history, tokens, width, problem, ids, tail, to) catch {};
    seed(tail, eos, history);
    const row = try a.alloc(u16, width);
    defer a.free(row);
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
    const heads = (policy.ngram - 1) * policy.heads_per_ngram;
    const ids = try a.alloc(usize, heads);
    defer a.free(ids);
    const tail = try a.alloc(u32, policy.ngram - 1);
    defer a.free(tail);
    try ahead(a, weights, table, policy, eos, history, tokens, width, problem, ids, tail, to);
}

/// The window's row ids hashed on a copy of the tail, their stored bytes' pages advised at once; reads nothing.
fn ahead(a: std.mem.Allocator, weights: anytype, table: []const u8, policy: ngram.View, eos: u32, history: []const u32, tokens: []const u32, width: usize, problem: anytype, ids: []usize, tail: []u32, to: mapped.Advise) !void {
    if (!@hasDecl(@TypeOf(weights.*), "rowBytes")) return;
    seed(tail, eos, history);
    var pages: mapped.Ahead = .{};
    defer pages.deinit(a);
    for (tokens) |token| {
        try policy.step(tail, token, ids);
        for (ids) |id| if (try weights.rowBytes(table, id, width, problem)) |bytes| try pages.add(a, bytes);
    }
    pages.send(to);
}

/// Tree variant of `stage`: each row hashes along its ancestor path in `parents`.
pub fn stageTree(a: std.mem.Allocator, weights: anytype, table: []const u8, policy: ngram.View, eos: u32, history: []const u32, tokens: []const u32, parents: []const i32, width: usize, problem: anytype, sink: anytype) !void {
    const heads = (policy.ngram - 1) * policy.heads_per_ngram;
    const ids = try a.alloc(usize, heads);
    defer a.free(ids);
    const tail = try a.alloc(u32, policy.ngram - 1);
    defer a.free(tail);
    const row = try a.alloc(u16, width);
    defer a.free(row);
    const nm1 = policy.ngram - 1;
    for (tokens, 0..) |token, r| {
        seed(tail, eos, history);
        var anc: [16]u32 = undefined;
        var n_anc: usize = 0;
        var cur: i32 = parents[r];
        while (cur >= 0 and n_anc < nm1) {
            anc[n_anc] = tokens[@intCast(cur)];
            n_anc += 1;
            cur = parents[@intCast(cur)];
        }
        if (n_anc > 0) {
            for (0..nm1 - n_anc) |k| tail[k] = tail[k + n_anc];
            for (0..n_anc) |k| tail[nm1 - n_anc + k] = anc[n_anc - 1 - k];
        }
        try policy.step(tail, token, ids);
        for (ids, 0..) |id, j| {
            try weights.lookup(table, id, row, problem);
            try sink.put(r, j, row);
        }
    }
}
