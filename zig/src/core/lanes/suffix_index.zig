//! Bounded committed-token index; query tails never become evidence until the verifier commits them.
const std = @import("std");
const grams = [_]usize{ 10, 5, 4, 3 };
const none = std.math.maxInt(usize);
const Key = [11]u32;
const Node = struct { key: Key = @splat(0), end: usize = none, older: usize = none, newer: usize = none };

pub const Index = struct {
    gpa: std.mem.Allocator,
    tokens: []u32,
    nodes: []Node,
    heads: std.AutoHashMapUnmanaged(Key, usize) = .empty,
    indexed: usize = 0,
    start: usize = 0,
    out: [64]u32 = undefined,
    matched: usize = 0,
    at: usize = 0,
    failures: u8 = 0,
    cooldown: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, capacity: usize) !Index {
        if (capacity < 32 or capacity > 32768) return error.BadSuffixCapacity;
        const tokens = try gpa.alloc(u32, capacity);
        errdefer gpa.free(tokens);
        const nodes = try gpa.alloc(Node, capacity * grams.len);
        errdefer gpa.free(nodes);
        @memset(nodes, .{});
        var heads: std.AutoHashMapUnmanaged(Key, usize) = .empty;
        try heads.ensureTotalCapacity(gpa, @intCast(nodes.len));
        return .{ .gpa = gpa, .tokens = tokens, .nodes = nodes, .heads = heads };
    }

    pub fn deinit(x: *Index) void {
        x.heads.deinit(x.gpa);
        x.gpa.free(x.nodes);
        x.gpa.free(x.tokens);
    }

    pub fn reset(x: *Index) void {
        x.heads.clearRetainingCapacity();
        @memset(x.nodes, .{});
        x.indexed = 0;
        x.start = 0;
        x.matched = 0;
        x.at = 0;
        x.cooldown = 0;
        x.failures = 0;
    }

    fn token(x: *const Index, pos: usize) u32 {
        return x.tokens[pos % x.tokens.len];
    }

    fn evict(x: *Index, slot: usize) void {
        const n = x.nodes[slot];
        if (n.end == none) return;
        if (n.older != none) x.nodes[n.older].newer = n.newer;
        if (n.newer != none) {
            x.nodes[n.newer].older = n.older;
        } else if (n.older != none) {
            x.heads.getPtr(n.key).?.* = n.older;
        } else {
            _ = x.heads.remove(n.key);
        }
        x.nodes[slot] = .{};
    }

    fn append(x: *Index, t: u32) void {
        const pos = x.indexed;
        const base = (pos % x.tokens.len) * grams.len;
        for (0..grams.len) |k| x.evict(base + k);
        x.tokens[pos % x.tokens.len] = t;
        x.indexed += 1;
        x.start = @max(x.start, x.indexed -| x.tokens.len);
        for (grams, 0..) |n, k| {
            if (x.indexed - x.start < n) continue;
            var key: Key = @splat(0);
            key[10] = @intCast(n);
            for (0..n) |j| key[j] = x.token(x.indexed - n + j);
            const older = x.heads.get(key) orelse none;
            const slot = base + k;
            x.nodes[slot] = .{ .key = key, .end = x.indexed, .older = older };
            if (older != none) x.nodes[older].newer = slot;
            x.heads.putAssumeCapacity(key, slot);
        }
    }

    /// A stream owns append-only committed history; truncation or a changed seam rebuilds its recent ring.
    pub fn sync(x: *Index, history: []const u32) void {
        var changed = history.len < x.indexed;
        if (!changed) for (x.indexed - @min(10, x.indexed - x.start)..x.indexed) |i| {
            if (history[i] != x.token(i)) changed = true;
        };
        if (changed) x.reset();
        if (history.len - x.indexed > x.tokens.len) {
            x.reset();
            x.indexed = history.len - x.tokens.len;
            x.start = x.indexed;
        }
        for (history[x.indexed..]) |t| x.append(t);
    }

    /// Only the prefix common to two earlier continuations can be offered, longest key first.
    pub fn propose(x: *Index, history: []const u32, tail: []const u32, limit: usize) []const u32 {
        x.sync(history);
        x.matched = 0;
        x.at = 0;
        if (limit == 0 or x.cooldown != 0) return &.{};
        const total = std.math.add(usize, history.len, tail.len) catch return &.{};
        const cap = @min(limit, x.out.len);
        for (grams) |n| {
            if (total < n) continue;
            var key: Key = @splat(0);
            key[10] = @intCast(n);
            for (0..n) |j| {
                const i = total - n + j;
                key[j] = if (i < history.len) history[i] else tail[i - history.len];
            }
            var slot = x.heads.get(key) orelse continue;
            var first: usize = 0;
            var best: usize = 0;
            var best_at: usize = 0;
            var walked: usize = 0;
            while (slot != none and walked < 64) : (walked += 1) {
                const node = x.nodes[slot];
                slot = node.older;
                if (node.end - n < x.start or node.end >= history.len) continue;
                const room = @min(cap, history.len - node.end);
                if (first == 0) {
                    first = node.end;
                    continue;
                }
                var common: usize = 0;
                const most = @min(room, history.len - first);
                while (common < most and x.token(first + common) == x.token(node.end + common)) common += 1;
                if (common > best) {
                    best = common;
                    best_at = first;
                }
                if (room > @min(cap, history.len - first)) first = node.end;
                if (best == cap) break;
            }
            if (best == 0) continue;
            for (x.out[0..best], 0..) |*t, j| t.* = x.token(best_at + j);
            x.matched = n;
            x.at = best_at;
            return x.out[0..best];
        }
        return &.{};
    }

    pub fn observe(x: *Index, proposed: usize, accepted: usize) void {
        if (proposed == 0) return;
        if (accepted < proposed) {
            x.failures = @min(8, x.failures + 1);
            x.cooldown = @as(u32, 1) << @intCast(x.failures);
        } else {
            x.failures = 0;
            x.cooldown = 0;
        }
    }

    pub fn round(x: *Index) void {
        x.cooldown -|= 1;
    }
};
