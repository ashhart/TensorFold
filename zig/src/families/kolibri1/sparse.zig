//! Kolibri 1.1's indexer as core's policy and layer roles; each rule names its source (L: transformers kolibri1_1).
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const si = core.sparse_index;
const topo = core.sparse_topology;

/// Keys a query attends at most: index_topk picks, with sinks and local on top (L155, L165-170 @3df5bbbfa2).
pub fn capacity(c: config.Config) usize {
    return c.index.topk + c.index.local + c.index.sink;
}

/// The longest context one scoring stage covers: index_pool_size (config). Past it the two stages are not wired yet.
pub fn flatCeiling(c: config.Config) usize {
    return c.index.pool;
}

/// One stage (topk, local, sink; T1): ReLU of the heads' logits on key head 0, averaged; every key up to the budget.
pub fn policy(c: config.Config) si.Policy {
    const mean = 1.0 / @as(f64, @floatFromInt(c.index.heads));
    return .{ .topk = c.index.topk, .sink = c.index.sink, .local = c.index.local, .mandatory_in_topk = false, .dense = true, .phi = .relu, .reduce = .sum, .key_heads = 1, .scale = mean };
}

/// Score heads: the first index_num_heads on key head 0 (L161-162), KV group 0 (L231, L244); other counts we refuse.
pub fn indexHeads(c: config.Config) error{IndexHeads}!usize {
    if (c.index.heads == 0 or c.index.heads != c.heads / c.kv_heads) return error.IndexHeads;
    return c.index.heads;
}

/// Layer roles (config); other indexed layers rescore the closest preceding indexer's pool on the keys they attend.
pub fn roles(gpa: std.mem.Allocator, c: config.Config) ![]topo.Entry {
    var sparse: std.ArrayList(u32) = .empty;
    defer sparse.deinit(gpa);
    var owners: std.ArrayList(u32) = .empty;
    defer owners.deinit(gpa);
    var sources: std.ArrayList(topo.Source) = .empty;
    defer sources.deinit(gpa);
    for (0..c.layers) |i| {
        const l: u32 = @intCast(i);
        if (c.full[i]) try sparse.append(gpa, l);
        if (c.index.owners[i]) try owners.append(gpa, l);
        if (c.kv_from[i]) |s| try sources.append(gpa, .{ .layer = l, .source = s });
    }
    const follow = try topo.followLatest(gpa, sparse.items, owners.items);
    defer gpa.free(follow);
    return topo.build(gpa, .{ .layers = c.layers, .sparse = sparse.items, .kv_source = sources.items, .index_owners = owners.items, .select_from = follow, .reuse = .pool });
}

fn pinned() !config.Config {
    var why: config.Why = .{};
    const c = try config.parse(std.testing.allocator, config.kolibri11.pinned, &why);
    try config.checkShapes(c, &why);
    return c;
}

test "kolibri1_1 sparse: capacity 2,184, one stage to 16,384, twelve index heads, from the pinned config" {
    const c = try pinned();
    try std.testing.expectEqual(@as(usize, 2184), capacity(c));
    try std.testing.expectEqual(@as(usize, 16384), flatCeiling(c));
    try std.testing.expectEqual(@as(usize, 12), try indexHeads(c));
    const p = policy(c);
    try std.testing.expectEqual(@as(usize, 2048), p.topk);
    try std.testing.expectEqual(@as(f64, 1.0 / 12.0), p.scale); // the mean over the twelve heads
    try std.testing.expectEqual(@as(usize, 2184), si.budget(p, 5000));
    try std.testing.expect(si.budget(p, 99) >= 100); // under the capacity: every key fits
    var odd = c;
    odd.index.heads = 16;
    try std.testing.expectError(error.IndexHeads, indexHeads(odd));
}

test "kolibri1_1 sparse roles: reindexers rescore their indexer's pool on the keys they attend; 49 reads 4, pool of 29" {
    const c = try pinned();
    const t = try roles(std.testing.allocator, c);
    defer std.testing.allocator.free(t);
    const want = [_]struct { u32, u32, u32, u32 }{ // layer, kv owner, pool owner, index-key owner
        .{ 4, 4, 4, 4 },     .{ 9, 4, 4, 4 },     .{ 14, 4, 14, 4 },   .{ 19, 19, 19, 19 }, .{ 24, 24, 19, 24 },
        .{ 29, 29, 29, 29 }, .{ 34, 29, 29, 29 }, .{ 44, 29, 29, 29 }, .{ 49, 4, 29, 4 },
    };
    for (want) |w| {
        const e = t[w[0]];
        try std.testing.expect(e.sparse);
        try std.testing.expectEqual(w[1], e.kv_owner);
        try std.testing.expectEqual(w[2], e.pool_owner.?);
        try std.testing.expectEqual(w[3], e.index_key_owner.?);
    }
    try std.testing.expect(!t[5].sparse and t[5].select_owner == null);
}

test "kolibri1_1 sparse: index_layers naming a sliding layer is refused by name" {
    const bad = try std.mem.replaceOwned(u8, std.testing.allocator, config.kolibri11.pinned, "\"index_layers\": [4, 14, 19, 29]", "\"index_layers\": [4, 5]");
    defer std.testing.allocator.free(bad);
    var why: config.Why = .{};
    try std.testing.expectError(error.BadConfig, config.parse(std.testing.allocator, bad, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "index_layers names layer 5") != null);
}

/// The query at 2,184 over 2,185 one-wide keys: position 2176 scores lowest, 2056 next, the rest higher by position.
fn members(p: si.Policy, gpa: std.mem.Allocator) !si.Selection {
    const n = 2185;
    var keys: [n]f64 = undefined;
    for (&keys, 0..) |*k, i| k.* = 10 + @as(f64, @floatFromInt(i)) / 4096;
    keys[2176] = 1;
    keys[2056] = 2;
    const q = [_]f64{1};
    return si.select(gpa, p, .{ .q = &q, .heads = 1 }, .{ .k = &keys, .dim = 1 }, n - 1, null);
}

test "kolibri1_1 selection at 2,185 keys: local 2176 kept though lowest, 2056 the one key left out; swapped local and sink differ" {
    const a = std.testing.allocator;
    var p = policy(try pinned());
    p.scale = 1; // one query head over one-wide keys: the score is the key
    var sel = try members(p, a);
    defer sel.deinit(a);
    try std.testing.expectEqual(@as(usize, 2184), sel.keys.len);
    try std.testing.expect(std.mem.indexOfScalar(u32, sel.keys, 2176) != null and std.mem.indexOfScalar(u32, sel.keys, 2056) == null);
    std.mem.swap(usize, &p.local, &p.sink); // 8 local, 128 sinks over the same span: 2176 a candidate, the lowest
    var swapped = try members(p, a);
    defer swapped.deinit(a);
    try std.testing.expect(std.mem.indexOfScalar(u32, swapped.keys, 2176) == null and std.mem.indexOfScalar(u32, swapped.keys, 2056) != null);
}
