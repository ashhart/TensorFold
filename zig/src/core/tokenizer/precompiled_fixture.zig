//! Builds valid PrecompiledCharsmap blobs (a Darts double-array trie plus replacements) for tests and fixtures.
const std = @import("std");

pub const Entry = struct { key: []const u8, text: []const u8 };

const Node = struct {
    label: u8 = 0,
    terminal: ?u32 = null,
    children: std.AutoHashMapUnmanaged(u8, usize) = .empty,
    pos: usize = 0,
};

fn grow(units: *std.ArrayList(u32), used: *std.ArrayList(bool), a: std.mem.Allocator, pos: usize) !void {
    while (units.items.len <= pos) try units.append(a, 0);
    while (used.items.len <= pos) try used.append(a, false);
}

fn freeBase(nodes: []Node, v: usize, base: u32, units: *std.ArrayList(u32), used: *std.ArrayList(bool), a: std.mem.Allocator) !bool {
    const node = nodes[v];
    try grow(units, used, a, base + 255);
    var it = node.children.iterator();
    while (it.next()) |e| {
        const p = base ^ e.key_ptr.*;
        if (p == 0 or used.items[p]) return false;
    }
    if (node.terminal != null and used.items[base]) return false;
    return true;
}

/// Serializes `[u32 little-endian trie size][darts units][NUL-terminated replacements]` for `entries`.
pub fn buildMap(gpa: std.mem.Allocator, entries: []const Entry) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var blob: std.ArrayList(u8) = .empty;
    try blob.append(a, 0);
    const offsets = try a.alloc(u32, entries.len);
    defer a.free(offsets);
    for (entries, 0..) |e, i| {
        offsets[i] = @intCast(blob.items.len);
        try blob.appendSlice(a, e.text);
        try blob.append(a, 0);
    }
    var nodes: std.ArrayList(Node) = .empty;
    try nodes.append(a, .{});
    for (entries, 0..) |e, i| {
        var node: usize = 0;
        for (e.key) |b| {
            const gop = try nodes.items[node].children.getOrPut(a, b);
            if (!gop.found_existing) {
                try nodes.append(a, .{ .label = b });
                gop.value_ptr.* = nodes.items.len - 1;
            }
            node = gop.value_ptr.*;
        }
        nodes.items[node].terminal = offsets[i];
    }
    var units: std.ArrayList(u32) = .empty;
    try units.append(a, 0);
    var used: std.ArrayList(bool) = .empty;
    try used.append(a, true);
    var queue: std.ArrayList(usize) = .empty;
    try queue.append(a, 0);
    var q: usize = 0;
    while (q < queue.items.len) : (q += 1) {
        const v = queue.items[q];
        const node = nodes.items[v];
        if (node.children.count() == 0 and node.terminal == null) continue;
        var base: u32 = 1;
        while (!try freeBase(nodes.items, v, base, &units, &used, a)) : (base += 1) {
            if (base >= 1 << 22) return error.OutOfMemory;
        }
        if (v == 0) {
            units.items[0] = base << 10;
        } else {
            var unit: u32 = (((@as(u32, @intCast(node.pos)) ^ base) << 10)) | node.label;
            if (node.terminal != null) unit |= 1 << 8;
            units.items[node.pos] = unit;
        }
        var it = node.children.iterator();
        while (it.next()) |e| {
            const p = base ^ e.key_ptr.*;
            used.items[p] = true;
            nodes.items[e.value_ptr.*].pos = p;
            try queue.append(a, e.value_ptr.*);
        }
        if (node.terminal) |value| {
            used.items[base] = true;
            units.items[base] = value | (1 << 31);
        }
    }
    const trie_bytes = units.items.len * 4;
    const out = try gpa.alloc(u8, 4 + trie_bytes + blob.items.len);
    std.mem.writeInt(u32, out[0..4], @intCast(trie_bytes), .little);
    for (units.items, 0..) |unit, i| std.mem.writeInt(u32, out[4 + i * 4 ..][0..4], unit, .little);
    @memcpy(out[4 + trie_bytes ..], blob.items);
    return out;
}
