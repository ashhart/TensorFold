//! Read-only measurements and exact checkpoint probes for prompt_radix.Store.
const std = @import("std");
const tree = @import("prompt_radix_tree.zig");
const Key = tree.Key;
const Tree = tree.Tree;
const Node = tree.Node;
const Entry = tree.Entry;
const Tail = tree.Tail;
const Identity = tree.Identity;
const parts = @import("prompt_radix_parts.zig");
const Schedule = @import("prompt_radix_query.zig").Schedule;

/// Dynamic radix manifest and index allocation bytes, excluding allocator rounding and snapshot payloads.
pub fn metadataBytes(store: anytype) u64 {
    const shared = std.math.mul(usize, store.shared_keys.capacity, @sizeOf(u64)) catch std.math.maxInt(usize);
    const bytes = std.math.cast(u64, shared) orelse return std.math.maxInt(u64);
    return std.math.add(u64, treeMetadataBytes(&store.tree), bytes) catch std.math.maxInt(u64);
}

/// Whether `at` names a stored checkpoint, including the prompt's final page edge without resume lookahead.
pub fn hasCheckpoint(store: anytype, q: anytype, at: u32) bool {
    const rules = store.rules;
    const end = std.math.add(u32, at, rules.lookahead) catch return false;
    if (!store.on() or !Schedule(@TypeOf(q)).keyed(q) or at == 0 or at % rules.page != 0) return false;
    if (at > q.prompt_len or end > q.key.len or end > (q.prefilled orelse q.prompt_len)) return false;
    var scheduled = rules;
    if (store.tails) scheduled.page = 1;
    const Q = Schedule(@TypeOf(q));
    if (!Q.usable(scheduled, q, at)) return false;
    const key: Key = .{
        .tokens = q.key[0..end],
        .images = q.images,
        .ns = .{ .namespace = q.namespace, .frame = q.frame, .salt = q.salt },
    };
    const ok: Q.Resumable = .{ .r = scheduled, .q = q };
    const node = store.tree.deepest(key, at, ok) orelse return false;
    return node.end == at;
}

/// Dynamic radix allocations, excluding allocator rounding and snapshot payload buffers.
fn treeMetadataBytes(t: *const Tree) u64 {
    var n: u64 = 0;
    sumMetadata(t.root, &n);
    addMetadataBytes(&n, std.math.mul(usize, t.holds.counts.capacity(), @sizeOf(u32) * 2 + 1) catch std.math.maxInt(usize));
    return n;
}

fn addMetadataBytes(total: *u64, bytes: usize) void {
    const amount = std.math.cast(u64, bytes) orelse {
        total.* = std.math.maxInt(u64);
        return;
    };
    total.* = std.math.add(u64, total.*, amount) catch std.math.maxInt(u64);
}

fn metadataSliceBytes(comptime T: type, len: usize) usize {
    return std.math.mul(usize, len, @sizeOf(T)) catch std.math.maxInt(usize);
}

fn sumMetadata(node: *const Node, total: *u64) void {
    addMetadataBytes(total, @sizeOf(Node));
    addMetadataBytes(total, metadataSliceBytes(u32, node.tokens.len));
    addMetadataBytes(total, metadataSliceBytes(u32, node.pages.len));
    addMetadataBytes(total, metadataSliceBytes(Identity, node.images.len));
    addMetadataBytes(total, metadataSliceBytes(*Node, node.kids.capacity));
    addMetadataBytes(total, metadataSliceBytes(Entry, node.tails.capacity));
    if (node.entry) |entry| entryMetadata(entry, total);
    for (node.tails.items) |entry| {
        entryMetadata(entry, total);
        if (entry.tail) |tail| tailMetadata(tail, total);
    }
    for (node.kids.items) |kid| sumMetadata(kid, total);
}

fn entryMetadata(entry: Entry, total: *u64) void {
    addMetadataBytes(total, metadataSliceBytes(u32, entry.last.len));
    addMetadataBytes(total, metadataSliceBytes(parts.Part, entry.parts.len));
    for (entry.parts) |part| addMetadataBytes(total, metadataSliceBytes(u32, part.ids.len));
}

fn tailMetadata(tail: Tail, total: *u64) void {
    addMetadataBytes(total, metadataSliceBytes(u32, tail.key.len));
    addMetadataBytes(total, metadataSliceBytes(Identity, tail.images.len));
    addMetadataBytes(total, metadataSliceBytes(u32, tail.ids.len));
}
